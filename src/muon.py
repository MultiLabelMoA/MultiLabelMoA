#!/usr/bin/env python3
"""Muon optimizer (MomentUm Orthogonalized by Newton-Schulz) for the MoA models.

Reference: Keller Jordan et al., "Muon: An optimizer for hidden layers in neural
networks" (2024).  Muon orthogonalizes the momentum-smoothed gradient of 2-D
weight matrices (and flattened conv kernels) via a fixed 5-step Newton-Schulz
iteration, then applies the update with decoupled weight decay.  Biases,
BatchNorm parameters and other 1-D parameters are optimized with AdamW.

The implementation follows the reference algorithm:
    buf_t = beta * buf_{t-1} + (1 - beta) * g_t
    u_t   = (1 - beta) * g_t + beta * buf_t        (Nesterov)
    O_t   = NS5(u_t)                               (approximate orthogonalization)
    W_t   = (1 - lr * wd) * W_{t-1} - lr * O_t * max(1, rows / cols)
"""

from __future__ import annotations

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate the orthogonal polar factor of a 2-D matrix via Newton-Schulz."""
    assert G.ndim == 2, f"expected 2-D tensor, got {G.shape}"
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Combined optimizer: Muon for >=2-D weights, AdamW for 1-D parameters.

    Two param groups are created internally:
      * group 0 (use_muon=True):  parameters with ndim >= 2, Muon lr
      * group 1 (use_muon=False): parameters with ndim < 2, AdamW lr
    A single ``lr`` is not shared: each group has its own base lr, but external
    schedulers (ReduceLROnPlateau) scale both groups' ``lr`` in place.
    """

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.02,
        adam_lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        scope: str = "all",
    ) -> None:
        if scope not in ("all", "hidden"):
            raise ValueError(f"unknown Muon scope: {scope}")
        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # In "hidden" scope the final output layer stays on AdamW; this is
            # the common Muon recipe (embeddings / output heads use AdamW).
            is_head = name == "head" or name.startswith("head.")
            if p.ndim >= 2 and not (scope == "hidden" and is_head):
                muon_params.append(p)
            else:
                adam_params.append(p)
        defaults = dict(
            lr=muon_lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
        )
        super().__init__(
            [
                {"params": muon_params, "use_muon": True, "lr": muon_lr},
                {"params": adam_params, "use_muon": False, "lr": adam_lr},
            ],
            defaults,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group.get("use_muon", False):
                beta = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(beta).add_(g, alpha=1.0 - beta)
                    if group["nesterov"]:
                        update = g.mul(1.0 - beta).add(buf, alpha=beta)
                    else:
                        update = buf.clone()
                    orig_shape = update.shape
                    if update.ndim > 2:
                        update = update.reshape(update.size(0), -1)
                    update = zeropower_via_newtonschulz5(update, steps=int(group["ns_steps"]))
                    update = update * max(1.0, update.size(0) / update.size(1))
                    if update.shape != orig_shape:
                        update = update.reshape(orig_shape)
                    if wd != 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update.to(p.dtype), alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)
                    state["step"] += 1
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    denom = (v.sqrt() / (bias_correction2 ** 0.5)).add_(eps)
                    if wd != 0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, denom, value=-lr / bias_correction1)
        return loss


def build_muon_optimizer(
    model: nn.Module,
    muon_lr: float,
    adam_lr: float,
    weight_decay: float,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    scope: str = "all",
) -> MuonAdamW:
    return MuonAdamW(
        model,
        muon_lr=muon_lr,
        adam_lr=adam_lr,
        weight_decay=weight_decay,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        scope=scope,
    )
