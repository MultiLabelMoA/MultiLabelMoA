"""A shared backbone with direct and auxiliary-mediated MoA predictions."""

import math

import torch
from torch import nn
from torch.nn import functional as F


N_SCORED = 206
N_AUX = 402


class AuxiliaryFusionHead(nn.Module):
    """Emit fused log-odds first so the shared trainer can score them."""

    def __init__(self, n_features: int, alpha: float):
        super().__init__()
        self.direct = nn.Linear(n_features, N_SCORED)
        self.auxiliary = nn.Linear(n_features, N_AUX)
        self.relation = nn.Linear(N_AUX, N_SCORED)
        self.log_alpha = math.log(alpha)
        self.log_one_minus_alpha = math.log1p(-alpha)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        direct = self.direct(features)
        auxiliary = self.auxiliary(features)
        indirect = self.relation(auxiliary.sigmoid())
        # Compute log(p_final) and log(1 - p_final) stably, even for extreme logits.
        log_p = torch.logaddexp(
            F.logsigmoid(direct) + self.log_alpha,
            F.logsigmoid(indirect) + self.log_one_minus_alpha,
        )
        log_q = torch.logaddexp(
            F.logsigmoid(-direct) + self.log_alpha,
            F.logsigmoid(-indirect) + self.log_one_minus_alpha,
        )
        return torch.cat((log_p - log_q, direct, indirect, auxiliary), dim=1)


def attach_fusion_head(model: nn.Module, alpha: float) -> None:
    """Replace the prediction layer while retaining all shared feature layers."""
    if hasattr(model, "fc"):
        model.fc = AuxiliaryFusionHead(model.fc.in_features, alpha)
    elif isinstance(model.head, nn.Sequential):
        model.head[-1] = AuxiliaryFusionHead(model.head[-1].in_features, alpha)
    else:
        model.head = AuxiliaryFusionHead(model.head.in_features, alpha)


def fusion_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    fused, direct, indirect, auxiliary = logits.split((N_SCORED, N_SCORED, N_SCORED, N_AUX), dim=1)
    scored, aux_targets = targets.split((N_SCORED, N_AUX), dim=1)
    bce = F.binary_cross_entropy_with_logits
    return (
        bce(fused, scored)
        + 0.5 * bce(direct, scored)
        + 0.5 * bce(indirect, scored)
        + bce(auxiliary, aux_targets)
    )
