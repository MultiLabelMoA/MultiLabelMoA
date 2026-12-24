"""按统一概率、排序、校准和固定阈值口径计算评价指标。"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ATOL, RTOL = 1e-10, 1e-8

def loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.where(y, -np.log(p), -np.log1p(-p))

def close(a, b, detail):
    np.testing.assert_allclose(a, b, atol=ATOL, rtol=RTOL, err_msg=detail)

EDGES = np.array([0, .0001, .0003, .001, .003, .01, .03, .1, .3, .5, 1.])
TIE = 1e-12
CLASS_METRICS = ("Accuracy", "Precision", "Recall", "Specificity", "Balanced_Accuracy", "F1", "MCC")


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def skill(model, prior):
    return 1 - ratio(model, np.where(prior > TIE, prior, 0))


def rank(y, p):
    return (roc_auc_score(y, p), average_precision_score(y, p)) if 0 < y.sum() < len(y) else (np.nan, np.nan)


def calibrated(n, positives, predicted):
    n, positives, predicted = [np.asarray(v, dtype=np.float64) for v in (n, positives, predicted)]
    return np.abs(predicted - positives).sum(axis=-1) / n.sum(axis=-1)


def calibration(y, p, labels):
    bucket = np.minimum(np.searchsorted(EDGES, p, side="right") - 1, len(EDGES)-2)
    n, true, pred = (np.zeros((len(labels), len(EDGES)-1)) for _ in range(3))
    for i, b in enumerate(bucket.T):
        n[i] = np.bincount(b, minlength=n.shape[1])
        true[i] = np.bincount(b, weights=y[:, i], minlength=n.shape[1])
        pred[i] = np.bincount(b, weights=p[:, i], minlength=n.shape[1])
    ece = calibrated(n, true, pred)
    pooled = [np.vstack([v.sum(axis=0), v]).ravel() for v in (n, true, pred)]
    counts, positives, probs = pooled
    bins = pd.DataFrame(dict(MoA=np.repeat(["__pooled__", *labels], n.shape[1]),
                             Bin=np.tile(np.arange(n.shape[1]), len(labels)+1),
                             Lower=np.tile(EDGES[:-1], len(labels)+1), Upper=np.tile(EDGES[1:], len(labels)+1),
                             Upper_Inclusive=np.tile(EDGES[1:] == 1, len(labels)+1),
                             Cells=counts.astype(int), Positives=positives.astype(int),
                             Mean_Probability=ratio(probs, counts), Observed=ratio(positives, counts)))
    bins["Absolute_Error"] = (bins.Mean_Probability - bins.Observed).abs()
    bins["NA_Reason"] = np.where(bins.Cells.eq(0), "空箱", "")
    return ece, calibrated(n.sum(axis=0), true.sum(axis=0), pred.sum(axis=0)), bins


def confusion(tp, fp, fn, tn):
    tp, fp, fn, tn = [np.asarray(v, dtype=np.float64) for v in (tp, fp, fn, tn)]
    recall, specificity = ratio(tp, tp+fn), ratio(tn, tn+fp)
    return dict(TP=tp.astype(int), FP=fp.astype(int), FN=fn.astype(int), TN=tn.astype(int),
                Predicted_Positive=(tp+fp).astype(int), Accuracy=ratio(tp+tn, tp+fp+fn+tn),
                Precision=ratio(tp, tp+fp), Recall=recall, Specificity=specificity,
                Balanced_Accuracy=(recall+specificity)/2, F1=ratio(2*tp, 2*tp+fp+fn),
                MCC=ratio(tp*tn-fp*fn, np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))


def threshold(y, predicted, labels, method):
    tp = (y & predicted).sum(axis=0)
    fp = (~y & predicted).sum(axis=0)
    fn = (y & ~predicted).sum(axis=0)
    tn = (~y & ~predicted).sum(axis=0)
    per = pd.DataFrame(confusion(tp, fp, fn, tn)).assign(MoA=labels, Method=method)
    for metric in CLASS_METRICS:
        per[f"{metric}_NA_Reason"] = np.where(per[metric].isna(), "分母为零", "")
    totals = confusion(tp.sum(), fp.sum(), fn.sum(), tn.sum())
    exact = (y == predicted).all(axis=1)
    positive = y.any(axis=1)
    result = dict(Method=method, Threshold=.5 if method == "固定阈值" else np.nan, Rows=len(y),
                  **{k: v.item() for k, v in totals.items() if k not in CLASS_METRICS},
                  **{f"Micro_{k}": totals[k].item() for k in ("Accuracy", "Precision", "Recall", "F1")},
                  Hamming_Loss=float((fp.sum()+fn.sum())/y.size), Subset_Accuracy=exact.mean(),
                  Zero_Rows=(~positive).sum(), Positive_Rows=positive.sum(),
                  Subset_Accuracy_Zero=ratio(exact[~positive].sum(), (~positive).sum()).item(),
                  Subset_Accuracy_Positive=ratio(exact[positive].sum(), positive.sum()).item())
    for metric in CLASS_METRICS:
        count = per[metric].count()
        result.update({f"Macro_{metric}": per[metric].mean(), f"{metric}_Valid_Labels": count,
                       f"{metric}_NA_Labels": len(labels)-count})
    return result, per


def evaluate(y_case, p, base, drugs, detailed=True):
    """分组可复用同一拟合集先验，细项只在主评价算一次。"""
    labels = y_case.columns.tolist()
    y = y_case.to_numpy(dtype=bool)
    p, base = np.asarray(p, dtype=np.float64), np.asarray(base, dtype=np.float64)
    n, cols = y.shape
    pos = y.sum(axis=0)
    prob_loss, prior_loss = loss(y, p), loss(y, base)
    brier, brier_base = ((p-y)**2).mean(axis=0), ((base-y)**2).mean(axis=0)
    auc, ap = np.array([rank(a, b) for a, b in zip(y.T, p.T)]).T
    micro_auc, micro_ap = rank(y.ravel(), p.ravel())
    positive_loss = np.where(y, prob_loss, 0).sum(axis=0)
    negative_loss = np.where(y, 0, prob_loss).sum(axis=0)
    model_mean, base_mean = prob_loss.mean(), prior_loss.mean()
    delta = prob_loss.mean(axis=0) - prior_loss.mean(axis=0)
    close(prob_loss.mean(axis=0).mean(), model_mean, "全矩阵与标签等权损失")
    close((positive_loss.sum()+negative_loss.sum())/y.size, model_mean, "阳性和阴性贡献")
    per = pd.DataFrame(dict(MoA=labels, Rows=n, Positives=pos, Negatives=n-pos,
                            Positive_Drugs=y_case.groupby(drugs).max().sum().to_numpy(),
                            Prevalence=pos/n, Mean_Probability=p.mean(axis=0), Predicted_Positive_Mass=p.sum(axis=0),
                            Log_Loss=prob_loss.mean(axis=0), Prior_Log_Loss=prior_loss.mean(axis=0),
                            Delta_Loss=delta, Skill=skill(prob_loss.mean(axis=0), prior_loss.mean(axis=0)),
                            Prior_Result=np.select([delta < -TIE, delta > TIE], ["优于", "劣于"], default="持平"),
                            Positive_Loss=ratio(positive_loss, pos), Negative_Loss=ratio(negative_loss, n-pos),
                            Positive_Contribution=positive_loss/n, Negative_Contribution=negative_loss/n,
                            ROC_AUC=auc, AP=ap, AP_Minus_Prevalence=ap-pos/n, AP_Over_Prevalence=ratio(ap, pos/n),
                            Brier=brier, Prior_Brier=brier_base, Brier_Delta=brier-brier_base,
                            Brier_Skill=skill(brier,brier_base),
                            Probability_Bias=p.mean(axis=0)-pos/n,
                            Ranking_NA_Reason=np.select([pos==0, pos==n], ["无阳性", "无阴性"], default=""),
                            Skill_NA_Reason=np.where(prior_loss.mean(axis=0)<=TIE, "先验损失接近零", ""),
                            Brier_Skill_NA_Reason=np.where(brier_base<=TIE, "先验 Brier 接近零", "")))
    case = dict(Rows=n, Labels=cols, Cells=y.size, Drugs=drugs.nunique(), Positives=pos.sum(),
                Negatives=y.size-pos.sum(), Positive_Labels=(pos>0).sum(), Positive_Drugs=drugs[y.any(axis=1)].nunique(),
                Prevalence=y.mean(), Zero_Row_Rate=(~y.any(axis=1)).mean(), Mean_Probability=p.mean(),
                Predicted_Positive_Mass=p.sum(), Probability_Bias=p.mean()-y.mean(),
                Log_Loss=model_mean, Prior_Log_Loss=base_mean, Delta_Loss=model_mean-base_mean,
                Skill=skill(model_mean, base_mean).item(),
                Better_Labels=(delta < -TIE).sum(), Worse_Labels=(delta > TIE).sum(), Tied_Labels=(abs(delta)<=TIE).sum(),
                Positive_Loss=ratio(positive_loss.sum(), pos.sum()).item(),
                Negative_Loss=ratio(negative_loss.sum(), y.size-pos.sum()).item(),
                Positive_Contribution=positive_loss.sum()/y.size, Negative_Contribution=negative_loss.sum()/y.size,
                Macro_ROC_AUC=per.ROC_AUC.mean(), ROC_AUC_Valid_Labels=per.ROC_AUC.count(),
                Macro_AP=per.AP.mean(), AP_Valid_Labels=per.AP.count(), Micro_AP=micro_ap, Micro_ROC_AUC=micro_auc,
                Brier=brier.mean(), Prior_Brier=brier_base.mean(), Brier_Delta=brier.mean()-brier_base.mean(),
                Brier_Skill=skill(brier.mean(), brier_base.mean()).item(),
                Drug_Macro_Log_Loss=pd.Series(prob_loss.mean(axis=1), index=y_case.index).groupby(drugs).mean().mean())
    if not detailed:
        return case, per, None, [], []
    ece, micro_ece, bins = calibration(y, p, labels)
    per["ECE"] = ece
    case.update(Macro_ECE=ece.mean(), Micro_ECE=micro_ece)
    model_thr = threshold(y, p >= .5, labels, "固定阈值")
    negative_thr = threshold(y, np.zeros_like(y), labels, "全阴性对照")
    per = per.merge(model_thr[1].drop(columns="Method"), on="MoA", validate="one_to_one")
    return case, per, bins, [model_thr[0], negative_thr[0]], [model_thr[1], negative_thr[1]]
