"""
Evaluation Metrics, Thresholding Policies, and Directional Attribution (PDP vs. ALE).

Implements:
  - ROC-AUC (verified equivalent to concordant-pair proportion + 0.5 * ties)
  - PR-AUC (Average Precision), Brier score
  - Capacity-constrained Top-K Recall (Capture Rate) & Precision at K in {10%, 20%}
  - Training-fold Max-F1 threshold optimization vs. default 0.50 cutoff
  - Decision Curve Net Benefit (Vickers & Elkin 2006)
  - Marginal Partial Dependence (PDP: P95 - P5 / P1 - P0) vs. First-Order
    Accumulated Local Effects (ALE; Apley & Zhu 2020)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score


def concordant_pair_rate(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact pairwise concordance statistic (including 0.5 weight for ties)."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    diff = pos[:, None] - neg[None, :]
    concordant = (diff > 0).sum() + 0.5 * (diff == 0).sum()
    return float(concordant / (len(pos) * len(neg)))


def tune_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select threshold maximizing F1 on training/validation scores (step 0.01)."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    lo = float(np.percentile(scores, 5))
    hi = float(np.percentile(scores, 99.5))
    if hi <= lo:
        return 0.5
    grid = np.linspace(lo, hi, 80)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        pred = (scores >= t).astype(int)
        if pred.sum() == 0:
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def top_k_metrics(y_true: np.ndarray, scores: np.ndarray, frac: float) -> tuple[float, float]:
    """Return (recall_at_k, precision_at_k) when targeting the top `frac` of clinicians."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    k = max(1, int(round(frac * n)))
    order = np.argsort(-scores, kind="mergesort")
    top_idx = order[:k]
    tp = int(y_true[top_idx].sum())
    total_pos = int(y_true.sum())
    rec = tp / total_pos if total_pos > 0 else np.nan
    prec = tp / k
    return float(rec), float(prec)


def net_benefit(y_true: np.ndarray, pred_binary: np.ndarray, pt: float = 0.15) -> float:
    """Decision-curve net benefit at threshold probability pt (Vickers & Elkin 2006)."""
    y_true = np.asarray(y_true, dtype=int)
    pred = np.asarray(pred_binary, dtype=int)
    n = len(y_true)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return float((tp / n) - (fp / n) * (pt / (1.0 - pt)))


def evaluate_predictions(
    y_true: np.ndarray,
    scores: np.ndarray,
    f1_threshold: float,
    calibrated_probs: bool = True,
) -> dict:
    """Compute comprehensive discrimination, calibration, and targeting metrics."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else np.nan
    pr_auc = float(average_precision_score(y_true, scores)) if y_true.sum() > 0 else np.nan
    brier = float(brier_score_loss(y_true, np.clip(scores, 0.0, 1.0))) if calibrated_probs else np.nan

    rec10, prec10 = top_k_metrics(y_true, scores, 0.10)
    rec20, prec20 = top_k_metrics(y_true, scores, 0.20)

    pred_05 = (scores >= 0.50).astype(int)
    pred_f1 = (scores >= f1_threshold).astype(int)

    return {
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "top10_recall": rec10,
        "top10_precision": prec10,
        "top20_recall": rec20,
        "top20_precision": prec20,
        "f1_at_050": float(f1_score(y_true, pred_05, zero_division=0)),
        "recall_at_050": float(recall_score(y_true, pred_05, zero_division=0)),
        "f1_at_tuned": float(f1_score(y_true, pred_f1, zero_division=0)),
        "recall_at_tuned": float(recall_score(y_true, pred_f1, zero_division=0)),
        "precision_at_tuned": float(precision_score(y_true, pred_f1, zero_division=0)),
        "target_rate_tuned": float(pred_f1.mean()),
        "net_benefit_tuned_pt15": net_benefit(y_true, pred_f1, pt=0.15),
        "net_benefit_top20_pt15": net_benefit(
            y_true,
            (scores >= np.sort(scores)[max(0, len(scores) - max(1, int(round(0.20 * len(scores)))))]).astype(int),
            pt=0.15,
        ),
    }


def paired_ci_95(diffs: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean, mc_se, ci_lo, ci_hi) using t-interval across Monte Carlo seeds."""
    from scipy.stats import t as t_dist
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2:
        m = float(np.mean(d)) if n == 1 else np.nan
        return m, np.nan, np.nan, np.nan
    m = float(np.mean(d))
    se = float(np.std(d, ddof=1) / np.sqrt(n))
    tcrit = float(t_dist.ppf(0.975, df=n - 1))
    return m, se, m - tcrit * se, m + tcrit * se


def per_quarter_top_k_metrics(
    y_true: np.ndarray, scores: np.ndarray, quarters: np.ndarray, frac: float = 0.20
) -> tuple[float, float, np.ndarray]:
    """
    Rank clinicians SEPARATELY within each future quarter and target the top `frac`
    each quarter (reflecting fixed quarterly outreach capacity).
    Returns (mean_recall, mean_precision, binary_flag_vector).
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    quarters = np.asarray(quarters)
    flags = np.zeros(len(y_true), dtype=int)
    recs, precs = [], []
    for q in np.unique(quarters):
        idx = np.where(quarters == q)[0]
        k = max(1, int(round(frac * len(idx))))
        order = idx[np.argsort(-scores[idx], kind="mergesort")][:k]
        flags[order] = 1
        tp = int(y_true[order].sum())
        pos_q = int(y_true[idx].sum())
        if pos_q > 0:
            recs.append(tp / pos_q)
        precs.append(tp / k)
    return float(np.mean(recs)) if recs else np.nan, float(np.mean(precs)), flags


def compute_pdp_contrast(
    predict_fn,
    X: np.ndarray,
    col_idx: int,
    is_binary: bool = False,
) -> float:
    """
    Compute marginal Partial Dependence contrast:
      - Binary feature: E[f(X_j = hi_level, X_-j)] - E[f(X_j = lo_level, X_-j)]
        using the ACTUAL observed two levels in X (handles Z-scored binary columns!).
      - Continuous feature: E[f(X_j = q95, X_-j)] - E[f(X_j = q05, X_-j)]
    """
    X_lo = X.copy()
    X_hi = X.copy()
    if is_binary:
        lo_val = float(np.min(X[:, col_idx]))
        hi_val = float(np.max(X[:, col_idx]))
        if hi_val <= lo_val + 1e-12:
            return 0.0
        X_lo[:, col_idx] = lo_val
        X_hi[:, col_idx] = hi_val
    else:
        q05, q95 = np.percentile(X[:, col_idx], [5.0, 95.0])
        X_lo[:, col_idx] = q05
        X_hi[:, col_idx] = q95
    return float(predict_fn(X_hi).mean() - predict_fn(X_lo).mean())


def compute_ale_contrast(
    predict_fn,
    X: np.ndarray,
    col_idx: int,
    is_binary: bool = False,
    n_bins: int = 12,
) -> float:
    """
    Compute first-order Accumulated Local Effects (ALE; Apley & Zhu 2020)
    contrast across the observed support [q05, q95] (or [lo_level, hi_level] for binary).
    """
    col = X[:, col_idx]
    if is_binary:
        return compute_pdp_contrast(predict_fn, X, col_idx, is_binary=True)

    q05, q95 = np.percentile(col, [5.0, 95.0])
    if q95 <= q05 + 1e-12:
        return 0.0

    probs = np.linspace(5.0, 95.0, n_bins + 1)
    edges = np.unique(np.percentile(col, probs))
    if len(edges) < 2:
        return 0.0

    total_effect = 0.0
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        mask = (col >= lo) & (col < hi) if b < len(edges) - 2 else (col >= lo) & (col <= hi)
        if not np.any(mask):
            continue
        X_sub = X[mask]
        X_lo = X_sub.copy()
        X_hi = X_sub.copy()
        X_lo[:, col_idx] = lo
        X_hi[:, col_idx] = hi
        total_effect += float((predict_fn(X_hi) - predict_fn(X_lo)).mean())
    return float(total_effect)
