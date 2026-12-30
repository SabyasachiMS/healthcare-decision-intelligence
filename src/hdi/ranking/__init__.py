"""hdi.ranking — Robust Physician Ranking Under Differential Data Capture & Minimax-Regret Partial Correction.

Implements pooled gamma-Poisson empirical-Bayes shrinkage (method-of-moments and maximum likelihood),
nonparametric EM discrete-prior ranking, and minimax-regret partial capture-gap correction under
imperfect audit information.
"""

from __future__ import annotations

import numpy as np

from .rank_counts_v43 import rank_counts
from .study import shrink_total, stable_top
from .tail_benchmark import discrete_fit, gamma_fit


def partial_gap_rates(
    est_rate_low: float,
    est_rate_high: float,
    correction_fraction: float = 0.85,
    clip_bounds: tuple[float, float] = (0.02, 0.98),
) -> tuple[float, float]:
    """Scale an estimated capture-rate gap toward its midpoint by ``correction_fraction`` in [0, 1]."""
    f = float(np.clip(correction_fraction, 0.0, 1.0))
    mid = 0.5 * (float(est_rate_low) + float(est_rate_high))
    gap = float(est_rate_high) - float(est_rate_low)
    lo = float(np.clip(mid - 0.5 * f * gap, clip_bounds[0], clip_bounds[1]))
    hi = float(np.clip(mid + 0.5 * f * gap, clip_bounds[0], clip_bounds[1]))
    return lo, hi


def select_minimax_regret_fraction(gain_matrix: np.ndarray, fractions: np.ndarray) -> dict:
    """Choose the correction fraction minimizing worst-case regret over scenarios/audit biases.

    Args:
        gain_matrix: Array of shape ``(n_scenarios, n_fractions)`` giving mean gain over raw counts.
        fractions: 1D array of candidate correction fractions of length ``n_fractions``.
    """
    G = np.asarray(gain_matrix, dtype=float)
    F = np.asarray(fractions, dtype=float)
    regret = G.max(axis=1, keepdims=True) - G
    max_regret = regret.max(axis=0)
    idx = int(np.argmin(max_regret))
    return {
        "chosen_fraction": float(F[idx]),
        "min_max_regret": float(max_regret[idx]),
        "max_regret_by_fraction": max_regret,
    }


__all__ = [
    "rank_counts",
    "shrink_total",
    "stable_top",
    "gamma_fit",
    "discrete_fit",
    "partial_gap_rates",
    "select_minimax_regret_fraction",
]
