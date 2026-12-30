"""Automated verification test suite for Healthcare Decision Intelligence Module 05 (hdi.ranking).

Verifies:
1. rank_counts() API (raw, total_mom, gamma_ml, grid_em) and Beta(1,1) audit estimation.
2. Minimax-regret partial capture-gap correction (partial_gap_rates, select_minimax_regret_fraction).
3. Archived Paper 01 benchmark integrity (85% synthetic / 80% Medicare-shaped minimax-regret fractions).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hdi.ranking import (
    partial_gap_rates,
    rank_counts,
    select_minimax_regret_fraction,
    shrink_total,
)


def test_rank_counts_and_shrinkage_api():
    """Verify rank_counts returns valid top-k rankings and shrinkage protects sparse low-capture profiles."""
    rng = np.random.default_rng(42)
    n = 400
    groups = np.array([0] * (n // 2) + [1] * (n // 2))
    true_rate = np.exp(rng.normal(0.0, 0.7, size=n))
    cap = np.where(groups == 0, 0.10, 0.70)
    counts = rng.poisson(true_rate * cap)

    res = rank_counts(
        counts=counts,
        groups=groups,
        audit_success={0: 10, 1: 70},
        audit_trials={0: 100, 1: 100},
        k=40,
        seed=42,
    )
    assert set(res["top_indices"].keys()) == {"raw", "total_mom", "gamma_ml", "grid_em"}
    for m, ids in res["top_indices"].items():
        assert len(ids) == 40
    # Shrinkage includes more group-0 profiles than raw counts under severe capture disparity
    raw_g0 = (groups[res["top_indices"]["raw"]] == 0).mean()
    mom_g0 = (groups[res["top_indices"]["total_mom"]] == 0).mean()
    assert mom_g0 >= raw_g0


def test_partial_gap_rates_and_minimax_regret():
    """Verify partial gap scaling and minimax-regret selector on archived Paper 01 sensitivity table."""
    lo, hi = partial_gap_rates(0.10, 0.70, correction_fraction=0.80)
    assert np.isclose(hi - lo, 0.80 * 0.60)
    assert np.isclose(0.5 * (lo + hi), 0.40)

    repo_root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(repo_root / "benchmarks" / "paper01_ranking" / "results" / "independent_partial_correction_summary.csv")

    for setting, expected_f in [("synthetic", 0.85), ("Medicare oncology", 0.80)]:
        sub = df[df["setting"] == setting]
        piv = sub.pivot(index="audit_multiplier", columns="fraction", values="gain_pp")
        sel = select_minimax_regret_fraction(piv.to_numpy(), piv.columns.to_numpy())
        assert np.isclose(sel["chosen_fraction"], expected_f, atol=1e-6), f"{setting}: got {sel['chosen_fraction']}"
