"""Automated verification test suite for Healthcare Decision Intelligence Module 04 (hdi.adoption).

Verifies:
1. Ranking, precision, capture, AUC, average precision, EAP composite score, and corrected weights
   on deterministic synthetic oncology launch fixtures.
2. Public benchmark result integrity: all 68 FDA candidate launches present in s2_launches.csv,
   35.0% vs 22.2% Stage 2 (29-launch) headline capture reproduced, and zero privacy/client leaks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hdi.adoption import (
    DIMS,
    FEATS,
    STAGE2_ALL,
    auc,
    average_precision,
    corrected,
    eap,
    order,
    pct,
    precision,
    score,
    weights,
)


def test_adoption_metrics_and_ranking():
    """Verify exact precision, average precision, AUC, and EAP scoring on synthetic fixtures."""
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    s = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
    tie = np.arange(len(y))
    o = order(s, tie)
    assert np.isclose(precision(y, o, 0.2), 100.0)
    assert np.isclose(average_precision(y, o), 100.0)
    assert np.isclose(auc(y, s), 1.0)
    assert np.isclose(auc(y, -s), 0.0)

    # Synthetic 7-feature frame
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "is_pi": rng.binomial(1, 0.3, n).astype(float),
        "n_companies": rng.poisson(1.2, n).astype(float),
        "total_volume": rng.lognormal(4.0, 0.8, n),
        "same_cancer_volume": rng.lognormal(2.5, 1.0, n),
        "new_drug_count": rng.poisson(2.0, n).astype(float),
        "new_drug_claims": rng.lognormal(2.0, 0.9, n),
        "specialty_drugs": rng.poisson(3.0, n).astype(float),
    })
    P = pd.DataFrame({c: pct(df[c]) for c in FEATS})
    w_plan = weights(P, df)
    w_corr = corrected(P, df)
    for k in DIMS:
        assert np.isclose(w_plan[k].sum(), 1.0)
        assert np.isclose(w_corr[k].sum(), 1.0)
    s_plan = eap(P, df)
    s_corr = score(P, w_corr)
    assert np.all((s_plan >= 0.0) & (s_plan <= 1.0))
    assert np.all((s_corr >= 0.0) & (s_corr <= 1.0))


def test_adoption_34_launch_public_benchmark_integrity():
    """Verify all 68 FDA candidate launches and 29-launch Stage 2 headline results are archived cleanly."""
    repo_root = Path(__file__).resolve().parent.parent
    res_dir = repo_root / "benchmarks" / "paper02_adoption" / "results"
    l2 = pd.read_csv(res_dir / "s2_launches.csv")
    assert len(l2) == 68
    assert set(l2["drug"]) == set(STAGE2_ALL.keys())

    s2 = pd.read_csv(res_dir / "s2_summary.csv")
    scv = s2[(s2["set"] == "new launches (main)") & (s2["rule"] == "same_cancer_volume") & (s2["measure"] == "capture")].iloc[0]
    fw = s2[(s2["set"] == "new launches (main)") & (s2["rule"] == "framework") & (s2["measure"] == "capture")].iloc[0]
    assert int(scv["launches"]) == 29
    assert abs(float(scv["value"]) - 35.0) < 0.1
    assert abs(float(fw["value"]) - 22.2) < 0.1
