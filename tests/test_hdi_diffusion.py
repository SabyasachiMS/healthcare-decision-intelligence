"""Comprehensive Scientific Regression & Integrity Test Suite for Module 06 (hdi.diffusion)."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from hdi.diffusion import (
    CosineLookalikeScorer,
    FEATURE_COLS,
    ZeroAwarePreprocessor,
    compute_ale_contrast,
    compute_pdp_contrast,
    concordant_pair_rate,
    generate_adoption_panel,
    per_quarter_top_k_metrics,
    run_all_verifications,
)


def test_diffusion_sympy_propositions_all_verified():
    res = run_all_verifications()
    assert len(res["propositions"]) == 4
    assert all(p["verified"] for p in res["propositions"])


def test_diffusion_discrete_time_right_censoring_and_dual_dgp():
    """Verify right-censoring, zero NaNs, and realistic cumulative adoption in both DGPs."""
    for mode in ["logistic", "nonlinear"]:
        panel = generate_adoption_panel(
            n_clinicians_per_stratum=250, n_quarters=10, lag_months=2, dgp_mode=mode, seed=7
        )
        assert not panel.isna().any().any(), f"Panel ({mode}) contains NaN!"
        high_cum = panel[panel["stratum"] == "High"].groupby("clinician_id")["adopted"].max().mean()
        assert 0.20 < high_cum < 0.80, f"Unrealistic High cumulative adoption ({mode}): {high_cum:.3f}"
        for _, grp in panel.groupby("clinician_id"):
            y = grp.sort_values("quarter")["adopted"].to_numpy()
            assert y.sum() <= 1
            if y.sum() == 1:
                assert y[-1] == 1


def test_diffusion_incomplete_feed_reduces_recent_month_totals():
    """Verify simulate_incomplete_feed=True materially under-reports lag=0 recent activity."""
    p_comp = generate_adoption_panel(
        n_clinicians_per_stratum=200, n_quarters=6, lag_months=0, simulate_incomplete_feed=False, seed=19
    )
    p_inc = generate_adoption_panel(
        n_clinicians_per_stratum=200, n_quarters=6, lag_months=0, simulate_incomplete_feed=True, seed=19
    )
    assert p_inc["cat_rx_l1m"].mean() < 0.55 * p_comp["cat_rx_l1m"].mean()


def test_diffusion_reporting_lag_isolates_latent_outcomes():
    """Regression test: changing lag_months or feed completeness must NOT alter latent outcomes."""
    p0_inc = generate_adoption_panel(
        n_clinicians_per_stratum=200, n_quarters=10, lag_months=0, simulate_incomplete_feed=True, seed=350
    )
    p1_inc = generate_adoption_panel(
        n_clinicians_per_stratum=200, n_quarters=10, lag_months=1, simulate_incomplete_feed=True, seed=350
    )
    p2_inc = generate_adoption_panel(
        n_clinicians_per_stratum=200, n_quarters=10, lag_months=2, simulate_incomplete_feed=True, seed=350
    )
    p0_cmp = generate_adoption_panel(
        n_clinicians_per_stratum=200, n_quarters=10, lag_months=0, simulate_incomplete_feed=False, seed=350
    )
    cols = ["clinician_id", "quarter", "adopted", "true_prob"]
    for other in [p1_inc, p2_inc, p0_cmp]:
        assert len(p0_inc) == len(other)
        assert np.array_equal(p0_inc[cols].to_numpy(), other[cols].to_numpy())


def test_diffusion_zero_inflated_iqr_collapse_vs_positive_support():
    rng = np.random.default_rng(123)
    x = np.zeros((1000, 1))
    x[:150, 0] = rng.exponential(scale=2.0, size=150)

    p_std = ZeroAwarePreprocessor(outlier_mode="standard_iqr", iqr_k=5.0, scaler="none").fit(x)
    assert p_std.upper_[0] == 0.0
    assert np.all(p_std.transform(x) == 0.0)

    p_pos = ZeroAwarePreprocessor(outlier_mode="positive_iqr", iqr_k=5.0, scaler="none").fit(x)
    assert p_pos.upper_[0] > 0.0
    assert (p_pos.transform(x) > 0.0).sum() == 150


def test_diffusion_cosine_lookalike_centroid_matches_naive_pairwise():
    rng = np.random.default_rng(99)
    X_tr = rng.normal(size=(80, 12))
    y_tr = np.zeros(80, dtype=int)
    y_tr[:15] = 1
    X_te = rng.normal(size=(40, 12))

    scorer = CosineLookalikeScorer(mode="mean").fit(X_tr, y_tr)
    fast_scores = scorer.decision_function(X_te)

    seeds = X_tr[y_tr == 1]
    naive_scores = np.array([
        np.mean([np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)) for v in seeds])
        for u in X_te
    ])
    assert np.allclose(fast_scores, naive_scores, atol=1e-12)
    assert np.allclose(scorer.decision_function(3.7 * X_te), fast_scores, atol=1e-12)


def test_diffusion_concordant_pair_rate_equals_roc_auc():
    rng = np.random.default_rng(55)
    y = rng.binomial(1, 0.25, size=200)
    s = rng.uniform(0, 1, size=200)
    assert abs(concordant_pair_rate(y, s) - roc_auc_score(y, s)) < 1e-12


def test_diffusion_standardized_binary_pdp_uses_observed_levels():
    """Regression test: Z-scored binary features must evaluate at min/max, not 0/1."""
    rng = np.random.default_rng(42)
    b_raw = rng.binomial(1, 0.58, size=600).astype(float)
    b_z = (b_raw - b_raw.mean()) / b_raw.std()
    x_noise = rng.normal(size=600)
    X = np.column_stack([b_z, x_noise])
    y = rng.binomial(1, np.where(b_raw == 1.0, 0.45, 0.10))

    rf = RandomForestClassifier(n_estimators=60, max_depth=4, random_state=42).fit(X, y)
    pdp = compute_pdp_contrast(lambda arr: rf.predict_proba(arr)[:, 1], X, 0, is_binary=True)
    assert pdp > 0.25, f"Standardized binary PDP failed: got {pdp:.4f}"


def test_diffusion_pdp_vs_ale_exact_linear_interaction_bias():
    rng = np.random.default_rng(2026)
    n = 20000
    x1 = rng.exponential(scale=1.0, size=n)
    z = rng.exponential(scale=2.0, size=n)
    x3 = (x1 + z) / 3.0
    X = np.column_stack([x1, x3])
    f = lambda arr: 0.5 * arr[:, 0] + 0.3 * arr[:, 1] - 0.6 * arr[:, 0] * arr[:, 1]
    assert compute_pdp_contrast(f, X, 0, is_binary=False) > compute_ale_contrast(
        f, X, 0, is_binary=False, n_bins=20
    ) + 0.15


def test_diffusion_per_quarter_top_k_enforces_exact_quarterly_capacity():
    rng = np.random.default_rng(7)
    y = rng.binomial(1, 0.1, size=300)
    s = rng.uniform(0, 1, size=300)
    q = np.repeat([8, 9, 10], 100)
    _, _, flags = per_quarter_top_k_metrics(y, s, q, frac=0.20)
    for qv in [8, 9, 10]:
        assert flags[q == qv].sum() == 20


def test_diffusion_no_restricted_or_proprietary_terms_in_source():
    src_dir = os.path.join(os.path.dirname(__file__), "..", "src", "hdi", "diffusion")
    terms = ["confidential", ".".join(["drive", "google", "com"])]
    for fn in os.listdir(src_dir):
        if fn.endswith(".py"):
            content = open(os.path.join(src_dir, fn), encoding="utf-8").read().lower()
            for term in terms:
                assert term not in content, f"Unexpected term '{term}' in {fn}"


def test_diffusion_raw_result_seed_counts_match_documented():
    """Verify every archived benchmark CSV contains the exact documented Monte Carlo seed count."""
    res_dir = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "paper06_diffusion", "results")
    expected = {
        "exp1_dual_dgp_raw.csv": 20,
        "exp2_prevalence_vs_leakage_raw.csv": 30,
        "exp3a_zero_aware_iqr_raw.csv": 15,
        "exp3b_reporting_lag_raw.csv": 15,
        "exp4_scarce_adopter_raw.csv": 60,
        "exp5a_pdp_vs_ale_raw.csv": 20,
        "exp5b_decision_curve_raw.csv": 20,
    }
    for fn, exp_n in expected.items():
        path = os.path.join(res_dir, fn)
        assert os.path.exists(path), f"Missing archived benchmark file: {fn}"
        actual_n = pd.read_csv(path)["seed"].nunique()
        assert actual_n == exp_n, f"{fn}: expected {exp_n} seeds, found {actual_n}"
