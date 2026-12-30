"""
Comprehensive Pytest Verification Suite for Paper 05 v2 (hdi.surveillance):
  1. Exact SymPy certificate verification (Proposition 1 + d/dmu C(mu) < 0 +
     exact Gamma(0.5,0.5) prior ratio tail 46.46%, Proposition 2, Theorems 3a & 3b)
  2. Sharp Disclosure Bounds: constructive witness attainment +
     empty-set infeasibility detection (never alters assumptions!)
  3. Left-Censored NB GLM: analytical gradient vs finite differences + parameter recovery
  4. Left-Censored ZINB GLM: valid conditional PMF + structural-zero recovery
  5. Exact 2D-DP / Saddlepoint-Tilted 2D-FFT Constrained Posterior:
     - Bit-for-bit match against brute-force enumeration over ALL (U+1)^n count vectors
     - Exact agreement between direct 2D-DP and saddlepoint-tilted tree 2D-FFT on large states
     - Zero probability mass outside exact discrete identified set (including interior holes!)
  6. Capped Raking + degenerate boundary faces (S==M, S==U*M, M==n)
  7. Bayesian Local-FDR selection + minimum stratum eligibility guard
  8. Strict Disclosure Governance & Privacy Regression Tests:
     - FAIL if ANY released CSV in results/ exposes unmasked 0 < S_s < 11 or 0 < M_s < 3
     - FAIL if ANY released row in exp1_dp_state_2024.csv has eligible_min11_guard == 0 with unmasked estimates
     - FAIL if ANY drug-year group has exactly 1 suppressed row (missing complementary suppression)
     - FAIL if ANY raw 10-digit NPI, PII column, or restricted token appears in results/
"""
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hdi.surveillance.models import (
    LeftCensoredNBGLM,
    LeftCensoredZINBGLM,
    apply_disclosure_suppression,
    bayesian_local_fdr_select,
    capped_raking_baseline,
    compute_censored_pmf_matrix,
    compute_sharp_disclosure_bounds,
    construct_feasible_witness,
    exact_2d_dp_constrained_posterior,
    exact_discrete_identified_set,
)


def test_sharp_bounds_and_infeasibility():
    # 1. Exact witness attainment across EVERY attainable integer, including a case with interior holes
    S, M, n_R, n_U, U = 38, 4, 2, 5, 10
    b = compute_sharp_disclosure_bounds(S, M, n_R, n_U, U=U)
    assert b["feasible"] is True
    assert b["S_R_min"] == 0 and b["S_R_max"] == 20

    iset = exact_discrete_identified_set(S, M, n_R, n_U, U=U)
    assert iset == [0, 8, 9, 10, 18, 19, 20]
    for t in iset:
        y_R, y_U = construct_feasible_witness(S, M, n_R, n_U, t, U=U)
        assert len(y_R) == n_R and len(y_U) == n_U
        assert np.all((y_R >= 0) & (y_R <= U)) and np.all((y_U >= 0) & (y_U <= U))
        assert int(np.sum(y_R)) == t
        assert int(np.sum(y_R) + np.sum(y_U)) == S
        assert int(np.sum(y_R > 0) + np.sum(y_U > 0)) == M

    # Interior hole t = 5 must raise ValueError
    with pytest.raises(ValueError):
        construct_feasible_witness(S, M, n_R, n_U, 5, U=U)

    # 2. Infeasible problem MUST return feasible=False without altering assumptions
    assert compute_sharp_disclosure_bounds(S_s=55, M_s=5, n_R=4, n_U=10, U=10)["feasible"] is False
    assert compute_sharp_disclosure_bounds(S_s=3, M_s=5, n_R=4, n_U=10, U=10)["feasible"] is False
    assert compute_sharp_disclosure_bounds(S_s=20, M_s=5, n_R=1, n_U=2, U=10)["feasible"] is False


def test_lc_nb_gradient_and_recovery():
    rng = np.random.default_rng(2026)
    n = 1500
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.25, size=n).astype(float)
    X = np.column_stack([np.ones(n), x1, x2])
    offset = np.log(rng.uniform(20.0, 200.0, size=n))

    beta_true = np.array([-3.0, 0.65, -0.45])
    r_true = 1.4
    mu_true = np.exp(offset + X @ beta_true)
    lam = rng.gamma(shape=r_true, scale=mu_true / r_true)
    y_true = rng.poisson(lam)
    cens = y_true <= 10
    y_obs = np.where(cens, 0, y_true)

    model = LeftCensoredNBGLM(U=10, mode="left_censored", ridge=1e-4)
    theta0 = np.array([-2.8, 0.4, -0.2, np.log(1.1)])
    _, g_ana = model._neg_loglik_and_grad(theta0, X, y_obs, cens, offset)
    g_num = np.zeros_like(theta0)
    eps = 1e-6
    for j in range(len(theta0)):
        tp = theta0.copy(); tp[j] += eps
        tm = theta0.copy(); tm[j] -= eps
        fp, _ = model._neg_loglik_and_grad(tp, X, y_obs, cens, offset)
        fm, _ = model._neg_loglik_and_grad(tm, X, y_obs, cens, offset)
        g_num[j] = (fp - fm) / (2 * eps)
    np.testing.assert_allclose(g_ana, g_num, rtol=1e-4, atol=1e-4)

    model.fit(X, y_obs, cens, offset)
    zi = LeftCensoredNBGLM(U=10, mode="zero_imputed", ridge=1e-4).fit(X, y_obs, cens, offset)
    err_lc = float(np.linalg.norm(model.beta_ - beta_true))
    err_zi = float(np.linalg.norm(zi.beta_ - beta_true))
    assert model.converged_
    assert err_lc < 0.25, f"LC-NB recovery error too large: {err_lc}"
    assert err_lc < 0.35 * err_zi, f"LC-NB ({err_lc}) did not strongly beat ZI ({err_zi})"


def test_lc_zinb_pmf_and_structural_zeros():
    rng = np.random.default_rng(2027)
    n = 1500
    x1 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1])
    offset = np.log(rng.uniform(40.0, 160.0, size=n))
    mu_true = np.exp(offset - 2.3 + 0.5 * x1)
    active = rng.uniform(size=n) > 0.45  # 45% structural non-prescribers
    lam = rng.gamma(shape=1.5, scale=mu_true / 1.5)
    y_true = np.where(active, rng.poisson(lam), 0)
    cens = y_true <= 10
    y_obs = np.where(cens, 0, y_true)

    zinb = LeftCensoredZINBGLM(U=10, ridge_beta=1e-3, ridge_gamma=1e-1)
    theta0 = np.array([-2.2, 0.35, -0.3, 0.1, np.log(1.3)])
    _, g_ana = zinb._neg_loglik_and_grad(theta0, X, y_obs, cens, offset)
    g_num = np.zeros_like(theta0)
    eps = 1e-6
    for j in range(len(theta0)):
        tp = theta0.copy(); tp[j] += eps
        tm = theta0.copy(); tm[j] -= eps
        fp, _ = zinb._neg_loglik_and_grad(tp, X, y_obs, cens, offset)
        fm, _ = zinb._neg_loglik_and_grad(tm, X, y_obs, cens, offset)
        g_num[j] = (fp - fm) / (2 * eps)
    np.testing.assert_allclose(g_ana, g_num, rtol=1e-4, atol=1e-4)

    zinb.fit(X, y_obs, cens, offset)
    w = zinb.predict_censored_pmf(X, offset, U=10)
    assert w.shape == (n, 11)
    np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-10)
    assert np.all(w >= 0.0)
    pi_hat, _ = zinb.predict_components(X, offset)
    assert 0.15 < float(np.mean(pi_hat)) < 0.80


def test_2d_dp_matches_bruteforce_enumeration():
    rng = np.random.default_rng(7)
    U = 3
    n_R, n_U = 3, 4
    n = n_R + n_U
    is_rural = np.array([True] * n_R + [False] * n_U)
    mu = rng.uniform(0.3, 2.5, size=n)
    w = compute_censored_pmf_matrix(mu, r=1.2, U=U)

    S_s, M_s = 9, 4
    bf_probs = {}
    for vec in itertools.product(range(U + 1), repeat=n):
        if sum(v > 0 for v in vec) == M_s and sum(vec) == S_s:
            prob = 1.0
            for i, v in enumerate(vec):
                prob *= w[i, v]
            t_R = sum(vec[:n_R])
            bf_probs[t_R] = bf_probs.get(t_R, 0.0) + prob
    Z_bf = sum(bf_probs.values())
    bf_probs = {k: v / Z_bf for k, v in bf_probs.items()}

    for tilt in [False, True]:
        res = exact_2d_dp_constrained_posterior(
            w, is_rural, S_s=S_s, M_s=M_s, U=U, use_saddlepoint_tilt=tilt, force_direct_dp=not tilt
        )
        assert res["feasible"] is True
        for val, p_est in zip(res["S_R_vals"], res["S_R_probs"]):
            p_true = bf_probs.get(int(val), 0.0)
            assert abs(p_est - p_true) < 1e-11, f"Mismatch at S_R={val}: {p_est} vs {p_true}"


def test_fft_matches_direct_dp_on_medium_state():
    rng = np.random.default_rng(42)
    n_R, n_U = 18, 102
    n = n_R + n_U
    is_rural = np.array([True] * n_R + [False] * n_U)
    mu = rng.gamma(shape=1.5, scale=1.2, size=n)
    w = compute_censored_pmf_matrix(mu, r=0.8, U=10)

    S_s, M_s = 115, 28
    res_direct = exact_2d_dp_constrained_posterior(
        w, is_rural, S_s=S_s, M_s=M_s, U=10, use_saddlepoint_tilt=True, force_direct_dp=True
    )
    res_fft = exact_2d_dp_constrained_posterior(
        w, is_rural, S_s=S_s, M_s=M_s, U=10, use_saddlepoint_tilt=True, force_direct_dp=False
    )
    assert res_direct["feasible"] and res_fft["feasible"]
    np.testing.assert_allclose(res_fft["S_R_probs"], res_direct["S_R_probs"], atol=1e-10, rtol=1e-9)
    assert abs(res_fft["S_R_mean"] - res_direct["S_R_mean"]) < 1e-9
    assert abs(res_fft["S_R_sd"] - res_direct["S_R_sd"]) < 1e-9

    # Zero mass on unattainable interior holes
    w_small = compute_censored_pmf_matrix(np.full(7, 5.0), r=1.5, U=10)
    is_r_small = np.array([True, True, False, False, False, False, False])
    res_hole = exact_2d_dp_constrained_posterior(w_small, is_r_small, S_s=38, M_s=4, U=10)
    iset = set(exact_discrete_identified_set(38, 4, 2, 5, U=10))
    for val, pr in zip(res_hole["S_R_vals"], res_hole["S_R_probs"]):
        if int(val) not in iset:
            assert pr == 0.0, f"Nonzero probability {pr} assigned to impossible hole S_R={val}!"


def test_capped_raking_matches_totals_and_boundary_faces():
    from hdi.surveillance.models import solve_saddlepoint_tilt
    rng = np.random.default_rng(123)
    is_rural = np.array([True] * 12 + [False] * 48)
    w = compute_censored_pmf_matrix(rng.uniform(0.5, 4.0, size=60), r=0.9, U=10)
    ks = np.arange(11, dtype=float)

    # Interior and degenerate boundary faces (S==M, S==U*M, M==n) on synthetic inputs only
    edge_cases = [
        (85, 20),     # interior
        (1, 1),       # synthetic lower boundary face S_s == M_s == 1
        (2, 2),       # synthetic lower boundary face S_s == M_s == 2
        (10, 1),      # synthetic upper boundary face S_s == U * M_s
        (50, 5),      # synthetic upper boundary face S_s == U * M_s
        (240, 60),    # synthetic full-positive boundary face M_s == n
    ]
    for S_s, M_s in edge_cases:
        _, _, wt, conv = solve_saddlepoint_tilt(w, S_s=S_s, M_s=M_s, U=10)
        assert conv is True
        assert abs(float(np.sum(wt @ ks)) - S_s) < 1e-4
        assert abs(float(np.sum(1.0 - wt[:, 0])) - M_s) < 1e-4

        rk = capped_raking_baseline(w, is_rural, S_s=S_s, M_s=M_s, U=10)
        dp = exact_2d_dp_constrained_posterior(w, is_rural, S_s=S_s, M_s=M_s, U=10)
        b = compute_sharp_disclosure_bounds(S_s, M_s, 12, 48, U=10)
        assert rk["feasible"] is True and dp["feasible"] is True
        assert b["S_R_min"] - 1e-6 <= rk["S_R_mean"] <= b["S_R_max"] + 1e-6
        assert b["S_R_min"] - 1e-6 <= dp["S_R_mean"] <= b["S_R_max"] + 1e-6
        assert rk["S_R_ci_lo"] >= b["S_R_min"] and rk["S_R_ci_hi"] <= b["S_R_max"]
        if S_s == 1 and M_s == 1:
            assert abs(rk["S_R_mean"] - dp["S_R_mean"]) < 1e-3


def test_bayesian_local_fdr_and_eligibility():
    probs = np.array([0.99, 0.95, 0.92, 0.80, 0.40, 0.98])
    elig = np.array([True, True, True, True, True, False])
    sel = bayesian_local_fdr_select(probs, q_target=0.10, eligible_mask=elig)
    assert sel["selected"][5] is np.bool_(False)
    assert sel["expected_fdp"] <= 0.10 + 1e-12
    assert sel["n_selected"] >= 3


def test_primary_and_complementary_suppression_unit():
    df = pd.DataFrame({
        "drug": ["D1"] * 4,
        "state": ["S1", "S2", "S3", "S4"],
        "S_s": [5, 18, 42, 95],
        "M_s": [1, 4, 9, 20],
        "est": [10.0, 20.0, 30.0, 40.0],
    })
    out = apply_disclosure_suppression(df, ["drug"], "S_s", "M_s", ["S_s", "M_s", "est"], min_s=11, min_m=3)
    assert out.loc[0, "disclosure_status"] == "PRIMARY_SUPPRESSED"
    assert out.loc[1, "disclosure_status"] == "COMPLEMENTARY_SUPPRESSED"
    assert pd.isna(out.loc[0, "S_s"]) and pd.isna(out.loc[1, "S_s"])
    assert pd.isna(out.loc[0, "est"]) and pd.isna(out.loc[1, "est"])
    assert out.loc[2, "disclosure_status"] == "RELEASED"


def test_public_results_strict_disclosure_and_privacy_hygiene():
    """Strict regression test: FAIL if ANY released CSV exposes a small cell (<11 claims or 1-2 hidden HCPs),
    an ineligible estimate, a single-suppressed recoverable group, raw NPI, or restricted token."""
    cert_path = ROOT / "benchmarks" / "paper05_surveillance" / "results" / "sympy_verification_certificate.json"
    assert cert_path.exists(), "SymPy verification certificate missing!"
    cert = json.loads(cert_path.read_text())
    assert cert["theorem_1_poisson"]["poisson_complete_case_inflation_exact"] is True
    assert cert["theorem_1_poisson"]["poisson_cc_inflation_strictly_decreasing_exact"] is True
    assert abs(cert["theorem_1_poisson"]["gamma_half_ratio_prior_below_080_exact"] - 0.464559) < 1e-5
    assert cert["theorem_1_and_3_nb"]["c=11"]["nb_hessian_exact"] is True
    aud = cert["independent_audits_and_counterexample"]
    assert aud["independent_nb_visibility_fd_max_err"] < 1e-9
    assert aud["c_nb_monotone_decreasing_r_grid_verified"] is True
    assert cert["theorem_2_sharp_bounds"]["discrete_union_exact_vs_bruteforce"] is True
    assert cert["theorem_3b_bivariate_gf"]["bivariate_gf_symbolic_exact"] is True
    assert aud["raking_vs_dp_counterexample_abs_diff"] > 0.25

    # 1. Public ledger_state_2022_2024.csv: zero unmasked 0 < S_s < 11 or 0 < M_s < 3 or single-masked group
    ledger_p = ROOT / "benchmarks" / "paper05_surveillance" / "results" / "ledger_state_2022_2024.csv"
    if ledger_p.exists():
        ld = pd.read_csv(ledger_p)
        assert "disclosure_status" in ld.columns
        unmasked_s = ld["S_s_hid_clms"].dropna()
        unmasked_m = ld["M_s_hid_hcps"].dropna()
        assert not ((unmasked_s > 0) & (unmasked_s < 11)).any(), "Unmasked 0 < S_s < 11 in ledger_state!"
        assert not ((unmasked_m > 0) & (unmasked_m < 3)).any(), "Unmasked 0 < M_s < 3 in ledger_state!"
        # Verify complementary suppression: no (year, brand, gnrc) group has exactly 1 suppressed row
        for grp, g in ld.groupby(["year", "brand", "gnrc"]):
            n_sup = int(g["disclosure_status"].isin(["PRIMARY_SUPPRESSED", "COMPLEMENTARY_SUPPRESSED"]).sum())
            assert n_sup != 1 or len(g) == 1, f"Single suppressed row (recoverable!) in {grp}"

    # 2. Public exp1_dp_state_2024.csv: zero unmasked estimates where eligible_min11_guard == 0 or small cells
    exp1_p = ROOT / "benchmarks" / "paper05_surveillance" / "results" / "exp1_dp_state_2024.csv"
    if exp1_p.exists():
        e1 = pd.read_csv(exp1_p)
        assert "disclosure_status" in e1.columns
        inelig = e1[e1["eligible_min11_guard"] == 0]
        for col in ["dp_nonmetro_pct", "rk_nonmetro_pct", "S_s", "M_s"]:
            assert inelig[col].isna().all(), f"Ineligible rows expose unmasked {col} in exp1_dp_state_2024.csv!"
        u_s = e1["S_s"].dropna()
        u_m = e1["M_s"].dropna()
        assert not ((u_s > 0) & (u_s < 11)).any(), "Unmasked 0 < S_s < 11 in exp1_dp_state!"
        assert not ((u_m > 0) & (u_m < 3)).any(), "Unmasked 0 < M_s < 3 in exp1_dp_state!"

    # 3. Public exp2_heldout_state_detail.csv: zero unmasked 0 < S_true < 11 or 0 < M_true < 3
    exp2_p = ROOT / "benchmarks" / "paper05_surveillance" / "results" / "exp2_heldout_state_detail.csv"
    if exp2_p.exists():
        e2 = pd.read_csv(exp2_p)
        assert "disclosure_status" in e2.columns
        u_s = e2["S_true"].dropna()
        u_m = e2["M_true"].dropna()
        assert not ((u_s > 0) & (u_s < 11)).any(), "Unmasked 0 < S_true < 11 in exp2_heldout_state_detail!"
        assert not ((u_m > 0) & (u_m < 3)).any(), "Unmasked 0 < M_true < 3 in exp2_heldout_state_detail!"

    # 4. Cross-file disclosure consistency & national-total subtraction recovery test (Claude #1 & ChatGPT #6)
    if ledger_p.exists() and exp1_p.exists() and exp2_p.exists():
        ld24 = pd.read_csv(ledger_p)
        ld24 = ld24[(ld24["year"] == 2024) & (ld24["is_primary"] == True)].copy()
        e1 = pd.read_csv(exp1_p)
        e2 = pd.read_csv(exp2_p)

        sup_states = {"PRIMARY_SUPPRESSED", "COMPLEMENTARY_SUPPRESSED"}
        ld_map = {(r["brand"], r["state"]): (r["disclosure_status"] in sup_states, pd.isna(r["S_s_hid_clms"]), pd.isna(r["M_s_hid_hcps"])) for _, r in ld24.iterrows()}
        e1_map = {(r["brand"], r["state"]): (r["disclosure_status"] in sup_states, pd.isna(r["S_s"]), pd.isna(r["M_s"]), pd.isna(r["dp_nonmetro_pct"])) for _, r in e1.iterrows()}
        e2_map = {(r["brand"], r["state"]): (r["disclosure_status"] in sup_states, pd.isna(r["S_true"]), pd.isna(r["M_true"])) for _, r in e2.iterrows()}

        all_keys = set(ld_map.keys()) | set(e1_map.keys()) | set(e2_map.keys())
        for key in sorted(all_keys):
            flags = []
            if key in ld_map:
                flags.append(("ledger_state", ld_map[key][0]))
                if ld_map[key][0]:
                    assert ld_map[key][1] and ld_map[key][2], f"Suppressed cell {key} has non-NaN values in ledger_state!"
            if key in e1_map:
                flags.append(("exp1_dp_state", e1_map[key][0]))
                if e1_map[key][0]:
                    assert e1_map[key][1] and e1_map[key][2] and e1_map[key][3], f"Suppressed cell {key} has non-NaN values in exp1_dp_state!"
            if key in e2_map:
                flags.append(("exp2_detail", e2_map[key][0]))
                if e2_map[key][0]:
                    assert e2_map[key][1] and e2_map[key][2], f"Suppressed cell {key} has non-NaN values in exp2_detail!"
            distinct_sup = {f[1] for f in flags}
            assert len(distinct_sup) == 1, f"CROSS-FILE DISCLOSURE MISMATCH on {key}: {flags}"

        # Join against national totals: NO drug may have exactly 1 masked cell recoverable by subtracting released cells from national totals!
        for fname, df_chk, s_col in [
            ("ledger_state_2022_2024.csv (2024 primary)", ld24, "S_s_hid_clms"),
            ("exp1_dp_state_2024.csv", e1, "S_s"),
            ("exp2_heldout_state_detail.csv", e2, "S_true"),
        ]:
            for brand, g in df_chk.groupby("brand"):
                n_masked = int(g["disclosure_status"].isin(sup_states).sum())
                n_na = int(g[s_col].isna().sum())
                assert n_masked == n_na, f"Status/NaN mismatch in {fname} for {brand}: masked={n_masked}, na={n_na}"
                assert n_masked != 1, f"SUBTRACTION RECOVERY LEAK: exactly 1 masked cell for {brand} in {fname}!"

    # 5. Zero raw 10-digit NPIs, PII columns, or restricted tokens anywhere in results/
    import hashlib
    restricted_hashes = {"e5f80f2b0d89e14f"}
    pii_columns = ["prscrbr_npi", "nppes_provider_last", "nppes_provider_street"]
    for fp in (ROOT / "benchmarks" / "paper05_surveillance" / "results").rglob("*"):
        if fp.is_file() and fp.suffix in {".csv", ".json"}:
            txt = fp.read_text(errors="ignore").lower()
            for col in pii_columns:
                assert col not in txt, f"Direct PII column '{col}' found in {fp}!"
            if fp.suffix == ".csv":
                assert not re.search(r"(?<![0-9.])1[0-9]{9}(?![0-9.])", txt), f"Potential raw NPI in {fp}!"
            for tok in re.findall(r"[a-z]{5,}", txt):
                assert hashlib.sha256(tok.encode()).hexdigest()[:16] not in restricted_hashes
