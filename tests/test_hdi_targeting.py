"""Automated verification, mathematical, algorithmic, and data-governance test suite for hdi.targeting (v0.2.0).

Verifies:
1. Proposition 1 non-identifiability and Theorem 1 exact MNAR attenuation identity.
2. Theorem 2 binary-outcome-feasible sharp partial-identification bounds (unclipped [0, 1] feasibility + empty set on incompatible priors).
3. Bit-for-bit equality of jin_candes_2026_wcs against an independent brute-force Eq. (6) reference AND oracle finite-sample FDR control.
4. Deterministic LOAO blend selection for ExactMNARHybridUpliftV2.
5. Public CMS v3 pseudonymized benchmark dataset integrity (12,434 providers, 39,420 linked Open Payments records, zero direct PII).
6. Repository governance check: zero manuscript/preprint DOCX or PDF files leaked into the public software repo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hdi.targeting import (
    ColdStartV2Config,
    ExactMNARHybridUpliftV2,
    compute_mnar_attenuation_factor,
    compute_mnar_partial_id_bounds,
    generate_coldstart_ecosystem_v2,
    jin_candes_2026_wcs,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
P4_DATA = REPO_ROOT / "benchmarks" / "paper04_targeting" / "data"


def _jin_candes_2026_wcs_reference(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    w_cal: np.ndarray,
    s_test: np.ndarray,
    w_test: np.ndarray,
    c0: float,
    q_fdr: float,
    seed: int = 42,
) -> np.ndarray:
    """Independent brute-force O(m^2) reference implementation of Jin & Candes (2026, Biometrika, Eq. 6 & Alg. 1)."""
    n_cal = len(s_cal)
    m = len(s_test)
    w_cal_sum = float(np.sum(w_cal))
    null_cal = (y_cal <= c0)

    p = np.zeros(m, dtype=float)
    for j in range(m):
        num = sum(w_cal[i] for i in range(n_cal) if null_cal[i] and s_cal[i] >= s_test[j])
        p[j] = (num + w_test[j]) / (w_cal_sum + w_test[j])

    R = np.zeros(m, dtype=int)
    for j in range(m):
        aux = np.zeros(m, dtype=float)
        denom_j = w_cal_sum + w_test[j]
        for l in range(m):
            if l == j:
                aux[l] = 0.0
            else:
                num_l = sum(w_cal[i] for i in range(n_cal) if null_cal[i] and s_cal[i] >= s_test[l])
                add_jl = w_test[j] if s_test[j] > s_test[l] else 0.0
                aux[l] = (num_l + add_jl) / denom_j
        aux_s = np.sort(aux)
        k_bh = 0
        for rank in range(1, m + 1):
            if aux_s[rank - 1] <= q_fdr * rank / float(m):
                k_bh = rank
        R[j] = k_bh

    S0 = np.array([j for j in range(m) if R[j] > 0 and p[j] <= q_fdr * R[j] / float(m)], dtype=int)
    if len(S0) == 0:
        return np.array([], dtype=int)

    rng = np.random.default_rng(seed + 31415)
    xi = rng.uniform(0.0, 1.0, size=len(S0))
    scaled = xi * R[S0]
    r_star = 0
    for r in range(1, len(S0) + 1):
        if int(np.sum(scaled <= r)) >= r:
            r_star = r
    if r_star == 0:
        return np.array([], dtype=int)
    return S0[scaled <= r_star]


def test_proposition1_non_identifiability_and_theorem1_identity():
    """Verify Proposition 1 (same p_Z yields distinct kappa) and exact Theorem 1 attenuation identity."""
    pz = np.array([0.13])
    k_a = compute_mnar_attenuation_factor(pz, np.array([0.325]), eps=0.0, e_max=0.95, kappa_min=0.01)[0]
    k_b = compute_mnar_attenuation_factor(pz, np.array([0.200]), eps=0.0, e_max=0.95, kappa_min=0.01)[0]
    assert np.isclose(k_a, (1.0 - 0.40) / (1.0 - 0.13), atol=1e-6)
    assert np.isclose(k_b, (1.0 - 0.65) / (1.0 - 0.13), atol=1e-6)
    assert k_a > k_b + 0.25

    rng = np.random.default_rng(7)
    n = 150000
    e, rho, eps, tau = 0.45, 0.30, 0.02, 0.20
    W = rng.binomial(1, e, size=n)
    R = rng.binomial(1, rho, size=n)
    F = rng.binomial(1, eps, size=n)
    Z = np.where(W == 1, R, F)
    Y = rng.binomial(1, 0.25 + tau * W, size=n)
    tau_proxy_emp = Y[Z == 1].mean() - Y[Z == 0].mean()
    pz_emp = Z.mean()
    kappa_exact = compute_mnar_attenuation_factor(
        np.array([pz_emp]), np.array([rho]), eps=eps, e_max=0.95, kappa_min=0.01
    )[0]
    assert abs(tau_proxy_emp / kappa_exact - tau) < 0.015


def test_theorem2_sharp_bounds_empty_set_and_unclipped_feasibility():
    """Verify Theorem 2 containment, unclipped [0, 1] feasibility, and strict empty set on incompatible priors."""
    e_true = np.array([0.30, 0.45, 0.60])
    rho_true = np.array([0.25, 0.30, 0.40])
    eps_true = 0.015
    mu0_true = np.array([0.15, 0.20, 0.10])
    tau_true = np.array([0.12, 0.18, 0.24])
    pz = rho_true * e_true + eps_true * (1.0 - e_true)
    q1 = (rho_true * e_true) / pz
    q0 = ((1.0 - rho_true) * e_true) / (1.0 - pz)
    p1 = mu0_true + q1 * tau_true
    p0 = mu0_true + q0 * tau_true
    tau_proxy = p1 - p0

    bnds = compute_mnar_partial_id_bounds(
        tau_proxy=tau_proxy,
        pz_hat=pz,
        rho_low=rho_true * 0.80,
        rho_high=rho_true * 1.25,
        eps_max=0.025,
        e_max=1.0,
        kappa_min=0.0,
        p1_hat=p1,
        p0_hat=p0,
    )
    assert np.all(bnds["feasible_mask"])
    assert np.all(bnds["tau_L"] <= tau_true + 1e-6)
    assert np.all(bnds["tau_U"] >= tau_true - 1e-6)
    assert np.all(bnds["tau_U"] >= bnds["tau_L"])
    assert np.all((bnds["mu0_unclipped"] >= -1e-9) & (bnds["mu0_unclipped"] <= 1.0 + 1e-9))
    assert np.all((bnds["mu1_unclipped"] >= -1e-9) & (bnds["mu1_unclipped"] <= 1.0 + 1e-9))

    incomp = compute_mnar_partial_id_bounds(
        tau_proxy=np.array([0.0467 - 0.0123]),
        pz_hat=np.array([0.1825]),
        rho_low=np.array([0.20]),
        rho_high=np.array([0.40]),
        eps_max=0.005,
        e_max=1.0,
        kappa_min=0.0,
        p1_hat=np.array([0.0467]),
        p0_hat=np.array([0.0123]),
    )
    assert incomp["prior_inconsistent"][0] == 1.0
    assert not incomp["feasible_mask"][0]
    assert np.isnan(incomp["tau_L"][0]) and np.isnan(incomp["tau_U"][0])
    assert np.isfinite(incomp["tau_L_relaxed"][0]) and np.isfinite(incomp["tau_U_relaxed"][0])
    assert incomp["tau_U_relaxed"][0] <= 0.050


def test_jin_candes_2026_wcs_matches_reference_eq6_and_controls_oracle_fdr():
    """Verify exact bit-for-bit equality against Eq. (6) reference AND oracle-weight finite-sample FDR <= q."""
    rng = np.random.default_rng(2026)
    n_cal, m = 45, 35
    s_cal = rng.normal(0.0, 1.0, size=n_cal)
    y_cal = s_cal + rng.normal(0.0, 0.5, size=n_cal)
    w_cal = rng.uniform(0.3, 3.0, size=n_cal)
    s_test = rng.normal(0.5, 1.0, size=m)
    w_test = rng.uniform(0.3, 3.0, size=m)

    X_dummy_cal = np.zeros((n_cal, 2))
    X_dummy_test = np.zeros((m, 2))
    for q_fdr in [0.10, 0.20, 0.35]:
        ref_idx = _jin_candes_2026_wcs_reference(s_cal, y_cal, w_cal, s_test, w_test, c0=0.5, q_fdr=q_fdr, seed=19)
        fast_out = jin_candes_2026_wcs(
            X_cal=X_dummy_cal,
            eiv_hat_cal=s_cal,
            eiv_eval_cal=y_cal,
            X_test=X_dummy_test,
            eiv_hat_test=s_test,
            c0=0.5,
            q_fdr=q_fdr,
            k_cap=m,
            weighted=True,
            use_heterogeneous_pruning=True,
            oracle_weights=(w_cal, w_test),
            seed=19,
        )
        assert np.array_equal(np.sort(fast_out["uncapped_idx"]), np.sort(ref_idx))

    fdrs = []
    q_target = 0.20
    for trial in range(120):
        rt = np.random.default_rng(500 + trial)
        x_c = rt.normal(0.0, 1.0, size=120)
        x_t = rt.normal(0.6, 1.0, size=40)
        wc = np.exp(0.6 * x_c - 0.18)
        wt = np.exp(0.6 * x_t - 0.18)
        y_c = 0.7 * x_c + rt.normal(0.0, 0.6, size=120)
        y_t = 0.7 * x_t + rt.normal(0.0, 0.6, size=40)
        out = jin_candes_2026_wcs(
            X_cal=x_c[:, None],
            eiv_hat_cal=x_c,
            eiv_eval_cal=y_c,
            X_test=x_t[:, None],
            eiv_hat_test=x_t,
            c0=0.4,
            q_fdr=q_target,
            k_cap=40,
            weighted=True,
            use_heterogeneous_pruning=True,
            oracle_weights=(wc, wt),
            seed=trial,
        )
        sel = out["uncapped_idx"]
        fdrs.append(float(np.mean(y_t[sel] <= 0.4)) if len(sel) > 0 else 0.0)
    assert float(np.mean(fdrs)) <= q_target + 0.025


def test_loao_blend_determinism():
    """Verify LOAO blend alpha is deterministic and bounded in [0, 1]."""
    cfg = ColdStartV2Config(n_hcp_per_analog=350, n_hcp_target=400, seed=11)
    eco = generate_coldstart_ecosystem_v2(cfg)
    w = np.array([0.4, 0.3, 0.2, 0.1])
    mod1 = ExactMNARHybridUpliftV2(use_mnar_correction=True, seed=11).fit(eco["analogs"], w, 0.08, 0.32)
    mod2 = ExactMNARHybridUpliftV2(use_mnar_correction=True, seed=11).fit(eco["analogs"], w, 0.08, 0.32)
    assert 0.0 <= mod1.blend_alpha <= 1.0
    assert np.isclose(mod1.blend_alpha, mod2.blend_alpha)


def test_cms_v3_dataset_integrity_and_no_manuscript_leak():
    """Verify pseudonymized CMS v3 dataset (12,434 providers, 39,420 linked Open Payments) and zero manuscript files."""
    csv_v3 = P4_DATA / "cms_2022_2024_oncology_v3_anonymized.csv"
    assert csv_v3.exists(), f"Missing CMS benchmark table: {csv_v3}"
    df = pd.read_csv(csv_v3)
    assert len(df) == 12434
    forbidden_cols = {"npi", "prscrbr_npi", "first_name", "last_name", "city", "zip", "address", "street"}
    assert {c.lower() for c in df.columns}.isdisjoint(forbidden_cols)
    assert all(str(x).startswith("HCP_") for x in df["anon_hcp_id"].head(50))
    op_cnt_cols = [c for c in df.columns if c.startswith("op") and c.endswith("_cnt") and ("_A" in c or "_T" in c)]
    assert int(df[op_cnt_cols].sum().sum()) == 39420

    # Ensure zero unpublished manuscript/preprint DOCX or PDF files exist inside the public software repo
    leaked_docs = [
        p.relative_to(REPO_ROOT)
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and ".git" not in p.parts and p.suffix.lower() in {".docx", ".pdf"}
    ]
    assert not leaked_docs, f"Manuscript/PDF files must not be committed to software repo: {leaked_docs}"
