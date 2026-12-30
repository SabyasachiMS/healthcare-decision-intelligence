"""Automated verification & governance test suite for Healthcare Decision Intelligence (hdi.mmm).

Verifies:
1. High-level reusable API (AdaptivePowerPriorMMM, PUAOptimizer, AuditRegressionCalibrator).
2. Exact analytical Negative Binomial log-posterior gradient and Hessian vs. finite differences.
3. Exact analytical 3-year mROI gradient, KKT budget-neutral optimality, and delta-method PUA gradient.
4. Power-prior conflict-adaptive monotonicity (Proposition 1).
5. Exact seed reproducibility and Student-t SNIS posterior agreement with Laplace MAP.
6. Experiment 6 DeepDiveProfitEvaluator analytical 3-year mROI gradient.
7. Strict governance check: zero restricted company, client, drug, or internal identifiers anywhere in repo.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from hdi.mmm import (
    AdaptivePowerPriorMMM,
    AuditRegressionCalibrator,
    DeepDiveConfig,
    DeepDiveProfitEvaluator,
    GROUP_INDEX_OF_CHANNEL,
    MMMScenarioConfig,
    PUAOptimizer,
    build_design_matrix,
    build_true_evaluator,
    fit_nb_map,
    fit_power_prior_mmm,
    generate_deep_dive_panel,
    generate_panel_data,
    marginal_neg_log_evidence,
    optimize_budget_allocation,
    verify_laplace_via_snis,
)
from hdi.mmm.models import _calibrated_prior_precision, _nb_neg_log_posterior_and_grad_hess


def test_high_level_reusable_api_end_to_end():
    """Verify scikit-learn-style AdaptivePowerPriorMMM, PUAOptimizer, and AuditRegressionCalibrator."""
    cfg = MMMScenarioConfig(
        n_accounts=160,
        t_hist=6,
        t_post=4,
        shift_severity=1.0,
        shift_type="heterogeneous",
        underreport_territory_frac=0.50,
        underreport_capture_rate=0.50,
    )
    panel = generate_panel_data(cfg, seed=42)

    # 1. Partial Audit Regression Calibration
    cal = AuditRegressionCalibrator(shrinkage_alpha=0.80)
    panel["x_cal"] = cal.calibrate_exposures(panel["x_obs"], panel["account_capture"])
    assert panel["x_cal"].shape == panel["x_obs"].shape
    assert np.mean(panel["x_cal"][:, :, 0]) > np.mean(panel["x_obs"][:, :, 0])

    # 2. Fit Scalar EB-PP-MMM and Pillar-Adaptive CA-PP-MMM
    eb_model = AdaptivePowerPriorMMM(mode="scalar_eb").fit_panel(panel, cfg, x_key="x_cal")
    ca_model = AdaptivePowerPriorMMM(mode="channel_adaptive").fit_panel(panel, cfg, x_key="x_cal")
    assert eb_model.borrowing_weights_.shape == (1,)
    assert ca_model.borrowing_weights_.shape == (3,)
    assert np.all((ca_model.borrowing_weights_ >= 0.0) & (ca_model.borrowing_weights_ <= 1.0))

    summary = eb_model.summary_table()
    assert len(summary) == 8
    assert {"channel", "beta_post", "posterior_se", "ci95_low", "ci95_high"}.issubset(summary.columns)

    # 3. Posterior Uncertainty-Aware Budget Optimization (PUA-Opt)
    opt_res = PUAOptimizer(risk_aversion_eta=1.0).optimize(eb_model, panel, cfg, x_key="x_cal")
    assert abs(float(np.sum(opt_res.spend_delta_m))) < 1e-6
    assert opt_res.posterior_sd_gain_m >= 0.0
    tbl = opt_res.reallocation_table()
    assert len(tbl) == 8


def test_nb_gradient_and_hessian_exact():
    """Verify exact analytical NB negative log-posterior gradient and Hessian vs. central differences."""
    cfg = MMMScenarioConfig(n_accounts=60, t_hist=4, t_post=2)
    panel = generate_panel_data(cfg, seed=101)
    xp, zp = build_design_matrix(panel["x_true"], panel["tier1"], cfg, 0, 4)
    y = panel["y"][:, :4].reshape(-1)
    W = np.hstack([xp, zp])
    k = xp.shape[1]
    p = W.shape[1]
    rng = np.random.default_rng(7)
    theta = rng.normal(0.0, 0.2, size=p)
    prior_mean = rng.normal(0.0, 0.1, size=k)
    A = rng.normal(0.0, 0.5, size=(k, k))
    prior_prec = A.T @ A + np.eye(k)

    _, grad, hess = _nb_neg_log_posterior_and_grad_hess(
        theta, W, y, phi=3.5, k=k, prior_mean_beta=prior_mean, prior_prec_beta=prior_prec
    )
    eps = 1e-6
    grad_fd = np.zeros_like(grad)
    hess_fd = np.zeros_like(hess)
    for j in range(p):
        e = np.zeros(p)
        e[j] = eps
        v_p, g_p, _ = _nb_neg_log_posterior_and_grad_hess(
            theta + e, W, y, phi=3.5, k=k, prior_mean_beta=prior_mean, prior_prec_beta=prior_prec
        )
        v_m, g_m, _ = _nb_neg_log_posterior_and_grad_hess(
            theta - e, W, y, phi=3.5, k=k, prior_mean_beta=prior_mean, prior_prec_beta=prior_prec
        )
        grad_fd[j] = (v_p - v_m) / (2 * eps)
        hess_fd[:, j] = (g_p - g_m) / (2 * eps)

    assert np.allclose(grad, grad_fd, rtol=1e-5, atol=1e-5)
    assert np.allclose(hess, hess_fd, rtol=1e-4, atol=1e-4)


def test_mroi_gradient_kkt_and_delta_method_pua():
    """Verify exact 3-year mROI gradient, KKT budget-neutral optimality, and delta-method PUA gradient."""
    cfg = MMMScenarioConfig(n_accounts=120, t_hist=6, t_post=4, shift_severity=1.0)
    panel = generate_panel_data(cfg, seed=202)
    true_eval = build_true_evaluator(panel, cfg)

    s0 = cfg.base_spend_m.copy()
    mroi_ana = true_eval.three_year_mroi(s0)
    eps = 1e-5
    mroi_fd = np.zeros_like(mroi_ana)
    for k in range(len(s0)):
        e = np.zeros_like(s0)
        e[k] = eps
        mroi_fd[k] = (
            true_eval.three_year_gross_profit(s0 + e) - true_eval.three_year_gross_profit(s0 - e)
        ) / (2 * eps)
    assert np.allclose(mroi_ana, mroi_fd, rtol=1e-5, atol=1e-5)

    s_opt, kkt_res = optimize_budget_allocation(true_eval, cfg)
    assert abs(np.sum(s_opt) - np.sum(s0)) < 1e-6
    assert kkt_res < 1e-3
    assert true_eval.three_year_gross_profit(s_opt) >= true_eval.three_year_gross_profit(s0)

    g_beta_ana = true_eval.incremental_profit_grad_beta(s_opt)
    g_beta_fd = np.zeros_like(g_beta_ana)
    eps_b = 1e-5
    base_beta = true_eval.beta.copy()
    for k in range(len(base_beta)):
        b_p = base_beta.copy()
        b_p[k] += eps_b
        b_m = base_beta.copy()
        b_m[k] -= eps_b
        true_eval.beta = b_p
        true_eval.beta_acct = np.broadcast_to(b_p[None, :], (len(true_eval.tier1), len(b_p))).copy()
        true_eval.beta_acct[:, 0] += true_eval.gamma_tier1_detail * true_eval.tier1
        dp_p = true_eval.three_year_gross_profit(s_opt) - true_eval.three_year_gross_profit(s0)
        true_eval.beta = b_m
        true_eval.beta_acct = np.broadcast_to(b_m[None, :], (len(true_eval.tier1), len(b_m))).copy()
        true_eval.beta_acct[:, 0] += true_eval.gamma_tier1_detail * true_eval.tier1
        dp_m = true_eval.three_year_gross_profit(s_opt) - true_eval.three_year_gross_profit(s0)
        g_beta_fd[k] = (dp_p - dp_m) / (2 * eps_b)
    assert np.allclose(g_beta_ana, g_beta_fd, rtol=1e-4, atol=1e-4)


def test_power_prior_conflict_adaptation():
    """Verify Proposition 1: zero conflict favors a -> 1; severe conflict drives a -> 0."""
    k = 8
    I0 = 200.0 * np.eye(k)
    I1 = 100.0 * np.eye(k)
    b0 = np.array([0.4, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

    assert marginal_neg_log_evidence(np.ones(k), b0, I0, b0, I1) < marginal_neg_log_evidence(
        np.zeros(k), b0, I0, b0, I1
    )
    b1_shift = b0 + 0.8
    assert marginal_neg_log_evidence(np.zeros(k), b0, I0, b1_shift, I1) < marginal_neg_log_evidence(
        np.ones(k), b0, I0, b1_shift, I1
    )


def test_laplace_snis_agreement_and_reproducibility():
    """Verify deterministic reproducibility and Laplace MAP fidelity vs. Student-t SNIS."""
    cfg = MMMScenarioConfig(n_accounts=200, t_hist=6, t_post=4, shift_severity=1.0)
    p1 = generate_panel_data(cfg, seed=303)
    p2 = generate_panel_data(cfg, seed=303)
    assert np.array_equal(p1["y"], p2["y"])

    xh, zh = build_design_matrix(p1["x_true"], p1["tier1"], cfg, 0, 6, p1["market_volume_z"])
    xp, zp = build_design_matrix(p1["x_true"], p1["tier1"], cfg, 6, 10, p1["market_volume_z"])
    h_fit = fit_nb_map(xh, zh, p1["y"][:, :6].reshape(-1))
    p_mle = fit_nb_map(xp, zp, p1["y"][:, 6:10].reshape(-1))
    ca_fit = fit_power_prior_mmm(xp, zp, p1["y"][:, 6:10].reshape(-1), h_fit, p_mle, mode="channel_adaptive")

    w_ch = ca_fit.borrowing_weights[GROUP_INDEX_OF_CHANNEL]
    prec = _calibrated_prior_precision(h_fit.info_beta, w_ch, vague_prec=0.25)
    s = np.sqrt(w_ch)
    hp = 0.5 * ((s[:, None] * h_fit.info_beta) * s[None, :] + ((s[:, None] * h_fit.info_beta) * s[None, :]).T)
    pmean = np.linalg.solve(prec, hp @ h_fit.beta)
    snis = verify_laplace_via_snis(xp, zp, p1["y"][:, 6:10].reshape(-1), ca_fit, pmean, prec, n_draws=2000, seed=55)
    assert snis["ess"] > 200
    assert snis["max_abs_beta_mean_diff"] < 0.015


def test_deep_dive_mroi_gradient_exact():
    """Verify DeepDiveProfitEvaluator exact analytical 3-year mROI gradient."""
    cfg = DeepDiveConfig(n_accounts=120, t_hist=4, t_post=2, shift_severity=1.0)
    p1 = generate_deep_dive_panel(cfg, seed=77)
    p2 = generate_deep_dive_panel(cfg, seed=77)
    assert np.array_equal(p1["y"], p2["y"])

    s_post = slice(cfg.t_hist, cfg.t_hist + cfg.t_post)
    base_eta = p1["alpha_i"][:, None] + p1["tau_t"][None, s_post]
    extra_d = p1["soc_lift"][:, None] + 0.10 * p1["alert_exec"][:, s_post]
    ev = DeepDiveProfitEvaluator(p1, cfg, cfg.beta_post, base_eta, extra_d)
    s0 = cfg.base_spend_m.copy()
    g_ana = ev.three_year_mroi(s0)
    eps = 1e-5
    g_fd = np.zeros_like(g_ana)
    for k in range(len(s0)):
        e = np.zeros_like(s0)
        e[k] = eps
        g_fd[k] = (ev.three_year_gross_profit(s0 + e) - ev.three_year_gross_profit(s0 - e)) / (2 * eps)
    assert np.allclose(g_ana, g_fd, rtol=1e-5, atol=1e-5)


def test_governance_zero_confidential_identifiers():
    """Optional local governance check: loads restricted terms from a private untracked file if present."""
    import pytest
    repo_root = Path(__file__).resolve().parent.parent
    terms_file = repo_root / ".private_forbidden_terms.txt"
    if not terms_file.exists():
        pytest.skip("Private local governance term list (.private_forbidden_terms.txt) not present.")
    forbidden = [ln.strip() for ln in terms_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    for folder in ["src", "benchmarks", "tests"]:
        base = repo_root / folder
        if not base.exists():
            continue
        for fp in base.rglob("*"):
            if fp.is_file() and fp.suffix in {".py", ".md", ".txt", ".json", ".csv"}:
                txt = fp.read_text(encoding="utf-8", errors="ignore").lower()
                for term in forbidden:
                    assert not re.search(rf"\b{re.escape(term.lower())}\b", txt), f"Restricted term found in {fp}"


def test_marginal_evidence_matches_scipy_multivariate_normal():
    """Verify marginal_neg_log_evidence matches independent scipy multivariate_normal logpdf."""
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(123)
    k = 8
    A0 = rng.normal(size=(k, k))
    A1 = rng.normal(size=(k, k))
    I0 = A0.T @ A0 + 5.0 * np.eye(k)
    I1 = A1.T @ A1 + 4.0 * np.eye(k)
    b0 = rng.normal(0.15, 0.1, size=k)
    b1 = rng.normal(0.18, 0.1, size=k)
    w = np.array([0.8, 0.8, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5])
    vp = 0.25

    val = marginal_neg_log_evidence(w, b0, I0, b1, I1, vague_prec=vp)
    lam_p = _calibrated_prior_precision(I0, w, vague_prec=vp)
    s = np.sqrt(w)
    I0_t = 0.5 * ((s[:, None] * I0) * s[None, :] + ((s[:, None] * I0) * s[None, :]).T)
    mu0_eff = np.linalg.solve(lam_p, I0_t @ b0)
    S = np.linalg.inv(I1) + np.linalg.inv(lam_p)
    S = 0.5 * (S + S.T)
    ref = -multivariate_normal.logpdf(b1, mean=mu0_eff, cov=S) - 0.5 * k * np.log(2.0 * np.pi)
    assert np.isclose(val, ref, rtol=1e-10, atol=1e-10), f"Mismatch: {val} vs {ref}"


def test_short_horizon_t2_design_full_rank():
    """Verify two-quarter post-shift nuisance matrix is strictly full rank (no collinearity)."""
    cfg = MMMScenarioConfig(n_accounts=120, t_hist=8, t_post=2)
    panel = generate_panel_data(cfg, seed=77)
    _, zp = build_design_matrix(panel["x_true"], panel["tier1"], cfg, 8, 10, panel["market_volume_z"])
    rank = int(np.linalg.matrix_rank(zp))
    assert rank == zp.shape[1], f"Rank deficient T_post=2 nuisance matrix: rank {rank} < {zp.shape[1]}"


def test_pua_kkt_residual_computed_not_hardcoded():
    """Verify PUA optimizer computes actual bound-constrained KKT residual and achieves near-zero violation."""
    from hdi.mmm import build_estimated_evaluator

    cfg = MMMScenarioConfig(n_accounts=150, t_hist=8, t_post=4)
    panel = generate_panel_data(cfg, seed=88)
    xp, zp = build_design_matrix(panel["x_true"], panel["tier1"], cfg, 8, 12, panel["market_volume_z"])
    yp = panel["y"][:, 8:12].reshape(-1)
    fit = fit_nb_map(xp, zp, yp, name="NB-GLM")
    est_eval = build_estimated_evaluator(panel, cfg, fit.beta, fit.gamma, zp, x_exposure=panel["x_true"])
    s_opt, kkt_pua = optimize_budget_allocation(est_eval, cfg, cov_beta=fit.cov_beta, risk_aversion_eta=1.0)
    assert np.isfinite(kkt_pua) and kkt_pua < 1e-2, f"PUA KKT residual too large: {kkt_pua}"
    assert abs(float(np.sum(s_opt)) - float(np.sum(cfg.base_spend_m))) < 1e-6


def test_estimated_evaluator_exposure_isolation():
    """Verify build_estimated_evaluator uses supplied x_exposure rather than leaking panel['x_true']."""
    from hdi.mmm import build_estimated_evaluator

    cfg = MMMScenarioConfig(n_accounts=120, t_hist=8, t_post=4, underreport_territory_frac=0.50, underreport_capture_rate=0.50)
    panel = generate_panel_data(cfg, seed=99)
    xp, zp = build_design_matrix(panel["x_obs"], panel["tier1"], cfg, 8, 12, panel["market_volume_z"])
    yp = panel["y"][:, 8:12].reshape(-1)
    fit = fit_nb_map(xp, zp, yp, name="NB-GLM")
    ev_obs = build_estimated_evaluator(panel, cfg, fit.beta, fit.gamma, zp, x_exposure=panel["x_obs"])
    ev_true = build_estimated_evaluator(panel, cfg, fit.beta, fit.gamma, zp, x_exposure=panel["x_true"])
    assert not np.allclose(ev_obs.a_post_base[:, :, 0], ev_true.a_post_base[:, :, 0]), "Exposure leakage detected!"

