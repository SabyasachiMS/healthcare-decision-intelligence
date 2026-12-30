"""Estimation engines for account-quarter Negative Binomial Marketing Mix Models:

1. NB-GLM: Unregularized frequentist Negative Binomial GLM on post-shift panel D1
   (the common industry heuristic during launch / indication-expansion regimes).
2. Ridge-GLM: L2-penalized frequentist NB-GLM with cross-validated shrinkage toward zero.
3. Rigid-Bayes: Informative Bayesian MMM carrying full historical posterior precision
   from D0 into D1 (power prior weight a_0 = 1).
4. Fixed-PP (a0=0.5): Static tempered power-prior Bayesian MMM with fixed 50% borrowing.
5. EB-PP-MMM: Scalar Empirical-Bayes calibrated Power-Prior Bayesian MMM maximizing
   the Schur-profiled marginal log-likelihood over a_0 in [0, 1].
6. CA-PP-MMM (Proposed): Channel-Adaptive Empirical-Bayes Power-Prior Bayesian MMM
   maximizing the Schur-profiled marginal log-likelihood over pillar-specific borrowing
   weights a = (a_Personal, a_Digital, a_DTC) in [0, 1]^3.

Also implements:
- Exact Laplace-vs-SNIS (Self-Normalized Importance Sampling) posterior verification.
- Territory-Audit Regression Calibration (exact & EB-shrunk) and Binomial-Thinning
  SIMEX (Cook & Stefanski, 1994) for CRM field-call under-reporting correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from .dgp import (
    CHANNEL_GROUPS,
    CHANNEL_NAMES,
    GROUP_INDEX_OF_CHANNEL,
    MMMScenarioConfig,
    apply_adstock,
    hill_saturation,
)


@dataclass
class FitResult:
    """Container for fitted NB-MMM parameters and diagnostics."""

    name: str
    beta: np.ndarray               # (K,) estimated channel coefficients
    gamma: np.ndarray              # (M,) nuisance coefficients [intercept, tier1, trend, sin, cos, tier1*psi0, omni]
    phi: float                     # estimated NB dispersion parameter
    cov_beta: np.ndarray           # (K, K) asymptotic / posterior covariance of beta
    info_beta: np.ndarray          # (K, K) Schur-profiled precision matrix of beta
    borrowing_weights: Optional[np.ndarray] = None  # power-prior weights a
    converged: bool = True


def build_design_matrix(
    x: np.ndarray,
    tier1: np.ndarray,
    cfg: MMMScenarioConfig,
    t_start: int,
    t_end: int,
    account_baseline_proxy: Optional[np.ndarray] = None,
    kappa_override: Optional[np.ndarray] = None,
    decay_override: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct flattened design matrices (X_promo, Z_nuisance) for slice [t_start:t_end].

    Adstock is always computed on the full time series starting from t=0 before slicing
    to avoid boundary truncation bias in Regime 1.

    Returns:
        X_promo: (N * T_slice, K) Hill-saturated adstocked channel features.
        Z_nuisance: (N * T_slice, M) nuisance features:
            [intercept, tier1, baseline_proxy, rel_time, sin_q, cos_q, tier1*psi0, omni_high]
    """
    decay = cfg.adstock_decay if decay_override is None else decay_override
    kappa = cfg.hill_kappa if kappa_override is None else kappa_override

    a_full = apply_adstock(x, decay)
    psi_full = hill_saturation(a_full, kappa)
    omni_full = (np.sum(x > 0, axis=2) >= 5).astype(float)

    psi = psi_full[:, t_start:t_end, :]
    omni = omni_full[:, t_start:t_end]
    n, t_len, k = psi.shape

    t_grid = np.arange(t_start, t_end, dtype=float)
    rel_t = (t_grid - np.mean(t_grid)) / max(np.std(t_grid), 1.0)
    sin_q = np.sin(2.0 * np.pi * t_grid / 4.0)
    cos_q = np.cos(2.0 * np.pi * t_grid / 4.0)

    intercept = np.ones((n, t_len), dtype=float)
    tier1_mat = np.broadcast_to(tier1[:, None], (n, t_len))
    rel_t_mat = np.broadcast_to(rel_t[None, :], (n, t_len))
    sin_mat = np.broadcast_to(sin_q[None, :], (n, t_len))
    cos_mat = np.broadcast_to(cos_q[None, :], (n, t_len))
    tier1_psi0 = tier1_mat * psi[:, :, 0]

    # Rank-aware temporal nuisance basis: avoid collinearity when T_slice <= 3
    if t_len <= 2:
        time_terms = [rel_t_mat] if t_len == 2 else []
    elif t_len == 3:
        time_terms = [rel_t_mat, sin_mat]
    else:
        time_terms = [rel_t_mat, sin_mat, cos_mat]

    if account_baseline_proxy is not None:
        base_mat = np.broadcast_to(account_baseline_proxy[:, None], (n, t_len))
        z_list = [intercept, tier1_mat, base_mat, *time_terms, tier1_psi0, omni]
    else:
        z_list = [intercept, tier1_mat, *time_terms, tier1_psi0, omni]

    x_promo = psi.reshape(n * t_len, k)
    z_nuis = np.stack(z_list, axis=2).reshape(n * t_len, len(z_list))
    return x_promo, z_nuis


def _nb_neg_log_posterior_and_grad_hess(
    theta: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    phi: float,
    k: int,
    prior_mean_beta: Optional[np.ndarray] = None,
    prior_prec_beta: Optional[np.ndarray] = None,
    nuisance_ridge: float = 1e-4,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact negative log-posterior, gradient, and Hessian for NB-GLM with log link
    and Gaussian prior on promotional parameters beta = theta[:k]."""
    eta = np.clip(W @ theta, -12.0, 12.0)
    mu = np.exp(eta)
    phi_plus_mu = phi + mu

    # Negative NB log-likelihood (ignoring constant terms independent of theta)
    nll = np.sum(phi * np.log(phi_plus_mu) - y * eta + y * np.log(phi_plus_mu))

    # Gradient w.r.t. eta: d(nll)/d(eta) = mu * (phi + y) / (phi + mu) - y = phi * (mu - y) / (phi + mu)
    # Wait: verify algebra!
    # d/d(eta) [phi*log(phi+mu) - y*eta + y*log(phi+mu)]
    # = (phi + y) * mu / (phi + mu) - y
    # = (phi*mu + y*mu - y*phi - y*mu) / (phi + mu)
    # = phi * (mu - y) / (phi + mu). EXACT!
    g_eta = phi * (mu - y) / phi_plus_mu
    grad = W.T @ g_eta

    # Second derivative w.r.t. eta:
    # d/d(eta) [phi*(mu - y)/(phi + mu)] = phi * mu * (phi + y) / (phi + mu)^2  > 0 (strictly convex!)
    w_eta = phi * mu * (phi + y) / (phi_plus_mu ** 2)
    hess = (W.T * w_eta[None, :]) @ W

    # Gaussian prior on beta = theta[:k]
    if prior_mean_beta is not None and prior_prec_beta is not None:
        diff = theta[:k] - prior_mean_beta
        nll += 0.5 * float(diff @ prior_prec_beta @ diff)
        grad[:k] += prior_prec_beta @ diff
        hess[:k, :k] += prior_prec_beta

    # Tiny ridge on nuisance parameters for numerical stability
    nll += 0.5 * nuisance_ridge * float(np.sum(theta[k:] ** 2))
    grad[k:] += nuisance_ridge * theta[k:]
    hess[k:, k:] += nuisance_ridge * np.eye(len(theta) - k)

    return float(nll), grad, hess


def _estimate_nb_dispersion(y: np.ndarray, mu: np.ndarray, p_eff: int) -> float:
    """Profile MLE for Negative Binomial dispersion parameter phi given mu."""
    # Method-of-moments initial guess
    resid_sq = (y - mu) ** 2
    denom = np.sum(mu ** 2)
    num = np.sum(resid_sq - mu)
    phi_init = float(np.clip(denom / max(num, 1e-3), 0.5, 50.0))

    def neg_ll_phi(log_phi: float) -> float:
        phi = np.exp(log_phi)
        ll = np.sum(
            gammaln(y + phi)
            - gammaln(phi)
            + phi * np.log(phi / (phi + mu))
            + y * np.log(np.maximum(mu, 1e-12) / (phi + mu))
        )
        return -float(ll)

    res = minimize(
        neg_ll_phi,
        x0=np.array([np.log(phi_init)]),
        method="L-BFGS-B",
        bounds=[(np.log(0.3), np.log(100.0))],
    )
    return float(np.exp(res.x[0]))


def fit_nb_map(
    x_promo: np.ndarray,
    z_nuis: np.ndarray,
    y: np.ndarray,
    prior_mean_beta: Optional[np.ndarray] = None,
    prior_prec_beta: Optional[np.ndarray] = None,
    phi_fixed: Optional[float] = None,
    name: str = "NB-GLM",
    borrowing_weights: Optional[np.ndarray] = None,
    max_iter: int = 40,
    tol: float = 1e-9,
) -> FitResult:
    """Fit Negative Binomial GLM / MAP via exact damped Newton-Raphson with alternating phi MLE."""
    n_obs, k = x_promo.shape
    m = z_nuis.shape[1]
    W = np.hstack([x_promo, z_nuis])
    p = k + m

    # Initialize theta cleanly
    theta = np.zeros(p, dtype=float)
    theta[k] = np.log(max(float(np.mean(y)), 0.1))  # intercept
    if prior_mean_beta is not None:
        theta[:k] = prior_mean_beta.copy()

    phi = 4.0 if phi_fixed is None else float(phi_fixed)
    n_outer = 1 if phi_fixed is not None else 3
    converged = False

    for _outer in range(n_outer):
        converged = False
        for _it in range(max_iter):
            val, grad, hess = _nb_neg_log_posterior_and_grad_hess(
                theta, W, y, phi, k, prior_mean_beta, prior_prec_beta
            )
            try:
                step = np.linalg.solve(hess + 1e-10 * np.eye(p), grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess + 1e-8 * np.eye(p), grad, rcond=None)[0]

            if np.max(np.abs(step)) < tol:
                converged = True
                break

            # Backtracking Armijo line search (guaranteed global convergence due to strict convexity)
            alpha = 1.0
            dir_deriv = float(grad @ step)
            while alpha > 1e-6:
                cand = theta - alpha * step
                cand_val, _, _ = _nb_neg_log_posterior_and_grad_hess(
                    cand, W, y, phi, k, prior_mean_beta, prior_prec_beta
                )
                if cand_val <= val - 1e-4 * alpha * dir_deriv:
                    theta = cand
                    break
                alpha *= 0.5
            else:
                theta = theta - alpha * step

        if phi_fixed is None:
            mu = np.exp(np.clip(W @ theta, -12.0, 12.0))
            phi = _estimate_nb_dispersion(y, mu, p)

    # Final observed Hessian & Schur-complement precision for beta (profiling out nuisance gamma)
    _, _, hess_post = _nb_neg_log_posterior_and_grad_hess(
        theta, W, y, phi, k, prior_mean_beta, prior_prec_beta
    )
    # Likelihood-only Hessian (without prior_prec_beta) for Fisher information I(beta)
    _, _, hess_lik = _nb_neg_log_posterior_and_grad_hess(
        theta, W, y, phi, k, prior_mean_beta=None, prior_prec_beta=None
    )

    h_bb = hess_lik[:k, :k]
    h_bg = hess_lik[:k, k:]
    h_gg = hess_lik[k:, k:]
    schur_info_lik = h_bb - h_bg @ np.linalg.solve(h_gg, h_bg.T)
    schur_info_lik = 0.5 * (schur_info_lik + schur_info_lik.T)

    # Ensure numerical positive definiteness
    eigvals, eigvecs = np.linalg.eigh(schur_info_lik)
    eigvals = np.maximum(eigvals, 1e-6)
    schur_info_lik = (eigvecs * eigvals[None, :]) @ eigvecs.T

    cov_full = np.linalg.inv(hess_post + 1e-10 * np.eye(p))
    cov_beta = 0.5 * (cov_full[:k, :k] + cov_full[:k, :k].T)

    return FitResult(
        name=name,
        beta=theta[:k].copy(),
        gamma=theta[k:].copy(),
        phi=phi,
        cov_beta=cov_beta,
        info_beta=schur_info_lik,
        borrowing_weights=borrowing_weights,
        converged=converged,
    )


def fit_ridge_nb_glm(
    x_promo: np.ndarray,
    z_nuis: np.ndarray,
    y: np.ndarray,
    account_ids: np.ndarray,
    lambda_grid: Tuple[float, ...] = (0.2, 1.0, 5.0, 20.0, 75.0),
    n_folds: int = 3,
) -> FitResult:
    """Account-grouped K-fold cross-validated L2-penalized frequentist NB-GLM."""
    k = x_promo.shape[1]
    unique_accts = np.unique(account_ids)
    fold_map = {a: idx % n_folds for idx, a in enumerate(unique_accts)}
    folds = np.array([fold_map[a] for a in account_ids])

    base_fit = fit_nb_map(
        x_promo, z_nuis, y, prior_mean_beta=np.zeros(k), prior_prec_beta=1.0 * np.eye(k)
    )
    phi_cv = base_fit.phi

    best_lam = lambda_grid[0]
    best_cv_nll = np.inf
    for lam in lambda_grid:
        cv_nll = 0.0
        prec = lam * np.eye(k)
        for f in range(n_folds):
            tr = folds != f
            va = folds == f
            fit_f = fit_nb_map(
                x_promo[tr],
                z_nuis[tr],
                y[tr],
                prior_mean_beta=np.zeros(k),
                prior_prec_beta=prec,
                phi_fixed=phi_cv,
                max_iter=20,
                tol=1e-6,
            )
            eta_va = np.clip(x_promo[va] @ fit_f.beta + z_nuis[va] @ fit_f.gamma, -12.0, 12.0)
            mu_va = np.exp(eta_va)
            cv_nll += float(
                np.sum(phi_cv * np.log(phi_cv + mu_va) - y[va] * eta_va + y[va] * np.log(phi_cv + mu_va))
            )
        if cv_nll < best_cv_nll:
            best_cv_nll = cv_nll
            best_lam = lam

    return fit_nb_map(
        x_promo,
        z_nuis,
        y,
        prior_mean_beta=np.zeros(k),
        prior_prec_beta=best_lam * np.eye(k),
        name="Ridge-GLM",
        borrowing_weights=np.array([best_lam]),
    )


def _calibrated_prior_precision(
    info_hist: np.ndarray,
    weights_channel: np.ndarray,
    vague_prec: float = 0.25,
) -> np.ndarray:
    """Construct symmetric PSD tempered historical prior precision matrix:
       Lambda_0(a) = diag(sqrt(a)) @ I_0 @ diag(sqrt(a)) + vague_prec * I_K.
    """
    s = np.sqrt(np.clip(weights_channel, 0.0, 1.0))
    scaled = (s[:, None] * info_hist) * s[None, :]
    k = info_hist.shape[0]
    prec = 0.5 * (scaled + scaled.T) + vague_prec * np.eye(k)
    return prec


def marginal_neg_log_evidence(
    weights_channel: np.ndarray,
    beta_hist: np.ndarray,
    info_hist: np.ndarray,
    beta_post_mle: np.ndarray,
    info_post: np.ndarray,
    vague_prec: float = 0.25,
) -> float:
    """Closed-form Laplace-approximated negative marginal log-likelihood of D1
    given historical posterior (beta_hist, info_hist) tempered by weights_channel in [0,1]^K.

    Exact under the asymptotic normal approximation of the profiled likelihoods:
        beta_1_hat | beta ~ N(beta, I_1^{-1}),   beta | D_0, a ~ N(beta_0_hat, Lambda_0(a)^{-1})
    =>  beta_1_hat | D_0, a ~ N(beta_0_hat, I_1^{-1} + Lambda_0(a)^{-1}).
    """
    sigma_post = np.linalg.inv(info_post)
    lambda_prior = _calibrated_prior_precision(info_hist, weights_channel, vague_prec=vague_prec)
    sigma_prior = np.linalg.inv(lambda_prior)
    S = sigma_post + sigma_prior
    S = 0.5 * (S + S.T)

    sign, logdet = np.linalg.slogdet(S)
    if sign <= 0:
        return 1e12
    # Consistent ridge-tempered prior mean mu_0(a) = Lambda_0(a)^{-1} I_{0,a} beta_hist
    s_w = np.sqrt(np.clip(weights_channel, 0.0, 1.0))
    hist_scaled = (s_w[:, None] * info_hist) * s_w[None, :]
    hist_prec_tempered = 0.5 * (hist_scaled + hist_scaled.T)
    mu_0_eff = np.linalg.solve(lambda_prior, hist_prec_tempered @ beta_hist)
    diff = beta_post_mle - mu_0_eff
    quad = float(diff @ np.linalg.solve(S, diff))
    return 0.5 * (logdet + quad)


def fit_power_prior_mmm(
    x_post: np.ndarray,
    z_post: np.ndarray,
    y_post: np.ndarray,
    hist_fit: FitResult,
    post_mle: FitResult,
    mode: str = "channel_adaptive",
    fixed_a: float = 0.5,
    vague_prec: float = 0.25,
) -> FitResult:
    """Fit Bayesian Power-Prior MMM on D1 using historical Schur-profiled posterior from D0.

    Modes:
    - "rigid": Full historical borrowing a_k = 1.0 (standard Informative Bayesian MMM).
    - "fixed": Static scalar power prior a_k = fixed_a.
    - "scalar_eb": Scalar Empirical-Bayes power prior optimizing a_0 in [0, 1] (EB-PP-MMM).
    - "channel_adaptive": Pillar-adaptive Empirical-Bayes power prior optimizing
      a = (a_Personal, a_Digital, a_DTC) in [0, 1]^3 (CA-PP-MMM).
    """
    k = x_post.shape[1]

    if mode == "rigid":
        w_ch = np.ones(k, dtype=float)
        label = "Rigid-Bayes"
        raw_w = np.array([1.0])
    elif mode == "fixed":
        w_ch = np.full(k, fixed_a, dtype=float)
        label = f"Fixed-PP({fixed_a:.1f})"
        raw_w = np.array([fixed_a])
    elif mode == "scalar_eb":
        # Fine grid search + L-BFGS-B polish to guarantee global optimum in 1D
        grid = np.linspace(0.0, 1.0, 41)
        vals = [
            marginal_neg_log_evidence(
                np.full(k, a), hist_fit.beta, hist_fit.info_beta, post_mle.beta, post_mle.info_beta, vague_prec
            )
            for a in grid
        ]
        a_init = float(grid[int(np.argmin(vals))])
        res = minimize(
            lambda a: marginal_neg_log_evidence(
                np.full(k, float(a[0])),
                hist_fit.beta,
                hist_fit.info_beta,
                post_mle.beta,
                post_mle.info_beta,
                vague_prec,
            ),
            x0=np.array([a_init]),
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)],
        )
        a_opt = float(np.clip(res.x[0], 0.0, 1.0))
        w_ch = np.full(k, a_opt, dtype=float)
        label = "EB-PP-MMM"
        raw_w = np.array([a_opt])
    elif mode == "channel_adaptive":
        # Multi-start L-BFGS-B over pillar weights a = (a_0, a_1, a_2) in [0, 1]^3
        starts = [
            np.array([0.5, 0.5, 0.5]),
            np.array([0.9, 0.1, 0.1]),
            np.array([0.1, 0.9, 0.1]),
            np.array([0.95, 0.95, 0.95]),
            np.array([0.05, 0.05, 0.05]),
        ]
        best_val = np.inf
        best_a = np.array([0.5, 0.5, 0.5])

        def obj(a_grp: np.ndarray) -> float:
            w = a_grp[GROUP_INDEX_OF_CHANNEL]
            return marginal_neg_log_evidence(
                w, hist_fit.beta, hist_fit.info_beta, post_mle.beta, post_mle.info_beta, vague_prec
            )

        for x0 in starts:
            res = minimize(obj, x0=x0, method="L-BFGS-B", bounds=[(0.0, 1.0)] * 3)
            if res.fun < best_val:
                best_val = float(res.fun)
                best_a = np.clip(res.x, 0.0, 1.0)

        w_ch = best_a[GROUP_INDEX_OF_CHANNEL]
        label = "CA-PP-MMM"
        raw_w = best_a.copy()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    prior_prec = _calibrated_prior_precision(hist_fit.info_beta, w_ch, vague_prec=vague_prec)
    # Use weakly informative zero-centered prior ONLY for the vague_prec component,
    # and hist_fit.beta for the tempered historical component:
    # Prec_total * mu_eff = Prec_hist_tempered * beta_hist + vague_prec * 0
    s = np.sqrt(np.clip(w_ch, 0.0, 1.0))
    hist_prec_tempered = 0.5 * ((s[:, None] * hist_fit.info_beta) * s[None, :] + ((s[:, None] * hist_fit.info_beta) * s[None, :]).T)
    prior_mean_eff = np.linalg.solve(prior_prec, hist_prec_tempered @ hist_fit.beta)

    return fit_nb_map(
        x_post,
        z_post,
        y_post,
        prior_mean_beta=prior_mean_eff,
        prior_prec_beta=prior_prec,
        name=label,
        borrowing_weights=raw_w,
    )


def verify_laplace_via_snis(
    x_post: np.ndarray,
    z_post: np.ndarray,
    y_post: np.ndarray,
    map_fit: FitResult,
    prior_mean_beta: np.ndarray,
    prior_prec_beta: np.ndarray,
    n_draws: int = 4000,
    df_t: float = 8.0,
    seed: int = 123,
) -> Dict[str, float]:
    """Verify exact Laplace posterior accuracy against Self-Normalized Importance Sampling (SNIS)
    using a multivariate Student-t proposal centered at the MAP solution."""
    rng = np.random.default_rng(seed)
    k = x_post.shape[1]
    m = z_post.shape[1]
    W = np.hstack([x_post, z_post])
    theta_map = np.concatenate([map_fit.beta, map_fit.gamma])
    phi = map_fit.phi

    _, _, hess = _nb_neg_log_posterior_and_grad_hess(
        theta_map, W, y_post, phi, k, prior_mean_beta, prior_prec_beta
    )
    cov_prop = np.linalg.inv(hess + 1e-10 * np.eye(k + m))
    cov_prop = 0.5 * (cov_prop + cov_prop.T)
    chol = np.linalg.cholesky(cov_prop)
    inv_cov = hess
    p = k + m

    # Draw from Multivariate-t(theta_map, cov_prop, df_t)
    z_std = rng.normal(0.0, 1.0, size=(n_draws, p))
    chi2 = rng.chisquare(df_t, size=n_draws)
    scale = np.sqrt(df_t / chi2)[:, None]
    diffs = (z_std @ chol.T) * scale
    thetas = theta_map[None, :] + diffs

    # Log target posterior & log proposal density (up to constants)
    log_target = np.zeros(n_draws, dtype=float)
    log_prop = np.zeros(n_draws, dtype=float)
    for d in range(n_draws):
        th = thetas[d]
        nll, _, _ = _nb_neg_log_posterior_and_grad_hess(
            th, W, y_post, phi, k, prior_mean_beta, prior_prec_beta
        )
        log_target[d] = -nll
        q_val = float(diffs[d] @ inv_cov @ diffs[d])
        log_prop[d] = -0.5 * (df_t + p) * np.log1p(q_val / df_t)

    log_w = log_target - log_prop
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w /= np.sum(w)

    ess = float(1.0 / np.sum(w ** 2))
    snis_mean_beta = np.sum(w[:, None] * thetas[:, :k], axis=0)
    snis_sd_beta = np.sqrt(np.sum(w[:, None] * ((thetas[:, :k] - snis_mean_beta[None, :]) ** 2), axis=0))
    laplace_sd_beta = np.sqrt(np.diag(map_fit.cov_beta))

    max_abs_mean_diff = float(np.max(np.abs(snis_mean_beta - map_fit.beta)))
    mean_rel_sd_diff = float(np.mean(np.abs(snis_sd_beta - laplace_sd_beta) / np.maximum(snis_sd_beta, 1e-6)))

    return {
        "n_draws": int(n_draws),
        "ess": ess,
        "ess_fraction": ess / n_draws,
        "max_abs_beta_mean_diff": max_abs_mean_diff,
        "mean_rel_sd_diff": mean_rel_sd_diff,
    }


def apply_audit_regression_calibration(
    x_obs: np.ndarray,
    territories: np.ndarray,
    audit_rates: np.ndarray,
    shrinkage_alpha: float = 1.0,
) -> np.ndarray:
    """De-bias observed CRM field detailing counts (Channel 0) using territory audit capture rates.

    shrinkage_alpha in (0, 1] shrinks audit-estimated capture rates toward 1.0
    (partial correction) to guard against noisy/overstated audit under-reporting.
    """
    x_cal = x_obs.copy()
    eff_rates = 1.0 - shrinkage_alpha * (1.0 - np.clip(audit_rates, 0.20, 1.0))
    acct_rates = eff_rates[territories]
    x_cal[:, :, 0] = x_obs[:, :, 0] / acct_rates[:, None]
    return x_cal


def fit_binomial_simex_nb_mmm(
    panel: Dict[str, np.ndarray],
    cfg: MMMScenarioConfig,
    audit_rates: np.ndarray,
    hist_fit_fn,
    estimator_mode: str = "channel_adaptive",
    zeta_grid: Tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0),
    n_sim: int = 12,
    seed: int = 777,
) -> FitResult:
    """Binomial-Thinning SIMEX (Cook & Stefanski, 1994) for CRM call under-reporting.

    Given territory-level capture rates pi_u in (0, 1], observed calls satisfy
    X_obs ~ Binomial(X_true, pi_u). Adding extra thinning level zeta >= 0 generates
    pseudo-data X*(zeta) ~ Binomial(X_obs, pi_u^zeta), whose total capture rate is
    pi_u^(1 + zeta). Fitting the nonlinear Hill-adstock NB-MMM across zeta >= 0
    and extrapolating quadratically to the error-free limit zeta = -1 recovers
    de-attenuated channel elasticities without requiring linear inversion of Hill saturation.
    """
    rng = np.random.default_rng(seed)
    x_obs = panel["x_obs"]
    y = panel["y"]
    tier1 = panel["tier1"]
    territories = panel["territories"]
    t_hist = int(panel["t_hist"])
    t_tot = x_obs.shape[1]
    calls_per_unit = 12.0

    # Exogenous pre-launch category volume covariate (no post-treatment conditioning bias)
    base_proxy = panel["market_volume_z"]

    k = x_obs.shape[2]
    acct_pi = np.clip(audit_rates[territories], 0.25, 1.0)
    obs_calls_int = np.maximum(0, np.round(x_obs[:, :, 0] * calls_per_unit)).astype(int)

    beta_by_zeta = np.zeros((len(zeta_grid), k), dtype=float)
    base_fit_ref: Optional[FitResult] = None

    for iz, zeta in enumerate(zeta_grid):
        if zeta == 0.0:
            fit_0 = hist_fit_fn(x_obs, base_proxy, estimator_mode)
            beta_by_zeta[iz] = fit_0.beta
            base_fit_ref = fit_0
        else:
            extra_p = acct_pi ** zeta
            betas_b = []
            for _b in range(n_sim):
                x_sim = x_obs.copy()
                thinned_int = rng.binomial(obs_calls_int, extra_p[:, None])
                x_sim[:, :, 0] = thinned_int / calls_per_unit
                fit_b = hist_fit_fn(x_sim, base_proxy, estimator_mode)
                betas_b.append(fit_b.beta)
            beta_by_zeta[iz] = np.mean(betas_b, axis=0)

    # Quadratic SIMEX extrapolation to zeta = -1 (Cook & Stefanski, 1994)
    z_arr = np.array(zeta_grid, dtype=float)
    X_poly = np.column_stack([np.ones_like(z_arr), z_arr, z_arr ** 2])
    coef = np.linalg.lstsq(X_poly, beta_by_zeta, rcond=None)[0]  # (3, K)
    # Evaluate at zeta = -1: c0 - c1 + c2
    beta_simex = coef[0] - coef[1] + coef[2]
    # Guardrail against extreme quadratic overshoot on non-mismeasured channels
    beta_simex = np.clip(beta_simex, -0.5, 2.5)

    assert base_fit_ref is not None
    return FitResult(
        name=f"{base_fit_ref.name}+SIMEX",
        beta=beta_simex,
        gamma=base_fit_ref.gamma.copy(),
        phi=base_fit_ref.phi,
        cov_beta=base_fit_ref.cov_beta.copy(),
        info_beta=base_fit_ref.info_beta.copy(),
        borrowing_weights=base_fit_ref.borrowing_weights,
        converged=True,
    )
