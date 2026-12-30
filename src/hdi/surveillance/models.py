"""
Core Mathematical & Statistical Engine for Paper 05 (hdi.surveillance):
'Constrained Inference and Sharp Disclosure Bounds for Suppressed
 Geographic Prescribing Counts in U.S. Medicare Oncology'

Implements:
  1. Theorem 2: Exact Sharp Distribution-Free Disclosure Bounds + Constructive Witness
  2. Theorem 3a: Unconstrained Left-Censored Negative Binomial GLM (joint beta + dispersion r)
     plus Zero-Imputed NB GLM (B1) and Complete-Case NB GLM (B0-CC)
  3. Baseline B3: Exponentially Tilted / Capped Raking Calibration matching exact (S_s, M_s)
  4. Theorem 3b: Exact 2D-DP / Saddlepoint-Tilted 2D-FFT Bivariate Generating Function
     Constrained Posterior for aggregate State x RUCA strata (zero NPI-level release)
  5. Model-Conditional Bayesian Local-FDR shortfall flagging with minimum stratum & differencing guards
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp


# ---------------------------------------------------------------------------
# 1. Theorem 2: Exact Sharp Distribution-Free Disclosure Bounds
# ---------------------------------------------------------------------------
def compute_sharp_disclosure_bounds(
    S_s: int,
    M_s: int,
    n_R: int,
    n_U: int,
    U: int = 10,
) -> Dict[str, object]:
    """
    Compute exact distribution-free sharp feasible bounds on aggregate rural
    (non-metro) hidden claims S_{s,R} and hidden positive prescribers M_{s,R}
    consistent with exact state totals (S_s, M_s), candidate frame sizes
    (n_R, n_U), and per-provider disclosure cap Y_i in {0, 1, ..., U}.

    If the constraints are infeasible (empty identified set), returns
    feasible=False without altering any assumptions.
    """
    S_s, M_s, n_R, n_U, U = int(S_s), int(M_s), int(n_R), int(n_U), int(U)

    if M_s < 0 or S_s < 0 or n_R < 0 or n_U < 0 or U < 1:
        return {"feasible": False, "reason": "negative_input"}
    if M_s == 0:
        if S_s == 0:
            return {
                "feasible": True,
                "m_R_min": 0,
                "m_R_max": 0,
                "S_R_min": 0,
                "S_R_max": 0,
                "width": 0,
            }
        return {"feasible": False, "reason": "positive_claims_with_zero_providers"}
    if S_s < M_s or S_s > U * M_s:
        return {"feasible": False, "reason": "violates_1_to_U_conservation"}
    if n_R + n_U < M_s:
        return {"feasible": False, "reason": "candidate_frame_smaller_than_M_s"}

    m_R_min = max(0, M_s - n_U)
    m_R_max = min(M_s, n_R)
    S_R_min = max(m_R_min, S_s - U * (M_s - m_R_min))
    S_R_max = min(U * m_R_max, S_s - (M_s - m_R_max))

    if S_R_min > S_R_max:
        return {"feasible": False, "reason": "empty_interval"}

    return {
        "feasible": True,
        "m_R_min": int(m_R_min),
        "m_R_max": int(m_R_max),
        "S_R_min": int(S_R_min),
        "S_R_max": int(S_R_max),
        "width": int(S_R_max - S_R_min),
    }


def _distribute_positive_counts(m: int, total: int, n_slots: int, U: int = 10) -> np.ndarray:
    """Construct an explicit integer vector of length n_slots with exactly m
    positive entries in {1, ..., U} summing to total."""
    vec = np.zeros(n_slots, dtype=int)
    if m == 0:
        assert total == 0
        return vec
    assert m <= total <= U * m and m <= n_slots
    vec[:m] = 1
    rem = total - m
    idx = 0
    while rem > 0:
        add = min(U - 1, rem)
        vec[idx] += add
        rem -= add
        idx += 1
    return vec


def exact_discrete_identified_set(
    S_s: int,
    M_s: int,
    n_R: int,
    n_U: int,
    U: int = 10,
) -> List[int]:
    """
    Return the exact sorted list of all attainable integer values of aggregate
    rural hidden claims S_{s,R} under Theorem 2:
      I(S_{s,R}) = Union_{m_R = m_R_min}^{m_R_max} [max(m_R, S_s - U*(M_s-m_R)), min(U*m_R, S_s - (M_s-m_R))] cap Z.
    Note: While the endpoints S_R_min and S_R_max are ALWAYS attained, the discrete
    set may contain interior integer gaps when S_s/M_s is close to U or 1.
    """
    b = compute_sharp_disclosure_bounds(S_s, M_s, n_R, n_U, U=U)
    if not b["feasible"]:
        return []
    attainable = set()
    for m_R in range(b["m_R_min"], b["m_R_max"] + 1):
        m_U = M_s - m_R
        lo = max(m_R, S_s - U * m_U)
        hi = min(U * m_R, S_s - m_U)
        for t in range(lo, hi + 1):
            attainable.add(t)
    return sorted(attainable)


def construct_feasible_witness(
    S_s: int,
    M_s: int,
    n_R: int,
    n_U: int,
    target_S_R: int,
    U: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructive proof of Theorem 2 sharpness: for ANY integer target_S_R in
    the exact discrete identified set I(S_{s,R}), explicitly constructs integer
    vectors y_R (len n_R) and y_U (len n_U) in {0, ..., U} satisfying all CMS
    conservation constraints with sum(y_R) == target_S_R.
    """
    b = compute_sharp_disclosure_bounds(S_s, M_s, n_R, n_U, U=U)
    if not b["feasible"]:
        raise ValueError(f"Infeasible problem: {b}")

    t = int(target_S_R)
    t_U = S_s - t
    m_lo = max(b["m_R_min"], (t + U - 1) // U, M_s - t_U)
    m_hi = min(b["m_R_max"], t, M_s - ((t_U + U - 1) // U))
    if m_lo > m_hi:
        raise ValueError(
            f"target_S_R={target_S_R} is an unattainable interior gap in [{b['S_R_min']}, {b['S_R_max']}]"
        )
    m_R = m_lo
    m_U = M_s - m_R

    y_R = _distribute_positive_counts(m_R, t, n_R, U=U)
    y_U = _distribute_positive_counts(m_U, t_U, n_U, U=U)
    return y_R, y_U


# ---------------------------------------------------------------------------
# 2. Negative Binomial Log-PMF / Log-CDF Utilities & Left-Censored NB GLM
# ---------------------------------------------------------------------------
def nb_logpmf(k: np.ndarray, mu: np.ndarray, r: float) -> np.ndarray:
    """Exact log P(Y = k) for NB(mean=mu, dispersion=r)."""
    k_arr = np.asarray(k, dtype=float)
    mu_arr = np.clip(np.asarray(mu, dtype=float), 1e-12, 1e12)
    r_val = float(max(r, 1e-6))
    log_p = np.log(r_val) - np.log(r_val + mu_arr)
    log_q = np.log(mu_arr) - np.log(r_val + mu_arr)
    return (
        gammaln(r_val + k_arr)
        - gammaln(r_val)
        - gammaln(k_arr + 1.0)
        + r_val * log_p
        + k_arr * log_q
    )


def nb_logcdf_upto(U: int, mu: np.ndarray, r: float) -> np.ndarray:
    """Exact log P(Y <= U) for NB(mean=mu, dispersion=r) in log-space (fast 1D gammaln)."""
    mu_arr = np.clip(np.asarray(mu, dtype=float), 1e-12, 1e12)
    r_val = float(max(r, 1e-6))
    ks = np.arange(0, U + 1, dtype=float)
    # Evaluate gammaln on length-(U+1) vector ONCE instead of (N, U+1) matrix
    log_c = gammaln(r_val + ks) - gammaln(r_val) - gammaln(ks + 1.0)
    log_r_plus_mu = np.log(r_val + mu_arr)
    log_p = math.log(r_val) - log_r_plus_mu
    log_q = np.log(mu_arr) - log_r_plus_mu
    lp = (r_val * log_p)[:, None] + np.outer(log_q, ks) + log_c[None, :]
    return logsumexp(lp, axis=1)


def compute_censored_pmf_matrix(mu: np.ndarray, r: float, U: int = 10) -> np.ndarray:
    """
    Compute exact conditional left-censored count distribution
    w_{ik} = P_NB(Y_i = k | Y_i <= U) for k = 0, 1, ..., U.
    Returns shape (n, U+1) with rows summing to 1.0.
    """
    mu_arr = np.clip(np.asarray(mu, dtype=float), 1e-12, 1e12)
    r_val = float(max(r, 1e-6))
    ks = np.arange(0, U + 1, dtype=float)
    log_c = gammaln(r_val + ks) - gammaln(r_val) - gammaln(ks + 1.0)
    log_r_plus_mu = np.log(r_val + mu_arr)
    log_p = math.log(r_val) - log_r_plus_mu
    log_q = np.log(mu_arr) - log_r_plus_mu
    lp = (r_val * log_p)[:, None] + np.outer(log_q, ks) + log_c[None, :]
    lse = logsumexp(lp, axis=1, keepdims=True)
    w = np.exp(lp - lse)
    w /= np.sum(w, axis=1, keepdims=True)
    return w


class LeftCensoredNBGLM:
    """
    Negative Binomial GLM with log link: log(mu_i) = offset_i + X_i @ beta,
    jointly estimating (beta, log_r) under one of three likelihood regimes:
      - mode='left_censored': exact left-censored likelihood for Y_i <= U (Theorem 3a)
      - mode='zero_imputed':  treats censored rows as Y_i = 0 (Baseline B1)
      - mode='complete_case': fits only on uncensored rows Y_i >= U + 1 (Baseline B0-CC)
    """

    def __init__(self, U: int = 10, mode: str = "left_censored", ridge: float = 1e-4):
        assert mode in ("left_censored", "zero_imputed", "complete_case")
        self.U = int(U)
        self.mode = mode
        self.ridge = float(ridge)
        self.beta_: Optional[np.ndarray] = None
        self.r_: Optional[float] = None
        self.converged_: bool = False
        self.nll_: float = np.nan

    def _neg_loglik_and_grad(
        self,
        params: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        censored: np.ndarray,
        offset: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        p_dim = X.shape[1]
        beta = params[:p_dim]
        log_r = float(np.clip(params[p_dim], -6.0, 6.0))
        r = math.exp(log_r)

        eta = np.clip(offset + X @ beta, -18.0, 14.0)
        mu = np.exp(eta)
        c = self.U + 1

        if self.mode == "zero_imputed":
            y_eff = np.where(censored, 0.0, y)
            ll = nb_logpmf(y_eff, mu, r)
            # d ll / d eta = r * (y - mu) / (r + mu)
            d_eta = r * (y_eff - mu) / (r + mu)
            nll = -float(np.sum(ll))
        elif self.mode == "complete_case":
            obs = ~censored
            y_obs = y[obs]
            mu_obs = mu[obs]
            ll = nb_logpmf(y_obs, mu_obs, r)
            d_eta = np.zeros_like(eta)
            d_eta[obs] = r * (y_obs - mu_obs) / (r + mu_obs)
            nll = -float(np.sum(ll))
        else:
            # Exact left-censored NB likelihood (Theorem 3a)
            obs = ~censored
            ll = np.empty_like(eta)
            d_eta = np.empty_like(eta)

            if np.any(obs):
                ll[obs] = nb_logpmf(y[obs], mu[obs], r)
                d_eta[obs] = r * (y[obs] - mu[obs]) / (r + mu[obs])
            if np.any(censored):
                mu_c = mu[censored]
                log_cdf = nb_logcdf_upto(self.U, mu_c, r)
                log_pmf_c = nb_logpmf(c, mu_c, r)
                # Theorem 3a exact score: d/d(eta) log P_NB(Y <= c-1) = -c * P(Y=c) / P(Y <= c-1)
                h = c * np.exp(np.clip(log_pmf_c - log_cdf, -60.0, 30.0))
                ll[censored] = log_cdf
                d_eta[censored] = -h
            nll = -float(np.sum(ll))

        # Ridge penalty on non-intercept slopes (column 0 assumed intercept)
        pen = 0.5 * self.ridge * float(np.sum(beta[1:] ** 2))
        nll_pen = nll + pen

        grad_beta = -(X.T @ d_eta)
        grad_beta[1:] += self.ridge * beta[1:]

        # Central finite-difference derivative w.r.t. log_r (1 scalar, fast & exact to ~1e-9)
        eps = 1e-5
        r_hi = math.exp(min(log_r + eps, 6.0))
        r_lo = math.exp(max(log_r - eps, -6.0))
        nll_hi = self._eval_nll_only(mu, r_hi, y, censored)
        nll_lo = self._eval_nll_only(mu, r_lo, y, censored)
        grad_log_r = (nll_hi - nll_lo) / (math.log(r_hi) - math.log(r_lo))

        grad = np.empty_like(params)
        grad[:p_dim] = grad_beta
        grad[p_dim] = grad_log_r
        return nll_pen, grad

    def _eval_nll_only(
        self, mu: np.ndarray, r: float, y: np.ndarray, censored: np.ndarray
    ) -> float:
        if self.mode == "zero_imputed":
            y_eff = np.where(censored, 0.0, y)
            return -float(np.sum(nb_logpmf(y_eff, mu, r)))
        if self.mode == "complete_case":
            obs = ~censored
            return -float(np.sum(nb_logpmf(y[obs], mu[obs], r)))
        obs = ~censored
        total = 0.0
        if np.any(obs):
            total += float(np.sum(nb_logpmf(y[obs], mu[obs], r)))
        if np.any(censored):
            total += float(np.sum(nb_logcdf_upto(self.U, mu[censored], r)))
        return -total

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        censored: np.ndarray,
        offset: Optional[np.ndarray] = None,
        init_params: Optional[np.ndarray] = None,
    ) -> "LeftCensoredNBGLM":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        censored = np.asarray(censored, dtype=bool)
        if offset is None:
            offset = np.zeros(len(y), dtype=float)
        else:
            offset = np.asarray(offset, dtype=float)

        p_dim = X.shape[1]
        if init_params is not None:
            init = np.asarray(init_params, dtype=float).copy()
        else:
            y_init = np.where(censored, 0.5, y)
            mean_rate = max(float(np.mean(y_init / np.exp(np.clip(offset, -10, 10)))), 1e-4)
            init = np.zeros(p_dim + 1, dtype=float)
            init[0] = math.log(mean_rate)
            init[p_dim] = math.log(0.5)

        bounds = [(-15.0, 15.0)] * p_dim + [(-5.0, 5.0)]
        res = minimize(
            self._neg_loglik_and_grad,
            init,
            args=(X, y, censored, offset),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-10, "gtol": 1e-6},
        )
        self.beta_ = res.x[:p_dim].copy()
        self.r_ = math.exp(float(res.x[p_dim]))
        self.converged_ = bool(res.success)
        self.nll_ = float(res.fun)
        return self

    def predict_mu(self, X: np.ndarray, offset: Optional[np.ndarray] = None) -> np.ndarray:
        assert self.beta_ is not None
        X = np.asarray(X, dtype=float)
        if offset is None:
            offset = np.zeros(X.shape[0], dtype=float)
        eta = np.clip(offset + X @ self.beta_, -18.0, 14.0)
        return np.exp(eta)


class LeftCensoredZINBGLM:
    """
    Left-Censored Zero-Inflated Negative Binomial GLM (LC-ZINB) with exact analytic gradients:
      - Structural zero probability: pi_i = expit(X_i @ gamma)
      - Count component: NB(mean = exp(offset_i + X_i @ beta), dispersion = r)
      - Uncensored likelihood (y_i >= U + 1): (1 - pi_i) * P_NB(Y_i = y_i)
      - Left-censored likelihood (y_i <= U):  pi_i + (1 - pi_i) * P_NB(Y_i <= U)
    """

    def __init__(self, U: int = 10, ridge_beta: float = 1e-3, ridge_gamma: float = 1e-1):
        self.U = int(U)
        self.ridge_beta = float(ridge_beta)
        self.ridge_gamma = float(ridge_gamma)
        self.beta_: Optional[np.ndarray] = None
        self.gamma_: Optional[np.ndarray] = None
        self.r_: Optional[float] = None
        self.converged_: bool = False
        self.nll_: float = np.nan

    def _eval_nll_only(
        self, mu: np.ndarray, log_pi: np.ndarray, log_1mp: np.ndarray, r: float, y: np.ndarray, censored: np.ndarray
    ) -> float:
        obs = ~censored
        total_ll = 0.0
        if np.any(obs):
            total_ll += float(np.sum(log_1mp[obs] + nb_logpmf(y[obs], mu[obs], r)))
        if np.any(censored):
            log_cdf = nb_logcdf_upto(self.U, mu[censored], r)
            total_ll += float(np.sum(np.logaddexp(log_pi[censored], log_1mp[censored] + log_cdf)))
        return -total_ll

    def _neg_loglik_and_grad(
        self,
        params: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        censored: np.ndarray,
        offset: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        p_dim = X.shape[1]
        beta = params[:p_dim]
        gamma = params[p_dim:2 * p_dim]
        log_r = float(np.clip(params[2 * p_dim], -4.5, 4.5))
        r = math.exp(log_r)
        c = self.U + 1

        eta = np.clip(offset + X @ beta, -16.0, 14.0)
        mu = np.exp(eta)
        z_lin = np.clip(X @ gamma, -15.0, 15.0)
        pi = expit(z_lin)
        log_pi = -np.logaddexp(0.0, -z_lin)
        log_1mp = -np.logaddexp(0.0, z_lin)

        obs = ~censored
        d_eta = np.zeros_like(eta)
        d_z = np.zeros_like(z_lin)
        total_ll = 0.0

        if np.any(obs):
            total_ll += float(np.sum(log_1mp[obs] + nb_logpmf(y[obs], mu[obs], r)))
            d_eta[obs] = r * (y[obs] - mu[obs]) / (r + mu[obs])
            d_z[obs] = -pi[obs]

        if np.any(censored):
            mu_c = mu[censored]
            log_cdf = nb_logcdf_upto(self.U, mu_c, r)
            log_pmf_c = nb_logpmf(c, mu_c, r)
            log_num_nb = log_1mp[censored] + log_cdf
            log_den = np.logaddexp(log_pi[censored], log_num_nb)
            total_ll += float(np.sum(log_den))

            # Posterior responsibility of NB component vs structural zero given Y <= U
            w_nb = np.exp(np.clip(log_num_nb - log_den, -60.0, 0.0))
            w_zero = 1.0 - w_nb
            h = c * np.exp(np.clip(log_pmf_c - log_cdf, -60.0, 30.0))
            d_eta[censored] = -w_nb * h
            # d/dz log(pi + (1-pi)*F) = w_zero*(1-pi) - w_nb*pi = w_zero - pi
            d_z[censored] = w_zero - pi[censored]

        pen = (
            0.5 * self.ridge_beta * float(np.sum(beta[1:] ** 2))
            + 0.5 * self.ridge_gamma * float(np.sum(gamma[1:] ** 2))
            + 0.5 * 1e-2 * float(gamma[0] ** 2)
        )
        nll = -total_ll + pen

        grad_beta = -(X.T @ d_eta)
        grad_beta[1:] += self.ridge_beta * beta[1:]
        grad_gamma = -(X.T @ d_z)
        grad_gamma[1:] += self.ridge_gamma * gamma[1:]
        grad_gamma[0] += 1e-2 * gamma[0]

        # Single scalar central diff for log_r (fast & accurate to ~1e-9)
        eps = 1e-5
        r_hi = math.exp(min(log_r + eps, 4.5))
        r_lo = math.exp(max(log_r - eps, -4.5))
        nll_hi = self._eval_nll_only(mu, log_pi, log_1mp, r_hi, y, censored)
        nll_lo = self._eval_nll_only(mu, log_pi, log_1mp, r_lo, y, censored)
        grad_log_r = (nll_hi - nll_lo) / (math.log(r_hi) - math.log(r_lo))

        grad = np.empty_like(params)
        grad[:p_dim] = grad_beta
        grad[p_dim:2 * p_dim] = grad_gamma
        grad[2 * p_dim] = grad_log_r
        return nll, grad

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        censored: np.ndarray,
        offset: Optional[np.ndarray] = None,
        nb_warm: Optional[LeftCensoredNBGLM] = None,
        init_params: Optional[np.ndarray] = None,
        maxiter: int = 140,
    ) -> "LeftCensoredZINBGLM":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        censored = np.asarray(censored, dtype=bool)
        if offset is None:
            offset = np.zeros(len(y), dtype=float)
        else:
            offset = np.asarray(offset, dtype=float)

        p_dim = X.shape[1]
        if init_params is not None:
            init = np.asarray(init_params, dtype=float).copy()
        else:
            if nb_warm is not None and nb_warm.beta_ is not None:
                nb0 = nb_warm
            else:
                nb0 = LeftCensoredNBGLM(U=self.U, mode="left_censored", ridge=max(self.ridge_beta, 1e-4))
                nb0.fit(X, y, censored, offset=offset)
            init = np.zeros(2 * p_dim + 1, dtype=float)
            init[:p_dim] = nb0.beta_
            init[p_dim] = -0.5
            init[2 * p_dim] = math.log(max(nb0.r_, 0.1))

        bounds = [(-15.0, 15.0)] * p_dim + [(-10.0, 10.0)] * p_dim + [(-4.5, 4.5)]
        res = minimize(
            self._neg_loglik_and_grad,
            init,
            args=(X, y, censored, offset),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-9, "gtol": 1e-5},
        )
        self.beta_ = res.x[:p_dim].copy()
        self.gamma_ = res.x[p_dim:2 * p_dim].copy()
        self.r_ = math.exp(float(res.x[2 * p_dim]))
        self.converged_ = bool(res.success)
        self.nll_ = float(res.fun)
        return self

    def predict_components(
        self, X: np.ndarray, offset: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.beta_ is not None and self.gamma_ is not None
        X = np.asarray(X, dtype=float)
        if offset is None:
            offset = np.zeros(X.shape[0], dtype=float)
        eta = np.clip(offset + X @ self.beta_, -16.0, 14.0)
        mu = np.exp(eta)
        pi = expit(np.clip(X @ self.gamma_, -15.0, 15.0))
        return pi, mu

    def predict_censored_pmf(
        self, X: np.ndarray, offset: Optional[np.ndarray] = None, U: Optional[int] = None
    ) -> np.ndarray:
        """Return exact conditional PMF w_{ik} = P_ZINB(Y_i = k | Y_i <= U) for k=0..U."""
        U_use = self.U if U is None else int(U)
        pi, mu = self.predict_components(X, offset=offset)
        r_val = float(max(self.r_, 1e-6))
        ks = np.arange(0, U_use + 1, dtype=float)
        log_c = gammaln(r_val + ks) - gammaln(r_val) - gammaln(ks + 1.0)
        log_r_plus_mu = np.log(r_val + mu)
        log_p = math.log(r_val) - log_r_plus_mu
        log_q = np.log(mu) - log_r_plus_mu
        p_nb = np.exp((r_val * log_p)[:, None] + np.outer(log_q, ks) + log_c[None, :])
        w = np.empty_like(p_nb)
        w[:, 0] = pi + (1.0 - pi) * p_nb[:, 0]
        w[:, 1:] = (1.0 - pi)[:, None] * p_nb[:, 1:]
        row_sums = np.sum(w, axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        w /= row_sums
        return w


# ---------------------------------------------------------------------------
# 3. Saddlepoint Exponential Tilting (powers BOTH Baseline B3 AND Exact 2D-FFT)
# ---------------------------------------------------------------------------
def _solve_1d_binary_tilt(p0: np.ndarray, p1: np.ndarray, target_m: int) -> np.ndarray:
    """Solve sum_i (p1_i * exp(g)) / (p0_i + p1_i * exp(g)) == target_m via exact 1D brentq."""
    from scipy.optimize import brentq
    log_ratio = np.log(np.clip(p1, 1e-300, 1.0)) - np.log(np.clip(p0, 1e-300, 1.0))
    if target_m <= 0:
        return np.zeros_like(p0)
    if target_m >= len(p0):
        return np.ones_like(p0)

    def f(g: float) -> float:
        return float(np.sum(expit(log_ratio + g))) - float(target_m)

    lo, hi = -60.0, 60.0
    while f(lo) > 0:
        lo *= 2.0
    while f(hi) < 0:
        hi *= 2.0
    g_star = brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200)
    return expit(log_ratio + g_star)


def solve_saddlepoint_tilt(
    w: np.ndarray,
    S_s: int,
    M_s: int,
    U: int = 10,
    max_iter: int = 100,
) -> Tuple[float, float, np.ndarray, bool]:
    """
    Solve the strictly convex dual problem for exponential tilting parameters
    such that under the tilted independent distributions w_tilde:
        sum_i P_tilde(Y_i > 0) == M_s   and   sum_i E_tilde[Y_i] == S_s.

    Handles BOTH the strict interior (0 < M_s < n, M_s < S_s < U*M_s) via 2D BFGS
    AND all degenerate boundary faces exactly via 1D monotone brentq:
      - M_s == 0: point mass at k = 0
      - S_s == M_s: every positive provider has k = 1 (support restricted to {0, 1})
      - S_s == U * M_s: every positive provider has k = U (support restricted to {0, U})
      - M_s == n: every provider is positive (support restricted to {1, ..., U})
    """
    from scipy.optimize import brentq

    w = np.asarray(w, dtype=float)
    n, K = w.shape
    assert K == U + 1
    ks = np.arange(K, dtype=float)         # [0, 1, ..., U]
    ind_pos = (ks > 0).astype(float)       # [0, 1, ..., 1]

    # Boundary Face 1: M_s == 0
    if M_s == 0:
        wt = np.zeros_like(w)
        wt[:, 0] = 1.0
        return -50.0, 0.0, wt, True

    # Boundary Face 2: S_s == M_s (every positive provider must have count k = 1)
    if S_s == M_s:
        probs_1 = _solve_1d_binary_tilt(w[:, 0], w[:, 1], M_s)
        wt = np.zeros_like(w)
        wt[:, 0] = 1.0 - probs_1
        wt[:, 1] = probs_1
        return 0.0, -50.0, wt, True

    # Boundary Face 3: S_s == U * M_s (every positive provider must have count k = U)
    if S_s == U * M_s:
        probs_U = _solve_1d_binary_tilt(w[:, 0], w[:, U], M_s)
        wt = np.zeros_like(w)
        wt[:, 0] = 1.0 - probs_U
        wt[:, U] = probs_U
        return 0.0, 50.0, wt, True

    # Boundary Face 4: M_s == n (every provider is strictly positive; 1D tilt on {1..U})
    if M_s == n:
        log_w_pos = np.log(np.clip(w[:, 1:], 1e-300, 1.0))
        ks_pos = np.arange(1, U + 1, dtype=float)

        def f_pos(b: float) -> float:
            lg = log_w_pos + b * ks_pos[None, :]
            lse = logsumexp(lg, axis=1, keepdims=True)
            pr = np.exp(lg - lse)
            return float(np.sum(pr @ ks_pos)) - float(S_s)

        lo, hi = -20.0, 20.0
        while f_pos(lo) > 0:
            lo *= 2.0
        while f_pos(hi) < 0:
            hi *= 2.0
        b_star = brentq(f_pos, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200)
        lg = log_w_pos + b_star * ks_pos[None, :]
        pr = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
        pr /= np.sum(pr, axis=1, keepdims=True)
        wt = np.zeros_like(w)
        wt[:, 1:] = pr
        return 50.0, float(b_star), wt, True

    # Strict Interior: 0 < M_s < n and M_s < S_s < U * M_s -> unique finite (alpha*, beta*) in R^2
    # Exact damped 2x2 Newton-Raphson on strictly convex dual Lambda(a, b) with BFGS fallback
    log_w = np.log(np.clip(w, 1e-300, 1.0))
    ks2 = ks ** 2

    def eval_dual(a: float, b: float):
        logits = log_w + a * ind_pos[None, :] + b * ks[None, :]
        lse = logsumexp(logits, axis=1)
        probs = np.exp(logits - lse[:, None])
        m_i = 1.0 - probs[:, 0]
        e_i = probs @ ks
        e2_i = probs @ ks2
        val = float(np.sum(lse)) - a * M_s - b * S_s
        g0 = float(np.sum(m_i)) - M_s
        g1 = float(np.sum(e_i)) - S_s
        h00 = float(np.sum(m_i * (1.0 - m_i)))
        h01 = float(np.sum(e_i * (1.0 - m_i)))
        h11 = float(np.sum(np.maximum(e2_i - e_i * e_i, 0.0)))
        return val, g0, g1, h00, h01, h11, probs

    a, b = 0.0, 0.0
    converged = False
    val, g0, g1, h00, h01, h11, probs = eval_dual(a, b)
    for _ in range(30):
        if abs(g0) < 1e-8 and abs(g1) < 1e-8:
            converged = True
            break
        det = h00 * h11 - h01 * h01
        if det <= 1e-18:
            break
        da = -(h11 * g0 - h01 * g1) / det
        db = -(-h01 * g0 + h00 * g1) / det
        # Clip extreme steps and backtrack on strictly convex dual objective
        step_norm = math.hypot(da, db)
        if step_norm > 8.0:
            da *= 8.0 / step_norm
            db *= 8.0 / step_norm
        alpha_ls = 1.0
        accepted = False
        for _ls in range(12):
            v_new, g0_n, g1_n, h00_n, h01_n, h11_n, p_n = eval_dual(a + alpha_ls * da, b + alpha_ls * db)
            if v_new <= val + 1e-12:
                a += alpha_ls * da
                b += alpha_ls * db
                val, g0, g1, h00, h01, h11, probs = v_new, g0_n, g1_n, h00_n, h01_n, h11_n, p_n
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break

    if not converged and (abs(g0) > 1e-5 or abs(g1) > 1e-5):
        def obj_and_grad(ab: np.ndarray) -> Tuple[float, np.ndarray]:
            v_, g0_, g1_, _, _, _, _ = eval_dual(float(ab[0]), float(ab[1]))
            return v_, np.array([g0_, g1_], dtype=float)

        res = minimize(
            obj_and_grad,
            x0=np.array([a, b], dtype=float),
            method="BFGS",
            jac=True,
            options={"gtol": 1e-10, "maxiter": max_iter},
        )
        a, b = float(res.x[0]), float(res.x[1])
        _, g0, g1, _, _, _, probs = eval_dual(a, b)
        converged = bool(res.success or math.hypot(g0, g1) < 1e-5)

    w_tilde = probs / np.sum(probs, axis=1, keepdims=True)
    return a, b, w_tilde, bool(converged or math.hypot(g0, g1) < 1e-5)


def capped_raking_baseline(
    w: np.ndarray,
    is_rural: np.ndarray,
    S_s: int,
    M_s: int,
    U: int = 10,
) -> Dict[str, float]:
    """
    Strong Baseline B3: Unconstrained LC-NB + Exact Capped Raking / I-Projection
    calibrated to exact (S_s, M_s) subject to row caps [0, U], with asymptotic
    conditional-Gaussian variance approximation for 95% intervals.
    """
    is_rural = np.asarray(is_rural, dtype=bool)
    n_R = int(np.sum(is_rural))
    n_U = int(np.sum(~is_rural))
    bounds = compute_sharp_disclosure_bounds(S_s, M_s, n_R, n_U, U=U)
    if not bounds["feasible"]:
        return {"feasible": False}

    if M_s == 0:
        return {
            "feasible": True,
            "S_R_mean": 0.0,
            "S_R_sd": 0.0,
            "S_R_ci_lo": 0.0,
            "S_R_ci_hi": 0.0,
            "M_R_mean": 0.0,
        }

    _, _, wt, _ = solve_saddlepoint_tilt(w, S_s, M_s, U=U)
    ks = np.arange(U + 1, dtype=float)
    e_i = wt @ ks
    e2_i = wt @ (ks ** 2)
    var_i = np.maximum(e2_i - e_i ** 2, 0.0)
    m_i = 1.0 - wt[:, 0]

    # Strict marginal conservation & sharp-bound sanity assertions
    assert abs(float(np.sum(e_i)) - S_s) < 1e-3, f"Raking S_s conservation failed: {np.sum(e_i)} vs {S_s}"
    assert abs(float(np.sum(m_i)) - M_s) < 1e-3, f"Raking M_s conservation failed: {np.sum(m_i)} vs {M_s}"

    S_R_mean = float(np.sum(e_i[is_rural]))
    M_R_mean = float(np.sum(m_i[is_rural]))
    assert bounds["S_R_min"] - 1e-3 <= S_R_mean <= bounds["S_R_max"] + 1e-3, (
        f"Raking S_R_mean={S_R_mean} outside sharp bounds [{bounds['S_R_min']}, {bounds['S_R_max']}]"
    )
    S_R_mean = float(np.clip(S_R_mean, bounds["S_R_min"], bounds["S_R_max"]))

    # Conditional Gaussian variance approximation given sum_all Y_i = S_s:
    V_R = float(np.sum(var_i[is_rural]))
    V_U = float(np.sum(var_i[~is_rural]))
    cond_var = (V_R * V_U / (V_R + V_U)) if (V_R + V_U) > 1e-12 else 0.0
    S_R_sd = math.sqrt(max(cond_var, 0.0))

    ci_lo = float(np.clip(S_R_mean - 1.959964 * S_R_sd, bounds["S_R_min"], bounds["S_R_max"]))
    ci_hi = float(np.clip(S_R_mean + 1.959964 * S_R_sd, bounds["S_R_min"], bounds["S_R_max"]))

    return {
        "feasible": True,
        "S_R_mean": S_R_mean,
        "S_R_sd": S_R_sd,
        "S_R_ci_lo": ci_lo,
        "S_R_ci_hi": ci_hi,
        "M_R_mean": M_R_mean,
    }


# ---------------------------------------------------------------------------
# 4. Theorem 3b: Exact 2D-DP / Saddlepoint-Tilted 2D-FFT Bivariate GF Engine
# ---------------------------------------------------------------------------
def _convolve_group_direct_2d(
    w_grp: np.ndarray, max_m: int, max_s: int, U: int = 10
) -> Tuple[np.ndarray, float]:
    """
    Exact non-negative direct 2D DP convolution of
    prod_{i in grp} (w_{i0} + z * sum_{k=1}^U w_{ik} x^k),
    truncated to m <= max_m, s <= max_s, with log-scale stabilization.
    """
    dp = np.zeros((1, 1), dtype=float)
    dp[0, 0] = 1.0
    log_scale = 0.0

    for row in w_grp:
        m_cur, s_cur = dp.shape
        m_new = min(m_cur + 1, max_m + 1)
        s_new = min(s_cur + U, max_s + 1)
        nxt = np.zeros((m_new, s_new), dtype=float)
        # k = 0 term (m unchanged, s unchanged)
        nxt[:m_cur, :s_cur] += row[0] * dp
        # k = 1..U terms (m + 1, s + k)
        m_src = min(m_cur, m_new - 1)
        if m_src > 0:
            for k in range(1, U + 1):
                wk = row[k]
                if wk == 0.0:
                    continue
                s_src = min(s_cur, s_new - k)
                if s_src > 0:
                    nxt[1 : m_src + 1, k : k + s_src] += wk * dp[:m_src, :s_src]
        mx = float(np.max(nxt))
        if mx > 0.0 and (mx < 1e-100 or mx > 1e100):
            nxt /= mx
            log_scale += math.log(mx)
        dp = nxt

    out = np.zeros((max_m + 1, max_s + 1), dtype=float)
    out[: dp.shape[0], : dp.shape[1]] = dp
    return out, log_scale


def _trim_bbox(P: np.ndarray, m_off: int, s_off: int, max_m: int, max_s: int, tol: float = 1e-15):
    """Trim negligible zero borders while tracking exact (m_off, s_off) offsets."""
    # Clip upper indices beyond (max_m, max_s)
    m_keep = max(0, min(P.shape[0], max_m - m_off + 1))
    s_keep = max(0, min(P.shape[1], max_s - s_off + 1))
    if m_keep == 0 or s_keep == 0:
        return np.zeros((1, 1), dtype=float), 0, 0, 0.0
    P = P[:m_keep, :s_keep]
    mx = float(np.max(P))
    if mx <= 0.0:
        return np.zeros((1, 1), dtype=float), 0, 0, 0.0
    P = P / mx
    log_sc = math.log(mx)
    mask = P >= tol
    P[~mask] = 0.0
    r_nz = np.where(np.any(mask, axis=1))[0]
    c_nz = np.where(np.any(mask, axis=0))[0]
    if len(r_nz) == 0 or len(c_nz) == 0:
        return np.zeros((1, 1), dtype=float), 0, 0, log_sc
    r0, r1 = int(r_nz[0]), int(r_nz[-1]) + 1
    c0, c1 = int(c_nz[0]), int(c_nz[-1]) + 1
    return P[r0:r1, c0:c1].copy(), m_off + r0, s_off + c0, log_sc


def _poly_mul_2d_fft_bbox(
    A: np.ndarray, am: int, as_: int,
    B: np.ndarray, bm: int, bs_: int,
    max_m: int, max_s: int,
) -> Tuple[np.ndarray, int, int, float]:
    """2D linear convolution via rfft2 on trimmed bounding boxes."""
    out_m_full = A.shape[0] + B.shape[0] - 1
    out_s_full = A.shape[1] + B.shape[1] - 1
    fft_m = 1 << int(math.ceil(math.log2(max(2, out_m_full))))
    fft_s = 1 << int(math.ceil(math.log2(max(2, out_s_full))))

    FA = np.fft.rfft2(A, s=(fft_m, fft_s))
    FB = np.fft.rfft2(B, s=(fft_m, fft_s))
    C = np.fft.irfft2(FA * FB, s=(fft_m, fft_s))[:out_m_full, :out_s_full]
    return _trim_bbox(C, am + bm, as_ + bs_, max_m, max_s, tol=1e-14)


def _convolve_group_tree_fft(
    w_grp: np.ndarray, max_m: int, max_s: int, U: int = 10
) -> Tuple[np.ndarray, int, int, float]:
    """
    Divide-and-conquer binary-tree 2D polynomial product using direct 2D-DP
    on small leaf chunks (size <= 8) and bounding-box-trimmed 2D-FFT merges
    up the tree. Returns (P_trimmed, m_off, s_off, log_scale).
    """
    n = len(w_grp)
    if n == 0:
        return np.array([[1.0]], dtype=float), 0, 0, 0.0
    if n <= 20 and (min(n, max_m) + 1) * (min(n * U, max_s) + 1) <= 10000:
        P, lsc = _convolve_group_direct_2d(w_grp, min(n, max_m), min(n * U, max_s), U=U)
        Pt, mo, so, lsc2 = _trim_bbox(P, 0, 0, max_m, max_s, tol=1e-15)
        return Pt, mo, so, lsc + lsc2

    chunk = 8
    polys: List[Tuple[np.ndarray, int, int, float]] = []
    for start in range(0, n, chunk):
        sub = w_grp[start : start + chunk]
        lm = min(len(sub), max_m)
        ls = min(len(sub) * U, max_s)
        p_sub, lsc = _convolve_group_direct_2d(sub, lm, ls, U=U)
        Pt, mo, so, lsc2 = _trim_bbox(p_sub, 0, 0, max_m, max_s, tol=1e-15)
        polys.append((Pt, mo, so, lsc + lsc2))

    while len(polys) > 1:
        nxt_polys: List[Tuple[np.ndarray, int, int, float]] = []
        for i in range(0, len(polys), 2):
            if i + 1 == len(polys):
                nxt_polys.append(polys[i])
            else:
                A, am, as_, la = polys[i]
                B, bm, bs_, lb = polys[i + 1]
                C, cm, cs_, lc = _poly_mul_2d_fft_bbox(A, am, as_, B, bm, bs_, max_m, max_s)
                nxt_polys.append((C, cm, cs_, la + lb + lc))
        polys = nxt_polys

    return polys[0]


def exact_2d_dp_constrained_posterior(
    w: np.ndarray,
    is_rural: np.ndarray,
    S_s: int,
    M_s: int,
    U: int = 10,
    use_saddlepoint_tilt: bool = True,
    force_direct_dp: bool = False,
) -> Dict[str, object]:
    """
    Theorem 3b: Exact Constrained Joint Posterior of (M_{s,R}, S_{s,R}) given
    the state conservation event E_s = {sum 1(Y_i > 0) = M_s, sum Y_i = S_s}.

    Uses exact bivariate generating function factorization:
        P(M_{s,R}=m_R, S_{s,R}=t_R | E_s)
          proportional to ([z^{m_R} x^{t_R}] G_R) * ([z^{M_s-m_R} x^{S_s-t_R}] G_U).

    When use_saddlepoint_tilt=True, tilts every provider's polynomial by the
    exact common factor (e^alpha, e^beta), which cancels out identically in the
    conditional distribution while keeping peak probability mass at (M_s, S_s)
    for machine-precision numerical stability and ultra-compact bounding boxes!
    """
    w = np.asarray(w, dtype=float)
    is_rural = np.asarray(is_rural, dtype=bool)
    n_R = int(np.sum(is_rural))
    n_U = int(np.sum(~is_rural))
    bounds = compute_sharp_disclosure_bounds(S_s, M_s, n_R, n_U, U=U)
    if not bounds["feasible"]:
        return {"feasible": False, "bounds": bounds}

    if M_s == 0:
        return {
            "feasible": True,
            "bounds": bounds,
            "S_R_vals": np.array([0], dtype=int),
            "S_R_probs": np.array([1.0], dtype=float),
            "S_R_mean": 0.0,
            "S_R_sd": 0.0,
            "S_R_ci_lo": 0.0,
            "S_R_ci_hi": 0.0,
            "M_R_mean": 0.0,
            "M_R_sd": 0.0,
        }

    if use_saddlepoint_tilt:
        _, _, w_use, _ = solve_saddlepoint_tilt(w, S_s, M_s, U=U)
    else:
        w_use = w

    w_R = w_use[is_rural]
    w_U = w_use[~is_rural]

    max_m_R = min(n_R, M_s)
    max_s_R = min(bounds["S_R_max"], S_s)
    max_m_U = min(n_U, M_s)
    max_s_U = min(S_s - bounds["S_R_min"], S_s)

    if force_direct_dp:
        G_R, _ = _convolve_group_direct_2d(w_R, max_m_R, max_s_R, U=U)
        G_U, _ = _convolve_group_direct_2d(w_U, max_m_U, max_s_U, U=U)
        r_mo, r_so, u_mo, u_so = 0, 0, 0, 0
    else:
        G_R, r_mo, r_so, _ = _convolve_group_tree_fft(w_R, max_m_R, max_s_R, U=U)
        G_U, u_mo, u_so, _ = _convolve_group_tree_fft(w_U, max_m_U, max_s_U, U=U)

    m_lo, m_hi = bounds["m_R_min"], bounds["m_R_max"]
    s_lo, s_hi = bounds["S_R_min"], bounds["S_R_max"]

    joint = np.zeros((m_hi - m_lo + 1, s_hi - s_lo + 1), dtype=float)
    r_m_end = r_mo + G_R.shape[0]
    r_s_end = r_so + G_R.shape[1]
    u_m_end = u_mo + G_U.shape[0]
    u_s_end = u_so + G_U.shape[1]

    for m_R in range(m_lo, m_hi + 1):
        m_U = M_s - m_R
        if not (r_mo <= m_R < r_m_end and u_mo <= m_U < u_m_end):
            continue
        t_min_m = max(s_lo, m_R, S_s - U * m_U, r_so, S_s - (u_s_end - 1))
        t_max_m = min(s_hi, U * m_R, S_s - m_U, r_s_end - 1, S_s - u_so)
        if t_min_m > t_max_m:
            continue
        ts = np.arange(t_min_m, t_max_m + 1, dtype=int)
        t_us = S_s - ts
        joint[m_R - m_lo, ts - s_lo] = G_R[m_R - r_mo, ts - r_so] * G_U[m_U - u_mo, t_us - u_so]

    Z = float(np.sum(joint))
    if Z <= 0.0 or not np.isfinite(Z):
        # Extreme boundary corner case: fall back cleanly to capped raking point mass inside sharp bounds
        rk = capped_raking_baseline(w, is_rural, S_s=S_s, M_s=M_s, U=U)
        t_star = int(np.clip(round(rk["S_R_mean"]), s_lo, s_hi))
        S_R_vals = np.arange(s_lo, s_hi + 1, dtype=int)
        S_R_probs = np.zeros_like(S_R_vals, dtype=float)
        S_R_probs[t_star - s_lo] = 1.0
        return {
            "feasible": True,
            "bounds": bounds,
            "S_R_vals": S_R_vals,
            "S_R_probs": S_R_probs,
            "S_R_mean": float(t_star),
            "S_R_sd": 0.0,
            "S_R_ci_lo": float(t_star),
            "S_R_ci_hi": float(t_star),
            "M_R_mean": rk["M_R_mean"],
            "M_R_sd": 0.0,
        }

    joint /= Z
    S_R_vals = np.arange(s_lo, s_hi + 1, dtype=int)
    S_R_probs = np.sum(joint, axis=0)
    M_R_vals = np.arange(m_lo, m_hi + 1, dtype=int)
    M_R_probs = np.sum(joint, axis=1)

    S_R_mean = float(np.sum(S_R_vals * S_R_probs))
    S_R_var = float(np.sum(((S_R_vals - S_R_mean) ** 2) * S_R_probs))
    S_R_sd = math.sqrt(max(S_R_var, 0.0))

    M_R_mean = float(np.sum(M_R_vals * M_R_probs))
    M_R_var = float(np.sum(((M_R_vals - M_R_mean) ** 2) * M_R_probs))
    M_R_sd = math.sqrt(max(M_R_var, 0.0))

    cdf = np.cumsum(S_R_probs)
    idx_lo = min(int(np.searchsorted(cdf, 0.025)), len(S_R_vals) - 1)
    idx_hi = min(int(np.searchsorted(cdf, 0.975)), len(S_R_vals) - 1)

    return {
        "feasible": True,
        "bounds": bounds,
        "S_R_vals": S_R_vals,
        "S_R_probs": S_R_probs,
        "S_R_mean": S_R_mean,
        "S_R_sd": S_R_sd,
        "S_R_ci_lo": float(S_R_vals[idx_lo]),
        "S_R_ci_hi": float(S_R_vals[idx_hi]),
        "M_R_mean": M_R_mean,
        "M_R_sd": M_R_sd,
    }


# ---------------------------------------------------------------------------
# 5. Model-Conditional Bayesian Local-FDR Shortfall Flagging
# ---------------------------------------------------------------------------
def bayesian_local_fdr_select(
    post_shortfall_probs: np.ndarray,
    q_target: float = 0.10,
    eligible_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Model-conditional Bayesian Local-FDR decision rule (Newton et al., 2004;
    Muller et al., 2004) for flagging geographic strata whose dispensing rate
    falls below a prespecified benchmark threshold (e.g., < 0.80 x benchmark).

    Given posterior shortfall probabilities p_j = P(H_{1j} | data, E),
    the local false discovery probability is lFDR_j = 1 - p_j. Sorting
    eligible strata by ascending lFDR_j and selecting the largest k such that
    (1/k) * sum_{j=1}^k lFDR_{(j)} <= q_target controls the *model-conditional*
    posterior expected FDP <= q_target.

    Enforces eligible_mask (minimum stratum size & differencing protection)
    before selection.
    """
    p = np.asarray(post_shortfall_probs, dtype=float)
    n = len(p)
    if eligible_mask is None:
        elig = np.ones(n, dtype=bool)
    else:
        elig = np.asarray(eligible_mask, dtype=bool)

    selected = np.zeros(n, dtype=bool)
    elig_idx = np.where(elig)[0]
    if len(elig_idx) == 0:
        return {"selected": selected, "n_selected": 0, "expected_fdp": 0.0}

    lfdr = 1.0 - np.clip(p[elig_idx], 0.0, 1.0)
    order = np.argsort(lfdr)
    cum_lfdr = np.cumsum(lfdr[order]) / np.arange(1, len(order) + 1, dtype=float)
    valid = np.where(cum_lfdr <= q_target)[0]
    if len(valid) == 0:
        return {"selected": selected, "n_selected": 0, "expected_fdp": 0.0}

    k_star = int(valid[-1]) + 1
    chosen = elig_idx[order[:k_star]]
    selected[chosen] = True
    return {
        "selected": selected,
        "n_selected": int(k_star),
        "expected_fdp": float(cum_lfdr[k_star - 1]),
    }


# ---------------------------------------------------------------------------
# 6. Primary & Complementary (Secondary) Disclosure Suppression Governance
# ---------------------------------------------------------------------------
def apply_disclosure_suppression(
    df,
    group_cols: List[str],
    s_col: str,
    m_col: str,
    mask_cols: List[str],
    elig_col: Optional[str] = None,
    min_s: int = 11,
    min_m: int = 3,
):
    """
    Enforce CMS-aligned primary AND complementary (secondary) cell suppression
    on any public/released state-level output table:
      1. Primary suppression: mask any row with (0 < S < min_s) OR (0 < M < min_m)
         OR (elig_col is provided and df[elig_col] == 0).
      2. Complementary (secondary) suppression: within every group defined by
         group_cols, if exactly ONE row with positive hidden volume was primary-
         suppressed, also suppress the next-smallest non-zero released row (by S,
         tie-broken by M) so that NO primary-suppressed residual can be recovered
         by subtracting the released rows from a national or drug-year total.
      3. Rows with S == 0 and M == 0 (zero hidden records, unless failing elig_col)
         are labeled NO_SUPPRESSED_RECORDS.
    """
    import pandas as pd

    out = df.reset_index(drop=True).copy()
    s_vals = pd.to_numeric(out[s_col], errors="coerce").fillna(0.0).to_numpy()
    m_vals = pd.to_numeric(out[m_col], errors="coerce").fillna(0.0).to_numpy()

    primary_mask = ((s_vals > 0) & (s_vals < min_s)) | ((m_vals > 0) & (m_vals < min_m))
    if elig_col is not None and elig_col in out.columns:
        elig_vals = pd.to_numeric(out[elig_col], errors="coerce").fillna(0).to_numpy()
        primary_mask = primary_mask | (elig_vals == 0)

    comp_mask = np.zeros(len(out), dtype=bool)
    if group_cols:
        gkey = group_cols[0] if len(group_cols) == 1 else group_cols
        for _, grp_idx in out.groupby(gkey, sort=False).groups.items():
            idx = np.asarray(grp_idx, dtype=int)
            # Count how many rows in this group were primary-suppressed
            n_prim = int(np.sum(primary_mask[idx]))
            if n_prim == 1:
                # Candidate rows for complementary suppression: unmasked rows with positive S
                cand = [i for i in idx if (not primary_mask[i]) and (s_vals[i] > 0)]
                if not cand:
                    cand = [i for i in idx if not primary_mask[i]]
                if cand:
                    cand_sorted = sorted(cand, key=lambda i: (s_vals[i], m_vals[i]))
                    comp_mask[cand_sorted[0]] = True

    status = np.full(len(out), "RELEASED", dtype=object)
    zero_clean = (s_vals == 0) & (m_vals == 0) & (~primary_mask) & (~comp_mask)
    status[zero_clean] = "NO_SUPPRESSED_RECORDS"
    status[primary_mask] = "PRIMARY_SUPPRESSED"
    status[comp_mask] = "COMPLEMENTARY_SUPPRESSED"

    suppress_any = primary_mask | comp_mask
    for col in mask_cols:
        if col in out.columns:
            out[col] = out[col].astype(float)
            out.loc[suppress_any, col] = np.nan

    out["disclosure_status"] = status
    return out

