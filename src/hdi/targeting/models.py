"""MACT-CS v2 (Multi-Analog Causal-Transfer & Conformal-Inspired Risk-Gated Selection) + 10 Baselines.

Implements the MACT-CS framework and comparator suite:
  1. External comparator suite (10 comparators):
       - B1_Equal_RF_Composite (equal-weight RF + generic linear proxy composite)
       - B2_Pooled_Ridge_Linear (pooled L2 logistic + Ridge interaction)
       - B3_Pooled_HGBT (pooled HistGradientBoosting with analog metadata)
       - B4_Equal_MultiAnalog (equal-weight multi-analog uplift, no similarity weighting or MNAR debiasing)
       - B5_Naive_Proxy_Uplift (similarity-weighted uplift ignoring MNAR attenuation, kappa = 1)
       - B6_Outcome_Only_Target (calibrated Stage-1 P(Adopt)*Depth — Sure-Thing Trap)
       - B7_Orthog_RF_Approx (cross-fitted orthogonalized Random Forest approximation)
       - B8_DR_Learner (Kennedy 2023 doubly-robust pseudo-outcome learner)
       - B9_Standard_R_Learner (Nie & Wager 2021 standard R-learner without MNAR debiasing)
       - B10_PU_IPW_Misclass (Mahajan 2006 / Kreider et al. 2012 IPW misclassification correction; unclipped primary)
  2. Clean one-factor-at-a-time ablations isolating:
       - Abl_No_Sim_Weight (w_k = 1/K, keeps MNAR debiasing & LOAO blend)
       - Abl_No_MNAR_Debias (kappa = 1, keeps similarity weighting & LOAO blend)
       - Abl_MNAR_R_Only (alpha = 1.0, pure zero-division MNAR-R)
       - Abl_MNAR_T_Only (alpha = 0.0, pure Theorem-1-debiased HGBT T-learner)
  3. Data-driven LOAO-CV blend weight alpha_hat_LOAO in [0, 1].
  4. Theorem 2: Exact Binary-Outcome-Feasible Sharp Partial-Identification Bounds [tau_L(x), tau_U(x)]
     returning empty sets (NaN) whenever assumptions are incompatible with the data, alongside a
     separately labeled assumption-relaxation sensitivity projection.
  5. Exact Jin & Candes (2026, Biometrika, Eq. 6 & Algorithm 1) Weighted Conformal Selection with
     Heterogeneous Pruning (WCS-Pruned), framed transparently as conformal-inspired empirical
     risk-gating when weights and calibration outcomes are estimated.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def _logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _rbf_mmd_sq(X1: np.ndarray, X2: np.ndarray, max_n: int = 300) -> float:
    """Subsampled unbiased RBF-kernel MMD^2 between standardized covariate matrices."""
    rng = np.random.default_rng(0)
    if len(X1) > max_n:
        X1 = X1[rng.choice(len(X1), max_n, replace=False)]
    if len(X2) > max_n:
        X2 = X2[rng.choice(len(X2), max_n, replace=False)]
    d_xx = np.sum((X1[:, None, :] - X1[None, :, :]) ** 2, axis=-1)
    d_yy = np.sum((X2[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
    d_xy = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
    gamma = 1.0 / max(float(np.median(d_xy)), 1.0)
    return float(max(0.0, np.exp(-gamma * d_xx).mean() + np.exp(-gamma * d_yy).mean() - 2.0 * np.exp(-gamma * d_xy).mean()))


def _newton_prior_shift(logits: np.ndarray, target_prev: float) -> Tuple[np.ndarray, float]:
    """Exact 1D Newton-Raphson marginal prior-odds shift recalibration (Saerens et al. 2002)."""
    target_prev = float(np.clip(target_prev, 1e-4, 0.999))
    base_p = float(np.clip(_sigmoid(logits).mean(), 1e-4, 0.999))
    delta = float(np.log(target_prev / (1.0 - target_prev)) - np.log(base_p / (1.0 - base_p)))
    for _ in range(15):
        p = _sigmoid(logits + delta)
        err = float(p.mean() - target_prev)
        if abs(err) < 1e-7:
            break
        deriv = float(np.mean(p * (1.0 - p))) + 1e-8
        delta -= np.clip(err / deriv, -2.5, 2.5)
    return _sigmoid(logits + delta), delta


def compute_mnar_attenuation_factor(
    pz_hat: np.ndarray,
    rho: np.ndarray,
    eps: np.ndarray | float = 0.0,
    e_max: float = 0.90,
    kappa_min: float = 0.15,
) -> np.ndarray:
    """Exact attenuation factor kappa_{rho, eps}(x) under Z = W*R + (1-W)*F.

    Theorem 1 (eps=0): kappa(x) = (1 - e(x)) / (1 - rho(x)*e(x)) where e(x) = p_Z(x)/rho(x).
    Theorem 2 (eps>=0): kappa_{rho, eps}(x) = ((p_Z - eps)*(rho - p_Z)) / ((rho - eps)*p_Z*(1 - p_Z)),
    which equals P(W=1|Z=1,x) - P(W=1|Z=0,x) and reduces identically to Theorem 1 when eps=0.
    """
    pz = np.clip(np.asarray(pz_hat, dtype=float), 1e-4, 0.98)
    rh = np.clip(np.asarray(rho, dtype=float), 1e-3, 0.999)
    ep = np.broadcast_to(np.asarray(eps, dtype=float), pz.shape)
    ep = np.clip(ep, 0.0, np.minimum(0.40, pz * 0.95))

    # Enforce positivity feasibility: e(x) = (p_Z - eps)/(rho - eps) <= e_max
    # => rho >= eps + (p_Z - eps)/e_max
    rh_feas = np.maximum(rh, ep + (pz - ep) / float(np.clip(e_max, 0.20, 0.98)))
    rh_feas = np.clip(rh_feas, pz + 1e-4, 0.999)

    num = (pz - ep) * (rh_feas - pz)
    den = (rh_feas - ep) * pz * (1.0 - pz)
    kappa = np.where(den > 1e-10, num / np.maximum(den, 1e-10), 1.0)
    return np.clip(kappa, kappa_min, 1.0)


def compute_mnar_partial_id_bounds(
    tau_proxy: np.ndarray,
    pz_hat: np.ndarray,
    rho_low: np.ndarray,
    rho_high: np.ndarray,
    eps_max: float = 0.0,
    e_max: float = 1.0,
    kappa_min: float = 0.0,
    p1_hat: Optional[np.ndarray] = None,
    p0_hat: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Theorem 2 (Binary-Outcome-Feasible Sharp Partial-Identification Bounds).

    Given observable (p_Z, p_1, p_0) with m = p_Z*p_1 + (1-p_Z)*p_0 and tau_proxy = p_1 - p_0,
    any valid binary DGP (Y in {0,1}) satisfying non-differential misclassification Z = W*R + (1-W)*F
    with 0 <= mu_0(rho, eps), mu_1(rho, eps) <= 1 must satisfy the necessary and sufficient conditions:
      - When p_1 >= p_0:  rho >= rho_bin := P(Z=1|Y=1,x) = p_1*p_Z/m,  eps <= eps_bin := P(Z=1|Y=0,x) = (1-p_1)*p_Z/(1-m)
      - When p_1 <  p_0:  rho >= rho_bin := P(Z=1|Y=0,x) = (1-p_1)*p_Z/(1-m),  eps <= eps_bin := P(Z=1|Y=1,x) = p_1*p_Z/m

    Strict Assumption Handling:
      - When rho_U < rho_bin(x) (or rho_U <= p_Z), the intersection of the analyst's sensitivity box
        [rho_L, rho_U] x [0, eps_U] with binary-outcome feasibility is EMPTY. For those units,
        `prior_inconsistent` is 1.0 and the exact sharp identified set (`tau_L`, `tau_U`, `width`)
        returns `np.nan` (never silently altering the analyst's assumptions).
      - Separately, `tau_L_relaxed` and `tau_U_relaxed` report an explicit assumption-relaxation
        sensitivity projection setting rho_U_rel = max(rho_U, rho_bin) to retain the full sample.
      - Implied extreme probabilities `mu0_unclipped` and `mu1_unclipped` are computed WITHOUT
        clipping to [0, 1] so feasibility can be audited directly.
    """
    tp = np.asarray(tau_proxy, dtype=float)
    pz = np.clip(np.asarray(pz_hat, dtype=float), 1e-4, 0.98)
    rl = np.clip(np.asarray(rho_low, dtype=float), 1e-3, 0.999)
    rh = np.clip(np.maximum(np.asarray(rho_high, dtype=float), rl), 1e-3, 0.999)
    ep_u = np.broadcast_to(np.asarray(eps_max, dtype=float), pz.shape).copy()

    if p1_hat is not None and p0_hat is not None:
        p1 = np.clip(np.asarray(p1_hat, dtype=float), 1e-6, 1.0 - 1e-6)
        p0 = np.clip(np.asarray(p0_hat, dtype=float), 1e-6, 1.0 - 1e-6)
        tp = p1 - p0
        m = np.clip(pz * p1 + (1.0 - pz) * p0, 1e-6, 1.0 - 1e-6)
        pz_given_y1 = np.clip((p1 * pz) / m, 1e-6, 0.9999)
        pz_given_y0 = np.clip(((1.0 - p1) * pz) / (1.0 - m), 1e-6, 0.9999)

        pos = tp >= 0.0
        rho_bin = np.where(pos, pz_given_y1, pz_given_y0)
        eps_bin = np.where(pos, pz_given_y0, pz_given_y1)

        # Optional positivity cap e(x) <= e_max imposes rho >= eps + (p_Z - eps)/e_max
        e_cap = float(np.clip(e_max, 0.20, 1.0))
        rho_pos_min = pz / e_cap if e_cap < 1.0 else pz
        rho_min_req = np.maximum(rho_bin, rho_pos_min + 1e-6)

        # Exact empty-set detection under original analyst assumptions [rl, rh] x [0, ep_u]
        prior_inconsistent = (rh < rho_min_req) | (rh <= pz + 1e-6)
        feasible_mask = ~prior_inconsistent

        # Sharp binary-feasible intersection on feasible units (NO silent change of rh!)
        rl_feas = np.maximum(rl, rho_min_req)
        rh_feas = rh
        ep_feas = np.clip(np.minimum(ep_u, eps_bin), 0.0, np.maximum(pz - 1e-6, 0.0))

        def _exact_kappa(r_arr, e_arr):
            num = (pz - e_arr) * (r_arr - pz)
            den = (r_arr - e_arr) * pz * (1.0 - pz)
            k = np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)
            if kappa_min > 0.0:
                k = np.clip(k, kappa_min, 1.0)
            return k

        # Exact sharp bounds on feasible units; NaN (empty set) where prior_inconsistent
        kappa_lo = np.where(feasible_mask, _exact_kappa(np.minimum(rl_feas, rh_feas), ep_feas), np.nan)
        kappa_hi = np.where(feasible_mask, _exact_kappa(rh_feas, np.zeros_like(ep_feas)), np.nan)
        kappa_hi = np.where(feasible_mask, np.maximum(kappa_hi, kappa_lo), np.nan)

        v1 = np.where(feasible_mask, tp / kappa_hi, np.nan)
        v2 = np.where(feasible_mask, tp / kappa_lo, np.nan)
        tau_L = np.where(feasible_mask, np.minimum(v1, v2), np.nan)
        tau_U = np.where(feasible_mask, np.maximum(v1, v2), np.nan)

        # UNCLIPPED implied (mu0, mu1) at the most extreme de-attenuated feasible endpoint (rl_feas, ep_feas)
        r_ext = np.where(feasible_mask, np.minimum(rl_feas, rh_feas), np.nan)
        q1_ext = (r_ext * (pz - ep_feas)) / (pz * (r_ext - ep_feas))
        q0_ext = ((1.0 - r_ext) * (pz - ep_feas)) / ((1.0 - pz) * (r_ext - ep_feas))
        tau_ext = tp / (q1_ext - q0_ext)
        mu0_unclipped = p0 - q0_ext * tau_ext
        mu1_unclipped = p1 + (1.0 - q1_ext) * tau_ext

        # Separately labeled assumption-relaxation sensitivity (relaxes rh -> max(rh, rho_min_req))
        rl_rel = np.clip(np.maximum(rl, rho_min_req), pz + 1e-6, 0.9999)
        rh_rel = np.clip(np.maximum(rh, rl_rel), pz + 1e-6, 0.9999)
        ep_rel = np.clip(np.minimum(ep_u, eps_bin), 0.0, np.maximum(pz - 1e-6, 0.0))
        k_lo_rel = _exact_kappa(rl_rel, ep_rel)
        k_hi_rel = np.maximum(_exact_kappa(rh_rel, np.zeros_like(ep_rel)), k_lo_rel)
        vr1 = tp / k_hi_rel
        vr2 = tp / k_lo_rel
        tau_L_rel = np.minimum(vr1, vr2)
        tau_U_rel = np.maximum(vr1, vr2)

        return {
            "tau_L": tau_L,
            "tau_U": tau_U,
            "width": tau_U - tau_L,
            "kappa_min": kappa_lo,
            "kappa_max": kappa_hi,
            "rho_bin": rho_bin,
            "eps_bin": eps_bin,
            "prior_inconsistent": prior_inconsistent.astype(float),
            "prior_falsified": prior_inconsistent.astype(float),
            "feasible_mask": feasible_mask,
            "mu0_unclipped": mu0_unclipped,
            "mu1_unclipped": mu1_unclipped,
            "tau_L_relaxed": tau_L_rel,
            "tau_U_relaxed": tau_U_rel,
            "width_relaxed": tau_U_rel - tau_L_rel,
        }

    # Fallback conservative sensitivity bounds if marginal p1, p0 are not supplied
    kappa_lo = compute_mnar_attenuation_factor(pz, rl, eps=ep_u, e_max=min(e_max, 0.95), kappa_min=max(kappa_min, 0.05))
    kappa_hi = compute_mnar_attenuation_factor(pz, rh, eps=0.0, e_max=min(e_max, 0.95), kappa_min=max(kappa_min, 0.05))
    kappa_hi = np.maximum(kappa_hi, kappa_lo)
    v1 = tp / kappa_hi
    v2 = tp / kappa_lo
    tau_L = np.minimum(v1, v2)
    tau_U = np.maximum(v1, v2)
    return {
        "tau_L": tau_L,
        "tau_U": tau_U,
        "kappa_min": kappa_lo,
        "kappa_max": kappa_hi,
        "width": tau_U - tau_L,
    }


def compute_analog_transfer_weights(
    analogs: List[Dict],
    target_X: np.ndarray,
    target_attrs: np.ndarray,
    theta: Optional[float] = None,
    lam_theta: float = 0.0005,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute pre-launch composite distance d_{k,*} and LOAO similarity-weighted EB stacking weights."""
    K = len(analogs)
    X_all = np.vstack([a["X"] for a in analogs] + [target_X])
    mu_x = X_all.mean(axis=0)
    sd_x = X_all.std(axis=0) + 1e-8

    Xs = [(a["X"] - mu_x) / sd_x for a in analogs]
    Xt = (target_X - mu_x) / sd_x

    attrs = np.vstack([a["market_attrs"] for a in analogs])
    attr_sd = attrs.std(axis=0) + 1e-8

    d_prod_t = np.array([np.linalg.norm((a["market_attrs"] - target_attrs) / attr_sd) for a in analogs])
    d_cov_t = np.array([np.sqrt(_rbf_mmd_sq(Xs[k], Xt)) for k in range(K)])
    d_prod_scale = float(d_prod_t.mean() + 1e-8)
    d_cov_scale = float(d_cov_t.mean() + 1e-8)
    d_t = 0.75 * (d_prod_t / d_prod_scale) + 0.25 * (d_cov_t / d_cov_scale)

    if theta is None:
        D_pair = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                if i != j:
                    dp = np.linalg.norm((analogs[i]["market_attrs"] - analogs[j]["market_attrs"]) / attr_sd) / d_prod_scale
                    dc = np.sqrt(_rbf_mmd_sq(Xs[i], Xs[j])) / d_cov_scale
                    D_pair[i, j] = 0.75 * dp + 0.25 * dc

        adopt_models = []
        r_nuis = []
        for k in range(K):
            clf = LogisticRegression(max_iter=300).fit(Xs[k], analogs[k]["Y_obs"])
            adopt_models.append(clf)
            m_k = clf.predict_proba(Xs[k])[:, 1]
            pz_k = LogisticRegression(max_iter=300).fit(Xs[k], analogs[k]["Z_obs"]).predict_proba(Xs[k])[:, 1]
            r_nuis.append((analogs[k]["Y_obs"] - m_k, analogs[k]["Z_obs"] - pz_k))

        cross_logits = [[None] * K for _ in range(K)]
        for j in range(K):
            pi_j = float(np.clip(analogs[j]["Y_obs"].mean(), 0.005, 0.95))
            for k in range(K):
                if k != j:
                    raw_lg = _logit(adopt_models[k].predict_proba(Xs[j])[:, 1])
                    p_cal, _ = _newton_prior_shift(raw_lg, pi_j)
                    cross_logits[j][k] = _logit(p_cal)

        tau_lin_coefs = []
        for k in range(K):
            y_res, z_res = r_nuis[k]
            Phi_k = np.column_stack([np.ones(len(Xs[k])), Xs[k]])
            rd = Ridge(alpha=10.0, fit_intercept=False).fit(Phi_k * z_res[:, None], y_res)
            tau_lin_coefs.append(rd.coef_)

        cross_tau = [[None] * K for _ in range(K)]
        for j in range(K):
            Phi_j = np.column_stack([np.ones(len(Xs[j])), Xs[j]])
            for k in range(K):
                if k != j:
                    cross_tau[j][k] = Phi_j @ tau_lin_coefs[k]

        # Compute equal-weight baseline losses to put adoption log-loss and causal R-loss on commensurate scale
        ll_base, rl_base = 0.0, 0.0
        for j in range(K):
            others = [k for k in range(K) if k != j]
            w0 = np.full(len(others), 1.0 / len(others))
            p0 = np.clip(_sigmoid(sum(w0[idx] * cross_logits[j][k] for idx, k in enumerate(others))), 1e-6, 1.0 - 1e-6)
            y_j = analogs[j]["Y_obs"]
            ll_base += float(-np.mean(y_j * np.log(p0) + (1.0 - y_j) * np.log(1.0 - p0)))
            y_res, z_res = r_nuis[j]
            t0 = sum(w0[idx] * cross_tau[j][k] for idx, k in enumerate(others))
            rl_base += float(np.mean((y_res - z_res * t0) ** 2))

        def loao_obj(th: float) -> float:
            ll_tot, rl_tot = 0.0, 0.0
            for j in range(K):
                others = [k for k in range(K) if k != j]
                ds = np.array([D_pair[j, k] for k in others])
                w = np.exp(-th * ds)
                w = w / (w.sum() + 1e-12)
                comb_lg = sum(w[idx] * cross_logits[j][k] for idx, k in enumerate(others))
                p_hat = np.clip(_sigmoid(comb_lg), 1e-6, 1.0 - 1e-6)
                y_j = analogs[j]["Y_obs"]
                ll_tot += float(-np.mean(y_j * np.log(p_hat) + (1.0 - y_j) * np.log(1.0 - p_hat)))
                comb_tau = sum(w[idx] * cross_tau[j][k] for idx, k in enumerate(others))
                y_res, z_res = r_nuis[j]
                rl_tot += float(np.mean((y_res - z_res * comb_tau) ** 2))
            # Causal-prioritized relative loss (10% adoption calibration + 90% causal R-loss) + tiny L2 prior
            return 0.10 * (ll_tot / max(ll_base, 1e-6)) + 0.90 * (rl_tot / max(rl_base, 1e-6)) + lam_theta * (th ** 2)

        opt = minimize_scalar(loao_obj, bounds=(0.0, 8.0), method="bounded")
        theta = float(opt.x)

    w_star = np.exp(-theta * d_t)
    w_star = w_star / (w_star.sum() + 1e-12)
    return w_star, float(theta), d_t


def _estimate_reporting_prob(
    X: np.ndarray,
    cfg_amc_rho: float,
    cfg_comm_rho: float,
    audit_bias: float = 0.0,
) -> np.ndarray:
    """Sensitivity-parameterized reporting completeness rho_hat(x) = P(Z=1 | W=1, X=x)."""
    amc_r = float(np.clip(cfg_amc_rho * (1.0 + audit_bias), 0.02, 0.90))
    comm_r = float(np.clip(cfg_comm_rho * (1.0 + audit_bias), 0.04, 0.92))
    l_amc = np.log(amc_r / (1.0 - amc_r))
    l_comm = np.log(comm_r / (1.0 - comm_r))
    rho_hat = _sigmoid(l_comm * (1.0 - X[:, 1]) + l_amc * X[:, 1] + 0.18 * X[:, 0] - 0.12 * X[:, 2])
    return np.clip(rho_hat, 0.04, 0.92)


class ExactMNARHybridUpliftV2:
    """Pooled Similarity-Weighted MNAR-Debiased Hybrid Uplift Estimator (v2).

    Improvements over v1:
      - Blend weight alpha in [0, 1] between Exact Zero-Division MNAR-R and Theorem-1-Debiased
        HGBT T-Learner is learned strictly on historical analogs via Leave-One-Analog-Out (LOAO)
        orthogonal R-loss minimization (zero target leakage, no hardcoded 35/65 heuristic).
      - Supports optional fixed_alpha for pure-component ablations (alpha=1.0 -> MNAR-R only;
        alpha=0.0 -> MNAR-T only).
      - Tracks exact clipping fraction and attenuation factor diagnostics.
    """

    def __init__(
        self,
        use_mnar_correction: bool = True,
        fixed_alpha: Optional[float] = None,
        kappa_min: float = 0.22,
        alpha_r: float = 12.0,
        assumed_eps: float = 0.0,
        seed: int = 42,
    ):
        self.use_mnar_correction = use_mnar_correction
        self.fixed_alpha = fixed_alpha
        self.kappa_min = kappa_min
        self.alpha_r = alpha_r
        self.assumed_eps = assumed_eps
        self.seed = seed
        self.scaler = StandardScaler()
        self.reg_r = Ridge(alpha=alpha_r, fit_intercept=False)
        self.m1_w = None
        self.m0_w = None
        self.pz_w = None
        self.amc_rho = 0.08
        self.comm_rho = 0.32
        self.audit_bias = 0.0
        self.blend_alpha: float = 0.50
        self.diag: Dict[str, float] = {}

    def _basis(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return np.column_stack([
            np.ones(len(X)),
            Xs,
            Xs[:, 0] ** 2,
            X[:, 6] * (1.0 - X[:, 6]),
            (X[:, 6] > 0.70).astype(float),
            Xs[:, 0] * X[:, 1],
            Xs[:, 7] * (1.0 - X[:, 1]),
            Xs[:, 8] * (1.0 - X[:, 1]),
        ])

    def _fit_components(
        self,
        X_all: np.ndarray,
        Z_all: np.ndarray,
        Y_all: np.ndarray,
        yres: np.ndarray,
        dorth: np.ndarray,
        w_all: np.ndarray,
        seed_offset: int = 0,
    ):
        scaler = StandardScaler().fit(X_all)
        Xs = scaler.transform(X_all)
        Phi_all = np.column_stack([
            np.ones(len(X_all)),
            Xs,
            Xs[:, 0] ** 2,
            X_all[:, 6] * (1.0 - X_all[:, 6]),
            (X_all[:, 6] > 0.70).astype(float),
            Xs[:, 0] * X_all[:, 1],
            Xs[:, 7] * (1.0 - X_all[:, 1]),
            Xs[:, 8] * (1.0 - X_all[:, 1]),
        ])
        sw = np.sqrt(np.maximum(w_all, 1e-8))
        reg_r = Ridge(alpha=self.alpha_r, fit_intercept=False).fit((Phi_all * dorth[:, None]) * sw[:, None], yres * sw)

        m1_w = HistGradientBoostingClassifier(
            max_depth=3, max_iter=65, min_samples_leaf=45, l2_regularization=12.0, random_state=self.seed + seed_offset
        ).fit(X_all[Z_all == 1], Y_all[Z_all == 1], sample_weight=w_all[Z_all == 1])
        m0_w = HistGradientBoostingClassifier(
            max_depth=3, max_iter=65, min_samples_leaf=45, l2_regularization=12.0, random_state=self.seed + seed_offset
        ).fit(X_all[Z_all == 0], Y_all[Z_all == 0], sample_weight=w_all[Z_all == 0])
        pz_w = HistGradientBoostingClassifier(
            max_depth=3, max_iter=55, min_samples_leaf=40, l2_regularization=6.0, random_state=self.seed + seed_offset
        ).fit(X_all, Z_all, sample_weight=w_all)
        return scaler, reg_r, m1_w, m0_w, pz_w

    def _predict_pair(self, X: np.ndarray, scaler, reg_r, m1_w, m0_w, pz_w) -> Tuple[np.ndarray, np.ndarray]:
        Xs = scaler.transform(X)
        Phi = np.column_stack([
            np.ones(len(X)),
            Xs,
            Xs[:, 0] ** 2,
            X[:, 6] * (1.0 - X[:, 6]),
            (X[:, 6] > 0.70).astype(float),
            Xs[:, 0] * X[:, 1],
            Xs[:, 7] * (1.0 - X[:, 1]),
            Xs[:, 8] * (1.0 - X[:, 1]),
        ])
        tau_r = np.clip(Phi @ reg_r.coef_, -0.02, 0.70)
        p1 = m1_w.predict_proba(X)[:, 1]
        p0 = m0_w.predict_proba(X)[:, 1]
        if self.use_mnar_correction:
            pz_x = np.clip(pz_w.predict_proba(X)[:, 1], 0.02, 0.90)
            rho_x = _estimate_reporting_prob(X, self.amc_rho, self.comm_rho, self.audit_bias)
            kappa_x = compute_mnar_attenuation_factor(
                pz_x, rho_x, eps=self.assumed_eps, e_max=0.85, kappa_min=self.kappa_min
            )
        else:
            kappa_x = np.ones(len(X))
        tau_t = np.clip((p1 - p0) / kappa_x, -0.02, 0.70)
        return tau_r, tau_t

    def fit(
        self,
        analogs: List[Dict],
        analog_weights: np.ndarray,
        amc_rho: float,
        comm_rho: float,
        audit_bias: float = 0.0,
        n_splits: int = 3,
    ) -> "ExactMNARHybridUpliftV2":
        self.amc_rho = amc_rho
        self.comm_rho = comm_rho
        self.audit_bias = audit_bias

        X_list, Z_list, Y_list, yres_list, dorth_list, w_list, kappa_list, analog_id_list = [], [], [], [], [], [], [], []
        K = len(analogs)
        clip_hits = 0
        total_n = 0

        for k, a in enumerate(analogs):
            Xk, Zk, Yk = a["X"], a["Z_obs"], a["Y_obs"]
            nk = len(Yk)
            total_n += nk
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed + k)
            m_oof = np.zeros(nk)
            pz_oof = np.zeros(nk)
            for tr, va in skf.split(Xk, Zk):
                cm = HistGradientBoostingClassifier(
                    max_depth=4, max_iter=65, min_samples_leaf=25, l2_regularization=2.0, random_state=self.seed + k
                ).fit(Xk[tr], Yk[tr])
                m_oof[va] = np.clip(cm.predict_proba(Xk[va])[:, 1], 0.005, 0.995)

                cz = HistGradientBoostingClassifier(
                    max_depth=3, max_iter=55, min_samples_leaf=30, l2_regularization=3.0, random_state=self.seed + k
                ).fit(Xk[tr], Zk[tr])
                pz_oof[va] = np.clip(cz.predict_proba(Xk[va])[:, 1], 0.02, 0.90)

            if self.use_mnar_correction:
                rho_k = _estimate_reporting_prob(Xk, amc_rho, comm_rho, audit_bias)
                raw_kappa = compute_mnar_attenuation_factor(
                    pz_oof, rho_k, eps=self.assumed_eps, e_max=0.85, kappa_min=0.01
                )
                clip_hits += int(np.sum(raw_kappa <= self.kappa_min))
                kappa_k = np.clip(raw_kappa, self.kappa_min, 1.0)
            else:
                kappa_k = np.ones(nk)

            X_list.append(Xk)
            Z_list.append(Zk)
            Y_list.append(Yk)
            yres_list.append(Yk - m_oof)
            dorth_list.append(kappa_k * (Zk - pz_oof))
            w_list.append(np.full(nk, analog_weights[k] * K))
            kappa_list.append(kappa_k)
            analog_id_list.append(np.full(nk, k, dtype=int))

        X_all = np.vstack(X_list)
        Z_all = np.concatenate(Z_list)
        Y_all = np.concatenate(Y_list)
        yres = np.concatenate(yres_list)
        dorth = np.concatenate(dorth_list)
        w_all = np.concatenate(w_list)
        kappa_all = np.concatenate(kappa_list)
        a_ids = np.concatenate(analog_id_list)

        # Learn blend weight alpha strictly via Leave-One-Analog-Out R-loss (zero target leakage)
        if self.fixed_alpha is not None:
            self.blend_alpha = float(np.clip(self.fixed_alpha, 0.0, 1.0))
        elif K >= 2:
            oof_r = np.zeros(len(Y_all))
            oof_t = np.zeros(len(Y_all))
            for hold_k in range(K):
                tr_m = a_ids != hold_k
                va_m = a_ids == hold_k
                sc_h, rr_h, m1_h, m0_h, pz_h = self._fit_components(
                    X_all[tr_m], Z_all[tr_m], Y_all[tr_m], yres[tr_m], dorth[tr_m], w_all[tr_m], seed_offset=10 + hold_k
                )
                tr_p, tt_p = self._predict_pair(X_all[va_m], sc_h, rr_h, m1_h, m0_h, pz_h)
                oof_r[va_m] = tr_p
                oof_t[va_m] = tt_p

            # Closed-form weighted R-loss minimizer over alpha in [0, 1]
            # min_a sum w_i * (yres_i - dorth_i * (a*oof_r + (1-a)*oof_t))^2
            diff = dorth * (oof_r - oof_t)
            resid_t = yres - dorth * oof_t
            denom = float(np.sum(w_all * (diff ** 2))) + 1e-8
            numer = float(np.sum(w_all * diff * resid_t))
            self.blend_alpha = float(np.clip(numer / denom, 0.0, 1.0))
        else:
            self.blend_alpha = 0.50

        # Refit final components on all historical training analogs
        self.scaler, self.reg_r, self.m1_w, self.m0_w, self.pz_w = self._fit_components(
            X_all, Z_all, Y_all, yres, dorth, w_all, seed_offset=0
        )

        w_eff = (dorth ** 2) * w_all
        ess_ratio = float((w_eff.sum() ** 2) / (len(w_eff) * np.sum(w_eff ** 2) + 1e-12))
        self.diag = {
            "mean_kappa_hat": float(kappa_all.mean()),
            "ess_ratio": ess_ratio,
            "blend_alpha_loao": float(self.blend_alpha),
            "kappa_clip_frac": float(clip_hits / max(total_n, 1)),
        }
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        tau_r, tau_t = self._predict_pair(X, self.scaler, self.reg_r, self.m1_w, self.m0_w, self.pz_w)
        return np.clip(self.blend_alpha * tau_r + (1.0 - self.blend_alpha) * tau_t, -0.02, 0.70)

    def predict_proxy_and_pz(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (tau_proxy, pz_hat, p1_hat, p0_hat) for binary-outcome-feasible sharp Theorem 2 bounds."""
        p1 = np.clip(self.m1_w.predict_proba(X)[:, 1], 1e-4, 1.0 - 1e-4)
        p0 = np.clip(self.m0_w.predict_proba(X)[:, 1], 1e-4, 1.0 - 1e-4)
        pz_x = np.clip(self.pz_w.predict_proba(X)[:, 1], 0.02, 0.90)
        return p1 - p0, pz_x, p1, p0


def _fit_orthog_rf_approx_baseline(
    X_pool: np.ndarray,
    Z_pool: np.ndarray,
    Y_pool: np.ndarray,
    clip_limit: Optional[float] = 2.5,
    seed: int = 42,
):
    """B7: Cross-Fitted Orthogonal Random Forest Approximation.

    Cross-fits nuisance functions (m_hat, pz_hat), forms Robinson pseudo-outcomes
    Y_tilde / Z_tilde with orthogonal sample weights Z_tilde^2, and fits a standard
    scikit-learn RandomForestRegressor (not an honest generalized random forest).
    """
    n = len(Y_pool)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    m_oof = np.zeros(n)
    pz_oof = np.zeros(n)
    for tr, va in skf.split(X_pool, Z_pool):
        cm = HistGradientBoostingClassifier(max_depth=4, max_iter=60, min_samples_leaf=25, random_state=seed).fit(X_pool[tr], Y_pool[tr])
        cz = HistGradientBoostingClassifier(max_depth=3, max_iter=55, min_samples_leaf=30, random_state=seed).fit(X_pool[tr], Z_pool[tr])
        m_oof[va] = np.clip(cm.predict_proba(X_pool[va])[:, 1], 0.01, 0.99)
        pz_oof[va] = np.clip(cz.predict_proba(X_pool[va])[:, 1], 0.04, 0.90)

    y_res = Y_pool - m_oof
    z_res = Z_pool - pz_oof
    sign_z = np.where(np.abs(z_res) < 0.05, np.where(z_res >= 0, 0.05, -0.05), z_res)
    pseudo = y_res / sign_z
    if clip_limit is not None:
        pseudo = np.clip(pseudo, -clip_limit, clip_limit)
    w_cf = np.clip(z_res ** 2, 1e-4, 1.0)
    rf = RandomForestRegressor(n_estimators=80, max_depth=6, min_samples_leaf=30, random_state=seed, n_jobs=1)
    rf.fit(X_pool, pseudo, sample_weight=w_cf)
    return rf


def _fit_dr_learner_baseline(
    X_pool: np.ndarray,
    Z_pool: np.ndarray,
    Y_pool: np.ndarray,
    clip_limit: Optional[float] = None,
    seed: int = 42,
):
    """B8: Doubly-Robust (DR) Learner (Kennedy 2023) with cross-fitted nuisances (unclipped primary)."""
    n = len(Y_pool)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    mu1_oof = np.zeros(n)
    mu0_oof = np.zeros(n)
    pz_oof = np.zeros(n)
    for tr, va in skf.split(X_pool, Z_pool):
        c1 = HistGradientBoostingClassifier(max_depth=4, max_iter=60, min_samples_leaf=25, random_state=seed).fit(
            X_pool[tr][Z_pool[tr] == 1], Y_pool[tr][Z_pool[tr] == 1]
        )
        c0 = HistGradientBoostingClassifier(max_depth=4, max_iter=60, min_samples_leaf=25, random_state=seed).fit(
            X_pool[tr][Z_pool[tr] == 0], Y_pool[tr][Z_pool[tr] == 0]
        )
        cz = HistGradientBoostingClassifier(max_depth=3, max_iter=55, min_samples_leaf=30, random_state=seed).fit(X_pool[tr], Z_pool[tr])
        mu1_oof[va] = np.clip(c1.predict_proba(X_pool[va])[:, 1], 0.01, 0.99)
        mu0_oof[va] = np.clip(c0.predict_proba(X_pool[va])[:, 1], 0.01, 0.99)
        pz_oof[va] = np.clip(cz.predict_proba(X_pool[va])[:, 1], 0.04, 0.90)

    psi_dr = (
        (mu1_oof - mu0_oof)
        + Z_pool * (Y_pool - mu1_oof) / pz_oof
        - (1.0 - Z_pool) * (Y_pool - mu0_oof) / (1.0 - pz_oof)
    )
    if clip_limit is not None:
        psi_dr = np.clip(psi_dr, -clip_limit, clip_limit)
    reg = HistGradientBoostingRegressor(max_depth=4, max_iter=70, min_samples_leaf=30, l2_regularization=4.0, random_state=seed)
    reg.fit(X_pool, psi_dr)
    return reg


def _fit_pu_ipw_misclass_baseline(
    analogs: List[Dict],
    analog_weights: np.ndarray,
    amc_rho: float,
    comm_rho: float,
    audit_bias: float = 0.0,
    clip_limit: Optional[float] = None,
    seed: int = 42,
):
    """B10: Classical Treatment-Misclassification IPW Estimator (Mahajan 2006 / Kreider et al. 2012 style).

    Forms inverse-probability-weighted pseudo-outcomes dividing directly by p_Z(x)*kappa(x):
        psi_IPW = [ Z*Y / p_Z - (1-Z)*Y / (1-p_Z) ] / kappa(x)
    Unclipped by default (`clip_limit=None`) to avoid artificial truncation distortion;
    optional `clip_limit` enables explicit clipping-sensitivity audits.
    """
    X_list, psi_list, w_list = [], [], []
    K = len(analogs)
    for k, a in enumerate(analogs):
        Xk, Zk, Yk = a["X"], a["Z_obs"], a["Y_obs"]
        nk = len(Yk)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + k)
        pz_oof = np.zeros(nk)
        for tr, va in skf.split(Xk, Zk):
            cz = HistGradientBoostingClassifier(max_depth=3, max_iter=55, min_samples_leaf=30, random_state=seed + k).fit(Xk[tr], Zk[tr])
            pz_oof[va] = np.clip(cz.predict_proba(Xk[va])[:, 1], 0.02, 0.90)
        rho_k = _estimate_reporting_prob(Xk, amc_rho, comm_rho, audit_bias)
        kappa_k = compute_mnar_attenuation_factor(pz_oof, rho_k, eps=0.0, e_max=0.85, kappa_min=0.18)
        psi_raw = (Zk * Yk / pz_oof - (1.0 - Zk) * Yk / (1.0 - pz_oof)) / kappa_k
        if clip_limit is not None:
            psi_raw = np.clip(psi_raw, -clip_limit, clip_limit)
        X_list.append(Xk)
        psi_list.append(psi_raw)
        w_list.append(np.full(nk, analog_weights[k] * K))

    X_all = np.vstack(X_list)
    psi_all = np.concatenate(psi_list)
    w_all = np.concatenate(w_list)
    reg = HistGradientBoostingRegressor(max_depth=4, max_iter=70, min_samples_leaf=30, l2_regularization=4.0, random_state=seed)
    reg.fit(X_all, psi_all, sample_weight=w_all)
    return reg


def _fit_weighted_hurdle_depth(
    analogs: List[Dict],
    weights: np.ndarray,
    include_intensive_lift: bool = False,
    amc_rho: float = 0.08,
    comm_rho: float = 0.32,
    audit_bias: float = 0.0,
    seed: int = 42,
):
    """Fit similarity-weighted Stage-2 conditional penetration depth E[D | Y=1, X=x].

    When `include_intensive_lift=True`, also estimates treatment-induced intensive-margin
    depth lift tau_D(x) = E[D(1) - D(0) | Y=1, X=x] debiased by MNAR kappa(x).
    """
    X_pos, y_pos, z_pos, w_pos = [], [], [], []
    K = len(analogs)
    for k, a in enumerate(analogs):
        idx = a["Y_obs"] == 1
        if idx.sum() > 0:
            X_pos.append(a["X"][idx])
            y_pos.append(np.log(np.maximum(a["D_obs"][idx], 0.1)))
            z_pos.append(a["Z_obs"][idx])
            w_pos.append(np.full(idx.sum(), weights[k] * K))
    X_all = np.vstack(X_pos)
    y_all = np.concatenate(y_pos)
    z_all = np.concatenate(z_pos)
    w_all = np.concatenate(w_pos)

    if not include_intensive_lift:
        reg = HistGradientBoostingRegressor(max_depth=3, max_iter=75, min_samples_leaf=25, l2_regularization=3.0, random_state=seed)
        reg.fit(X_all, y_all, sample_weight=w_all)
        resid = y_all - reg.predict(X_all)
        smear = float(np.average(np.exp(np.clip(resid, -2.0, 2.0)), weights=w_all))
        return ("pooled", reg, smear)

    # Fit separate conditional depth models for Z=0 and Z=1 to capture intensive-margin lift tau_D(x)
    reg0 = HistGradientBoostingRegressor(max_depth=3, max_iter=70, min_samples_leaf=25, l2_regularization=3.0, random_state=seed)
    reg0.fit(X_all[z_all == 0], y_all[z_all == 0], sample_weight=w_all[z_all == 0])
    s0 = float(np.average(np.exp(np.clip(y_all[z_all == 0] - reg0.predict(X_all[z_all == 0]), -2.0, 2.0)), weights=w_all[z_all == 0]))

    reg1 = HistGradientBoostingRegressor(max_depth=3, max_iter=70, min_samples_leaf=20, l2_regularization=4.0, random_state=seed)
    reg1.fit(X_all[z_all == 1], y_all[z_all == 1], sample_weight=w_all[z_all == 1])
    s1 = float(np.average(np.exp(np.clip(y_all[z_all == 1] - reg1.predict(X_all[z_all == 1]), -2.0, 2.0)), weights=w_all[z_all == 1]))

    pz_pos = HistGradientBoostingClassifier(max_depth=3, max_iter=55, min_samples_leaf=25, l2_regularization=3.0, random_state=seed)
    pz_pos.fit(X_all, z_all, sample_weight=w_all)
    return ("intensive", reg0, s0, reg1, s1, pz_pos, amc_rho, comm_rho, audit_bias)


def _predict_weighted_depth(model_tuple, X: np.ndarray, mu1_hat: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mu_d0_hat, intensive_eiv_addon) where intensive_eiv_addon = mu1_hat * tau_d_hat."""
    if model_tuple[0] == "pooled":
        _, reg, smear = model_tuple
        d0 = np.clip(np.exp(np.clip(reg.predict(X), -2.0, 6.0)) * smear, 0.2, 250.0)
        return d0, np.zeros(len(X))

    _, reg0, s0, reg1, s1, pz_pos, amc_rho, comm_rho, audit_bias = model_tuple
    d_z0 = np.clip(np.exp(np.clip(reg0.predict(X), -2.0, 6.0)) * s0, 0.2, 250.0)
    d_z1 = np.clip(np.exp(np.clip(reg1.predict(X), -2.0, 6.0)) * s1, 0.2, 250.0)
    pz_x = np.clip(pz_pos.predict_proba(X)[:, 1], 0.02, 0.90)
    rho_x = _estimate_reporting_prob(X, amc_rho, comm_rho, audit_bias)
    kappa_x = compute_mnar_attenuation_factor(pz_x, rho_x, eps=0.0, e_max=0.85, kappa_min=0.25)
    tau_d_hat = np.clip((d_z1 - d_z0) / kappa_x, 0.0, 40.0)
    # Approximate mu_d0 by correcting d_z0 for contaminated untreated pool: d_z0 = d0 + q0*tau_d
    e_x = np.clip(pz_x / np.clip(rho_x, 0.04, 0.95), 0.05, 0.85)
    q0 = np.clip((1.0 - rho_x) * e_x / np.maximum(1.0 - pz_x, 0.10), 0.0, 0.85)
    d0 = np.clip(d_z0 - q0 * tau_d_hat, 0.2, 250.0)
    m1 = mu1_hat if mu1_hat is not None else np.full(len(X), 0.30)
    return d0, m1 * tau_d_hat


def jin_candes_2026_wcs(
    X_cal: np.ndarray,
    eiv_hat_cal: np.ndarray,
    eiv_eval_cal: np.ndarray,
    X_test: np.ndarray,
    eiv_hat_test: np.ndarray,
    c0: float,
    q_fdr: float,
    k_cap: int,
    weighted: bool = True,
    use_heterogeneous_pruning: bool = True,
    oracle_weights: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    seed: int = 42,
) -> Dict:
    """Weighted Conformal Selection with Jin & Candes (2026, Biometrika) Heterogeneous Pruning.

    Implements Algorithm 1 and Equation (6) of Jin & Candes (2026, Biometrika):
      Let S_i = eiv_hat_i (higher = stronger evidence against null H_0: Y_i <= c0), so nonconformity
      score V_i = -S_i satisfies V_i <= V_{n+l} <=> S_i >= S_{n+l} and V_{n+j} < V_{n+l} <=> S_{n+j} > S_{n+l}.
      1. Computes covariate-shift likelihood-ratio weights w_hat(x) via domain classification
         (or accepts exact `oracle_weights=(w_cal, w_test)` for unit/Monte Carlo verification).
      2. Forms exact weighted conformal p-values:
             p_j = (sum_{i in D_cal} w_i * 1{Y_i <= c0, S_i >= S_{n+j}} + w_{n+j}) / (sum_{i in D_cal} w_i + w_{n+j})
         and exact Equation (6) leave-one-out auxiliary p-values for every test unit j:
             p_l^{(j)} = (sum_{i in D_cal} w_i * 1{Y_i <= c0, S_i >= S_{n+l}} + w_{n+j} * 1{S_{n+j} > S_{n+l}}) / (sum_{i in D_cal} w_i + w_{n+j})
         for l != j, and p_j^{(j)} = 0.
      3. Computes auxiliary BH rejection counts R_j = |BH_q(p^{(j)})| and preliminary set
         S_0 = {j : p_j <= q * R_j / m}.
      4. Applies heterogeneous pruning with independent xi_j ~ Uniform(0,1):
         r* = max { r in {1..m} : sum_{j in S_0} 1{xi_j * R_j <= r} >= r },
         R_WCS = { j in S_0 : xi_j * R_j <= r* }.
      5. Reports BOTH uncapped WCS-Pruned selections AND capacity-truncated selections (<= k_cap).

    Note: Exact finite-sample FDR <= q holds under oracle w(x) and observed calibration outcomes; with
    estimated w_hat(x) and estimated calibration EIV, this is a conformal-inspired risk-gating rule.
    """
    n_cal = len(X_cal)
    n_test = len(X_test)
    rng = np.random.default_rng(seed + 31415)

    if oracle_weights is not None:
        w_cal = np.asarray(oracle_weights[0], dtype=float)
        w_test = np.asarray(oracle_weights[1], dtype=float)
    elif weighted:
        X_dom = np.vstack([X_cal, X_test])
        y_dom = np.concatenate([np.zeros(n_cal, dtype=int), np.ones(n_test, dtype=int)])
        sc = StandardScaler()
        Xd_s = sc.fit_transform(X_dom)
        dom_clf = LogisticRegression(max_iter=300).fit(Xd_s, y_dom)
        p_cal = np.clip(dom_clf.predict_proba(Xd_s[:n_cal])[:, 1], 0.05, 0.95)
        p_test = np.clip(dom_clf.predict_proba(Xd_s[n_cal:])[:, 1], 0.05, 0.95)
        ratio = n_cal / float(n_test)
        w_cal = (p_cal / (1.0 - p_cal)) * ratio
        w_test = (p_test / (1.0 - p_test)) * ratio
        cap_w = float(np.quantile(w_cal, 0.975))
        w_cal = np.clip(w_cal, 0.05, cap_w)
        w_test = np.clip(w_test, 0.05, cap_w)
    else:
        w_cal = np.ones(n_cal)
        w_test = np.ones(n_test)

    ess_cal = float((w_cal.sum() ** 2) / (np.sum(w_cal ** 2) + 1e-12))
    ess_frac = ess_cal / float(n_cal)

    is_null_cal = (eiv_eval_cal <= c0)
    w_cal_sum = float(w_cal.sum())

    null_scores = eiv_hat_cal[is_null_cal]
    null_weights = w_cal[is_null_cal]
    if len(null_scores) > 0:
        order = np.argsort(null_scores)
        ns_sorted = null_scores[order]
        nw_sorted = null_weights[order]
        suffix_w = np.cumsum(nw_sorted[::-1])[::-1]
        idx_ge = np.searchsorted(ns_sorted, eiv_hat_test, side="left")
        num_cal = np.where(idx_ge < len(ns_sorted), suffix_w[np.minimum(idx_ge, len(ns_sorted) - 1)], 0.0)
    else:
        num_cal = np.zeros(n_test)

    pvals = (num_cal + w_test) / (w_cal_sum + w_test)

    if (not use_heterogeneous_pruning) or (not weighted):
        p_order = np.argsort(pvals)
        p_sorted = pvals[p_order]
        thresholds = (np.arange(1, n_test + 1) / float(n_test)) * q_fdr
        passing = np.where(p_sorted <= thresholds)[0]
        if len(passing) > 0:
            k_bh = int(passing[-1] + 1)
            uncapped_idx = p_order[:k_bh]
        else:
            uncapped_idx = np.array([], dtype=int)
    else:
        # Exact Jin & Candes (2026, Biometrika, Eq. 6 & Algorithm 1)
        ranks = np.arange(1, n_test + 1, dtype=float)
        bh_thresh = (ranks / float(n_test)) * q_fdr
        R_vec = np.zeros(n_test, dtype=int)
        cand_indices = np.where(pvals <= q_fdr)[0]
        for j in cand_indices:
            denom_j = w_cal_sum + w_test[j]
            # Exact Eq. (6): add w(X_{n+j}) * 1{V_{n+j} < V_{n+l}} = w_test[j] * 1{S_{n+j} > S_{n+l}}
            add_term = np.where(eiv_hat_test[j] > eiv_hat_test, w_test[j], 0.0)
            aux = (num_cal + add_term) / denom_j
            aux[j] = 0.0
            aux_sorted = np.sort(aux)
            passing_j = np.where(aux_sorted <= bh_thresh)[0]
            R_vec[j] = int(passing_j[-1] + 1) if len(passing_j) > 0 else 0

        S0 = np.where((R_vec > 0) & (pvals <= (q_fdr * R_vec / float(n_test))))[0]
        if len(S0) > 0:
            xi = rng.uniform(0.0, 1.0, size=len(S0))
            scaled = xi * R_vec[S0]
            scaled_sorted = np.sort(scaled)
            r_grid = np.arange(1, len(S0) + 1, dtype=float)
            ok = np.where(scaled_sorted <= r_grid)[0]
            if len(ok) > 0:
                r_star = int(ok[-1] + 1)
                uncapped_idx = S0[scaled <= r_star]
            else:
                uncapped_idx = np.array([], dtype=int)
        else:
            uncapped_idx = np.array([], dtype=int)

    if len(uncapped_idx) > k_cap:
        sub_order = np.argsort(-eiv_hat_test[uncapped_idx])[:k_cap]
        selected_idx = uncapped_idx[sub_order]
    else:
        selected_idx = uncapped_idx

    return {
        "selected_idx": selected_idx,
        "uncapped_idx": uncapped_idx,
        "pvals": pvals,
        "ess_cal": ess_cal,
        "ess_frac": ess_frac,
        "n_selected": int(len(selected_idx)),
        "n_uncapped": int(len(uncapped_idx)),
        "abstained_calls": int(max(0, k_cap - len(selected_idx))),
    }


def evaluate_targeting_policy(
    selected_idx: np.ndarray,
    scores: np.ndarray,
    target: Dict,
    k_cap: int,
    c0: float,
) -> Dict[str, float]:
    """Compute ground-truth causal policy metrics on the unseen cold-start target launch."""
    eiv_true = target["eiv_true"]
    mu0_true = target["mu0_true"]
    is_amc = target["X"][:, 1] > 0.5
    is_loy = target["X"][:, 6] > 0.72

    oracle_order = np.argsort(-eiv_true)[:k_cap]
    oracle_eiv_total = float(np.sum(eiv_true[oracle_order]))
    oracle_net_profit = float(np.sum(np.maximum(eiv_true[oracle_order] - c0, 0.0)))

    n_sel = len(selected_idx)
    if n_sel > 0:
        realized_eiv = float(np.sum(eiv_true[selected_idx]))
        realized_net_profit = float(np.sum(eiv_true[selected_idx] - c0))
        mean_eiv_per_call = realized_eiv / n_sel
        mean_net_per_call = realized_net_profit / n_sel
        roi_ratio = realized_eiv / (n_sel * max(c0, 1e-8))
        fdr_emp = float(np.mean(eiv_true[selected_idx] <= c0))
        sure_thing_waste = float(np.mean((mu0_true[selected_idx] > 0.35) & (eiv_true[selected_idx] <= c0)))
        loyalist_waste = float(np.mean(is_loy[selected_idx] & (eiv_true[selected_idx] <= c0)))
        amc_share = float(np.mean(is_amc[selected_idx]))
        true_pos_total = max(int(np.sum(eiv_true > c0)), 1)
        tpr_power = float(np.sum(eiv_true[selected_idx] > c0) / min(k_cap, true_pos_total))
    else:
        realized_eiv = 0.0
        realized_net_profit = 0.0
        mean_eiv_per_call = float("nan")
        mean_net_per_call = 0.0
        roi_ratio = float("nan")
        fdr_emp = 0.0
        sure_thing_waste = float("nan")
        loyalist_waste = float("nan")
        amc_share = float("nan")
        tpr_power = 0.0

    rank_k = np.argsort(-scores)[:k_cap]
    rank_eiv_at_k = float(np.sum(eiv_true[rank_k]))
    pct_oracle_rank = 100.0 * rank_eiv_at_k / max(oracle_eiv_total, 1e-8)
    pct_oracle_net = 100.0 * realized_net_profit / max(oracle_net_profit, 1e-8)
    sp_corr = float(spearmanr(scores, eiv_true).statistic) if np.std(scores) > 1e-12 else 0.0

    return {
        "n_selected": float(n_sel),
        "realized_eiv_total": realized_eiv,
        "realized_net_profit": realized_net_profit,
        "oracle_eiv_total": oracle_eiv_total,
        "oracle_net_profit": oracle_net_profit,
        "pct_oracle_eiv_at_k": pct_oracle_rank,
        "pct_oracle_net_profit": pct_oracle_net,
        "mean_eiv_per_call": mean_eiv_per_call,
        "mean_net_per_call": mean_net_per_call,
        "roi_ratio": roi_ratio,
        "empirical_fdr": fdr_emp,
        "discovery_power": tpr_power,
        "sure_thing_waste": sure_thing_waste,
        "loyalist_waste": loyalist_waste,
        "amc_share_selected": amc_share,
        "spearman_eiv": sp_corr,
    }


def run_all_methods_on_ecosystem_v2(
    eco: Dict,
    q_fdr: float = 0.15,
    include_extended_baselines: bool = True,
    include_ablations: bool = True,
    include_conformal_variants: bool = False,
    estimate_intensive_depth: bool = False,
    include_stage3: bool = True,
) -> Dict[str, Dict]:
    """Run MACT-CS v2, 10 external baselines, and clean one-factor ablations on an ecosystem."""
    cfg = eco["config"]
    analogs = eco["analogs"]
    target = eco["target"]
    K = len(analogs)
    X_t = target["X"]
    n_t = len(X_t)
    k_cap = max(10, int(round(cfg.budget_frac * n_t)))
    seed = cfg.seed
    c0 = cfg.call_cost_rx_equiv

    # Split each analog 60% train / 40% strictly disjoint conformal calibration set
    tr_analogs, cal_analogs = [], []
    rng = np.random.default_rng(seed + 777)
    for a in analogs:
        n_a = len(a["Y_obs"])
        perm = rng.permutation(n_a)
        n_tr = int(0.60 * n_a)
        tr_idx, cal_idx = perm[:n_tr], perm[n_tr:]
        tr_analogs.append({
            "name": a["name"], "market_attrs": a["market_attrs"],
            "X": a["X"][tr_idx], "Z_obs": a["Z_obs"][tr_idx], "Y_obs": a["Y_obs"][tr_idx], "D_obs": a["D_obs"][tr_idx],
        })
        cal_analogs.append({
            "name": a["name"], "market_attrs": a["market_attrs"],
            "X": a["X"][cal_idx], "Z_obs": a["Z_obs"][cal_idx], "Y_obs": a["Y_obs"][cal_idx], "D_obs": a["D_obs"][cal_idx],
        })

    # ---- Stage 1: LOAO Similarity-Weighted Multi-Analog Transfer ----
    w_star, theta_hat, d_t = compute_analog_transfer_weights(tr_analogs, X_t, target["market_attrs"])
    w_equal = np.full(K, 1.0 / K)
    pi_analogs = np.array([float(np.clip(a["Y_obs"].mean(), 0.005, 0.95)) for a in tr_analogs])
    pi_star_est = float(np.sum(w_star * pi_analogs))

    rf_probs_t = []
    hgbt_cal_logits_t = []
    for k, a in enumerate(tr_analogs):
        rf = RandomForestClassifier(n_estimators=60, max_depth=8, min_samples_leaf=15, random_state=seed + k, n_jobs=1)
        rf.fit(a["X"], a["Y_obs"])
        rf_probs_t.append(rf.predict_proba(X_t)[:, 1])

        gb = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=25, l2_regularization=2.0, random_state=seed + k)
        gb.fit(a["X"], a["Y_obs"])
        p_cal_k, _ = _newton_prior_shift(_logit(gb.predict_proba(X_t)[:, 1]), pi_star_est)
        hgbt_cal_logits_t.append(_logit(p_cal_k))

    p_adopt_transfer = _sigmoid(sum(w_star[k] * hgbt_cal_logits_t[k] for k in range(K)))

    X_pool = np.vstack([a["X"] for a in tr_analogs])
    Z_pool = np.concatenate([a["Z_obs"] for a in tr_analogs])
    Y_pool = np.concatenate([a["Y_obs"] for a in tr_analogs])
    D_pool = np.concatenate([a["D_obs"] for a in tr_analogs])
    M_pool = np.vstack([np.tile(a["market_attrs"], (len(a["Y_obs"]), 1)) for a in tr_analogs])
    M_t = np.tile(target["market_attrs"], (n_t, 1))
    idx_pos = Y_pool == 1

    depth_mod_eq = _fit_weighted_hurdle_depth(tr_analogs, w_equal, include_intensive_lift=False, seed=seed)
    depth_mod_sim = _fit_weighted_hurdle_depth(
        tr_analogs, w_star, include_intensive_lift=estimate_intensive_depth,
        amc_rho=cfg.amc_reporting_rho, comm_rho=cfg.comm_reporting_rho, audit_bias=cfg.rho_audit_bias, seed=seed
    )
    depth_eq_t, _ = _predict_weighted_depth(depth_mod_eq, X_t)
    depth_sim_t, intensive_addon_t = _predict_weighted_depth(depth_mod_sim, X_t, mu1_hat=p_adopt_transfer)

    results: Dict[str, Dict] = {}

    def _z(v):
        return (v - np.mean(v)) / (np.std(v) + 1e-8)

    def _attach_tau_metrics(res: Dict, tau_hat: np.ndarray) -> Dict:
        res["tau_rmse"] = float(np.sqrt(np.mean((tau_hat - target["tau_true"]) ** 2)))
        res["comm_tau_bias"] = float(np.mean(tau_hat[X_t[:, 1] == 0] - target["tau_true"][X_t[:, 1] == 0]))
        res["amc_tau_bias"] = float(np.mean(tau_hat[X_t[:, 1] == 1] - target["tau_true"][X_t[:, 1] == 1]))
        return res

    # B1: Equal-Weight Multi-Analog RF + Generic Linear Proxy Composite
    p_rf_avg = np.mean(rf_probs_t, axis=0)
    sc_b1 = StandardScaler().fit(X_pool)
    lin_z1 = Ridge(alpha=5.0).fit(sc_b1.transform(X_pool[Z_pool == 1]), Y_pool[Z_pool == 1])
    lin_z0 = Ridge(alpha=5.0).fit(sc_b1.transform(X_pool[Z_pool == 0]), Y_pool[Z_pool == 0])
    promo_sens_b1 = lin_z1.predict(sc_b1.transform(X_t)) - lin_z0.predict(sc_b1.transform(X_t))
    score_b1 = 0.35 * _z(p_rf_avg) + 0.25 * _z(X_t[:, 0]) + 0.20 * _z(X_t[:, 7] + X_t[:, 8]) + 0.20 * _z(promo_sens_b1)
    results["B1_Equal_RF_Composite"] = evaluate_targeting_policy(np.argsort(-score_b1)[:k_cap], score_b1, target, k_cap, c0)

    # B2: Pooled L2 Logistic + Ridge Linear Uplift & Depth
    sc_b2 = StandardScaler().fit(X_pool)
    Xp_s, Xt_s = sc_b2.transform(X_pool), sc_b2.transform(X_t)
    X_s_tr = np.hstack([Xp_s, Z_pool[:, None], Xp_s * Z_pool[:, None]])
    lr_b2 = LogisticRegression(max_iter=400).fit(X_s_tr, Y_pool)
    p1_b2 = lr_b2.predict_proba(np.hstack([Xt_s, np.ones((n_t, 1)), Xt_s]))[:, 1]
    p0_b2 = lr_b2.predict_proba(np.hstack([Xt_s, np.zeros((n_t, 1)), np.zeros_like(Xt_s)]))[:, 1]
    rd_b2 = Ridge(alpha=5.0).fit(Xp_s[idx_pos], np.log(np.maximum(D_pool[idx_pos], 0.1)))
    depth_b2 = np.exp(np.clip(rd_b2.predict(Xt_s), -2.0, 6.0))
    tau_b2 = p1_b2 - p0_b2
    score_b2 = tau_b2 * depth_b2
    results["B2_Pooled_Ridge_Linear"] = _attach_tau_metrics(
        evaluate_targeting_policy(np.argsort(-score_b2)[:k_cap], score_b2, target, k_cap, c0), tau_b2
    )

    # B3: Pooled Tuned HGBT with Analog Metadata + T-Learner
    XM_pool = np.hstack([X_pool, M_pool])
    XM_t = np.hstack([X_t, M_t])
    gb_t1 = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=25, l2_regularization=2.0, random_state=seed).fit(XM_pool[Z_pool == 1], Y_pool[Z_pool == 1])
    gb_t0 = HistGradientBoostingClassifier(max_depth=4, max_iter=80, min_samples_leaf=25, l2_regularization=2.0, random_state=seed).fit(XM_pool[Z_pool == 0], Y_pool[Z_pool == 0])
    tau_b3 = gb_t1.predict_proba(XM_t)[:, 1] - gb_t0.predict_proba(XM_t)[:, 1]
    reg_d3 = HistGradientBoostingRegressor(max_depth=3, max_iter=75, min_samples_leaf=25, l2_regularization=3.0, random_state=seed).fit(XM_pool[idx_pos], np.log(np.maximum(D_pool[idx_pos], 0.1)))
    depth_b3 = np.exp(np.clip(reg_d3.predict(XM_t), -2.0, 6.0))
    score_b3 = tau_b3 * depth_b3
    results["B3_Pooled_HGBT"] = _attach_tau_metrics(
        evaluate_targeting_policy(np.argsort(-score_b3)[:k_cap], score_b3, target, k_cap, c0), tau_b3
    )

    # Full Stage 1 + Stage 2 Proposed Estimator (LOAO-CV learned blend alpha!)
    mod_mnar = ExactMNARHybridUpliftV2(
        use_mnar_correction=True, assumed_eps=cfg.false_positive_eps, seed=seed
    ).fit(tr_analogs, w_star, cfg.amc_reporting_rho, cfg.comm_reporting_rho, cfg.rho_audit_bias)
    tau_r_only, tau_t_only = mod_mnar._predict_pair(X_t, mod_mnar.scaler, mod_mnar.reg_r, mod_mnar.m1_w, mod_mnar.m0_w, mod_mnar.pz_w)
    tau_mnar_star = np.clip(mod_mnar.blend_alpha * tau_r_only + (1.0 - mod_mnar.blend_alpha) * tau_t_only, -0.02, 0.70)
    eiv_hat_t = tau_mnar_star * depth_sim_t + intensive_addon_t

    # B4: Equal-Weight Multi-Analog Uplift (w = 1/K, no similarity weighting, no MNAR debiasing)
    mod_b4 = ExactMNARHybridUpliftV2(use_mnar_correction=False, fixed_alpha=mod_mnar.blend_alpha, seed=seed).fit(
        tr_analogs, w_equal, cfg.amc_reporting_rho, cfg.comm_reporting_rho, cfg.rho_audit_bias
    )
    tau_b4 = mod_b4.predict(X_t)
    score_b4 = tau_b4 * depth_eq_t
    results["B4_Equal_MultiAnalog"] = _attach_tau_metrics(
        evaluate_targeting_policy(np.argsort(-score_b4)[:k_cap], score_b4, target, k_cap, c0), tau_b4
    )

    # B5: Naive Proxy Uplift (Stage 1 similarity transfer, ignores MNAR kappa(x)) — also serves as Abl_No_MNAR_Debias
    mod_b5 = ExactMNARHybridUpliftV2(use_mnar_correction=False, fixed_alpha=mod_mnar.blend_alpha, seed=seed).fit(
        tr_analogs, w_star, cfg.amc_reporting_rho, cfg.comm_reporting_rho, cfg.rho_audit_bias
    )
    tau_b5 = mod_b5.predict(X_t)
    score_b5 = tau_b5 * depth_sim_t
    results["B5_Naive_Proxy_Uplift"] = _attach_tau_metrics(
        evaluate_targeting_policy(np.argsort(-score_b5)[:k_cap], score_b5, target, k_cap, c0), tau_b5
    )

    # B6: Outcome-Only ML Targeting (Calibrated Stage 1 P(Adopt)*Depth — Sure-Thing Trap!)
    score_b6 = p_adopt_transfer * depth_sim_t
    results["B6_Outcome_Only_Target"] = evaluate_targeting_policy(np.argsort(-score_b6)[:k_cap], score_b6, target, k_cap, c0)

    if include_extended_baselines:
        # B7: Cross-Fitted Orthogonal Random Forest Approximation (not honest GRF)
        cf_mod = _fit_orthog_rf_approx_baseline(X_pool, Z_pool, Y_pool, clip_limit=2.5, seed=seed)
        tau_b7 = np.clip(cf_mod.predict(X_t), -0.05, 0.70)
        score_b7 = tau_b7 * depth_eq_t
        results["B7_Orthog_RF_Approx"] = _attach_tau_metrics(
            evaluate_targeting_policy(np.argsort(-score_b7)[:k_cap], score_b7, target, k_cap, c0), tau_b7
        )

        # B8: DR-Learner (Kennedy 2023; unclipped pseudo-outcomes)
        dr_mod = _fit_dr_learner_baseline(X_pool, Z_pool, Y_pool, clip_limit=None, seed=seed)
        tau_b8 = np.clip(dr_mod.predict(X_t), -0.05, 0.70)
        score_b8 = tau_b8 * depth_eq_t
        results["B8_DR_Learner"] = _attach_tau_metrics(
            evaluate_targeting_policy(np.argsort(-score_b8)[:k_cap], score_b8, target, k_cap, c0), tau_b8
        )

        # B9: Standard R-Learner (Nie & Wager 2021, no MNAR debiasing, pooled equal weights)
        tau_b9, _ = mod_b4._predict_pair(X_t, mod_b4.scaler, mod_b4.reg_r, mod_b4.m1_w, mod_b4.m0_w, mod_b4.pz_w)
        score_b9 = tau_b9 * depth_eq_t
        results["B9_Standard_R_Learner"] = _attach_tau_metrics(
            evaluate_targeting_policy(np.argsort(-score_b9)[:k_cap], score_b9, target, k_cap, c0), tau_b9
        )

        # B10: Classical PU-IPW Treatment-Misclassification Correction (unclipped primary)
        ipw_mod = _fit_pu_ipw_misclass_baseline(
            tr_analogs, w_star, cfg.amc_reporting_rho, cfg.comm_reporting_rho, cfg.rho_audit_bias, clip_limit=None, seed=seed
        )
        tau_b10 = np.clip(ipw_mod.predict(X_t), -0.05, 0.70)
        score_b10 = tau_b10 * depth_sim_t
        results["B10_PU_IPW_Misclass"] = _attach_tau_metrics(
            evaluate_targeting_policy(np.argsort(-score_b10)[:k_cap], score_b10, target, k_cap, c0), tau_b10
        )

    # Theorem 2 Binary-Outcome-Feasible Sharp Partial-Identification Bounds (±25% rho sensitivity band)
    tau_proxy_t, pz_t, p1_t, p0_t = mod_mnar.predict_proxy_and_pz(X_t)
    rho_nom = _estimate_reporting_prob(X_t, cfg.amc_reporting_rho, cfg.comm_reporting_rho, cfg.rho_audit_bias)
    bounds_t = compute_mnar_partial_id_bounds(
        tau_proxy=tau_proxy_t,
        pz_hat=pz_t,
        rho_low=np.clip(rho_nom * 0.75, 0.02, 0.90),
        rho_high=np.clip(rho_nom * 1.25, 0.04, 0.95),
        eps_max=max(cfg.false_positive_eps, 0.01),
        e_max=1.0,
        kappa_min=0.0,
        p1_hat=p1_t,
        p0_hat=p0_t,
    )
    feas = bounds_t["feasible_mask"]
    ate_true_all = float(np.mean(target["tau_true"]))
    ate_true_feas = float(np.mean(target["tau_true"][feas])) if np.any(feas) else float("nan")
    ate_L_feas = float(np.nanmean(bounds_t["tau_L"])) if np.any(feas) else float("nan")
    ate_U_feas = float(np.nanmean(bounds_t["tau_U"])) if np.any(feas) else float("nan")
    ate_covered_feas = float((ate_true_feas >= ate_L_feas) and (ate_true_feas <= ate_U_feas)) if np.any(feas) else 0.0

    ate_L_rel = float(np.mean(bounds_t["tau_L_relaxed"]))
    ate_U_rel = float(np.mean(bounds_t["tau_U_relaxed"]))
    ate_covered_rel = float((ate_true_all >= ate_L_rel) and (ate_true_all <= ate_U_rel))

    res_a2 = _attach_tau_metrics(
        evaluate_targeting_policy(np.argsort(-eiv_hat_t)[:k_cap], eiv_hat_t, target, k_cap, c0), tau_mnar_star
    )
    res_a2["tau_rmse_naive"] = results["B5_Naive_Proxy_Uplift"]["tau_rmse"]
    res_a2["theta_hat"] = theta_hat
    res_a2["w_analog_1"] = float(w_star[0])
    res_a2["w_analog_4_distractor"] = float(w_star[-1])
    res_a2["mnar_ess_ratio"] = mod_mnar.diag["ess_ratio"]
    res_a2["mean_kappa_hat"] = mod_mnar.diag["mean_kappa_hat"]
    res_a2["blend_alpha_loao"] = mod_mnar.diag["blend_alpha_loao"]
    res_a2["kappa_clip_frac"] = mod_mnar.diag["kappa_clip_frac"]
    res_a2["ate_true"] = ate_true_all
    res_a2["ate_bound_L"] = ate_L_feas
    res_a2["ate_bound_U"] = ate_U_feas
    res_a2["ate_bound_covered"] = ate_covered_feas
    res_a2["ate_bound_L_relaxed"] = ate_L_rel
    res_a2["ate_bound_U_relaxed"] = ate_U_rel
    res_a2["ate_bound_covered_relaxed"] = ate_covered_rel
    res_a2["prior_inconsistent_frac"] = float(np.mean(bounds_t["prior_inconsistent"]))
    res_a2["mean_bound_width"] = float(np.nanmean(bounds_t["width"])) if np.any(feas) else float("nan")
    results["A2_MACT_MNAR_Uplift"] = res_a2

    if include_ablations:
        # Clean One-Factor Ablation 1: No Similarity Weighting (w = 1/K, keeps MNAR debiasing & LOAO blend)
        mod_nosim = ExactMNARHybridUpliftV2(use_mnar_correction=True, fixed_alpha=mod_mnar.blend_alpha, seed=seed).fit(
            tr_analogs, w_equal, cfg.amc_reporting_rho, cfg.comm_reporting_rho, cfg.rho_audit_bias
        )
        tau_nosim = mod_nosim.predict(X_t)
        score_nosim = tau_nosim * depth_eq_t
        results["Abl_No_Sim_Weight"] = _attach_tau_metrics(
            evaluate_targeting_policy(np.argsort(-score_nosim)[:k_cap], score_nosim, target, k_cap, c0), tau_nosim
        )

        # Clean One-Factor Ablation 2: Pure Zero-Division MNAR-R (alpha = 1.0, exact component of mod_mnar)
        score_ronly = tau_r_only * depth_sim_t
        results["Abl_MNAR_R_Only"] = _attach_tau_metrics(
            evaluate_targeting_policy(np.argsort(-score_ronly)[:k_cap], score_ronly, target, k_cap, c0), tau_r_only
        )

        # Clean One-Factor Ablation 3: Pure Theorem-1-Debiased MNAR-T (alpha = 0.0, exact component of mod_mnar)
        score_tonly = tau_t_only * depth_sim_t
        results["Abl_MNAR_T_Only"] = _attach_tau_metrics(
            evaluate_targeting_policy(np.argsort(-score_tonly)[:k_cap], score_tonly, target, k_cap, c0), tau_t_only
        )

    if not include_stage3:
        return results

    # ---- Stage 3: Split-Disjoint Conformal-Inspired Risk-Gated Selection (Jin & Candes 2026 WCS-Pruned) ----
    cal_eval_mnar = ExactMNARHybridUpliftV2(
        use_mnar_correction=True, fixed_alpha=mod_mnar.blend_alpha, assumed_eps=cfg.false_positive_eps, seed=seed + 500
    ).fit(cal_analogs, w_star, cfg.amc_reporting_rho, cfg.comm_reporting_rho, cfg.rho_audit_bias, n_splits=2)
    cal_eval_depth = _fit_weighted_hurdle_depth(
        cal_analogs, w_star, include_intensive_lift=estimate_intensive_depth,
        amc_rho=cfg.amc_reporting_rho, comm_rho=cfg.comm_reporting_rho, audit_bias=cfg.rho_audit_bias, seed=seed + 500
    )

    X_cal_all = np.vstack([ca["X"] for ca in cal_analogs])
    w_cal_mix = (w_star ** 2) / np.sum(w_star ** 2)
    cal_probs = np.concatenate([np.full(len(cal_analogs[k]["X"]), w_cal_mix[k] / len(cal_analogs[k]["X"])) for k in range(K)])
    cal_probs = cal_probs / cal_probs.sum()
    n_cal_draw = min(2000, len(X_cal_all))
    draw_idx = rng.choice(len(X_cal_all), size=n_cal_draw, replace=False, p=cal_probs)
    X_cal = X_cal_all[draw_idx]

    d_cal_hat, add_cal_hat = _predict_weighted_depth(depth_mod_sim, X_cal)
    eiv_hat_cal = mod_mnar.predict(X_cal) * d_cal_hat + add_cal_hat

    d_cal_ev, add_cal_ev = _predict_weighted_depth(cal_eval_depth, X_cal)
    raw_eval_cal = cal_eval_mnar.predict(X_cal) * d_cal_ev + add_cal_ev
    sm_cal = HistGradientBoostingRegressor(
        max_depth=3, max_iter=40, min_samples_leaf=50, l2_regularization=10.0, random_state=seed + 900
    ).fit(X_cal, raw_eval_cal)
    eiv_eval_cal = sm_cal.predict(X_cal)

    wcs = jin_candes_2026_wcs(
        X_cal=X_cal,
        eiv_hat_cal=eiv_hat_cal,
        eiv_eval_cal=eiv_eval_cal,
        X_test=X_t,
        eiv_hat_test=eiv_hat_t,
        c0=c0,
        q_fdr=q_fdr,
        k_cap=k_cap,
        weighted=True,
        use_heterogeneous_pruning=True,
        seed=seed,
    )
    res_cs = evaluate_targeting_policy(wcs["selected_idx"], eiv_hat_t, target, k_cap, c0)
    res_cs_uncapped = evaluate_targeting_policy(wcs["uncapped_idx"], eiv_hat_t, target, k_cap, c0)
    res_cs["uncapped_fdr"] = res_cs_uncapped["empirical_fdr"]
    res_cs["uncapped_n_selected"] = float(wcs["n_uncapped"])
    res_cs["ess_cal_frac"] = wcs["ess_frac"]
    res_cs["abstained_calls"] = float(wcs["abstained_calls"])
    res_cs["tau_rmse"] = res_a2["tau_rmse"]
    res_cs["blend_alpha_loao"] = res_a2["blend_alpha_loao"]
    res_cs["theta_hat"] = theta_hat
    res_cs["w_analog_1"] = float(w_star[0])
    res_cs["w_analog_4_distractor"] = float(w_star[-1])
    results["MACT_CS_WCS_Pruned"] = res_cs

    if include_conformal_variants:
        # Naive Weighted BH (without Jin & Candes 2026 pruning — directly comparing v1 vs v2!)
        nbh = jin_candes_2026_wcs(
            X_cal=X_cal, eiv_hat_cal=eiv_hat_cal, eiv_eval_cal=eiv_eval_cal,
            X_test=X_t, eiv_hat_test=eiv_hat_t, c0=c0, q_fdr=q_fdr, k_cap=k_cap,
            weighted=True, use_heterogeneous_pruning=False, seed=seed,
        )
        res_nbh = evaluate_targeting_policy(nbh["selected_idx"], eiv_hat_t, target, k_cap, c0)
        res_nbh["uncapped_fdr"] = evaluate_targeting_policy(nbh["uncapped_idx"], eiv_hat_t, target, k_cap, c0)["empirical_fdr"]
        res_nbh["ess_cal_frac"] = nbh["ess_frac"]
        res_nbh["abstained_calls"] = float(nbh["abstained_calls"])
        results["Naive_Weighted_BH"] = res_nbh

        # Unweighted Conformal Selection (ignores covariate shift)
        ucs = jin_candes_2026_wcs(
            X_cal=X_cal, eiv_hat_cal=eiv_hat_cal, eiv_eval_cal=eiv_eval_cal,
            X_test=X_t, eiv_hat_test=eiv_hat_t, c0=c0, q_fdr=q_fdr, k_cap=k_cap,
            weighted=False, use_heterogeneous_pruning=False, seed=seed,
        )
        res_ucs = evaluate_targeting_policy(ucs["selected_idx"], eiv_hat_t, target, k_cap, c0)
        res_ucs["uncapped_fdr"] = evaluate_targeting_policy(ucs["uncapped_idx"], eiv_hat_t, target, k_cap, c0)["empirical_fdr"]
        res_ucs["ess_cal_frac"] = 1.0
        res_ucs["abstained_calls"] = float(ucs["abstained_calls"])
        results["Unweighted_Conformal"] = res_ucs

    return results
