"""3-Year Marginal ROI (mROI) computation and constrained KKT budget reallocation
optimizer for account-quarter specialty pharmaceutical MMM.

Evaluates each statistical estimator not merely on parameter RMSE, but on
economic decision quality:
- Channel 3-year ROI and 3-year mROI accuracy (MAE & Spearman rank correlation)
- Realized 3-year incremental gross profit over baseline spend (Delta Pi)
- Oracle reallocation regret (Pi_oracle - Pi_realized) in $M and % of achievable gain
- Probability of profit destruction P(Delta Pi < 0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from .dgp import (
    CHANNEL_NAMES,
    MMMScenarioConfig,
    apply_adstock,
    hill_derivative,
    hill_saturation,
)


@dataclass
class ReallocationEval:
    """Economic & statistical evaluation of an estimated MMM's budget reallocation."""

    method: str
    spend_opt_m: np.ndarray           # (K,) recommended annual spend in $M
    mroi_est: np.ndarray              # (K,) estimated 3-yr mROI at baseline spend
    mroi_true: np.ndarray             # (K,) true 3-yr mROI at baseline spend
    roi_est: np.ndarray               # (K,) estimated 3-yr net ROI at baseline spend
    roi_true: np.ndarray              # (K,) true 3-yr net ROI at baseline spend
    beta_rmse: float
    mroi_mae: float
    mroi_spearman: float
    profit_baseline_m: float          # True 3-yr gross profit at status-quo spend ($M)
    profit_oracle_m: float            # True 3-yr gross profit at oracle optimal spend ($M)
    profit_realized_m: float          # True 3-yr gross profit under estimator's spend ($M)
    profit_gain_realized_m: float     # profit_realized - profit_baseline ($M)
    profit_gain_oracle_m: float       # profit_oracle - profit_baseline ($M)
    regret_m: float                   # profit_oracle - profit_realized >= 0 ($M)
    pct_oracle_gain_captured: float   # 100 * gain_realized / gain_oracle
    destroyed_profit: bool            # True if profit_gain_realized_m < 0
    kkt_residual: float               # Max KKT optimality residual of solver


def get_reallocation_bounds(cfg: MMMScenarioConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Realistic pharmaceutical commercial budget guardrails around baseline spend ($M).

    - Field Detailing (ch 0) and Peer Education (ch 1): +/- 20% due to field headcount
      and contracted medical education commitments.
    - HCP Digital (ch 2-5) and DTC Digital (ch 6-7): [0.25x, 2.50x] baseline spend,
      reflecting agile quarterly digital reallocation flexibility.
    """
    s0 = cfg.base_spend_m
    lo = np.array(
        [
            0.80 * s0[0],
            0.80 * s0[1],
            0.25 * s0[2],
            0.25 * s0[3],
            0.25 * s0[4],
            0.25 * s0[5],
            0.25 * s0[6],
            0.25 * s0[7],
        ],
        dtype=float,
    )
    hi = np.array(
        [
            1.20 * s0[0],
            1.20 * s0[1],
            2.50 * s0[2],
            2.50 * s0[3],
            2.50 * s0[4],
            2.50 * s0[5],
            2.50 * s0[6],
            2.50 * s0[7],
        ],
        dtype=float,
    )
    return lo, hi


class ProfitResponseEvaluator:
    """Evaluates annualized 3-year discounted gross profit, 3-yr ROI, and exact analytical
    3-yr mROI as a function of annual channel spend vector s (in $M) on the post-shift
    account-quarter panel."""

    def __init__(
        self,
        panel: Dict[str, np.ndarray],
        cfg: MMMScenarioConfig,
        beta: np.ndarray,
        baseline_eta: np.ndarray,
        gamma_tier1_detail: float,
        kappa_override: np.ndarray | None = None,
        decay_override: np.ndarray | None = None,
        x_exposure: np.ndarray | None = None,
    ):
        self.cfg = cfg
        self.beta = np.asarray(beta, dtype=float)
        self.gamma_tier1_detail = float(gamma_tier1_detail)
        self.t_hist = int(panel["t_hist"])
        self.t_post = int(panel["t_post"])
        self.annualize = 4.0 / self.t_post
        self.unit_margin_m = cfg.unit_margin / 1e6  # $M per standardized unit
        self.ltf = cfg.ltf
        self.tier1 = panel["tier1"]  # (N,)
        self.s0 = cfg.base_spend_m.copy()
        self.kappa = cfg.hill_kappa if kappa_override is None else kappa_override
        self.decay = cfg.adstock_decay if decay_override is None else decay_override

        # Precompute baseline adstock on post-shift quarters from true exposure pattern
        # Scaling channel k annual spend from s0[k] to s[k] scales account exposures proportionally:
        # x_new[:,:,k] = (s[k] / s0[k]) * x_base[:,:,k] => adstock scales linearly by ratio r_k = s[k]/s0[k]!
        x_base = panel["x_true"] if x_exposure is None else x_exposure
        a_full = apply_adstock(x_base, self.decay)
        self.a_post_base = a_full[:, self.t_hist:, :]  # (N, T_post, K)
        self.baseline_eta = baseline_eta  # (N, T_post) non-channel log-rate component

        # Effective channel coefficients for each account (Tier-1 gets bonus on ch 0)
        # beta_acct[i, k]
        self.beta_acct = np.broadcast_to(self.beta[None, :], (len(self.tier1), len(self.beta))).copy()
        self.beta_acct[:, 0] += self.gamma_tier1_detail * self.tier1

    def _mu_and_psi(self, spend_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ratios = np.maximum(spend_m, 1e-9) / self.s0  # (K,)
        a_scaled = self.a_post_base * ratios[None, None, :]
        psi = hill_saturation(a_scaled, self.kappa)
        promo_eta = np.einsum("ntk,nk->nt", psi, self.beta_acct)
        eta = np.clip(self.baseline_eta + promo_eta, -12.0, 12.0)
        mu = np.exp(eta)
        return mu, psi, a_scaled

    def three_year_gross_profit(self, spend_m: np.ndarray) -> float:
        """Total 3-year discounted gross profit ($M): LTF * AnnualRev(s) - sum(s)."""
        mu, _, _ = self._mu_and_psi(spend_m)
        annual_units = float(np.sum(mu)) * self.annualize
        annual_rev_m = annual_units * self.unit_margin_m
        return float(self.ltf * annual_rev_m - np.sum(spend_m))

    def three_year_mroi(self, spend_m: np.ndarray) -> np.ndarray:
        """Exact analytical 3-year marginal ROI vector: d[LTF * AnnualRev(s)] / ds_k - 1."""
        mu, _, a_scaled = self._mu_and_psi(spend_m)
        dpsi_da = hill_derivative(a_scaled, self.kappa)  # (N, T_post, K)
        # da / ds_k = a_post_base / s0_k
        dpsi_ds = dpsi_da * (self.a_post_base / self.s0[None, None, :])
        # d(mu_{it}) / ds_k = mu_{it} * beta_acct_{i,k} * dpsi_ds_{i,t,k}
        dunits_ds = np.einsum("nt,nk,ntk->k", mu, self.beta_acct, dpsi_ds) * self.annualize
        drev_ds = dunits_ds * self.unit_margin_m
        return self.ltf * drev_ds - 1.0

    def three_year_channel_roi(self, spend_m: np.ndarray) -> np.ndarray:
        """Counterfactual 3-year net ROI of each channel k by zeroing channel k alone."""
        mu_full, psi_full, _ = self._mu_and_psi(spend_m)
        rev_full = float(np.sum(mu_full)) * self.annualize * self.unit_margin_m
        rois = np.zeros(len(spend_m), dtype=float)
        for k in range(len(spend_m)):
            s_zero = spend_m.copy()
            s_zero[k] = 0.0
            mu_wo, _, _ = self._mu_and_psi(s_zero)
            rev_wo = float(np.sum(mu_wo)) * self.annualize * self.unit_margin_m
            inc_rev_3yr = self.ltf * (rev_full - rev_wo)
            rois[k] = (inc_rev_3yr - spend_m[k]) / max(spend_m[k], 1e-9)
        return rois

    def incremental_profit_grad_beta(self, spend_m: np.ndarray) -> np.ndarray:
        """Exact analytical gradient of incremental 3-year profit Delta Pi(s) = Pi(s) - Pi(s0)
        with respect to channel parameter vector beta (shape K,).

        Used for exact delta-method posterior uncertainty propagation:
            Var_post[Delta Pi(s)] ≈ g_beta(s)^T V_post g_beta(s).
        Note: at s = s0, g_beta(s0) = 0 exactly, so posterior uncertainty of staying at status quo is 0.
        """
        mu_s, psi_s, _ = self._mu_and_psi(spend_m)
        mu_0, psi_0, _ = self._mu_and_psi(self.s0)
        # d(Rev(s))/d(beta_k) = annualize * unit_margin_m * sum_{i,t} mu_{it}(s) * psi_{itk}(s)
        g_s = np.einsum("nt,ntk->k", mu_s, psi_s)
        g_0 = np.einsum("nt,ntk->k", mu_0, psi_0)
        return self.ltf * self.annualize * self.unit_margin_m * (g_s - g_0)


def _compute_bound_constrained_kkt_residual(
    s_opt: np.ndarray,
    grad: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total_budget: float,
    tol: float = 1e-4,
) -> float:
    """Compute actual bound-constrained KKT optimality residual for:
        max_s f(s)  s.t.  sum(s) = total_budget,  lo <= s <= hi.
    """
    primal_viol = abs(float(np.sum(s_opt)) - total_budget)
    interior = (s_opt > lo + tol) & (s_opt < hi - tol)
    at_lo = s_opt <= lo + tol
    at_hi = s_opt >= hi - tol

    if np.any(interior):
        lam = float(np.median(grad[interior]))
    else:
        g_lo_max = float(np.max(grad[at_lo])) if np.any(at_lo) else -np.inf
        g_hi_min = float(np.min(grad[at_hi])) if np.any(at_hi) else np.inf
        if np.isfinite(g_lo_max) and np.isfinite(g_hi_min):
            lam = 0.5 * (g_lo_max + g_hi_min)
        elif np.isfinite(g_lo_max):
            lam = g_lo_max
        elif np.isfinite(g_hi_min):
            lam = g_hi_min
        else:
            lam = 0.0

    stat_viol = 0.0
    if np.any(interior):
        stat_viol = max(stat_viol, float(np.max(np.abs(grad[interior] - lam))))
    if np.any(at_lo):
        stat_viol = max(stat_viol, float(np.max(np.maximum(grad[at_lo] - lam, 0.0))))
    if np.any(at_hi):
        stat_viol = max(stat_viol, float(np.max(np.maximum(lam - grad[at_hi], 0.0))))
    return max(primal_viol, stat_viol)


def optimize_budget_allocation(
    evaluator: ProfitResponseEvaluator,
    cfg: MMMScenarioConfig,
    cov_beta: np.ndarray | None = None,
    risk_aversion_eta: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Solve budget-neutral constrained 3-year gross profit maximization via SLSQP.

    When risk_aversion_eta > 0 and cov_beta is supplied, maximizes the Posterior
    Uncertainty-Aware (PUA) certainty-equivalent incremental profit:
        U_eta(s) = DeltaPi_hat(s) - eta * sqrt(g_beta(s)^T V_post g_beta(s) + eps)
    which penalizes reallocations whose estimated gain does not exceed posterior uncertainty,
    mitigating the Optimizer's Curse (Smith & Winkler, 2006).
    """
    s0 = cfg.base_spend_m.copy()
    total_budget = float(np.sum(s0))
    lo, hi = get_reallocation_bounds(cfg)
    bounds = list(zip(lo, hi))
    p_base_hat = evaluator.three_year_gross_profit(s0)

    constraints = [
        {
            "type": "eq",
            "fun": lambda s: float(np.sum(s) - total_budget),
            "jac": lambda s: np.ones_like(s),
        }
    ]

    if cov_beta is not None and risk_aversion_eta > 0.0:
        eps_smooth = 1e-6

        def neg_util(s: np.ndarray) -> float:
            delta_pi = evaluator.three_year_gross_profit(s) - p_base_hat
            g_b = evaluator.incremental_profit_grad_beta(s)
            var_dp = float(g_b @ cov_beta @ g_b)
            sd_dp = np.sqrt(max(var_dp, 0.0) + eps_smooth) - np.sqrt(eps_smooth)
            return -(delta_pi - risk_aversion_eta * sd_dp)

        res = minimize(
            neg_util,
            x0=s0.copy(),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 250},
        )
        s_opt = np.clip(res.x, lo, hi)
        drift = total_budget - float(np.sum(s_opt))
        if abs(drift) > 1e-9:
            free = (s_opt > lo + 1e-6) & (s_opt < hi - 1e-6)
            if np.any(free):
                s_opt[free] += drift / np.sum(free)
        eps_fd = 1e-5
        grad_u = np.zeros_like(s_opt)
        for k_i in range(len(s_opt)):
            e_k = np.zeros_like(s_opt)
            e_k[k_i] = eps_fd
            grad_u[k_i] = (-neg_util(s_opt + e_k) - (-neg_util(s_opt - e_k))) / (2.0 * eps_fd)
        kkt_pua = _compute_bound_constrained_kkt_residual(s_opt, grad_u, lo, hi, total_budget)
        return s_opt, kkt_pua

    def neg_profit(s: np.ndarray) -> float:
        return -evaluator.three_year_gross_profit(s)

    def neg_grad(s: np.ndarray) -> np.ndarray:
        return -evaluator.three_year_mroi(s)

    res = minimize(
        neg_profit,
        x0=s0.copy(),
        jac=neg_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 300},
    )
    s_opt = np.clip(res.x, lo, hi)
    drift = total_budget - float(np.sum(s_opt))
    if abs(drift) > 1e-9:
        free = (s_opt > lo + 1e-6) & (s_opt < hi - 1e-6)
        if np.any(free):
            s_opt[free] += drift / np.sum(free)

    mroi_opt = evaluator.three_year_mroi(s_opt)
    kkt_res = _compute_bound_constrained_kkt_residual(s_opt, mroi_opt, lo, hi, total_budget)

    return s_opt, kkt_res


def build_true_evaluator(panel: Dict[str, np.ndarray], cfg: MMMScenarioConfig) -> ProfitResponseEvaluator:
    """Construct ground-truth 3-year profit evaluator on the post-shift panel."""
    t_hist = int(panel["t_hist"])
    base_eta = (
        panel["alpha_i"][:, None]
        + panel["tau_t"][None, t_hist:]
        + cfg.gamma_omni * panel["omni_high"][:, t_hist:]
    )
    return ProfitResponseEvaluator(
        panel=panel,
        cfg=cfg,
        beta=panel["beta_post"],
        baseline_eta=base_eta,
        gamma_tier1_detail=cfg.gamma_tier1_detail,
    )


def build_estimated_evaluator(
    panel: Dict[str, np.ndarray],
    cfg: MMMScenarioConfig,
    beta_hat: np.ndarray,
    gamma_hat: np.ndarray,
    z_post: np.ndarray,
    kappa_override: np.ndarray | None = None,
    decay_override: np.ndarray | None = None,
    x_exposure: np.ndarray | None = None,
) -> ProfitResponseEvaluator:
    """Construct estimated 3-year profit evaluator from a fitted NB-MMM.

    Note: In z_post, the columns are:
      [intercept, tier1, baseline_proxy, rel_t, sin_q, cos_q, tier1*psi0, omni]
    We separate out tier1*psi0 (index -2) into gamma_tier1_detail so scaling channel 0
    correctly scales the Tier-1 interaction term as well!
    """
    n = panel["y"].shape[0]
    t_post = int(panel["t_post"])
    # Clip negative channel elasticities at 0 for economic decision optimization
    # (while preserving raw beta_hat for statistical RMSE evaluation)
    beta_pos = np.maximum(beta_hat, 0.0)
    gamma_tier1 = max(float(gamma_hat[-2]), 0.0)

    # Non-channel baseline eta: all z_post columns except tier1*psi0 (index -2)
    z_mask = np.ones(z_post.shape[1], dtype=bool)
    z_mask[-2] = False
    base_eta_flat = z_post[:, z_mask] @ gamma_hat[z_mask]
    base_eta = base_eta_flat.reshape(n, t_post)

    return ProfitResponseEvaluator(
        panel=panel,
        cfg=cfg,
        beta=beta_pos,
        baseline_eta=base_eta,
        gamma_tier1_detail=gamma_tier1,
        kappa_override=kappa_override,
        decay_override=decay_override,
        x_exposure=x_exposure,
    )


def evaluate_estimator(
    method_name: str,
    beta_hat: np.ndarray,
    est_eval: ProfitResponseEvaluator,
    true_eval: ProfitResponseEvaluator,
    cfg: MMMScenarioConfig,
    s_oracle: np.ndarray,
    profit_baseline: float,
    profit_oracle: float,
    cov_beta: np.ndarray | None = None,
    risk_aversion_eta: float = 0.0,
) -> ReallocationEval:
    """Evaluate statistical & economic decision performance of an estimator."""
    s0 = cfg.base_spend_m
    s_opt, kkt_res = optimize_budget_allocation(
        est_eval, cfg, cov_beta=cov_beta, risk_aversion_eta=risk_aversion_eta
    )

    mroi_est = est_eval.three_year_mroi(s0)
    mroi_true = true_eval.three_year_mroi(s0)
    roi_est = est_eval.three_year_channel_roi(s0)
    roi_true = true_eval.three_year_channel_roi(s0)

    beta_rmse = float(np.sqrt(np.mean((beta_hat - true_eval.beta) ** 2)))
    mroi_mae = float(np.mean(np.abs(mroi_est - mroi_true)))
    rho_sp = float(spearmanr(mroi_est, mroi_true).statistic)
    if not np.isfinite(rho_sp):
        rho_sp = 0.0

    profit_realized = true_eval.three_year_gross_profit(s_opt)
    gain_realized = profit_realized - profit_baseline
    gain_oracle = profit_oracle - profit_baseline
    regret = max(0.0, profit_oracle - profit_realized)
    pct_captured = 100.0 * gain_realized / max(gain_oracle, 1e-9)

    return ReallocationEval(
        method=method_name,
        spend_opt_m=s_opt,
        mroi_est=mroi_est,
        mroi_true=mroi_true,
        roi_est=roi_est,
        roi_true=roi_true,
        beta_rmse=beta_rmse,
        mroi_mae=mroi_mae,
        mroi_spearman=rho_sp,
        profit_baseline_m=profit_baseline,
        profit_oracle_m=profit_oracle,
        profit_realized_m=profit_realized,
        profit_gain_realized_m=gain_realized,
        profit_gain_oracle_m=gain_oracle,
        regret_m=regret,
        pct_oracle_gain_captured=pct_captured,
        destroyed_profit=bool(gain_realized < 0.0),
        kkt_residual=kkt_res,
    )
