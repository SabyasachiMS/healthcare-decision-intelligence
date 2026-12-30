"""High-level reusable scikit-learn-style API for Adaptive Power-Prior Bayesian MMM,
Posterior Uncertainty-Aware Budget Optimization (PUA-Opt), and CRM Audit Calibration.

Designed for healthcare and specialty pharmaceutical commercial analytics teams
and academic researchers evaluating non-stationary account-quarter marketing mix models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from .dgp import CHANNEL_NAMES, MMMScenarioConfig
from .models import (
    FitResult,
    apply_audit_regression_calibration,
    build_design_matrix,
    fit_nb_map,
    fit_power_prior_mmm,
    fit_ridge_nb_glm,
)
from .optimizer import (
    ProfitResponseEvaluator,
    build_estimated_evaluator,
    optimize_budget_allocation,
)


@dataclass
class OptimizationResult:
    """Structured output of budget-neutral 3-year mROI reallocation."""

    spend_baseline_m: np.ndarray
    spend_optimal_m: np.ndarray
    spend_delta_m: np.ndarray
    mroi_baseline: np.ndarray
    roi_baseline: np.ndarray
    profit_baseline_est_m: float
    profit_optimal_est_m: float
    expected_gain_m: float
    posterior_sd_gain_m: float
    kkt_residual: float
    channel_names: Sequence[str]

    def reallocation_table(self) -> pd.DataFrame:
        """Return a formatted channel-level budget reallocation table."""
        df = pd.DataFrame(
            {
                "channel": list(self.channel_names),
                "baseline_spend_m": np.round(self.spend_baseline_m, 2),
                "optimal_spend_m": np.round(self.spend_optimal_m, 2),
                "delta_spend_m": np.round(self.spend_delta_m, 2),
                "baseline_3yr_roi_pct": np.round(self.roi_baseline * 100.0, 1),
                "baseline_3yr_mroi_pct": np.round(self.mroi_baseline * 100.0, 1),
            }
        )
        return df


class AdaptivePowerPriorMMM:
    """Account-quarter Negative Binomial MMM with Schur-complement nuisance profiling
    and Empirical-Bayes calibrated Power-Prior borrowing across lifecycle regime shifts.

    Supported estimation modes:
      - ``"scalar_eb"``: Scalar Empirical-Bayes Power Prior (EB-PP-MMM; recommended default).
      - ``"channel_adaptive"``: Pillar-Adaptive Power Prior (CA-PP-MMM) with separate
        borrowing weights for HCP Personal, HCP Digital, and DTC Digital.
      - ``"rigid"``: Standard Informative Bayesian MMM (a_0 = 1.0).
      - ``"fixed"``: Fixed scalar power prior (a_0 = ``fixed_a``).
      - ``"nb_glm"``: Unregularized post-shift Negative Binomial GLM.
      - ``"ridge_glm"``: Account-grouped 3-fold CV L2-penalized Negative Binomial GLM.
    """

    def __init__(
        self,
        mode: Literal["scalar_eb", "channel_adaptive", "rigid", "fixed", "nb_glm", "ridge_glm"] = "scalar_eb",
        fixed_a: float = 0.5,
        vague_prec: float = 0.25,
    ):
        self.mode = mode
        self.fixed_a = float(fixed_a)
        self.vague_prec = float(vague_prec)
        self.hist_fit_: Optional[FitResult] = None
        self.post_mle_: Optional[FitResult] = None
        self.fit_result_: Optional[FitResult] = None
        self.channel_names_: Sequence[str] = CHANNEL_NAMES

    def fit_panel(
        self,
        panel: Dict[str, np.ndarray],
        cfg: MMMScenarioConfig,
        x_key: str = "x_obs",
        channel_names: Optional[Sequence[str]] = None,
    ) -> "AdaptivePowerPriorMMM":
        """Fit historical and post-shift account-quarter panel regimes.

        Args:
            panel: Dictionary containing ``y``, ``x_obs`` (or ``x_true``), ``tier1``,
                ``market_volume_z``, ``t_hist``, and ``t_post``.
            cfg: ``MMMScenarioConfig`` defining adstock decay and Hill saturation.
            x_key: Key in ``panel`` holding promotional exposures (default ``"x_obs"``).
            channel_names: Optional custom channel labels.
        """
        self.channel_names_ = list(channel_names) if channel_names is not None else list(CHANNEL_NAMES)
        t_hist = int(panel["t_hist"])
        t_post = int(panel["t_post"])
        x_arr = panel[x_key]
        tier1 = panel["tier1"]
        mv = panel.get("market_volume_z", None)

        xh, zh = build_design_matrix(x_arr, tier1, cfg, 0, t_hist, mv)
        xp, zp = build_design_matrix(x_arr, tier1, cfg, t_hist, t_hist + t_post, mv)
        yh = panel["y"][:, :t_hist].reshape(-1)
        yp = panel["y"][:, t_hist : t_hist + t_post].reshape(-1)

        self.hist_fit_ = fit_nb_map(xh, zh, yh, name="Historical-NB")
        self.post_mle_ = fit_nb_map(xp, zp, yp, name="NB-GLM")

        if self.mode == "nb_glm":
            self.fit_result_ = self.post_mle_
        elif self.mode == "ridge_glm":
            acct_ids = np.repeat(np.arange(panel["y"].shape[0]), t_post)
            self.fit_result_ = fit_ridge_nb_glm(xp, zp, yp, account_ids=acct_ids)
        else:
            self.fit_result_ = fit_power_prior_mmm(
                xp,
                zp,
                yp,
                self.hist_fit_,
                self.post_mle_,
                mode=self.mode,
                fixed_a=self.fixed_a,
                vague_prec=self.vague_prec,
            )
        return self

    @property
    def borrowing_weights_(self) -> np.ndarray:
        """Calibrated historical power-prior borrowing weights a_hat in [0, 1]."""
        if self.fit_result_ is None:
            raise RuntimeError("Model has not been fitted yet. Call fit_panel() first.")
        return np.asarray(self.fit_result_.borrowing_weights, dtype=float)

    def summary_table(self) -> pd.DataFrame:
        """Return posterior channel elasticities, standard errors, and 95% credible intervals."""
        if self.fit_result_ is None:
            raise RuntimeError("Model has not been fitted yet. Call fit_panel() first.")
        beta = self.fit_result_.beta
        se = np.sqrt(np.maximum(np.diag(self.fit_result_.cov_beta), 0.0))
        return pd.DataFrame(
            {
                "channel": list(self.channel_names_),
                "beta_post": np.round(beta, 4),
                "posterior_se": np.round(se, 4),
                "ci95_low": np.round(beta - 1.96 * se, 4),
                "ci95_high": np.round(beta + 1.96 * se, 4),
            }
        )


class PUAOptimizer:
    """Posterior Uncertainty-Aware (PUA-Opt) Budget Reallocation Optimizer.

    Maximizes certainty-equivalent incremental 3-year discounted gross profit:
        max_{s in S} { DeltaPi_hat(s) - eta * sqrt(g_beta(s)^T V_post g_beta(s)) }
    subject to budget neutrality (sum(s) = B) and operational channel guardrails,
    mitigating the Optimizer's Curse under finite-sample estimation noise.
    """

    def __init__(self, risk_aversion_eta: float = 1.0):
        self.risk_aversion_eta = float(risk_aversion_eta)

    def optimize(
        self,
        model: AdaptivePowerPriorMMM,
        panel: Dict[str, np.ndarray],
        cfg: MMMScenarioConfig,
        x_key: str = "x_obs",
    ) -> OptimizationResult:
        """Compute optimal budget-neutral channel reallocation from a fitted MMM."""
        if model.fit_result_ is None:
            raise RuntimeError("Fit AdaptivePowerPriorMMM before calling optimize().")

        t_hist = int(panel["t_hist"])
        t_post = int(panel["t_post"])
        _, zp = build_design_matrix(
            panel[x_key],
            panel["tier1"],
            cfg,
            t_hist,
            t_hist + t_post,
            panel.get("market_volume_z", None),
        )
        ev: ProfitResponseEvaluator = build_estimated_evaluator(
            panel, cfg, model.fit_result_.beta, model.fit_result_.gamma, zp, x_exposure=panel[x_key]
        )
        s0 = cfg.base_spend_m.copy()
        cov_b = model.fit_result_.cov_beta if self.risk_aversion_eta > 0.0 else None
        s_opt, kkt = optimize_budget_allocation(
            ev, cfg, cov_beta=cov_b, risk_aversion_eta=self.risk_aversion_eta
        )

        p0 = ev.three_year_gross_profit(s0)
        p_opt = ev.three_year_gross_profit(s_opt)
        g_b = ev.incremental_profit_grad_beta(s_opt)
        sd_gain = float(np.sqrt(max(float(g_b @ model.fit_result_.cov_beta @ g_b), 0.0)))

        return OptimizationResult(
            spend_baseline_m=s0,
            spend_optimal_m=s_opt,
            spend_delta_m=s_opt - s0,
            mroi_baseline=ev.three_year_mroi(s0),
            roi_baseline=ev.three_year_channel_roi(s0),
            profit_baseline_est_m=p0,
            profit_optimal_est_m=p_opt,
            expected_gain_m=p_opt - p0,
            posterior_sd_gain_m=sd_gain,
            kkt_residual=kkt,
            channel_names=model.channel_names_,
        )


class AuditRegressionCalibrator:
    """Partial Audit Regression Calibration (Audit-RC) for territory CRM call under-reporting.

    Adjusts observed field-detailing exposures via partial shrinkage:
        pi_tilde_u = 1 - alpha * (1 - pi_hat_u),    X_cal = X_obs / pi_tilde_u
    Recommended default ``alpha = 0.75–0.80`` balances attenuation recovery against
    robustness when territory audits overstate under-reporting.
    """

    def __init__(self, shrinkage_alpha: float = 0.80):
        if not (0.0 <= shrinkage_alpha <= 1.0):
            raise ValueError("shrinkage_alpha must lie in [0, 1].")
        self.shrinkage_alpha = float(shrinkage_alpha)

    def calibrate_exposures(
        self,
        x_obs: np.ndarray,
        account_capture_rates: Optional[np.ndarray] = None,
        territories: Optional[np.ndarray] = None,
        territory_audit_rates: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return calibrated exposure tensor with Channel 0 de-biased by audit capture rates.

        Accepts either per-account capture rates ``account_capture_rates`` of shape ``(N,)``
        or territory assignments ``territories`` + ``territory_audit_rates`` of shape ``(U,)``.
        """
        if territories is not None and territory_audit_rates is not None:
            return apply_audit_regression_calibration(
                x_obs, territories, territory_audit_rates, shrinkage_alpha=self.shrinkage_alpha
            )
        if account_capture_rates is None:
            raise ValueError("Provide either account_capture_rates or (territories, territory_audit_rates).")
        rates = np.clip(np.asarray(account_capture_rates, dtype=float), 0.20, 1.0)
        eff = 1.0 - self.shrinkage_alpha * (1.0 - rates)
        x_cal = x_obs.copy()
        x_cal[:, :, 0] = x_obs[:, :, 0] / eff[:, None]
        return x_cal
