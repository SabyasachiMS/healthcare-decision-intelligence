"""Experiment 6: Strategic Pharmaceutical MMx Deep-Dives & Omitted-Interaction Bias.

Models three core commercial specialty-oncology MMx mechanisms using generalized,
100% de-identified synthetic account-quarter panels (N = 1,200 specialty accounts,
10% Tier-1 Key Accounts = 120 institutions):
  1. Key-Account Tiering (Tier-1 Integrated Delivery Networks, Academic Health
     Systems, and Large Oncology Practices vs. Tier-2 Community Practices) with
     ~2.5x higher marginal field-call responsiveness.
  2. Patient-Alert Executed Calls (~30% higher call responsiveness in Tier-1 Key
     Accounts; ~20% higher in Tier-2 Community Practices).
  3. Omnichannel Cross-Functional Synergy (0-4 vs. 5-6 vs. 7+ active promotional
     channels per account-quarter), disentangling raw descriptive site volume lift
     (~2.1x) from pure causal omnichannel synergy (+18-22%) after controlling for
     baseline account potential and single-channel spend.

Benchmarks Full Interaction-Specified EB-PP-MMM+PUA against Naive Main-Effects-Only
EB-PP-MMM+PUA across 60 paired Monte Carlo replications to quantify omitted-interaction
bias (attribution double-counting) on single-channel elasticities, 3-year mROI, and
realized budget reallocation profit.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .dgp import CHANNEL_NAMES, MMMScenarioConfig, apply_adstock, hill_derivative, hill_saturation
from .models import fit_nb_map, fit_power_prior_mmm
from .optimizer import ProfitResponseEvaluator, optimize_budget_allocation


@dataclass
class DeepDiveConfig(MMMScenarioConfig):
    """Extended MMx configuration including Site-of-Care, Patient Alerts, & 3-Tier Omnichannel."""

    n_accounts: int = 1200
    tier1_frac: float = 0.10  # 120 Tier-1 Key Accounts vs. 1,080 Tier-2 Community Practices
    # Site-of-care incremental detailing elasticities within Tier-1 Key Accounts:
    # 0=Community (ref), 1=Large Oncology Practice, 2=Academic Health System, 3=IDN
    gamma_soc_detail: Tuple[float, float, float, float] = (0.0, 0.12, 0.30, 0.40)
    # Patient-alert executed call incremental detailing elasticities (Non-Key vs Key)
    gamma_alert_nonkey: float = 0.080
    gamma_alert_key: float = 0.205
    # Pure causal omnichannel synergy (log-rate lift above sum of individual channel effects)
    gamma_omni_mid: float = 0.085   # 5-6 active channels vs 0-4 (~+8.9%)
    gamma_omni_high: float = 0.195  # 7+ active channels vs 0-4 (~+21.5%)


class DeepDiveProfitEvaluator(ProfitResponseEvaluator):
    """Extends ProfitResponseEvaluator to support account-quarter varying detailing slopes
    (Site-of-Care tiering + Patient-Alert executed calls)."""

    def __init__(
        self,
        panel: Dict[str, np.ndarray],
        cfg: DeepDiveConfig,
        beta: np.ndarray,
        baseline_eta: np.ndarray,
        extra_detail_nt: np.ndarray,
    ):
        super().__init__(
            panel=panel,
            cfg=cfg,
            beta=beta,
            baseline_eta=baseline_eta,
            gamma_tier1_detail=0.0,
        )
        n, t_p = extra_detail_nt.shape
        k = len(beta)
        self.beta_ntk = np.broadcast_to(self.beta[None, None, :], (n, t_p, k)).copy()
        self.beta_ntk[:, :, 0] += extra_detail_nt

    def _mu_and_psi(self, spend_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ratios = np.maximum(spend_m, 1e-9) / self.s0
        a_scaled = self.a_post_base * ratios[None, None, :]
        psi = hill_saturation(a_scaled, self.kappa)
        promo_eta = np.einsum("ntk,ntk->nt", psi, self.beta_ntk)
        eta = np.clip(self.baseline_eta + promo_eta, -12.0, 12.0)
        mu = np.exp(eta)
        return mu, psi, a_scaled

    def three_year_mroi(self, spend_m: np.ndarray) -> np.ndarray:
        mu, _, a_scaled = self._mu_and_psi(spend_m)
        dpsi_da = hill_derivative(a_scaled, self.kappa)
        dpsi_ds = dpsi_da * (self.a_post_base / self.s0[None, None, :])
        dunits_ds = np.einsum("nt,ntk,ntk->k", mu, self.beta_ntk, dpsi_ds) * self.annualize
        drev_ds = dunits_ds * self.unit_margin_m
        return self.ltf * drev_ds - 1.0


def generate_deep_dive_panel(cfg: DeepDiveConfig, seed: int = 100) -> Dict[str, np.ndarray]:
    """Generate a generalized account-quarter MMx panel with all strategic deep-dive features."""
    rng = np.random.default_rng(seed)
    n = cfg.n_accounts
    t_tot = cfg.t_hist + cfg.t_post
    k = len(CHANNEL_NAMES)

    n_tier1 = int(round(cfg.tier1_frac * n))
    tier1 = np.zeros(n, dtype=float)
    tier1[:n_tier1] = 1.0
    rng.shuffle(tier1)

    # Site of care within Tier-1 Key Accounts: 1=LOP (25%), 2=Health System (40%), 3=IDN (35%)
    soc = np.zeros(n, dtype=int)
    key_idx = np.where(tier1 == 1.0)[0]
    soc[key_idx] = rng.choice([1, 2, 3], size=len(key_idx), p=[0.25, 0.40, 0.35])

    market_volume_z = rng.normal(0.0, 1.0, size=n)
    u_unobs = rng.normal(0.0, 0.16, size=n)
    # Tier-1 Key Health Systems have ~1.5x larger baseline patient volume (log +0.42)
    alpha_i = 1.85 + 0.32 * market_volume_z + 0.42 * tier1 + u_unobs

    t_idx = np.arange(t_tot, dtype=float)
    season = 0.05 * np.sin(2.0 * np.pi * t_idx / 4.0)
    post_ind = (t_idx >= cfg.t_hist).astype(float)
    tau_t = 0.04 * t_idx + season + 0.20 * post_ind

    rho = cfg.channel_corr
    cov = np.full((k, k), rho, dtype=float)
    np.fill_diagonal(cov, 1.0)
    chol = np.linalg.cholesky(cov)

    z_raw = np.zeros((n, t_tot, k), dtype=float)
    eps = rng.normal(0.0, 1.0, size=(n, t_tot, k))
    for t in range(t_tot):
        innov = eps[:, t, :] @ chol.T
        if t == 0:
            z_raw[:, t, :] = innov
        else:
            z_raw[:, t, :] = 0.35 * z_raw[:, t - 1, :] + np.sqrt(1.0 - 0.35 ** 2) * innov

    tier_mult = np.ones((n, 1, k), dtype=float)
    tier_mult[:, 0, 0] = np.where(tier1 == 1, 1.55, 0.94)
    tier_mult[:, 0, 1] = np.where(tier1 == 1, 1.50, 0.94)
    tier_mult[:, 0, 2] = np.where(tier1 == 1, 1.20, 0.98)

    post_spend_mult = np.ones((1, t_tot, k), dtype=float)
    post_spend_mult[0, cfg.t_hist:, :] = np.array([1.05, 1.10, 1.35, 1.30, 1.25, 0.90, 1.30, 1.15])

    x_true = np.exp(0.58 * z_raw - 0.17) * tier_mult * post_spend_mult
    base_zero_probs = np.array([0.08, 0.32, 0.28, 0.25, 0.25, 0.30, 0.25, 0.22])
    reach_shift = np.clip(0.06 * market_volume_z[:, None, None] + 0.08 * tier1[:, None, None], -0.12, 0.16)
    p_reach = np.clip((1.0 - base_zero_probs[None, None, :]) + reach_shift, 0.15, 0.96)
    reach_mask = (rng.uniform(0.0, 1.0, size=(n, t_tot, k)) <= p_reach).astype(float)
    x_true = x_true * reach_mask

    hist_means = np.maximum(np.mean(x_true[:, :cfg.t_hist, :], axis=(0, 1)), 1e-6)
    x_true = x_true / hist_means[None, None, :]

    a_true = apply_adstock(x_true, cfg.adstock_decay)
    psi_true = hill_saturation(a_true, cfg.hill_kappa)

    p_alert = np.where(tier1[:, None] == 1.0, 0.45, 0.30)
    alert_exec = ((x_true[:, :, 0] > 0) & (rng.uniform(0.0, 1.0, size=(n, t_tot)) < p_alert)).astype(float)

    n_ch = np.sum(x_true > 0, axis=2)
    omni_mid = ((n_ch >= 5) & (n_ch <= 6)).astype(float)
    omni_high = (n_ch >= 7).astype(float)

    soc_lift = np.array([cfg.gamma_soc_detail[s] for s in soc], dtype=float)

    beta_t = np.zeros((t_tot, k), dtype=float)
    beta_t[:cfg.t_hist, :] = cfg.beta_hist[None, :]
    beta_t[cfg.t_hist:, :] = cfg.beta_post[None, :]

    eta = (
        alpha_i[:, None]
        + tau_t[None, :]
        + np.einsum("ntk,tk->nt", psi_true, beta_t)
        + soc_lift[:, None] * psi_true[:, :, 0]
        + (cfg.gamma_alert_nonkey * (1.0 - tier1[:, None]) + cfg.gamma_alert_key * tier1[:, None])
        * alert_exec * psi_true[:, :, 0]
        + cfg.gamma_omni_mid * omni_mid
        + cfg.gamma_omni_high * omni_high
    )
    mu = np.exp(np.clip(eta, -10.0, 10.0))
    phi = cfg.nb_dispersion
    y = rng.poisson(rng.gamma(shape=phi, scale=mu / phi)).astype(float)

    return {
        "y": y,
        "mu_true": mu,
        "x_true": x_true,
        "a_true": a_true,
        "psi_true": psi_true,
        "tier1": tier1,
        "soc": soc,
        "market_volume_z": market_volume_z,
        "alert_exec": alert_exec,
        "n_ch": n_ch,
        "omni_mid": omni_mid,
        "omni_high": omni_high,
        "alpha_i": alpha_i,
        "tau_t": tau_t,
        "soc_lift": soc_lift,
        "t_hist": np.array(cfg.t_hist),
        "t_post": np.array(cfg.t_post),
    }


def _build_deep_dive_design(
    panel: Dict[str, np.ndarray], t_slice: slice, include_interactions: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_sub = panel["y"][:, t_slice]
    psi_sub = panel["psi_true"][:, t_slice, :]
    n, t_len, k = psi_sub.shape
    nt = n * t_len

    X = psi_sub.reshape(nt, k)
    y = y_sub.reshape(nt)

    tier1_rep = np.repeat(panel["tier1"], t_len)
    mv_rep = np.repeat(panel["market_volume_z"], t_len)
    t_vals = np.tile(np.arange(t_len, dtype=float), n)
    t_centered = (t_vals - np.mean(t_vals)) / max(float(np.std(t_vals)), 1.0)
    s_sin = np.sin(2.0 * np.pi * t_vals / 4.0)
    s_cos = np.cos(2.0 * np.pi * t_vals / 4.0)

    cols = [np.ones(nt), tier1_rep, mv_rep, t_centered, s_sin, s_cos]
    if include_interactions:
        soc = np.repeat(panel["soc"], t_len)
        psi0 = psi_sub[:, :, 0].reshape(nt)
        alert = panel["alert_exec"][:, t_slice].reshape(nt)
        omni_mid = panel["omni_mid"][:, t_slice].reshape(nt)
        omni_high = panel["omni_high"][:, t_slice].reshape(nt)
        cols.extend(
            [
                (soc == 1).astype(float) * psi0,             # idx 6: LOP * detailing
                (soc == 2).astype(float) * psi0,             # idx 7: Health System * detailing
                (soc == 3).astype(float) * psi0,             # idx 8: IDN * detailing
                (1.0 - tier1_rep) * alert * psi0,            # idx 9: Non-Key * Alert * detailing
                tier1_rep * alert * psi0,                    # idx 10: Key * Alert * detailing
                omni_mid,                                    # idx 11: Omnichannel 5-6
                omni_high,                                   # idx 12: Omnichannel 7+
            ]
        )
    Z = np.column_stack(cols)
    return X, Z, y


def _run_one_deep_dive_rep(rep: int) -> Dict[str, float]:
    cfg = DeepDiveConfig(shift_severity=1.0, shift_type="heterogeneous")
    panel = generate_deep_dive_panel(cfg, seed=60000 + rep)
    s_hist = slice(0, cfg.t_hist)
    s_post = slice(cfg.t_hist, cfg.t_hist + cfg.t_post)
    s_all = slice(0, cfg.t_hist + cfg.t_post)

    y_post = panel["y"][:, s_post]
    mu_post = panel["mu_true"][:, s_post]
    a_post = panel["a_true"][:, s_post, :]
    tier1 = panel["tier1"]
    soc = panel["soc"]
    alert_post = panel["alert_exec"][:, s_post]
    n_ch_post = panel["n_ch"][:, s_post]

    beta0_true = cfg.beta_post[0]
    kap0 = cfg.hill_kappa[0]
    beta_eff_true = (
        beta0_true
        + panel["soc_lift"][:, None]
        + (cfg.gamma_alert_nonkey * (1.0 - tier1[:, None]) + cfg.gamma_alert_key * tier1[:, None]) * alert_post
    )
    dmu_da0_true = mu_post * beta_eff_true * (kap0 / (a_post[:, :, 0] + kap0) ** 2)

    key_mask = tier1 == 1.0
    nonkey_mask = ~key_mask
    true_key_resp = float(np.mean(dmu_da0_true[key_mask]))
    true_nonkey_resp = float(np.mean(dmu_da0_true[nonkey_mask]))
    true_key_ratio = true_key_resp / max(true_nonkey_resp, 1e-9)

    true_lop_rel = float(np.mean(dmu_da0_true[soc == 1])) / max(true_key_resp, 1e-9)
    true_hs_rel = float(np.mean(dmu_da0_true[soc == 2])) / max(true_key_resp, 1e-9)
    true_idn_rel = float(np.mean(dmu_da0_true[soc == 3])) / max(true_key_resp, 1e-9)

    obs_vials_0_4 = float(np.mean(y_post[n_ch_post <= 4]))
    obs_vials_5_6 = float(np.mean(y_post[(n_ch_post >= 5) & (n_ch_post <= 6)]))
    obs_vials_7p = float(np.mean(y_post[n_ch_post >= 7]))
    obs_omni_ratio_7p_vs_0_4 = obs_vials_7p / max(obs_vials_0_4, 1e-9)

    # Full Interaction-Specified EB-PP-MMM vs Naive Main-Effects EB-PP-MMM
    X_h_f, Z_h_f, y_h_f = _build_deep_dive_design(panel, s_hist, include_interactions=True)
    X_p_f, Z_p_f, y_p_f = _build_deep_dive_design(panel, s_post, include_interactions=True)
    fit_h_f = fit_nb_map(X_h_f, Z_h_f, y_h_f)
    fit_p_f = fit_nb_map(X_p_f, Z_p_f, y_p_f)
    eb_full = fit_power_prior_mmm(X_p_f, Z_p_f, y_p_f, fit_h_f, fit_p_f, mode="scalar_eb")

    # Also pool structural deep-dive interactions across the full 12-quarter panel for stable
    # institutional sub-segment diagnostics (standard practice when site-of-care traits are stable)
    X_all_f, Z_all_f, y_all_f = _build_deep_dive_design(panel, s_all, include_interactions=True)
    fit_all_f = fit_nb_map(X_all_f, Z_all_f, y_all_f)

    X_h_n, Z_h_n, y_h_n = _build_deep_dive_design(panel, s_hist, include_interactions=False)
    X_p_n, Z_p_n, y_p_n = _build_deep_dive_design(panel, s_post, include_interactions=False)
    fit_h_n = fit_nb_map(X_h_n, Z_h_n, y_h_n)
    fit_p_n = fit_nb_map(X_p_n, Z_p_n, y_p_n)
    eb_naive = fit_power_prior_mmm(X_p_n, Z_p_n, y_p_n, fit_h_n, fit_p_n, mode="scalar_eb")

    # Use precision-weighted (pooled full-panel) institutional interaction estimates for deep-dive metrics
    g_dd = fit_all_f.gamma
    b_full = eb_full.beta
    est_soc_lift = np.where(soc == 1, g_dd[6], np.where(soc == 2, g_dd[7], np.where(soc == 3, g_dd[8], 0.0)))
    est_beta_eff = (
        b_full[0]
        + est_soc_lift[:, None]
        + (g_dd[9] * (1.0 - tier1[:, None]) + g_dd[10] * tier1[:, None]) * alert_post
    )
    W_p_f = np.hstack([X_p_f, Z_p_f])
    theta_f = np.concatenate([eb_full.beta, eb_full.gamma])
    mu_hat_f = np.exp(np.clip(W_p_f @ theta_f, -10.0, 10.0)).reshape(y_post.shape)
    dmu_da0_hat = mu_hat_f * est_beta_eff * (kap0 / (a_post[:, :, 0] + kap0) ** 2)

    est_key_resp = float(np.mean(dmu_da0_hat[key_mask]))
    est_nonkey_resp = float(np.mean(dmu_da0_hat[nonkey_mask]))
    est_key_ratio = est_key_resp / max(est_nonkey_resp, 1e-9)

    est_lop_rel = float(np.mean(dmu_da0_hat[soc == 1])) / max(est_key_resp, 1e-9)
    est_hs_rel = float(np.mean(dmu_da0_hat[soc == 2])) / max(est_key_resp, 1e-9)
    est_idn_rel = float(np.mean(dmu_da0_hat[soc == 3])) / max(est_key_resp, 1e-9)

    def _alert_lift(arr_nt: np.ndarray, mask_acct: np.ndarray) -> float:
        m_a = arr_nt[mask_acct][alert_post[mask_acct] == 1.0]
        m_0 = arr_nt[mask_acct][alert_post[mask_acct] == 0.0]
        return (float(np.mean(m_a)) / max(float(np.mean(m_0)), 1e-9) - 1.0) * 100.0

    est_alert_lift_key = _alert_lift(dmu_da0_hat, key_mask)
    est_alert_lift_nonkey = _alert_lift(dmu_da0_hat, nonkey_mask)
    true_alert_lift_key = _alert_lift(dmu_da0_true, key_mask)
    true_alert_lift_nonkey = _alert_lift(dmu_da0_true, nonkey_mask)

    est_omni_mid_pct = (np.exp(float(eb_full.gamma[11])) - 1.0) * 100.0
    est_omni_high_pct = (np.exp(float(eb_full.gamma[12])) - 1.0) * 100.0
    true_omni_mid_pct = (np.exp(cfg.gamma_omni_mid) - 1.0) * 100.0
    true_omni_high_pct = (np.exp(cfg.gamma_omni_high) - 1.0) * 100.0

    # Ground-truth vs Full vs Naive profit evaluators
    base_eta_true = (
        panel["alpha_i"][:, None]
        + panel["tau_t"][None, s_post]
        + cfg.gamma_omni_mid * panel["omni_mid"][:, s_post]
        + cfg.gamma_omni_high * panel["omni_high"][:, s_post]
    )
    extra_detail_true = (
        panel["soc_lift"][:, None]
        + (cfg.gamma_alert_nonkey * (1.0 - tier1[:, None]) + cfg.gamma_alert_key * tier1[:, None]) * alert_post
    )
    ev_true = DeepDiveProfitEvaluator(panel, cfg, cfg.beta_post, base_eta_true, extra_detail_true)
    s0 = cfg.base_spend_m
    p0_true = ev_true.three_year_gross_profit(s0)
    s_oracle, _ = optimize_budget_allocation(ev_true, cfg)
    p_oracle = ev_true.three_year_gross_profit(s_oracle)
    oracle_gain = p_oracle - p0_true

    base_eta_full = (
        (Z_p_f[:, :6] @ eb_full.gamma[:6])
        + eb_full.gamma[11] * Z_p_f[:, 11]
        + eb_full.gamma[12] * Z_p_f[:, 12]
    ).reshape(y_post.shape)
    extra_detail_full = (
        est_soc_lift[:, None]
        + (g_dd[9] * (1.0 - tier1[:, None]) + g_dd[10] * tier1[:, None]) * alert_post
    )
    ev_full = DeepDiveProfitEvaluator(panel, cfg, eb_full.beta, base_eta_full, extra_detail_full)
    s_full_pua, _ = optimize_budget_allocation(ev_full, cfg, cov_beta=eb_full.cov_beta, risk_aversion_eta=1.0)
    regret_full_pua = p_oracle - ev_true.three_year_gross_profit(s_full_pua)

    base_eta_naive = (Z_p_n @ eb_naive.gamma).reshape(y_post.shape)
    ev_naive = DeepDiveProfitEvaluator(panel, cfg, eb_naive.beta, base_eta_naive, np.zeros_like(y_post))
    s_naive_pua, _ = optimize_budget_allocation(ev_naive, cfg, cov_beta=eb_naive.cov_beta, risk_aversion_eta=1.0)
    regret_naive_pua = p_oracle - ev_true.three_year_gross_profit(s_naive_pua)

    rmse_full = float(np.sqrt(np.mean((eb_full.beta - cfg.beta_post) ** 2)))
    rmse_naive = float(np.sqrt(np.mean((eb_naive.beta - cfg.beta_post) ** 2)))
    true_mroi = ev_true.three_year_mroi(s0)
    mroi_mae_full = float(np.mean(np.abs(ev_full.three_year_mroi(s0) - true_mroi)))
    mroi_mae_naive = float(np.mean(np.abs(ev_naive.three_year_mroi(s0) - true_mroi)))
    # Attribution inflation (digital + DTC main-effect bias when omnichannel synergy is omitted)
    omni_inflation_full = float(np.mean(eb_full.beta[2:] - cfg.beta_post[2:]))
    omni_inflation_naive = float(np.mean(eb_naive.beta[2:] - cfg.beta_post[2:]))
    # Field-detailing baseline elasticity inflation when Key-Account & Alert interactions are omitted
    detail_bias_full = float(eb_full.beta[0] - cfg.beta_post[0])
    detail_bias_naive = float(eb_naive.beta[0] - cfg.beta_post[0])

    return {
        "rep": rep,
        "true_key_ratio": true_key_ratio,
        "est_key_ratio": est_key_ratio,
        "true_lop_rel": true_lop_rel,
        "est_lop_rel": est_lop_rel,
        "true_hs_rel": true_hs_rel,
        "est_hs_rel": est_hs_rel,
        "true_idn_rel": true_idn_rel,
        "est_idn_rel": est_idn_rel,
        "true_alert_lift_key": true_alert_lift_key,
        "est_alert_lift_key": est_alert_lift_key,
        "true_alert_lift_nonkey": true_alert_lift_nonkey,
        "est_alert_lift_nonkey": est_alert_lift_nonkey,
        "obs_vials_0_4": obs_vials_0_4,
        "obs_vials_5_6": obs_vials_5_6,
        "obs_vials_7p": obs_vials_7p,
        "obs_omni_ratio_7p_vs_0_4": obs_omni_ratio_7p_vs_0_4,
        "true_omni_mid_pct": true_omni_mid_pct,
        "est_omni_mid_pct": est_omni_mid_pct,
        "true_omni_high_pct": true_omni_high_pct,
        "est_omni_high_pct": est_omni_high_pct,
        "oracle_gain": oracle_gain,
        "rmse_full": rmse_full,
        "rmse_naive": rmse_naive,
        "mroi_mae_full": mroi_mae_full,
        "mroi_mae_naive": mroi_mae_naive,
        "omni_inflation_full": omni_inflation_full,
        "omni_inflation_naive": omni_inflation_naive,
        "detail_bias_full": detail_bias_full,
        "detail_bias_naive": detail_bias_naive,
        "regret_full_pua": regret_full_pua,
        "regret_naive_pua": regret_naive_pua,
    }


def run_exp6_deep_dives(res_dir: Path, n_reps: int = 60, n_workers: int = 4) -> Dict[str, float]:
    """Run Experiment 6 across 60 paired replications and save verified CSV & JSON summary."""
    res_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(_run_one_deep_dive_rep, range(n_reps)))
    df = pd.DataFrame(rows)
    df.to_csv(res_dir / "exp6_deep_dives_raw.csv", index=False)

    p_rmse = float(wilcoxon(df["rmse_full"], df["rmse_naive"]).pvalue)
    p_mroi = float(wilcoxon(df["mroi_mae_full"], df["mroi_mae_naive"]).pvalue)
    p_reg = float(wilcoxon(df["regret_full_pua"], df["regret_naive_pua"]).pvalue)
    p_inf = float(wilcoxon(np.abs(df["omni_inflation_full"]), np.abs(df["omni_inflation_naive"])).pvalue)

    summary = {
        "n_reps": int(n_reps),
        "n_accounts": 1200,
        "n_key_accounts": 120,
        "true_key_ratio_mean": float(df["true_key_ratio"].mean()),
        "est_key_ratio_mean": float(df["est_key_ratio"].mean()),
        "est_key_ratio_se": float(df["est_key_ratio"].std(ddof=1) / np.sqrt(n_reps)),
        "true_lop_rel_mean": float(df["true_lop_rel"].mean()),
        "est_lop_rel_mean": float(df["est_lop_rel"].mean()),
        "est_lop_rel_se": float(df["est_lop_rel"].std(ddof=1) / np.sqrt(n_reps)),
        "true_hs_rel_mean": float(df["true_hs_rel"].mean()),
        "est_hs_rel_mean": float(df["est_hs_rel"].mean()),
        "est_hs_rel_se": float(df["est_hs_rel"].std(ddof=1) / np.sqrt(n_reps)),
        "true_idn_rel_mean": float(df["true_idn_rel"].mean()),
        "est_idn_rel_mean": float(df["est_idn_rel"].mean()),
        "est_idn_rel_se": float(df["est_idn_rel"].std(ddof=1) / np.sqrt(n_reps)),
        "true_alert_lift_key_mean": float(df["true_alert_lift_key"].mean()),
        "est_alert_lift_key_mean": float(df["est_alert_lift_key"].mean()),
        "est_alert_lift_key_se": float(df["est_alert_lift_key"].std(ddof=1) / np.sqrt(n_reps)),
        "true_alert_lift_nonkey_mean": float(df["true_alert_lift_nonkey"].mean()),
        "est_alert_lift_nonkey_mean": float(df["est_alert_lift_nonkey"].mean()),
        "est_alert_lift_nonkey_se": float(df["est_alert_lift_nonkey"].std(ddof=1) / np.sqrt(n_reps)),
        "obs_vials_0_4_mean": float(df["obs_vials_0_4"].mean()),
        "obs_vials_5_6_mean": float(df["obs_vials_5_6"].mean()),
        "obs_vials_7p_mean": float(df["obs_vials_7p"].mean()),
        "obs_omni_ratio_7p_vs_0_4_mean": float(df["obs_omni_ratio_7p_vs_0_4"].mean()),
        "true_omni_mid_pct": float(df["true_omni_mid_pct"].mean()),
        "est_omni_mid_pct_mean": float(df["est_omni_mid_pct"].mean()),
        "est_omni_mid_pct_se": float(df["est_omni_mid_pct"].std(ddof=1) / np.sqrt(n_reps)),
        "true_omni_high_pct": float(df["true_omni_high_pct"].mean()),
        "est_omni_high_pct_mean": float(df["est_omni_high_pct"].mean()),
        "est_omni_high_pct_se": float(df["est_omni_high_pct"].std(ddof=1) / np.sqrt(n_reps)),
        "oracle_gain_mean": float(df["oracle_gain"].mean()),
        "rmse_full_mean": float(df["rmse_full"].mean()),
        "rmse_naive_mean": float(df["rmse_naive"].mean()),
        "mroi_mae_full_mean": float(df["mroi_mae_full"].mean()),
        "mroi_mae_naive_mean": float(df["mroi_mae_naive"].mean()),
        "omni_inflation_full_mean": float(df["omni_inflation_full"].mean()),
        "omni_inflation_naive_mean": float(df["omni_inflation_naive"].mean()),
        "detail_bias_full_mean": float(df["detail_bias_full"].mean()),
        "detail_bias_naive_mean": float(df["detail_bias_naive"].mean()),
        "regret_full_pua_mean": float(df["regret_full_pua"].mean()),
        "regret_full_pua_se": float(df["regret_full_pua"].std(ddof=1) / np.sqrt(n_reps)),
        "regret_naive_pua_mean": float(df["regret_naive_pua"].mean()),
        "regret_naive_pua_se": float(df["regret_naive_pua"].std(ddof=1) / np.sqrt(n_reps)),
        "wilcoxon_p_rmse": p_rmse,
        "wilcoxon_p_mroi_mae": p_mroi,
        "wilcoxon_p_regret": p_reg,
        "wilcoxon_p_omni_inflation": p_inf,
    }
    (res_dir / "exp6_deep_dives_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_exp6_deep_dives(Path("/home/antigravity/Paper_03_Adaptive_MMM/results"), n_reps=60, n_workers=4)
    print(json.dumps(s, indent=2))
