"""Account-quarter specialty pharmaceutical Marketing Mix Modeling (MMM)
data-generating process (DGP) with non-stationary indication-expansion regime
shifts, concave Hill saturation, geometric adstock carryover, account-tier
heterogeneity, omnichannel synergy, and territory-level CRM call under-reporting.

All channel structures, spend scales, and unit economics are generalized synthetic
benchmarks calibrated to published pharmaceutical promotion literature; no
proprietary, client-level, or brand-specific data are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

CHANNEL_NAMES: List[str] = [
    "Field_Detailing",     # 0: HCP Personal
    "Peer_Education",      # 1: HCP Personal
    "EHR_Clinical",        # 2: HCP Digital
    "Endemic_Email",       # 3: HCP Digital
    "HCP_Paid_Search",     # 4: HCP Digital
    "Print_Journal",       # 5: HCP Digital
    "DTC_Paid_Search",     # 6: DTC Digital
    "DTC_Display_Social",  # 7: DTC Digital
]

CHANNEL_GROUPS: Dict[str, List[int]] = {
    "HCP_Personal": [0, 1],
    "HCP_Digital": [2, 3, 4, 5],
    "DTC_Digital": [6, 7],
}

GROUP_INDEX_OF_CHANNEL: np.ndarray = np.array([0, 0, 1, 1, 1, 1, 2, 2], dtype=int)


@dataclass
class MMMScenarioConfig:
    """Configuration for an account-quarter specialty pharmaceutical MMM panel."""

    n_accounts: int = 500
    n_territories: int = 25
    tier1_frac: float = 0.10
    t_hist: int = 8
    t_post: int = 4
    channel_corr: float = 0.55
    nb_dispersion: float = 4.0  # NB shape phi: Var(Y) = mu + mu^2 / phi
    unit_margin: float = 1200.0  # Net contribution margin per standardized unit ($)
    carryover_annual: float = 0.65
    discount_rate: float = 0.10

    # Baseline annual channel spend in $M (Total = $28.0M)
    base_spend_m: np.ndarray = field(
        default_factory=lambda: np.array(
            [16.0, 3.0, 0.8, 0.6, 1.6, 1.5, 1.5, 3.0], dtype=float
        )
    )
    # Quarterly adstock decay parameters delta_k
    adstock_decay: np.ndarray = field(
        default_factory=lambda: np.array(
            [0.45, 0.35, 0.25, 0.20, 0.25, 0.30, 0.30, 0.25], dtype=float
        )
    )
    # Hill half-saturation constants kappa_k (in normalized per-account quarterly exposure units)
    hill_kappa: np.ndarray = field(
        default_factory=lambda: np.array(
            [1.60, 1.10, 1.80, 1.60, 1.40, 0.35, 1.50, 0.40], dtype=float
        )
    )
    # Historical (Regime 0) true channel log-rate elasticities beta_0
    # Calibrated to published pharmaceutical promotion elasticity ranges (Kremer et al., 2008)
    beta_hist: np.ndarray = field(
        default_factory=lambda: np.array(
            [0.38, 0.14, 0.045, 0.035, 0.080, 0.085, 0.065, 0.105], dtype=float
        )
    )
    # Regime shift severity delta >= 0 and shift type ("heterogeneous", "uniform", "reversal")
    shift_severity: float = 1.0
    shift_type: str = "heterogeneous"

    # Key-account (Tier 1) interaction on Field_Detailing & omnichannel reach synergy
    gamma_tier1_detail: float = 0.22
    gamma_omni: float = 0.07

    # Territory CRM call under-reporting (Channel 0: Field_Detailing)
    underreport_territory_frac: float = 0.0  # fraction of territories under-reporting
    underreport_capture_rate: float = 0.50   # binomial thinning prob pi in under-reporting territories

    @property
    def ltf(self) -> float:
        """3-year discounted lifetime carryover multiplier."""
        r = self.discount_rate
        rho = self.carryover_annual
        return 1.0 + rho / (1.0 + r) + (rho ** 2) / ((1.0 + r) ** 2)

    @property
    def beta_post(self) -> np.ndarray:
        """True post-shift channel log-rate elasticities beta_1."""
        b0 = self.beta_hist.copy()
        d = self.shift_severity
        if d == 0.0:
            return b0
        if self.shift_type == "heterogeneous":
            # Realistic indication expansion: HCP Personal shifts minimally (+5%),
            # while HCP Digital & DTC Digital undergo major structural reorganization
            # (broadening into community practices & patient-initiated search).
            delta_vec = np.array([+0.020, +0.010, +0.115, +0.095, +0.090, -0.070, +0.115, -0.090])
            return np.clip(b0 + d * delta_vec, 0.005, None)
        elif self.shift_type == "uniform":
            # All three pillars experience substantial structural shifts
            delta_vec = np.array([+0.200, -0.080, +0.110, +0.090, +0.085, -0.070, +0.110, -0.090])
            return np.clip(b0 + d * delta_vec, 0.005, None)
        elif self.shift_type == "reversal":
            # Severe reversal across all pillars
            delta_vec = np.array([-0.160, +0.110, +0.125, +0.105, +0.095, -0.075, +0.125, -0.095])
            return np.clip(b0 + d * delta_vec, 0.005, None)
        raise ValueError(f"Unknown shift_type: {self.shift_type}")


def apply_adstock(x: np.ndarray, decay: np.ndarray) -> np.ndarray:
    """Apply geometric adstock transformation along time axis.

    Args:
        x: Array of shape (N, T, K) of raw quarterly exposures.
        decay: Array of shape (K,) of quarterly decay rates delta_k in [0, 1).
    Returns:
        Array of shape (N, T, K) of adstocked exposures.
    """
    n, t_len, k_len = x.shape
    a = np.zeros_like(x, dtype=float)
    a[:, 0, :] = x[:, 0, :]
    for t in range(1, t_len):
        a[:, t, :] = x[:, t, :] + decay[None, :] * a[:, t - 1, :]
    return a


def hill_saturation(a: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """Concave Michaelis-Menten / Hill (order 1) saturation transform: a / (a + kappa)."""
    return a / (a + kappa[None, None, :])


def hill_derivative(a: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """Analytical derivative d/da [a / (a + kappa)] = kappa / (a + kappa)^2."""
    denom = a + kappa[None, None, :]
    return kappa[None, None, :] / (denom ** 2)


def generate_panel_data(
    cfg: MMMScenarioConfig,
    seed: int = 42,
    empirical_log_baselines: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Generate a synthetic (or CMS-anchored semi-synthetic) account-quarter MMM panel.

    Uses an observable exogenous pre-launch category-volume covariate `market_volume_z`
    (drawn directly from public CMS 2024 oncology prescribing volumes in Experiment 4)
    plus residual unobserved account heterogeneity u_i, eliminating post-treatment proxy bias.
    """
    rng = np.random.default_rng(seed)
    n = cfg.n_accounts
    t_tot = cfg.t_hist + cfg.t_post
    k = len(CHANNEL_NAMES)

    # Account tiers & territory assignments
    n_tier1 = int(round(cfg.tier1_frac * n))
    tier1 = np.zeros(n, dtype=float)
    tier1[:n_tier1] = 1.0
    rng.shuffle(tier1)
    territories = np.arange(n) % cfg.n_territories
    rng.shuffle(territories)

    # Observable exogenous pre-launch category-volume covariate B_i + residual unobserved u_i
    if empirical_log_baselines is not None:
        sampled = rng.choice(empirical_log_baselines, size=n, replace=True)
        market_volume_z = (sampled - np.mean(sampled)) / max(float(np.std(sampled)), 1e-6)
        market_volume_z = np.clip(market_volume_z, -3.5, 3.5)
        u_unobs = rng.normal(0.0, 0.20, size=n)
        alpha_i = 2.05 + 0.55 * market_volume_z + 0.65 * tier1 + u_unobs
    else:
        market_volume_z = rng.normal(0.0, 1.0, size=n)
        u_unobs = rng.normal(0.0, 0.20, size=n)
        alpha_i = 2.05 + 0.50 * market_volume_z + 0.65 * tier1 + u_unobs

    # Time trend & mild quarterly seasonality + level jump at indication expansion
    t_idx = np.arange(t_tot, dtype=float)
    season = 0.06 * np.sin(2.0 * np.pi * t_idx / 4.0)
    post_ind = (t_idx >= cfg.t_hist).astype(float)
    tau_t = 0.045 * t_idx + season + 0.25 * post_ind * (1.0 if cfg.shift_severity > 0 else 0.0)

    # Correlated account-quarter promotional exposures X_{itk}
    # Construct equicorrelated Gaussian copula across channels + mild AR(1) temporal persistence
    rho = cfg.channel_corr
    cov = np.full((k, k), rho, dtype=float)
    np.fill_diagonal(cov, 1.0)
    chol = np.linalg.cholesky(cov)

    # Base exposure scale per channel (normalized so mean positive exposure ~ 1.0)
    z_raw = np.zeros((n, t_tot, k), dtype=float)
    eps = rng.normal(0.0, 1.0, size=(n, t_tot, k))
    for t in range(t_tot):
        innov = eps[:, t, :] @ chol.T
        if t == 0:
            z_raw[:, t, :] = innov
        else:
            z_raw[:, t, :] = 0.35 * z_raw[:, t - 1, :] + np.sqrt(1.0 - 0.35 ** 2) * innov

    # Tier-1 targeting intensity & realistic sparsity/zero-inflation across channels
    tier_mult = np.ones((n, 1, k), dtype=float)
    tier_mult[:, 0, 0] = np.where(tier1 == 1, 1.85, 0.90)  # Field detailing targets key accounts
    tier_mult[:, 0, 1] = np.where(tier1 == 1, 1.75, 0.90)  # Peer education targets key accounts
    tier_mult[:, 0, 2] = np.where(tier1 == 1, 1.25, 0.97)  # EHR slight tilt

    # Post-shift spend reallocation / expansion shock (reflecting real launch->expansion budget changes)
    post_spend_mult = np.ones((1, t_tot, k), dtype=float)
    if cfg.shift_severity > 0:
        # Digital & DTC channels expand in post-shift regime
        post_spend_mult[0, cfg.t_hist:, :] = np.array(
            [1.05, 1.10, 1.35, 1.30, 1.25, 0.90, 1.30, 1.15]
        )

    # Raw continuous exposures (strictly positive log-normal with realistic zero masking on non-reached accounts)
    x_true = np.exp(0.65 * z_raw - 0.21) * tier_mult * post_spend_mult

    # Sparsity mask (some accounts receive 0 touches in some quarters on each channel)
    zero_probs = np.array([0.10, 0.35, 0.30, 0.25, 0.25, 0.30, 0.25, 0.20])
    reach_mask = (rng.uniform(0.0, 1.0, size=(n, t_tot, k)) >= zero_probs[None, None, :]).astype(float)
    x_true = x_true * reach_mask

    # Normalize each channel in historical baseline so quarterly mean exposure = 1.0
    # That cleanly links unit exposure to annual spend: spend_per_unit_exposure = base_spend_m / (sum_{i,4qtr} x)
    hist_means = np.mean(x_true[:, :cfg.t_hist, :], axis=(0, 1))
    hist_means = np.maximum(hist_means, 1e-6)
    x_true = x_true / hist_means[None, None, :]

    # Compute true adstock & Hill-saturated features
    a_true = apply_adstock(x_true, cfg.adstock_decay)
    psi_true = hill_saturation(a_true, cfg.hill_kappa)

    # Omnichannel reach indicator: account reached by >= 5 distinct channels in quarter t
    n_channels_reached = np.sum(x_true > 0, axis=2)  # (N, T)
    omni_high = (n_channels_reached >= 5).astype(float)

    # Compute expected volume mu_{it} across historical (Regime 0) and post-shift (Regime 1)
    beta_t = np.zeros((t_tot, k), dtype=float)
    beta_t[:cfg.t_hist, :] = cfg.beta_hist[None, :]
    beta_t[cfg.t_hist:, :] = cfg.beta_post[None, :]

    eta = (
        alpha_i[:, None]
        + tau_t[None, :]
        + np.einsum("ntk,tk->nt", psi_true, beta_t)
        + cfg.gamma_tier1_detail * tier1[:, None] * psi_true[:, :, 0]
        + cfg.gamma_omni * omni_high
    )
    mu = np.exp(np.clip(eta, -10.0, 10.0))

    # Draw overdispersed Negative Binomial standardized volume counts Y_{it}
    # Parametrization: mean = mu, var = mu + mu^2 / phi
    phi = cfg.nb_dispersion
    gamma_rate = rng.gamma(shape=phi, scale=mu / phi)
    y = rng.poisson(gamma_rate).astype(float)

    # Territory-level CRM call under-reporting on Channel 0 (Field_Detailing)
    n_under = int(round(cfg.underreport_territory_frac * cfg.n_territories))
    territory_capture = np.ones(cfg.n_territories, dtype=float)
    if n_under > 0:
        under_ids = rng.choice(cfg.n_territories, size=n_under, replace=False)
        # Heterogeneous capture rates centered around cfg.underreport_capture_rate
        rates = np.clip(
            rng.normal(cfg.underreport_capture_rate, 0.08, size=n_under), 0.25, 0.85
        )
        territory_capture[under_ids] = rates

    account_capture = territory_capture[territories]  # (N,)
    x_obs = x_true.copy()
    if n_under > 0:
        # Simulate discrete CRM call logging via Binomial thinning of integer call equivalents
        # Suppose 1.0 normalized exposure unit = 12 field calls/quarter
        calls_per_unit = 12.0
        true_calls_int = np.maximum(0, np.round(x_true[:, :, 0] * calls_per_unit)).astype(int)
        obs_calls_int = rng.binomial(true_calls_int, account_capture[:, None])
        x_obs[:, :, 0] = obs_calls_int / calls_per_unit

    # Cost per exposure unit in $M so that total post-shift annual (4-quarter) baseline spend = cfg.base_spend_m
    # Use last 4 quarters (or available post quarters normalized to 4 quarters) to define baseline annual spend scale
    post_x_true = x_true[:, cfg.t_hist:, :]
    annualized_post_exposure = np.sum(post_x_true, axis=(0, 1)) * (4.0 / cfg.t_post)
    cost_per_unit_m = cfg.base_spend_m / np.maximum(annualized_post_exposure, 1e-6)

    return {
        "y": y,
        "mu_true": mu,
        "x_true": x_true,
        "x_obs": x_obs,
        "a_true": a_true,
        "psi_true": psi_true,
        "tier1": tier1,
        "territories": territories,
        "territory_capture": territory_capture,
        "account_capture": account_capture,
        "market_volume_z": market_volume_z,
        "alpha_i": alpha_i,
        "tau_t": tau_t,
        "omni_high": omni_high,
        "beta_hist": cfg.beta_hist.copy(),
        "beta_post": cfg.beta_post.copy(),
        "cost_per_unit_m": cost_per_unit_m,
        "t_hist": cfg.t_hist,
        "t_post": cfg.t_post,
    }
