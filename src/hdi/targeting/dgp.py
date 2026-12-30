"""Upgraded Multi-Analog Cold-Start Synthetic Oncology Ecosystem Generator (v2).

Extends v1 to directly test every methodological stressor raised in external peer review:
  1. Genuine sign-reversed negative transfer under severe analog mismatch (s = 2.0), ensuring
     equal-weight multi-analog averaging degrades sharply when discordant analogs enter the pool.
  2. False-positive promotional proxy error eps = P(Z=1 | W=0, X) in {0%, 2%, 5%}.
  3. Unobserved physician-level confounding U_i with odds-ratio sensitivity Gamma in [1.0, 2.0].
  4. Intensive-margin promotional depth lift tau_D >= 0, enabling exact total EIV decomposition:
       Delta E[Y * D | x] = tau_Y(x) * mu_D(0, x) + mu_Y(1, x) * tau_D(x).
  5. Complete mathematical transparency of the DGP with deterministic seeding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class ColdStartV2Config:
    name: str = "Realistic_Baseline"
    n_hcp_per_analog: int = 1800
    n_hcp_target: int = 2000
    uplift_geometry: str = "non_monotonic"  # "non_monotonic" | "monotonic_control"
    amc_reporting_rho: float = 0.08
    comm_reporting_rho: float = 0.32
    rho_audit_bias: float = 0.0
    false_positive_eps: float = 0.0         # P(Z=1 | W=0, X)
    unobserved_confound_gamma: float = 1.0  # Rosenbaum/Tan Gamma >= 1.0
    intensive_depth_lift: float = 0.0       # Log-depth promotional lift beta_D_W >= 0
    analog_mismatch_level: float = 1.0      # 0.0=homogeneous, 1.0=realistic, 2.0=sign-reversed neg-transfer
    covariate_shift_strength: float = 0.65
    budget_frac: float = 0.10
    call_cost_rx_equiv: float = 0.35
    seed: int = 42


def _sample_prescribers(
    rng: np.random.Generator,
    n: int,
    shift_vec: np.ndarray,
    cms_log_vol: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate p=10 realistic oncology prescriber features (0..9)."""
    if cms_log_vol is not None and len(cms_log_vol) > 100:
        raw_vol = rng.choice(cms_log_vol, size=n, replace=True)
        log_vol = (raw_vol - np.mean(raw_vol)) / (np.std(raw_vol) + 1e-8) + shift_vec[0]
    else:
        log_vol = rng.normal(shift_vec[0], 1.0, size=n)

    p_amc = float(np.clip(0.24 + 0.08 * shift_vec[1], 0.08, 0.55))
    is_amc = rng.binomial(1, p_amc, size=n).astype(float)
    is_idn = np.where(is_amc == 1, 0.0, rng.binomial(1, float(np.clip(0.42 + 0.06 * shift_vec[2], 0.15, 0.75)), size=n).astype(float))
    trial_inv = rng.binomial(1, np.where(is_amc == 1, 0.55, 0.10), size=n).astype(float)
    peer_cent = np.clip(0.55 * is_amc + 0.35 * log_vol + rng.normal(shift_vec[3], 0.75, size=n), -2.5, 3.5)
    prior_class = np.clip(0.45 * log_vol + 0.30 * is_amc + rng.normal(shift_vec[4], 0.85, size=n), -2.5, 3.5)
    incumbent_loy = _sigmoid(rng.normal(0.0 + 0.25 * shift_vec[5], 1.15, size=n))
    elig_1l = np.clip(0.65 * log_vol + rng.normal(0.2 + shift_vec[6], 0.80, size=n), -2.5, 3.5)
    elig_2l = np.clip(0.55 * log_vol + 0.25 * is_amc + rng.normal(0.1 + shift_vec[7], 0.80, size=n), -2.5, 3.5)
    risk_idx = np.clip(0.30 * is_amc + rng.normal(0.0 + shift_vec[8], 0.90, size=n), -2.5, 3.5)

    return np.column_stack([
        log_vol, is_amc, is_idn, trial_inv, peer_cent,
        prior_class, incumbent_loy, elig_1l, elig_2l, risk_idx,
    ])


def _simulate_launch_domain(
    rng: np.random.Generator,
    X: np.ndarray,
    base_intercept: float,
    uplift_scale: float,
    depth_intercept: float,
    cfg: ColdStartV2Config,
    is_discordant_analog: bool = False,
) -> Dict:
    """Simulate a single launch domain with optional confounding, false-positive proxy, depth lift, and negative transfer."""
    n = len(X)
    log_vol, is_amc, is_idn, trial_inv, peer_cent = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
    prior_class, inc_loy, elig_1l, elig_2l, risk_idx = X[:, 5], X[:, 6], X[:, 7], X[:, 8], X[:, 9]

    # Unobserved physician confounder U_i ~ N(0, 1) (active when Gamma > 1.0)
    U = rng.normal(0.0, 1.0, size=n)
    gamma_log = float(np.log(max(cfg.unobserved_confound_gamma, 1.0)))

    # 1. Baseline organic adoption propensity mu0(x, u)
    logit_mu0 = (
        base_intercept
        + 0.72 * log_vol
        + 1.35 * is_amc
        + 0.65 * trial_inv
        + 0.35 * peer_cent
        + 0.50 * prior_class
        - 0.70 * inc_loy
        + 0.30 * elig_1l
        + 0.20 * elig_2l
        + 0.15 * risk_idx
        + 0.55 * gamma_log * U
    )
    mu0_u = _sigmoid(logit_mu0)

    # 2. True promotional adoption uplift tau_Y(x)
    if cfg.uplift_geometry == "non_monotonic":
        comm_pers = (1.0 - is_amc) * (1.0 - 0.85 * (inc_loy > 0.72).astype(float))
        raw_lift = (
            0.03
            + 0.34 * comm_pers * _sigmoid(1.20 * log_vol + 0.55 * is_idn + 0.55 * elig_1l - 0.10)
            + 0.08 * is_amc * (1.0 - trial_inv) * (1.0 - mu0_u)
            - 0.02 * (inc_loy > 0.82).astype(float)
        )
        if is_discordant_analog:
            # Genuine sign-reversed negative-transfer analog (AMC/loyalist-skewed niche therapy)
            raw_lift = (
                0.02
                + 0.28 * is_amc * _sigmoid(0.9 * peer_cent + 0.6 * trial_inv)
                + 0.16 * (inc_loy > 0.72).astype(float)
                + 0.02 * (1.0 - is_amc)
            )
    else:
        raw_lift = 0.04 + 0.30 * _sigmoid(0.85 * log_vol + 0.50 * is_amc + 0.45 * elig_1l)

    tau_y = np.clip(uplift_scale * raw_lift * (1.0 - 0.85 * mu0_u), 0.0, 0.65)
    mu1_u = np.clip(mu0_u + tau_y, 0.001, 0.999)

    # 3. True field-force promotion assignment W_i ~ Bernoulli(e(x, u))
    logit_e = (
        -0.30
        + 0.80 * log_vol
        + 0.35 * is_amc
        + 0.45 * is_idn
        + 0.30 * elig_1l
        + 0.25 * prior_class
        + 0.55 * gamma_log * U
    )
    e_true = np.clip(_sigmoid(logit_e), 0.06, 0.88)
    W_true = rng.binomial(1, e_true, size=n).astype(int)

    # 4. Sparse MNAR Open Payments proxy Z_i = W_i * R_i + (1 - W_i) * F_i
    rho_true = np.where(is_amc == 1, cfg.amc_reporting_rho, cfg.comm_reporting_rho)
    R_obs = rng.binomial(1, np.clip(rho_true, 0.01, 0.99), size=n)
    if cfg.false_positive_eps > 0.0:
        F_fp = rng.binomial(1, np.clip(cfg.false_positive_eps, 0.0, 0.25), size=n)
        Z_obs = np.where(W_true == 1, R_obs, F_fp).astype(int)
    else:
        Z_obs = (W_true * R_obs).astype(int)

    # 5. Realized binary adoption Y_obs
    p_y_obs = np.where(W_true == 1, mu1_u, mu0_u)
    Y_obs = rng.binomial(1, p_y_obs, size=n).astype(int)

    # 6. Conditional penetration depth D_0(x), D_1(x) (allowing optional intensive-margin lift tau_D!)
    log_d0 = (
        depth_intercept
        + 0.45 * log_vol
        + 0.30 * elig_1l
        + 0.25 * elig_2l
        + 0.15 * is_idn
        + 0.10 * is_amc
    )
    log_d1 = log_d0 + cfg.intensive_depth_lift * (1.0 - 0.5 * is_amc)
    sigma_d = 0.35
    mu_d0 = np.exp(log_d0 + 0.5 * sigma_d ** 2)
    mu_d1 = np.exp(log_d1 + 0.5 * sigma_d ** 2)
    tau_d = mu_d1 - mu_d0

    # Exact total EIV decomposition: E[Y(1)D(1) - Y(0)D(0) | x] = tau_Y * mu_D(0) + mu_Y(1) * tau_D
    eiv_true = tau_y * mu_d0 + mu1_u * tau_d

    D_lat = np.exp(np.where(W_true == 1, log_d1, log_d0) + rng.normal(0.0, sigma_d, size=n))
    D_obs = np.where(Y_obs == 1, np.clip(D_lat, 0.5, 250.0), 0.0)

    return {
        "X": X,
        "W_true": W_true,
        "Z_obs": Z_obs,
        "Y_obs": Y_obs,
        "D_obs": D_obs,
        "mu0_true": mu0_u,
        "mu1_true": mu1_u,
        "tau_true": tau_y,
        "tau_d_true": tau_d,
        "depth_true": mu_d0,
        "eiv_true": eiv_true,
        "e_true": e_true,
        "rho_true": rho_true,
    }


def generate_coldstart_ecosystem_v2(
    cfg: ColdStartV2Config,
    cms_empirical_log_vol: Optional[np.ndarray] = None,
) -> Dict:
    """Generate K=4 historical analogs + 1 unseen cold-start target launch under v2 DGP."""
    rng = np.random.default_rng(cfg.seed)
    s = cfg.analog_mismatch_level
    cs = cfg.covariate_shift_strength

    # Target clinical/market attribute vector m*
    m_target = np.array([1.0, 1.0, 0.8, 0.5])

    # 4 historical launch analogs with increasing clinical & behavioral distance
    analog_specs = [
        ("A1_Close_Combo", np.array([1.0, 0.9, 0.8, 0.5]), -1.05, 1.00, 1.40, np.zeros(9), False),
        ("A2_SameTumor_Mono", np.array([1.0, 0.3, 0.7, 0.6]), -1.25, max(0.55, 0.85 - 0.10 * s), 1.32, np.array([-0.15, 0.1, 0.0, 0.0, 0.1, 0.0, -0.1, 0.0, 0.0]), False),
        ("A3_CrossTumor_Modality", np.array([0.2, 0.8, 0.4, 0.5]), -1.35, max(0.35, 0.80 - 0.20 * s), 1.44, np.array([0.15, 0.25, -0.1, 0.1, -0.1, 0.1, 0.1, 0.1, 0.0]), s >= 1.8),
        ("A4_Niche_Distractor", np.array([0.0, 0.0, 0.1, 1.0]), -1.65, max(0.25, 0.75 - 0.25 * s), 1.42, np.array([-0.35, 0.45, -0.2, 0.2, -0.2, 0.3, -0.2, -0.1, 0.1]), s >= 1.5),
    ]

    analogs: List[Dict] = []
    for name, m_a, b_int, u_sc, d_int, sh, is_disc in analog_specs:
        X_a = _sample_prescribers(rng, cfg.n_hcp_per_analog, sh, cms_empirical_log_vol)
        dom = _simulate_launch_domain(rng, X_a, b_int, u_sc, d_int, cfg, is_discordant_analog=is_disc)
        dom["name"] = name
        dom["market_attrs"] = m_a
        analogs.append(dom)

    # Target launch with explicit covariate shift (e.g., broader community & 1L expansion)
    shift_t = cs * np.array([0.35, -0.35, 0.35, -0.15, 0.10, -0.15, 0.35, 0.15, 0.10])
    X_t = _sample_prescribers(rng, cfg.n_hcp_target, shift_t, cms_empirical_log_vol)
    target = _simulate_launch_domain(rng, X_t, -0.95, 1.05, 1.55, cfg, is_discordant_analog=False)
    target["name"] = "Target_ColdStart_Launch"
    target["market_attrs"] = m_target

    return {"config": cfg, "analogs": analogs, "target": target}
