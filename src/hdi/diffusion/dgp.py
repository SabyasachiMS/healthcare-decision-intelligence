"""
Paper 06 v2: Longitudinal Discrete-Time Clinician Adoption DGP.

Supports TWO distinct data-generating mechanisms (eliminating single-model bias):
  - 'logistic': Calibrated discrete-time logistic hazard with realistic cumulative
    adoption (~45-55% in High over 10 quarters), true AR(1) temporal persistence
    (rho = 0.55) on monthly outreach/prescribing streams, and diminishing-returns
    interaction across nested lookbacks.
  - 'nonlinear': Non-logistic piecewise-threshold + higher-order 3-way interaction
    mechanism (specialty x formulary access x peer adoption threshold + U-shaped
    tenure + nonlinear saturation) designed to test tree ensembles vs. linear hazard.

Also explicitly simulates realistic claims/outreach reporting incompleteness in
recent months (Exp 3B):
  - Month t-1 (lag=0): only `recent_completeness` (default 0.40) of true activity
    is reported on time, with random under-reporting plus systematic reporting lag.
  - Month t-2 (lag=1): 0.94 complete.
  - Month t-3+ (lag>=2): 1.00 complete.
  - Peer adoption rate is also properly lagged by `lag_months`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


STRATA_CONFIG = {
    "High": {"intercept": -4.20, "vol_scale": 2.4, "outreach_zero_prob": 0.45},
    "Medium": {"intercept": -4.75, "vol_scale": 1.3, "outreach_zero_prob": 0.72},
    "Low": {"intercept": -5.35, "vol_scale": 0.65, "outreach_zero_prob": 0.86},
}

FEATURE_COLS = [
    "edu_visits_l1m",
    "edu_visits_l3m",
    "edu_visits_l6m",
    "workshop_attend_l3m",
    "workshop_attend_l6m",
    "digital_updates_l3m",
    "cat_rx_l1m",
    "cat_rx_l3m",
    "cat_rx_l6m",
    "practice_tenure",
    "specialty_align",
    "academic_affil",
    "disease_prevalence",
    "peer_adoption_rate",
    "insured_share",
    "formulary_restrict_l3m",
    "tier_diff_l3m",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _generate_ar1_zero_inflated(
    rng: np.random.Generator,
    n: int,
    n_months: int,
    zero_prob: float,
    rho: float = 0.55,
    scale: float = 1.8,
    spike_prob: float = 0.015,
) -> np.ndarray:
    """Generate genuine AR(1) temporally persistent zero-inflated monthly counts."""
    out = np.zeros((n, n_months))
    latent = rng.normal(0.0, 1.0, size=n)
    # Threshold for zero-inflation on standard normal latent process
    from scipy.stats import norm
    z_thr = float(norm.ppf(zero_prob))
    innov_sd = np.sqrt(1.0 - rho**2)
    for m in range(n_months):
        if m > 0:
            latent = rho * latent + innov_sd * rng.normal(0.0, 1.0, size=n)
        active = (latent > z_thr).astype(float)
        mag = rng.gamma(shape=1.4, scale=scale, size=n) * (1.0 + 0.35 * np.maximum(latent - z_thr, 0.0))
        spikes = rng.binomial(1, spike_prob, size=n) * rng.uniform(25.0, 60.0, size=n)
        out[:, m] = active * mag + spikes
    return out


def generate_adoption_panel(
    n_clinicians_per_stratum: int = 800,
    n_quarters: int = 10,
    lag_months: int = 1,
    dgp_mode: str = "logistic",
    frailty_sd: float = 0.65,
    drift_slope: float = -0.06,
    simulate_incomplete_feed: bool = False,
    regime_shift_q8: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a discrete-time at-risk clinician-quarter adoption panel.

    Parameters
    ----------
    dgp_mode : {'logistic', 'nonlinear'}
        'logistic': calibrated smooth logistic hazard.
        'nonlinear': threshold + 3-way interaction + non-monotonic hazard.
    frailty_sd : float
        Standard deviation of unobserved clinician-level random effect.
    drift_slope : float
        Linear temporal hazard drift per quarter.
    simulate_incomplete_feed : bool
        If True, observed recent months suffer realistic claims/outreach
        reporting incompleteness (month m_start-1 is ~40% complete, m_start-2
        is ~94% complete, m_start-3+ is 100% complete).
    regime_shift_q8 : bool
        If True, introduces a post-Q7 payer-access / clinical-guideline regime
        shift (q >= 8) altering formulary, specialty, and academic effects so
        Experiment 2 can demonstrate genuine future-to-past temporal leakage.
    """
    if dgp_mode not in {"logistic", "nonlinear"}:
        raise ValueError(f"Unknown dgp_mode: {dgp_mode}")

    rng = np.random.default_rng(seed)
    rng_obs = np.random.default_rng(seed + 1_000_003)
    n_total = n_clinicians_per_stratum * 3
    warmup = 9
    n_months = warmup + 3 * n_quarters + 3

    strata = np.repeat(["High", "Medium", "Low"], n_clinicians_per_stratum)
    clinician_ids = np.arange(1, n_total + 1)

    practice_tenure = rng.uniform(1.0, 30.0, size=n_total)
    specialty_align = rng.binomial(1, 0.58, size=n_total).astype(float)
    academic_affil = rng.binomial(1, 0.24, size=n_total).astype(float)
    disease_prevalence = rng.beta(2.5, 5.0, size=n_total) * 100.0
    insured_share = np.clip(rng.normal(0.86, 0.07, size=n_total), 0.55, 0.99)
    frailty = rng.normal(0.0, frailty_sd, size=n_total) if frailty_sd > 0 else np.zeros(n_total)

    edu_m = np.zeros((n_total, n_months))
    work_m = np.zeros((n_total, n_months))
    dig_m = np.zeros((n_total, n_months))
    cat_rx_m = np.zeros((n_total, n_months))
    form_m = np.zeros((n_total, n_months))
    tier_m = np.zeros((n_total, n_months))

    for s_name, cfg in STRATA_CONFIG.items():
        mask = strata == s_name
        ns = int(mask.sum())
        p0 = cfg["outreach_zero_prob"]
        vscale = cfg["vol_scale"]

        # Genuine AR(1) temporally persistent streams
        edu_m[mask] = _generate_ar1_zero_inflated(rng, ns, n_months, zero_prob=p0, rho=0.55, scale=1.8, spike_prob=0.015)
        work_m[mask] = _generate_ar1_zero_inflated(rng, ns, n_months, zero_prob=0.82, rho=0.40, scale=1.1, spike_prob=0.0)
        dig_m[mask] = _generate_ar1_zero_inflated(rng, ns, n_months, zero_prob=0.78, rho=0.45, scale=1.6, spike_prob=0.0)

        base_rx = rng.lognormal(mean=np.log(6.0 * vscale), sigma=0.55, size=ns)
        rx_log = np.zeros((ns, n_months))
        e_prev = rng.normal(0.0, 0.25, size=ns)
        for m in range(n_months):
            e_prev = 0.60 * e_prev + np.sqrt(1.0 - 0.60**2) * rng.normal(0.0, 0.25, size=ns)
            rx_log[:, m] = np.log(base_rx) + e_prev
        cat_rx_m[mask] = np.exp(rx_log)

        base_form = rng.beta(2.0, 4.0, size=(ns, 1))
        base_tier = rng.normal(1.2, 0.6, size=(ns, 1))
        form_m[mask] = np.clip(base_form + rng.normal(0.0, 0.05, size=(ns, n_months)), 0.0, 1.0)
        tier_m[mask] = np.clip(base_tier + rng.normal(0.0, 0.15, size=(ns, n_months)), 0.0, 4.0)

    adopted = np.zeros(n_total, dtype=bool)
    clusters = rng.integers(0, 30, size=n_total)
    # Track peer adoption history by quarter so peer_rate can also be properly lagged
    peer_history = [np.zeros(n_total)]

    rows = []
    for q in range(1, n_quarters + 1):
        m_start = warmup + 3 * (q - 1)
        m_true = m_start - 1
        m_obs = m_start - 1 - lag_months

        # True current peer rate (end of q-1)
        peer_true = np.zeros(n_total)
        for c in range(30):
            cm = clusters == c
            peer_true[cm] = adopted[cm].mean()
        peer_history.append(peer_true.copy())

        # Observed peer rate lagged when lag_months >= 2 (or partially reported at lag=0)
        if lag_months >= 2 and len(peer_history) >= 2:
            peer_obs = peer_history[-2].copy()
        else:
            peer_obs = peer_true.copy()

        # Construct observed monthly matrices using isolated rng_obs so latent
        # clinician risk sets and adoption outcomes never depend on lag_months.
        edu_obs_mat = edu_m
        rx_obs_mat = cat_rx_m
        if simulate_incomplete_feed:
            # Month m_start-1 (0-month gap) is ~40% complete (random under-reporting + missingness)
            # Month m_start-2 (1-month gap) is ~94% complete
            edu_obs_mat = edu_m.copy()
            rx_obs_mat = cat_rx_m.copy()
            comp_m1 = rng_obs.beta(2.0, 3.0, size=n_total)  # mean 0.40
            comp_m2 = rng_obs.beta(18.0, 1.2, size=n_total)  # mean 0.94
            comp_peer = rng_obs.beta(3.0, 4.0, size=n_total)  # mean 0.43
            edu_obs_mat[:, m_start - 1] *= comp_m1
            rx_obs_mat[:, m_start - 1] *= comp_m1
            edu_obs_mat[:, m_start - 2] *= comp_m2
            rx_obs_mat[:, m_start - 2] *= comp_m2
            if lag_months == 0:
                peer_obs = peer_true * comp_peer

        # True unlagged causal predictors
        t_edu_1 = edu_m[:, m_true]
        t_edu_3 = edu_m[:, m_true - 2 : m_true + 1].mean(axis=1)
        t_edu_6 = edu_m[:, m_true - 5 : m_true + 1].mean(axis=1)
        t_work_3 = work_m[:, m_true - 2 : m_true + 1].mean(axis=1)
        t_dig_3 = dig_m[:, m_true - 2 : m_true + 1].mean(axis=1)
        t_rx_1 = np.log1p(cat_rx_m[:, m_true])
        t_rx_3 = np.log1p(cat_rx_m[:, m_true - 2 : m_true + 1].mean(axis=1))
        t_rx_6 = np.log1p(cat_rx_m[:, m_true - 5 : m_true + 1].mean(axis=1))
        t_form_3 = form_m[:, m_true - 2 : m_true + 1].mean(axis=1)
        t_tier_3 = tier_m[:, m_true - 2 : m_true + 1].mean(axis=1)

        # Observed lagged predictors
        o_edu_1 = edu_obs_mat[:, m_obs]
        o_edu_3 = edu_obs_mat[:, m_obs - 2 : m_obs + 1].mean(axis=1)
        o_edu_6 = edu_obs_mat[:, m_obs - 5 : m_obs + 1].mean(axis=1)
        o_work_3 = work_m[:, m_obs - 2 : m_obs + 1].mean(axis=1)
        o_work_6 = work_m[:, m_obs - 5 : m_obs + 1].mean(axis=1)
        o_dig_3 = dig_m[:, m_obs - 2 : m_obs + 1].mean(axis=1)
        o_rx_1 = rx_obs_mat[:, m_obs]
        o_rx_3 = rx_obs_mat[:, m_obs - 2 : m_obs + 1].mean(axis=1)
        o_rx_6 = rx_obs_mat[:, m_obs - 5 : m_obs + 1].mean(axis=1)
        o_form_3 = form_m[:, m_obs - 2 : m_obs + 1].mean(axis=1)
        o_tier_3 = tier_m[:, m_obs - 2 : m_obs + 1].mean(axis=1)

        s_int = np.array([STRATA_CONFIG[s]["intercept"] for s in strata])
        time_effect = 0.25 * np.sin((q - 1) * np.pi / 6.0) + drift_slope * (q - 1)

        le1 = np.log1p(np.minimum(t_edu_1, 15.0))
        le3 = np.log1p(np.minimum(t_edu_3, 15.0))
        le6 = np.log1p(np.minimum(t_edu_6, 15.0))

        if dgp_mode == "logistic":
            eta = (
                s_int
                + time_effect
                + 0.32 * le1
                + 0.40 * le3
                + 0.14 * le6
                - 0.16 * le1 * le3
                + 0.38 * np.log1p(t_work_3)
                + 0.14 * np.log1p(t_dig_3)
                + 0.50 * t_rx_3
                + 0.18 * (t_rx_1 - t_rx_6)
                + 0.65 * specialty_align
                + 0.48 * academic_affil
                - 0.015 * (practice_tenure - 15.0)
                + 0.012 * (disease_prevalence - 33.0)
                + 1.30 * peer_true
                + 0.85 * (insured_share - 0.86)
                - 1.35 * t_form_3
                - 0.32 * t_tier_3
                + frailty
            )
            if regime_shift_q8 and q >= 8:
                # Post-Q7 payer-access / guideline-expansion regime shift:
                # previously formulary-restricted community clinicians gain access
                eta = (
                    eta
                    + 2.80 * t_form_3
                    - 1.50 * specialty_align
                    - 1.20 * academic_affil
                    + 0.06 * (practice_tenure - 15.0)
                )
            prob = _sigmoid(eta)
        else:
            # Non-logistic piecewise-threshold & 3-way interaction mechanism
            access_open = (t_form_3 < 0.35).astype(float)
            high_vol = (t_rx_3 > np.median(t_rx_3)).astype(float)
            mid_tenure = ((practice_tenure >= 6.0) & (practice_tenure <= 20.0)).astype(float)
            peer_thresh = (peer_true > 0.12).astype(float)
            # Strong 3-way synergy + non-monotonic tenure + piecewise formulary cliff
            eta = (
                s_int
                + 0.25
                + time_effect
                + 1.25 * (specialty_align * access_open * high_vol)
                + 0.85 * (academic_affil * peer_thresh)
                + 0.65 * mid_tenure
                + 0.55 * ((le3 > 0.6) & (t_form_3 < 0.45)).astype(float)
                + 0.45 * np.tanh(le1 + 0.5 * np.log1p(t_work_3))
                - 1.40 * np.maximum(t_form_3 - 0.30, 0.0) ** 1.5
                - 0.40 * (t_tier_3 > 1.5).astype(float) * (1.0 - academic_affil)
                + 0.015 * np.maximum(disease_prevalence - 35.0, 0.0)
                + frailty
            )
            # Complementary log-log link (non-logistic discrete survival link!)
            prob = 1.0 - np.exp(-np.exp(np.clip(eta, -10.0, 2.5)))

        at_risk = ~adopted
        y_q = np.zeros(n_total, dtype=int)
        y_q[at_risk] = rng.binomial(1, prob[at_risk])

        idx = np.where(at_risk)[0]
        rows.append(
            pd.DataFrame(
                {
                    "clinician_id": clinician_ids[idx],
                    "stratum": strata[idx],
                    "quarter": q,
                    "edu_visits_l1m": o_edu_1[idx],
                    "edu_visits_l3m": o_edu_3[idx],
                    "edu_visits_l6m": o_edu_6[idx],
                    "workshop_attend_l3m": o_work_3[idx],
                    "workshop_attend_l6m": o_work_6[idx],
                    "digital_updates_l3m": o_dig_3[idx],
                    "cat_rx_l1m": o_rx_1[idx],
                    "cat_rx_l3m": o_rx_3[idx],
                    "cat_rx_l6m": o_rx_6[idx],
                    "practice_tenure": practice_tenure[idx],
                    "specialty_align": specialty_align[idx],
                    "academic_affil": academic_affil[idx],
                    "disease_prevalence": disease_prevalence[idx],
                    "peer_adoption_rate": peer_obs[idx],
                    "insured_share": insured_share[idx],
                    "formulary_restrict_l3m": o_form_3[idx],
                    "tier_diff_l3m": o_tier_3[idx],
                    "true_prob": prob[idx],
                    "adopted": y_q[idx],
                }
            )
        )
        adopted[idx[y_q[idx] == 1]] = True

    return pd.concat(rows, ignore_index=True)
