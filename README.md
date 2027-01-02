# Healthcare Decision Intelligence (`hdi`)

[![CI](https://github.com/SabyasachiMS/healthcare-decision-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/SabyasachiMS/healthcare-decision-intelligence/actions/workflows/ci.yml)
[![Live Interactive Tool](https://img.shields.io/badge/Live%20Web%20Tool-Oncology%20Benchmark%20Explorer-0F766E.svg)](https://sabyasachims.github.io/healthcare-decision-intelligence/)
[![v0.7.0 Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25849325.svg)](https://doi.org/10.5281/zenodo.25849325)
[![Diffusion White Paper DOI](https://img.shields.io/badge/Diffusion%20White%20Paper-10.5281%2Fzenodo.25849333-8E44AD.svg)](https://doi.org/10.5281/zenodo.25849333)
[![Ranking White Paper DOI](https://img.shields.io/badge/Ranking%20White%20Paper-10.5281%2Fzenodo.25803269-5B2C6F.svg)](https://doi.org/10.5281/zenodo.25803269)
[![Adoption White Paper DOI](https://img.shields.io/badge/Adoption%20White%20Paper-10.5281%2Fzenodo.25780251-1F4E79.svg)](https://doi.org/10.5281/zenodo.25780251)
[![Surveillance White Paper DOI](https://img.shields.io/badge/Surveillance%20White%20Paper-10.5281%2Fzenodo.25776035-0E6251.svg)](https://doi.org/10.5281/zenodo.25776035)
[![Targeting White Paper DOI](https://img.shields.io/badge/Targeting%20White%20Paper-10.5281%2Fzenodo.25735435-1B4F72.svg)](https://doi.org/10.5281/zenodo.25735435)
[![MMM White Paper v2.0 DOI](https://img.shields.io/badge/MMM%20White%20Paper%20v2.0-10.5281%2Fzenodo.25778390-006D5B.svg)](https://doi.org/10.5281/zenodo.25778390)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--8971--8469-A6CE39.svg)](https://orcid.org/0009-0005-8971-8469)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SabyasachiMS/healthcare-decision-intelligence/blob/main/notebooks/01_adaptive_mmm_quickstart.ipynb)

**Healthcare Decision Intelligence (`hdi`)** is an open-source, modular Python analytical framework for high-stakes statistical modeling, uncertainty-aware resource allocation, cold-start prescriber targeting, partial-identification bounds, and measurement-error calibration in healthcare and specialty pharmaceutical commercial analytics.

**[Explore the Live Oncology Early-Adopter Benchmark →](https://sabyasachims.github.io/healthcare-decision-intelligence/)**

```bash
git clone https://github.com/SabyasachiMS/healthcare-decision-intelligence
cd healthcare-decision-intelligence && pip install -e ".[dev]"
python -c "import hdi; print(hdi.__file__)"
```


All datasets, benchmarks, and simulations in this repository use **generalized synthetic promotional ecosystems** and **publicly available, pseudonymized U.S. federal CMS Medicare Part D and Open Payments files**. Zero proprietary, client-level, employer-confidential, or patient-level (PHI) data are included, and no unpublished manuscripts or preprints are hosted in this repository.

---

## Framework Architecture & Roadmap

| Module | Package Path | Methodological Focus | Status |
| :--- | :--- | :--- | :--- |
| **Module 01: Adaptive Bayesian MMM & PUA-Opt** | `hdi.mmm` | Account–quarter Negative Binomial MMM, rank-aware short-horizon nuisance design, consistent ridge-tempered Empirical-Bayes Power Priors (`EB-PP-MMM` / `CA-PP-MMM`), exposure-isolated Posterior Uncertainty-Aware budget optimization (`PUA-Opt`) with bound-constrained KKT verification, fair `Ridge-GLM+PUA` & `Status-Quo` decision benchmarks, hypothetical interaction recovery, and Partial Audit Regression Calibration (`Audit-RC`). | **Updated (`v0.4.0`)** |
| **Module 02: Cold-Start Oncology Targeting & Partial-ID Bounds** | `hdi.targeting` | Similarity-weighted multi-analog transfer with prior-odds recalibration & adaptive fallback, Theorem 1 MNAR promotional-proxy attenuation, Theorem 2 binary-outcome-feasible sharp partial-identification bounds with strict empty-set diagnostics, zero-division MNAR hybrid uplift (`ExactMNARHybridUpliftV2`), and exact Jin & Candès (2026, Eq. 6) weighted conformal selection (`jin_candes_2026_wcs`). | **Released (`v0.2.0`)** |
| **Module 03: Suppressed Geographic Surveillance & Sharp Disclosure Bounds** | `hdi.surveillance` | Exact discrete identified sets & closed-form sharp disclosure bounds under joint $(S_s, M_s)$ conservation and cap $U = 10$ (assumption-minimal Frame C + unknown-RUCA propagation + conditional Frames A/B), Left-Censored NB/ZINB GLMs with exact gradients, saddlepoint-tilted capped raking & exact binary-tree 2D-FFT bivariate generating-function posterior (2D-DP), Bayesian Local-FDR screening, and unified master primary-and-complementary cross-file suppression. | **Released (`v0.3.0`)** |
| **Module 04: Oncology Early-Adopter Benchmark Suite** | `hdi.adoption` | Reproducible 34-launch empirical benchmark (Medicare Part D 2013–2024, Open Payments 2014–2022, FDA CDER 2015–2023) comparing simple same-cancer prescribing counts (`35.0%` top-5% capture across 29 unselected Stage 2 launches, ~7× chance, winning 24/29 launches) against a three-dimension EAP composite score (`22.2%`), total volume (`13.7%`), and historically trained ridge-logistic regression (`31.8%`), with two-way physician+launch cluster bootstrap inference. | **Released (`v0.5.0`)** |
| **Module 05: Robust Physician Ranking Under Differential Data Capture** | `hdi.ranking` | Pooled gamma–Poisson empirical-Bayes shrinkage (MoM & MLE), nonparametric EM discrete-prior ranking, and minimax-regret partial capture-gap correction (`85%` synthetic / `80%` Medicare-shaped focal fractions) protecting top-k provider rankings against biased audit overstatement. | **Released (`v0.6.0`)** |
| **Module 06: Longitudinal Clinician-Adoption Forecasting & Temporal Validation** | `hdi.diffusion` | Discrete-time longitudinal clinician-adoption simulation with isolated outcome vs. reporting-lag RNG streams, dual DGPs (logistic hazard & nonlinear threshold/interaction), 3-regime prevalence-drift vs. genuine look-ahead leakage diagnostics (`30` seeds, including rising-prevalence sign flip and post-Q7 policy/concept-shift leakage), zero-aware positive-support IQR preprocessing, cosine lookalike scoring, PDP vs. ALE contrast auditing, per-quarter capacity-constrained decision curves, and SymPy verification certificates. | **Released (`v0.7.0`)** |

---

## Installation

Install directly from GitHub or locally in editable mode:

```bash
git clone https://github.com/SabyasachiMS/healthcare-decision-intelligence.git
cd healthcare-decision-intelligence
pip install -e ".[dev]"
pytest -v
```

---

## Module 06 Quickstart (`hdi.diffusion` — `v0.7.0`)

```python
from hdi.diffusion import (
    FEATURE_COLS,
    CosineLookalikeScorer,
    ZeroAwarePreprocessor,
    generate_adoption_panel,
    run_all_verifications,
)

# 1. Generate longitudinal clinician-adoption panel with isolated reporting-lag RNG
panel = generate_adoption_panel(
    n_clinicians_per_stratum=400,
    n_quarters=10,
    lag_months=1,
    dgp_mode="nonlinear",
    simulate_incomplete_feed=True,
    seed=42,
)
high = panel[panel["stratum"] == "High"]
X_tr = high[high["quarter"] <= 7][FEATURE_COLS].to_numpy()
y_tr = high[high["quarter"] <= 7]["adopted"].to_numpy()
X_te = high[high["quarter"] >= 8][FEATURE_COLS].to_numpy()

# 2. Zero-aware positive-support IQR winsorization + scale-invariant cosine lookalike scoring
prep = ZeroAwarePreprocessor(outlier_mode="positive_iqr", iqr_k=5.0, scaler="zscore").fit(X_tr)
scorer = CosineLookalikeScorer(mode="mean").fit(prep.transform(X_tr), y_tr)
scores = scorer.decision_function(prep.transform(X_te))
print(f"Scored {len(scores)} clinician-quarters | mean cosine score={scores.mean():.4f}")

# 3. Verify all 4 algebraic propositions symbolically via SymPy
certs = run_all_verifications()
print("SymPy propositions verified:", sum(p["verified"] for p in certs["propositions"]), "/ 4")
```

### Visual Overview (`hdi.diffusion` — `v0.7.0`)

![Prevalence Drift vs Genuine Look-Ahead Leakage Across 3 Regimes](docs/figures/diffusion/fig2_prevalence_vs_leakage.png)

---

## Module 03 Quickstart (`hdi.surveillance` — `v0.3.0`)

```python
import numpy as np
from hdi.surveillance import (
    capped_raking_baseline,
    compute_censored_pmf_matrix,
    compute_sharp_disclosure_bounds,
    exact_2d_dp_constrained_posterior,
)

# 1. Closed-form sharp disclosure bounds (Proposition 2) under joint (S_s, M_s) conservation & cap U = 10
bounds = compute_sharp_disclosure_bounds(S_s=38, M_s=4, n_R=2, n_U=5, U=10)
print(f"Feasible={bounds['feasible']} | Sharp hidden rural claims: [{bounds['S_R_min']}, {bounds['S_R_max']}]")

# 2. Saddlepoint-tilted Capped Raking vs. Exact 2D-DP conditional posterior
mu = np.array([3.5, 4.2, 2.8, 5.1, 4.8, 3.9, 4.4])
is_rural = np.array([True, True, False, False, False, False, False])
W = compute_censored_pmf_matrix(mu, r=0.5, U=10)
rk = capped_raking_baseline(W, is_rural, M_s=4, S_s=22, U=10)
dp = exact_2d_dp_constrained_posterior(W, is_rural, M_s=4, S_s=22, U=10)
print(f"Capped Raking E[S_R]={rk['mean_S_R']:.2f} | Exact 2D-DP E[S_R|E_s]={dp['mean_S_R']:.2f} (95% CI: {dp['ci95_S_R']})")
```

### Visual Overview (`hdi.surveillance` — `v0.3.0`)

![Sharp Disclosure Bounds vs LC-NB and LC-ZINB 2024](docs/figures/surveillance/fig3_sharp_bounds_and_2ddp_2024.png)

---

## Module 02 Quickstart (`hdi.targeting` — `v0.2.0`)

```python
import numpy as np
from hdi.targeting import (
    ColdStartV2Config,
    ExactMNARHybridUpliftV2,
    compute_mnar_partial_id_bounds,
    generate_coldstart_ecosystem_v2,
    jin_candes_2026_wcs,
)

# 1. Compute binary-outcome-feasible sharp partial-identification bounds (Theorem 2)
bounds = compute_mnar_partial_id_bounds(
    tau_proxy=np.array([0.0344]),
    pz_hat=np.array([0.1825]),
    rho_low=np.array([0.20]),
    rho_high=np.array([0.40]),
    eps_max=0.005,
    e_max=1.0,
    kappa_min=0.0,
    p1_hat=np.array([0.0467]),
    p0_hat=np.array([0.0123]),
)
print("Prior inconsistent (strict identified set empty):", bool(bounds["prior_inconsistent"][0]))
print("Strict sharp bounds [tau_L, tau_U]:", bounds["tau_L"][0], bounds["tau_U"][0])
print("Separate relaxed sensitivity bounds:", bounds["tau_L_relaxed"][0], bounds["tau_U_relaxed"][0])

# 2. Fit zero-division MNAR Hybrid Uplift Learner on a simulated cold-start oncology ecosystem
cfg = ColdStartV2Config(n_hcp_per_analog=400, n_hcp_target=500, seed=42)
eco = generate_coldstart_ecosystem_v2(cfg)
learner = ExactMNARHybridUpliftV2(use_mnar_correction=True, seed=42).fit(
    eco["analogs"], analog_weights=np.array([0.4, 0.3, 0.2, 0.1]), rho_amc=0.08, rho_comm=0.32
)
tau_hat = learner.predict_tau(eco["target"]["X"], eco["target"]["is_amc"])
print(f"LOAO-tuned blend alpha={learner.blend_alpha:.2f} | mean predicted uplift={tau_hat.mean():.4f}")

# 3. Exact Jin & Candes (2026, Biometrika, Eq. 6) Weighted Conformal Selection
rng = np.random.default_rng(7)
x_cal, x_test = rng.normal(0.0, 1.0, (200, 1)), rng.normal(0.5, 1.0, (80, 1))
y_cal = 0.7 * x_cal[:, 0] + rng.normal(0.0, 0.5, 200)
sel = jin_candes_2026_wcs(
    X_cal=x_cal, eiv_hat_cal=x_cal[:, 0], eiv_eval_cal=y_cal,
    X_test=x_test, eiv_hat_test=x_test[:, 0], c0=0.4, q_fdr=0.20, k_cap=25,
)
print(f"Selected {len(sel['selected_idx'])} capacity-capped targets (uncapped={len(sel['uncapped_idx'])})")
```

### Visual Overview (`hdi.targeting` — `v0.2.0`)

![Real CMS Ranking vs Calibration & Open Payments Partial-ID Bounds](docs/figures/targeting/fig6_exp5_v2_real_cms_and_openpayments.png)

### Key Verified Empirical Findings (`hdi.targeting` — 12,434 CMS Oncologists & 39,420 Linked Open Payments Transfers)

| Benchmark Audit | Key Quantitative Result | Reproducible Output |
| :--- | :--- | :--- |
| **Real Medicare Ranking vs. Calibration (6 Primary Launches)** | Simple same-tumor 2022 counts rank early adopters best on average (**ROC-AUC 0.799**, PR-AUC `0.097`), whereas `MACT-Transfer-Adaptive` (`0.771`) avoids severe Brier Skill blow-ups (**+1.24%** mean BSS vs. **−6.60%** for fixed-slope counts and **−17.09%** for slope-calibrated counts; ECE `5.19×10⁻³`). Both fail in calibration on 2 small exploratory novel-tumor launches (`n = 13–14`). | `benchmarks/paper04_targeting/results/exp5a_real_cms_6launches_summary.csv` |
| **Reconciled CMS Open Payments & Theorem 2 Sharp Bounds** | `78,253` raw API rows reconcile to **`39,420`** oncology-linked transfers across 10 drugs. Enforcing binary-outcome feasibility (`0 ≤ μ₀, μ₁ ≤ 1`) returns strict empty sets when priors are falsified (up to **36.0%** inconsistent on Momelotinib); 50-replicate refit-bootstrap 95% CIs never establish a strictly positive promotional effect on any drug. | `benchmarks/paper04_targeting/results/exp5b_real_openpayments_bounds.csv` |
| **Controlled Simulation Audit (10 Comparators & Clipping Sensitivity)** | Supplying base reporting rates (`8%/32%`) to `MACT-MNAR` & `PU-IPW`, `MACT-MNAR` cuts community bias and achieves Holm-significant ranking gains over 2/10 comparators (setting-dependent on clipping); cuts CATE RMSE **~3×** vs. unclipped `PU-IPW` (`0.122 vs. 0.332` at 9% sparsity). | `benchmarks/paper04_targeting/results/exp1_main_v2_summary.csv` |
| **Exact Jin & Candès (2026, Eq. 6) Conformal Selection** | Verified bit-for-bit against an independent brute-force Eq. (6) reference and oracle covariate-shift FDR (`≤ q`); on estimated weights and pseudo-outcomes, yielded **no practical empirical gain** over Naive Weighted BH. | `benchmarks/paper04_targeting/results/exp4_conformal_wcs_v2.csv` |

---

## Module 01 Quickstart (`hdi.mmm` — upgraded in `v0.4.0`)

```python
from hdi.mmm import (
    AdaptivePowerPriorMMM,
    AuditRegressionCalibrator,
    MMMScenarioConfig,
    PUAOptimizer,
    generate_panel_data,
)

cfg = MMMScenarioConfig(
    shift_severity=1.0,
    shift_type="heterogeneous",
    underreport_territory_frac=0.50,
    underreport_capture_rate=0.50,
)
panel = generate_panel_data(cfg, seed=42)
calibrator = AuditRegressionCalibrator(shrinkage_alpha=0.80)
panel["x_cal"] = calibrator.calibrate_exposures(panel["x_obs"], panel["account_capture"])
model = AdaptivePowerPriorMMM(mode="ridge_glm").fit_panel(panel, cfg, x_key="x_cal")
opt = PUAOptimizer(risk_aversion_eta=1.0).optimize(model, panel, cfg, x_key="x_cal")
print(f"Expected 3-Yr Profit Gain: +${opt.expected_gain_m:.2f}M (Posterior SD: ${opt.posterior_sd_gain_m:.2f}M)")
```

> **Key `v0.4.0` Benchmark Finding (`hdi.mmm`):** Across 420 simulated regime-shift panels when every estimator receives identical `PUA-Opt` regularization, `EB-PP-MMM` achieves lower average parameter RMSE (`0.0646` vs. `0.0813`), whereas simpler `Ridge-GLM+PUA` achieves lower average budget-decision regret (**\$2.71M** vs. **\$3.47M**), and `Status-Quo (Keep Budget)` (**\$0.65M**, 0% downside) outperforms all re-optimizing estimators under stationary markets. Full v2 benchmark results are archived in `benchmarks/results/`.

See the runnable walkthrough notebook in [`notebooks/01_adaptive_mmm_quickstart.ipynb`](notebooks/01_adaptive_mmm_quickstart.ipynb) and full `hdi.mmm` benchmark results in `benchmarks/results/`.

---

## Citation & Zenodo Archiving

This repository is permanently archived on **Zenodo** with automated DOI versioning:
- **All-Versions Concept DOI:** [`10.5281/zenodo.25704446`](https://doi.org/10.5281/zenodo.25704446)
- **Version `v0.2.0` Software DOI (`hdi.targeting` + `hdi.mmm`):** [`10.5281/zenodo.25735422`](https://doi.org/10.5281/zenodo.25735422)
- **Technical White Paper (`hdi.targeting`):** [`10.5281/zenodo.25735435`](https://doi.org/10.5281/zenodo.25735435)
- **Version `v0.1.0` Software DOI (`hdi.mmm`):** [`10.5281/zenodo.25704447`](https://doi.org/10.5281/zenodo.25704447)
- **Technical White Paper (`hdi.mmm`):** [`10.5281/zenodo.25705342`](https://doi.org/10.5281/zenodo.25705342)

```bibtex
@software{das_choudhury_2026_hdi_v020,
  author       = {Das Choudhury, Sabyasachi},
  title        = {Healthcare Decision Intelligence (HDI): Adaptive Power-Prior Bayesian MMM (hdi.mmm) and Cold-Start Oncology Targeting, Sharp Partial-Identification Bounds, and Weighted Conformal Selection (hdi.targeting)},
  year         = 2026,
  version      = {0.2.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25735422},
  url          = {https://doi.org/10.5281/zenodo.25735422}
}
```

---

## Author & Governance Notice

- **Author:** Sabyasachi Das Choudhury — Georgia Institute of Technology, Atlanta, GA, USA ([ORCID: 0009-0005-8971-8469](https://orcid.org/0009-0005-8971-8469))
- **Competing Interests & Data Governance:** The author is employed as a healthcare data scientist providing commercial analytics services to biopharmaceutical organizations. All code and benchmarks in this repository use exclusively publicly available U.S. federal CMS datasets and synthetic simulations, with zero proprietary client data, employer data, or PHI. All automated CI runs enforce strict governance checks (`test_governance_zero_confidential_identifiers` and `test_cms_v3_dataset_integrity_and_no_manuscript_leak`).
