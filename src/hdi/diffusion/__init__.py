"""Module 06: Longitudinal Clinician-Adoption Forecasting & Temporal Validation (hdi.diffusion).

Implements discrete-time clinician adoption simulation with isolated outcome vs.
reporting-lag RNG streams, dual data-generating processes (logistic hazard and
nonlinear threshold/interaction), prevalence-drift vs. genuine look-ahead leakage
diagnostics, zero-aware positive-support IQR preprocessing, cosine lookalike
scoring, PDP vs. ALE contrast auditing, and per-quarter capacity-constrained
decision-curve evaluation.

Author: Sabyasachi Das Choudhury (ORCID: 0009-0005-8971-8469)
License: MIT
"""

from __future__ import annotations

from .dgp import FEATURE_COLS, STRATA_CONFIG, generate_adoption_panel
from .evaluation import (
    compute_ale_contrast,
    compute_pdp_contrast,
    concordant_pair_rate,
    evaluate_predictions,
    net_benefit,
    paired_ci_95,
    per_quarter_top_k_metrics,
    top_k_metrics,
    tune_f1_threshold,
)
from .models import CosineLookalikeScorer, build_model_registry
from .preprocessing import ZeroAwarePreprocessor
from .sympy_proofs import (
    run_all_verifications,
    verify_proposition_1_discrete_hazard,
    verify_proposition_2_zero_inflated_iqr,
    verify_proposition_3_pdp_vs_ale_lookbacks,
    verify_proposition_4_cosine_lookalike,
)

__all__ = [
    "FEATURE_COLS",
    "STRATA_CONFIG",
    "generate_adoption_panel",
    "ZeroAwarePreprocessor",
    "CosineLookalikeScorer",
    "build_model_registry",
    "concordant_pair_rate",
    "tune_f1_threshold",
    "top_k_metrics",
    "net_benefit",
    "evaluate_predictions",
    "paired_ci_95",
    "per_quarter_top_k_metrics",
    "compute_pdp_contrast",
    "compute_ale_contrast",
    "verify_proposition_1_discrete_hazard",
    "verify_proposition_2_zero_inflated_iqr",
    "verify_proposition_3_pdp_vs_ale_lookbacks",
    "verify_proposition_4_cosine_lookalike",
    "run_all_verifications",
]
