"""hdi.mmm — Adaptive Power-Prior Bayesian Marketing Mix Modeling & PUA-Opt.

Provides high-level reusable estimators, uncertainty-aware budget optimizers,
CRM call under-reporting calibrators, strategic deep-dive interaction models,
and public CMS Medicare Part D empirical grounding utilities.
"""

from __future__ import annotations

from .api import (
    AdaptivePowerPriorMMM,
    AuditRegressionCalibrator,
    OptimizationResult,
    PUAOptimizer,
)
from .deep_dives import DeepDiveConfig, DeepDiveProfitEvaluator, generate_deep_dive_panel
from .dgp import (
    CHANNEL_GROUPS,
    CHANNEL_NAMES,
    GROUP_INDEX_OF_CHANNEL,
    MMMScenarioConfig,
    apply_adstock,
    generate_panel_data,
    hill_derivative,
    hill_saturation,
)
from .models import (
    FitResult,
    apply_audit_regression_calibration,
    build_design_matrix,
    fit_nb_map,
    fit_power_prior_mmm,
    fit_ridge_nb_glm,
    fit_binomial_simex_nb_mmm,
    marginal_neg_log_evidence,
    verify_laplace_via_snis,
)
from .optimizer import (
    ProfitResponseEvaluator,
    ReallocationEval,
    build_estimated_evaluator,
    build_true_evaluator,
    evaluate_estimator,
    get_reallocation_bounds,
    optimize_budget_allocation,
)

__all__ = [
    # High-level reusable API
    "AdaptivePowerPriorMMM",
    "PUAOptimizer",
    "AuditRegressionCalibrator",
    "OptimizationResult",
    # Core configurations & DGP
    "CHANNEL_NAMES",
    "CHANNEL_GROUPS",
    "GROUP_INDEX_OF_CHANNEL",
    "MMMScenarioConfig",
    "DeepDiveConfig",
    "generate_panel_data",
    "generate_deep_dive_panel",
    "apply_adstock",
    "hill_saturation",
    "hill_derivative",
    # Estimators & diagnostics
    "FitResult",
    "build_design_matrix",
    "fit_nb_map",
    "fit_ridge_nb_glm",
    "fit_power_prior_mmm",
    "marginal_neg_log_evidence",
    "verify_laplace_via_snis",
    "apply_audit_regression_calibration",
    "fit_binomial_simex_nb_mmm",
    # Budget optimization
    "ProfitResponseEvaluator",
    "DeepDiveProfitEvaluator",
    "ReallocationEval",
    "get_reallocation_bounds",
    "build_true_evaluator",
    "build_estimated_evaluator",
    "optimize_budget_allocation",
    "evaluate_estimator",
]
