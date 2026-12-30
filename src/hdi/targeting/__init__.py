"""Cold-Start Oncology Prescriber Targeting & Partial-Identification Module (hdi.targeting).

Implements:
- Similarity-weighted Multi-Analog Transfer with Prior-Odds Recalibration & Adaptive Fallback
- Theorem 1 MNAR promotional proxy attenuation factor and Proposition 1 non-identifiability diagnostics
- Theorem 2 binary-outcome-feasible sharp partial-identification bounds with strict empty-set detection
- Exact MNAR Hybrid Uplift Learner (zero-division debiasing with LOAO-tuned blending)
- Exact Weighted Conformal Selection with Heterogeneous Pruning (Jin & Candes, 2026, Biometrika, Eq. 6)
- Generalized Cold-Start Oncology Launch DGP simulator & public CMS Medicare Part D / Open Payments ingestion
"""

from __future__ import annotations

from .dgp import ColdStartV2Config, generate_coldstart_ecosystem_v2
from .models import (
    ExactMNARHybridUpliftV2,
    compute_analog_transfer_weights,
    compute_mnar_attenuation_factor,
    compute_mnar_partial_id_bounds,
    evaluate_targeting_policy,
    jin_candes_2026_wcs,
    run_all_methods_on_ecosystem_v2,
)

__all__ = [
    "ColdStartV2Config",
    "generate_coldstart_ecosystem_v2",
    "ExactMNARHybridUpliftV2",
    "compute_analog_transfer_weights",
    "compute_mnar_attenuation_factor",
    "compute_mnar_partial_id_bounds",
    "jin_candes_2026_wcs",
    "evaluate_targeting_policy",
    "run_all_methods_on_ecosystem_v2",
]
