"""hdi.surveillance — Constrained Inference and Sharp Disclosure Bounds for Suppressed Geographic Counts.

Module 03 of the Healthcare Decision Intelligence (HDI) Framework.

Implements:
- Exact discrete identified sets & closed-form sharp disclosure bounds under simultaneous
  claim-sum (S_s) and active-prescriber-count (M_s) conservation with per-provider cap U = 10
  and explicit unmapped-RUCA propagation (Frames C, A, and B).
- Left-Censored Negative Binomial (LC-NB) and Left-Censored Zero-Inflated Negative Binomial
  (LC-ZINB) GLMs with exact analytic gradients.
- Saddlepoint exponential tilting & exact capped raking (including degenerate boundary faces).
- Saddlepoint-preconditioned binary-tree 2D-FFT bivariate generating-function exact posterior
  (Exact 2D-DP).
- Model-conditional Bayesian Local-FDR shortfall screening with bound-gated abstention.
- Unified master primary-and-complementary statistical disclosure suppression governance.

Author: Sabyasachi Das Choudhury (ORCID: 0009-0005-8971-8469)
License: MIT
"""

from __future__ import annotations

from .models import (
    LeftCensoredNBGLM,
    LeftCensoredZINBGLM,
    apply_disclosure_suppression,
    bayesian_local_fdr_select,
    capped_raking_baseline,
    compute_censored_pmf_matrix,
    compute_sharp_disclosure_bounds,
    construct_feasible_witness,
    exact_2d_dp_constrained_posterior,
    exact_discrete_identified_set,
    nb_logcdf_upto,
    nb_logpmf,
    solve_saddlepoint_tilt,
)

__all__ = [
    "compute_sharp_disclosure_bounds",
    "exact_discrete_identified_set",
    "construct_feasible_witness",
    "nb_logpmf",
    "nb_logcdf_upto",
    "compute_censored_pmf_matrix",
    "LeftCensoredNBGLM",
    "LeftCensoredZINBGLM",
    "solve_saddlepoint_tilt",
    "capped_raking_baseline",
    "exact_2d_dp_constrained_posterior",
    "bayesian_local_fdr_select",
    "apply_disclosure_suppression",
]
