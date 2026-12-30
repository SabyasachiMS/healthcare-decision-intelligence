"""hdi.adoption — Oncology Early-Adopter Benchmark Suite (34 Medicare Part D Launches).

Evaluates simple same-cancer prescribing counts against a three-dimension composite
Early Adopter Potential (EAP) score, total prescribing volume, and historically
trained ridge-logistic regression across 34 US oral cancer drug launches (2015–2023)
using public CMS Medicare Part D, Open Payments, and FDA CDER approval records.
"""

from __future__ import annotations

from .analysis import (
    DIMS,
    FEATS,
    auc,
    average_precision,
    eap,
    features,
    logit_fit,
    order,
    pct,
    precision,
    weights,
)
from .checks import corrected, score
from .config import LAUNCHES, PRIMARY_SHARE, SPECIALTY_COST
from .stage2_config import ALL as STAGE2_ALL, GROUPS as CANCER_GROUPS, STAGE1

__all__ = [
    "DIMS",
    "FEATS",
    "LAUNCHES",
    "PRIMARY_SHARE",
    "SPECIALTY_COST",
    "STAGE1",
    "STAGE2_ALL",
    "CANCER_GROUPS",
    "auc",
    "average_precision",
    "eap",
    "features",
    "logit_fit",
    "order",
    "pct",
    "precision",
    "weights",
    "corrected",
    "score",
]
