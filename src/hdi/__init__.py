"""Healthcare Decision Intelligence (HDI) Framework.

An open-source Python library for statistical modeling, uncertainty-aware resource
allocation, cold-start prescriber targeting, partial-identification bounds,
measurement-error calibration, and constrained geographic surveillance under
statistical disclosure suppression in healthcare decision science.

Author: Sabyasachi Das Choudhury (ORCID: 0009-0005-8971-8469)
License: MIT
"""

from __future__ import annotations

__version__ = "0.7.0"
__author__ = "Sabyasachi Das Choudhury"

from . import adoption, diffusion, mmm, ranking, surveillance, targeting

__all__ = [
    "mmm",
    "targeting",
    "surveillance",
    "adoption",
    "ranking",
    "diffusion",
    "__version__",
    "__author__",
]
