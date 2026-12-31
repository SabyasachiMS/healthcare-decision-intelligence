"""
Paper 06 v2 Clinician Adoption Prediction Models:
  1. Discrete-Time Hazard Logistic Regression (L2-regularized)
  2. Flexible Spline/Interaction Logistic Hazard (SplineTransformer + L2 Logistic)
  3. Random Forest Classifier
  4. Gradient Boosted Trees (HistGradientBoostingClassifier)
  5. Cosine Lookalike Scoring (Mean-Centroid & Thresholded Seed-Neighbor Count)
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer


class CosineLookalikeScorer:
    """
    Lookalike adoption scorer comparing candidate non-adopters to historical
    seed adopters via cosine similarity in standardized feature space.
    """

    def __init__(self, mode: str = "mean", threshold: float = 0.25) -> None:
        if mode not in {"mean", "threshold_count"}:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.threshold = float(threshold)
        self.seed_unit_: np.ndarray | None = None
        self.centroid_: np.ndarray | None = None

    @staticmethod
    def _unit_normalize(X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return np.divide(X, np.where(norms > 1e-12, norms, 1.0))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CosineLookalikeScorer":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        pos = X[y == 1]
        if len(pos) == 0:
            raise ValueError("CosineLookalikeScorer requires at least one positive seed adopter.")
        self.seed_unit_ = self._unit_normalize(pos)
        self.centroid_ = self.seed_unit_.mean(axis=0)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.seed_unit_ is None or self.centroid_ is None:
            raise RuntimeError("Scorer must be fitted first.")
        U = self._unit_normalize(np.asarray(X, dtype=float))
        if self.mode == "mean":
            return U @ self.centroid_
        sims = U @ self.seed_unit_.T
        return (sims >= self.threshold).mean(axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.decision_function(X)
        if self.mode == "mean":
            p = 0.5 * (np.clip(raw, -1.0, 1.0) + 1.0)
        else:
            p = np.clip(raw, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])


def build_model_registry(seed: int = 42, include_spline: bool = False) -> dict:
    """Return benchmarked adoption estimators with zero deprecated kwargs."""
    reg = {
        "Logistic_Hazard": LogisticRegression(
            max_iter=1000, solver="lbfgs", random_state=seed
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=80,
            max_depth=8,
            min_samples_leaf=15,
            n_jobs=1,
            random_state=seed,
        ),
        "Gradient_Boosting": HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=4,
            learning_rate=0.06,
            min_samples_leaf=25,
            l2_regularization=1.0,
            random_state=seed,
        ),
        "Lookalike_MeanCos": CosineLookalikeScorer(mode="mean"),
        "Lookalike_ThreshCount": CosineLookalikeScorer(mode="threshold_count", threshold=0.25),
    }
    if include_spline:
        reg["Spline_Logistic"] = Pipeline(
            [
                ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
                ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)),
            ]
        )
    return reg
