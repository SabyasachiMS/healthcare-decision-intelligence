"""
Zero-Aware Outlier Winsorization and Fold-Safe Feature Normalization.

Implements:
  - Standard Tukey IQR capping (demonstrates collapse under zero-inflation pi0 >= 0.75)
  - Positive-Support Zero-Aware IQR capping (Q1+, Q3+, IQR+ on X > 0 with multiplier k)
  - Fold-safe Z-score or Min-Max normalization fitted strictly on training data.
"""

from __future__ import annotations

import numpy as np


class ZeroAwarePreprocessor:
    """Fold-safe zero-aware outlier winsorizer and scaler."""

    def __init__(
        self,
        outlier_mode: str = "positive_iqr",
        iqr_k: float = 5.0,
        scaler: str = "zscore",
        binary_cols: list[int] | None = None,
    ) -> None:
        if outlier_mode not in {"none", "standard_iqr", "positive_iqr"}:
            raise ValueError(f"Unknown outlier_mode: {outlier_mode}")
        if scaler not in {"zscore", "minmax", "none"}:
            raise ValueError(f"Unknown scaler: {scaler}")
        self.outlier_mode = outlier_mode
        self.iqr_k = float(iqr_k)
        self.scaler = scaler
        self.binary_cols = set(binary_cols or [])
        self.lower_: np.ndarray | None = None
        self.upper_: np.ndarray | None = None
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ZeroAwarePreprocessor":
        X = np.asarray(X, dtype=float)
        n_features = X.shape[1]
        lower = np.full(n_features, -np.inf)
        upper = np.full(n_features, np.inf)

        for j in range(n_features):
            if j in self.binary_cols or self.outlier_mode == "none":
                continue
            col = X[:, j]
            if self.outlier_mode == "standard_iqr":
                q1, q3 = np.percentile(col, [25.0, 75.0])
                iqr = q3 - q1
                lower[j] = q1 - self.iqr_k * iqr
                upper[j] = q3 + self.iqr_k * iqr
            elif self.outlier_mode == "positive_iqr":
                pos = col[col > 0.0]
                if len(pos) >= 4:
                    q1, q3 = np.percentile(pos, [25.0, 75.0])
                    iqr = q3 - q1
                    lower[j] = min(0.0, q1 - self.iqr_k * iqr)
                    upper[j] = q3 + self.iqr_k * iqr
                else:
                    lower[j] = -np.inf
                    upper[j] = np.inf

        self.lower_ = lower
        self.upper_ = upper
        Xc = np.clip(X, self.lower_, self.upper_)

        if self.scaler == "zscore":
            self.center_ = Xc.mean(axis=0)
            sd = Xc.std(axis=0)
            self.scale_ = np.where(sd > 1e-12, sd, 1.0)
        elif self.scaler == "minmax":
            mn = Xc.min(axis=0)
            mx = Xc.max(axis=0)
            span = mx - mn
            self.center_ = mn
            self.scale_ = np.where(span > 1e-12, span, 1.0)
        else:
            self.center_ = np.zeros(n_features)
            self.scale_ = np.ones(n_features)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.lower_ is None or self.upper_ is None:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        X = np.asarray(X, dtype=float)
        Xc = np.clip(X, self.lower_, self.upper_)
        return (Xc - self.center_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
