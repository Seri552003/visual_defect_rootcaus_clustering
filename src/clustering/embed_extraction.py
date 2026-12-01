"""
embed_extraction.py

Selects which test images enter root-cause clustering and turns their cached
patch-pooled embeddings (computed in `AnomalyDetector.predict`) into the
feature matrix the clustering step consumes.

Only images that are truly defective **and** flagged by the detector at the
chosen operating point are clustered by default: in deployment you can only
root-cause what you caught, and missed defects have, by definition, no strong
anomalous patches to pool from.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from src.models.anomaly_detector import EMBEDDING_MODES, Prediction


def select_defects(
    pred: Prediction, threshold: float | None = None, only_true_positives: bool = True
) -> np.ndarray:
    """Indices of defective test images to cluster."""
    mask = pred.labels == 1
    if only_true_positives and threshold is not None:
        mask &= pred.image_scores >= threshold
    return np.flatnonzero(mask)


def get_embeddings(pred: Prediction, mode: str, idx: np.ndarray | None = None) -> np.ndarray:
    if mode not in EMBEDDING_MODES:
        raise ValueError(f"Unknown embedding mode {mode!r}; choose from {EMBEDDING_MODES}")
    x = pred.embeddings[mode]
    return x if idx is None else x[idx]


class EmbeddingProjector:
    """L2-normalise -> centre -> PCA. Fit on one set, apply to another (transfer)."""

    def __init__(self, pca_dim: int | None = 32, seed: int = 42):
        self.pca_dim = pca_dim
        self.seed = seed
        self.pca: PCA | None = None
        self.mean_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "EmbeddingProjector":
        z = normalize(np.asarray(x, dtype=np.float64))
        self.mean_ = z.mean(0)
        if self.pca_dim:
            n_comp = int(min(self.pca_dim, z.shape[0] - 1, z.shape[1]))
            if n_comp >= 1:
                self.pca = PCA(n_components=n_comp, random_state=self.seed).fit(z - self.mean_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("EmbeddingProjector.fit() must be called first.")
        z = normalize(np.asarray(x, dtype=np.float64)) - self.mean_
        return self.pca.transform(z) if self.pca is not None else z

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)
