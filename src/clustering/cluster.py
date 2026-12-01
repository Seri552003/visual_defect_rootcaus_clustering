"""
cluster.py

Unsupervised failure-mode clustering of defect embeddings.

* **KMeans** with k either set to the number of ground-truth subtypes
  ("oracle k", an upper-bound setting) or chosen label-free by silhouette score.
* **HDBSCAN** (density-based, picks its own number of clusters and may leave
  points as noise, label -1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

try:  # scikit-learn >= 1.3 ships HDBSCAN
    from sklearn.cluster import HDBSCAN as _SkHDBSCAN
except ImportError:  # pragma: no cover
    _SkHDBSCAN = None


@dataclass
class ClusterResult:
    labels: np.ndarray
    method: str
    n_clusters: int
    params: dict = field(default_factory=dict)

    @property
    def noise_fraction(self) -> float:
        return float(np.mean(self.labels == -1)) if len(self.labels) else 0.0


def kmeans(x: np.ndarray, k: int, seed: int = 42) -> ClusterResult:
    k = int(max(1, min(k, len(x))))
    labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
    return ClusterResult(labels, "kmeans", k, {"k": k})


def select_k_silhouette(
    x: np.ndarray, k_range: tuple[int, int] = (2, 8), seed: int = 42
) -> tuple[int, dict[int, float]]:
    """k in [k_min, k_max] with the best silhouette score (label-free)."""
    k_min, k_max = k_range
    k_max = min(k_max, len(x) - 1)
    scores: dict[int, float] = {}
    for k in range(max(2, k_min), k_max + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
        if len(set(labels)) > 1:
            scores[k] = float(silhouette_score(x, labels))
    if not scores:
        return 1, scores
    return max(scores, key=scores.get), scores


def hdbscan(x: np.ndarray, min_cluster_size: int = 5) -> ClusterResult:
    mcs = int(max(2, min(min_cluster_size, len(x))))
    if _SkHDBSCAN is not None:
        labels = _SkHDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(x)
    else:  # pragma: no cover
        import hdbscan as _hdb

        labels = _hdb.HDBSCAN(min_cluster_size=mcs).fit_predict(x)
    n = len(set(labels) - {-1})
    return ClusterResult(labels, "hdbscan", n, {"min_cluster_size": mcs})


def run_clustering(
    x: np.ndarray,
    method: str = "kmeans",
    k: int | None = None,
    k_selection: str = "oracle",
    k_range: tuple[int, int] = (2, 8),
    min_cluster_size: int = 5,
    seed: int = 42,
) -> ClusterResult:
    """Dispatch to KMeans (oracle or silhouette k) or HDBSCAN."""
    if len(x) < 2:
        return ClusterResult(np.zeros(len(x), dtype=int), method, len(x))
    if method == "kmeans":
        if k_selection == "silhouette" or k is None:
            k_sel, sil = select_k_silhouette(x, k_range, seed)
            res = kmeans(x, k_sel, seed)
            res.params.update({"k_selection": "silhouette", "silhouette_by_k": sil})
            return res
        res = kmeans(x, k, seed)
        res.params["k_selection"] = "oracle"
        return res
    if method == "hdbscan":
        return hdbscan(x, min_cluster_size)
    raise ValueError(f"Unknown clustering method {method!r}")
