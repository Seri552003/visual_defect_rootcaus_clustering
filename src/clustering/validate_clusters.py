"""
validate_clusters.py

Scores unsupervised clusters against MVTec AD's ground-truth defect-subtype
labels — the step that turns "the clusters look plausible" into a measurable
claim.

* **ARI**    — Adjusted Rand Index; 0 = chance-level agreement, 1 = identical partitions.
* **NMI**    — normalised mutual information (complementary, less sensitive to k).
* **Purity** — share of points belonging to their cluster's majority subtype.
               Rewards over-segmentation, so it is always read together with ARI.
* **Matched accuracy** — accuracy after the best one-to-one cluster↔subtype
               assignment (Hungarian), i.e. how usable clusters are as subtype labels.

HDBSCAN noise points (label −1) are kept as one extra "noise" cluster, which
penalises rather than hides them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def contingency(true_labels, cluster_labels) -> pd.DataFrame:
    """Rows = ground-truth subtype, columns = predicted cluster, values = counts."""
    return pd.crosstab(
        pd.Series(np.asarray(true_labels), name="defect_type"),
        pd.Series(np.asarray(cluster_labels), name="cluster"),
    )


def purity(true_labels, cluster_labels) -> float:
    table = contingency(true_labels, cluster_labels)
    return float(table.max(axis=0).sum() / table.values.sum()) if table.size else float("nan")


def matched_accuracy(true_labels, cluster_labels) -> float:
    table = contingency(true_labels, cluster_labels).values
    if table.size == 0:
        return float("nan")
    r, c = linear_sum_assignment(-table)
    return float(table[r, c].sum() / table.sum())


def validate(true_labels, cluster_labels) -> dict:
    true_labels = np.asarray(true_labels)
    cluster_labels = np.asarray(cluster_labels)
    n = len(true_labels)
    if n == 0:
        return {"n": 0}
    return {
        "n": int(n),
        "n_true_subtypes": int(len(set(true_labels))),
        "n_clusters": int(len(set(cluster_labels) - {-1})),
        "noise_fraction": float(np.mean(cluster_labels == -1)),
        "ari": float(adjusted_rand_score(true_labels, cluster_labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, cluster_labels)),
        "purity": purity(true_labels, cluster_labels),
        "matched_accuracy": matched_accuracy(true_labels, cluster_labels),
    }
