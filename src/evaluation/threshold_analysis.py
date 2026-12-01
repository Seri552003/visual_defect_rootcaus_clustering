"""
threshold_analysis.py

Layer 3 — turning a ranking metric into an operating point a QC line can run on.

Two ways of picking the image-level threshold are reported side by side:

* **test-PR selection** (`select_operating_point`): sweep the full ROC/PR curve
  on the labelled test set and pick the threshold with the highest recall whose
  false-positive rate on good parts stays within the budget (default 5%). This
  is the standard benchmark analysis, but it uses test labels, so it is an
  optimistic estimate.
* **normal-only calibration** (`calibrate_on_normals`): set the threshold at the
  (1 − budget) quantile of scores on *held-out defect-free training images* —
  no defect labels needed. This is what a deployment can actually do, and is
  the honest check on the test-PR number.

`pool_operating_points` aggregates per-category confusion counts into one
"overall" recall / FPR / precision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve


@dataclass
class OperatingPoint:
    threshold: float
    recall: float
    fpr: float
    precision: float
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict:
        return asdict(self)


def confusion_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> OperatingPoint:
    """Confusion counts and rates when flagging `score >= threshold` as defective."""
    labels = np.asarray(labels).astype(bool)
    pred = np.asarray(scores) >= threshold
    tp = int((pred & labels).sum())
    fp = int((pred & ~labels).sum())
    tn = int((~pred & ~labels).sum())
    fn = int((~pred & labels).sum())
    return _op(threshold, tp, fp, tn, fn)


def _op(threshold: float, tp: int, fp: int, tn: int, fn: int) -> OperatingPoint:
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return OperatingPoint(float(threshold), recall, fpr, precision, f1, tp, fp, tn, fn)


def select_operating_point(
    labels: np.ndarray, scores: np.ndarray, fpr_budget: float = 0.05
) -> OperatingPoint:
    """Highest-recall threshold whose FPR on good images is <= `fpr_budget`."""
    fpr, tpr, thr = roc_curve(labels, scores)
    ok = np.flatnonzero(fpr <= fpr_budget + 1e-12)
    best = ok[np.argmax(tpr[ok])]
    t = thr[best]
    if not np.isfinite(t):  # sklearn's leading +inf threshold = flag nothing
        t = float(np.max(scores)) + 1e-6
    return confusion_at(labels, scores, t)


def f1_optimal_point(labels: np.ndarray, scores: np.ndarray) -> OperatingPoint:
    """Threshold maximising F1 on the PR curve (reference only, no FPR constraint)."""
    p, r, thr = precision_recall_curve(labels, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return confusion_at(labels, scores, thr[int(np.argmax(f1))])


def calibrate_on_normals(normal_scores: np.ndarray, fpr_budget: float = 0.05) -> float:
    """Label-free threshold: the (1 - budget) quantile of held-out normal scores."""
    normal_scores = np.asarray(normal_scores, dtype=np.float64)
    if normal_scores.size == 0:
        raise ValueError("Need at least one held-out normal score to calibrate.")
    return float(np.quantile(normal_scores, 1.0 - fpr_budget, method="higher"))


def pr_curve(labels: np.ndarray, scores: np.ndarray) -> dict:
    p, r, thr = precision_recall_curve(labels, scores)
    return {
        "precision": p,
        "recall": r,
        "thresholds": thr,
        "average_precision": float(average_precision_score(labels, scores)),
    }


def pool_operating_points(points: list[OperatingPoint]) -> OperatingPoint:
    """Micro-average: sum confusion counts over categories (each at its own threshold)."""
    tp = sum(p.tp for p in points)
    fp = sum(p.fp for p in points)
    tn = sum(p.tn for p in points)
    fn = sum(p.fn for p in points)
    return _op(float("nan"), tp, fp, tn, fn)
