"""
metrics.py

Layer 1 detection metrics:

* image AUROC  — ranking of image anomaly scores vs. good/defective labels
* pixel AUROC  — ranking of anomaly-map pixels vs. ground-truth masks
* AUPRO        — area under the per-region-overlap curve up to 30% pixel FPR
                 (Bergmann et al., 2020), normalised to [0, 1]. Unlike pixel AUROC
                 it weights small and large defect regions equally.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

# numpy>=2 renamed trapz -> trapezoid
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    y = np.asarray(masks, dtype=bool).ravel()
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(maps, dtype=np.float32).ravel()))


def aupro(
    masks: np.ndarray,
    maps: np.ndarray,
    fpr_limit: float = 0.3,
    num_bins: int = 1000,
) -> float:
    """Normalised area under the PRO curve for FPR in [0, fpr_limit].

    Histogram-based: every pixel is binned once by score, then per-region overlap
    and the pixel FPR are read off cumulative histograms, so cost is linear in the
    number of pixels instead of pixels x thresholds.
    """
    masks = np.asarray(masks, dtype=bool)
    maps = np.asarray(maps, dtype=np.float32)
    if not masks.any() or masks.all():
        return float("nan")

    # Connected ground-truth regions, labelled uniquely across all images.
    region = np.zeros(masks.shape, dtype=np.int64)
    n_regions = 0
    for i in range(masks.shape[0]):
        lab, n = ndimage.label(masks[i])
        region[i] = np.where(lab > 0, lab + n_regions, 0)
        n_regions += n

    lo, hi = float(maps.min()), float(maps.max())
    if hi <= lo:
        return float("nan")
    bins = np.clip(((maps - lo) / (hi - lo) * (num_bins - 1)).astype(np.int64), 0, num_bins - 1)

    # Rows: 0 = normal pixels, 1..n_regions = defect regions. Cols: score bins.
    hist = np.bincount((region * num_bins + bins).ravel(), minlength=(n_regions + 1) * num_bins)
    hist = hist.reshape(n_regions + 1, num_bins)
    # Pixels with score >= bin threshold, thresholds descending.
    above = np.cumsum(hist[:, ::-1], axis=1)
    fpr = above[0] / hist[0].sum()
    pro = (above[1:] / hist[1:].sum(1, keepdims=True)).mean(0)

    fpr = np.concatenate([[0.0], fpr])
    pro = np.concatenate([[0.0], pro])
    keep = fpr <= fpr_limit
    f, p = fpr[keep], pro[keep]
    if f[-1] < fpr_limit:  # interpolate the curve exactly at the limit
        j = np.searchsorted(fpr, fpr_limit)
        if j < len(fpr):
            t = (fpr_limit - fpr[j - 1]) / max(fpr[j] - fpr[j - 1], 1e-12)
            f = np.append(f, fpr_limit)
            p = np.append(p, pro[j - 1] + t * (pro[j] - pro[j - 1]))
    return float(_trapezoid(p, f) / fpr_limit)


def detection_metrics(pred, compute_pro: bool = True) -> dict:
    """All Layer 1 metrics for one `Prediction` (see src/models/anomaly_detector.py)."""
    out = {
        "image_auroc": image_auroc(pred.labels, pred.image_scores),
        "pixel_auroc": pixel_auroc(pred.masks, pred.anomaly_maps),
        "n_test": int(len(pred.labels)),
        "n_defective": int(pred.labels.sum()),
    }
    if compute_pro:
        out["aupro"] = aupro(pred.masks, pred.anomaly_maps)
    return out
