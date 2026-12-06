# Results

### Headline numbers

| Claim | Value | Source file |
|---|:---:|---|
| Mean image AUROC, 5 categories (patchcore) | **98.7%** | `detection_patchcore_summary.json` |
| Published PatchCore mean image AUROC, same categories | 99.1% | `src/evaluation/sota.py` |
| Overall recall @ 5% FPR (threshold from test PR curve) | **94.9%** (FPR 2.8%) | `detection_patchcore_summary.json` |
| Overall recall, threshold calibrated on held-out normals only | 97.8% (FPR 21.5%) | `detection_patchcore_summary.json` |
| Clustering vs. ground truth: mean ARI (residual_topk, KMeans oracle k) | **0.609** | `clustering_summary_patchcore.json` |
| Clustering vs. ground truth: mean purity | **79.2%** | `clustering_summary_patchcore.json` |
| Clustering ARI retention on unseen `bottle` | **75.6%** | `transfer_bottle_patchcore.json` |

### Layer 1 — Detection vs. published PatchCore

| Category | Type | Image AUROC | Pixel AUROC | AUPRO | Published (img / pix) | Δ image |
|---|---|:---:|:---:|:---:|:---:|:---:|
| screw | object | 0.965 | 0.988 | 0.926 | 0.981 / 0.994 | -0.016 |
| metal_nut | object | 0.999 | 0.985 | 0.916 | 1.000 / 0.984 | -0.001 |
| bottle | object | 1.000 | 0.983 | 0.923 | 1.000 / 0.986 | +0.000 |
| carpet | texture | 0.990 | 0.988 | 0.918 | 0.987 / 0.990 | +0.003 |
| tile | texture | 0.982 | 0.952 | 0.786 | 0.987 / 0.956 | -0.005 |
| **mean** | | **0.987** | **0.980** | 0.894 | 0.991 / 0.982 | -0.004 |

_Reference: Roth et al., CVPR 2022 (PatchCore, WRN-50, 224px)._

### Layer 3 — Operating point at a 5% false-positive budget

| Category | Recall (test-PR) | Precision (test-PR) | FPR (test-PR) | Recall (calibrated) | FPR (calibrated) | AP |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| screw | 85.7% | 98.1% | 4.9% | 94.1% | 29.3% | 0.988 |
| metal_nut | 100.0% | 98.9% | 4.5% | 100.0% | 18.2% | 1.000 |
| bottle | 100.0% | 100.0% | 0.0% | 100.0% | 15.0% | 1.000 |
| carpet | 95.5% | 98.8% | 3.6% | 98.9% | 35.7% | 0.997 |
| tile | 97.6% | 100.0% | 0.0% | 97.6% | 6.1% | 0.995 |
| **overall (pooled)** | **94.9%** | 99.1% | 2.8% | 97.8% | 21.5% | |

Test-PR = threshold picked on the labelled test PR/ROC curve (benchmark view, optimistic). Calibrated = threshold set from held-out defect-free training images only (what a deployment can do). PR curves: `results/figures/pr_curves/`.

### Layer 2 — Root-cause clustering vs. ground-truth subtypes

| Category | Caught defects | GT subtypes | Clusters | ARI | NMI | Purity | Matched acc. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| screw | 112/119 | 5 | 5 | 0.504 | 0.584 | 72.3% | 71.4% |
| metal_nut | 93/93 | 4 | 4 | 0.715 | 0.746 | 88.2% | 88.2% |
| bottle | 63/63 | 3 | 3 | 0.488 | 0.582 | 69.8% | 69.8% |
| carpet | 88/89 | 5 | 5 | 0.396 | 0.507 | 68.2% | 62.5% |
| tile | 82/84 | 5 | 5 | 0.940 | 0.943 | 97.6% | 97.6% |
| **mean** | | | | **0.609** | 0.673 | **79.2%** | 77.9% |

Ablation (mean over categories, top 5 settings):

| Embedding | Method | k | ARI | NMI | Purity |
|---|---|---|:---:|:---:|:---:|
| residual_topk | kmeans | oracle | 0.609 | 0.673 | 79.2% |
| residual_topk | kmeans | silhouette | 0.527 | 0.648 | 73.8% |
| topk_patches | kmeans | oracle | 0.482 | 0.567 | 72.4% |
| topk_patches | kmeans | silhouette | 0.423 | 0.567 | 67.3% |
| anomaly_weighted | kmeans | oracle | 0.341 | 0.423 | 61.6% |

Contingency tables: `results/cluster_reports/`; projections: `results/figures/clusters/`.

### Cross-category transfer — held-out `bottle`

| Metric | Value |
|---|:---:|
| Setting selected on sources only | residual_topk, PCA 32, silhouette k |
| Image AUROC on held-out category | 1.000 |
| Recall / FPR at normal-calibrated threshold | 100.0% / 15.0% |
| Target ARI / purity (no labels used, no retraining) | 0.448 / 65.1% |
| Source mean ARI / purity (same frozen pipeline) | 0.593 / 79.4% |
| **ARI retention** (target / source) | **75.6%** |
| Purity retention | 82.0% |
| Context: target ARI with oracle k | 0.396 |

