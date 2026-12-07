# Visual Defect Detection with Root-Cause Failure-Mode Clustering

One-class visual anomaly detection on manufacturing imagery, extended beyond
"defective / not-defective" into an **unsupervised root-cause layer** that
groups detected defects into failure-mode clusters and validates those
clusters against ground-truth defect-type labels — plus a **cross-category
transfer** experiment testing whether that clustering step generalizes to a
product category the pipeline was never tuned on.

> Built on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
> dataset. This is not a "run PatchCore, report AUROC" notebook — the point of
> the project is the two layers that sit on top of detection: root-cause
> clustering and cross-category transfer of that clustering.

**Live dashboard:** [seri552003.github.io/visual_defect_rootcaus_clustering/](https://seri552003.github.io/visual_defect_rootcaus_clustering/) · interactive version: `streamlit run app/dashboard.py` ([details](#dashboard))

---

## Table of Contents

- [Why this project exists](#why-this-project-exists)
- [What it does — three layers](#what-it-does--three-layers)
- [Results](#results)
- [Dashboard](#dashboard)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Dataset setup](#dataset-setup)
- [Usage](#usage)
- [Methodology notes](#methodology-notes)
- [Limitations & honest comparison to SOTA](#limitations--honest-comparison-to-sota)
- [Development timeline](#development-timeline)
- [Future work](#future-work)
- [Acknowledgments & citations](#acknowledgments--citations)
- [License](#license)

---

## Why this project exists

MVTec AD is one of the most heavily benchmarked anomaly-detection datasets in
computer vision — published methods already sit near 97–99% image AUROC, so a
plain PatchCore run with an AUROC headline number is not a differentiator on
its own.

What a QC engineer actually needs from a deployed system is not just a
defect/no-defect flag. They need:

1. **What kind of defect is this** (scratch vs. crack vs. contamination vs.
   bent vs. hole), so the right corrective action gets triggered on the line.
2. **Whether that grouping can be trusted**, rather than being visually
   plausible clusters that don't correspond to anything physically real.
3. **An operating point**, not an abstract AUROC number, because a QC line
   runs on a chosen precision/recall trade-off, not a ranking metric.

This project builds all three on top of a standard one-class anomaly detector.

## What it does — three layers

### Layer 1 — One-class anomaly detection
**PatchCore** (Roth et al., CVPR 2022), implemented directly in PyTorch in
[`src/models/anomaly_detector.py`](src/models/anomaly_detector.py), on a frozen
ImageNet-pretrained **WideResNet-50-2**:

- locally aware patch features from `layer2` + `layer3` (3×3 neighbourhood
  averaging, `layer3` upsampled to `layer2` resolution, pooled to 1024-d),
- a **greedy k-center coreset** (10%) of defect-free patches as the memory bank,
  selected on a random 128-d projection,
- patch score = distance to nearest memory-bank patch; image score = max patch
  score with the paper's neighbourhood reweighting; anomaly map = upsampled,
  Gaussian-smoothed (σ = 4) patch scores.

**PaDiM** (Defard et al., 2021) is implemented alongside as a comparison.
No weights are trained; the detector is fitted only on `train/good` images.

Evaluated on 5 MVTec AD categories spanning object types (`screw`,
`metal_nut`, `bottle`) and texture types (`carpet`, `tile`), with image AUROC,
pixel AUROC and AUPRO, each compared per category with the published PatchCore
numbers.

### Layer 2 — Root-cause clustering (the differentiator)
For every defect the detector actually catches, an embedding is pooled from the
same patch-feature space, focusing on the anomalous region (four modes are
compared: `global`, `anomaly_weighted`, `topk_patches`, `residual_topk`). These
are L2-normalised, PCA-reduced and clustered with **KMeans** (number of clusters
either set to the true subtype count, or chosen label-free by silhouette score)
and **HDBSCAN**.

The clustering is then **validated against MVTec AD's ground-truth
defect-subtype labels** (`scratch_head`, `thread_top`, `bent`, `crack`,
`contamination`, …) with **Adjusted Rand Index**, NMI, **cluster purity** and
Hungarian-matched accuracy — turning "the clusters look reasonable" into a
measurable claim.

### Layer 3 — Threshold / trade-off analysis (deployment honesty)
The full precision-recall and ROC curves are computed per category, and an
explicit operating point is selected at a **5% false-positive budget** on good
parts. Two thresholds are reported side by side:

- **test-PR selection** — the highest-recall threshold on the labelled test
  curve whose FPR ≤ 5% (the standard benchmark analysis; optimistic because it
  uses test labels),
- **normal-only calibration** — the 95th percentile of scores on defect-free
  training images held out of the memory bank (no defect labels needed; what a
  deployment can actually do).

Per-category confusion counts are pooled into one **overall** recall / FPR /
precision.

### The generalization test — cross-category transfer
A pipeline tuned per category is the easy version of this problem. The harder
question: **does the clustering step itself transfer** to a product category it
was never tuned on? `bottle` is held out:

1. The embedding mode and PCA size are selected using **source-category labels
   only** (`screw`, `metal_nut`, `carpet`, `tile`).
2. The L2 + PCA projection is fitted on the pooled source defect embeddings and
   **frozen**.
3. `bottle` gets **no retraining and no labels**: the frozen backbone and the
   PatchCore memory bank see only its defect-free images, its threshold is
   calibrated on held-out normals, and its caught defects are projected with
   the *source* projection and clustered with label-free silhouette k-selection.
4. Only then are `bottle`'s ground-truth subtypes used to score the clusters.
   **Retention** = held-out ARI ÷ mean source ARI under the identical frozen
   pipeline.

## Results

> Everything between the markers below is generated by
> `python -m src.report --update-readme` from the metric files in
> `results/metrics/` — no number is typed in by hand. Seed 42 throughout
> (`src/utils/seed.py`). Reproduce with `bash scripts/run_all.sh`.

<!-- RESULTS:START -->
### Headline numbers

| Claim | Value | Source file |
|---|:---:|---|
| Mean image AUROC, 5 categories (patchcore) | **98.7%** | `detection_patchcore_summary.json` |
| Published PatchCore mean image AUROC, same categories | 99.1% | `src/evaluation/sota.py` |
| Overall recall, threshold calibrated on defect-free images only (deployable) | **97.8%** at **21.5%** FPR | `detection_patchcore_summary.json` |
| Overall recall at ≤5% FPR, threshold picked on the labelled test curve (benchmark view, optimistic) | 94.9% at 2.8% FPR | `detection_patchcore_summary.json` |
| Clustering mean ARI vs. true defect types, k chosen without labels (silhouette) | **0.527** | `clustering_summary_patchcore.json` |
| Clustering mean ARI with the true number of types given (upper bound) | 0.609 | `clustering_summary_patchcore.json` |
| Clustering mean purity, label-free k / true k | **73.8%** / 79.2% | `clustering_summary_patchcore.json` |
| Clustering ARI retention on unseen `bottle` (one held-out category) | **75.6%** | `transfer_bottle_patchcore.json` |

**Read these numbers with their caveats:**

- **Threshold.** The calibrated threshold is the deployable estimate: it catches more defects but flags far more good parts than the 5% budget. The test-PR pair uses test labels to place the threshold and is a benchmark number, not a deployment number.
- **Selection bias.** The embedding (`residual_topk`) is the best of 4 in an ablation scored against test labels, so in-distribution clustering scores are optimistic. The transfer experiment re-selects it using source-category labels only.
- **Upper bound.** Giving KMeans the true number of defect types is an upper-bound setting; the label-free k row is what you get without that knowledge.
- **Small samples.** MVTec AD has 15–25 test images per defect type, so differences of a few hundredths in ARI are noise.
- **One held-out category.** Transfer is shown on a single category: feasibility, not a general guarantee. Rotating the held-out category across all five is future work.
- **Clean labels.** MVTec defect types are curated and clear-cut; real factory defect taxonomies are messier (mixed, overlapping, inconsistently labelled), which would likely lower clustering agreement.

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

| Category | Recall (calibrated) | FPR (calibrated) | Recall (test-PR) | Precision (test-PR) | FPR (test-PR) | AP |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| screw | 94.1% | 29.3% | 85.7% | 98.1% | 4.9% | 0.988 |
| metal_nut | 100.0% | 18.2% | 100.0% | 98.9% | 4.5% | 1.000 |
| bottle | 100.0% | 15.0% | 100.0% | 100.0% | 0.0% | 1.000 |
| carpet | 98.9% | 35.7% | 95.5% | 98.8% | 3.6% | 0.997 |
| tile | 97.6% | 6.1% | 97.6% | 100.0% | 0.0% | 0.995 |
| **overall (pooled)** | **97.8%** | **21.5%** | 94.9% | 99.1% | 2.8% | |

Calibrated = threshold set from held-out defect-free training images only (what a deployment can do; the deployable estimate). Test-PR = threshold picked on the labelled test PR/ROC curve (benchmark view, optimistic because it uses test labels). PR curves: `results/figures/pr_curves/`.

### Layer 2 — Root-cause clustering vs. ground-truth subtypes

| Category | Caught defects | GT subtypes | Clusters | ARI | NMI | Purity | Matched acc. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| screw | 112/119 | 5 | 5 | 0.504 | 0.584 | 72.3% | 71.4% |
| metal_nut | 93/93 | 4 | 4 | 0.715 | 0.746 | 88.2% | 88.2% |
| bottle | 63/63 | 3 | 3 | 0.488 | 0.582 | 69.8% | 69.8% |
| carpet | 88/89 | 5 | 5 | 0.396 | 0.507 | 68.2% | 62.5% |
| tile | 82/84 | 5 | 5 | 0.940 | 0.943 | 97.6% | 97.6% |
| **mean** | | | | **0.609** | 0.673 | **79.2%** | 77.9% |

This table gives KMeans the true number of defect types (upper bound). Choosing k by silhouette instead, without labels, gives mean ARI 0.527 and purity 73.8%.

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

<!-- RESULTS:END -->

### Figures

**Operating point.** Image-level PR and ROC curves for all five categories; dots
mark the threshold chosen at the 5% false-positive budget (dashed line). `screw`
is the hardest category, with the lowest recall at the budget.

![PR and ROC curves](results/figures/pr_curves/pr_roc_patchcore.png)

**Localization.** `metal_nut` test defects: ground-truth outline (top) and
PatchCore anomaly map (bottom). Flips light up the whole part; colour and
scratch defects are localized.

![metal_nut anomaly heatmaps](results/figures/heatmaps/metal_nut_patchcore.png)

**Root-cause clustering.** `tile` defects coloured by ground-truth subtype (left)
and by predicted cluster (right), `residual_topk` embeddings (ARI 0.94).

![tile clusters](results/figures/clusters/tile_residual_topk.png)

**Transfer to the unseen category.** `bottle`, clustered with the pipeline
selected and fitted on the other four categories, with label-free k. It finds
two groups: `contamination` separates cleanly, while `broken_large` and
`broken_small` merge, a physically plausible merge of two sizes of the same
failure.

![bottle transfer clusters](results/figures/clusters/transfer_bottle.png)

All figures: PR/ROC curves in `results/figures/pr_curves/`, anomaly heatmaps for
every category in `results/figures/heatmaps/`, cluster projections in
`results/figures/clusters/`, dataset overview in `results/figures/eda/`, and
subtype-by-cluster contingency tables in `results/cluster_reports/`. The metric
files behind every number are in `results/metrics/`.

**Headline claim of this project:** the ARI/purity numbers, and how much they
hold up on a held-out category — not the AUROC table. AUROC on MVTec AD is a
"ran the benchmark" result; clustering validation and transfer are the
"added a genuinely new capability" result.

---

## Dashboard

Two front-ends show the pipeline working, both fed by small files written by
`python -m src.dashboard_data` (the last step of `scripts/run_all.sh`):

| | Static site (`docs/`) | Streamlit app (`app/`) |
|---|---|---|
| Where | GitHub Pages, no server | locally or Streamlit Community Cloud |
| Pages | one scrolling page | Overview · Detection · Threshold explorer · Clustering · Transfer · Dataset |
| Needs | a browser | `streamlit`, `plotly`, `pandas` (no PyTorch, no dataset) |

What you can do in them:

- **Detection** — this project's image/pixel AUROC next to published PatchCore, per
  category, plus anomaly heatmaps with ground-truth outlines.
- **Threshold explorer** — drag the threshold or the false-positive budget and watch
  recall, FPR and precision move, see which defect types slip through, and compare the
  test-PR threshold with the one calibrated on defect-free images only.
- **Root-cause clustering** — the embedding ablation, per-category ARI/purity, a 2-D map
  of caught defects coloured by true type vs. predicted cluster (hover for the image),
  and the type × cluster contingency table.
- **Transfer** — the held-out category's retention, with the same views.

```bash
# 1. Export (run on the machine that has results/cache/, i.e. where the pipeline ran;
#    --no-cache exports metrics + figures only and turns the live slider off)
python -m src.dashboard_data

# 2a. Interactive app
pip install -r app/requirements.txt
streamlit run app/dashboard.py

# 2b. Static site: open docs/index.html in a browser, or publish it (below)
```

- **GitHub Pages:** repository *Settings → Pages → Build and deployment → Deploy from a
  branch*, branch `main`, folder `/docs`. The site appears at the link at the top of this
  README a minute later and updates on every push.
- **Streamlit Community Cloud:** *share.streamlit.io → Create app*, pick this repository,
  branch `main`, main file `app/dashboard.py` (it installs `app/requirements.txt`).

---

## Tech stack

**No LLM or external API is used anywhere in this project.** This is a
self-contained classical-CV / representation-learning pipeline built on a
pretrained convolutional backbone and unsupervised clustering.

| Layer                          | Tools |
|---------------------------------|-------|
| Language / environment          | Python 3.10+, conda / venv |
| Deep learning framework         | PyTorch 2.x, torchvision (pretrained WideResNet-50-2 / ResNet-18) |
| Anomaly detection               | PatchCore and PaDiM implemented in PyTorch (`src/models/`) |
| Clustering & metrics            | scikit-learn (KMeans, HDBSCAN, PCA, ARI, NMI, silhouette), SciPy (connected components, Hungarian matching) |
| Dimensionality reduction (viz)  | UMAP (falls back to scikit-learn t-SNE) |
| Image I/O / data                | Pillow, NumPy, pandas |
| Visualization                   | matplotlib, Plotly |
| Experiment notebooks            | Jupyter |
| Dashboards                      | Streamlit + Plotly app (`app/`), static Plotly.js site for GitHub Pages (`docs/`) |
| Testing / CI                    | pytest (56 tests, synthetic data), flake8, black, GitHub Actions |
| Config management               | YAML with inheritance (`configs/`) |

## Project structure

```
visual_defect_rootcaus_clustering/
├── README.md
├── requirements.txt / requirements-ci.txt / environment.yml / pyproject.toml
├── configs/
│   ├── base_config.yaml                 # backbone, image size, coreset, budget, clustering, transfer
│   ├── patchcore_{screw,metal_nut,carpet,tile}.yaml
│   └── patchcore_bottle.yaml            # held out for cross-category transfer
├── data/
│   ├── README.md                        # MVTec AD download + license + folder layout
│   └── mvtec_ad/                        # populated locally, gitignored
├── notebooks/
│   ├── 01_eda.ipynb                     # counts, subtype balance, image stats, defect sizes
│   ├── 02_baseline_results_exploration.ipynb
│   ├── 03_clustering_analysis.ipynb
│   └── 04_cross_category_transfer.ipynb
├── src/
│   ├── pipeline.py                      # fit + score + cache one category
│   ├── report.py                        # results/RESULTS.md + README results block
│   ├── dashboard_data.py                # exports results/dashboard/ + docs/data.js for the dashboards
│   ├── data/
│   │   ├── download_mvtec.py            # safe extraction + validation vs. official counts
│   │   ├── mvtec_index.py               # image index + ground-truth subtype labels
│   │   ├── dataset.py                   # PyTorch Dataset (resize/crop/normalise, masks)
│   │   └── eda.py                       # EDA tables + figures
│   ├── models/
│   │   ├── backbone.py                  # frozen pretrained feature extractor
│   │   └── anomaly_detector.py          # PatchCore, PaDiM, defect embeddings
│   ├── clustering/
│   │   ├── embed_extraction.py          # caught-defect selection, L2 + PCA projector
│   │   ├── cluster.py                   # KMeans (oracle / silhouette k), HDBSCAN
│   │   ├── validate_clusters.py         # ARI, NMI, purity, matched accuracy
│   │   └── run_clustering.py            # Layer 2 entry point + ablation
│   ├── evaluation/
│   │   ├── metrics.py                   # image/pixel AUROC, AUPRO
│   │   ├── threshold_analysis.py        # PR curves, operating points, calibration
│   │   ├── sota.py                      # published PatchCore reference numbers
│   │   └── run_baseline.py              # Layer 1 + 3 entry point
│   ├── transfer/
│   │   └── cross_category_transfer.py   # held-out-category experiment
│   └── utils/
│       ├── config.py, seed.py
│       └── visualization.py             # PR curves, heatmaps, projections, contingency
├── scripts/
│   ├── run_all.sh                       # everything, then regenerate the README results
│   ├── run_baseline.sh / run_clustering.sh / run_transfer_experiment.sh
├── results/                             # metrics/, figures/, cluster_reports/, dashboard/ (generated)
├── tests/                               # 56 unit + end-to-end tests on synthetic data
├── app/
│   ├── dashboard.py                     # Streamlit entry point (multi-page)
│   ├── common.py, views/                # shared helpers, one file per page
├── docs/                                # static dashboard for GitHub Pages (index.html, data.js, assets/)
└── .github/workflows/ci.yml
```

## Installation

```bash
git clone https://github.com/Seri552003/visual_defect_rootcaus_clustering.git
cd visual_defect_rootcaus_clustering

# Option A: conda
conda env create -f environment.yml
conda activate defect-clustering

# Option B: venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is recommended but not required. On a 4-core CPU a `bottle`-sized
category (209 train images) takes ~5 minutes and ~3.5 GB RAM with WideResNet-50
at 224px, so the full 5-category PatchCore run is roughly 30 minutes on CPU and a
few minutes on a GPU. The first run downloads the ImageNet weights (~270 MB)
from `download.pytorch.org`.

## Dataset setup

This project uses **MVTec AD**, which is free for **non-commercial research
use only** and is not redistributed in this repository. See
[`data/README.md`](data/README.md) for the registration/download link and
expected folder layout, then run:

```bash
# From the full release archive (or several per-category archives)
python -m src.data.download_mvtec --archive /path/to/mvtec_anomaly_detection.tar.xz \
    --categories screw metal_nut bottle carpet tile --dest data/mvtec_ad

# Re-check an existing download against the official per-folder image counts
python -m src.data.download_mvtec --validate-only --strict
```

## Usage

```bash
# Everything: validate data, EDA, detection (PatchCore + PaDiM), clustering,
# transfer, then regenerate results/RESULTS.md and the README results block.
bash scripts/run_all.sh

# Or step by step:
python -m src.data.eda --root data/mvtec_ad --out results    # EDA (or notebooks/01_eda.ipynb)
bash scripts/run_baseline.sh                                 # Layer 1 + 3
bash scripts/run_clustering.sh                               # Layer 2
bash scripts/run_transfer_experiment.sh                      # held-out bottle
python -m src.report --update-readme                         # tables -> README

# Dashboards (see the Dashboard section)
python -m src.dashboard_data
streamlit run app/dashboard.py

# Tests
pytest -q
```

Detection outputs are cached in `results/cache/<method>/<category>/`, so
clustering, transfer and reporting re-run in seconds; pass `--force` to
`run_baseline` to recompute. Useful flags: `--device cpu|cuda`,
`--categories screw tile`, `SKIP_PADIM=1 bash scripts/run_baseline.sh`, and
`--held-out tile --sources screw metal_nut carpet bottle` for another transfer
rotation.

## Methodology notes

- **Why PatchCore over a reconstruction-based method (e.g. autoencoder):**
  patch-embedding memory-bank methods avoid the well-known failure mode of
  autoencoders reconstructing defects "too well" on textured categories, and
  need no training loop, which keeps the project focused on the clustering and
  transfer work.
- **Why implement PatchCore instead of calling a library:** the clustering layer
  needs access to the patch features, their nearest memory-bank neighbours and
  per-patch scores, not only the final scores. Owning ~300 lines of detector code
  makes those available directly and keeps the dependency set small. The unit
  tests check the coreset, nearest-neighbour search, blur and
  scoring against brute-force references.
- **Why anomaly-focused embeddings:** most of a defective image is normal, so a
  global average of its features mostly describes the product, not the defect.
  The ablation in `results/metrics/clustering_ablation_patchcore.csv` measures
  how much focusing on anomalous patches matters. The primary setting
  (`residual_topk`: the difference between each of the most anomalous patches
  and its nearest normal patch) was **chosen from that ablation**, which is
  scored against test labels, so it is a best-of-four result; the full ablation
  is reported next to it. The transfer experiment is the label-clean check: it
  selects the embedding using source-category labels only.
- **Why validate clustering against ground-truth subtypes:** unsupervised
  clusters can look coherent in a 2-D projection while not corresponding to
  anything physically meaningful. MVTec AD's per-image subtype folders give an
  actual, checkable target.
- **Why only caught defects are clustered:** in deployment you can only
  root-cause what the detector flagged; the caught fraction is reported next to
  every clustering score.
- **Why hold out an entire category:** a per-category-tuned pipeline is the easy
  version. Holding out `bottle`, selecting every clustering hyper-parameter on
  the other four, and using no `bottle` labels until scoring tests whether the
  clustering step generalizes.

## Limitations & honest comparison to SOTA

- Detection is reported **per category against published PatchCore numbers**
  (Roth et al., 2022, `src/evaluation/sota.py`), not implied to exceed them.
  Differences can come from implementation details (feature pooling, coreset
  sampling, reweighting) — this is a faithful reimplementation, not the
  reference code.
- The test-PR operating point uses test labels to pick the threshold; the
  normal-calibrated operating point is the deployable estimate and is always
  reported next to it.
- Root-cause clustering is only as good as the underlying localization:
  categories with weak anomaly maps produce noisier embeddings, which shows up
  directly in their ARI.
- "Oracle k" uses the true number of subtypes and is an upper-bound setting;
  the transfer experiment uses label-free silhouette k-selection.
- MVTec AD has only ~15–25 test images per subtype, so per-category ARI has
  real variance; treat differences of a few hundredths as noise.
- Cross-category transfer is evaluated on a **single** held-out category by
  default. It demonstrates feasibility, not a general guarantee. Rotating
  `--held-out` across all five categories is future work (the code supports it).
- MVTec AD defect subtypes are curated and clean-cut; real production defect
  taxonomies are messier (mixed/co-occurring defects), which would likely lower
  clustering agreement.

## Development timeline

| Week | Focus | Deliverables |
|------|-------|--------------|
| 1 | Repo scaffolding, dataset access, EDA | `mvtec_index.py`, safe `download_mvtec.py` with count validation, `eda.py`, `01_eda.ipynb`, CI |
| 2 | Data/config pipeline, method selection | `dataset.py`, YAML configs with inheritance, `backbone.py`, PaDiM vs. PatchCore |
| 3 | Layer 1 baseline | PatchCore (coreset, NN scoring, reweighting), `run_baseline.py`, prediction cache |
| 4 | Layer 1 completion | pixel AUROC, AUPRO, published-SOTA comparison, heatmaps |
| 5 | Layer 2 — root-cause clustering | defect embeddings (4 modes), KMeans / HDBSCAN, silhouette k |
| 6 | Cluster validation | ARI / NMI / purity / matched accuracy, contingency reports, ablation |
| 7 | Layer 3 + transfer | PR curves, operating points (test-PR + calibrated), held-out `bottle` |
| 8 | Visualization, write-up, polish | figures, notebooks 02–04, Streamlit app, auto-generated results, 56 tests |

## Future work

- Rotate the held-out category across all five to get a distribution of
  transfer retention rather than a single data point.
- Compare KMeans/HDBSCAN against a supervised few-shot classifier on the same
  embeddings, as an upper-bound reference.
- Evaluate on real factory data, whose defect taxonomies are messier than MVTec's
  (mixed, overlapping, inconsistently labelled defects), and measure how much
  clustering agreement drops.
- Cluster on pixel-level anomaly-map shape descriptors as well as features, to
  help texture categories where subtypes differ mainly in shape.

## Acknowledgments & citations

- Dataset: Bergmann, P. et al., *"MVTec AD — A Comprehensive Real-World
  Dataset for Unsupervised Anomaly Detection,"* CVPR 2019.
- Method: Roth, K. et al., *"Towards Total Recall in Industrial Anomaly
  Detection,"* CVPR 2022 (PatchCore).
- Comparison method: Defard, T. et al., *"PaDiM: a Patch Distribution Modeling
  Framework for Anomaly Detection and Localization,"* ICPR 2021.
- AUPRO: Bergmann, P. et al., *"Uninformed Students,"* CVPR 2020.

## License

Code in this repository is released under the MIT License — see
[`LICENSE`](LICENSE). The MVTec AD dataset itself is **not** covered by this
license and remains subject to its own non-commercial research license from
MVTec Software GmbH.
