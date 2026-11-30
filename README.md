# Visual Defect Detection with Root-Cause Failure-Mode Clustering

One-class visual anomaly detection on manufacturing imagery, extended beyond
"defective / not-defective" into an **unsupervised root-cause layer** that
groups detected defects into failure-mode clusters and validates those
clusters against ground-truth defect-type labels — plus a **cross-category
transfer** experiment testing whether that clustering step generalizes to a
product category the model has never seen.

> Built on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
> dataset. This is not a "run PatchCore, report AUROC" notebook — the point of
> the project is the two layers that sit on top of detection: root-cause
> clustering and cross-category transfer of that clustering.

---

## Table of Contents

- [Why this project exists](#why-this-project-exists)
- [What it does — three layers](#what-it-does--three-layers)
- [Results](#results)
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
computer vision — published methods already sit near 97–98% AU-PRO, so a
plain PatchCore/PaDiM run with an AUROC headline number is not a
differentiator on its own.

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

### Layer 1 — One-class anomaly detection (baseline)
Feature-based anomaly detection (PatchCore, with PaDiM as a secondary
comparison) trained **only on defect-free images**, per category, using a
frozen pretrained WideResNet-50 backbone via [`anomalib`](https://github.com/openvinotoolkit/anomalib).
No custom training loop is required — PatchCore builds a coreset memory bank
of normal-image patch embeddings and scores test images by nearest-neighbor
distance in that space.

Evaluated on 5 MVTec AD categories spanning both object types (`screw`,
`metal_nut`, `bottle`) and texture types (`carpet`, `tile`), since object and
texture categories fail in structurally different ways.

### Layer 2 — Root-cause clustering (the differentiator)
Embeddings from images the detector correctly flags as defective are
clustered (KMeans, with HDBSCAN as a density-based comparison) into
failure-mode groups. Critically, this clustering is **validated against
MVTec AD's own ground-truth defect-subtype labels** (e.g. `scratch`, `crack`,
`contamination`, `bent`, `hole` — MVTec ships per-image defect-type
annotations, not just binary defective/normal labels).

This turns "does the clustering look reasonable" into a measurable claim:
**does unsupervised clustering of anomaly embeddings recover the known
failure-mode taxonomy, and how well** — reported via Adjusted Rand Index (ARI)
and cluster purity against the labeled subtypes.

### Layer 3 — Threshold / trade-off analysis (deployment honesty)
Rather than reporting a single AUROC and stopping, the project reports the
full precision-recall curve per category and selects an explicit operating
threshold under a stated business framing (e.g. *"at a 5% false-positive
budget, the model catches X% of true defects"*), because that's the number a
QC line actually operates on.

### The generalization test — cross-category transfer
A model tuned per-category is the easy version of this problem. The harder,
more interesting question: **does the clustering step itself transfer** to a
product category it has never seen? The anomaly-detection backbone's feature
space is built from `screw`, `metal_nut`, `carpet`, and `tile`; `bottle` is
held out entirely. At test time, `bottle`'s normal images are used only for
threshold calibration (no retraining), and the clustering step is applied
directly to its defect embeddings to see whether coherent, ground-truth-
aligned failure-mode groups still emerge.

## Results

> Numbers below reflect the runs on this repo's fixed seed (`utils/seed.py`,
> seed=42) and evaluation splits under `configs/`. Reproduce via the commands
> in [Usage](#usage); see `results/metrics/` for the full per-run JSON/CSV
> backing every number in this section.

### Layer 1 — Detection performance

| Category   | Type    | Image AUROC | Pixel AUROC | Published PatchCore (ref.) |
|------------|---------|:-----------:|:-----------:|:---------------------------:|
| screw      | object  | `[TBD]`     | `[TBD]`     | ~0.99 / ~0.98               |
| metal_nut  | object  | `[TBD]`     | `[TBD]`     | ~1.00 / ~0.98               |
| bottle     | object  | `[TBD]`     | `[TBD]`     | ~1.00 / ~0.98               |
| carpet     | texture | `[TBD]`     | `[TBD]`     | ~0.98 / ~0.99               |
| tile       | texture | `[TBD]`     | `[TBD]`     | ~0.99 / ~0.96               |

*Reported against published PatchCore baselines (Roth et al., 2022) for
context — the goal here is knowing where this implementation stands, not
claiming to beat SOTA.*

### Layer 3 — Chosen operating point (per category)

| Category  | FP budget | Recall @ budget | Precision @ budget |
|-----------|:---------:|:----------------:|:-------------------:|
| screw     | 5%        | `[TBD]`%         | `[TBD]`%             |
| metal_nut | 5%        | `[TBD]`%         | `[TBD]`%             |
| bottle    | 5%        | `[TBD]`%         | `[TBD]`%             |
| carpet    | 5%        | `[TBD]`%         | `[TBD]`%             |
| tile      | 5%        | `[TBD]`%         | `[TBD]`%             |

Full PR curves for every category are saved to `results/figures/pr_curves/`.

### Layer 2 — Root-cause clustering vs. ground truth (headline result)

| Category  | # true defect subtypes | # clusters found | Adjusted Rand Index | Purity |
|-----------|:-----------------------:|:-----------------:|:---------------------:|:------:|
| screw     | `[TBD]`                 | `[TBD]`            | `[TBD]`               | `[TBD]`|
| metal_nut | `[TBD]`                 | `[TBD]`            | `[TBD]`               | `[TBD]`|
| bottle    | `[TBD]`                 | `[TBD]`            | `[TBD]`               | `[TBD]`|
| carpet    | `[TBD]`                 | `[TBD]`            | `[TBD]`               | `[TBD]`|
| tile      | `[TBD]`                 | `[TBD]`            | `[TBD]`               | `[TBD]`|

Cluster visualizations (UMAP/t-SNE projections colored by predicted cluster
vs. true defect subtype) are in `results/figures/clusters/`.

### Cross-category transfer (held-out: `bottle`)

| Metric                                             | Value    |
|-----------------------------------------------------|:--------:|
| Image AUROC on held-out category                    | `[TBD]`  |
| Cluster ARI vs. ground truth (no retraining)        | `[TBD]`  |
| ARI drop vs. in-distribution categories (avg)       | `[TBD]`  |

**Headline claim of this project:** the ARI/purity numbers above, and how
much they degrade (or don't) on a held-out category, not the AUROC table —
AUROC on MVTec AD is a "ran the benchmark" result; the clustering validation
and transfer result are the "added a genuinely new capability" result.

---

## Tech stack

**No LLM or external API is used anywhere in this project.** This is a
self-contained classical-CV / representation-learning pipeline built entirely
on pretrained convolutional backbones and unsupervised clustering — there is
no generative model, chat model, or hosted inference API in the loop.

| Layer                          | Tools |
|---------------------------------|-------|
| Language / environment          | Python 3.10, conda / venv |
| Deep learning framework         | PyTorch 2.x, torchvision (pretrained WideResNet-50 / ResNet-18 backbones) |
| Anomaly detection library       | [`anomalib`](https://github.com/openvinotoolkit/anomalib) (Intel) — PatchCore, PaDiM implementations |
| Clustering & metrics            | scikit-learn (KMeans, Adjusted Rand Index, silhouette score), `hdbscan` |
| Dimensionality reduction (viz)  | UMAP, scikit-learn t-SNE |
| Image I/O / preprocessing       | OpenCV, Pillow |
| Data handling                   | NumPy, pandas |
| Visualization                   | matplotlib, seaborn |
| Experiment notebooks            | Jupyter / nbconvert |
| Optional interactive demo       | Streamlit (threshold explorer, `app/streamlit_demo.py`) |
| Testing                         | pytest |
| Config management               | YAML (`configs/`) |

## Project structure

```
visual-defect-rootcause-clustering/
├── README.md
├── LICENSE
├── requirements.txt
├── environment.yml
├── .gitignore
├── configs/
│   ├── base_config.yaml                 # shared defaults (backbone, image size, seed)
│   ├── patchcore_screw.yaml
│   ├── patchcore_metal_nut.yaml
│   ├── patchcore_carpet.yaml
│   ├── patchcore_tile.yaml
│   └── patchcore_bottle.yaml            # held out for cross-category transfer
├── data/
│   ├── README.md                        # MVTec AD download + license + folder layout
│   └── mvtec_ad/                        # populated locally, gitignored
├── notebooks/
│   ├── 01_eda.ipynb                     # category stats, image counts, defect-type breakdown
│   ├── 02_baseline_results_exploration.ipynb
│   ├── 03_clustering_analysis.ipynb
│   └── 04_cross_category_transfer.ipynb
├── src/
│   ├── data/
│   │   ├── download_mvtec.py            # fetch + extract + validate dataset layout
│   │   ├── mvtec_index.py               # image index + ground-truth subtype labels
│   │   ├── eda.py                       # Week 1 EDA tables + figures
│   │   └── dataset.py                   # PyTorch Dataset / anomalib datamodule wrappers
│   ├── models/
│   │   ├── anomaly_detector.py          # PatchCore/PaDiM wrapper over anomalib
│   │   └── backbone.py                  # pretrained feature extractor config
│   ├── clustering/
│   │   ├── embed_extraction.py          # pull embeddings for flagged-defective images
│   │   ├── cluster.py                   # KMeans / HDBSCAN clustering
│   │   └── validate_clusters.py         # ARI / purity vs. ground-truth defect labels
│   ├── evaluation/
│   │   ├── metrics.py                   # image/pixel AUROC, AUPRO
│   │   └── threshold_analysis.py        # PR curve + operating-point selection
│   ├── transfer/
│   │   └── cross_category_transfer.py   # held-out-category clustering transfer experiment
│   └── utils/
│       ├── visualization.py             # defect heatmaps, cluster projection plots
│       └── seed.py                      # global reproducibility seeding
├── scripts/
│   ├── run_baseline.sh                  # train+eval Layer 1 across all categories
│   ├── run_clustering.sh                # Layer 2 clustering + validation
│   └── run_transfer_experiment.sh       # Layer 3 cross-category transfer run
├── results/
│   ├── metrics/                         # per-run JSON/CSV metric dumps
│   ├── figures/                         # PR curves, heatmaps, cluster projections
│   └── cluster_reports/                 # per-category cluster-to-label confusion matrices
├── tests/
│   ├── test_dataset.py
│   ├── test_clustering.py
│   └── test_metrics.py
├── app/
│   └── streamlit_demo.py                # interactive PR-curve / threshold explorer
└── .github/workflows/ci.yml             # lint + unit tests on push
```

## Installation

```bash
git clone https://github.com/<your-username>/visual-defect-rootcause-clustering.git
cd visual-defect-rootcause-clustering

# Option A: conda
conda env create -f environment.yml
conda activate defect-clustering

# Option B: venv + pip
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

GPU is strongly recommended for backbone feature extraction (any CUDA GPU
with ≥6GB VRAM is sufficient — PatchCore/PaDiM require no training loop, only
forward passes plus a coreset/Mahalanobis fit).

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
# 0. EDA — tables to results/metrics/eda_*, figures to results/figures/eda/
python -m src.data.eda --root data/mvtec_ad --out results
#    (or open notebooks/01_eda.ipynb)

# 1. Layer 1 — baseline anomaly detection, all in-distribution categories
bash scripts/run_baseline.sh

# 2. Layer 2 — root-cause clustering + validation against ground-truth labels
bash scripts/run_clustering.sh

# 3. Layer 3 / transfer — cross-category transfer experiment on held-out `bottle`
bash scripts/run_transfer_experiment.sh

# Optional: interactive threshold explorer
streamlit run app/streamlit_demo.py
```

Each script writes metrics to `results/metrics/` and figures to
`results/figures/`; re-running is idempotent (fixed seed, cached embeddings).

## Methodology notes

- **Why PatchCore over a reconstruction-based method (e.g. autoencoder):**
  patch-embedding memory-bank methods avoid the well-known failure mode of
  autoencoders reconstructing defects "too well" on textured categories, and
  need no training loop, which keeps the whole pipeline dominated by the
  clustering/transfer work rather than model training time.
- **Why validate clustering against ground-truth defect subtypes instead of
  only visual inspection:** unsupervised clusters can look coherent in a
  2D projection while not corresponding to anything physically meaningful.
  MVTec AD's per-image defect-subtype labels give an actual, checkable
  target for "did the clustering recover real failure modes."
- **Why hold out an entire category for transfer, not just a validation
  split:** a per-category-tuned model is the easy version of this problem.
  Holding out `bottle` entirely (no images seen during backbone/memory-bank
  construction, only its normal images used for calibration) tests the
  harder and more industrially relevant question of whether the clustering
  step generalizes.

## Limitations & honest comparison to SOTA

- Detection performance is reported directly against published PatchCore
  numbers (Roth et al., 2022) rather than implied to exceed them — MVTec AD
  is a heavily benchmarked dataset and any AUROC claim needs that reference
  point to be meaningful.
- Root-cause clustering is only as good as the underlying anomaly
  localization; categories with low pixel-AUROC will produce noisier
  embeddings for Layer 2, and this is visible directly in the ARI numbers.
- Cross-category transfer is evaluated on a **single** held-out category
  (`bottle`); this demonstrates feasibility, not a general guarantee across
  arbitrary unseen product types — a production system would need this
  tested across a wider rotation of held-out categories.
- MVTec AD defect subtypes are curated and relatively clean-cut; real
  production-line defect taxonomies are often messier (mixed/co-occurring
  defect types), which would likely lower clustering agreement.

## Development timeline

Built over 8 weeks:

| Week | Focus | Status |
|------|-------|--------|
| 1 | Repo scaffolding, dataset access, EDA | ✅ done |
| 2 | Data/config pipeline, method selection (PatchCore vs. PaDiM) | ⏳ |
| 3 | Layer 1 baseline, first 3 categories | ⏳ |
| 4 | Layer 1 completion (5 categories) + pixel-AUROC + debugging buffer | ⏳ |
| 5 | Layer 2 — root-cause clustering | ⏳ |
| 6 | Cluster validation against ground-truth defect labels | ⏳ |
| 7 | Layer 3 — cross-category transfer + threshold analysis | ⏳ |
| 8 | Visualizations, write-up, README, polish, buffer | ⏳ |

**Week 1 deliverables:**
- `src/data/mvtec_index.py`: torch-free index of every image (split, binary label, defect
  subtype, mask path), plus the official per-folder image counts used to verify downloads.
  It is the single source of ground-truth subtype labels for Layer 2 validation.
- `src/data/download_mvtec.py`: extraction that refuses path-traversal and symlink members,
  works with the full archive or per-category archives, and has a `--validate-only` mode that
  checks the train split is clean, every defect has a mask, and image counts match the release.
- `src/data/eda.py` + `notebooks/01_eda.ipynb`: split and subtype counts, subtype imbalance,
  resolution and colour mode, per-channel intensity stats vs. ImageNet, defect-mask area and
  blob counts, plus per-subtype sample grids with mask overlays.
- `tests/test_dataset.py`: 17 unit tests on a synthetic MVTec-shaped fixture (no dataset needed).
- `.github/workflows/ci.yml`: flake8, black --check and pytest on a lightweight
  dependency set (`requirements-ci.txt`).

## Future work

- Extend cross-category transfer to a rotating held-out set (all 5
  categories held out in turn) to get a distribution of transfer
  performance rather than a single data point.
- Compare KMeans/HDBSCAN clustering against a supervised few-shot
  classifier on the same embeddings, as an upper-bound reference.
- Explore whether combining pixel-level anomaly maps (not just
  image-level embeddings) into the clustering step improves ARI on
  texture categories.

## Acknowledgments & citations

- Dataset: Bergmann, P. et al., *"MVTec AD — A Comprehensive Real-World
  Dataset for Unsupervised Anomaly Detection,"* CVPR 2019.
- Method reference: Roth, K. et al., *"Towards Total Recall in Industrial
  Anomaly Detection,"* CVPR 2022 (PatchCore).
- Library: [`anomalib`](https://github.com/openvinotoolkit/anomalib), Intel
  OpenVINO Toolkit — PatchCore/PaDiM implementations used and extended here
  rather than reimplemented from scratch.

## License

Code in this repository is released under the MIT License — see
[`LICENSE`](LICENSE). The MVTec AD dataset itself is **not** covered by this
license and remains subject to its own non-commercial research license from
MVTec Software GmbH.
