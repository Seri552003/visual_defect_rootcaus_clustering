# Dataset — MVTec AD

This project uses the **MVTec Anomaly Detection (MVTec AD)** dataset. It is
**not included in this repository** — it's ~4.9GB and is licensed for
**non-commercial research use only**, so it can't be redistributed here.

## 1. Download

1. Go to the official dataset page:
   https://www.mvtec.com/company/research/datasets/mvtec-ad
2. Register (free) and accept the research-use license.
3. Download either the full archive or the individual category archives for:
   `screw`, `metal_nut`, `bottle`, `carpet`, `tile`.

Alternatively, once you have accepted the license, use the helper script:

```bash
python -m src.data.download_mvtec --archive /path/to/mvtec_anomaly_detection.tar.xz \
    --categories screw metal_nut bottle carpet tile --dest data/mvtec_ad
```

(The script expects either a direct download URL or a locally-downloaded
archive path — see `--help` for options, since MVTec's download requires an
authenticated session from registration.)

## 2. Expected folder layout

After extraction, `data/mvtec_ad/` should look like:

```
data/mvtec_ad/
├── screw/
│   ├── train/
│   │   └── good/                  # defect-free images only
│   ├── test/
│   │   ├── good/
│   │   ├── manipulated_front/     # example defect subtype
│   │   └── scratch_head/          # example defect subtype
│   └── ground_truth/
│       ├── manipulated_front/     # pixel-level defect masks
│       └── scratch_head/
├── metal_nut/
│   └── ... (same structure)
├── bottle/
│   └── ... (same structure)
├── carpet/
│   └── ... (same structure)
└── tile/
    └── ... (same structure)
```

The subfolder names under `test/` and `ground_truth/` **are** the defect
subtype labels used for the Layer 2 clustering-validation step (e.g.
`scratch`, `crack`, `contamination`, `bent`, `hole` — the exact names vary
per category). `src/data/dataset.py` parses these subfolder names directly
as ground-truth labels; no additional annotation step is required.

## 3. License note

MVTec AD is provided by MVTec Software GmbH for **non-commercial research
purposes only**. See the dataset page for full license terms. This project's
own MIT license (see repository root `LICENSE`) covers the code in this repo
only, not the dataset.
