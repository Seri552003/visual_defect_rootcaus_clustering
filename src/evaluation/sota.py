"""
Published reference numbers, used only to put this implementation's results in
context (README: "benchmarked against published PatchCore SOTA").

PatchCore: Roth et al., "Towards Total Recall in Industrial Anomaly Detection",
CVPR 2022 — per-category image AUROC (Table S1) and pixel AUROC (Table S2) for
PatchCore with WideResNet-50, 224x224 inputs. Values are rounded to 3 decimals;
double-check against the paper's supplementary tables before quoting them.
"""

PATCHCORE_PUBLISHED = {
    # category: (image AUROC, pixel AUROC)
    "bottle": (1.000, 0.986),
    "screw": (0.981, 0.994),
    "metal_nut": (1.000, 0.984),
    "carpet": (0.987, 0.990),
    "tile": (0.987, 0.956),
}

SOURCE = "Roth et al., CVPR 2022 (PatchCore, WRN-50, 224px)"
