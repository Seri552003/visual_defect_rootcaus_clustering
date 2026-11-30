"""
mvtec_index.py

Filesystem index of an MVTec AD download: one row per image, with its split,
binary label, defect-subtype label and (for defective test images) the path to
its pixel-level ground-truth mask.

This is deliberately torch-free. It is the single source of truth for "which
image has which ground-truth label", used by:

  * the Week 1 EDA (`src/data/eda.py`, `notebooks/01_eda.ipynb`),
  * download validation (`src/data/download_mvtec.py`),
  * the Week 2 PyTorch dataset wrapper (`src/data/dataset.py`),
  * the Week 6 cluster validation, where `defect_type` is the ground truth
    the unsupervised clusters are scored against (ARI / purity).

Expected MVTec AD layout per category::

    <root>/<category>/train/good/*.png
    <root>/<category>/test/<good|defect_type>/*.png
    <root>/<category>/ground_truth/<defect_type>/<stem>_mask.png
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

GOOD = "good"
IMAGE_EXTENSIONS = (".png",)

# Categories used in this project. `bottle` is the held-out category for the
# cross-category transfer experiment (see README).
CATEGORIES: tuple[str, ...] = ("screw", "metal_nut", "bottle", "carpet", "tile")
HELD_OUT_CATEGORY = "bottle"

CATEGORY_TYPE: dict[str, str] = {
    "screw": "object",
    "metal_nut": "object",
    "bottle": "object",
    "carpet": "texture",
    "tile": "texture",
}

# Reference image counts from the official MVTec AD release (Bergmann et al.,
# CVPR 2019). Used to verify a local download is complete and unmodified.
# Format: {category: {"train/good": n, "test/<subtype>": n, ...}}
REFERENCE_COUNTS: dict[str, dict[str, int]] = {
    "bottle": {
        "train/good": 209,
        "test/good": 20,
        "test/broken_large": 20,
        "test/broken_small": 22,
        "test/contamination": 21,
    },
    "screw": {
        "train/good": 320,
        "test/good": 41,
        "test/manipulated_front": 24,
        "test/scratch_head": 24,
        "test/scratch_neck": 25,
        "test/thread_side": 23,
        "test/thread_top": 23,
    },
    "metal_nut": {
        "train/good": 220,
        "test/good": 22,
        "test/bent": 25,
        "test/color": 22,
        "test/flip": 23,
        "test/scratch": 23,
    },
    "carpet": {
        "train/good": 280,
        "test/good": 28,
        "test/color": 19,
        "test/cut": 17,
        "test/hole": 17,
        "test/metal_contamination": 17,
        "test/thread": 19,
    },
    "tile": {
        "train/good": 230,
        "test/good": 33,
        "test/crack": 17,
        "test/glue_strip": 18,
        "test/gray_stroke": 16,
        "test/oil": 18,
        "test/rough": 15,
    },
}

INDEX_COLUMNS = [
    "category",
    "category_type",
    "split",
    "defect_type",
    "label",
    "image_path",
    "mask_path",
]


@dataclass(frozen=True)
class CountMismatch:
    category: str
    group: str  # e.g. "test/scratch"
    expected: int
    found: int


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def mask_path_for(image_path: Path, category_root: Path, defect_type: str) -> Path:
    """Ground-truth mask path for a defective test image (MVTec naming: `000_mask.png`)."""
    return category_root / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"


def build_category_index(root: Path | str, category: str) -> pd.DataFrame:
    """Index every image of a single category. Raises if the category folder is missing."""
    category_root = Path(root) / category
    if not category_root.is_dir():
        raise FileNotFoundError(f"Category folder not found: {category_root}")

    rows: list[dict] = []
    for split in ("train", "test"):
        split_dir = category_root / split
        if not split_dir.is_dir():
            continue
        for subdir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            defect_type = subdir.name
            is_defect = defect_type != GOOD
            if split == "train" and is_defect:
                # MVTec train split is defect-free by construction; anything else
                # here would silently contaminate the one-class memory bank.
                raise ValueError(f"Unexpected non-'good' folder in train split: {subdir}")
            for img in _list_images(subdir):
                mask = mask_path_for(img, category_root, defect_type) if is_defect else None
                rows.append(
                    {
                        "category": category,
                        "category_type": CATEGORY_TYPE.get(category, "unknown"),
                        "split": split,
                        "defect_type": defect_type,
                        "label": int(is_defect),
                        "image_path": str(img),
                        "mask_path": str(mask) if mask is not None and mask.exists() else None,
                    }
                )
    return pd.DataFrame(rows, columns=INDEX_COLUMNS)


def build_index(root: Path | str, categories: Iterable[str] = CATEGORIES) -> pd.DataFrame:
    """Index every image of every requested category into one DataFrame."""
    frames = [build_category_index(root, c) for c in categories]
    if not frames:
        return pd.DataFrame(columns=INDEX_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def count_table(index: pd.DataFrame) -> pd.DataFrame:
    """Long-format counts: category / split / defect_type / n_images."""
    return (
        index.groupby(["category", "split", "defect_type"], sort=True)
        .size()
        .rename("n_images")
        .reset_index()
    )


def missing_masks(index: pd.DataFrame) -> pd.DataFrame:
    """Defective test images with no ground-truth mask on disk."""
    return index[(index["label"] == 1) & index["mask_path"].isna()]


def validate_against_reference(
    index: pd.DataFrame,
    reference: dict[str, dict[str, int]] = REFERENCE_COUNTS,
) -> list[CountMismatch]:
    """Compare per-folder image counts with the official release counts.

    Only categories present in `index` and in `reference` are checked. Returns
    an empty list when everything matches.
    """
    counts = count_table(index)
    found = {
        (r.category, f"{r.split}/{r.defect_type}"): int(r.n_images)
        for r in counts.itertuples(index=False)
    }
    mismatches: list[CountMismatch] = []
    for category in sorted(set(index["category"]) & set(reference)):
        expected_groups = reference[category]
        found_groups = {g for (c, g) in found if c == category}
        for group in sorted(set(expected_groups) | found_groups):
            exp = expected_groups.get(group, 0)
            got = found.get((category, group), 0)
            if exp != got:
                mismatches.append(CountMismatch(category, group, exp, got))
    return mismatches


def defect_types(index: pd.DataFrame, category: str) -> list[str]:
    """Sorted defect-subtype labels (excluding 'good') for one category."""
    sub = index[(index["category"] == category) & (index["label"] == 1)]
    return sorted(sub["defect_type"].unique().tolist())
