"""
eda.py

Week 1 exploratory data analysis for the MVTec AD categories used in this
project. Produces the tables and figures behind `notebooks/01_eda.ipynb`.

What it measures, and why it matters for later layers:

* **Split / subtype counts** — how many defect subtypes each category has and
  how balanced they are. This sets the "true k" for KMeans in Layer 2 and
  bounds how meaningful ARI/purity can be on small, imbalanced subtypes.
* **Image properties** — resolution and colour mode (e.g. `screw` is
  grayscale), which drives preprocessing choices in the Week 2 data pipeline.
* **Per-channel intensity statistics** — compared with ImageNet statistics
  used to normalise the frozen WideResNet-50 backbone.
* **Defect-mask area** — the fraction of the image a defect occupies. Small
  defects are the case where image-level scores depend on a single patch, and
  where image embeddings for clustering get dominated by normal background.

Usage:
    python -m src.data.eda --root data/mvtec_ad --out results
    python -m src.data.eda --root data/mvtec_ad --categories screw tile --max-images 50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

if __package__ in (None, ""):  # allow `python src/data/eda.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.mvtec_index import (  # noqa: E402
    CATEGORIES,
    REFERENCE_COUNTS,
    build_index,
    count_table,
    missing_masks,
    validate_against_reference,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def category_summary(index: pd.DataFrame) -> pd.DataFrame:
    """One row per category: split sizes, number of subtypes and subtype imbalance."""
    rows = []
    for category, sub in index.groupby("category", sort=False):
        train = sub[sub["split"] == "train"]
        test = sub[sub["split"] == "test"]
        defects = test[test["label"] == 1]
        per_type = defects["defect_type"].value_counts()
        rows.append(
            {
                "category": category,
                "category_type": sub["category_type"].iloc[0],
                "n_train_good": len(train),
                "n_test_good": int((test["label"] == 0).sum()),
                "n_test_defect": len(defects),
                "n_defect_subtypes": int(per_type.size),
                "test_defect_ratio": round(len(defects) / max(len(test), 1), 3),
                "min_subtype_size": int(per_type.min()) if per_type.size else 0,
                "max_subtype_size": int(per_type.max()) if per_type.size else 0,
                # max/min ratio: 1.0 means perfectly balanced subtypes.
                "subtype_imbalance": (
                    round(float(per_type.max() / per_type.min()), 2) if per_type.size else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def image_properties(index: pd.DataFrame) -> pd.DataFrame:
    """Width / height / PIL mode for every image (header-only read, cheap)."""
    records = []
    for row in index.itertuples(index=False):
        with Image.open(row.image_path) as im:
            w, h = im.size
            mode = im.mode
        records.append(
            {
                "category": row.category,
                "split": row.split,
                "defect_type": row.defect_type,
                "image_path": row.image_path,
                "width": w,
                "height": h,
                "mode": mode,
            }
        )
    return pd.DataFrame(records)


def resolution_summary(props: pd.DataFrame) -> pd.DataFrame:
    """Distinct resolutions and colour modes per category."""
    props = props.assign(resolution=props["width"].astype(str) + "x" + props["height"].astype(str))
    return (
        props.groupby("category", sort=False)
        .agg(
            resolutions=("resolution", lambda s: sorted(set(s))),
            modes=("mode", lambda s: sorted(set(s))),
            n_images=("image_path", "size"),
        )
        .reset_index()
    )


def _load_rgb_float(path: str, size: int | None) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size is not None:
            im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32) / 255.0


def channel_statistics(
    index: pd.DataFrame,
    max_images: int | None = 64,
    resize: int | None = 256,
    seed: int = 42,
) -> pd.DataFrame:
    """Per-category RGB mean/std over (a sample of) the defect-free training images.

    Grayscale images are replicated to 3 channels, matching how they will be fed
    to an ImageNet-pretrained backbone.
    """
    rows = []
    train = index[index["split"] == "train"]
    for category, sub in train.groupby("category", sort=False):
        if max_images is not None and len(sub) > max_images:
            sub = sub.sample(n=max_images, random_state=seed)
        pix_sum = np.zeros(3, dtype=np.float64)
        pix_sq = np.zeros(3, dtype=np.float64)
        n_pix = 0
        for p in sub["image_path"]:
            arr = _load_rgb_float(p, resize).reshape(-1, 3)
            pix_sum += arr.sum(axis=0)
            pix_sq += (arr.astype(np.float64) ** 2).sum(axis=0)
            n_pix += arr.shape[0]
        mean = pix_sum / n_pix
        std = np.sqrt(np.maximum(pix_sq / n_pix - mean**2, 0.0))
        row = {"category": category, "n_images_sampled": len(sub)}
        for i, ch in enumerate("rgb"):
            row[f"mean_{ch}"] = round(float(mean[i]), 4)
            row[f"std_{ch}"] = round(float(std[i]), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def _connected_components(binary: np.ndarray) -> int:
    """Count 4-connected foreground components (iterative flood fill, no scipy needed)."""
    visited = np.zeros_like(binary, dtype=bool)
    h, w = binary.shape
    n = 0
    ys, xs = np.nonzero(binary)
    for y0, x0 in zip(ys, xs):
        if visited[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        visited[y0, x0] = True
        while stack:
            y, x = stack.pop()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
    return n


def mask_statistics(index: pd.DataFrame, cc_resize: int = 128) -> pd.DataFrame:
    """Defect area fraction, bounding-box fraction and blob count per ground-truth mask."""
    defects = index[(index["label"] == 1) & index["mask_path"].notna()]
    records = []
    for row in defects.itertuples(index=False):
        with Image.open(row.mask_path) as m:
            m = m.convert("L")
            full = np.asarray(m) > 127
            small = np.asarray(m.resize((cc_resize, cc_resize), Image.NEAREST)) > 127
        area = float(full.mean())
        if full.any():
            ys, xs = np.nonzero(full)
            bbox = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1) / full.size
        else:
            bbox = 0.0
        records.append(
            {
                "category": row.category,
                "defect_type": row.defect_type,
                "mask_path": row.mask_path,
                "area_fraction": area,
                "bbox_fraction": float(bbox),
                "n_components": _connected_components(small),
            }
        )
    return pd.DataFrame(records)


def mask_summary(mask_stats: pd.DataFrame) -> pd.DataFrame:
    """Median / quartiles of defect area per category and subtype."""
    if mask_stats.empty:
        return pd.DataFrame()
    g = mask_stats.groupby(["category", "defect_type"])
    out = g["area_fraction"].describe(percentiles=[0.25, 0.5, 0.75])
    out = out[["count", "min", "25%", "50%", "75%", "max"]]
    out["median_components"] = g["n_components"].median()
    return out.reset_index()


# --------------------------------------------------------------------------- #
# Figures (matplotlib imported lazily so the tables work headless / in CI)
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_split_counts(summary: pd.DataFrame, out_path: Path) -> Path:
    plt = _plt()
    cats = summary["category"].tolist()
    x = np.arange(len(cats))
    width = 0.27
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width, summary["n_train_good"], width, label="train / good", color="#4C72B0")
    ax.bar(x, summary["n_test_good"], width, label="test / good", color="#55A868")
    ax.bar(x + width, summary["n_test_defect"], width, label="test / defect", color="#C44E52")
    ax.set_xticks(x, [f"{c}\n({t})" for c, t in zip(cats, summary["category_type"])])
    ax.set_ylabel("images")
    ax.set_title("MVTec AD — images per split")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_defect_subtypes(index: pd.DataFrame, out_path: Path) -> Path:
    plt = _plt()
    defects = index[index["label"] == 1]
    cats = list(dict.fromkeys(defects["category"]))
    fig, axes = plt.subplots(1, max(len(cats), 1), figsize=(3.2 * max(len(cats), 1), 3.6))
    axes = np.atleast_1d(axes)
    for ax, cat in zip(axes, cats):
        vc = defects[defects["category"] == cat]["defect_type"].value_counts().sort_values()
        ax.barh(vc.index, vc.values, color="#C44E52")
        ax.set_title(cat)
        ax.set_xlabel("test images")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Ground-truth defect subtypes (Layer 2 clustering targets)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_mask_area(mask_stats: pd.DataFrame, out_path: Path) -> Path:
    plt = _plt()
    cats = list(dict.fromkeys(mask_stats["category"]))
    data = [mask_stats.loc[mask_stats["category"] == c, "area_fraction"] * 100 for c in cats]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, showfliers=True)
    ax.set_xticks(range(1, len(cats) + 1), cats)
    ax.set_yscale("log")
    ax.set_ylabel("defect area (% of image, log scale)")
    ax.set_title("Ground-truth defect size per category")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_sample_grid(
    index: pd.DataFrame,
    category: str,
    out_path: Path,
    n_per_type: int = 3,
    seed: int = 42,
    thumb: int = 224,
) -> Path:
    """One row per class (good + each defect subtype); defect masks drawn as red overlay."""
    plt = _plt()
    sub = index[(index["category"] == category) & (index["split"] == "test")]
    types = ["good"] + sorted(t for t in sub["defect_type"].unique() if t != "good")
    fig, axes = plt.subplots(
        len(types), n_per_type, figsize=(2.2 * n_per_type, 2.2 * len(types)), squeeze=False
    )
    for r, dtype in enumerate(types):
        rows = sub[sub["defect_type"] == dtype]
        rows = rows.sample(n=min(n_per_type, len(rows)), random_state=seed)
        for c in range(n_per_type):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(rows):
                continue
            rec = rows.iloc[c]
            img = _load_rgb_float(rec["image_path"], thumb)
            ax.imshow(img)
            if isinstance(rec["mask_path"], str):
                with Image.open(rec["mask_path"]) as m:
                    mask = np.asarray(m.convert("L").resize((thumb, thumb), Image.NEAREST)) > 127
                overlay = np.zeros((thumb, thumb, 4), dtype=np.float32)
                overlay[mask] = (1.0, 0.0, 0.0, 0.45)
                ax.imshow(overlay)
            if c == 0:
                ax.set_title(dtype, loc="left", fontsize=9)
    fig.suptitle(f"{category} — test samples (red = ground-truth defect mask)", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_eda(
    root: Path | str,
    out_dir: Path | str = "results",
    categories: Iterable[str] = CATEGORIES,
    max_images: int | None = 64,
    make_figures: bool = True,
) -> dict:
    """Run the full EDA, write CSV/JSON/PNG outputs, and return the summary dict."""
    root, out_dir = Path(root), Path(out_dir)
    metrics_dir = out_dir / "metrics"
    fig_dir = out_dir / "figures" / "eda"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    index = build_index(root, categories)
    counts = count_table(index)
    summary = category_summary(index)
    props = image_properties(index)
    res = resolution_summary(props)
    chans = channel_statistics(index, max_images=max_images)
    masks = mask_statistics(index)
    mask_sum = mask_summary(masks)
    mismatches = validate_against_reference(index)
    no_mask = missing_masks(index)

    index.to_csv(metrics_dir / "eda_index.csv", index=False)
    counts.to_csv(metrics_dir / "eda_counts.csv", index=False)
    summary.to_csv(metrics_dir / "eda_category_summary.csv", index=False)
    props.to_csv(metrics_dir / "eda_image_properties.csv", index=False)
    chans.to_csv(metrics_dir / "eda_channel_stats.csv", index=False)
    masks.to_csv(metrics_dir / "eda_mask_stats.csv", index=False)
    mask_sum.to_csv(metrics_dir / "eda_mask_summary.csv", index=False)

    result = {
        "dataset_root": str(root),
        "categories": list(dict.fromkeys(index["category"])),
        "n_images": int(len(index)),
        "category_summary": summary.to_dict(orient="records"),
        "resolutions": {
            r.category: {"resolutions": r.resolutions, "modes": r.modes}
            for r in res.itertuples(index=False)
        },
        "channel_stats": chans.to_dict(orient="records"),
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
        "median_defect_area_pct": (
            masks.groupby("category")["area_fraction"].median().mul(100).round(3).to_dict()
            if not masks.empty
            else {}
        ),
        "n_defects_missing_mask": int(len(no_mask)),
        "count_mismatches_vs_reference": [m.__dict__ for m in mismatches],
        "reference_checked": sorted(set(index["category"]) & set(REFERENCE_COUNTS)),
    }
    with open(metrics_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    if make_figures:
        plot_split_counts(summary, fig_dir / "split_counts.png")
        plot_defect_subtypes(index, fig_dir / "defect_subtypes.png")
        if not masks.empty:
            plot_mask_area(masks, fig_dir / "defect_area.png")
        for cat in result["categories"]:
            plot_sample_grid(index, cat, fig_dir / f"samples_{cat}.png")

    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Week 1 EDA over MVTec AD categories.")
    p.add_argument("--root", type=Path, default=Path("data/mvtec_ad"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument(
        "--max-images",
        type=int,
        default=64,
        help="Train images sampled per category for channel stats (-1 = all).",
    )
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = run_eda(
        args.root,
        args.out,
        args.categories,
        max_images=None if args.max_images < 0 else args.max_images,
        make_figures=not args.no_figures,
    )
    summary = pd.DataFrame(result["category_summary"])
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(summary.to_string(index=False))
    print("\nMedian defect area (% of image):", result["median_defect_area_pct"])
    if result["count_mismatches_vs_reference"]:
        print("\nWARNING: counts differ from the official release:")
        for m in result["count_mismatches_vs_reference"]:
            print(f"  {m}")
    print(f"\nOutputs written under {args.out}/metrics and {args.out}/figures/eda")


if __name__ == "__main__":
    main()
