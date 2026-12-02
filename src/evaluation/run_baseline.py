"""
run_baseline.py

Layer 1 (detection) + Layer 3 (operating point) for every category:

1. fit PatchCore (or PaDiM) on train/good minus a held-out calibration share,
2. score the test split -> image AUROC, pixel AUROC, AUPRO,
3. compare with published PatchCore numbers,
4. sweep the full PR/ROC curve and pick the operating point at the FPR budget
   (test-PR selection), and separately set a label-free threshold from the
   held-out normals (normal-only calibration),
5. pool confusion counts across categories into one "overall" operating point.

Usage:
    python -m src.evaluation.run_baseline                      # 5 categories, PatchCore
    python -m src.evaluation.run_baseline --method padim       # comparison run
    python -m src.evaluation.run_baseline --categories screw tile --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.mvtec_index import CATEGORIES, CATEGORY_TYPE
from src.evaluation.metrics import detection_metrics
from src.evaluation.sota import PATCHCORE_PUBLISHED, SOURCE
from src.evaluation.threshold_analysis import (
    calibrate_on_normals,
    confusion_at,
    f1_optimal_point,
    pool_operating_points,
    pr_curve,
    select_operating_point,
)
from src.pipeline import run_detection
from src.utils.config import category_config
from src.utils.visualization import plot_heatmaps, plot_pr_curves


def build_overrides(args: argparse.Namespace) -> dict:
    ov: dict = {"model": {"method": args.method}}
    if args.data_root:
        ov["data"] = {"root": str(args.data_root)}
    if args.results:
        ov["paths"] = {"results": str(args.results), "cache": str(Path(args.results) / "cache")}
    if args.backbone:
        ov["model"]["backbone"] = args.backbone
    if args.coreset_ratio is not None:
        ov["model"]["patchcore"] = {"coreset_ratio": args.coreset_ratio}
    if args.no_pretrained:  # tests / offline smoke runs only
        ov["model"]["pretrained"] = False
    if args.image_size:
        ov.setdefault("data", {}).update({"resize": args.image_size, "crop": args.image_size})
    return ov


def evaluate_category(cfg: dict, force: bool, device: str | None, verbose: bool) -> dict:
    cat = cfg["category"]
    budget = cfg["evaluation"]["fpr_budget"]
    test, calib = run_detection(cfg, force=force, device=device, verbose=verbose)

    m = detection_metrics(test, compute_pro=cfg["evaluation"].get("compute_pro", True))
    op_test = select_operating_point(test.labels, test.image_scores, budget)
    thr_cal = calibrate_on_normals(calib.image_scores, budget)
    op_cal = confusion_at(test.labels, test.image_scores, thr_cal)
    op_f1 = f1_optimal_point(test.labels, test.image_scores)
    pr = pr_curve(test.labels, test.image_scores)
    pub_img, pub_pix = PATCHCORE_PUBLISHED.get(cat, (np.nan, np.nan))

    return {
        "row": {
            "category": cat,
            "category_type": CATEGORY_TYPE.get(cat, "unknown"),
            "method": cfg["model"]["method"],
            **m,
            "average_precision": pr["average_precision"],
            "published_image_auroc": pub_img,
            "published_pixel_auroc": pub_pix,
            "image_auroc_gap_vs_published": m["image_auroc"] - pub_img,
            "pixel_auroc_gap_vs_published": m["pixel_auroc"] - pub_pix,
            "fpr_budget": budget,
            **{f"testpr_{k}": v for k, v in op_test.to_dict().items()},
            **{f"calib_{k}": v for k, v in op_cal.to_dict().items()},
            **{f"f1opt_{k}": v for k, v in op_f1.to_dict().items()},
        },
        "op_test": op_test,
        "op_cal": op_cal,
        "test": test,
    }


def summarize(rows: pd.DataFrame, op_tests: list, op_cals: list) -> dict:
    pooled_test = pool_operating_points(op_tests)
    pooled_cal = pool_operating_points(op_cals)
    return {
        "categories": rows["category"].tolist(),
        "mean_image_auroc": float(rows["image_auroc"].mean()),
        "mean_pixel_auroc": float(rows["pixel_auroc"].mean()),
        "mean_aupro": float(rows["aupro"].mean()) if "aupro" in rows else None,
        "mean_published_image_auroc": float(rows["published_image_auroc"].mean()),
        "mean_published_pixel_auroc": float(rows["published_pixel_auroc"].mean()),
        "fpr_budget": float(rows["fpr_budget"].iloc[0]),
        "overall_testpr_operating_point": pooled_test.to_dict(),
        "overall_calibrated_operating_point": pooled_cal.to_dict(),
        "published_reference": SOURCE,
    }


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument("--method", default="patchcore", choices=["patchcore", "padim"])
    p.add_argument("--backbone", default=None)
    p.add_argument("--coreset-ratio", type=float, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--results", type=Path, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true", help="ignore cached predictions")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="random weights (tests only)")
    p.add_argument("--image-size", type=int, default=None, help="override resize=crop (tests)")
    args = p.parse_args(argv)

    overrides = build_overrides(args)
    rows, op_tests, op_cals, curves = [], [], [], {}
    results_dir = None
    for cat in args.categories:
        cfg = category_config(cat, overrides)
        results_dir = Path(cfg["paths"]["results"])
        print(f"\n=== {cat} ({cfg['model']['method']}) ===")
        r = evaluate_category(cfg, args.force, args.device, not args.quiet)
        rows.append(r["row"])
        op_tests.append(r["op_test"])
        op_cals.append(r["op_cal"])
        curves[cat] = {
            "labels": r["test"].labels,
            "scores": r["test"].image_scores,
            "op": r["op_test"],
            "fpr_budget": cfg["evaluation"]["fpr_budget"],
        }
        heatmap_path = results_dir / "figures" / "heatmaps" / f"{cat}_{args.method}.png"
        plot_heatmaps(r["test"], heatmap_path)
        row = r["row"]
        print(
            f"image AUROC {row['image_auroc']:.3f} "
            f"(published {row['published_image_auroc']:.3f}) | "
            f"pixel AUROC {row['pixel_auroc']:.3f} | AUPRO {row.get('aupro', float('nan')):.3f}\n"
            f"@{row['fpr_budget']:.0%} FPR  test-PR: recall {row['testpr_recall']:.3f} "
            f"precision {row['testpr_precision']:.3f} | calibrated: recall "
            f"{row['calib_recall']:.3f} FPR {row['calib_fpr']:.3f}"
        )

    df = pd.DataFrame(rows)
    summary = summarize(df, op_tests, op_cals)
    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(metrics_dir / f"detection_{args.method}.csv", index=False)
    with open(metrics_dir / f"detection_{args.method}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_pr_curves(
        curves,
        results_dir / "figures" / "pr_curves" / f"pr_roc_{args.method}.png",
        title=f"{args.method}: image-level PR / ROC (dots = operating point)",
    )

    ot, oc = (
        summary["overall_testpr_operating_point"],
        summary["overall_calibrated_operating_point"],
    )
    print(
        f"\nMEAN image AUROC {summary['mean_image_auroc']:.3f} "
        f"(published {summary['mean_published_image_auroc']:.3f}), "
        f"pixel AUROC {summary['mean_pixel_auroc']:.3f}\n"
        f"OVERALL @ {summary['fpr_budget']:.0%} FPR budget — test-PR: recall {ot['recall']:.3f}, "
        f"FPR {ot['fpr']:.3f}, precision {ot['precision']:.3f}\n"
        f"OVERALL calibrated on normals — recall {oc['recall']:.3f}, FPR {oc['fpr']:.3f}, "
        f"precision {oc['precision']:.3f}"
    )
    return summary


if __name__ == "__main__":
    main()
