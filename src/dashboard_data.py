"""
dashboard_data.py

Collects everything the dashboards show into small, committable files, so the
Streamlit app and the static GitHub Pages site never need PyTorch, the dataset
or the multi-hundred-MB prediction cache.

Writes:
  results/dashboard/scores_<method>.csv    per-image anomaly scores (test + calibration)
  results/dashboard/clusters_<method>.csv  2-D cluster coordinates, in-distribution + transfer
  results/dashboard/dashboard.json         every metric the dashboards display
  docs/data.js                             the same JSON as `window.DASHBOARD = {...}`
  docs/assets/*.png                        figures used by the static site

The two CSVs need the prediction cache (results/cache/, created by
run_baseline). Without it they are skipped and the dashboards fall back to the
static figures.

Usage:
    python -m src.dashboard_data
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _clean(obj):
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    return obj


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _records(path: Path) -> list[dict] | None:
    return pd.read_csv(path).to_dict(orient="records") if path.exists() else None


def relative_image_name(path: str) -> str:
    """Last four path parts with forward slashes, from a Windows or POSIX path.

    'C:\\...\\mvtec_ad\\screw\\test\\scratch_head\\003.png' -> 'screw/test/scratch_head/003.png'
    """
    parts = PureWindowsPath(str(path)).parts  # handles both / and \\ separators
    return "/".join(parts[-4:])


def contingency_tables(reports: Path) -> dict:
    out = {}
    for csv in sorted(reports.glob("*_contingency.csv")):
        df = pd.read_csv(csv, index_col=0)
        out[csv.stem.replace("_contingency", "")] = {
            "subtypes": [str(i) for i in df.index],
            "clusters": [str(c) for c in df.columns],
            "counts": df.values.astype(int).tolist(),
        }
    return out


# --------------------------------------------------------------------------- #
# Cache-derived data (optional)
# --------------------------------------------------------------------------- #
def _cache_ready(cfg: dict) -> bool:
    from src.pipeline import cache_dir

    d = cache_dir(cfg)
    return (d / "test.npz").exists() and (d / "calib.npz").exists()


def export_scores(categories: list[str], overrides: dict) -> pd.DataFrame | None:
    from src.models.anomaly_detector import Prediction
    from src.pipeline import cache_dir
    from src.utils.config import category_config

    rows = []
    for cat in categories:
        cfg = category_config(cat, overrides)
        if not _cache_ready(cfg):
            print(f"  [skip] no cached predictions for {cat}")
            continue
        for split in ("test", "calib"):
            pred = Prediction.load(cache_dir(cfg) / f"{split}.npz")
            for i in range(len(pred.labels)):
                rows.append({
                    "category": cat,
                    "split": split,
                    "image": relative_image_name(pred.image_paths[i]),
                    "defect_type": str(pred.defect_types[i]),
                    "label": int(pred.labels[i]),
                    "score": round(float(pred.image_scores[i]), 5),
                })  # fmt: skip
    return pd.DataFrame(rows) if rows else None


def export_clusters(categories: list[str], overrides: dict, transfer: dict | None):
    """Recompute the primary clustering (same seeds/settings as the runners) with 2-D coords."""
    from src.clustering.embed_extraction import get_embeddings, select_defects
    from src.clustering.run_clustering import cluster_and_validate, flag_threshold
    from src.pipeline import run_detection
    from src.utils.config import category_config
    from src.utils.visualization import project_2d

    rows = []

    def add(view, cat, pred, idx, labels, z, seed):
        xy = project_2d(z, "umap", seed)
        for j, i in enumerate(idx):
            rows.append({
                "view": view,
                "category": cat,
                "image": relative_image_name(pred.image_paths[i]),
                "defect_type": str(pred.defect_types[i]),
                "cluster": int(labels[j]),
                "x": round(float(xy[j, 0]), 4),
                "y": round(float(xy[j, 1]), 4),
            })  # fmt: skip

    for cat in categories:
        cfg = category_config(cat, overrides)
        if not _cache_ready(cfg):
            continue
        ccfg, seed = cfg["clustering"], cfg.get("seed", 42)
        test, calib = run_detection(cfg, verbose=False)
        idx = select_defects(test, flag_threshold(cfg, test, calib),
                             ccfg.get("only_true_positives", True))  # fmt: skip
        if len(idx) < 3:
            continue
        x = get_embeddings(test, ccfg["embedding"], idx)
        _, labels, z = cluster_and_validate(
            x, test.defect_types[idx], ccfg, "kmeans", ccfg.get("k_selection", "oracle"), seed=seed
        )
        add("in_distribution", cat, test, idx, labels, z, seed)

    if transfer:
        from src.transfer.cross_category_transfer import _cluster, evaluate_setting, load_caught

        cats = [*transfer["sources"], transfer["held_out"]]
        if all(_cache_ready(category_config(c, overrides)) for c in cats):
            sel = transfer["selected_on_sources"]
            seed = category_config(transfer["held_out"], overrides).get("seed", 42)
            data = {c: load_caught(c, overrides, None) for c in cats}
            projector, _ = evaluate_setting(
                data, transfer["sources"], sel["embedding"], int(sel["pca_dim"]),
                sel["k_selection"], seed,
            )  # fmt: skip
            t = data[transfer["held_out"]]
            z = projector.transform(get_embeddings(t["test"], sel["embedding"], t["idx"]))
            _, labels = _cluster(z, t["true"], t["cfg"]["clustering"], sel["k_selection"], seed)
            add("transfer", transfer["held_out"], t["test"], t["idx"], labels, z, seed)
    return pd.DataFrame(rows) if rows else None


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
STATIC_FIGURES = [
    "pr_curves/pr_roc_{method}.png",
    "heatmaps/{cat}_{method}.png",
    "eda/split_counts.png",
    "eda/defect_subtypes.png",
    "eda/defect_area.png",
    "eda/samples_{cat}.png",
    "clusters/{cat}_{embedding}.png",
    "clusters/transfer_{held_out}.png",
]


def save_web_image(src: Path, dst: Path, max_width: int = 1600) -> None:
    """Downscaled WebP copy of a figure (the originals stay full-size in results/)."""
    from PIL import Image

    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.width > max_width:
            im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
        im.save(dst, "WEBP", quality=82, method=6)


def copy_figures(results: Path, docs: Path, categories, method, embedding, held_out) -> list[str]:
    assets = docs / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    copied = []
    for pattern in STATIC_FIGURES:
        names = {pattern.format(cat=c, method=method, embedding=embedding, held_out=held_out)
                 for c in categories}  # fmt: skip
        for name in sorted(names):
            src = results / "figures" / name
            if src.exists():
                dst = assets / (name.replace("/", "__").removesuffix(".png") + ".webp")
                save_web_image(src, dst)
                copied.append(dst.name)
    return copied


def build(results: Path, docs: Path, method: str = "patchcore", with_cache: bool = True) -> dict:
    from src.utils.config import category_config

    m = results / "metrics"
    det_summary = _read_json(m / f"detection_{method}_summary.json")
    if det_summary is None:
        raise SystemExit(f"No {m / f'detection_{method}_summary.json'} - run the pipeline first.")
    categories = det_summary["categories"]
    clu_summary = _read_json(m / f"clustering_summary_{method}.json") or {}
    transfer_files = sorted(m.glob(f"transfer_*_{method}.json"))
    transfer = _read_json(transfer_files[0]) if transfer_files else None

    overrides = {
        "model": {"method": method},
        "paths": {"results": str(results), "cache": str(results / "cache")},
    }
    embedding = (clu_summary.get("primary_setting") or {}).get(
        "embedding", category_config(categories[0])["clustering"]["embedding"]
    )

    out_dir = results / "dashboard"
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = clusters = None
    if with_cache:
        print("Exporting per-image scores ...")
        scores = export_scores(categories, overrides)
        print("Exporting cluster coordinates ...")
        clusters = export_clusters(categories, overrides, transfer)
    if scores is not None:
        scores.to_csv(out_dir / f"scores_{method}.csv", index=False)
    elif (out_dir / f"scores_{method}.csv").exists():
        scores = pd.read_csv(out_dir / f"scores_{method}.csv")
    if clusters is not None:
        clusters.to_csv(out_dir / f"clusters_{method}.csv", index=False)
    elif (out_dir / f"clusters_{method}.csv").exists():
        clusters = pd.read_csv(out_dir / f"clusters_{method}.csv")

    det_rows = pd.read_csv(m / f"detection_{method}.csv")
    keep = [c for c in det_rows.columns if not c.startswith("f1opt_")]
    data = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "method": method,
        "categories": categories,
        "detection": {"summary": det_summary, "per_category": det_rows[keep].to_dict("records")},
        "padim": _read_json(m / "detection_padim_summary.json"),
        "clustering": {
            "summary": clu_summary,
            "per_category": _records(m / f"clustering_primary_{method}.csv"),
            "ablation": _records(m / f"clustering_ablation_{method}.csv"),
        },
        "contingency": contingency_tables(results / "cluster_reports"),
        "transfer": transfer,
        "eda": {
            "category_summary": _records(m / "eda_category_summary.csv"),
            "mask_summary": _records(m / "eda_mask_summary.csv"),
        },
        "scores": scores.to_dict("records") if scores is not None else None,
        "clusters": clusters.to_dict("records") if clusters is not None else None,
    }
    data = _clean(data)
    (out_dir / "dashboard.json").write_text(json.dumps(data), encoding="utf-8")

    docs.mkdir(parents=True, exist_ok=True)
    held_out = transfer["held_out"] if transfer else "bottle"
    data["figures"] = copy_figures(results, docs, categories, method, embedding, held_out)
    (docs / "data.js").write_text(
        "// Generated by `python -m src.dashboard_data` - do not edit by hand.\n"
        f"window.DASHBOARD = {json.dumps(data, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_dir / 'dashboard.json'}, {docs / 'data.js'} and "
          f"{len(data['figures'])} figures in {docs / 'assets'}")  # fmt: skip
    print(f"  per-image scores: {'yes' if scores is not None else 'no (no cache)'}; "
          f"cluster coordinates: {'yes' if clusters is not None else 'no (no cache)'}")  # fmt: skip
    return data


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--docs", type=Path, default=Path("docs"))
    p.add_argument("--method", default="patchcore")
    p.add_argument("--no-cache", action="store_true", help="metrics only, skip cache exports")
    args = p.parse_args(argv)
    return build(args.results, args.docs, args.method, with_cache=not args.no_cache)


if __name__ == "__main__":
    main()
