"""
run_clustering.py

Layer 2 — root-cause clustering of detected defects, validated against
MVTec AD's ground-truth defect subtypes.

For every category (using cached Layer 1 predictions):

1. keep defective test images the detector flagged at the operating point,
2. take their patch-pooled embeddings (4 modes, see anomaly_detector.py),
3. L2-normalise + PCA, then cluster with KMeans (oracle k and silhouette k)
   and HDBSCAN,
4. score against ground-truth subtypes: ARI, NMI, purity, matched accuracy.

The full grid is written out as an ablation; the configured setting
(`clustering:` in configs/base_config.yaml) is reported as the primary result.

Usage:
    python -m src.clustering.run_clustering
    python -m src.clustering.run_clustering --categories screw tile --embedding residual_topk
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.clustering.cluster import run_clustering
from src.clustering.embed_extraction import EmbeddingProjector, get_embeddings, select_defects
from src.clustering.validate_clusters import contingency, validate
from src.data.mvtec_index import CATEGORIES, CATEGORY_TYPE
from src.evaluation.threshold_analysis import calibrate_on_normals, select_operating_point
from src.models.anomaly_detector import EMBEDDING_MODES, Prediction
from src.pipeline import run_detection
from src.utils.config import category_config
from src.utils.visualization import plot_cluster_projection, plot_contingency, project_2d

PRIMARY_COLS = ["category", "n", "n_true_subtypes", "n_clusters", "ari", "purity", "nmi",
                "matched_accuracy"]  # fmt: skip
SETTINGS = (("kmeans", "oracle"), ("kmeans", "silhouette"), ("hdbscan", "-"))


def flag_threshold(cfg: dict, test: Prediction, calib: Prediction) -> float | None:
    """Image threshold deciding which defects were 'caught' (and therefore clustered)."""
    rule = cfg["clustering"].get("flag_threshold", "calibrated")
    budget = cfg["evaluation"]["fpr_budget"]
    if rule == "calibrated":
        return calibrate_on_normals(calib.image_scores, budget)
    if rule == "test_pr":
        return select_operating_point(test.labels, test.image_scores, budget).threshold
    if rule == "none":
        return None
    raise ValueError(f"Unknown clustering.flag_threshold {rule!r}")


def cluster_and_validate(
    x: np.ndarray,
    true: np.ndarray,
    ccfg: dict,
    method: str,
    k_selection: str,
    projector: EmbeddingProjector | None = None,
    seed: int = 42,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Project, cluster and validate one embedding matrix. Returns (metrics, labels, z)."""
    if projector is None:
        projector = EmbeddingProjector(ccfg.get("pca_dim", 32), seed).fit(x)
    z = projector.transform(x)
    res = run_clustering(
        z,
        method=method,
        k=len(set(true)),
        k_selection=k_selection,
        k_range=tuple(ccfg.get("k_range", (2, 8))),
        min_cluster_size=ccfg.get("hdbscan_min_cluster_size", 5),
        seed=seed,
    )
    return validate(true, res.labels), res.labels, z


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument("--method", default="patchcore", choices=["patchcore", "padim"])
    p.add_argument("--embedding", default=None, choices=EMBEDDING_MODES)
    p.add_argument("--results", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    ov: dict = {"model": {"method": args.method}}
    if args.results:
        ov["paths"] = {"results": str(args.results), "cache": str(args.results / "cache")}
    if args.data_root:
        ov["data"] = {"root": str(args.data_root)}
    if args.embedding:
        ov["clustering"] = {"embedding": args.embedding}

    rows, primary_rows = [], []
    results_dir = None
    for cat in args.categories:
        cfg = category_config(cat, ov)
        ccfg, seed = cfg["clustering"], cfg.get("seed", 42)
        results_dir = Path(cfg["paths"]["results"])
        test, calib = run_detection(cfg, device=args.device, verbose=False)
        thr = flag_threshold(cfg, test, calib)
        idx = select_defects(test, thr, ccfg.get("only_true_positives", True))
        true = test.defect_types[idx]
        n_def = int((test.labels == 1).sum())
        print(f"\n=== {cat}: clustering {len(idx)}/{n_def} caught defects, "
              f"{len(set(true))} GT subtypes ===")  # fmt: skip
        if len(idx) < 3:
            print("  too few caught defects to cluster — skipped")
            continue

        primary_key = (ccfg["embedding"], "kmeans", ccfg.get("k_selection", "oracle"))
        for mode in EMBEDDING_MODES:
            x = get_embeddings(test, mode, idx)
            for method, ksel in SETTINGS:
                m, labels, z = cluster_and_validate(x, true, ccfg, method, ksel, seed=seed)
                row = {"category": cat, "category_type": CATEGORY_TYPE.get(cat, "unknown"),
                       "embedding": mode, "cluster_method": method, "k_selection": ksel,
                       "n_defects_total": n_def, **m}  # fmt: skip
                rows.append(row)
                if (mode, method, ksel) == primary_key:
                    primary_rows.append(row)
                    _write_reports(results_dir, cat, true, labels, z, m, mode, seed)
                    print(f"  PRIMARY [{mode} / kmeans-{ksel}] ARI {m['ari']:.3f} "
                          f"purity {m['purity']:.3f} NMI {m['nmi']:.3f}")  # fmt: skip

    df = pd.DataFrame(rows)
    prim = pd.DataFrame(primary_rows)
    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(metrics_dir / f"clustering_ablation_{args.method}.csv", index=False)
    prim.to_csv(metrics_dir / f"clustering_primary_{args.method}.csv", index=False)

    ablation = (
        df.groupby(["embedding", "cluster_method", "k_selection"])[["ari", "nmi", "purity"]]
        .mean()
        .reset_index()
        .sort_values("ari", ascending=False)
    )
    summary = {
        "primary_setting": {
            "embedding": primary_key[0],
            "cluster_method": primary_key[1],
            "k_selection": primary_key[2],
            "flag_threshold": ccfg.get("flag_threshold", "calibrated"),
        },
        "mean_ari": float(prim["ari"].mean()) if len(prim) else None,
        "mean_purity": float(prim["purity"].mean()) if len(prim) else None,
        "mean_nmi": float(prim["nmi"].mean()) if len(prim) else None,
        "per_category": prim[PRIMARY_COLS].to_dict(orient="records") if len(prim) else [],
        "ablation_mean_over_categories": ablation.to_dict(orient="records"),
    }
    with open(metrics_dir / f"clustering_summary_{args.method}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nAblation (mean over categories):")
    print(ablation.round(3).to_string(index=False))
    if len(prim):
        print(f"\nPRIMARY mean ARI {summary['mean_ari']:.3f}, mean purity "
              f"{summary['mean_purity']:.3f}")  # fmt: skip
    return summary


def _write_reports(results_dir: Path, cat, true, labels, z, metrics, mode, seed) -> None:
    rep = results_dir / "cluster_reports"
    rep.mkdir(parents=True, exist_ok=True)
    table = contingency(true, labels)
    table.to_csv(rep / f"{cat}_contingency.csv")
    plot_contingency(
        table,
        rep / f"{cat}_contingency.png",
        title=f"{cat}: ARI {metrics['ari']:.2f}, purity {metrics['purity']:.2f}",
    )
    x2d = project_2d(z, "umap", seed)
    plot_cluster_projection(x2d, true, labels,
                            results_dir / "figures" / "clusters" / f"{cat}_{mode}.png",
                            title=f"{cat} — {mode} embeddings")  # fmt: skip


if __name__ == "__main__":
    main()
