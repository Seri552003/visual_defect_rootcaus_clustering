"""
cross_category_transfer.py

Does the root-cause clustering pipeline transfer to a product category it was
never tuned on?

Protocol (held-out category = `bottle` by default):

1. **Source-only model selection.** On the source categories (screw, metal_nut,
   carpet, tile), grid-search the embedding mode and PCA dimension, scoring
   mean ARI against the *source* ground-truth subtypes. Target labels are
   never looked at.
2. **Fit the clustering pipeline on sources.** The L2-norm + PCA projection is
   fitted on the pooled source defect embeddings, then frozen.
3. **Apply to the held-out category with no retraining and no labels.** The
   frozen ImageNet backbone and the anomaly model see only the target's
   defect-free training images: most build the PatchCore memory bank, a
   held-out share sets the image threshold (normal-only calibration).
   Caught defects are embedded, projected with the *source* projection, and
   clustered with label-free silhouette k-selection.
4. **Score.** Only now are target ground-truth subtypes used, to compute
   ARI / purity. **Retention** = target metric / mean source metric under the
   identical (frozen) pipeline.

Usage:
    python -m src.transfer.cross_category_transfer
    python -m src.transfer.cross_category_transfer --held-out tile \
        --sources screw metal_nut carpet bottle
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.clustering.cluster import run_clustering
from src.clustering.embed_extraction import EmbeddingProjector, get_embeddings, select_defects
from src.clustering.run_clustering import flag_threshold
from src.clustering.validate_clusters import contingency, validate
from src.evaluation.metrics import image_auroc
from src.evaluation.threshold_analysis import confusion_at
from src.models.anomaly_detector import EMBEDDING_MODES
from src.pipeline import run_detection
from src.utils.config import category_config
from src.utils.visualization import plot_cluster_projection, plot_contingency, project_2d


def load_caught(cat: str, overrides: dict, device: str | None) -> dict:
    """Detection outputs + caught-defect selection for one category."""
    cfg = category_config(cat, overrides)
    test, calib = run_detection(cfg, device=device, verbose=False)
    thr = flag_threshold(cfg, test, calib)
    idx = select_defects(test, thr, cfg["clustering"].get("only_true_positives", True))
    return {"cfg": cfg, "test": test, "calib": calib, "threshold": thr, "idx": idx,
            "true": test.defect_types[idx]}  # fmt: skip


def _cluster(z: np.ndarray, true: np.ndarray, ccfg: dict, k_selection: str, seed: int):
    res = run_clustering(
        z, "kmeans", k=len(set(true)), k_selection=k_selection,
        k_range=tuple(ccfg.get("k_range", (2, 8))), seed=seed,
    )  # fmt: skip
    return validate(true, res.labels), res.labels


def evaluate_setting(data: dict, sources: list[str], mode: str, pca_dim: int, k_sel: str,
                     seed: int) -> tuple[EmbeddingProjector, pd.DataFrame]:  # fmt: skip
    """Fit the projector on pooled source embeddings; score each source with it."""
    pooled = np.concatenate([get_embeddings(data[s]["test"], mode, data[s]["idx"])
                             for s in sources])  # fmt: skip
    projector = EmbeddingProjector(pca_dim, seed).fit(pooled)
    rows = []
    for s in sources:
        d = data[s]
        z = projector.transform(get_embeddings(d["test"], mode, d["idx"]))
        m, _ = _cluster(z, d["true"], d["cfg"]["clustering"], k_sel, seed)
        rows.append({"category": s, **m})
    return projector, pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> dict:
    base = category_config("bottle")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--held-out", default=base["transfer"]["held_out"])
    p.add_argument("--sources", nargs="+", default=base["transfer"]["sources"])
    p.add_argument("--method", default="patchcore", choices=["patchcore", "padim"])
    p.add_argument("--results", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if args.held_out in args.sources:
        p.error("--held-out must not be one of --sources")

    ov: dict = {"model": {"method": args.method}}
    if args.results:
        ov["paths"] = {"results": str(args.results), "cache": str(args.results / "cache")}
    if args.data_root:
        ov["data"] = {"root": str(args.data_root)}

    tcfg = base["transfer"]
    seed = base.get("seed", 42)
    k_sel = tcfg.get("k_selection", "silhouette")
    data = {c: load_caught(c, ov, args.device) for c in [*args.sources, args.held_out]}
    results_dir = Path(data[args.held_out]["cfg"]["paths"]["results"])

    # 1. Source-only model selection -------------------------------------------
    grid = []
    for mode, pca_dim in itertools.product(EMBEDDING_MODES, tcfg.get("pca_dims", [16, 32])):
        _, src_df = evaluate_setting(data, args.sources, mode, pca_dim, k_sel, seed)
        grid.append({"embedding": mode, "pca_dim": pca_dim,
                     "source_mean_ari": src_df["ari"].mean(),
                     "source_mean_purity": src_df["purity"].mean()})  # fmt: skip
    grid_df = pd.DataFrame(grid).sort_values("source_mean_ari", ascending=False)
    best = grid_df.iloc[0]
    mode, pca_dim = best["embedding"], int(best["pca_dim"])
    print("Source-only selection grid:\n" + grid_df.round(3).to_string(index=False))
    print(f"\nSelected on sources: embedding={mode}, pca_dim={pca_dim}, k={k_sel}")

    # 2. Frozen pipeline fitted on sources --------------------------------------
    projector, src_df = evaluate_setting(data, args.sources, mode, pca_dim, k_sel, seed)

    # 3. Apply to held-out target ------------------------------------------------
    t = data[args.held_out]
    tccfg = t["cfg"]["clustering"]
    x_t = get_embeddings(t["test"], mode, t["idx"])
    z_t = projector.transform(x_t)
    m_t, labels_t = _cluster(z_t, t["true"], tccfg, k_sel, seed)

    # Context variants (not the headline): oracle k, and a target-fitted projection.
    m_oracle, _ = _cluster(z_t, t["true"], tccfg, "oracle", seed)
    z_self = EmbeddingProjector(pca_dim, seed).fit_transform(x_t)
    m_self, _ = _cluster(z_self, t["true"], tccfg, k_sel, seed)
    _, src_oracle = evaluate_setting(data, args.sources, mode, pca_dim, "oracle", seed)

    op = confusion_at(t["test"].labels, t["test"].image_scores, t["threshold"])
    src_ari, src_pur = float(src_df["ari"].mean()), float(src_df["purity"].mean())
    summary = {
        "held_out": args.held_out,
        "sources": args.sources,
        "selected_on_sources": {"embedding": mode, "pca_dim": pca_dim, "k_selection": k_sel},
        "target_image_auroc": image_auroc(t["test"].labels, t["test"].image_scores),
        "target_calibrated_operating_point": op.to_dict(),
        "target_n_caught_defects": int(len(t["idx"])),
        "target": m_t,
        "source_mean_ari": src_ari,
        "source_mean_purity": src_pur,
        "source_per_category": src_df.to_dict(orient="records"),
        "ari_retention": m_t["ari"] / src_ari if src_ari > 0 else float("nan"),
        "purity_retention": m_t["purity"] / src_pur if src_pur > 0 else float("nan"),
        "ari_drop_vs_sources": src_ari - m_t["ari"],
        "context": {
            "target_oracle_k": m_oracle,
            "source_mean_ari_oracle_k": float(src_oracle["ari"].mean()),
            "target_with_target_fitted_projection": m_self,
        },
        "selection_grid": grid_df.to_dict(orient="records"),
    }

    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(
        metrics_dir / f"transfer_{args.held_out}_{args.method}.json", "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2, default=float)
    rep = results_dir / "cluster_reports"
    table = contingency(t["true"], labels_t)
    table.to_csv(rep / f"transfer_{args.held_out}_contingency.csv")
    plot_contingency(table, rep / f"transfer_{args.held_out}_contingency.png",
                     title=f"{args.held_out} (held out): ARI {m_t['ari']:.2f}")  # fmt: skip
    plot_cluster_projection(
        project_2d(z_t, "umap", seed), t["true"], labels_t,
        results_dir / "figures" / "clusters" / f"transfer_{args.held_out}.png",
        title=f"{args.held_out} (held out) — source-fitted {mode} pipeline",
    )  # fmt: skip

    print(
        f"\nHeld-out {args.held_out}: image AUROC {summary['target_image_auroc']:.3f}, "
        f"caught {len(t['idx'])} defects (recall {op.recall:.3f} at FPR {op.fpr:.3f})\n"
        f"Target ARI {m_t['ari']:.3f} / purity {m_t['purity']:.3f}  vs  sources "
        f"ARI {src_ari:.3f} / purity {src_pur:.3f}\n"
        f"RETENTION: ARI {summary['ari_retention']:.1%}, purity {summary['purity_retention']:.1%}"
    )
    return summary


if __name__ == "__main__":
    main()
