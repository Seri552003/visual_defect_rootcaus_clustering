"""
visualization.py

Figures for every layer: PR / ROC curves with the chosen operating point,
anomaly-heatmap overlays, cluster-vs-ground-truth projections, and
contingency heatmaps. matplotlib is imported lazily with the Agg backend so
everything runs headless.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]  # fmt: skip


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, out_path: Path, dpi: int = 150) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    _plt().close(fig)
    return out_path


def plot_pr_curves(curves: Mapping[str, dict], out_path: Path, title: str = "") -> Path:
    """curves: {category: {"labels", "scores", "op": OperatingPoint}}."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    plt = _plt()
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, (cat, c) in enumerate(curves.items()):
        col = PALETTE[i % len(PALETTE)]
        p, r, _ = precision_recall_curve(c["labels"], c["scores"])
        ax_pr.plot(r, p, color=col, label=cat)
        fpr, tpr, _ = roc_curve(c["labels"], c["scores"])
        ax_roc.plot(fpr, tpr, color=col, label=cat)
        op = c.get("op")
        if op is not None:
            ax_pr.scatter(op.recall, op.precision, color=col, edgecolor="k", zorder=5)
            ax_roc.scatter(op.fpr, op.recall, color=col, edgecolor="k", zorder=5)
    budget = next((c.get("fpr_budget") for c in curves.values() if c.get("fpr_budget")), None)
    if budget:
        ax_roc.axvline(budget, color="0.5", ls="--", lw=1, label=f"FPR budget {budget:.0%}")
    ax_pr.set(xlabel="recall", ylabel="precision", title="Precision–recall", ylim=(0, 1.02))
    ax_roc.set(xlabel="false-positive rate", ylabel="recall (TPR)", title="ROC")
    for ax in (ax_pr, ax_roc):
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    if title:
        fig.suptitle(title)
    return _save(fig, out_path)


def plot_heatmaps(pred, out_path: Path, n: int = 6, seed: int = 42) -> Path:
    """Defective test images with anomaly map and ground-truth contour."""
    from PIL import Image

    plt = _plt()
    idx = np.flatnonzero(pred.labels == 1)
    if len(idx) == 0:
        idx = np.arange(len(pred.labels))
    rng = np.random.default_rng(seed)
    idx = rng.choice(idx, size=min(n, len(idx)), replace=False)
    vmax = float(np.percentile(pred.anomaly_maps.astype(np.float32), 99.5))
    vmin = float(np.percentile(pred.anomaly_maps.astype(np.float32), 1))
    fig, axes = plt.subplots(2, len(idx), figsize=(2.4 * len(idx), 5), squeeze=False)
    for j, i in enumerate(idx):
        h, w = pred.anomaly_maps.shape[1:]
        with Image.open(str(pred.image_paths[i])) as im:
            img = np.asarray(im.convert("RGB").resize((h, w)))
        axes[0, j].imshow(img)
        axes[0, j].contour(pred.masks[i], levels=[0.5], colors="lime", linewidths=1)
        axes[0, j].set_title(
            f"{pred.defect_types[i]}\nscore {pred.image_scores[i]:.2f}", fontsize=8
        )
        axes[1, j].imshow(img)
        axes[1, j].imshow(pred.anomaly_maps[i].astype(np.float32), cmap="jet", alpha=0.5,
                          vmin=vmin, vmax=vmax)  # fmt: skip
        for ax in axes[:, j]:
            ax.axis("off")
    axes[0, 0].text(-0.1, 0.5, "image + GT", transform=axes[0, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=9)  # fmt: skip
    axes[1, 0].text(-0.1, 0.5, "anomaly map", transform=axes[1, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=9)  # fmt: skip
    return _save(fig, out_path, dpi=120)


def project_2d(x: np.ndarray, method: str = "tsne", seed: int = 42) -> np.ndarray:
    """2-D projection for plotting only (never used for clustering)."""
    if len(x) < 3:
        return np.pad(x[:, :2], ((0, 0), (0, max(0, 2 - x.shape[1]))))
    if method == "umap":
        try:
            import warnings

            import umap

            with warnings.catch_warnings():  # umap's version/parallelism notices
                warnings.simplefilter("ignore", category=FutureWarning)
                warnings.simplefilter("ignore", category=UserWarning)
                reducer = umap.UMAP(random_state=seed, n_neighbors=min(15, len(x) - 1))
                return reducer.fit_transform(x)
        except ImportError:
            method = "tsne"
    from sklearn.manifold import TSNE

    perplexity = float(max(2, min(30, (len(x) - 1) / 3)))
    return TSNE(2, perplexity=perplexity, random_state=seed, init="pca").fit_transform(x)


def plot_cluster_projection(
    x2d: np.ndarray,
    true_labels: np.ndarray,
    cluster_labels: np.ndarray,
    out_path: Path,
    title: str = "",
) -> Path:
    """Side-by-side: points coloured by ground-truth subtype vs. by predicted cluster."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, labels, name in ((axes[0], true_labels, "ground-truth subtype"),
                             (axes[1], cluster_labels, "predicted cluster")):  # fmt: skip
        for i, lab in enumerate(sorted(set(labels), key=str)):
            sel = np.asarray(labels) == lab
            col = "0.7" if str(lab) == "-1" else PALETTE[i % len(PALETTE)]
            ax.scatter(x2d[sel, 0], x2d[sel, 1], s=22, color=col, label=str(lab), alpha=0.85)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(frameon=False, fontsize=7, loc="best")
    if title:
        fig.suptitle(title)
    return _save(fig, out_path)


def plot_contingency(table, out_path: Path, title: str = "") -> Path:
    """Heatmap of a ground-truth-subtype × cluster contingency table (pandas DataFrame)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(1.1 * table.shape[1] + 3, 0.5 * table.shape[0] + 1.8))
    im = ax.imshow(table.values, cmap="Blues")
    ax.set_xticks(range(table.shape[1]), [str(c) for c in table.columns])
    ax.set_yticks(range(table.shape[0]), [str(r) for r in table.index])
    ax.set_xlabel("cluster")
    vmax = table.values.max() if table.size else 1
    for (r, c), v in np.ndenumerate(table.values):
        ax.text(c, r, int(v), ha="center", va="center",
                color="white" if v > 0.6 * vmax else "black", fontsize=8)  # fmt: skip
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(title)
    return _save(fig, out_path)


def plot_metric_bars(
    df, metric: str, out_path: Path, group: str = "category", hue: str = ""
) -> Path:
    """Simple grouped bar chart from a long-format DataFrame."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    groups = list(dict.fromkeys(df[group]))
    hues = list(dict.fromkeys(df[hue])) if hue else [None]
    width = 0.8 / len(hues)
    for j, h in enumerate(hues):
        sub = df if h is None else df[df[hue] == h]
        vals = [sub.loc[sub[group] == g, metric].mean() for g in groups]
        ax.bar(np.arange(len(groups)) + j * width, vals, width, label=h, color=PALETTE[j % 10])
    ax.set_xticks(np.arange(len(groups)) + width * (len(hues) - 1) / 2, groups)
    ax.set_ylabel(metric)
    ax.spines[["top", "right"]].set_visible(False)
    if hue:
        ax.legend(frameon=False, fontsize=8)
    return _save(fig, out_path)
