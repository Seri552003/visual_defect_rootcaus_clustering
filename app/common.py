"""Shared data loading, palette and chart helpers for the Streamlit dashboard.

Reads only small committed files (results/dashboard, results/metrics,
results/figures), so the dashboard runs without PyTorch, the dataset or the
prediction cache. Regenerate the inputs with `python -m src.dashboard_data`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("DASHBOARD_RESULTS", ROOT / "results"))  # override for tests
FIGURES = RESULTS / "figures"
DASH = RESULTS / "dashboard"
METHOD = "patchcore"

# Categorical slots in fixed order (validated palette: adjacent pairs CVD-safe).
SERIES = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"],
}
REFERENCE = {"light": "#9c9c9c", "dark": "#6b6b6b"}  # published / reference values
INK = {"light": ("#191919", "#666666"), "dark": ("#efefef", "#9c9c9c")}
GRID = {"light": "#e7e7e7", "dark": "#303030"}
SEQ_BLUE = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "star", "cross", "hexagon"]


def mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:  # older Streamlit / bare mode
        return "light"


def series(i: int) -> str:
    pal = SERIES[mode()]
    return pal[i % len(pal)]


def category_color(category: str, categories: list[str]) -> str:
    """Colour follows the category, never its position in a filtered list."""
    return series(categories.index(category)) if category in categories else REFERENCE[mode()]


@st.cache_data
def load_dashboard() -> dict | None:
    path = DASH / "dashboard.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def load_csv(name: str) -> pd.DataFrame | None:
    path = DASH / name
    return pd.read_csv(path) if path.exists() else None


def require_data() -> dict:
    data = load_dashboard()
    if data is None:
        st.error(
            "No dashboard data found. Run the pipeline, then `python -m src.dashboard_data` "
            "to create `results/dashboard/dashboard.json`."
        )
        st.stop()
    return data


def style(fig: go.Figure, height: int = 360, title: str = "", **layout) -> go.Figure:
    ink, ink2 = INK[mode()]
    legend = sum(1 for t in fig.data if t.showlegend is not False) > 1
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=16, t=(40 if title else 0) + (34 if legend else 8), b=10),
        title=dict(
            text=title,
            x=0,
            xanchor="left",
            xref="container",
            y=1,
            yanchor="top",
            yref="container",
            pad=dict(t=6, l=2),
            font=dict(size=15, color=ink),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=ink, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=ink2)),
        hoverlabel=dict(font_size=12),
        **layout,
    )
    fig.update_xaxes(
        gridcolor=GRID[mode()], zerolinecolor=GRID[mode()], color=ink2, automargin=True
    )
    fig.update_yaxes(
        gridcolor=GRID[mode()], zerolinecolor=GRID[mode()], color=ink2, automargin=True
    )
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None,
                    config={"displaylogo": False, "displayModeBar": False})  # fmt: skip


def figure(rel: str, caption: str | None = None) -> None:
    path = FIGURES / rel
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Figure `{rel}` not found.")


def pct(x, digits: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{digits}f}%"


def label_free_setting(summary: dict) -> dict | None:
    """Ablation row for the primary embedding with KMeans and silhouette (label-free) k."""
    emb = summary.get("primary_setting", {}).get("embedding")
    for a in summary.get("ablation_mean_over_categories") or []:
        if (a["embedding"], a["cluster_method"], a["k_selection"]) == (emb, "kmeans", "silhouette"):
            return a
    return None


def n_embeddings(summary: dict) -> int:
    return len({a["embedding"] for a in summary.get("ablation_mean_over_categories") or []})


CAVEATS = (
    "- **Threshold.** Set from defect-free images alone (what a deployment can do), the "
    "threshold catches {cal_recall} of defects but flags {cal_fpr} of good parts, far over the "
    "{budget} budget. The {pr_recall} at {pr_fpr} pair places the threshold using test labels: "
    "a benchmark number, not a deployment number.\n"
    "- **Selection bias.** The embedding (`{embedding}`) is the best of {n_emb} in an ablation "
    "scored against test labels, so in-distribution clustering scores are optimistic. The "
    "transfer test re-selects it using source-category labels only.\n"
    "- **Upper bound.** Giving KMeans the true number of defect types is an upper-bound "
    "setting; the label-free k numbers are what you get without that knowledge.\n"
    "- **Small samples.** MVTec AD has 15–25 test images per defect type, so differences of a "
    "few hundredths in ARI are noise.\n"
    "- **One held-out category.** Transfer shows feasibility, not a general guarantee. "
    "Rotating the held-out category across all five is future work.\n"
    "- **Clean labels.** MVTec defect types are curated and clear-cut; real factory taxonomies "
    "are messier (mixed, overlapping, inconsistently labelled), which would likely lower "
    "clustering agreement."
)


def contingency_fig(table: dict, title: str = "") -> go.Figure:
    counts = np.array(table["counts"])
    fig = go.Figure(
        go.Heatmap(
            z=counts,
            x=[f"cluster {c}" if c != "-1" else "noise" for c in table["clusters"]],
            y=table["subtypes"],
            colorscale=[[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)],
            text=counts,
            texttemplate="%{text}",
            hovertemplate="%{y} → %{x}: %{z} images<extra></extra>",
            showscale=False,
            xgap=2,
            ygap=2,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style(fig, height=70 + 42 * len(table["subtypes"]), title=title)


def cluster_scatter(df: pd.DataFrame, color_by: str, title: str) -> go.Figure:
    """Points coloured by `color_by`; marker shape repeats the encoding (not colour alone)."""
    fig = go.Figure()
    for i, val in enumerate(sorted(df[color_by].astype(str).unique())):
        sub = df[df[color_by].astype(str) == val]
        label = val if color_by == "defect_type" else f"cluster {val}"
        fig.add_trace(
            go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers", name=label,
                marker=dict(size=10, color=series(i), symbol=SYMBOLS[i % len(SYMBOLS)],
                            line=dict(width=1.5, color="rgba(255,255,255,0.9)")),
                customdata=np.stack([sub["defect_type"], sub["cluster"], sub["image"]], axis=1),
                hovertemplate="<b>%{customdata[0]}</b><br>cluster %{customdata[1]}"
                              "<br>%{customdata[2]}<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, height=380, title=title)
