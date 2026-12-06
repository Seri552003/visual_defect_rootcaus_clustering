"""Layer 1: detection accuracy vs. published PatchCore, and anomaly maps."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import REFERENCE, figure, mode, pct, require_data, series, show, style

data = require_data()
rows = pd.DataFrame(data["detection"]["per_category"])
summary = data["detection"]["summary"]
cats = data["categories"]

st.title("1 · Detection")
st.caption(f"PatchCore vs. {summary['published_reference']}")


def vs_published(ours, published):
    return None if published is None else f"{(ours - published) * 100:+.1f} pts vs. published"


c = st.columns(3)
c[0].metric(
    "Mean image AUROC",
    pct(summary["mean_image_auroc"]),
    vs_published(summary["mean_image_auroc"], summary.get("mean_published_image_auroc")),
    delta_color="off",
    delta_arrow="off",
)
c[1].metric(
    "Mean pixel AUROC",
    pct(summary["mean_pixel_auroc"]),
    vs_published(summary["mean_pixel_auroc"], summary.get("mean_published_pixel_auroc")),
    delta_color="off",
    delta_arrow="off",
)
c[2].metric(
    "Mean AUPRO",
    pct(summary.get("mean_aupro")),
    help="Per-region overlap up to 30% pixel FPR; weights small defects like large ones.",
)

metric = st.segmented_control("Metric", ["Image AUROC", "Pixel AUROC"], default="Image AUROC")
col, pub = (
    ("image_auroc", "published_image_auroc")
    if metric != "Pixel AUROC"
    else ("pixel_auroc", "published_pixel_auroc")
)
fig = go.Figure()
for _, r in rows.iterrows():  # connector between the two dots
    fig.add_trace(
        go.Scatter(
            x=[r[pub], r[col]],
            y=[r.category] * 2,
            mode="lines",
            line=dict(color=REFERENCE[mode()], width=2),
            showlegend=False,
            hoverinfo="skip",
        )
    )
fig.add_trace(
    go.Scatter(
        x=rows[pub],
        y=rows.category,
        mode="markers",
        name="Published PatchCore",
        marker=dict(size=12, color=REFERENCE[mode()], symbol="diamond"),
        hovertemplate="%{y}: published %{x:.3f}<extra></extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=rows[col],
        y=rows.category,
        mode="markers+text",
        name="This project",
        marker=dict(size=13, color=series(0)),
        text=[f"{v:.3f}" for v in rows[col]],
        textposition=[
            "middle left" if a <= b else "middle right"
            for a, b in zip(rows[col], rows[pub].fillna(0))
        ],
        textfont=dict(size=11),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    )
)
lo = (
    min(rows[col].min(), rows[pub].min(skipna=True)) if rows[pub].notna().any() else rows[col].min()
)
fig.update_xaxes(range=[lo - 0.02, 1.012], tickformat=".2f", title=metric)
fig.update_yaxes(autorange="reversed")
show(style(fig, height=380, title=f"{metric} per category (axis zoomed to the top of the scale)"))

table = rows[
    [
        "category",
        "category_type",
        "image_auroc",
        "published_image_auroc",
        "pixel_auroc",
        "published_pixel_auroc",
        "aupro",
        "average_precision",
    ]
].rename(
    columns={
        "category_type": "type",
        "image_auroc": "image AUROC",
        "published_image_auroc": "published img",
        "pixel_auroc": "pixel AUROC",
        "published_pixel_auroc": "published pix",
        "average_precision": "AP",
    }
)
st.dataframe(table.style.format(precision=3), hide_index=True, width="stretch")

if data.get("padim"):
    p = data["padim"]
    st.info(
        f"PaDiM on the same splits: image AUROC {pct(p['mean_image_auroc'])}, "
        f"pixel AUROC {pct(p['mean_pixel_auroc'])}."
    )

st.subheader("Where does it look?")
cat = st.selectbox("Category", cats, index=cats.index("metal_nut") if "metal_nut" in cats else 0)
figure(
    f"heatmaps/{cat}_{data['method']}.png",
    "Top: test image with ground-truth defect outline (green). Bottom: PatchCore anomaly map.",
)
