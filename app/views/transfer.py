"""Does the clustering pipeline work on a category it was never tuned on?"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (
    REFERENCE,
    cluster_scatter,
    contingency_fig,
    figure,
    load_csv,
    mode,
    pct,
    require_data,
    series,
    show,
    style,
)

data = require_data()
tr = data["transfer"]
st.title("4 · Unseen-category transfer")
if not tr:
    st.info("No transfer results yet: run `python -m src.transfer.cross_category_transfer`.")
    st.stop()

held, sources, sel = tr["held_out"], tr["sources"], tr["selected_on_sources"]
st.markdown(
    f"**Protocol.** The embedding and PCA size were chosen using labels from "
    f"{', '.join(f'`{s}`' for s in sources)} only, and the projection was fitted on their "
    f"defects and frozen. `{held}` got no retraining and none of its labels were used until "
    f"scoring; the number of clusters was picked without labels (silhouette)."
)

c = st.columns(4)
c[0].metric("ARI retention", pct(tr["ari_retention"]))
c[1].metric("Purity retention", pct(tr["purity_retention"]))
c[2].metric(f"`{held}` image AUROC", pct(tr["target_image_auroc"]))
c[3].metric(
    "Selected on sources",
    f"{sel['embedding']}",
    f"PCA {sel['pca_dim']}",
    delta_color="off",
    delta_arrow="off",
)

fig = go.Figure()
metrics = ["ARI", "purity"]
fig.add_trace(
    go.Bar(
        x=metrics,
        y=[tr["source_mean_ari"], tr["source_mean_purity"]],
        name="source categories (mean)",
        marker=dict(color=REFERENCE[mode()], cornerradius=4),
        text=[f"{tr['source_mean_ari']:.3f}", pct(tr["source_mean_purity"])],
        textposition="outside",
    )
)
fig.add_trace(
    go.Bar(
        x=metrics,
        y=[tr["target"]["ari"], tr["target"]["purity"]],
        name=f"{held} (unseen)",
        marker=dict(color=series(0), cornerradius=4),
        text=[f"{tr['target']['ari']:.3f}", pct(tr["target"]["purity"])],
        textposition="outside",
    )
)
fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.03)
fig.update_yaxes(range=[0, 1.1])
show(style(fig, height=320, title="Same frozen pipeline: sources vs. unseen category"))

clusters = load_csv(f"clusters_{data['method']}.csv")
pts = None if clusters is None else clusters[clusters.view == "transfer"]
if pts is not None and len(pts):
    a, b = st.columns(2)
    with a:
        show(cluster_scatter(pts, "defect_type", f"{held}: true defect type"))
    with b:
        show(cluster_scatter(pts, "cluster", f"{held}: predicted cluster"))
else:
    figure(f"clusters/transfer_{held}.png")
table = data["contingency"].get(f"transfer_{held}")
if table:
    show(contingency_fig(table, f"{held}: true types vs. clusters"))

with st.expander("Source-only selection grid"):
    st.dataframe(
        pd.DataFrame(tr["selection_grid"]).style.format(precision=3),
        hide_index=True,
        width="stretch",
    )
ctx = tr["context"]
st.caption(
    f"Context: with the true number of types, `{held}` ARI is "
    f"{ctx['target_oracle_k']['ari']:.3f}; fitting the projection on `{held}` itself gives "
    f"{ctx['target_with_target_fitted_projection']['ari']:.3f}."
)
