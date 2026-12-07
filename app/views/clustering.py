"""Layer 2: root-cause clustering validated against the true defect types."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (
    cluster_scatter,
    label_free_setting,
    n_embeddings,
    contingency_fig,
    figure,
    load_csv,
    pct,
    require_data,
    series,
    show,
    style,
)

data = require_data()
summ = data["clustering"]["summary"]
per = pd.DataFrame(data["clustering"]["per_category"] or [])
abl = pd.DataFrame(summ.get("ablation_mean_over_categories") or [])
setting = summ.get("primary_setting", {})

st.title("3 · Root-cause clustering")
st.caption(
    "Caught defects are grouped without labels, then compared with MVTec's real defect "
    "types. ARI 0 = chance, 1 = identical grouping."
)

free = label_free_setting(summ)
oracle = free is not None and setting.get("k_selection") == "oracle"
c = st.columns(3)
if oracle:
    c[0].metric("Mean ARI, label-free k", f"{free['ari']:.3f}", help="k chosen by silhouette")
    c[1].metric("Mean ARI, true k given", f"{summ['mean_ari']:.3f}", help="Upper bound")
    c[2].metric(
        "Mean purity, label-free k",
        pct(free["purity"]),
        f"{pct(summ['mean_purity'])} with true k",
        delta_color="off",
        delta_arrow="off",
    )
else:
    c[0].metric("Mean ARI", f"{summ.get('mean_ari', 0):.3f}")
    c[1].metric("Mean purity", pct(summ.get("mean_purity")))
    c[2].metric("Mean NMI", f"{summ.get('mean_nmi', 0):.3f}")
st.caption(
    f"Primary setting: `{setting.get('embedding')}` embeddings, KMeans with "
    f"{setting.get('k_selection')} k"
    + (" (the true number of types: an upper bound)" if oracle else "")
    + f". The embedding is the best of {n_embeddings(summ) or 'several'} in the ablation below, "
    "which is scored against test labels, so these scores are optimistic; the transfer page "
    "shows the label-clean check. With 15–25 images per type, differences of a few hundredths "
    "are noise."
)

if len(abl):
    st.subheader("What you cluster on matters")
    names = {
        ("kmeans", "oracle"): "KMeans, true k",
        ("kmeans", "silhouette"): "KMeans, label-free k",
        ("hdbscan", "-"): "HDBSCAN",
    }
    order = (
        abl[(abl.cluster_method == "kmeans") & (abl.k_selection == "oracle")]
        .sort_values("ari")["embedding"]
        .tolist()
    )
    fig = go.Figure()
    for i, ((method, k), label) in reversed(list(enumerate(names.items()))):
        sub = abl[(abl.cluster_method == method) & (abl.k_selection == k)].set_index("embedding")
        sub = sub.reindex(order)
        fig.add_trace(
            go.Bar(
                y=order,
                x=sub["ari"],
                name=label,
                orientation="h",
                marker=dict(color=series(i), cornerradius=4),
                hovertemplate="%{y}<br>" + label + ": ARI %{x:.3f}<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group", bargap=0.25, bargroupgap=0.08, legend_traceorder="reversed"
    )  # legend reads top-to-bottom like the bars
    fig.update_xaxes(title="mean ARI over categories", rangemode="tozero")
    show(style(fig, height=380, title="Embedding × clustering method"))
    st.caption(
        "`residual_topk` = how the most anomalous patches differ from their nearest normal "
        "patches. `global` = average of the whole image, which mostly describes the product."
    )

st.subheader("Per category")
if len(per):
    st.dataframe(
        per[
            [
                "category",
                "n",
                "n_true_subtypes",
                "n_clusters",
                "ari",
                "purity",
                "nmi",
                "matched_accuracy",
            ]
        ]
        .rename(
            columns={
                "n": "defects clustered",
                "n_true_subtypes": "true types",
                "n_clusters": "clusters",
                "matched_accuracy": "matched acc.",
            }
        )
        .style.format(precision=3),
        hide_index=True,
        width="stretch",
    )

cats = data["categories"]
cat = st.selectbox("Inspect a category", cats, index=cats.index("tile") if "tile" in cats else 0)
clusters = load_csv(f"clusters_{data['method']}.csv")
pts = (
    None
    if clusters is None
    else clusters[(clusters.view == "in_distribution") & (clusters.category == cat)]
)
if pts is not None and len(pts):
    a, b = st.columns(2)
    with a:
        show(cluster_scatter(pts, "defect_type", "Coloured by true defect type"))
    with b:
        show(cluster_scatter(pts, "cluster", "Coloured by predicted cluster"))
    st.caption("2-D UMAP projection, for display only. Hover a point to see the image.")
else:
    figure(f"clusters/{cat}_{setting.get('embedding', 'residual_topk')}.png")
table = data["contingency"].get(cat)
if table:
    show(contingency_fig(table, f"{cat}: which true types land in which cluster"))
