"""Overview: what the project does and the headline numbers."""

import streamlit as st

from common import CAVEATS, label_free_setting, n_embeddings, pct, require_data

data = require_data()
det = data["detection"]["summary"]
clu = data["clustering"]["summary"]
tr = data["transfer"]
op = det["overall_testpr_operating_point"]
cal = det["overall_calibrated_operating_point"]
free = label_free_setting(clu)
oracle = free is not None and clu.get("primary_setting", {}).get("k_selection") == "oracle"

st.title("Visual defect detection with root-cause clustering")
st.markdown(
    "One-class anomaly detection (**PatchCore**, frozen WideResNet-50) on 5 MVTec AD "
    "categories, extended with an **unsupervised root-cause layer** that groups caught "
    "defects into failure modes and checks them against the real defect labels, plus a "
    "**transfer test** on a product category the pipeline was never tuned on."
)

c = st.columns(5)
c[0].metric(
    "Image AUROC (mean of 5)",
    pct(det["mean_image_auroc"]),
    help=f"Published PatchCore on the same categories: {pct(det['mean_published_image_auroc'])}",
)
c[1].metric(
    "Recall, deployable threshold",
    pct(cal["recall"]),
    f"at {pct(cal['fpr'])} false positives",
    delta_color="off",
    delta_arrow="off",
    help="Threshold set from defect-free images only, pooled over categories. With a "
    f"threshold placed using test labels: {pct(op['recall'])} recall at {pct(op['fpr'])} FPR "
    "(benchmark view, optimistic).",
)
if oracle:
    c[2].metric(
        "Clustering ARI, k chosen without labels",
        f"{free['ari']:.2f}",
        f"{clu['mean_ari']:.2f} with true k (upper bound)",
        delta_color="off",
        delta_arrow="off",
        help="Adjusted Rand Index vs. true defect types: 0 = chance, 1 = perfect agreement.",
    )
    c[3].metric(
        "Cluster purity, label-free k",
        pct(free["purity"]),
        f"{pct(clu['mean_purity'])} with true k",
        delta_color="off",
        delta_arrow="off",
    )
else:
    c[2].metric(
        "Clustering ARI vs. true defect types",
        f"{clu.get('mean_ari', 0):.2f}",
        help="Adjusted Rand Index: 0 = chance, 1 = perfect agreement.",
    )
    c[3].metric("Cluster purity", pct(clu.get("mean_purity")))
if tr:
    c[4].metric(
        f"ARI retained on unseen `{tr['held_out']}`",
        pct(tr["ari_retention"]),
        "one held-out category",
        delta_color="off",
        delta_arrow="off",
        help="Held-out ARI ÷ mean source ARI, same frozen pipeline, no target labels.",
    )

st.divider()
st.subheader("How it works")
steps = st.columns(4)
steps[0].markdown(
    "**1 · Detect**  \nPatchCore stores a coreset of defect-free patch features and scores "
    "each test patch by its distance to the nearest one. Max patch distance = image score."
)
steps[1].markdown(
    "**2 · Choose a threshold**  \nThe PR/ROC curve is swept for a 5% false-positive budget "
    "on good parts. The deployable threshold is set from defect-free images only; a "
    "test-label threshold is shown for benchmark comparison."
)
steps[2].markdown(
    "**3 · Group by root cause**  \nFor each caught defect, the most anomalous patches minus "
    "their nearest normal patches form an embedding, clustered with KMeans / HDBSCAN."
)
steps[3].markdown(
    "**4 · Validate & transfer**  \nClusters are scored against MVTec's defect-type labels "
    "(ARI, purity), then the frozen pipeline is applied to an unseen category."
)

st.divider()
st.subheader("Honest caveats")
st.markdown(
    CAVEATS.format(
        cal_recall=pct(cal["recall"]),
        cal_fpr=pct(cal["fpr"]),
        budget=f"{det['fpr_budget']:.0%}",
        pr_recall=pct(op["recall"]),
        pr_fpr=pct(op["fpr"]),
        embedding=clu.get("primary_setting", {}).get("embedding", "?"),
        n_emb=n_embeddings(clu) or "several",
    )
)
st.caption(
    f"Data generated {data['generated']} · method `{data['method']}` · "
    "source: `results/metrics/`"
)
