"""Overview: what the project does and the headline numbers."""

import streamlit as st

from common import pct, require_data

data = require_data()
det = data["detection"]["summary"]
clu = data["clustering"]["summary"]
tr = data["transfer"]
op = det["overall_testpr_operating_point"]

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
    f"Recall at ≤{det['fpr_budget']:.0%} false positives",
    pct(op["recall"]),
    help=f"Pooled over categories; actual FPR {pct(op['fpr'])}. Threshold picked on the "
    "test PR curve.",
)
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
    "**2 · Choose a threshold**  \nThe full PR/ROC curve is swept and the threshold set at a "
    "5% false-positive budget on good parts, the number a QC line runs on."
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
cal = det["overall_calibrated_operating_point"]
st.markdown(
    f"- The {pct(op['recall'])} recall uses a threshold picked on the labelled test curve. "
    f"Setting it from defect-free images alone gave {pct(cal['recall'])} recall but "
    f"{pct(cal['fpr'])} false positives: a real deployment gap.\n"
    f"- The clustering setting (`{clu.get('primary_setting', {}).get('embedding', '?')}`, true "
    "number of subtypes) is the best of an ablation scored against test labels. The transfer "
    "test is the label-clean check: it selected the same embedding using source labels only.\n"
    "- One held-out category shows feasibility, not a guarantee."
)
st.caption(
    f"Data generated {data['generated']} · method `{data['method']}` · "
    "source: `results/metrics/`"
)
