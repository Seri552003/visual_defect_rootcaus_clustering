"""Layer 3: move the threshold and watch recall / false positives trade off."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import INK, figure, load_csv, mode, pct, require_data, series, show, style

data = require_data()
st.title("2 · Threshold explorer")
st.caption(
    "A QC line runs on one threshold. Each image is flagged when its anomaly score "
    "is at or above it."
)

scores = load_csv(f"scores_{data['method']}.csv")
if scores is None:
    st.info(
        "Per-image scores aren't exported yet. On the machine that ran the pipeline, run "
        "`python -m src.dashboard_data` and commit `results/dashboard/`. Showing the static "
        "curves and operating points meanwhile."
    )
    figure(f"pr_curves/pr_roc_{data['method']}.png")
    rows = pd.DataFrame(data["detection"]["per_category"])
    st.dataframe(
        rows[
            [
                "category",
                "testpr_threshold",
                "testpr_recall",
                "testpr_fpr",
                "calib_threshold",
                "calib_recall",
                "calib_fpr",
            ]
        ].style.format(precision=3),
        hide_index=True,
        width="stretch",
    )
    st.stop()


def confusion(labels, s, t):
    flag = s >= t
    tp, fp = int((flag & (labels == 1)).sum()), int((flag & (labels == 0)).sum())
    pos, neg = int((labels == 1).sum()), int((labels == 0).sum())
    return {
        "recall": tp / max(pos, 1),
        "fpr": fp / max(neg, 1),
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "tp": tp,
        "fp": fp,
        "fn": pos - tp,
        "tn": neg - fp,
    }


def best_threshold(labels, s, budget):
    """Lowest threshold (= highest recall) whose false-positive rate stays within budget."""
    for t in np.sort(np.unique(s)):
        if confusion(labels, s, t)["fpr"] <= budget + 1e-12:
            return float(t)
    return float(s.max()) + 1e-6


cats = data["categories"]
left, right = st.columns([1, 1])
cat = left.selectbox("Category", cats)
budget = right.slider(
    "False-positive budget",
    0.0,
    0.30,
    data["detection"]["summary"]["fpr_budget"],
    0.01,
    format="%.2f",
)

test = scores[(scores.category == cat) & (scores.split == "test")]
calib = scores[(scores.category == cat) & (scores.split == "calib")]
y, s = test["label"].to_numpy(), test["score"].to_numpy()
t_pr = best_threshold(y, s, budget)
t_cal = float(np.quantile(calib["score"], 1 - budget, method="higher")) if len(calib) else None

lo, hi = float(s.min()), float(s.max())
preset = st.radio(
    "Start from",
    ["Calibrated on normals (deployable)", "Test-PR threshold (uses test labels)"],
    horizontal=True,
    help="Calibrated uses only held-out defect-free training images (what a deployment can "
    "do). Test-PR places the threshold using test labels (benchmark view, optimistic).",
)
start = t_cal if preset.startswith("Calibrated") and t_cal is not None else t_pr
thr = st.slider(
    "Threshold",
    lo,
    hi,
    float(np.clip(start, lo, hi)),
    (hi - lo) / 400,
    format="%.3f",
    key=f"thr-{cat}-{preset}-{budget}",
)

m = confusion(y, s, thr)
c = st.columns(4)
c[0].metric(
    "Defects caught (recall)",
    pct(m["recall"]),
    f"{m['tp']} of {m['tp'] + m['fn']}",
    delta_color="off",
    delta_arrow="off",
)
c[1].metric(
    "Good parts flagged (FPR)",
    pct(m["fpr"]),
    f"{m['fp']} of {m['fp'] + m['tn']}",
    delta_color="off",
    delta_arrow="off",
)
c[2].metric("Precision", pct(m["precision"]))
c[3].metric("Within budget?", "yes" if m["fpr"] <= budget + 1e-12 else "no")

fig = go.Figure()
bins = dict(start=lo, end=hi, size=(hi - lo) / 30)
fig.add_trace(
    go.Histogram(
        x=s[y == 0],
        name="good parts",
        xbins=bins,
        marker_color=series(0),
        opacity=0.75,
        hovertemplate="score %{x}<br>%{y} good parts<extra></extra>",
    )
)
fig.add_trace(
    go.Histogram(
        x=s[y == 1],
        name="defective",
        xbins=bins,
        marker_color=series(1),
        opacity=0.75,
        hovertemplate="score %{x}<br>%{y} defects<extra></extra>",
    )
)
ink = INK[mode()][0]
lines = (
    ("current", thr, "solid", 0.98),
    ("test-PR", t_pr, "dash", 0.86),
    ("calibrated", t_cal, "dot", 0.74),
)  # staggered so coinciding labels stay legible
for label, x, dash, y_label in lines:
    if x is None:
        continue
    fig.add_vline(x=x, line=dict(color=ink, dash=dash, width=1.5))
    fig.add_annotation(
        x=x,
        y=y_label,
        yref="paper",
        text=label,
        showarrow=False,
        xanchor="left",
        xshift=4,
        font=dict(color=ink, size=11),
        bgcolor="rgba(127,127,127,0.12)",
    )
fig.update_layout(barmode="overlay", bargap=0.04)
fig.update_xaxes(title="image anomaly score")
fig.update_yaxes(title="images")
show(style(fig, height=340, title=f"{cat}: score distribution"))

st.subheader("Which defect types get through?")
defects = test[test.label == 1].assign(flagged=lambda d: d.score >= thr)
per = defects.groupby("defect_type")["flagged"].agg(["mean", "size"]).reset_index()
per = per.sort_values("mean")
bar = go.Figure(
    go.Bar(
        x=per["mean"],
        y=per["defect_type"],
        orientation="h",
        marker=dict(color=series(1), cornerradius=4),
        text=[f"{v:.0%} of {n}" for v, n in zip(per["mean"], per["size"])],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.0%} caught<extra></extra>",
    )
)
bar.update_xaxes(range=[0, 1.15], tickformat=".0%", title="share caught at this threshold")
show(style(bar, height=60 + 36 * len(per)))

missed = test[(test.label == 1) & (test.score < thr)].sort_values("score")
if len(missed):
    with st.expander(f"{len(missed)} missed defects"):
        st.dataframe(missed[["image", "defect_type", "score"]], hide_index=True, width="stretch")
