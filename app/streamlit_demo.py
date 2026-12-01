"""
Interactive threshold explorer.

    streamlit run app/streamlit_demo.py

Reads cached detection outputs (results/cache/<method>/<category>/test.npz,
written by scripts/run_baseline.sh) and lets you move the image threshold to
see the recall / false-positive trade-off, the confusion matrix and the
anomaly maps of the images that flip.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.threshold_analysis import (  # noqa: E402
    calibrate_on_normals,
    confusion_at,
    select_operating_point,
)
from src.models.anomaly_detector import Prediction  # noqa: E402

st.set_page_config(page_title="Defect threshold explorer", layout="wide")
st.title("Defect detection — threshold explorer")

cache_root = Path(st.sidebar.text_input("Cache directory", str(ROOT / "results" / "cache")))
methods = sorted(p.name for p in cache_root.glob("*") if p.is_dir()) if cache_root.exists() else []
if not methods:
    st.warning("No cached predictions found. Run `bash scripts/run_baseline.sh` first.")
    st.stop()
method = st.sidebar.selectbox("Method", methods)
cats = sorted(p.name for p in (cache_root / method).glob("*") if (p / "test.npz").exists())
category = st.sidebar.selectbox("Category", cats)
budget = st.sidebar.slider("False-positive budget", 0.0, 0.3, 0.05, 0.01)


@st.cache_data
def load(path: str):
    return Prediction.load(path)


test = load(str(cache_root / method / category / "test.npz"))
calib_path = cache_root / method / category / "calib.npz"
calib = load(str(calib_path)) if calib_path.exists() else None

op_test = select_operating_point(test.labels, test.image_scores, budget)
lo, hi = float(test.image_scores.min()), float(test.image_scores.max())
default = float(np.clip(op_test.threshold, lo, hi))
thr = st.slider("Image threshold", lo, hi, default, (hi - lo) / 500)
op = confusion_at(test.labels, test.image_scores, thr)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Recall", f"{op.recall:.1%}")
c2.metric("False-positive rate", f"{op.fpr:.1%}")
c3.metric("Precision", f"{op.precision:.1%}")
c4.metric("F1", f"{op.f1:.3f}")

msg = (
    f"Test-PR threshold at {budget:.0%} FPR: **{op_test.threshold:.3f}** "
    f"(recall {op_test.recall:.1%})"
)
if calib is not None:
    t_cal = calibrate_on_normals(calib.image_scores, budget)
    op_cal = confusion_at(test.labels, test.image_scores, t_cal)
    msg += (
        f" · normal-calibrated: **{t_cal:.3f}** (recall {op_cal.recall:.1%}, FPR {op_cal.fpr:.1%})"
    )
st.markdown(msg)

left, right = st.columns(2)
with left:
    st.subheader("Score distribution")
    df = pd.DataFrame({"score": test.image_scores, "type": test.defect_types})
    st.bar_chart(df.assign(bin=pd.cut(df.score, 40).astype(str))
                 .pivot_table(index="bin", columns="type", values="score", aggfunc="count")
                 .fillna(0))  # fmt: skip
with right:
    st.subheader("Per-subtype recall at this threshold")
    flagged = test.image_scores >= thr
    st.dataframe(pd.DataFrame({"type": test.defect_types, "flagged": flagged})
                 .groupby("type")["flagged"].agg(["mean", "size"])
                 .rename(columns={"mean": "flag rate", "size": "n"}))  # fmt: skip

st.subheader("Missed defects at this threshold")
missed = np.flatnonzero((test.labels == 1) & (test.image_scores < thr))[:6]
if len(missed) == 0:
    st.write("None.")
else:
    cols = st.columns(len(missed))
    for col, i in zip(cols, missed):
        amap = test.anomaly_maps[i].astype(np.float32)
        amap = (amap - amap.min()) / max(float(np.ptp(amap)), 1e-6)
        col.image(amap, caption=f"{test.defect_types[i]} ({test.image_scores[i]:.2f})", clamp=True)
