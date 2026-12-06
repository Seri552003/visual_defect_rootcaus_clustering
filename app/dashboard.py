"""
Project dashboard.

    streamlit run app/dashboard.py

Pages live in app/views/. Data comes from results/ (see app/common.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Defect root-cause dashboard", layout="wide")

VIEWS = Path(__file__).resolve().parent / "views"
pages = [
    st.Page(VIEWS / "overview.py", title="Overview", default=True),
    st.Page(VIEWS / "detection.py", title="1 · Detection"),
    st.Page(VIEWS / "threshold.py", title="2 · Threshold explorer"),
    st.Page(VIEWS / "clustering.py", title="3 · Root-cause clustering"),
    st.Page(VIEWS / "transfer.py", title="4 · Unseen-category transfer"),
    st.Page(VIEWS / "dataset.py", title="Dataset"),
]
st.navigation(pages).run()
