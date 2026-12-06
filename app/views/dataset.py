"""MVTec AD overview (Week 1 EDA)."""

import pandas as pd
import streamlit as st

from common import figure, require_data

data = require_data()
st.title("Dataset: MVTec AD")
st.caption(
    "5 categories, defect-free images for fitting, labelled defect types for evaluation. "
    "Non-commercial research licence; images are not redistributed here."
)

summary = pd.DataFrame(data["eda"]["category_summary"] or [])
if len(summary):
    st.dataframe(
        summary.rename(
            columns={
                "n_train_good": "train (good)",
                "n_test_good": "test good",
                "n_test_defect": "test defective",
                "n_defect_subtypes": "defect types",
            }
        ),
        hide_index=True,
        width="stretch",
    )
a, b = st.columns(2)
with a:
    figure("eda/split_counts.png")
with b:
    figure("eda/defect_area.png", "Defect size as a share of the image (log scale).")
figure("eda/defect_subtypes.png")
cats = data["categories"]
cat = st.selectbox("Sample images", cats)
figure(f"eda/samples_{cat}.png", "Red = ground-truth defect mask.")
