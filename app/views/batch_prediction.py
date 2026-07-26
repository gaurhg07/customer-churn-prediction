"""
app/views/batch_prediction.py

Batch CSV upload and prediction. Executed as a page by st.navigation -
see app/app.py.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.predict import REQUIRED_RAW_COLUMNS
from src.models.risk import get_risk_tier, RISK_TIER_COLORS
from app.utils import get_predictor

st.title("\U0001F4C1 Batch Prediction")
st.markdown(
    "Upload a CSV of customers to score all of them at once. Missing or "
    "out-of-range values are handled automatically, using the same "
    "cleaning rules the model was trained with - see the "
    "**Data was incomplete** column in the results to know which rows "
    "that applied to."
)

with st.expander("Required CSV columns"):
    st.code(", ".join(REQUIRED_RAW_COLUMNS))
    st.caption(
        "Extra columns (like CustomerId or Surname) are fine - they're "
        "simply ignored. Column names must match exactly."
    )

try:
    predictor = get_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Couldn't read that file as a CSV: {e}")
        st.stop()

    st.write(f"Loaded **{len(raw_df):,}** rows.")

    try:
        results_df = predictor.predict(raw_df)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    results_df["RiskTier"] = results_df["ChurnProbability"].apply(get_risk_tier)

    n_incomplete = int(results_df["DataWasIncomplete"].sum())
    n_churn = int((results_df["ChurnPrediction"] == "Churn").sum())
    n_high_risk = int((results_df["RiskTier"] == "High").sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers scored", f"{len(results_df):,}")
    col2.metric("Predicted to churn", f"{n_churn:,}", f"{n_churn / len(results_df):.1%} of batch")
    col3.metric("High risk tier", f"{n_high_risk:,}")
    col4.metric("Rows with incomplete data", f"{n_incomplete:,}")

    st.markdown("---")

    tier_order = ["Low", "Medium", "High"]
    tier_counts = results_df["RiskTier"].value_counts().reindex(tier_order, fill_value=0)
    fig = go.Figure(go.Bar(
        x=tier_order, y=tier_counts.values,
        marker_color=[RISK_TIER_COLORS[t] for t in tier_order],
        text=tier_counts.values, textposition="outside",
    ))
    fig.update_layout(
        template="plotly_dark", height=280, title="Risk tier distribution across this batch",
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")

    display_df = results_df.rename(columns={
        "DataWasIncomplete": "Data was incomplete", "RiskTier": "Risk Tier",
    })
    display_df = display_df.sort_values("ChurnProbability", ascending=False).copy()
    display_df["ChurnProbability"] = display_df["ChurnProbability"].apply(lambda p: f"{p:.1%}")
    st.dataframe(display_df, width="stretch", height=420)

    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download full results as CSV",
        data=csv_bytes,
        file_name="churn_predictions.csv",
        mime="text/csv",
        type="primary",
    )
