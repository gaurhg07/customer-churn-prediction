"""
app/views/model_insights.py

Global feature importance: what drives churn across the customer base
as a whole, not just for one customer. Executed as a page by
st.navigation - see app/app.py.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import plotly.graph_objects as go
import streamlit as st

from app.theme import COLOR_ACCENT
from app.utils import get_predictor, get_explainer

st.title("\U0001F9E0 Model Insights")
st.markdown(
    "What drives churn predictions across the customer base as a "
    "whole, computed with SHAP - the same explainability method behind "
    "each individual prediction on the **Predict Customer** page."
)

try:
    predictor = get_predictor()
    explainer = get_explainer(predictor)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.spinner("Computing feature importance across a sample of customers..."):
    importance_df = explainer.explain_global()

importance_df["CleanFeature"] = importance_df["Feature"].apply(
    lambda f: f.split("__")[-1] if "__" in f else f
)
plot_df = importance_df.sort_values("MeanAbsSHAP", ascending=True)

fig = go.Figure(go.Bar(
    x=plot_df["MeanAbsSHAP"], y=plot_df["CleanFeature"], orientation="h",
    marker_color=COLOR_ACCENT,
))
fig.update_layout(
    template="plotly_dark", height=max(400, 28 * len(plot_df)),
    xaxis_title="Mean |SHAP value| (average impact on churn probability)",
    margin=dict(l=10, r=20, t=20, b=40),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
)
st.plotly_chart(fig, width="stretch")

st.caption(
    "Longer bars mean that feature moves the model's prediction more, "
    "on average, across a sample of customers - regardless of whether "
    "it pushes toward churn or toward staying for any single customer. "
    "For direction on a specific customer, use the Predict Customer page."
)

with st.expander("Why SHAP instead of the model's own feature importance?"):
    st.markdown(
        "The winning model could be any of 6 very different types. "
        "Logistic Regression has coefficients, tree models have "
        "`.feature_importances_`, but SVM has no general-purpose "
        "importance and KNN has none at all - it has no learned "
        "parameters to inspect, it just looks up nearby training points "
        "at prediction time. SHAP explains all of these consistently "
        "using the same underlying method, which is what makes one "
        "explainability page possible regardless of which model won."
    )
