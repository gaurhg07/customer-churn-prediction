"""
app/views/home.py

Landing page: what this tool does, current model performance, and
honest disclosure about the synthetic dataset. Executed as a page by
st.navigation - see app/app.py.
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import streamlit as st

import config

st.title("Customer Churn Prediction System")
st.markdown(
    "An end-to-end churn risk tool for retention teams: score individual "
    "customers, run batch predictions across a whole portfolio, and see "
    "*why* the model flagged each one - not just a probability."
)

st.markdown("---")

metadata_path = config.MODELS_DIR / "model_metadata.json"
if metadata_path.exists():
    with open(metadata_path) as f:
        metadata = json.load(f)

    st.subheader("Current production model")
    tuned = metadata["tuned_metrics"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model", metadata["model_name"])
    col2.metric("ROC-AUC", f"{tuned['ROC-AUC']:.3f}")
    col3.metric("Recall", f"{tuned['Recall']:.1%}")
    col4.metric("Precision", f"{tuned['Precision']:.1%}")
    st.caption(
        "ROC-AUC decided which model architecture won (Phase 5) - "
        "Recall and Precision show the practical tradeoff of where the "
        "decision threshold currently sits."
    )
else:
    st.warning(
        "No trained model found yet. Run the pipeline scripts in order first: "
        "run_cleaning.py -> run_feature_pipeline.py -> run_model_training.py -> "
        "run_model_evaluation.py -> run_hyperparameter_tuning.py."
    )

st.markdown("---")

col_a, col_b = st.columns(2)
with col_a:
    st.markdown("#### \U0001F52E Predict Customer")
    st.markdown(
        "Score a single customer by entering their details into a form - "
        "useful for a retention call happening right now."
    )
with col_b:
    st.markdown("#### \U0001F4C1 Batch Prediction")
    st.markdown(
        "Upload a CSV of customers and score all of them at once - "
        "useful for a weekly portfolio-wide risk review."
    )

st.markdown("---")

st.markdown(
    '<div class="data-quality-note">'
    "<strong>On the data:</strong> this model is trained on a synthetic "
    "dataset engineered to match the structure and statistical patterns "
    "of real bank customer churn data (including realistic missing "
    "values and outliers), not real customer records. Churn drivers "
    "(inactive membership, geography, product count) were deliberately "
    "modeled on patterns that hold up in real published churn analyses. "
    "See the README for the full disclosure."
    "</div>",
    unsafe_allow_html=True,
)
