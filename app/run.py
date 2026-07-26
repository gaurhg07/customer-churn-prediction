"""
app/app.py

Entry point for the Streamlit app. Run with:
    streamlit run app/app.py

Uses st.Page / st.navigation - the current recommended way to build a
multipage Streamlit app (more flexible than the older "magic pages/
folder" auto-discovery convention, since pages are registered
explicitly here instead of inferred from filenames).
"""

import sys
from pathlib import Path

# app.py lives at <project_root>/app/app.py - views/*.py need the
# project root on sys.path too, in order to "import config" and
# "from src...." exactly like every run_*.py script already does.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.theme import get_custom_css

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="\U0001F4B3",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_custom_css(), unsafe_allow_html=True)

pages = [
    st.Page("views/home.py", title="Home", icon="\U0001F3E0", default=True),
    st.Page("views/predict_customer.py", title="Predict Customer", icon="\U0001F52E"),
    st.Page("views/batch_prediction.py", title="Batch Prediction", icon="\U0001F4C1"),
    st.Page("views/model_insights.py", title="Model Insights", icon="\U0001F9E0"),
    st.Page("views/business_dashboard.py", title="Business Dashboard", icon="\U0001F4CA"),
]

current_page = st.navigation(pages)
current_page.run()
