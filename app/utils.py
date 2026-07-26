"""
app/utils.py

Shared helpers used by more than one page - loading the predictor once
and caching it, so it isn't reloaded from disk on every single click.
Kept separate from src/models/predict.py specifically because this file
imports streamlit, and src/ is kept streamlit-free by design (see that
module's docstring for why).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import config
from src.models.predict import ChurnPredictor, REQUIRED_RAW_COLUMNS
from src.models.explain import ChurnExplainer


@st.cache_resource(show_spinner="Loading model...")
def get_predictor() -> ChurnPredictor:
    """Load the trained model, preprocessor, feature list, and cleaning
    reference values ONCE per app session.

    Streamlit reruns the entire script top-to-bottom on every single
    interaction (typing in a field, clicking a button). Without
    st.cache_resource, that would mean re-reading multiple joblib files
    off disk on every keystroke - this decorator keeps the loaded
    object alive across reruns instead.
    """
    return ChurnPredictor()


@st.cache_resource(show_spinner="Preparing explainability engine (this can take a moment)...")
def get_explainer(_predictor: ChurnPredictor) -> ChurnExplainer:
    """Build the SHAP explainer ONCE per session, reusing Phase 2's
    cleaned dataset as the background reference sample.

    The leading underscore on _predictor tells Streamlit's cache not to
    try to hash the ChurnPredictor object itself (it isn't hashable in
    a meaningful way) - the cache just keys on the fact this was called
    at all, which is fine here since there's only ever one predictor
    per session anyway.
    """
    cleaned_path = config.PROCESSED_DATA_DIR / config.PROCESSED_DATA_FILENAME
    if not cleaned_path.exists():
        raise FileNotFoundError(
            f"{cleaned_path} not found. Run run_cleaning.py first."
        )
    background_df = pd.read_csv(cleaned_path)[REQUIRED_RAW_COLUMNS]
    return ChurnExplainer(_predictor, background_df)
