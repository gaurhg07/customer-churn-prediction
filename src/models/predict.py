"""
src/models/predict.py

The single source of truth for turning raw customer data into a churn
prediction. Both the Streamlit prediction form and the batch CSV page
(Phase 7) call this exact code - meaning a single customer typed into a
web form and a batch of 10,000 customers from an uploaded CSV go through
the identical feature engineering, encoding, scaling, and model, with
zero risk of the two silently drifting apart from each other over time.

Deliberately has NO import of streamlit anywhere in this file. Keeping
inference logic separate from UI code means it can be tested directly,
the same way every other module in this project has been - unlike the
app/ files, which can only be syntax-checked since Streamlit itself
isn't installed in this sandbox.
"""

import json

import joblib
import pandas as pd

import config
from src.data.clean_data import clean_data, VALID_RANGES
from src.features.engineer_features import engineer_features
from src.utils.logger import get_logger

logger = get_logger(__name__)

# The raw columns a NEW customer (from a form or an uploaded CSV) must
# provide. Deliberately does NOT include RowNumber/CustomerId/Surname/
# Exited - those either don't exist yet (Exited, since that's what
# we're predicting) or carry no predictive signal (the ID columns
# Phase 3 dropped for the same reason).
REQUIRED_RAW_COLUMNS = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]


def _flag_rows_needing_cleanup(raw_df: pd.DataFrame) -> pd.Series:
    """True for any row that has a missing value OR a domain-impossible
    value (negative CreditScore, Age of 200, etc.) in the raw input -
    i.e. any row where the model's prediction is partly based on an
    imputed value rather than what was actually provided. Computed
    BEFORE cleaning, since cleaning is exactly what removes the signal
    this is trying to preserve for the end user."""
    has_missing = raw_df[REQUIRED_RAW_COLUMNS].isnull().any(axis=1)

    has_invalid = pd.Series(False, index=raw_df.index)
    for col, (low, high) in VALID_RANGES.items():
        has_invalid |= (raw_df[col] < low) | (raw_df[col] > high)

    return has_missing | has_invalid


class ChurnPredictor:
    """Loads the trained model, preprocessor, feature list, and cleaning
    reference values ONCE, then reuses them for every prediction.
    Reloading these from disk on every single prediction would be
    wasteful - especially for batch predictions running across
    thousands of rows at once.
    """

    def __init__(self):
        model_path = config.MODELS_DIR / config.FINAL_MODEL_FILENAME
        preprocessor_path = config.MODELS_DIR / "preprocessor.joblib"
        features_path = config.MODELS_DIR / "selected_features.json"
        cleaning_ref_path = config.MODELS_DIR / "cleaning_reference_values.json"

        for path in (model_path, preprocessor_path, features_path, cleaning_ref_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found. Run the pipeline scripts in order first: "
                    f"run_cleaning.py, run_feature_pipeline.py, run_model_training.py, "
                    f"run_model_evaluation.py, run_hyperparameter_tuning.py."
                )

        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        with open(features_path) as f:
            self.selected_features = json.load(f)
        with open(cleaning_ref_path) as f:
            self.cleaning_reference_values = json.load(f)

        logger.info("ChurnPredictor loaded model, preprocessor, cleaning "
                    f"reference values, and {len(self.selected_features)} "
                    f"selected features")

    def validate_columns(self, raw_df: pd.DataFrame) -> None:
        """Check the input has every column needed BEFORE attempting any
        cleaning or feature engineering - a missing column should
        produce one clear error message, not a confusing failure three
        functions deep."""
        missing = set(REQUIRED_RAW_COLUMNS) - set(raw_df.columns)
        if missing:
            raise ValueError(
                f"Missing required column(s): {sorted(missing)}. "
                f"Expected columns: {REQUIRED_RAW_COLUMNS}"
            )

    def prepare_features(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Run raw customer data through cleaning, feature engineering,
        and encoding/scaling - everything EXCEPT the final model call.

        Split out from predict() specifically so Phase 8's SHAP
        explainer can transform a customer into the exact same feature
        space the model actually sees, without duplicating this
        pipeline a second time. Both predict() below and
        ChurnExplainer (src/models/explain.py) call this one function.
        """
        df_clean, _ = clean_data(raw_df, reference_values=self.cleaning_reference_values)
        df_engineered = engineer_features(df_clean)
        X = df_engineered[self.selected_features]
        return self.preprocessor.transform(X)

    def predict(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Run raw customer data through the full inference pipeline:
        clean -> engineer features -> select -> encode/scale -> predict.

        This is the SAME pipeline training used, in the same order,
        which is exactly why it lives in one shared function instead of
        being reimplemented separately for the form vs the batch page.

        Args:
            raw_df: one or more rows of raw customer data with the
                original column names (see REQUIRED_RAW_COLUMNS). Can
                contain missing values or out-of-range values - cleaning
                handles both, using the training set's own reference
                statistics rather than anything recomputed from this
                batch (see clean_data.py for why that distinction matters).

        Returns:
            A copy of raw_df with three columns added:
                ChurnProbability - float, 0.0 to 1.0
                ChurnPrediction  - "Churn" or "Stay" (using the model's
                    default 0.5 probability threshold)
                DataWasIncomplete - True if this row had a missing or
                    out-of-range value that had to be imputed - a
                    prediction based on estimated data is still useful,
                    but an analyst should be able to tell the difference
                    at a glance rather than trust every row equally.
        """
        self.validate_columns(raw_df)

        needed_cleanup = _flag_rows_needing_cleanup(raw_df)
        X_transformed = self.prepare_features(raw_df)

        probabilities = self.model.predict_proba(X_transformed)[:, 1]
        predictions = self.model.predict(X_transformed)

        result = raw_df.copy()
        result["ChurnProbability"] = probabilities
        result["ChurnPrediction"] = pd.Series(predictions).map(
            {1: "Churn", 0: "Stay"}
        ).values
        result["DataWasIncomplete"] = needed_cleanup.values
        return result
