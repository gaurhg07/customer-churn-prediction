"""
src/models/explain.py

SHAP-based explainability - both LOCAL (why did THIS customer get this
prediction) and GLOBAL (what drives churn across the customer base).

WHY SHAP SPECIFICALLY, INSTEAD OF EACH MODEL'S OWN "FEATURE IMPORTANCE":
    The winning model (config-driven, chosen in Phase 5) could be any
    of 6 very different types, and "feature importance" means something
    different - or doesn't exist at all - for each one:
        - Logistic Regression has coefficients
        - Decision Tree / Random Forest / XGBoost have .feature_importances_
        - SVM has no general-purpose importance (only interpretable for
          a linear kernel, not the RBF kernel used here)
        - KNN has NONE - it has no learned parameters to inspect at all,
          it just looks up nearby training points at prediction time
    SHAP is the one framework that explains ALL of these consistently,
    using the same underlying idea (each feature's fair-share
    contribution to the prediction, borrowed from cooperative game
    theory) regardless of model type - which is exactly why it can
    power one explanation UI no matter which of the 6 models won.

WHY EVERY MODEL TYPE USES THE SAME (SLOWER) EXPLAINER PATH:
    SHAP has faster, exact algorithms for tree-based and linear models
    (TreeExplainer, LinearExplainer), which shap.Explainer() can
    auto-select if you pass the raw model object. Tempting as that
    speedup is, different fast-path algorithms aren't guaranteed to
    explain the same output space (probability vs. raw log-odds)
    without version-specific defaults that can't be verified without
    running the code - and this sandbox has no way to run it at all.
    Rather than ship an inconsistency that might silently make one
    model's SHAP values mean something different from another's, every
    model type here explains classifier.predict_proba directly. That's
    slower for tree/linear models than it needs to be, but it
    guarantees the SAME thing is being explained - a probability -
    regardless of which of the 6 models actually won in Phase 5. This
    is exactly the kind of judgment call to revisit once you can
    actually run and compare both approaches for real.

PERFORMANCE:
    This generic approach's runtime scales with background-sample-size
    x n_features x n_customers-being-explained, which is why the
    background sample is kept deliberately small (see
    BACKGROUND_SAMPLE_SIZE) - without that, a live Streamlit page could
    hang, especially for the global (many-customer) view.

HONEST LIMITATION: shap isn't installed in the sandbox this project was
built in (no network access to add it), so nothing in this file could
be executed - only syntax-checked. Test this for real, on your machine,
before trusting it.
"""

import numpy as np
import pandas as pd
import shap

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Kept small deliberately - see the PERFORMANCE note above. Global
# (whole-portfolio) explanations use a larger sample since they're
# computed once and cached; local (single-customer) explanations reuse
# the same background but only ever explain 1 row at a time.
BACKGROUND_SAMPLE_SIZE = 60
GLOBAL_SAMPLE_SIZE = 100


class ChurnExplainer:
    """Wraps a fitted ChurnPredictor with SHAP explainability, reusing
    its exact preprocessing pipeline (prepare_features) so a customer
    gets explained in the same feature space the model actually sees.
    """

    def __init__(self, predictor, background_raw_df: pd.DataFrame):
        """
        Args:
            predictor: a loaded ChurnPredictor (see src/models/predict.py).
            background_raw_df: a sample of RAW customer rows (same
                columns as REQUIRED_RAW_COLUMNS) used as SHAP's
                reference distribution - typically a sample of the
                cleaned training data.
        """
        self.predictor = predictor
        self.background_raw_df = background_raw_df

        background_sample = background_raw_df.sample(
            n=min(BACKGROUND_SAMPLE_SIZE, len(background_raw_df)),
            random_state=42,
        )
        X_background = predictor.prepare_features(background_sample)
        self.feature_names = list(X_background.columns)

        # churn_model.joblib is an imblearn Pipeline([("smote", SMOTE),
        # ("model", classifier)]) - SMOTE is a training-time-only step
        # and irrelevant to explaining a prediction, so SHAP explains
        # the inner classifier directly, not the whole pipeline.
        classifier = predictor.model.named_steps["model"]
        logger.info(f"Building SHAP explainer for {type(classifier).__name__} "
                    f"with a {len(X_background)}-row background sample")

        self.explainer = shap.Explainer(
            lambda X: classifier.predict_proba(X)[:, 1], X_background
        )

    def explain_customer(self, raw_df_single_row: pd.DataFrame):
        """Return (probability_contributions, base_value) for ONE
        customer: a list of (feature_name, shap_value) pairs, where a
        positive value pushed the prediction TOWARD churn and a
        negative value pushed it TOWARD staying.
        """
        X_transformed = self.predictor.prepare_features(raw_df_single_row)
        shap_result = self.explainer(X_transformed)

        values = np.array(shap_result.values).reshape(-1)
        base_value = float(np.array(shap_result.base_values).reshape(-1)[0])

        contributions = list(zip(self.feature_names, values.tolist()))
        return contributions, base_value

    def explain_global(self, raw_sample_df: pd.DataFrame = None):
        """Return mean absolute SHAP value per feature across a sample
        of customers - the "what drives churn overall" view for the
        Model Insights page.

        Args:
            raw_sample_df: raw customer rows to explain. If not given,
                reuses the same background sample sitting behind this
                explainer (fine for an illustrative global view; pass
                a larger, separate sample for a more thorough one).
        """
        if raw_sample_df is None:
            raw_sample_df = self.background_raw_df
        sample = raw_sample_df.sample(
            n=min(GLOBAL_SAMPLE_SIZE, len(raw_sample_df)), random_state=42
        ) if len(raw_sample_df) > GLOBAL_SAMPLE_SIZE else raw_sample_df

        X_transformed = self.predictor.prepare_features(sample)
        shap_result = self.explainer(X_transformed)

        mean_abs_shap = np.abs(np.array(shap_result.values)).mean(axis=0)
        importance_df = pd.DataFrame({
            "Feature": self.feature_names,
            "MeanAbsSHAP": mean_abs_shap,
        }).sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)

        return importance_df
