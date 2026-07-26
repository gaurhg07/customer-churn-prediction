"""
src/models/evaluate_models.py

Phase 5: evaluates every candidate model from Phase 4 on the untouched
test set, and automatically selects the winner.

This is the FIRST module in the whole project that touches the test
set. Every earlier phase deliberately avoided it - that discipline is
exactly what makes the numbers computed here trustworthy.
"""

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Maps the safe filenames Phase 4 saved (spaces -> underscores, lowercase)
# back to their proper display names for tables and charts.
DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM",
    "knn": "KNN",
}


def load_candidate_models() -> dict:
    """Load every model Phase 4 saved to models/saved/candidates/.

    Works with however many models are actually present - if one is
    missing (the way XGBoost is missing in a sandbox without it
    installed), this simply evaluates whatever candidates DO exist
    instead of crashing.
    """
    candidates_dir = config.MODELS_DIR / "candidates"
    models = {}
    for file_path in sorted(candidates_dir.glob("*.joblib")):
        display_name = DISPLAY_NAMES.get(file_path.stem, file_path.stem)
        models[display_name] = joblib.load(file_path)

    if not models:
        raise FileNotFoundError(
            f"No candidate models found in {candidates_dir}. "
            f"Run run_model_training.py (Phase 4) first."
        )
    logger.info(f"Loaded {len(models)} candidate model(s): {list(models.keys())}")
    return models


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute all 5 required metrics for one model on the test set.

    Accuracy, Precision, Recall, and F1 all use the model's default
    0.5 probability threshold (via .predict()). ROC-AUC ignores the
    threshold entirely - it's computed from raw probabilities, which is
    exactly why it's used to pick the model architecture, before any
    threshold decision gets made.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }


def evaluate_all_models(models: dict, X_test, y_test) -> pd.DataFrame:
    """Evaluate every model and return one comparison table, sorted by
    the project's primary selection metric (best first)."""
    rows = []
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        rows.append({"Model": name, **metrics})
        logger.info(f"{name}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    comparison_df = pd.DataFrame(rows).sort_values(
        config.PRIMARY_SELECTION_METRIC, ascending=False
    ).reset_index(drop=True)
    return comparison_df


def select_best_model(comparison_df: pd.DataFrame) -> str:
    """Return the name of the winning model.

    The table is already sorted by config.PRIMARY_SELECTION_METRIC
    (ROC-AUC), so the winner is simply the first row. Keeping this as
    its own function - rather than just reading row 0 inline wherever
    it's needed - means the selection RULE lives in exactly one place,
    the same "control panel" philosophy as config.py.
    """
    best_model_name = comparison_df.iloc[0]["Model"]
    logger.info(f"Selected '{best_model_name}' as the best model "
                f"(by {config.PRIMARY_SELECTION_METRIC})")
    return best_model_name
