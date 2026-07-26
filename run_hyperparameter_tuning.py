"""
run_hyperparameter_tuning.py

Runs Phase 6: reads which model Phase 5 selected, tunes ONLY that
model's hyperparameters, evaluates the tuned version on the same
untouched test set, and saves the final production model.

How to run:
    python run_hyperparameter_tuning.py
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.models.tune_model import tune_model
from src.models.evaluate_models import evaluate_model
from src.utils.experiment_log import log_experiment
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _json_safe(value):
    """RandomizedSearchCV's best_params_ can contain numpy scalar types
    (np.float64, np.int64), which json.dump() can't serialize directly.
    This converts anything with a numpy-style .item() method to a plain
    Python type, and leaves everything else untouched."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if hasattr(value, "item"):
        return value.item()
    return value


def main() -> None:
    # --- Find out which model Phase 5 crowned the winner ---
    info_path = config.MODELS_DIR / "best_model_info.json"
    if not info_path.exists():
        raise FileNotFoundError(
            f"{info_path} not found. Run run_model_evaluation.py (Phase 5) first."
        )
    with open(info_path) as f:
        best_model_info = json.load(f)

    model_name = best_model_info["model_name"]
    baseline_metrics = best_model_info["metrics"]

    print(f"Phase 5 selected: {model_name}")
    print("Baseline (untuned) metrics: " +
          ", ".join(f"{k}={v:.3f}" for k, v in baseline_metrics.items()))

    # --- Load data ---
    # Deliberately the PRE-SMOTE training data - tune_model() applies
    # SMOTE itself, fresh inside each CV fold. See tune_model.py's
    # module docstring for the leakage bug this avoids.
    X_train = pd.read_csv(config.PROCESSED_DATA_DIR / config.PRESMOTE_X_TRAIN_FILENAME)
    y_train = pd.read_csv(config.PROCESSED_DATA_DIR / config.PRESMOTE_Y_TRAIN_FILENAME).squeeze()
    X_test = pd.read_csv(config.PROCESSED_DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(config.PROCESSED_DATA_DIR / "y_test.csv").squeeze()

    # --- Tune ---
    print(f"\nTuning {model_name}...")
    tuned_model, best_params, cv_score = tune_model(model_name, X_train, y_train)
    print(f"Best cross-validated ROC-AUC during search: {cv_score:.3f}")
    print(f"Best hyperparameters: {best_params}")

    # --- Evaluate the tuned model on the SAME untouched test set ---
    tuned_metrics = evaluate_model(tuned_model, X_test, y_test)

    print("\n" + "=" * 55)
    print(f"BEFORE vs AFTER TUNING ({model_name})")
    print("=" * 55)
    print(f"{'Metric':<12}{'Baseline':<12}{'Tuned':<12}{'Change'}")
    for metric in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
        before = baseline_metrics[metric]
        after = tuned_metrics[metric]
        delta = after - before
        sign = "+" if delta >= 0 else ""
        print(f"{metric:<12}{before:<12.3f}{after:<12.3f}{sign}{delta:.3f}")

    # --- Save the final production model ---
    final_model_path = config.MODELS_DIR / config.FINAL_MODEL_FILENAME
    joblib.dump(tuned_model, final_model_path)
    print(f"\nSaved final tuned model to {final_model_path}")

    # --- Save complete metadata - the app and README both read this ---
    metadata = {
        "model_name": model_name,
        "best_hyperparameters": _json_safe(best_params),
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": {k: float(v) for k, v in tuned_metrics.items()},
        "cv_roc_auc_during_search": float(cv_score),
    }
    metadata_path = config.MODELS_DIR / "model_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata to {metadata_path}")

    # --- Log this run to the same experiment history Phase 5 started ---
    tuned_row = pd.DataFrame([{"Model": f"{model_name} (tuned)", **tuned_metrics}])
    log_experiment(tuned_row, phase_label="Phase 6 - hyperparameter tuning")


if __name__ == "__main__":
    main()
