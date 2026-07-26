"""
run_model_evaluation.py

Runs Phase 5: loads every candidate model from Phase 4, evaluates each
one on the untouched test set (Accuracy, Precision, Recall, F1-Score,
ROC-AUC), automatically selects the winner, and saves everything Phase
6 needs to pick up from here.

How to run:
    python run_model_evaluation.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.models.evaluate_models import (
    load_candidate_models, evaluate_all_models, select_best_model,
)
from src.visualization.model_plots import (
    plot_roc_curves, plot_confusion_matrices, plot_metric_comparison,
)
from src.utils.experiment_log import log_experiment
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    X_test = pd.read_csv(config.PROCESSED_DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(config.PROCESSED_DATA_DIR / "y_test.csv").squeeze()

    models = load_candidate_models()
    print(f"Evaluating {len(models)} candidate model(s) on {len(X_test):,} "
          f"untouched test rows ({y_test.mean():.1%} churn - real-world ratio)\n")

    comparison_df = evaluate_all_models(models, X_test, y_test)

    print("=" * 78)
    print(f"MODEL COMPARISON (sorted by {config.PRIMARY_SELECTION_METRIC})")
    print("=" * 78)
    print(comparison_df.round(3).to_string(index=False))

    best_model_name = select_best_model(comparison_df)
    best_row = comparison_df[comparison_df["Model"] == best_model_name].iloc[0]

    print("\n" + "=" * 78)
    print(f"WINNER: {best_model_name}")
    print("=" * 78)
    print(f"Selected on {config.PRIMARY_SELECTION_METRIC} = "
          f"{best_row[config.PRIMARY_SELECTION_METRIC]:.3f}")
    print("(ROC-AUC is threshold-independent - it picks the best MODEL. "
          "Where to set the decision threshold is a separate, business-driven\n"
          " call, made explicitly in Phase 8's risk tiers.)")

    # --- Persist everything downstream phases need ---
    comparison_df.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    log_experiment(comparison_df, phase_label="Phase 5 - baseline comparison")

    best_model_info = {
        "model_name": best_model_name,
        "selection_metric": config.PRIMARY_SELECTION_METRIC,
        "metrics": {k: float(v) for k, v in best_row.drop("Model").items()},
    }
    with open(config.MODELS_DIR / "best_model_info.json", "w") as f:
        json.dump(best_model_info, f, indent=2)

    # --- Charts ---
    plot_roc_curves(models, X_test, y_test)
    plot_confusion_matrices(models, X_test, y_test)
    plot_metric_comparison(comparison_df)

    print(f"\nSaved comparison table + experiment log to {config.REPORTS_DIR}/")
    print(f"Saved best_model_info.json to {config.MODELS_DIR}/")
    print(f"Saved 3 charts to {config.FIGURES_DIR}/")


if __name__ == "__main__":
    main()
