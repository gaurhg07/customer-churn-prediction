"""
run_model_training.py

Runs Phase 4: loads Phase 3's SMOTE-balanced training data and trains
all 6 required models at baseline (untuned) settings.

Note: this deliberately does NOT touch X_test/y_test at all. Phase 5 is
the first time the test set gets used - loading it here "just to peek"
is exactly the kind of habit that leads to accidentally-leaked test data.

How to run:
    python run_model_training.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.models.train_models import train_all_models
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    X_train = pd.read_csv(config.PROCESSED_DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(config.PROCESSED_DATA_DIR / "y_train.csv").squeeze()

    print(f"Training on {len(X_train):,} rows "
          f"({y_train.mean():.1%} churn - should be ~50% thanks to SMOTE)\n")

    fitted_models = train_all_models(X_train, y_train)

    candidates_dir = config.MODELS_DIR / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    for name, model in fitted_models.items():
        safe_name = name.lower().replace(" ", "_")
        path = candidates_dir / f"{safe_name}.joblib"
        joblib.dump(model, path)

    print(f"\nSaved {len(fitted_models)} candidate models to {candidates_dir}/")
    print("These are baseline models, not yet tuned - Phase 5 evaluates "
          "all of them on the test set; Phase 6 tunes the winner.")


if __name__ == "__main__":
    main()
