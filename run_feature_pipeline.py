"""
run_feature_pipeline.py

Runs Phase 3 end to end, in the order that actually matters:

    load -> drop IDs -> engineer -> select -> SPLIT -> fit preprocessor
    on train only -> transform both -> SMOTE on train only -> save

How to run:
    python run_feature_pipeline.py
"""

import sys
from pathlib import Path

import joblib
import json
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.features.engineer_features import drop_id_columns, engineer_features
from src.features.select_features import check_multicollinearity, select_features
from src.features.encode_scale import build_preprocessor, CONTINUOUS_FEATURES
from src.features.handle_imbalance import split_data, apply_smote
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    # --- Load Phase 2's output ---
    input_path = config.PROCESSED_DATA_DIR / config.PROCESSED_DATA_FILENAME
    df = pd.read_csv(input_path)
    print(f"Loaded cleaned data: {df.shape}")

    # --- Step 1: drop IDs, engineer new features ---
    df = drop_id_columns(df)
    df = engineer_features(df)

    candidate_features = [c for c in df.columns if c != config.TARGET_COLUMN]

    # --- Step 2: feature selection ---
    print("\n" + "=" * 60)
    print("FEATURE SELECTION")
    print("=" * 60)
    check_multicollinearity(df, CONTINUOUS_FEATURES)
    selected_features = select_features(df, candidate_features)
    print(f"\nFinal feature set ({len(selected_features)}): {selected_features}")

    X = df[selected_features]
    y = df[config.TARGET_COLUMN]

    # --- Step 3: split BEFORE any fitting or resampling ---
    print("\n" + "=" * 60)
    print("TRAIN/TEST SPLIT (before any preprocessing is fit)")
    print("=" * 60)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # --- Step 4: fit preprocessor on TRAIN ONLY, transform both ---
    print("\n" + "=" * 60)
    print("ENCODING & SCALING (fit on train, applied to both)")
    print("=" * 60)
    preprocessor = build_preprocessor(selected_features)
    X_train_transformed = preprocessor.fit_transform(X_train, y_train)
    X_test_transformed = preprocessor.transform(X_test)
    print(f"Transformed shape - train: {X_train_transformed.shape}, "
          f"test: {X_test_transformed.shape}")

    # --- Step 5: SMOTE on the (transformed) TRAINING set only ---
    print("\n" + "=" * 60)
    print("CLASS IMBALANCE HANDLING (SMOTE, training set only)")
    print("=" * 60)
    X_train_resampled, y_train_resampled = apply_smote(X_train_transformed, y_train)

    # --- Save everything Phase 4 will need ---
    X_train_resampled.to_csv(config.PROCESSED_DATA_DIR / "X_train.csv", index=False)
    y_train_resampled.to_csv(config.PROCESSED_DATA_DIR / "y_train.csv", index=False)
    X_test_transformed.to_csv(config.PROCESSED_DATA_DIR / "X_test.csv", index=False)
    y_test.to_csv(config.PROCESSED_DATA_DIR / "y_test.csv", index=False)

    # --- ALSO save the pre-SMOTE training data - Phase 6's cross-validated
    # hyperparameter search needs THIS version, so it can apply SMOTE fresh
    # inside each fold instead of reusing an already-globally-resampled set
    # (which would leak near-duplicate rows across fold boundaries) ---
    X_train_transformed.to_csv(
        config.PROCESSED_DATA_DIR / config.PRESMOTE_X_TRAIN_FILENAME, index=False
    )
    y_train.to_csv(
        config.PROCESSED_DATA_DIR / config.PRESMOTE_Y_TRAIN_FILENAME, index=False
    )

    preprocessor_path = config.MODELS_DIR / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)

    # The app (Phase 7+) needs this EXACT list to reconstruct the same
    # feature set at inference time - it must never be recomputed by
    # re-running select_features() on new data, since a single customer
    # typed into a form has no "mutual information with the target" to
    # compute (there's no target yet - that's the whole point).
    with open(config.MODELS_DIR / "selected_features.json", "w") as f:
        json.dump(selected_features, f, indent=2)

    print(f"\nSaved train/test CSVs to {config.PROCESSED_DATA_DIR}/")
    print(f"Saved pre-SMOTE training data for Phase 6's use too "
          f"({config.PRESMOTE_X_TRAIN_FILENAME})")
    print(f"Saved fitted preprocessor to {preprocessor_path}")
    print(f"\nFinal training shape (post-SMOTE): {X_train_resampled.shape}")
    print(f"Final test shape (untouched, real-world ratio): {X_test_transformed.shape}")


if __name__ == "__main__":
    main()
