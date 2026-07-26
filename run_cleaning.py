"""
run_cleaning.py

Runs Phase 2: loads the raw data, cleans it, reports exactly what was
found and fixed, and saves the result to data/processed/.

How to run:
    python run_cleaning.py
"""

import sys
from pathlib import Path

import json
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.data.load_data import load_raw_data
from src.data.clean_data import clean_data
from src.visualization.eda_plots import plot_cleaning_impact
from src.utils.logger import get_logger

logger = get_logger(__name__)


def print_before_after(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("BEFORE vs AFTER CLEANING")
    print("=" * 60)
    print(f"{'Column':<18}{'Missing (before)':<20}{'Missing (after)'}")
    for col in raw_df.columns:
        before = raw_df[col].isnull().sum()
        if before > 0:
            after = clean_df[col].isnull().sum()
            print(f"{col:<18}{before:<20}{after}")

    print(f"\n{'Column':<15}{'Min (before)':<16}{'Max (before)':<16}"
          f"{'Min (after)':<16}{'Max (after)'}")
    for col in ["CreditScore", "Age", "Balance"]:
        print(f"{col:<15}{raw_df[col].min():<16.1f}{raw_df[col].max():<16.1f}"
              f"{clean_df[col].min():<16.1f}{clean_df[col].max():<16.1f}")


def main() -> None:
    raw_df = load_raw_data()
    clean_df, reference_values = clean_data(raw_df)

    print_before_after(raw_df, clean_df)

    output_path = config.PROCESSED_DATA_DIR / config.PROCESSED_DATA_FILENAME
    clean_df.to_csv(output_path, index=False)
    print(f"\nSaved cleaned dataset to {output_path}")
    print(f"Shape: {clean_df.shape}")

    # The app (Phase 7+) needs these exact reference values too - see
    # clean_data.py's module docstring for why recomputing them from a
    # small uploaded batch instead would be a bug, not a feature.
    reference_path = config.MODELS_DIR / "cleaning_reference_values.json"
    with open(reference_path, "w") as f:
        json.dump(reference_values, f, indent=2)
    print(f"Saved cleaning reference values to {reference_path}")

    chart_path = plot_cleaning_impact(raw_df, clean_df)
    print(f"Saved cleaning-impact chart to {chart_path}")


if __name__ == "__main__":
    main()
