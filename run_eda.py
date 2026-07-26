"""
run_eda.py

Runs the full Phase 1 exploratory data analysis: loads the raw data,
prints a structured data-quality summary, generates every EDA chart,
and prints a plain-English summary of what the data is actually saying.

How to run:
    python run_eda.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.data.load_data import load_raw_data
from src.visualization.eda_plots import generate_all_eda_plots
from src.utils.logger import get_logger

logger = get_logger(__name__)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)


def print_data_quality_summary(df: pd.DataFrame) -> None:
    """Print shape, dtypes, missing values, and duplicates - the things
    Phase 2 (cleaning) needs to know about before it can do its job."""
    print("\n" + "=" * 60)
    print("DATA QUALITY SUMMARY")
    print("=" * 60)

    print(f"\nShape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

    print("\n--- Data types ---")
    print(df.dtypes.value_counts().to_string())

    print("\n--- Missing values ---")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("None found.")
    else:
        print(missing.to_string())

    n_duplicates = df.duplicated().sum()
    print(f"\n--- Duplicate rows: {n_duplicates} ---")

    n_duplicate_ids = df["CustomerId"].duplicated().sum()
    print(f"--- Duplicate CustomerIds: {n_duplicate_ids} ---")


def print_findings_summary(df: pd.DataFrame) -> None:
    """Print a short, plain-English summary of the strongest patterns,
    computed live from whatever data is actually loaded (so this stays
    accurate even if you swap in the real dataset later)."""
    target = config.TARGET_COLUMN
    overall_rate = df[target].mean()

    geo_rates = df.groupby("Geography")[target].mean().sort_values(ascending=False)
    top_geo = geo_rates.index[0]

    active_rates = df.groupby("IsActiveMember")[target].mean()
    inactive_rate = active_rates.get(0, float("nan"))
    active_rate = active_rates.get(1, float("nan"))

    product_rates = df.groupby("NumOfProducts")[target].mean().sort_values(ascending=False)
    riskiest_product_count = product_rates.index[0]

    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)
    print(f"""
1. Overall churn rate is {overall_rate:.1%} - this is an imbalanced
   classification problem. Plain accuracy will be a misleading metric;
   Phase 5 will lean on precision, recall, F1, and ROC-AUC instead.

2. Geography matters a lot: {top_geo} customers churn at
   {geo_rates.iloc[0]:.1%}, compared to {geo_rates.iloc[-1]:.1%} for
   {geo_rates.index[-1]}. Geography will likely be one of the stronger
   predictive features.

3. Active vs inactive membership shows a big gap: inactive members
   churn at {inactive_rate:.1%} vs {active_rate:.1%} for active members.
   This looks like both a strong predictive signal AND a lever the
   business could actually act on (re-engagement campaigns).

4. Customers holding {riskiest_product_count} products churn the most
   ({product_rates.iloc[0]:.1%}) - counterintuitively, MORE products
   correlates with higher churn past a certain point, not lower. Worth
   digging into in the retention-recommendations logic later.
""")


def main() -> None:
    df = load_raw_data()

    print_data_quality_summary(df)
    print_findings_summary(df)

    logger.info("Generating EDA charts...")
    saved_paths = generate_all_eda_plots(df)
    print(f"\nSaved {len(saved_paths)} charts to {config.FIGURES_DIR}/:")
    for path in saved_paths:
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()
