"""
src/data/clean_data.py

Phase 2: cleans the raw dataset.

The cleaning happens in a deliberate order, and the order matters:

  1. NEUTRALIZE domain-impossible values first (CreditScore=-1, Age=200).
     These aren't "extreme but real" data points - they're data entry
     errors. Treating them as missing (rather than as legitimate
     extreme values) stops them from distorting the median/statistics
     used in the next step.

  2. IMPUTE missing values - including the ones step 1 just created -
     using a strategy suited to each column's type (median for numeric,
     mode for categorical).

  3. CAP remaining statistical outliers in Balance using IQR. Balance
     has no hard domain ceiling the way Age or CreditScore do (a
     genuinely wealthy customer COULD have a large balance), so a
     statistical method is more appropriate here than a hard domain
     rule. Capping (not deleting) keeps every row - and its churn
     label - intact, while stopping a few extreme values from
     dominating scale-sensitive models like Logistic Regression, KNN,
     and SVM later.

FIT vs TRANSFORM, THE SAME WAY THE PREPROCESSOR WORKS:
    Building the Streamlit app (Phase 7) surfaced a real bug: calling
    this function on a small uploaded batch would recompute a brand
    new median/mode from just THAT batch, instead of reusing the
    median/mode the model was actually trained on. A batch of 3
    customers with 1 missing CreditScore would get imputed using the
    median of the other 2 - nothing like the true population median
    from 8,000+ training rows. That's the same category of bug Phase 6
    found with SMOTE and cross-validation: statistics computed from the
    wrong data.

    So clean_data() now works like the preprocessor: called with
    reference_values=None (training time - see run_cleaning.py), it
    COMPUTES fresh statistics and returns them for saving. Called with
    reference_values provided (inference time - see
    src/models/predict.py), it REUSES those fixed values instead of
    recomputing anything. Domain rules (VALID_RANGES) never change
    between the two cases - they're facts about the world, not
    statistics learned from data, so there's nothing to leak.
"""

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Domain-known valid ranges - NOT statistically derived. These come from
# what's actually possible in the real world, not from the data itself.
VALID_RANGES = {
    "CreditScore": (300, 850),  # standard FICO-style scoring range
    "Age": (18, 100),           # bank account holders are adults
}

NUMERIC_IMPUTE_COLS = ["CreditScore", "Age", "EstimatedSalary"]
CATEGORICAL_IMPUTE_COLS = ["Geography"]
OUTLIER_CAPPED_COLS = ["Balance"]


def _neutralize_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Convert domain-impossible values to NaN so they get imputed
    properly instead of distorting statistics as if they were real.
    Uses fixed domain rules only - safe to reuse at inference time
    exactly as-is, nothing here is learned from training data."""
    df = df.copy()
    for col, (low, high) in VALID_RANGES.items():
        invalid_mask = (df[col] < low) | (df[col] > high)
        n_invalid = int(invalid_mask.sum())
        if n_invalid:
            logger.info(f"{col}: {n_invalid} value(s) outside valid range "
                        f"[{low}, {high}] -> treating as missing")
            df.loc[invalid_mask, col] = np.nan
    return df


def _impute_missing_values(df: pd.DataFrame, imputation_values: dict = None):
    """Fill missing values using a strategy suited to each column's type.

    Args:
        df: data to clean.
        imputation_values: if provided, REUSE these fixed values instead
            of computing fresh ones from df (inference-time behavior).
            If None, compute fresh median/mode from df and return them
            (training-time behavior).

    Returns:
        (cleaned_df, imputation_values_used) - imputation_values_used is
        the dict that was actually applied, so training-time callers can
        save exactly what got used.
    """
    df = df.copy()
    is_training = imputation_values is None
    if is_training:
        imputation_values = {}

    for col in NUMERIC_IMPUTE_COLS:
        if is_training:
            imputation_values[col] = float(df[col].median())
        fill_value = imputation_values[col]

        n_missing = int(df[col].isnull().sum())
        if n_missing:
            df[col] = df[col].fillna(fill_value)
            logger.info(f"{col}: imputed {n_missing} missing value(s) "
                        f"with median ({fill_value:.1f})")

    for col in CATEGORICAL_IMPUTE_COLS:
        if is_training:
            imputation_values[col] = df[col].mode()[0]
        fill_value = imputation_values[col]

        n_missing = int(df[col].isnull().sum())
        if n_missing:
            df[col] = df[col].fillna(fill_value)
            logger.info(f"{col}: imputed {n_missing} missing value(s) "
                        f"with mode ('{fill_value}')")

    return df, imputation_values


def _cap_statistical_outliers(df: pd.DataFrame, outlier_bounds: dict = None):
    """Cap (Winsorize) extreme values using the IQR method instead of
    deleting rows - this keeps every churn label in the dataset intact.

    Same fit/reuse split as _impute_missing_values above, and for the
    identical reason: IQR bounds computed from a small inference batch
    would be meaningless (or even undefined, for a batch of 1 row) -
    the bounds learned from training data are what should apply.
    """
    df = df.copy()
    is_training = outlier_bounds is None
    if is_training:
        outlier_bounds = {}

    for col in OUTLIER_CAPPED_COLS:
        if is_training:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            outlier_bounds[col] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
        lower_bound, upper_bound = outlier_bounds[col]

        n_outliers = int(((df[col] < lower_bound) | (df[col] > upper_bound)).sum())
        if n_outliers:
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
            logger.info(f"{col}: capped {n_outliers} statistical outlier(s) "
                        f"to [{lower_bound:.1f}, {upper_bound:.1f}]")

    return df, outlier_bounds


def clean_data(df: pd.DataFrame, reference_values: dict = None):
    """Run the full Phase 2 cleaning pipeline. See the module docstring
    for why the three steps happen in this specific order, and for why
    this function behaves differently at training time vs inference time.

    Args:
        df: data to clean.
        reference_values: None at training time (computes and returns
            fresh statistics). A dict with "imputation" and
            "outlier_bounds" keys at inference time (reuses those
            instead of recomputing anything from df).

    Returns:
        (cleaned_df, reference_values_used_or_computed)
    """
    logger.info(f"Starting cleaning on {len(df):,} rows")
    is_training = reference_values is None

    df = _neutralize_impossible_values(df)
    df, imputation_values = _impute_missing_values(
        df, None if is_training else reference_values["imputation"]
    )
    df, outlier_bounds = _cap_statistical_outliers(
        df, None if is_training else reference_values["outlier_bounds"]
    )

    result_reference_values = {
        "imputation": imputation_values,
        "outlier_bounds": outlier_bounds,
    }

    remaining_missing = int(df.isnull().sum().sum())
    logger.info(f"Cleaning complete. Remaining missing values: {remaining_missing}")

    return df, result_reference_values
