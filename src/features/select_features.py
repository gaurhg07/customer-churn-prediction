"""
src/features/select_features.py

Phase 3, step 2: feature selection.

Two DIFFERENT questions get asked here, and they're easy to conflate:

  1. Redundancy check (multicollinearity): do any two FEATURES duplicate
     each other? This has nothing to do with the target.

  2. Relevance check (mutual information): does a feature actually
     relate to the TARGET at all?

For relevance, this deliberately uses mutual information instead of
Pearson correlation. Phase 1 found that NumOfProducts had almost zero
linear correlation with churn (+0.04) despite a huge, very real effect -
because the true relationship is U-shaped, and Pearson correlation is
blind to anything that isn't a straight line. Mutual information catches
non-linear relationships too, so it won't make that same mistake twice.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.feature_selection import mutual_info_classif

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def check_multicollinearity(
    df: pd.DataFrame, numeric_features: list, threshold: float = 0.85
) -> list:
    """Flag pairs of numeric features that are highly correlated WITH
    EACH OTHER (redundant information), not with the target."""
    corr_matrix = df[numeric_features].corr().abs()
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    flagged = []
    for col in upper_triangle.columns:
        for row in upper_triangle.index:
            value = upper_triangle.loc[row, col]
            if pd.notna(value) and value > threshold:
                flagged.append((row, col, round(float(value), 3)))

    if flagged:
        logger.info(f"Multicollinearity flagged (> {threshold}): {flagged}")
    else:
        logger.info(f"No feature pairs exceeded the {threshold} multicollinearity threshold")

    return flagged


def rank_by_mutual_information(
    df: pd.DataFrame, features: list, target_col: str = None
) -> pd.Series:
    """Rank every candidate feature by mutual information with the target.

    Note: this uses a QUICK, throwaway ordinal encoding just to make
    categorical columns numeric enough for mutual_info_classif to run.
    This is NOT the encoding used for actual modeling - that happens
    properly (with correct train/test separation) in encode_scale.py.
    This one only exists to rank features, and ranking on the full
    dataset is standard practice - unlike fitting a scaler, it doesn't
    directly influence what a model predicts on held-out data.
    """
    target_col = target_col or config.TARGET_COLUMN
    X = df[features].copy()
    y = df[target_col]

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if categorical_cols:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[categorical_cols] = encoder.fit_transform(X[categorical_cols])

    is_discrete = [X[col].nunique() <= 10 for col in X.columns]

    mi_scores = mutual_info_classif(
        X, y, discrete_features=is_discrete, random_state=config.RANDOM_SEED
    )
    ranked = pd.Series(mi_scores, index=features).sort_values(ascending=False)
    logger.info(f"Mutual information ranking:\n{ranked.round(4).to_string()}")
    return ranked


def select_features(
    df: pd.DataFrame, candidate_features: list, mi_threshold: float = 0.0005
) -> list:
    """Return the final feature list: drop anything below the mutual
    information threshold.

    mi_threshold=0.0005 isn't a round number picked in advance - it's
    set right at a real gap this project's actual MI scores showed:
    HasCrCard, Tenure, and EstimatedSalary scored essentially exactly
    0.0000 (truly no relationship with churn), while every other
    feature, however modest, scored clearly above zero. The threshold
    sits in that gap on purpose, separating "no signal" from "some
    signal" - not cutting a fixed top-N. If you regenerate the data or
    swap in the real dataset, rerun this and re-check where the gap
    actually falls before assuming this exact number still applies.
    """
    mi_ranking = rank_by_mutual_information(df, candidate_features)
    dropped = mi_ranking[mi_ranking < mi_threshold].index.tolist()
    selected = mi_ranking[mi_ranking >= mi_threshold].index.tolist()

    if dropped:
        logger.info(f"Dropping {len(dropped)} low-relevance feature(s): {dropped}")
    logger.info(f"Selected {len(selected)} feature(s) for modeling")

    return selected
