"""
src/features/engineer_features.py

Phase 3, step 1: feature engineering.

Every feature added here traces back to a specific pattern Phase 1's EDA
actually found - this isn't "throw in some ratios and hope." A model
CAN sometimes discover these patterns on its own (especially tree-based
ones), but making them explicit columns helps every model - including
linear ones like Logistic Regression, which can't naturally learn a
threshold effect like "3+ products = danger zone" - see it directly.
"""

import pandas as pd

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Standard FICO-style credit score bands - a real industry convention,
# not an arbitrary binning choice.
CREDIT_SCORE_BANDS = ["Poor", "Fair", "Good", "Very Good", "Excellent"]
CREDIT_SCORE_BIN_EDGES = [300, 580, 670, 740, 800, 851]


def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that identify a customer but can't predict their
    behavior (a row number or surname has zero causal relationship with
    whether someone churns)."""
    existing = [c for c in config.ID_COLUMNS_TO_DROP if c in df.columns]
    logger.info(f"Dropping ID columns: {existing}")
    return df.drop(columns=existing)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features, each tied to a specific EDA finding.

    New columns:
        IsZeroBalance         - Phase 1 found Balance is bimodal (~36% are
                                 exactly 0). A linear model can't easily
                                 represent "this exact point mass matters" -
                                 an explicit flag makes it trivial.
        BalanceToSalaryRatio  - how large someone's balance is relative to
                                 their income - a financial-engagement proxy
                                 that neither raw feature captures alone.
        IsOverProducted       - Phase 1's single most dramatic (and most
                                 non-linear) finding: churn spikes hard at
                                 3-4 products. Flagging the threshold
                                 directly hands that signal to models that
                                 can't discover U-shaped patterns on their own.
        TenureToAgeRatio      - loyalty relative to life stage: 3 years'
                                 tenure means something different for a
                                 25-year-old than a 60-year-old.
        CreditScoreBand       - standard FICO-style bands (Poor..Excellent) -
                                 converts a continuous score into the
                                 interpretable categories a credit analyst
                                 would actually reason in.
        EngagementScore       - simple 0-2 composite of HasCrCard +
                                 IsActiveMember - overall relationship depth.
    """
    df = df.copy()

    df["IsZeroBalance"] = (df["Balance"] == 0).astype(int)
    df["BalanceToSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)
    df["IsOverProducted"] = (df["NumOfProducts"] >= 3).astype(int)
    df["TenureToAgeRatio"] = df["Tenure"] / df["Age"]
    df["CreditScoreBand"] = pd.cut(
        df["CreditScore"],
        bins=CREDIT_SCORE_BIN_EDGES,
        labels=CREDIT_SCORE_BANDS,
        right=False,
    ).astype(str)
    df["EngagementScore"] = df["HasCrCard"] + df["IsActiveMember"]

    new_cols = ["IsZeroBalance", "BalanceToSalaryRatio", "IsOverProducted",
                "TenureToAgeRatio", "CreditScoreBand", "EngagementScore"]
    logger.info(f"Engineered {len(new_cols)} new features: {new_cols}")

    return df
