"""
src/data/generate_synthetic_data.py

Generates a synthetic bank customer churn dataset, matching the exact
column structure of the real, widely-used "Churn Modelling" dataset
(CreditScore, Geography, Age, Balance, NumOfProducts, etc.).

WHY THIS EXISTS:
    You didn't upload the real CSV, so rather than block the project on
    that, this builds a stand-in with the same shape. This is NOT random
    noise wearing a disguise - real cause-and-effect relationships are
    deliberately built in (inactive members churn more, customers holding
    3-4 products churn a lot more, German customers churn more than French
    or Spanish ones, etc.) so that EDA, feature importance, and SHAP in
    later phases have something genuine to discover.

BE HONEST ABOUT THIS IN YOUR README AND IN INTERVIEWS: this is an
engineered synthetic dataset, not real customer data. That's a
perfectly good story on its own ("I designed a synthetic dataset with
realistic, literature-informed churn drivers to work around data access
constraints") - just don't present it as real. You can swap in the real
CSV at any point by dropping it into data/raw/ with the same filename;
nothing else in the project needs to change.

ALSO NOTE: realistic missing values and outliers are deliberately
injected too (see _inject_data_quality_issues below), each with a
plausible real-world cause documented in the code. Real bank data is
never as clean as a first-pass synthetic generator produces, and a
"data cleaning" phase with nothing to clean isn't a project worth
showing off. This is done AFTER the churn label is computed from clean
values, so the churn signal itself stays intact - only the feature
columns get messied up, the same way real-world data quality issues
work (a customer's true churn behavior doesn't change just because
their credit score didn't get recorded).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

SURNAME_POOL = [
    "Smith", "Johnson", "Williams", "Brown", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Wilson", "Anderson",
    "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez",
    "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis",
    "Robinson", "Walker", "Young", "Allen", "King", "Wright", "Scott",
    "Torres", "Nguyen", "Hill", "Flores", "Green", "Adams",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _inject_data_quality_issues(
    df: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Deliberately introduce realistic missing values and outliers.

    Every issue injected here mirrors a plausible real-world cause,
    documented inline. This runs AFTER Exited is already determined, so
    only the feature columns get messy - the ground-truth churn labels
    stay reliable, same as in real data (a record-keeping gap doesn't
    change whether a customer actually left).
    """
    df = df.copy()
    n = len(df)

    # --- Missing values ---
    # CreditScore: credit bureau lookup occasionally times out
    missing_credit = rng.choice(n, size=int(n * 0.015), replace=False)
    df.loc[missing_credit, "CreditScore"] = np.nan

    # EstimatedSalary: self-reported field, sometimes left blank
    missing_salary = rng.choice(n, size=int(n * 0.02), replace=False)
    df.loc[missing_salary, "EstimatedSalary"] = np.nan

    # Geography: legacy system migration gap
    missing_geo = rng.choice(n, size=int(n * 0.004), replace=False)
    df.loc[missing_geo, "Geography"] = np.nan

    # --- Outliers / data entry errors ---
    # Age: fat-finger errors (typed 0, or an extra digit)
    age_error_idx = rng.choice(n, size=15, replace=False)
    df.loc[age_error_idx, "Age"] = rng.choice([0, 1, 150, 200], size=15)

    # CreditScore: impossible values (real credit scores start at 300)
    valid_credit_idx = df.index[df["CreditScore"].notna()]
    credit_error_idx = rng.choice(valid_credit_idx, size=10, replace=False)
    df.loc[credit_error_idx, "CreditScore"] = rng.choice(
        [-1, 0, 999, 1000], size=10
    )

    # Balance: decimal-point entry errors (balance inflated 15-50x)
    balance_error_idx = rng.choice(n, size=10, replace=False)
    multiplier = rng.choice([15, 25, 50], size=10)
    df.loc[balance_error_idx, "Balance"] = (
        df.loc[balance_error_idx, "Balance"] * multiplier + 500_000
    )

    n_missing = df.isnull().sum().sum()
    logger.info(f"Injected {n_missing} missing values and ~35 outliers "
                f"across CreditScore, EstimatedSalary, Geography, Age, "
                f"and Balance")
    return df


def generate_synthetic_churn_data(n_customers: int = 10_000) -> pd.DataFrame:
    """Build a synthetic bank churn dataset with realistic churn drivers.

    Args:
        n_customers: how many customer rows to generate.

    Returns:
        A DataFrame with the same 14 columns as the real Churn_Modelling
        dataset, including the Exited target.
    """
    rng = np.random.default_rng(config.RANDOM_SEED)

    # --- Demographics & account features -----------------------------
    age = np.clip(rng.normal(38, 10, n_customers), 18, 92).round().astype(int)
    credit_score = np.clip(
        rng.normal(650, 96, n_customers), 350, 850
    ).round().astype(int)
    geography = rng.choice(
        ["France", "Germany", "Spain"], n_customers, p=[0.50, 0.25, 0.25]
    )
    gender = rng.choice(["Male", "Female"], n_customers, p=[0.55, 0.45])
    tenure = rng.integers(0, 11, n_customers)  # years with the bank, 0-10

    # ~36% of customers keep the account inactive/empty, like real bank data
    has_zero_balance = rng.random(n_customers) < 0.36
    balance = np.where(
        has_zero_balance,
        0.0,
        np.clip(rng.normal(100_000, 30_000, n_customers), 0, None),
    ).round(2)

    num_of_products = rng.choice(
        [1, 2, 3, 4], n_customers, p=[0.50, 0.46, 0.02, 0.02]
    )
    has_cr_card = rng.choice([0, 1], n_customers, p=[0.30, 0.70])
    is_active_member = rng.choice([0, 1], n_customers, p=[0.48, 0.52])
    estimated_salary = rng.uniform(11, 200_000, n_customers).round(2)

    # --- The churn signal ----------------------------------------------
    # Each line below is a DELIBERATE, documented cause-and-effect
    # relationship - not arbitrary. Real-world bank churn analyses
    # consistently find these same patterns, which is exactly why we're
    # replicating them here instead of using pure randomness.
    logit = (
        -3.35                                            # baseline
        + 0.030 * (age - 38)                              # older -> more churn
        + 0.85 * (geography == "Germany")                 # Germany churns most
        + 0.30 * (gender == "Female")                     # mild effect
        + 1.60 * (is_active_member == 0)                  # inactive -> big risk
        + 1.55 * (num_of_products >= 3)                   # over-sold customers
        - 0.35 * (num_of_products == 2)                   # 2 products = sweet spot
        + 0.55 * (balance > 0)                             # holding a balance -> more churn
        - 0.004 * (credit_score - 650)                    # weak effect
        + rng.normal(0, 0.5, n_customers)                 # irreducible randomness
    )
    churn_probability = _sigmoid(logit)
    exited = (rng.random(n_customers) < churn_probability).astype(int)

    df = pd.DataFrame({
        "RowNumber": np.arange(1, n_customers + 1),
        "CustomerId": rng.choice(
            np.arange(15_000_000, 15_999_999), n_customers, replace=False
        ),
        "Surname": rng.choice(SURNAME_POOL, n_customers),
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": has_cr_card,
        "IsActiveMember": is_active_member,
        "EstimatedSalary": estimated_salary,
        "Exited": exited,
    })

    logger.info(f"Generated {len(df):,} synthetic customer records "
                f"({df['Exited'].mean():.1%} churn rate)")

    df = _inject_data_quality_issues(df, rng)

    return df


if __name__ == "__main__":
    data = generate_synthetic_churn_data()
    output_path = config.RAW_DATA_DIR / config.RAW_DATA_FILENAME
    data.to_csv(output_path, index=False)
    print(f"Saved {len(data):,} rows to {output_path}")
    print(f"Churn rate: {data['Exited'].mean():.1%}")
