"""
src/data/load_data.py

Handles getting the raw CSV off disk and into a trustworthy pandas
DataFrame. "Trustworthy" is the key word - this module's job isn't just
to read the file, it's to catch problems (wrong file, missing columns,
empty dataset) immediately and loudly, instead of letting a silent
issue quietly wreck every phase downstream of it.
"""

import sys
from pathlib import Path

import pandas as pd

# Lets this file be run directly (python src/data/load_data.py) as well
# as imported from elsewhere (from src.data.load_data import load_raw_data).
sys.path.append(str(Path(__file__).resolve().parents[2]))

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# The columns we expect to see. If the uploaded file doesn't have these,
# something's wrong (wrong file, corrupted download, different dataset)
# and we want to fail loudly here rather than 3 phases from now.
EXPECTED_COLUMNS = [
    "RowNumber", "CustomerId", "Surname", "CreditScore", "Geography",
    "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary", "Exited",
]


def load_raw_data() -> pd.DataFrame:
    """Load the raw churn CSV from data/raw/, validate it, and return it.

    Returns:
        The raw dataset, completely unmodified - no cleaning happens here.
        Cleaning is Phase 2's job. This function's only responsibility is
        "did we successfully load the right data."

    Raises:
        FileNotFoundError: if the CSV isn't where config.py expects it.
        ValueError: if the file loaded but doesn't look like the dataset
            we're expecting (wrong/missing columns, or zero rows).
    """
    file_path = config.RAW_DATA_DIR / config.RAW_DATA_FILENAME

    if not file_path.exists():
        raise FileNotFoundError(
            f"Couldn't find {file_path}. Make sure "
            f"'{config.RAW_DATA_FILENAME}' is sitting inside data/raw/."
        )

    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df):,} rows and {df.shape[1]} columns from "
                f"{config.RAW_DATA_FILENAME}")

    _validate_schema(df)

    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Sanity-check that the loaded file actually looks like our dataset."""
    if df.empty:
        raise ValueError("Loaded file has 0 rows - something's wrong with it.")

    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing expected column(s): {sorted(missing_columns)}. "
            f"Is this really the Churn_Modelling.csv file?"
        )

    if config.TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{config.TARGET_COLUMN}' not found in the data."
        )

    logger.info("Schema validation passed - all expected columns present.")


if __name__ == "__main__":
    # Lets you sanity-check loading works with: python src/data/load_data.py
    data = load_raw_data()
    print(data.head())
    print(f"\nShape: {data.shape}")
