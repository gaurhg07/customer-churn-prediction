"""
config.py

The project's control panel.

Every file path, random seed, and shared constant used across the whole
project is defined ONCE, here. Every other module imports from this file
instead of hardcoding paths - so if you ever rename a folder or move the
data somewhere else, you fix it in exactly one place instead of hunting
through ten files.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Core paths
# ---------------------------------------------------------------------------
# Path(__file__) = this file's own location on disk. .parent = the folder
# it lives in. We build every other path off of that.
#
# Why pathlib instead of plain strings like "data/raw"? Windows uses
# backslashes (\) for paths, Mac/Linux use forward slashes (/). pathlib
# handles that difference for you automatically, so the exact same code
# works on everyone's machine.
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models" / "saved"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# Every place this project does anything involving randomness - splitting
# train/test data, training a model, generating SMOTE synthetic samples -
# reuses this SAME number as its "random_state". That means anyone who
# clones your repo and runs it gets the exact same numbers you got. That
# matters both for debugging (a bug either always happens or never does)
# and for interview credibility ("yes, these results are reproducible").
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Dataset settings
# ---------------------------------------------------------------------------
# Confirmed in Phase 1 - this is the classic 10,000-row bank customer
# churn dataset: CreditScore, Geography, Gender, Age, Tenure, Balance,
# NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Exited.
RAW_DATA_FILENAME = "Churn_Modelling.csv"
TARGET_COLUMN = "Exited"          # 1 = customer churned, 0 = customer stayed
TEST_SIZE = 0.2                   # 80% train, 20% test

# Which metric decides the "winner" among candidate models in Phase 5.
# ROC-AUC is threshold-independent - it measures how well a model RANKS
# churners above non-churners, regardless of where you eventually set
# the decision cutoff. That's the right property for choosing WHICH
# MODEL to use. Deciding WHERE to set that cutoff (the risk tiers in
# Phase 8) is a separate, business-driven decision that comes after.
PRIMARY_SELECTION_METRIC = "ROC-AUC"

# The final, tuned, production-ready model - this is what Phase 7's
# Streamlit app loads directly.
FINAL_MODEL_FILENAME = "churn_model.joblib"

# Risk tier boundaries for the app (Phase 8). Chosen as clean, easily
# communicated round numbers rather than a statistically-derived cutoff -
# worth knowing for context: the population's actual baseline churn
# rate is ~17-18%, so even "Medium" already represents meaningfully
# elevated risk relative to an average customer, not a 50/50 guess.
RISK_TIER_LOW_THRESHOLD = 0.30      # below this -> "Low"
RISK_TIER_MEDIUM_THRESHOLD = 0.60   # below this (and >= low) -> "Medium"; at/above -> "High"

# Columns that are unique identifiers, not real predictive signal.
# A customer's row number or surname tells you nothing about WHY they'd
# leave the bank - we drop these before modeling (but keep them during
# EDA in case they're useful for sanity-checking, e.g. no duplicate IDs).
ID_COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname"]

PROCESSED_DATA_FILENAME = "churn_cleaned.csv"

# Phase 3 saves training data in TWO forms:
#   X_train.csv / y_train.csv    - AFTER SMOTE (Phase 4 trains on this
#                                   directly - no cross-validation happens
#                                   there, so no fold-leakage risk)
#   X_train_presmote.csv / y_train_presmote.csv - BEFORE SMOTE (Phase 6's
#                                   hyperparameter search uses this, applying
#                                   SMOTE freshly inside each CV fold
#                                           instead of once globally - see tune_model.py for why)
PRESMOTE_X_TRAIN_FILENAME = "X_train_presmote.csv"
PRESMOTE_Y_TRAIN_FILENAME = "y_train_presmote.csv"

# ---------------------------------------------------------------------------
# Make sure the folders above actually exist
# ---------------------------------------------------------------------------
# This runs automatically the moment any other file does
# "import config" - so you never hit a "folder not found" error just
# because you forgot to create one by hand.
for folder in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR):
    folder.mkdir(parents=True, exist_ok=True)
