"""
src/features/encode_scale.py

Phase 3, steps 3 & 4: encoding categorical variables and scaling
numerical ones.

This uses one sklearn ColumnTransformer instead of separate manual steps,
for a reason that matters a lot later: the FITTED transformer gets saved
with joblib (Phase 6) and reused as-is in the Streamlit app (Phase 7-8).
That means a single customer typed into a web form goes through the
EXACT same encoding and scaling math as the training data did - no risk
of the app quietly doing something slightly different from training,
which is one of the most common (and hardest to notice) bugs in
deployed ML projects.

Encoding strategy - deliberately NOT "one-hot everything":
    - Geography, Gender  -> one-hot (nominal - no natural order)
    - CreditScoreBand    -> ordinal (Poor < Fair < ... < Excellent has a
                             real order; one-hot would throw that away)
    - binary/flag columns -> passthrough (already 0/1, nothing to do)

Scaling:
    Only genuinely continuous features get StandardScaler. Binary flags
    scaling wouldn't break anything, but it adds noise to interpretation
    for zero benefit. Tree-based models (Phases 4-6) don't NEED scaled
    features at all - but scaling everything once and reusing the same
    feature set for every model is simpler to maintain than branching
    the pipeline per model type, and it provably doesn't hurt tree models
    (they only care about the order of values, and scaling preserves
    that order).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

from src.utils.logger import get_logger

logger = get_logger(__name__)

CONTINUOUS_FEATURES = [
    "CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary",
    "BalanceToSalaryRatio", "TenureToAgeRatio",
]
NOMINAL_FEATURES = ["Geography", "Gender"]
ORDINAL_FEATURES = ["CreditScoreBand"]
CREDIT_BAND_ORDER = ["Poor", "Fair", "Good", "Very Good", "Excellent"]
PASSTHROUGH_FEATURES = [
    "NumOfProducts", "HasCrCard", "IsActiveMember",
    "IsZeroBalance", "IsOverProducted", "EngagementScore",
]


def build_preprocessor(selected_features: list) -> ColumnTransformer:
    """Build an (unfitted) preprocessor, restricted to whichever features
    survived Phase 3's selection step - so dropping a feature there
    automatically removes it here too, instead of needing two places
    updated in sync.
    """
    continuous = [f for f in CONTINUOUS_FEATURES if f in selected_features]
    nominal = [f for f in NOMINAL_FEATURES if f in selected_features]
    ordinal = [f for f in ORDINAL_FEATURES if f in selected_features]
    passthrough = [f for f in PASSTHROUGH_FEATURES if f in selected_features]

    transformers = []
    if continuous:
        transformers.append(("scale", StandardScaler(), continuous))
    if nominal:
        transformers.append((
            "onehot",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            nominal,
        ))
    if ordinal:
        transformers.append((
            "ordinal",
            OrdinalEncoder(categories=[CREDIT_BAND_ORDER]),
            ordinal,
        ))
    if passthrough:
        transformers.append(("passthrough", "passthrough", passthrough))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    preprocessor.set_output(transform="pandas")  # keep readable column names

    logger.info(f"Preprocessor built - scale: {continuous}, one-hot: {nominal}, "
                f"ordinal: {ordinal}, passthrough: {passthrough}")
    return preprocessor
