"""
src/features/handle_imbalance.py

Phase 3, step 5: handling class imbalance.

READ THIS BEFORE CHANGING ANYTHING IN THIS FILE:

The #1 mistake in student churn projects is applying SMOTE (or any
resampling) BEFORE the train/test split, or to the test set. Both leak
information and produce misleadingly good-looking metrics that fall
apart the moment the model sees real data:

  - SMOTE-before-split: synthetic minority samples get created using
    information from what will become your "unseen" test set. Your
    model effectively gets to peek at the answers.
  - SMOTE-on-test-set: your test set stops representing the real world.
    A bank's real customer base is genuinely ~18% churn, not 50/50 - if
    you balance the test set too, your evaluation metrics describe a
    world that doesn't exist.

The correct order, enforced by the function order below:
    1. Split FIRST, before touching class balance at all.
    2. Fit the preprocessor (encoding/scaling) on the TRAINING set only.
    3. Apply SMOTE to the (already-transformed) TRAINING set only.
    4. The test set stays untouched and imbalanced, exactly like the
       real world your model will eventually face.

ONE MORE PLACE THIS MATTERS: hyperparameter tuning (Phase 6) also uses
cross-validation, which creates its OWN internal train/validation
splits inside the training set. If SMOTE has already been applied
globally before that happens, near-duplicate resampled rows can leak
across those internal fold boundaries too, inflating cross-validation
scores in a way that doesn't hold up on genuinely new data. That's why
Phase 3 saves both a pre-SMOTE and a post-SMOTE version of the training
data - Phase 4 uses the post-SMOTE version directly (no CV, no leakage
risk), while Phase 6 re-applies SMOTE freshly INSIDE each CV fold using
the pre-SMOTE version. See tune_model.py for the full explanation.
"""

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def split_data(X, y):
    """Train/test split - the FIRST thing that happens, before any
    resampling. stratify=y keeps the same ~18% churn ratio in both the
    train and test sets, so neither one ends up accidentally skewed."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )
    logger.info(f"Split: {len(X_train):,} train rows ({y_train.mean():.1%} churn), "
                f"{len(X_test):,} test rows ({y_test.mean():.1%} churn)")
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train):
    """Apply SMOTE to the TRAINING set ONLY - never call this on X_test.

    SMOTE (Synthetic Minority Oversampling Technique) generates new,
    synthetic churned-customer examples by interpolating between real
    churned customers that are near each other in feature space - it
    doesn't just duplicate existing rows (that's plain oversampling,
    and it tends to make models overfit those exact repeated points).
    """
    smote = SMOTE(random_state=config.RANDOM_SEED)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE: {len(X_resampled):,} training rows "
                f"({y_resampled.mean():.1%} churn - now balanced)")
    return X_resampled, y_resampled
