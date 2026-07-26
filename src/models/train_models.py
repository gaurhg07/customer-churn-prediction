"""
src/models/train_models.py

Phase 4: trains all 6 required model types on the SMOTE-balanced
training data, using sensible, mostly-default baseline hyperparameters.

DELIBERATELY not tuned yet - that's Phase 6's job. Training everything
at reasonable defaults FIRST gives an honest "before" baseline, so
Phase 6 can show a real, credible "after tuning" improvement instead of
a comparison that was quietly rigged from the start by hand-picking
good settings early.
"""

import time

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# XGBoost is an optional import. check_environment.py already confirms
# it's installed before you'd ever get here, but defensive code
# shouldn't permanently assume that - if it's ever missing, the other
# 5 models should still train instead of the whole script crashing.
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("xgboost not importable - skipping that model")


def build_model_registry() -> dict:
    """Return {model_name: unfitted estimator}, each at reasonable
    baseline settings that are intentionally close to library defaults -
    Phase 6 tunes them properly.
    """
    registry = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,  # default of 100 often fails to converge - this
                             # avoids a warning, it isn't a tuned choice
            random_state=config.RANDOM_SEED,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=config.RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
        ),
        "SVM": SVC(
            probability=True,  # required for predict_proba - without this,
                                # ROC-AUC and "probability of churn" can't work
            random_state=config.RANDOM_SEED,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
        ),
    }

    if XGBOOST_AVAILABLE:
        registry["XGBoost"] = XGBClassifier(
            n_estimators=100,
            eval_metric="logloss",  # silences an XGBoost warning
            random_state=config.RANDOM_SEED,
        )

    return registry


def train_all_models(X_train, y_train) -> dict:
    """Fit every model in the registry and return {name: fitted_model}.

    Also prints training-set accuracy for each model as a QUICK SANITY
    CHECK ONLY - confirming training actually worked, nothing more.
    Training accuracy is measured on data the model already saw during
    fitting, so it's always optimistic and NOT a real evaluation. Phase
    5 evaluates properly, on the untouched test set.
    """
    registry = build_model_registry()
    fitted_models = {}

    print(f"{'Model':<20}{'Train time (s)':<18}{'Train accuracy (sanity check only)'}")
    print("-" * 70)

    for name, model in registry.items():
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        train_accuracy = model.score(X_train, y_train)
        print(f"{name:<20}{elapsed:<18.1f}{train_accuracy:.3f}")
        logger.info(f"{name}: trained in {elapsed:.1f}s "
                    f"(train accuracy {train_accuracy:.3f})")

        fitted_models[name] = model

    return fitted_models
