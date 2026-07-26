"""
src/models/tune_model.py

Phase 6: hyperparameter tuning.

Only the ONE model Phase 5 selected gets tuned here - not all 6. Tuning
every candidate would be wasted compute on 5 models you're not going to
use. But since Phase 5's winner depends on what YOUR real run finds
(which may well be XGBoost, not whatever wins in a sandbox missing it),
this file defines a tuning recipe for all 6 possibilities and looks up
whichever one is actually needed at runtime.

Why RandomizedSearchCV instead of GridSearchCV:
    An exhaustive grid search tries every combination - Random Forest's
    grid alone (4 x 5 x 3 x 3 x 2 options) is 360 combinations, and at
    5-fold cross-validation that's 1,800 model fits for ONE model.
    RandomizedSearchCV instead samples a fixed budget (n_iter) of random
    combinations from that same space. In practice this finds a result
    that's statistically indistinguishable from the full grid search,
    using a small fraction of the compute.

WHY SMOTE HAPPENS INSIDE AN imblearn PIPELINE, NOT BEFOREHAND:
    Testing this project's own code turned up a real bug worth
    understanding rather than quietly fixing. Cross-validation splits
    the training set into internal train/validation folds. If SMOTE has
    ALREADY been applied to the whole training set before that split
    happens, a synthetic (or, in this sandbox's cruder stand-in,
    duplicated) minority row can end up in a validation fold while a
    near-identical row it was generated from sits in that fold's
    training portion - so the model gets evaluated on data that's
    barely different from what it just trained on. The validation score
    still looks great, but it doesn't mean anything.

    Measured proof of this, on this exact project's data: a Decision
    Tree scored 0.885 ROC-AUC under naive (pre-split) resampling, using
    hyperparameters that scored only 0.575 on genuinely unseen test
    data. Resampling freshly inside each fold instead brought the
    cross-validation score down to 0.562 - which actually agrees with
    the real test score. The first number was never real.

    imblearn.pipeline.Pipeline (not sklearn's own Pipeline) is built to
    solve exactly this: it re-fits SMOTE on ONLY each fold's training
    portion during cross-validation, and - just as importantly - the
    SMOTE step automatically does nothing at all during .predict(), so
    the exact same fitted pipeline can be saved and used directly for
    inference in Phase 7 with no extra code needed to "remove" SMOTE.
"""

import time

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def _build_search_spaces() -> dict:
    """One entry per possible Phase 5 winner: an unfitted estimator plus
    the hyperparameter ranges to search over. Every param key is
    prefixed "model__" because each estimator sits inside a
    ("model", estimator) step of an imblearn Pipeline - that prefix is
    just Pipeline's standard way of routing a parameter to a specific
    named step, the same convention sklearn Pipelines use.

    Kept as a function (rather than a module-level constant) so it can
    safely skip XGBoost when the library isn't importable, the same
    defensive pattern as Phase 4.
    """
    spaces = {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED),
            "param_distributions": {
                "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "model__penalty": ["l1", "l2"],
                "model__solver": ["liblinear"],  # supports both l1 and l2
            },
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=config.RANDOM_SEED),
            "param_distributions": {
                "model__max_depth": [3, 5, 7, 10, 15, None],
                "model__min_samples_split": [2, 5, 10, 20],
                "model__min_samples_leaf": [1, 2, 4, 8],
                "model__criterion": ["gini", "entropy"],
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=config.RANDOM_SEED, n_jobs=-1),
            "param_distributions": {
                "model__n_estimators": [100, 200, 300, 500],
                "model__max_depth": [5, 10, 15, 20, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", "log2"],
            },
        },
        "SVM": {
            # probability=False during the SEARCH ONLY - Phase 4 found
            # probability=True makes SVM ~30x slower per fit (it runs an
            # internal cross-validation just to calibrate probabilities),
            # which would compound badly with tuning's own CV. The
            # winning combination gets refit with probability=True
            # afterward, once - see the end of tune_model() below.
            "estimator": SVC(probability=False, random_state=config.RANDOM_SEED),
            "param_distributions": {
                "model__C": [0.1, 1, 10, 100],
                "model__kernel": ["rbf", "linear"],
                "model__gamma": ["scale", "auto"],
            },
        },
        "KNN": {
            "estimator": KNeighborsClassifier(),
            "param_distributions": {
                "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"],
            },
        },
    }

    if XGBOOST_AVAILABLE:
        spaces["XGBoost"] = {
            "estimator": XGBClassifier(eval_metric="logloss", random_state=config.RANDOM_SEED),
            "param_distributions": {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [3, 5, 7, 9],
                "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
                "model__subsample": [0.7, 0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            },
        }

    return spaces


def tune_model(model_name: str, X_train, y_train, n_iter: int = 15, cv: int = 3):
    """Run RandomizedSearchCV for one specific model and return a fitted
    imblearn Pipeline (SMOTE + tuned model), ready to evaluate and save.

    IMPORTANT: X_train/y_train here must be the PRE-SMOTE training data
    (config.PRESMOTE_X_TRAIN_FILENAME / PRESMOTE_Y_TRAIN_FILENAME) - this
    function applies SMOTE itself, internally, fresh within each CV
    fold. Passing in already-resampled data would silently reintroduce
    the exact leakage bug this design is meant to prevent.

    Args:
        model_name: must match a key from _build_search_spaces(), e.g.
            whatever Phase 5's best_model_info.json says won.
        X_train, y_train: the PRE-SMOTE training set from Phase 3.
        n_iter: how many random hyperparameter combinations to try.
        cv: number of cross-validation folds per combination.

    Returns:
        (best_pipeline, best_params, best_cv_score)
        best_pipeline is a fitted imblearn Pipeline. Calling
        .predict() / .predict_proba() on it is safe and correct for
        inference - the SMOTE step is inert outside of .fit().
    """
    search_spaces = _build_search_spaces()
    if model_name not in search_spaces:
        raise ValueError(
            f"No search space defined for '{model_name}'. "
            f"Available: {list(search_spaces.keys())}"
        )

    spec = search_spaces[model_name]
    pipeline = ImbPipeline([
        ("smote", SMOTE(random_state=config.RANDOM_SEED)),
        ("model", spec["estimator"]),
    ])
    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=config.RANDOM_SEED)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=spec["param_distributions"],
        n_iter=n_iter,
        scoring="roc_auc",  # matches config.PRIMARY_SELECTION_METRIC's spirit -
                            # the same criterion that picked the model architecture
                            # in Phase 5 also drives which hyperparameters win here
        cv=cv_strategy,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        refit=True,
    )

    print(f"Searching {n_iter} random combinations x {cv}-fold CV "
          f"({n_iter * cv} total fits) for {model_name} "
          f"(SMOTE refit fresh inside every fold)...")
    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start

    best_pipeline = search.best_estimator_
    best_params = search.best_params_

    # The SVM special case: refit the WINNING combination with
    # probability=True so the final model can output predict_proba -
    # required for ROC-AUC and the app's "probability of churn" feature.
    if model_name == "SVM":
        svm_params = {
            k.replace("model__", ""): v for k, v in best_params.items()
        }
        best_pipeline = ImbPipeline([
            ("smote", SMOTE(random_state=config.RANDOM_SEED)),
            ("model", SVC(**svm_params, probability=True, random_state=config.RANDOM_SEED)),
        ])
        best_pipeline.fit(X_train, y_train)
        logger.info("Refit SVM with probability=True on the winning hyperparameters")

    logger.info(f"{model_name} tuned in {elapsed:.1f}s. "
                f"Best CV ROC-AUC: {search.best_score_:.3f}. "
                f"Best params: {best_params}")

    return best_pipeline, best_params, search.best_score_

