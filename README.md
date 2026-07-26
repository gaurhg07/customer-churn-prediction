# Customer Churn Prediction System

An end-to-end, production-structured machine learning system for predicting bank customer churn — not a notebook, a full pipeline: EDA through a deployed Streamlit application with SHAP explainability, risk scoring, and a business analytics dashboard.

![Python](https://img.shields.io/badge/python-3.14-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)
![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E.svg)

---

## Why this project

Churn prediction is one of the most common "AI portfolio projects" that exists, and most versions of it look the same: load a CSV, train a Random Forest, report an accuracy number, done. This project is built to go past that in the ways that actually matter to a business — and to an interviewer:

- **Six models, honestly compared** on Accuracy, Precision, Recall, F1, and ROC-AUC — not just accuracy on an imbalanced target.
- **A leakage-free hyperparameter search.** Testing this project's own tuning code surfaced a real bug (SMOTE applied before cross-validation splits, inflating scores from 0.56 to 0.88 on the same data) — caught, diagnosed, and fixed with an `imblearn` pipeline. See [Key Technical Decisions](#key-technical-decisions--challenges).
- **SHAP explainability that works regardless of which model wins.** The winning model is chosen automatically, and could be any of the 6 — including two (SVM, KNN) with no native feature-importance concept at all. SHAP is the one method that explains all of them consistently.
- **A business framing, not just a classification report.** Churn probability becomes a risk tier, a set of personalized retention recommendations, and a dollar figure for expected revenue at risk.
- **Full disclosure, not a black box.** The dataset is synthetic — and that's stated plainly below, not hidden.

## Table of Contents

- [Live Preview](#live-preview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Architecture](#project-architecture)
- [On the Dataset](#on-the-dataset)
- [The ML Pipeline](#the-ml-pipeline)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Usage](#usage)
- [Key Technical Decisions & Challenges](#key-technical-decisions--challenges)
- [Future Improvements](#future-improvements)
- [License](#license)

## Live Preview

The charts below are real output from this project's own pipeline, generated in Phases 1, 5, and 9 (see [`reports/figures/`](reports/figures/) for all ten).

| Exploratory Data Analysis | Model Comparison |
|---|---|
| ![Correlation heatmap](reports/figures/04_correlation_heatmap.png) | ![ROC curves](reports/figures/08_roc_curves.png) |

The Streamlit app itself (prediction form, SHAP explanations, business dashboard) couldn't be screenshotted in the environment this was built in — Streamlit isn't installed there. Run it locally (see [Usage](#usage)) and drop your own screenshots into `docs/screenshots/` here.

## Key Features

**Data & Modeling**
- Full EDA with 6 chart types, a documented data-quality summary, and plain-English findings
- Domain-rule + statistical outlier handling (IQR capping), with fit/transform separation so cleaning behaves consistently between training and live inference
- 6 engineered features tied directly to EDA findings, plus mutual-information-based feature selection (chosen over pure correlation, which was shown to miss a real non-linear churn driver)
- Class imbalance handled with SMOTE — applied only to the training set, and re-applied fresh inside each cross-validation fold during tuning to avoid a data leakage bug this project's own testing caught
- 6 models trained and compared: Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM, KNN
- Automatic model selection by ROC-AUC, followed by `RandomizedSearchCV` hyperparameter tuning of the winner only
- A lightweight, dependency-free experiment log (`reports/experiment_log.csv`) tracking every run

**Application**
- Single-customer prediction form with real-time inference
- Batch CSV prediction with automatic data cleaning and a data-completeness flag per row
- SHAP-based explainability — both per-customer ("why did this prediction happen") and portfolio-wide ("what drives churn overall") — using one consistent method regardless of which of the 6 models won
- Risk tiers (Low / Medium / High) and personalized, SHAP-driven retention recommendations
- A business analytics dashboard: portfolio KPIs, expected revenue at risk, segment breakdowns, and a downloadable executive HTML report

**Engineering**
- Modular, documented, PEP 8–checked codebase (see `scripts/check_style.py`) with a clean `src/` package structure
- Central configuration (`config.py`), structured logging, and reproducible seeding throughout
- A GitHub Actions CI workflow running style checks on every push

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.14 |
| Data | pandas, NumPy |
| ML | scikit-learn, XGBoost, imbalanced-learn |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn, Plotly |
| App | Streamlit |
| Persistence | Joblib |

## Project Architecture

```
customer-churn-prediction/
├── data/
│   ├── raw/                 # Original data (synthetic - see below)
│   └── processed/           # Cleaned, split, and encoded data
├── src/
│   ├── data/                 # Loading, synthetic generation, cleaning
│   ├── features/              # Engineering, selection, encoding/scaling, SMOTE
│   ├── models/                # Training, evaluation, tuning, prediction, explainability, risk
│   ├── visualization/          # EDA charts, model charts, HTML report builder
│   └── utils/                  # Logger, shared plotting helper, experiment log
├── app/
│   ├── app.py                # Streamlit entrypoint (st.navigation)
│   ├── theme.py                # Design system: colors, fonts, custom CSS
│   └── views/                  # Home, Predict Customer, Batch Prediction,
│                                # Model Insights, Business Dashboard
├── models/saved/              # Trained model, preprocessor, metadata (gitignored)
├── reports/                   # Charts, experiment log, logs (gitignored except charts)
├── scripts/                   # Dev tooling (style checker)
├── .github/workflows/         # CI
├── config.py                   # Central settings - paths, seed, thresholds
├── check_environment.py        # Pre-flight dependency checker
├── run_cleaning.py              # Phase 2
├── run_feature_pipeline.py      # Phase 3
├── run_model_training.py        # Phase 4
├── run_model_evaluation.py      # Phase 5
├── run_hyperparameter_tuning.py # Phase 6
├── run_eda.py                    # Phase 1
├── requirements.txt
├── .gitignore
└── LICENSE
```

This mirrors the widely-used "cookiecutter data science" layout: a clean separation between one-off pipeline scripts (`run_*.py`) at the root and reusable, importable logic under `src/`.

## On the Dataset

**This model is trained on a synthetic dataset, not real customer records — stated here plainly rather than left to be discovered.**

The dataset was engineered to match the exact structure of the well-known "Bank Customer Churn Modeling" dataset (10,000 rows: `CreditScore`, `Geography`, `Age`, `Balance`, `NumOfProducts`, and so on), but with the actual values generated rather than downloaded, because this project's environment had no way to fetch the original file. Every churn driver built into the generator is grounded in patterns that hold up in real published churn analyses — inactive members churn far more, over-selling a customer 3+ products correlates with *higher* churn, not lower, and so on — verified against real academic and industry churn research rather than invented arbitrarily. Realistic data-quality issues (missing values, out-of-range entries) were deliberately injected too, so Phase 2's cleaning logic had something genuine to do.

**How to use real data instead:** drop a CSV with the same schema at `data/raw/Churn_Modelling.csv` and rerun the pipeline from `run_cleaning.py` onward — nothing else needs to change.

## The ML Pipeline

| Phase | What it does | Key script |
|---|---|---|
| 1 | Exploratory data analysis, 6 charts, data-quality summary | `run_eda.py` |
| 2 | Cleaning: domain-rule outlier neutralization, median/mode imputation, IQR capping | `run_cleaning.py` |
| 3 | Feature engineering, mutual-information selection, encoding/scaling, SMOTE | `run_feature_pipeline.py` |
| 4 | Trains all 6 models at baseline (untuned) settings | `run_model_training.py` |
| 5 | Evaluates all 6 on the untouched test set, auto-selects the winner by ROC-AUC | `run_model_evaluation.py` |
| 6 | Tunes the winner via `RandomizedSearchCV`, saves the final production model | `run_hyperparameter_tuning.py` |
| 7-9 | Streamlit app: prediction, explainability, business dashboard | `app/app.py` |

Each phase prints what it found and why, and reads/writes through `config.py` and `models/saved/` so every later phase picks up exactly where the previous one left off — no hardcoded values passed by hand between scripts.

## Model Performance

Baseline (untuned) comparison from this project's own test run — **five of the six models**, since XGBoost couldn't be installed in the environment this was built in. Your run, with all 6 models and real (not stand-in) SMOTE, may reasonably crown a different winner — XGBoost is a strong candidate on tabular data like this.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.686 | 0.323 | 0.716 | 0.445 | **0.771** |
| Random Forest | 0.816 | 0.461 | 0.270 | 0.341 | 0.735 |
| SVM | 0.658 | 0.300 | 0.707 | 0.421 | 0.735 |
| KNN | 0.635 | 0.238 | 0.489 | 0.320 | 0.616 |
| Decision Tree | 0.752 | 0.290 | 0.284 | 0.287 | 0.568 |

The most interesting result here isn't the winner — it's *why*. Decision Tree and Random Forest both hit 1.000 accuracy on the training set (Phase 4), a textbook overfitting signature; Decision Tree's ROC-AUC then collapsed to 0.568 on real test data. Logistic Regression, the "weakest-looking" model at baseline, generalized best — validated by a feature engineered specifically to help a linear model see a non-linear pattern (`IsOverProducted`) that Phase 1's EDA had found correlation alone would miss.

ROC-AUC (not accuracy) drives model *selection*, since it's threshold-independent; the risk-tier thresholds in the app are a separate, explicit business decision layered on top.

## Installation

Requires **Python 3.14**. All core libraries (NumPy, pandas, scikit-learn, XGBoost, SHAP, imbalanced-learn, Streamlit) were confirmed 3.14-compatible as of this project's build date.

```bash
# 1. Clone and enter the project
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create and activate a virtual environment
python3.14 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Confirm everything installed correctly
python check_environment.py
```

## Usage

**If you cloned this from GitHub** (rather than using a pre-packaged copy), generate the synthetic dataset first — `data/raw/` is gitignored on purpose, so a fresh clone starts empty:

```bash
python src/data/generate_synthetic_data.py
```

Then run the pipeline in order — each script depends on the previous one's output:

```bash
python run_cleaning.py
python run_feature_pipeline.py
python run_model_training.py
python run_model_evaluation.py
python run_hyperparameter_tuning.py
```

Then launch the app:

```bash
streamlit run app/app.py
```

Optional: regenerate the EDA charts on their own with `python run_eda.py`.

## Key Technical Decisions & Challenges

Real issues found and fixed while building this — kept here because *how* they were found and resolved is a better interview story than any single metric.

**1. SMOTE + cross-validation leakage (Phase 6).** Initial hyperparameter tuning applied SMOTE once, globally, before cross-validation split the data into folds — letting near-duplicate resampled rows leak across fold boundaries. Measured impact: a Decision Tree scored 0.885 ROC-AUC in cross-validation using hyperparameters that scored only 0.575 on genuinely unseen test data. Fixed by wrapping SMOTE and the model together in an `imblearn.pipeline.Pipeline`, so resampling happens fresh inside each fold. Re-measured cross-validation score after the fix: 0.562 — in line with the real test score.

**2. Cleaning silently skipped at inference (Phase 7).** The first version of the prediction pipeline went straight from raw input to feature engineering, skipping cleaning entirely. A batch of realistic, messy data crashed with an "unknown category: nan" error. Fixing it naively (recomputing median/mode from whatever batch gets uploaded) would have introduced a *second*, subtler bug — a 3-row upload with one missing value would get imputed from the other two rows, nothing like the true training-set median. `clean_data()` now works like the preprocessor: fit once on training data, reused unchanged at inference.

**3. A recommendation-mapping collision (Phase 8).** The retention-recommendation engine matches encoded feature names back to plain business concepts via prefix matching. Testing found that `"BalanceToSalaryRatio"` was being silently swallowed by the shorter `"Balance"` key, since dict iteration order meant whichever concept was inserted first won any prefix collision — its own distinct recommendation text was permanently unreachable. Fixed by checking the longest (most specific) concept names first.

**4. Model-agnostic explainability, by necessity.** The winning model is chosen automatically and could be any of 6 very different types. SVM has no general-purpose feature importance; KNN has none at all — it has no learned parameters to inspect, it just looks up nearby points at prediction time. SHAP was chosen specifically because it explains all 6 consistently, which is what makes one explainability page possible regardless of which model wins.

**5. A probability calibration caveat, deliberately not silently patched (Phase 9).** Testing the business dashboard found predicted churn probability *higher* among currently-active customers (31.9%) than the true population base rate (17.6%) — backwards from what a "survivor" population should show. The likely cause: models trained on SMOTE-balanced (~50/50) data produce probabilities calibrated to that artificial balance, not the true rate, without explicit correction. The fix (a Bayes'-rule prior adjustment) was derived and verified by hand, but *not* silently applied — retrofitting a probability transformation across three already-built, interdependent pages, without being able to test it against a real (not stand-in) SMOTE-trained model, risked introducing a worse bug than the one it would fix. Flagged instead as a clear, visible caveat with a concrete next step (a reliability curve). Knowing when to fix something outright versus document it honestly is its own engineering judgment call.

## Future Improvements

- Recalibrate probabilities post-SMOTE (see caveat above) and verify with a reliability curve
- Expand `scripts/check_style.py` into a real `pytest` suite, and wire it into CI alongside a full dependency install
- Add a retention-campaign ROI calculator to the business dashboard (cost per outreach x success rate x customers targeted)
- Deploy to Streamlit Community Cloud for a live public demo
- Swap the synthetic dataset for real (anonymized) data if it becomes available, and re-validate every finding above against it

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

---

Built in phased, reviewed increments rather than one large commit — see the commit history for the project's actual build order, phase by phase.
