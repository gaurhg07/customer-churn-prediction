"""
src/visualization/model_plots.py

Charts specific to comparing trained models - separate from
eda_plots.py, which only covers the raw data. Same reasoning as before:
these get reused again once the Streamlit app needs to show model
performance to a non-technical viewer in Phase 7-8.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

from src.utils.plotting import save_figure


def plot_roc_curves(models: dict, X_test, y_test) -> Path:
    """Overlay every candidate model's ROC curve on one plot. The
    closer a curve hugs the top-left corner, the better that model is
    at ranking churners above non-churners across every possible
    threshold - which is exactly what ROC-AUC (shown in the legend)
    summarizes as a single number.
    """
    fig, ax = plt.subplots(figsize=(7.5, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))

    for (name, model), color in zip(models.items(), colors):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})",
                color=color, linewidth=2.2)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1,
            label="Random guess (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves - All Candidate Models", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return save_figure(fig, "08_roc_curves.png")


def plot_confusion_matrices(models: dict, X_test, y_test) -> Path:
    """Grid of confusion matrices, one per model - makes the
    precision/recall tradeoff visually concrete: top-right cells are
    customers a model told you would stay who actually left (missed
    churners), bottom-left cells are customers flagged as at-risk who
    were actually staying (wasted retention effort).
    """
    n_models = len(models)
    n_cols = min(3, n_models)
    n_rows = int(np.ceil(n_models / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.3 * n_rows))
    axes = np.array(axes).reshape(-1) if n_models > 1 else np.array([axes])

    for i, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Stayed", "Churned"],
                    yticklabels=["Stayed", "Churned"], ax=axes[i])
        axes[i].set_title(name, fontweight="bold")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")

    for j in range(n_models, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Confusion Matrices - All Candidate Models", fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "09_confusion_matrices.png")


def plot_metric_comparison(comparison_df: pd.DataFrame) -> Path:
    """Grouped bar chart of all 5 metrics across all candidate models -
    the single chart most likely to end up in a README or slide, since
    it puts the entire comparison in one glance."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted = comparison_df.melt(id_vars="Model", value_vars=metrics,
                                  var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(max(9, 2 * len(comparison_df)), 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_title("Model Comparison Across All Metrics", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title=None)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return save_figure(fig, "10_metric_comparison.png")
