"""
src/visualization/eda_plots.py

Reusable plotting functions for exploratory data analysis.

Why these live in their own file instead of just being written inline in
a notebook: every one of these functions gets called AGAIN in Phase 8
when we build the Streamlit app's charts. Writing them once here means
we style them once, fix bugs once, and reuse them everywhere - instead
of copy-pasting matplotlib code between the EDA script and the app.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.utils.plotting import save_figure

# A consistent color language for the whole project: red-ish for
# "churned", blue-ish for "stayed". We'll reuse these exact colors in
# the Streamlit app later so the visual language stays consistent
# end-to-end, from EDA chart to dashboard.
COLOR_STAYED = "#3B82C4"
COLOR_CHURNED = "#D64550"
PALETTE = {0: COLOR_STAYED, 1: COLOR_CHURNED}

sns.set_theme(style="whitegrid", font_scale=1.05)


def plot_target_distribution(df: pd.DataFrame) -> Path:
    """Bar chart of how many customers stayed vs churned, with percentages."""
    counts = df[config.TARGET_COLUMN].value_counts().sort_index()
    labels = ["Stayed", "Churned"]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, counts.values, color=[COLOR_STAYED, COLOR_CHURNED])
    for bar, count in zip(bars, counts.values):
        pct = count / counts.sum() * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f"{count:,}\n({pct:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("Class Balance: Stayed vs Churned", fontweight="bold")
    ax.set_ylabel("Number of customers")
    return save_figure(fig, "01_target_distribution.png")


def plot_numerical_distributions(df: pd.DataFrame) -> Path:
    """Grid of histograms, one per numerical feature."""
    numeric_cols = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.histplot(df[col], bins=30, color=COLOR_STAYED, ax=axes[i])
        axes[i].set_title(col, fontweight="bold")
    axes[-1].axis("off")  # 6th panel unused (5 features, 2x3 grid)
    fig.suptitle("Distribution of Numerical Features", fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "02_numerical_distributions.png")


def plot_categorical_vs_target(df: pd.DataFrame) -> Path:
    """Churn RATE (not raw count) broken down by each categorical feature.

    Rate matters more than count here: Germany might have fewer total
    customers than France, but that tells you nothing about whether
    Germans churn MORE OFTEN - which is the question that actually
    matters for the business.
    """
    cat_cols = ["Geography", "Gender", "NumOfProducts", "HasCrCard", "IsActiveMember"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for i, col in enumerate(cat_cols):
        churn_rate = df.groupby(col)[config.TARGET_COLUMN].mean().sort_index()
        axes[i].bar(churn_rate.index.astype(str), churn_rate.values,
                     color=COLOR_CHURNED)
        axes[i].set_title(f"Churn rate by {col}", fontweight="bold")
        axes[i].set_ylabel("Churn rate")
        axes[i].axhline(df[config.TARGET_COLUMN].mean(), color="black",
                          linestyle="--", linewidth=1, label="Overall avg")
        axes[i].legend(fontsize=8)
    axes[-1].axis("off")
    fig.suptitle("Churn Rate by Category", fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "03_categorical_vs_churn.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> Path:
    """Correlation matrix of numerical features, including the target."""
    numeric_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
                     "HasCrCard", "IsActiveMember", "EstimatedSalary",
                     config.TARGET_COLUMN]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "04_correlation_heatmap.png")


def plot_outlier_boxplots(df: pd.DataFrame) -> Path:
    """Boxplots to visually flag outliers in each numerical feature."""
    numeric_cols = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]

    fig, axes = plt.subplots(1, 5, figsize=(18, 5))
    for i, col in enumerate(numeric_cols):
        sns.boxplot(y=df[col], ax=axes[i], color=COLOR_STAYED)
        axes[i].set_title(col, fontweight="bold")
    fig.suptitle("Outlier Check (Boxplots)", fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "05_outlier_boxplots.png")


def plot_numeric_by_churn(df: pd.DataFrame) -> Path:
    """Overlaid distributions of Age and Balance, split by churn status.

    These two features turn out to be some of the strongest visual
    signals in the dataset - seeing the two colored distributions
    separate from each other IS the EDA insight, before any model
    gets involved.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label, color in [(0, COLOR_STAYED), (1, COLOR_CHURNED)]:
        subset = df[df[config.TARGET_COLUMN] == label]
        sns.kdeplot(subset["Age"], fill=True, alpha=0.4, color=color,
                     ax=axes[0], label="Churned" if label else "Stayed")
        sns.kdeplot(subset["Balance"], fill=True, alpha=0.4, color=color,
                     ax=axes[1], label="Churned" if label else "Stayed")
    axes[0].set_title("Age distribution by churn status", fontweight="bold")
    axes[1].set_title("Balance distribution by churn status", fontweight="bold")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    return save_figure(fig, "06_age_balance_by_churn.png")


def plot_cleaning_impact(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> Path:
    """Side-by-side Balance boxplot, before and after outlier capping -
    makes the effect of Phase 2's cleaning immediately visible."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    sns.boxplot(y=raw_df["Balance"], ax=axes[0], color=COLOR_CHURNED)
    axes[0].set_title("Balance - BEFORE cleaning", fontweight="bold")
    sns.boxplot(y=clean_df["Balance"], ax=axes[1], color=COLOR_STAYED)
    axes[1].set_title("Balance - AFTER cleaning", fontweight="bold")
    fig.suptitle("Cleaning Impact: Outlier Capping", fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "07_cleaning_impact.png")


def generate_all_eda_plots(df: pd.DataFrame) -> list:
    """Run every plotting function above and return the list of saved paths."""
    plot_functions = [
        plot_target_distribution,
        plot_numerical_distributions,
        plot_categorical_vs_target,
        plot_correlation_heatmap,
        plot_outlier_boxplots,
        plot_numeric_by_churn,
    ]
    return [fn(df) for fn in plot_functions]
