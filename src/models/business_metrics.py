"""
src/models/business_metrics.py

Translates a SCORED customer base (already has ChurnProbability and
RiskTier columns from ChurnPredictor + risk.get_risk_tier) into the
business-facing numbers a retention team actually looks at - the layer
between "here's a probability" and "here's what to do Monday morning."

No streamlit or shap dependency - fully testable like every other
module in src/.
"""

import pandas as pd


def compute_portfolio_kpis(scored_df: pd.DataFrame) -> dict:
    """Headline numbers for the dashboard's KPI row.

    Expected Revenue at Risk = sum(ChurnProbability x Balance) across
    every customer - a probability-WEIGHTED estimate, not "balance of
    everyone predicted to churn." A customer at 51% probability and one
    at 98% both get counted as "predicted churn" under a hard 0.5
    threshold, but they clearly don't carry the same real risk - the
    weighted sum reflects that difference instead of discarding it.
    """
    total_customers = len(scored_df)
    predicted_churn_count = int((scored_df["ChurnPrediction"] == "Churn").sum())
    expected_revenue_at_risk = float(
        (scored_df["ChurnProbability"] * scored_df["Balance"]).sum()
    )
    high_risk_mask = scored_df["RiskTier"] == "High"

    return {
        "total_customers": total_customers,
        "predicted_churn_count": predicted_churn_count,
        "predicted_churn_rate": (
            predicted_churn_count / total_customers if total_customers else 0.0
        ),
        "expected_revenue_at_risk": expected_revenue_at_risk,
        "high_risk_count": int(high_risk_mask.sum()),
        "high_risk_balance": float(scored_df.loc[high_risk_mask, "Balance"].sum()),
    }


def risk_tier_breakdown(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Customer count, total balance, and average probability per tier,
    always returned in Low/Medium/High order regardless of which tiers
    happen to be present in the data."""
    df = scored_df.copy()
    grouped = df.groupby("RiskTier").agg(
        CustomerCount=("ChurnProbability", "size"),
        TotalBalance=("Balance", "sum"),
        AvgChurnProbability=("ChurnProbability", "mean"),
    )
    tier_order = ["Low", "Medium", "High"]
    return grouped.reindex(tier_order, fill_value=0).reset_index()


def segment_breakdown(scored_df: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """Customer count, average churn probability, and expected revenue
    at risk broken down by any segment column (Geography, NumOfProducts,
    etc.) - one reusable function for every segment chart the dashboard
    needs, sorted by risk so the highest-priority segment always
    appears first.
    """
    df = scored_df.copy()
    # Computed as its own column FIRST, rather than inside the .agg()
    # call, so there's no ambiguity about which rows a lambda closure
    # is actually summing over.
    df["_expected_loss"] = df["ChurnProbability"] * df["Balance"]

    grouped = df.groupby(segment_col).agg(
        CustomerCount=("ChurnProbability", "size"),
        AvgChurnProbability=("ChurnProbability", "mean"),
        RevenueAtRisk=("_expected_loss", "sum"),
    ).sort_values("AvgChurnProbability", ascending=False).reset_index()

    return grouped


def top_at_risk_customers(scored_df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """The N customers most worth a retention team's immediate
    attention, ranked by churn probability."""
    preferred_cols = [
        "ChurnProbability", "RiskTier", "Balance", "Geography",
        "Age", "NumOfProducts", "IsActiveMember",
    ]
    available_cols = [c for c in preferred_cols if c in scored_df.columns]
    return scored_df.nlargest(n, "ChurnProbability")[available_cols].reset_index(drop=True)
