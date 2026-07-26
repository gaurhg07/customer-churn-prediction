"""
app/views/business_dashboard.py

Portfolio-wide business analytics: scores the currently-active customer
base (not customers who already churned - predicting their risk
wouldn't help prevent anything) and surfaces the KPIs, segment
breakdowns, and downloadable reports a retention team would actually
use. Executed as a page by st.navigation - see app/app.py.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src.models.predict import REQUIRED_RAW_COLUMNS
from src.models.risk import get_risk_tier, RISK_TIER_COLORS
from src.models.business_metrics import (
    compute_portfolio_kpis, risk_tier_breakdown, segment_breakdown, top_at_risk_customers,
)
from src.visualization.report_builder import build_html_report
from app.utils import get_predictor

st.title("\U0001F4CA Business Analytics Dashboard")
st.markdown(
    "Portfolio-wide risk across every **currently-active** customer - "
    "not customers who already churned, since predicting their risk "
    "wouldn't help prevent anything at this point."
)

try:
    predictor = get_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()


@st.cache_data(show_spinner="Scoring the active customer base...")
def load_and_score_active_portfolio() -> pd.DataFrame:
    cleaned_path = config.PROCESSED_DATA_DIR / config.PROCESSED_DATA_FILENAME
    if not cleaned_path.exists():
        raise FileNotFoundError(f"{cleaned_path} not found. Run run_cleaning.py first.")

    full_df = pd.read_csv(cleaned_path)
    active_df = full_df[full_df["Exited"] == 0].copy()

    scored = predictor.predict(active_df[REQUIRED_RAW_COLUMNS])
    scored["RiskTier"] = scored["ChurnProbability"].apply(get_risk_tier)
    return scored


try:
    scored_df = load_and_score_active_portfolio()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

kpis = compute_portfolio_kpis(scored_df)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Active customers", f"{kpis['total_customers']:,}")
col2.metric("Predicted churn rate", f"{kpis['predicted_churn_rate']:.1%}")
col3.metric("Expected revenue at risk", f"${kpis['expected_revenue_at_risk']:,.0f}")
col4.metric("High-risk customers", f"{kpis['high_risk_count']:,}")

st.markdown(
    '<div class="data-quality-note">'
    "<strong>Calibration note:</strong> models trained with SMOTE class balancing can produce "
    "probabilities shifted from the true population base rate unless explicitly recalibrated. "
    "Treat the dollar figures above as directionally useful for prioritization, not as a precise "
    "forecast, until calibration is checked against real outcomes (e.g. a reliability curve "
    "comparing predicted-probability buckets to actual observed churn in each bucket)."
    "</div>",
    unsafe_allow_html=True,
)

st.markdown("---")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    tier_df = risk_tier_breakdown(scored_df)
    fig1 = go.Figure(go.Bar(
        x=tier_df["RiskTier"], y=tier_df["CustomerCount"],
        marker_color=[RISK_TIER_COLORS[t] for t in tier_df["RiskTier"]],
        text=tier_df["CustomerCount"], textposition="outside",
    ))
    fig1.update_layout(
        template="plotly_dark", height=340, title="Customers by Risk Tier",
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig1, width="stretch")

with chart_col2:
    geo_df = segment_breakdown(scored_df, "Geography")
    fig2 = go.Figure(go.Bar(
        x=geo_df["Geography"], y=geo_df["AvgChurnProbability"],
        marker_color="#C9A227",
        text=[f"{v:.0%}" for v in geo_df["AvgChurnProbability"]], textposition="outside",
    ))
    fig2.update_layout(
        template="plotly_dark", height=340, title="Average Churn Probability by Geography",
        yaxis_tickformat=".0%",
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig2, width="stretch")

products_df = segment_breakdown(scored_df, "NumOfProducts")
fig3 = go.Figure(go.Bar(
    x=products_df["NumOfProducts"].astype(str), y=products_df["AvgChurnProbability"],
    marker_color="#C9A227",
    text=[f"{v:.0%}" for v in products_df["AvgChurnProbability"]], textposition="outside",
))
fig3.update_layout(
    template="plotly_dark", height=320, title="Average Churn Probability by Number of Products",
    yaxis_tickformat=".0%", xaxis_title="Number of products",
    margin=dict(l=10, r=10, t=40, b=10),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
)
st.plotly_chart(fig3, width="stretch")
st.caption(
    "The same U-shaped pattern from the original EDA shows up again here: 2 products is the "
    "safest spot, and 3-4 products - not fewer - carries the highest risk."
)

st.markdown("---")
st.subheader("Top At-Risk Customers")
top_n = st.slider("Number of customers to show", 10, 100, 20, step=10)
top_at_risk = top_at_risk_customers(scored_df, n=top_n)
display_top = top_at_risk.copy()
display_top["ChurnProbability"] = display_top["ChurnProbability"].apply(lambda p: f"{p:.1%}")
st.dataframe(display_top, width="stretch", height=400)

st.markdown("---")
st.subheader("Download Reports")
dl_col1, dl_col2 = st.columns(2)

with dl_col1:
    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download full scored portfolio (CSV)",
        data=csv_bytes, file_name="active_portfolio_scored.csv",
        mime="text/csv", width="stretch",
    )

with dl_col2:
    report_top_20 = top_at_risk_customers(scored_df, n=20)
    html_report = build_html_report(kpis, tier_df, report_top_20)
    st.download_button(
        "Download executive report (HTML)",
        data=html_report.encode("utf-8"), file_name="churn_executive_report.html",
        mime="text/html", type="primary", width="stretch",
    )
    st.caption("Open in any browser; use File \u2192 Print \u2192 Save as PDF for a PDF copy.")
