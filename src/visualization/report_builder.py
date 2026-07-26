"""
src/visualization/report_builder.py

Builds a self-contained, styled HTML executive report for the Business
Dashboard (Phase 9) - deliberately HTML rather than a native PDF, since
a PDF library would be a brand-new, untested dependency (neither it nor
Streamlit exist in the sandbox this project was built in, so there'd be
no way to verify it actually works). HTML needs nothing beyond what's
already installed, and any browser can turn it into an actual PDF via
File -> Print -> Save as PDF.
"""

import base64
from datetime import datetime
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd

from src.models.risk import RISK_TIER_COLORS


def _fig_to_base64(fig) -> str:
    """Convert a matplotlib figure to base64, embeddable directly in an
    <img> tag - keeps the whole report as ONE file, with no separate
    image files that could get separated from it."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def _build_tier_chart(tier_df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    colors = [RISK_TIER_COLORS[t] for t in tier_df["RiskTier"]]
    ax.bar(tier_df["RiskTier"], tier_df["CustomerCount"], color=colors)
    ax.set_title("Customers by Risk Tier")
    ax.set_ylabel("Customer count")
    for i, v in enumerate(tier_df["CustomerCount"]):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    return _fig_to_base64(fig)


def _rows_to_html(top_at_risk_df: pd.DataFrame) -> str:
    rows = []
    for row in top_at_risk_df.itertuples(index=False):
        tier_color = RISK_TIER_COLORS[row.RiskTier]
        rows.append(
            f"<tr><td>{row.Geography}</td><td>{row.Age:.0f}</td>"
            f"<td>{row.NumOfProducts}</td>"
            f"<td>{row.ChurnProbability:.1%}</td>"
            f"<td style='color:{tier_color}; font-weight:600;'>"
            f"{row.RiskTier}</td>"
            f"<td>${row.Balance:,.0f}</td></tr>"
        )
    return "".join(rows)


def _build_css() -> str:
    """Kept as its own function purely to keep build_html_report()
    readable - it's a straight CSS string, wrapped to stay under the
    project's line-length convention rather than one long line."""
    return """
  body {
      font-family: 'Segoe UI', Arial, sans-serif;
      background: #0B1220; color: #E8ECF4;
      padding: 40px; max-width: 900px; margin: 0 auto;
  }
  h1 { font-family: Georgia, serif; margin-bottom: 4px; }
  .subtitle { color: #8792A8; margin-top: 0; }
  .kpi-row {
      display: flex; gap: 16px; margin: 28px 0; flex-wrap: wrap;
  }
  .kpi-card {
      background: #141B2E; border: 1px solid #232B42; border-radius: 10px;
      padding: 16px 20px; min-width: 170px; flex: 1;
  }
  .kpi-value {
      font-size: 1.7rem; font-weight: 700;
      font-family: 'Courier New', monospace; color: #C9A227;
  }
  .kpi-label { font-size: 0.78rem; color: #8792A8; letter-spacing: 0.03em; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; }
  th, td {
      padding: 9px 12px; border-bottom: 1px solid #232B42;
      text-align: left; font-size: 0.92rem;
  }
  th {
      color: #8792A8; font-weight: 600;
      text-transform: uppercase; font-size: 0.75rem;
  }
  .methodology {
      color: #8792A8; font-size: 0.82rem; border-left: 2px solid #C9A227;
      padding: 4px 0 4px 14px; margin-top: 36px; line-height: 1.6;
  }
  .caveat {
      color: #D6A550; font-size: 0.82rem; border-left: 2px solid #D64550;
      padding: 4px 0 4px 14px; margin-top: 16px; line-height: 1.6;
  }
"""


def _build_kpi_row(kpis: dict) -> str:
    """Kept separate from the main f-string for the same readability
    reason as _build_css() - four near-identical card blocks are much
    easier to scan built up in a loop than repeated inline."""
    cards = [
        (f"{kpis['total_customers']:,}", "ACTIVE CUSTOMERS"),
        (f"{kpis['predicted_churn_rate']:.1%}", "PREDICTED CHURN RATE"),
        (f"${kpis['expected_revenue_at_risk']:,.0f}", "EXPECTED REVENUE AT RISK"),
        (f"{kpis['high_risk_count']:,}", "HIGH-RISK CUSTOMERS"),
    ]
    card_html = "".join(
        f'<div class="kpi-card"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>'
        for value, label in cards
    )
    return f'<div class="kpi-row">{card_html}</div>'


def build_html_report(
    kpis: dict, tier_df: pd.DataFrame, top_at_risk_df: pd.DataFrame,
) -> str:
    """Return a complete, self-contained HTML document as a string,
    ready to write to disk or serve directly via st.download_button.
    """
    chart_b64 = _build_tier_chart(tier_df)
    generated_at = datetime.now().strftime("%B %d, %Y at %H:%M")
    top_rows_html = _rows_to_html(top_at_risk_df)
    kpi_row_html = _build_kpi_row(kpis)
    css = _build_css()
    n_customers = len(top_at_risk_df)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Churn Risk Executive Report</title>
<style>
{css}
</style>
</head>
<body>
  <h1>Customer Churn Risk &mdash; Executive Report</h1>
  <p class="subtitle">
    Generated {generated_at} &middot; Active customer base only
  </p>

  {kpi_row_html}

  <h2>Risk Tier Distribution</h2>
  <img src="data:image/png;base64,{chart_b64}"
       style="max-width:520px; border-radius:8px;">

  <h2>Top {n_customers} At-Risk Customers</h2>
  <table>
    <tr>
      <th>Geography</th><th>Age</th><th>Products</th>
      <th>Churn Probability</th><th>Risk Tier</th><th>Balance</th>
    </tr>
    {top_rows_html}
  </table>

  <div class="methodology">
    <strong>Methodology:</strong> Expected Revenue at Risk =
    &Sigma; (churn probability &times; account balance) across all
    currently-active customers &mdash; a probability-weighted estimate,
    not a hard yes/no count. Only customers who have not yet churned
    are scored; predicting risk for customers who already left doesn't
    help prevent anything.
  </div>
  <div class="caveat">
    <strong>Calibration note:</strong> models trained with SMOTE class
    balancing can produce probabilities shifted from the true
    population base rate unless explicitly recalibrated. Treat this
    report's dollar figures as directionally useful for
    prioritization, not as a precise forecast, until calibration has
    been checked against real outcomes.
  </div>
  <div class="methodology">
    Model trained on a synthetic dataset engineered to mirror
    realistic bank churn patterns, not real customer records &mdash;
    see the project README for full disclosure. Open this file in any
    browser; use File &rarr; Print &rarr; Save as PDF for a PDF copy.
  </div>
</body>
</html>"""
