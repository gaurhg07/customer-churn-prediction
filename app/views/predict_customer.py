"""
app/views/predict_customer.py

Single-customer prediction form. Executed as a page by st.navigation -
see app/app.py.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.theme import probability_gauge_html, COLOR_STAYED, COLOR_CHURNED
from app.utils import get_predictor, get_explainer
from src.models.risk import get_risk_tier, RISK_TIER_COLORS, generate_recommendations

st.title("\U0001F52E Predict Customer Churn")
st.markdown(
    "Enter a customer's details to get their churn probability. All "
    "values run through the exact same cleaning, feature engineering, "
    "and preprocessing pipeline used to train the model."
)

try:
    predictor = get_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.form("predict_customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics**")
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        gender = st.selectbox("Gender", ["Female", "Male"])
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])

    with col2:
        st.markdown("**Account details**")
        credit_score = st.number_input(
            "Credit Score", min_value=300, max_value=850, value=650,
            help="Standard 300-850 scoring range."
        )
        tenure = st.number_input("Tenure (years with bank)", min_value=0, max_value=10, value=3)
        balance = st.number_input("Account Balance ($)", min_value=0.0, value=75000.0, step=1000.0)
        estimated_salary = st.number_input(
            "Estimated Salary ($)", min_value=0.0, value=65000.0, step=1000.0
        )

    with col3:
        st.markdown("**Engagement**")
        num_of_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_cr_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
        is_active_member = st.selectbox("Active Member?", ["Yes", "No"])

    submitted = st.form_submit_button("Predict Churn Risk", type="primary", width="stretch")

if submitted:
    customer_df = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": 1 if has_cr_card == "Yes" else 0,
        "IsActiveMember": 1 if is_active_member == "Yes" else 0,
        "EstimatedSalary": estimated_salary,
    }])

    result = predictor.predict(customer_df)
    probability = float(result["ChurnProbability"].iloc[0])
    risk_tier = get_risk_tier(probability)
    tier_color = RISK_TIER_COLORS[risk_tier]

    st.markdown("---")
    st.subheader("Result")

    result_col1, result_col2 = st.columns([2, 1])
    with result_col1:
        st.markdown(f"**Churn probability: {probability:.1%}**")
        st.markdown(probability_gauge_html(probability), unsafe_allow_html=True)
    with result_col2:
        st.markdown(
            f'<div style="text-align:center; padding: 14px; border-radius: 10px; '
            f'border: 1px solid {tier_color}; background: {tier_color}22;">'
            f'<div style="font-size:0.8rem; color:#8792A8;">RISK TIER</div>'
            f'<div style="font-size:1.6rem; font-weight:700; color:{tier_color}; '
            f'font-family:\'JetBrains Mono\', monospace;">{risk_tier.upper()}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Why this prediction")
    try:
        explainer = get_explainer(predictor)
        contributions, base_value = explainer.explain_customer(customer_df)

        top_contributions = sorted(contributions, key=lambda pair: abs(pair[1]), reverse=True)[:8]
        top_contributions = top_contributions[::-1]  # largest at top of the chart
        clean_names = [n.split("__")[-1] if "__" in n else n for n, _ in top_contributions]
        values = [v for _, v in top_contributions]
        bar_colors = [COLOR_CHURNED if v > 0 else COLOR_STAYED for v in values]

        fig = go.Figure(go.Bar(
            x=values, y=clean_names, orientation="h",
            marker_color=bar_colors,
            text=[f"{v:+.3f}" for v in values], textposition="outside",
        ))
        fig.update_layout(
            template="plotly_dark", height=380,
            xaxis_title="Impact on churn probability (SHAP value)",
            margin=dict(l=10, r=60, t=10, b=40),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Baseline (average customer) probability: {base_value:.1%}. "
            "Red bars pushed this customer's prediction toward churn; "
            "blue bars pushed toward staying."
        )

        st.markdown("#### Recommended actions")
        recommendations = generate_recommendations(contributions)
        for i, rec in enumerate(recommendations, 1):
            st.markdown(f"{i}. {rec}")

    except FileNotFoundError as e:
        st.warning(f"Explainability engine unavailable: {e}")
