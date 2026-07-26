"""
src/models/risk.py

Turns a raw churn probability into a business-meaningful risk tier, and
turns a customer's SHAP contributions into concrete retention actions.

Kept separate from explain.py on purpose: this module takes SHAP values
as plain (feature_name, value) pairs rather than importing shap itself,
which means the recommendation LOGIC can be fully tested without SHAP
installed - only explain.py (which actually computes SHAP values) is
untestable in this sandbox.
"""

import config

RISK_TIER_COLORS = {
    "Low": "#3B82C4",     # same blue used for "stayed" in every chart since Phase 1
    "Medium": "#C9A227",  # the app's brass accent color
    "High": "#D64550",    # same coral used for "churned" in every chart since Phase 1
}

# Maps an underlying business concept to a concrete retention action.
# Keys are matched against SHAP feature names via _map_to_concept()
# below, which strips ColumnTransformer prefixes/suffixes first (e.g.
# "onehot__Geography_Germany" -> "Geography").
RECOMMENDATION_RULES = {
    "IsActiveMember": (
        "Customer is inactive on their account - prioritize a "
        "re-engagement outreach (app notification, personal call) to "
        "rebuild usage habits before they disengage completely."
    ),
    "IsOverProducted": (
        "Customer holds 3+ products, a pattern strongly linked to "
        "churn in this data - a portfolio review call is likely more "
        "effective than further upselling."
    ),
    "NumOfProducts": (
        "Product count is a contributing factor - review whether this "
        "customer's current product mix actually fits their needs."
    ),
    "Geography": (
        "This customer's region shows elevated churn in this data - "
        "consider a region-specific retention offer."
    ),
    "IsZeroBalance": (
        "Customer holds no balance in this account, suggesting it may "
        "be a secondary account - consider an incentive to consolidate "
        "more of their balance here."
    ),
    "Balance": (
        "Account balance is a contributing factor - for high-balance "
        "customers, a relationship manager check-in is often "
        "warranted; for near-zero balances, focus on activation."
    ),
    "CreditScore": (
        "Customer's credit profile is a contributing factor - a "
        "tailored financial health check-in may help."
    ),
    "CreditScoreBand": (
        "Customer's credit tier is a contributing factor - a "
        "tailored financial health check-in may help."
    ),
    "Age": (
        "Customer's age bracket correlates with elevated risk here - "
        "consider messaging tailored to their life stage."
    ),
    "TenureToAgeRatio": (
        "This customer's relative loyalty (tenure vs. age) stands out - "
        "worth a closer look at their account history."
    ),
    "EngagementScore": (
        "Overall engagement (credit card + active status) is low - "
        "focus on activation before offering new products."
    ),
    "BalanceToSalaryRatio": (
        "The relationship between this customer's balance and income "
        "is a contributing factor worth reviewing."
    ),
    "Gender": (
        "Gender showed as a contributing factor - use this as context "
        "only, not as a standalone basis for differential treatment."
    ),
}

DEFAULT_RECOMMENDATION = (
    "No single dominant risk factor stood out - risk appears to come "
    "from a combination of smaller factors. A general relationship "
    "check-in is a reasonable next step."
)


def get_risk_tier(probability: float) -> str:
    """Bucket a churn probability into Low / Medium / High.

    Boundaries come from config.py (RISK_TIER_LOW_THRESHOLD /
    RISK_TIER_MEDIUM_THRESHOLD) - see the comment there for why they're
    clean round numbers rather than a statistically-derived cutoff.
    """
    if probability < config.RISK_TIER_LOW_THRESHOLD:
        return "Low"
    elif probability < config.RISK_TIER_MEDIUM_THRESHOLD:
        return "Medium"
    return "High"


def _map_to_concept(feature_name: str) -> str:
    """Map an encoded/transformed feature name back to the underlying
    business concept used as a key in RECOMMENDATION_RULES.

    ColumnTransformer's pandas output names columns like
    'scale__CreditScore', 'onehot__Geography_Germany', or
    'ordinal__CreditScoreBand'. This strips the step-name prefix, then
    matches by prefix against known concepts (which also correctly
    handles one-hot's category suffix, e.g. Geography_Germany ->
    Geography).
    """
    name = feature_name.split("__")[-1] if "__" in feature_name else feature_name
    # Check LONGEST concept names first. Dict order alone isn't safe here:
    # "BalanceToSalaryRatio" starts with "Balance", so without this,
    # whichever concept happens to be inserted first would silently
    # shadow the other - which is exactly what happened when this was
    # first tested (BalanceToSalaryRatio was unreachable, always
    # matching "Balance" instead).
    for concept in sorted(RECOMMENDATION_RULES, key=len, reverse=True):
        if name.startswith(concept):
            return concept
    return name


def generate_recommendations(
    feature_contributions: list, top_n: int = 3
) -> list:
    """Turn a customer's SHAP contributions into up to top_n concrete
    retention actions.

    Args:
        feature_contributions: list of (feature_name, shap_value) pairs
            for ONE customer. Deliberately plain Python types (no shap
            dependency here) so this function can be tested directly.
        top_n: maximum number of recommendations to return.

    Returns:
        A list of human-readable recommendation strings, ordered by
        how strongly each underlying factor pushed toward churn. Only
        POSITIVE contributions are considered - a factor pushing
        someone TOWARD staying doesn't need a retention action.
    """
    churn_pushing = sorted(
        [(name, value) for name, value in feature_contributions if value > 0],
        key=lambda pair: -pair[1],
    )

    seen_concepts = set()
    recommendations = []
    for feature_name, _ in churn_pushing:
        concept = _map_to_concept(feature_name)
        if concept in seen_concepts or concept not in RECOMMENDATION_RULES:
            continue
        recommendations.append(RECOMMENDATION_RULES[concept])
        seen_concepts.add(concept)
        if len(recommendations) >= top_n:
            break

    return recommendations if recommendations else [DEFAULT_RECOMMENDATION]
