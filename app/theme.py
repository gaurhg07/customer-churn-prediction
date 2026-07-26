"""
app/theme.py

Shared visual identity for the whole app - one place that defines the
color palette, fonts, and custom CSS, imported by app.py so every page
looks consistent without copy-pasting a <style> block into each file.

Design direction: this is an internal tool for bank retention analysts,
not a consumer app - so the palette leans toward "financial terminal"
(deep ink navy, a muted brass/gold accent) rather than a bright,
playful SaaS look. The two colors that carry actual MEANING (blue for
"stayed", red/coral for "churned") are the same ones already used in
every chart back in Phase 1's EDA - that consistency is deliberate, so
a color means the same thing whether you're looking at a chart in a
report or a badge in the live app.

Honest limitation: Streamlit itself isn't installed in the sandbox this
project was built in, so this CSS could only be checked for valid
syntax, not visually verified rendering. It's built on data-testid
selectors that have been stable across recent Streamlit versions, but
double-check how it actually looks once you run it for real.
"""

COLOR_BG = "#0B1220"
COLOR_SURFACE = "#141B2E"
COLOR_BORDER = "#232B42"
COLOR_TEXT = "#E8ECF4"
COLOR_TEXT_MUTED = "#8792A8"
COLOR_ACCENT = "#C9A227"
COLOR_STAYED = "#3B82C4"   # same blue used in every EDA chart since Phase 1
COLOR_CHURNED = "#D64550"  # same coral used in every EDA chart since Phase 1


def get_custom_css() -> str:
    """Returns a <style> block to inject once, from app.py, via
    st.markdown(..., unsafe_allow_html=True)."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&display=swap');

:root {{
    --color-bg: {COLOR_BG};
    --color-surface: {COLOR_SURFACE};
    --color-border: {COLOR_BORDER};
    --color-text: {COLOR_TEXT};
    --color-text-muted: {COLOR_TEXT_MUTED};
    --color-accent: {COLOR_ACCENT};
    --color-stayed: {COLOR_STAYED};
    --color-churned: {COLOR_CHURNED};
}}

.stApp {{
    background-color: var(--color-bg);
    color: var(--color-text);
    font-family: 'Inter', sans-serif;
}}

h1, h2, h3 {{
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--color-text) !important;
    letter-spacing: -0.01em;
}}

[data-testid="stSidebar"] {{
    background-color: var(--color-surface);
    border-right: 1px solid var(--color-border);
}}

[data-testid="stSidebar"] * {{
    color: var(--color-text) !important;
}}

/* Metric cards (KPIs) - the numbers themselves get the monospace
   "ledger" treatment, distinct from the surrounding UI text */
[data-testid="stMetric"] {{
    background-color: var(--color-surface);
    border: 1px solid var(--color-border);
    border-radius: 10px;
    padding: 16px 18px;
}}

[data-testid="stMetricValue"] {{
    font-family: 'JetBrains Mono', monospace !important;
    color: var(--color-text) !important;
}}

[data-testid="stMetricLabel"] {{
    color: var(--color-text-muted) !important;
}}

/* Primary buttons use the brass accent instead of Streamlit's default red */
.stButton > button[kind="primary"], .stFormSubmitButton > button {{
    background-color: var(--color-accent);
    color: var(--color-bg);
    border: none;
    font-weight: 600;
}}

.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{
    background-color: #DDB63A;
    color: var(--color-bg);
}}

/* Form and container cards */
[data-testid="stForm"] {{
    background-color: var(--color-surface);
    border: 1px solid var(--color-border);
    border-radius: 12px;
    padding: 24px;
}}

/* Custom badge classes used inline via st.markdown in the pages below */
.badge {{
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    font-size: 0.85rem;
}}
.badge-churn {{
    background-color: rgba(214, 69, 80, 0.18);
    color: {COLOR_CHURNED};
    border: 1px solid {COLOR_CHURNED};
}}
.badge-stay {{
    background-color: rgba(59, 130, 196, 0.18);
    color: {COLOR_STAYED};
    border: 1px solid {COLOR_STAYED};
}}

.data-quality-note {{
    color: var(--color-text-muted);
    font-size: 0.85rem;
    border-left: 2px solid var(--color-accent);
    padding-left: 10px;
}}
</style>
"""


def probability_gauge_html(probability: float) -> str:
    """A horizontal gauge showing where a probability falls across a
    fixed blue -> gold -> red spectrum, with a marker at the exact
    value. Built as plain HTML/CSS (not an SVG arc) specifically
    because it's simpler and more robust to render correctly without
    being able to visually test it first.
    """
    pct = probability * 100
    gradient = (
        f"linear-gradient(90deg, {COLOR_STAYED} 0%, "
        f"{COLOR_ACCENT} 50%, {COLOR_CHURNED} 100%)"
    )
    return f"""
<div style="margin: 12px 0 20px 0;">
  <div style="position: relative; height: 14px; border-radius: 7px;
              background: {gradient};">
    <div style="position: absolute; left: {pct}%; top: -6px; transform: translateX(-50%);
                width: 3px; height: 26px; background: white; border-radius: 2px;
                box-shadow: 0 0 4px rgba(0,0,0,0.6);"></div>
  </div>
  <div style="display: flex; justify-content: space-between; margin-top: 4px;
              font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;
              color: {COLOR_TEXT_MUTED};">
    <span>0%</span><span>50%</span><span>100%</span>
  </div>
</div>
"""
