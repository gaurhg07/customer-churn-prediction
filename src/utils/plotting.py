"""
src/utils/plotting.py

One shared helper for saving matplotlib figures, used by every
visualization module in this project (EDA charts, model evaluation
charts, and eventually the Streamlit app). Written once here instead of
copy-pasted into each new plotting file.
"""

from pathlib import Path

import matplotlib.pyplot as plt

import config


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save a figure into reports/figures/ and close it to free memory."""
    out_path = config.FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
