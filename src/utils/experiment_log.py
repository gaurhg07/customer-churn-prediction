"""
src/utils/experiment_log.py

One shared helper for appending model results to a persistent
experiment log - used by Phase 5 (baseline comparison) and Phase 6
(post-tuning results), so every phase that evaluates models writes to
the same running history instead of each keeping its own copy of this
logic.
"""

from datetime import datetime

import pandas as pd

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def log_experiment(results_df: pd.DataFrame, phase_label: str) -> None:
    """Append a run's results to reports/experiment_log.csv.

    Every call APPENDS a new row (or rows) - never overwrites. That's
    the entire point: the log builds a full history of every run
    across every phase, which is what makes it useful as a
    lightweight, dependency-free stand-in for a tool like MLflow.
    """
    log_path = config.REPORTS_DIR / "experiment_log.csv"
    run_df = results_df.copy()
    run_df.insert(0, "timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    run_df.insert(1, "phase", phase_label)

    if log_path.exists():
        combined = pd.concat([pd.read_csv(log_path), run_df], ignore_index=True)
    else:
        combined = run_df
    combined.to_csv(log_path, index=False)
    logger.info(f"Appended {len(run_df)} row(s) to {log_path}")
