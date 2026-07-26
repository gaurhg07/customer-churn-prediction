"""
src/utils/logger.py

A small helper that gives every module in this project the same,
consistently-formatted logging setup - instead of everyone sprinkling
print() statements everywhere.

Why this matters:
    print() disappears the moment your terminal closes. A logger writes
    timestamped messages to BOTH your screen and a .log file, so when
    something misbehaves during model training, you have a written
    record of exactly what happened and when. This is the same habit
    real ML teams use to debug production pipelines - it's worth
    mentioning in an interview if asked how you'd debug a failed run.

Usage in any other file:
    from src.utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Loaded 10000 rows")
    logger.warning("Found 37 missing values in TotalCharges")
"""

import logging
import sys
from pathlib import Path

# reports/logs/ lives two folders above this file (src/utils/logger.py
# -> src/utils -> src -> project root -> reports/logs)
LOG_DIR = Path(__file__).resolve().parents[2] / "reports" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Create (or fetch) a logger that writes to both console and a shared log file.

    Args:
        name: usually just pass __name__ - that way log messages show you
            exactly which file they came from.

    Returns:
        A configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Without this check, calling get_logger() twice for the same module
    # would attach two sets of handlers, and every message would print
    # twice. This is a common gotcha with Python's built-in logging module.
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(LOG_DIR / "project.log")
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
