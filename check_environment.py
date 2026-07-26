"""
check_environment.py

RUN THIS FIRST, before anything else.

What it does:
    Confirms your Python version and every third-party library this
    project depends on are installed and importable. Think of it as a
    pre-flight checklist - it doesn't build anything, it just tells you
    whether your environment is actually ready to build on.

How to run:
    python check_environment.py
"""

import sys
import importlib

# Minimum Python version this project targets.
REQUIRED_PYTHON = (3, 12)

# Left side = the name you 'pip install'. Right side = the name you
# 'import' in code. These are sometimes different - e.g. you install
# "scikit-learn" but write "import sklearn".
REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "xgboost": "xgboost",
    "imbalanced-learn": "imblearn",
    "shap": "shap",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "streamlit": "streamlit",
    "joblib": "joblib",
}


def check_python_version() -> bool:
    """Print and return whether the running Python meets the minimum version."""
    current = sys.version_info[:2]
    ok = current >= REQUIRED_PYTHON
    status = "OK" if ok else "TOO OLD"
    print(f"[{status}] Python {current[0]}.{current[1]} "
          f"(need >= {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]})")
    return ok


def check_packages() -> list:
    """Try importing every required package. Return the list of names missing."""
    missing = []
    for display_name, import_name in REQUIRED_PACKAGES.items():
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown")
            print(f"[OK]      {display_name:<18} {version}")
        except ImportError:
            print(f"[MISSING] {display_name:<18} -> pip install {display_name}")
            missing.append(display_name)
    return missing


def main() -> None:
    print("=" * 55)
    print("Environment check - Customer Churn Prediction System")
    print("=" * 55)

    python_ok = check_python_version()
    print("-" * 55)
    missing = check_packages()
    print("=" * 55)

    if python_ok and not missing:
        print("Everything is ready. You're good to move to Phase 1.")
    else:
        print("Environment isn't fully ready yet - see the flags above.")
        if missing:
            print("Quickest fix: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
