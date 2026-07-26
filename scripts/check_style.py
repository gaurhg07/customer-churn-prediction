"""
scripts/check_style.py

A minimal, dependency-free style checker, used by CI (see
.github/workflows/ci.yml) and safe to run locally at any time:

    python scripts/check_style.py .

This is NOT a replacement for a real linter (ruff or flake8) - it only
catches line length, trailing whitespace, tabs, missing final newlines,
and actual syntax errors. Installing ruff and running it for real is a
natural next step once you have network access - see the README's
"Future Improvements" section.
"""

import ast
import sys
from pathlib import Path

MAX_LINE_LENGTH = 99


def check_file(path: Path) -> list:
    issues = []
    text = path.read_text()
    lines = text.splitlines()

    for i, line in enumerate(lines, 1):
        if len(line) > MAX_LINE_LENGTH:
            issues.append(
                f"{path}:{i}: line too long ({len(line)} > {MAX_LINE_LENGTH})"
            )
        if line != line.rstrip():
            issues.append(f"{path}:{i}: trailing whitespace")
        if "\t" in line:
            issues.append(f"{path}:{i}: contains a tab character")

    if text and not text.endswith("\n"):
        issues.append(f"{path}: missing newline at end of file")

    try:
        ast.parse(text)
    except SyntaxError as e:
        issues.append(f"{path}: SYNTAX ERROR - {e}")

    return issues


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    all_issues = []
    py_files = sorted(
        p for p in root.rglob("*.py") if "__pycache__" not in str(p)
    )

    for f in py_files:
        all_issues.extend(check_file(f))

    print(f"Checked {len(py_files)} Python files")
    if all_issues:
        print(f"\n{len(all_issues)} issue(s) found:\n")
        for issue in all_issues:
            print(f"  {issue}")
        sys.exit(1)
    else:
        print("No issues found.")


if __name__ == "__main__":
    main()
