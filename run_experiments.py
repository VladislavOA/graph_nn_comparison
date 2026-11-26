"""Execute the full analysis notebook and regenerate its report figures."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "final_gcn_sgc_stress_test.ipynb"
RESULTS = ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the notebook execution command without running experiments.",
    )
    args = parser.parse_args()

    command = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--ExecutePreprocessor.timeout=-1",
        "--output",
        "final_gcn_sgc_stress_test.executed.ipynb",
        "--output-dir",
        str(RESULTS),
        str(NOTEBOOK),
    ]
    if args.dry_run:
        print(subprocess.list2cmdline(command))
        return

    RESULTS.mkdir(exist_ok=True)
    subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run(
        [sys.executable, str(ROOT / "plot_results.py")],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
