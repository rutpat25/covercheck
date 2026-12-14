"""One command to build everything: download -> parse -> check -> index.

    python scripts/build_all.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    ("1/4 Download the NCD Manual PDFs", [sys.executable, "-m", "covercheck.download"]),
    ("2/4 Parse PDFs into sections", [sys.executable, "-m", "covercheck.parse_ncd"]),
    ("3/4 Spot-check the parsing", [sys.executable, "scripts/check_sections.py"]),
    ("4/4 Chunk + embed + save the index", [sys.executable, "-m", "covercheck.index"]),
]


def main() -> int:
    for title, cmd in STEPS:
        print(f"\n=== {title} ===")
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"\nStopped at step: {title}. Fix the error above, then run this script again.")
            return 1
    print("\nAll done. Try:  python scripts/ask.py \"Is CPAP covered for sleep apnea?\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
