#!/usr/bin/env python3
"""Select the final campaign's KD and AM λ per student (D7.3) and print the H1a line."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.analysis.lambda_selection import main

if __name__ == "__main__":
    raise SystemExit(main())
