#!/usr/bin/env python3
"""Regenerate the thesis figures from a campaign run set (H-E148); see scaldp.reporting.thesis."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.reporting.thesis.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
