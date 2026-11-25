#!/usr/bin/env python3
"""Export the constants the thesis method figures draw; see scaldp.tooling.thesis_constants."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.tooling.thesis_constants import main

if __name__ == "__main__":
    raise SystemExit(main())
