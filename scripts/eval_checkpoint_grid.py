#!/usr/bin/env python3
"""Score a recipe's regular checkpoint grid through scaldp.eval."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.eval.checkpoint_grid import main

if __name__ == "__main__":
    raise SystemExit(main())
