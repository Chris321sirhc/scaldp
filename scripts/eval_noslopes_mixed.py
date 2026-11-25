#!/usr/bin/env python3
"""Re-evaluate chosen grid checkpoints' mixed rows without slopes tiles (H-R3)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.eval.checkpoint_grid import noslopes_main

if __name__ == "__main__":
    raise SystemExit(noslopes_main())
