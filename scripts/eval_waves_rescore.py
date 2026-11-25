#!/usr/bin/env python3
"""Re-score waves/mixed rows 0/3/6/9 of chosen grid checkpoints (--checkpoints) under the evaluator spawn rule (H-E157)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.eval.checkpoint_grid import rescore_main

if __name__ == "__main__":
    raise SystemExit(rescore_main())
