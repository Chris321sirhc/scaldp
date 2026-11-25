#!/usr/bin/env python3
"""Offline verified final-suite teacher reference."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.eval.reference_return import main

if __name__ == "__main__":
    raise SystemExit(main())
