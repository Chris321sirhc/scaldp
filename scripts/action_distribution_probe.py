#!/usr/bin/env python
"""Compatibility CLI delegate. Implementation lives in scripts.tools.action_distribution."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scripts.tools.action_distribution import main, parser

if __name__ == "__main__":
    raise SystemExit(main())
