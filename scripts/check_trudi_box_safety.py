#!/usr/bin/env python
"""Compatibility CLI delegate. Implementation lives in scripts.tools.box_safety."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scripts.tools.box_safety import parser, run

def main():
    return run(parser().parse_args())

if __name__ == "__main__":
    raise SystemExit(main())
