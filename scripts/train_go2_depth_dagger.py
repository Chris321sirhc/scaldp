#!/usr/bin/env python
"""Compatibility CLI delegate. Implementation lives in trudi.runs.launch_depth_dagger."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.runs.launch import family_main, family_parser

def parser():
    return family_parser('depth_dagger')

def main(argv=None):
    return family_main('depth_dagger', argv)

if __name__ == "__main__":
    raise SystemExit(main())
