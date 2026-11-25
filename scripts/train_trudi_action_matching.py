#!/usr/bin/env python
"""Compatibility CLI delegate. Implementation lives in trudi.runs.launch_action_matching."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.runs.launch import family_main, family_parser

def parser():
    return family_parser('action_matching')

def main(argv=None):
    return family_main('action_matching', argv)

if __name__ == "__main__":
    raise SystemExit(main())
