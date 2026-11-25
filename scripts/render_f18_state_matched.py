#!/usr/bin/env python
"""Analyse the pre-registered F18 production harvest and render the fixed panel."""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from scaldp.reporting.thesis.state_matched import analyse, render, sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=ROOT/'docs/reports/2026-11-16-f18-state-matched')
    args=p.parse_args()
    result=analyse(args.archive)
    toy=ROOT/'docs/reports/2026-11-16-deck-figures-v2/methods/by-id/F18.png'
    display=render(args.archive,toy)
    (args.archive/'display.json').write_text(json.dumps(display,indent=2)+'\n')
    print(f"F18: {result['observations_passing']}/{result['observations']} observations pass; "
          f"{result['joint_conditionals_passing']}/{result['joint_conditionals']} joint conditionals pass")


if __name__=='__main__':
    main()
