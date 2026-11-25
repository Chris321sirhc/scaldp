#!/usr/bin/env python
"""Render the F18 all-joints overview candidates from the hashed state-matched archive."""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from scaldp.reporting.thesis.state_matched import render_all_joints, sha256

INPUTS = ('artifact-hashes.json', 'raw/harvest.sha256', 'raw/receipt.json', 'raw/samples.npz',
          'joint-screen.csv', 'preregistration.md')
OUTPUTS = ('F18-all-joints-displayed.png', 'F18-screen-overview.png', 'F18-passing-joints.png')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=ROOT/'docs/reports/2026-11-16-f18-state-matched')
    p.add_argument('--out', type=Path, default=ROOT/'docs/reports/2026-11-17-f18-all-joints')
    args = p.parse_args()
    summary = render_all_joints(args.archive, args.out)
    archive = args.archive.resolve().relative_to(ROOT)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    hashes = {'schema': 'f18-all-joints-hashes/v1', 'archive': str(archive),
              'inputs': {name: sha256(args.archive/name) for name in INPUTS},
              'outputs': {name: sha256(args.out/name) for name in OUTPUTS + ('summary.json',)}}
    (args.out/'hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print(f"F18 all joints: {summary['joint_conditionals_passing']}/{summary['joint_conditionals']} joint "
          f"conditionals, {summary['observations_passing']}/{summary['observations']} observations pass")


if __name__ == '__main__':
    main()
