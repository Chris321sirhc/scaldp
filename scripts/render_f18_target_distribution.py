#!/usr/bin/env python
"""Analyse the F18 target-distribution harvest and render the panel (b) candidates.

With --harvest: verify the pool against its remote-before-copy manifest, write the derived
archive files and their hashes, then render. Without it: re-render from the hashed archive.
"""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from scaldp.reporting.thesis.target_distribution import SPEC, analyse, render  # noqa: E402
from scaldp.reporting.thesis.state_matched import sha256  # noqa: E402

ARCHIVE = ROOT / 'docs/reports/2026-11-17-f18-target-distribution'
TOY = ROOT / 'docs/reports/2026-11-16-deck-figures-v2/methods/by-id/F18.png'
INPUTS = ('preregistration.md', 'analysis.json', 'target-screen.csv', 'neighbourhoods.npz',
          'raw/harvest.sha256', 'raw/inputs.json', 'raw/receipt.json', 'raw/references.npz')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--harvest', type=Path, help='verified harvest directory holding pool.npz')
    p.add_argument('--archive', type=Path, default=ARCHIVE)
    p.add_argument('--spec', default=SPEC, help='collection spec, relative to the scaldp root')
    p.add_argument('--footer', help="composite footer (default 'Seed-0 KD checkpoints; targets before smoothing')")
    args = p.parse_args()
    hashes_path = args.archive / 'artifact-hashes.json'
    if args.harvest:
        summary = analyse(args.harvest, args.archive, args.spec)
        receipt = json.loads((args.archive / 'raw/receipt.json').read_text())
        hashes = {'schema': 'f18-target-artifact-hashes/v1',
                  'pool': {'harvest': str(args.harvest), 'sha256': receipt['pool_sha256'],
                           'states': receipt['pool_states']},
                  'inputs': {name: sha256(args.archive / name) for name in INPUTS}}
        hashes_path.write_text(json.dumps(hashes, indent=2) + '\n')
        print(f"F18T: target passes at {summary['references_target_passing']}/{summary['references']} "
              f"references ({summary['joint_targets_passing']}/{summary['joint_targets']} joints); "
              f"TruDi {summary['references_trudi_passing']}/{summary['references']}")
    hashes = json.loads(hashes_path.read_text())
    outputs = render(args.archive, TOY, **({'footer': args.footer} if args.footer else {}))
    hashes['toy'] = {'path': str(TOY.relative_to(ROOT)), 'sha256': sha256(TOY)}
    hashes['outputs'] = outputs
    hashes_path.write_text(json.dumps(hashes, indent=2) + '\n')
    for name, digest in outputs.items():
        print(f'{digest}  {name}')


if __name__ == '__main__':
    main()
