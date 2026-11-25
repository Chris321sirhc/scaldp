#!/usr/bin/env python
"""Render the F18 single panels for slides 8a/8b, CPU only.

8b is the F18T routed-expert target at the registered display reference, stacked by routed
expert, from the hashed archive. 8a is the seeded F18 toy drawn in 8b's exact frame, labelled
"illustrative, not data"; only its figure and its generator (toy constants, seeds) are kept.
Writes the PNGs, 8b's plotted numbers and panel-hashes.json (inputs, generator, outputs).
"""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from scaldp.reporting.thesis.target_distribution import render_single_panels  # noqa: E402
from scaldp.reporting.thesis.state_matched import sha256  # noqa: E402

ARCHIVE = ROOT / 'docs/reports/2026-11-17-f18-target-distribution'
OUT = ROOT / 'docs/reports/2026-11-17-f18-single-panels'
INPUTS = ('artifact-hashes.json', 'analysis.json', 'neighbourhoods.npz', 'raw/harvest.sha256',
          'raw/references.npz')
CODE = ('src/scaldp/reporting/thesis/method_figures.py', 'src/scaldp/reporting/thesis/target_distribution.py',
        'src/scaldp/reporting/thesis/state_matched.py', 'src/scaldp/reporting/thesis/style.py')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=ARCHIVE)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--shared-ylim', action='store_true',
                   help='one density axis for 8a and 8b (0 to the larger autoscaled top); writes '
                        '*-sharedy.png and panel-hashes-sharedy.json, leaving the free-axis files alone')
    args = p.parse_args()
    outputs, generator, top = render_single_panels(args.archive, args.out, shared_ylim=args.shared_ylim)
    hashes = {'schema': 'f18-single-panels-hashes/v1',
              'archive': str(args.archive.relative_to(ROOT)),
              'inputs': {name: sha256(args.archive / name) for name in INPUTS},
              'code': {name: sha256(ROOT / name) for name in CODE},
              'toy_generator': {'function': 'scaldp.reporting.thesis.method_figures.toy_lookalike_target',
                                **generator},
              'outputs': outputs}
    name = 'panel-hashes.json'
    if args.shared_ylim:
        hashes['shared_ylim'] = {'bottom': 0.0, 'top': top,
                                 'rule': 'max over 8a and 8b of the autoscaled density top'}
        name = 'panel-hashes-sharedy.json'
    (args.out / name).write_text(json.dumps(hashes, indent=2) + '\n')
    for name, digest in outputs.items():
        print(f'{digest}  {name}')


if __name__ == '__main__':
    main()
