#!/usr/bin/env python
"""Rule F18M-1: search a harvested F18 pool for selected two-peaked target cases, attach the probe, render.

  search --harvest DIR --archive DIR [--reference-archive DIR]   whole-pool count, top-N, probe inputs
  attach --probe DIR --archive DIR [--reference-archive DIR]     peak alignment, storage check
  render --archive DIR                                           panel (b) case figures

Any harvest with harvest.sha256, pool.npz (PR #115 pool fields) and references.npz runs unchanged.
"""
from pathlib import Path
import argparse
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from scaldp.reporting.thesis import multimodal_search as ms  # noqa: E402
from scaldp.reporting.thesis.state_matched import sha256  # noqa: E402

ARCHIVE = ROOT / 'docs/reports/2026-11-17-f18-multimodal-search'
HASHED = ('preregistration.md', 'search.json', 'candidates.npz', 'cases.npz', 'probe-inputs.npz')


def _hashes(archive, outputs=None):
    path = archive / 'artifact-hashes.json'
    hashes = json.loads(path.read_text()) if path.is_file() else {'schema': 'f18-multimodal-artifact-hashes/v1'}
    hashes['inputs'] = {name: sha256(archive / name) for name in HASHED if (archive / name).is_file()}
    for name in ('probe/harvest.sha256', 'probe/receipt.json', 'probe/probe.npz'):
        if (archive / name).is_file():
            hashes['inputs'][name] = sha256(archive / name)
    if outputs is not None:
        hashes['outputs'] = outputs
    path.write_text(json.dumps(hashes, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=('search', 'attach', 'render'))
    p.add_argument('--harvest', type=Path, help='verified pool harvest (search)')
    p.add_argument('--probe', type=Path, help='verified probe harvest (attach)')
    p.add_argument('--archive', type=Path, default=ARCHIVE)
    p.add_argument('--reference-archive', type=Path,
                   help='PR #115 archive: reproduction gate (search) and storage check (attach)')
    p.add_argument('--preregistration', type=Path,
                   help='registration the probe receipt pins (attach); default ARCHIVE/preregistration.md')
    p.add_argument('--typical', help='render: the unselected screen result stated next to the cases')
    p.add_argument('--checkpoints', help="render: checkpoint label (default 'seed-0 KD checkpoints')")
    args = p.parse_args()
    if args.stage == 'search':
        start = time.time()

        def log(done, total):
            if done % 4096 < 256 or done == total:
                print(f'F18M search {done}/{total} ({time.time() - start:.0f}s)', flush=True)
        summary, _ = ms.search(args.harvest, args.archive, args.reference_archive, log=log)
        _hashes(args.archive)
        print(f"F18M {summary['rule']}: {summary['candidates_passing']}/{summary['screened']} look-alike sets "
              f"pass in >=1 joint ({summary['joint_passes']}/{summary['joint_targets']} joints); "
              f"selected {summary['selected']}/{summary['n']}; gate {summary['reproduction_gate']}")
    elif args.stage == 'attach':
        summary = ms.attach(args.probe, args.archive, args.reference_archive, args.preregistration)
        _hashes(args.archive)
        for case in summary['cases']:
            print(f"case {case['case'] + 1}: {case['alignment']['alignment']}")
        print(f"storage check: {summary['storage_check']}")
    else:
        labels = {k: v for k, v in (('typical', args.typical), ('checkpoints', args.checkpoints)) if v}
        outputs = ms.render(args.archive, **labels)
        _hashes(args.archive, outputs)
        for name, digest in outputs.items():
            print(f'{digest}  {name}')


if __name__ == '__main__':
    main()
