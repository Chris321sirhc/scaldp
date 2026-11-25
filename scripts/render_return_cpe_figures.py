#!/usr/bin/env python
"""Render the deck's final task return | final CPE pairs (F1, F7, F8, F4, F5), CPU only.

Reads one published results scope through its manifest (every file hash-checked before it is
read) and writes the pairs, their plotted rows and checks, plus return-cpe-hashes.json: the
manifest and every input file read, the generator code, and every output.
"""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from scaldp.reporting.thesis import published_figures, style  # noqa: E402
from scaldp.reporting.thesis.state_matched import sha256  # noqa: E402

RESULTS = ROOT.parent / 'planning/reports/final-results-data/no-slopes'
OUT = ROOT / 'docs/reports/2026-11-17-return-cpe-figures'
CODE = ('src/scaldp/reporting/thesis/published_figures.py', 'src/scaldp/reporting/thesis/core_figures.py',
        'src/scaldp/reporting/thesis/style.py', 'scripts/render_return_cpe_figures.py')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=RESULTS)
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    results = published_figures.PublishedResults(args.results.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    with style.scope(results.scope_id):
        files = published_figures.return_cpe_figures(results, args.out)
    provenance = results.provenance()
    hashes = {'schema': 'return-cpe-figures-hashes/v1',
              'scope_id': provenance['scope_id'],
              'results': os.path.relpath(args.results.resolve(), ROOT),
              'scaldp_commit_of_results': provenance['scaldp_commit'],
              'run_table_sha256': provenance['run_table_sha256'],
              'inputs': {f['path']: f['sha256'] for f in provenance['files']},
              'code': {name: sha256(ROOT / name) for name in CODE},
              'outputs': {path.name: sha256(path) for path in files}}
    (args.out / 'return-cpe-hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
    for name, digest in hashes['outputs'].items():
        print(f'{digest}  {name}')


if __name__ == '__main__':
    main()
