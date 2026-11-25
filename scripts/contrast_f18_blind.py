#!/usr/bin/env python
"""Depth-vs-blind F18 look-alike contrast: one row per input space, read from hashed archives and pools.

Per side: references whose target passes the F18 screen (24-reference screen), pool look-alike sets passing
in >= 1 joint (rule F18M-1), and the medians of the between-expert share and the other-expert fraction,
over the 24 references and over every screened pool set. Reads frozen arrays only; writes
``depth-vs-blind.json`` and ``.csv`` into the blind archive.
"""
from pathlib import Path
import argparse
import csv
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np  # noqa: E402
from scaldp.reporting.thesis import multimodal_search as ms  # noqa: E402

REPORTS = ROOT / 'docs/reports'
SIDES = {
    'depth': {'analysis': REPORTS / '2026-11-17-f18-target-distribution/analysis.json',
              'search': REPORTS / '2026-11-17-f18-multimodal-search',
              'students': 'seed-0 depth KD (PR #115, #116)'},
    'blind': {'analysis': REPORTS / '2026-11-17-f18-blind/analysis.json',
              'search': REPORTS / '2026-11-17-f18-blind/search',
              'students': 'seed-1 blind KD'},
}
COLUMNS = ('side', 'students', 'look_alike_space', 'pool_states', 'references_target_passing', 'references',
           'pool_sets_passing', 'pool_sets_screened', 'joint_targets_passing', 'joint_targets',
           'median_between_expert_trace_share_pool', 'median_other_expert_fraction_pool',
           'median_between_expert_trace_share_references', 'median_other_expert_fraction_references')


def side_row(name, side, harvest):
    """One contrast row; the pool is hash-verified against its harvest manifest before its labels are read."""
    analysis = json.loads(Path(side['analysis']).read_text())
    search = json.loads((side['search'] / 'search.json').read_text())
    ms.verify_pool_harvest(harvest)
    if ms.sha256(Path(harvest) / 'pool.npz') != search['harvest']['pool_sha256']:
        raise ValueError(f'{name}: pool is not the one the search read')
    with np.load(Path(harvest) / 'pool.npz', allow_pickle=False) as pool, \
            np.load(side['search'] / 'candidates.npz', allow_pickle=False) as candidates:
        mix = ms.expert_mix({k: candidates[k] for k in candidates.files}, pool['family'])
    records = analysis['records']
    return {'side': name, 'students': side['students'],
            'look_alike_space': search.get('space', {'space': 'input'})['space'],
            'pool_states': search['pool_states'],
            'references_target_passing': analysis['references_target_passing'],
            'references': analysis['references'],
            'pool_sets_passing': search['candidates_passing'], 'pool_sets_screened': search['screened'],
            'joint_targets_passing': search['joint_passes'], 'joint_targets': search['joint_targets'],
            'median_between_expert_trace_share_pool': mix['median_between_expert_trace_share'],
            'median_other_expert_fraction_pool': mix['median_other_expert_fraction'],
            'median_between_expert_trace_share_references':
                float(np.median([r['between_expert_trace_share'] for r in records])),
            'median_other_expert_fraction_references':
                float(np.median([r['other_expert_fraction'] for r in records]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--depth-harvest', type=Path, required=True, help='PR #115 pool harvest (main checkout logs/kit)')
    p.add_argument('--blind-harvest', type=Path, required=True, help='blind pool harvest (main checkout logs/kit)')
    args = p.parse_args()
    rows = [side_row('depth', SIDES['depth'], args.depth_harvest),
            side_row('blind', SIDES['blind'], args.blind_harvest)]
    out = REPORTS / '2026-11-17-f18-blind'
    caveat = ('Different seeds: the depth side is the seed-0 depth KD pair, the blind side the seed-1 blind KD '
              'pair. The pools also differ in behaviour (frozen depth vs blind Gaussian KD). Descriptive only.')
    (out / 'depth-vs-blind.json').write_text(json.dumps({'schema': 'f18-depth-vs-blind/v1', 'caveat': caveat,
                                                         'rows': rows}, indent=2) + '\n')
    with (out / 'depth-vs-blind.csv').open('w') as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
