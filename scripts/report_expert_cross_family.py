#!/usr/bin/env python
"""Build CT package 2 matrices and the explicit historical diagonal check."""
import argparse
import hashlib
import json
import math
from pathlib import Path

FAMILIES = ['stairs', 'slopes', 'rough', 'waves']
ROWS = [0, 3, 6, 9]
PREFIX = 'routed_stratified_v2/'


def row_values(record, row):
    stem = f'{PREFIX}row_{row}/'
    return {k[len(stem):]: v for k, v in record.items() if k.startswith(stem)}


def build(source, reference):
    baseline = json.loads(reference.read_text())
    records = {f: json.loads((source / f'fixed-{f}.json').read_text()) for f in FAMILIES}
    output = {'robot': 'Go2', 'task_id': 'Unitree-Go2-Rough-G1Cmd',
              'reference': str(reference), 'reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
              'protocol_checkpoint_sha256': baseline['protocol_checkpoint_sha256'],
              'episodes_per_expert_per_row': 200, 'episodes_per_matrix_cell': 50,
              'matrix_rows': FAMILIES, 'matrix_columns': FAMILIES,
              'row_mean_definition': 'equal mean over four terrain families (50 episodes each); checked against full row aggregate',
              'diagonal_check_definition': 'exact hashes, fingerprint and tile stamps; return tolerance 1e-5, fall tolerance 0; report deltas without claiming statistical equivalence',
              'rows': {}, 'diagonal_checks': []}
    for f, record in records.items():
        assert record['fixed_expert'] == f and record['policy'] == 'fixed_expert'
        assert record['task_id'] == output['task_id']
        assert record['episodes_per_row'] == 200 and record['rows'] == ROWS
        for key in ('protocol_checkpoint_sha256', 'protocol_digest', 'expert_sha256',
                    'protocol_terrain_seed', 'protocol_command_seed'):
            assert record[key] == baseline[key], (f, key)
        assert record['fixed_expert_checkpoint_sha256'] == baseline['expert_sha256'][f]
    for row in ROWS:
        base = row_values(baseline, row)
        result = {'return_mean': {}, 'fall_rate': {}, 'row_means': {},
                  'condition_fingerprint': base['condition_fingerprint']}
        for expert, record in records.items():
            measured = row_values(record, row)
            assert measured['episodes'] == 200
            assert measured['condition_fingerprint'] == base['condition_fingerprint']
            for k in ('family', 'terrain_row', 'terrain_column', 'sub_terrain'):
                assert measured['episodes_detail'][k] == base['episodes_detail'][k], (row, expert, k)
            assert measured['fixed_expert_actor']['nonfinite_steps'] == 0
            result['return_mean'][expert] = {}
            result['fall_rate'][expert] = {}
            for family in FAMILIES:
                cell = measured['by_family'][family]
                assert cell['episodes'] == 50
                assert math.isfinite(cell['return_mean']) and 0 <= cell['fall_rate'] <= 1
                result['return_mean'][expert][family] = cell['return_mean']
                result['fall_rate'][expert][family] = cell['fall_rate']
            mean_return = sum(result['return_mean'][expert].values()) / 4
            mean_fall = sum(result['fall_rate'][expert].values()) / 4
            assert math.isclose(mean_return, measured['return_mean'], abs_tol=1e-5)
            assert math.isclose(mean_fall, measured['fall_rate'], abs_tol=1e-12)
            result['row_means'][expert] = {'return_mean': mean_return, 'fall_rate': mean_fall}
            fixed = measured['by_family'][expert]
            routed = base['by_family'][expert]
            r_delta = fixed['return_mean'] - routed['return_mean']
            f_delta = fixed['fall_rate'] - routed['fall_rate']
            details, ref_details = measured['episodes_detail'], base['episodes_detail']
            picked = [i for i, f in enumerate(details['family']) if f == expert]
            paired = [details['return'][i] - ref_details['return'][i] for i in picked]
            output['diagonal_checks'].append({
                'row': row, 'expert': expert, 'episodes': 50,
                'fixed_return': fixed['return_mean'], 'routed_return': routed['return_mean'],
                'return_delta': r_delta, 'fixed_fall': fixed['fall_rate'], 'routed_fall': routed['fall_rate'],
                'fixed_return_std': fixed['return_std'], 'routed_return_std': routed['return_std'],
                'fall_delta': f_delta, 'protocol_match': True,
                'return_reproduced': abs(r_delta) <= 1e-5, 'fall_reproduced': f_delta == 0,
                'paired_return_delta_mae': sum(abs(x) for x in paired) / 50,
                'paired_return_delta_max_abs': max(abs(x) for x in paired),
                'terminated_fraction': fixed['terminated_fraction'],
                'episode_length_mean': fixed['episode_length_mean']})
        output['rows'][str(row)] = result
    output['diagonal_return_matches'] = sum(x['return_reproduced'] for x in output['diagonal_checks'])
    output['diagonal_fall_matches'] = sum(x['fall_reproduced'] for x in output['diagonal_checks'])
    return output


def render(data, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    lines = ['# Go2 fixed-expert cross-family matrix — package 2', '',
             '**Robot:** Go2. **Task:** `Unitree-Go2-Rough-G1Cmd` (recipe A).', '',
             f"**Diagonal reproduction is incomplete.** All protocol checks pass, but none of the 16 return means match within 1e-5; {data['diagonal_fall_matches']}/16 fall rates match. The largest absolute return delta is {max(abs(c['return_delta']) for c in data['diagonal_checks']):.3f}. The three fall-rate differences are each 2 percentage points. No practical return-equivalence tolerance was specified, so this report does not declare an approximate reproduction pass.", '',
             'Each array cell uses one frozen expert on every tile. Actions are deterministic, unclipped PPO means; the actor never reads terrain labels. The mixed protocol grid, reset events, seeds, joint scale and 1,000-step horizon are unchanged from package 1.', '',
             'Each row evaluation starts 200 first episodes, round-robin across the mixed grid: 50 per terrain family. Each matrix therefore contains 800 episodes. Four terrain rows give 3,200 episodes. Every cell below reads **mean task return / fall rate**. Rows name the fixed expert; columns name the start-tile family. The rightmost mean averages the four terrain families, including all 200 episodes. Fall rate counts `fell_over`; it does not include every termination.', '']
    for row, result in data['rows'].items():
        lines += [f'## Terrain row {row}', '',
                  '| Fixed expert | Stairs | Slopes | Rough | Waves | Row mean |',
                  '|---|---:|---:|---:|---:|---:|']
        for expert in FAMILIES:
            cells = [f"{result['return_mean'][expert][f]:.2f} / {result['fall_rate'][expert][f]:.0%}" for f in FAMILIES]
            mean = result['row_means'][expert]
            cells.append(f"{mean['return_mean']:.2f} / {mean['fall_rate']:.1%}")
            lines.append('| '+expert+' | '+' | '.join(cells)+' |')
        lines.append('')
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    returns = np.array([[[r['return_mean'][e][f] for f in FAMILIES] for e in FAMILIES] for r in data['rows'].values()])
    for j, (row, result) in enumerate(data['rows'].items()):
        for i, key in enumerate(('return_mean','fall_rate')):
            values = np.array([[result[key][e][f] for f in FAMILIES] for e in FAMILIES])
            im = axes[i,j].imshow(values, cmap='viridis' if i==0 else 'magma',
                                  vmin=float(returns.min()) if i==0 else 0,
                                  vmax=float(returns.max()) if i==0 else 1)
            axes[i,j].set(xticks=range(4), yticks=range(4), xticklabels=FAMILIES, yticklabels=FAMILIES,
                           title=f'Row {row}: '+('return' if i==0 else 'fall rate'))
            axes[i,j].tick_params(axis='x', rotation=45)
            for y in range(4):
                for x in range(4):
                    rgb = im.cmap(im.norm(values[y,x]))[:3]
                    luminance = sum(a*b for a,b in zip(rgb, (.2126,.7152,.0722)))
                    axes[i,j].text(x,y, f'{values[y,x]:.1f}' if i==0 else f'{values[y,x]:.0%}',
                                   ha='center',va='center',color='black' if luminance > .6 else 'white',fontsize=9)
            if j==0: axes[i,j].set_ylabel('Fixed expert')
            if i==1: axes[i,j].set_xlabel('Start-tile family')
        if j==3:
            fig.colorbar(axes[0,j].images[0], ax=list(axes[0]), label='Mean task return')
            fig.colorbar(axes[1,j].images[0], ax=list(axes[1]), label='Fall rate')
    fig.savefig(out/'cross-family.png',dpi=180)
    plt.close(fig)
    lines += ['![Return and fall-rate matrices]('+str(out/'cross-family.png')+')', '',
              '## Diagonal check against 10-01 routed experts', '',
              f"Reference: {data['reference']}. Each row fingerprint, protocol checkpoint hash, protocol digest, expert hashes, episode counts and row/column/family/sub-terrain stamps match exactly. Return reproduction uses an absolute tolerance of 1e-5; fall reproduction requires identical rates. These are numerical checks, not equivalence tests.", '',
              f"**Return means reproduced: {data['diagonal_return_matches']}/16. Fall rates reproduced: {data['diagonal_fall_matches']}/16.**", '',
              '| Row | Expert | Routed return | Fixed return | Δ return | Routed fall | Fixed fall | Δ fall (pp) |',
              '|---:|---|---:|---:|---:|---:|---:|---:|']
    for c in data['diagonal_checks']:
        lines.append(f"| {c['row']} | {c['expert']} | {c['routed_return']:.3f} | {c['fixed_return']:.3f} | {c['return_delta']:+.3f} | {c['routed_fall']:.0%} | {c['fixed_fall']:.0%} | {100*c['fall_delta']:+.1f} |")
    lines += ['', 'A fixed expert continues acting after a robot crosses into another family column; the historical oracle switches experts at that boundary. The package 1 routed rerun also differed from 10-01 returns under identical fingerprints. The numerical deltas above therefore remain part of the result; this report does not claim identical diagonal behavior or attribute every delta to one cause.', '',
              'At row 9, the slopes expert returns 34.50 on slopes; rough returns −0.07 and waves −12.07 on the same start family. On rough terrain, the rough expert returns 55.96 versus 34.85 for slopes. On wave terrain, waves returns 15.61 versus 14.63 for slopes. These are sample means, without a significance or equivalence claim. The row 9 wave diagonal has 0% falls but 66% terminations and mean episode length 373 steps; low fall rates alone do not imply successful episodes.', '',
              'W&B disabled to avoid generic oracle evaluation identity collisions. The JSON records and Slurm logs own this diagnostic. No commits, merges, pushes, or helper agents were used.', '']
    (out/'cross-family.json').write_text(json.dumps(data,indent=2)+'\n')
    (out/'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    render(build(args.source_dir,args.reference),args.output)
