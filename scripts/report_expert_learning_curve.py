#!/usr/bin/env python
"""CT package 3: own-family checkpoint curves with the canonical spawn exclusion."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from brief.extract import record_cell, pooled_cell

FAMILIES=('stairs','slopes','rough','waves')
ROWS=(0,3,6,9)
PREFIX='routed_stratified_v2/'


def equal_row_mean(cells, field):
    values=[cells[str(row)][field] for row in ROWS]
    return statistics.fmean(values) if all(v is not None and math.isfinite(v) for v in values) else None


def threshold_hits(points, row='mean'):
    final=next(p for p in points if p['iteration']==9999)['own_family'][row]['return_excl_spawn']
    out={'final_return_excl_spawn':final,'within':{},'at_least_final_minus':{}}
    for tolerance in (1,2):
        candidates=[p for p in points if final is not None and p['own_family'][row]['return_excl_spawn'] is not None]
        within=next((p for p in candidates if abs(p['own_family'][row]['return_excl_spawn']-final)<=tolerance),None)
        floor=next((p for p in candidates if p['own_family'][row]['return_excl_spawn']>=final-tolerance),None)
        def stamp(point):
            return None if point is None else {k:point[k] for k in ('iteration','transitions')}
        out['within'][str(tolerance)]=stamp(within)
        out['at_least_final_minus'][str(tolerance)]=stamp(floor)
    return out


def build(source, manifest, reference):
    result={'robot':'Go2','task_id':'Unitree-Go2-Rough-G1Cmd','spawn_steps':manifest['spawn_steps'],
            'min_commanded_path':manifest['min_commanded_path'],'requested_iterations':manifest['requested_iterations'],
            'missing_iterations':manifest['missing_iterations'],'missing_policy':manifest['missing_policy'],
            'transition_convention':manifest['transition_convention'],
            'row_mean_definition':'arithmetic mean of row 0/3/6/9 metrics; null if any row is unavailable',
            'pooled_definition':'canonical pooled_cell retained-episode weighting, kept separately',
            'threshold_definition':'first evaluated checkpoint with absolute return gap <= tolerance from model_9999; not sustained convergence',
            'reference_checkpoint_sha256':reference['protocol_checkpoint_sha256'],'experts':{}}
    entries={f:[c for cell in manifest['cells'] if cell['family']==f for c in cell['checkpoints']] for f in FAMILIES}
    for family in FAMILIES:
        points=[]
        for checkpoint in entries[family]:
            it=checkpoint['iteration']
            path=source/f'{family}-it{it}.json'
            record=json.loads(path.read_text())
            assert record['task_id']==result['task_id'] and record['fixed_expert']==family
            assert record['fixed_expert_iteration']==it and record['fixed_expert_transitions']==(it+1)*98304
            assert record['fixed_expert_checkpoint_sha256']==checkpoint['sha256']
            assert record['protocol_checkpoint_sha256']==reference['protocol_checkpoint_sha256']
            assert record['protocol_digest']==reference['protocol_digest']
            if it==9999: assert checkpoint['sha256']==reference['expert_sha256'][family]
            off_family={}
            for row in ROWS:
                stem=f'{PREFIX}row_{row}/'
                assert record[stem+'condition_fingerprint']==reference[stem+'condition_fingerprint']
                detail=record[stem+'episodes_detail']
                for k in ('family','terrain_row','terrain_column','sub_terrain'):
                    assert detail[k]==reference[stem+'episodes_detail'][k]
                assert len(detail['return'])==200 and record[stem+'fixed_expert_actor']['nonfinite_steps']==0
                cells={}
                for terrain in FAMILIES:
                    cell=record_cell(record,row,terrain,manifest['spawn_steps'],manifest['min_commanded_path'])
                    assert cell['episodes']==50
                    picked=[i for i,f in enumerate(detail['family']) if f==terrain]
                    kept=[i for i in picked if detail['length'][i]>manifest['spawn_steps']]
                    assert cell['spawn_terminated']==len(picked)-len(kept)
                    assert math.isclose(statistics.fmean(detail['return'][i] for i in picked),cell['return_mean'],abs_tol=1e-5)
                    assert statistics.fmean(detail['fell'][i] for i in picked)==cell['fall_rate']
                    if kept:
                        assert cell['return_excl_spawn']==statistics.fmean(detail['return'][i] for i in kept)
                        assert cell['fall_rate_excl_spawn']==statistics.fmean(detail['fell'][i] for i in kept)
                    else: assert cell['return_excl_spawn'] is None and cell['fall_rate_excl_spawn'] is None
                    cells[terrain]=cell
                off_family[str(row)]=cells
            own={str(row):off_family[str(row)][family] for row in ROWS}
            fields=('return_mean','return_excl_spawn','fall_rate','fall_rate_excl_spawn')
            own['mean']={field:equal_row_mean(own,field) for field in fields}
            own['mean']['episodes']=sum(own[str(row)]['episodes'] for row in ROWS)
            own['mean']['spawn_terminated']=sum(own[str(row)]['spawn_terminated'] for row in ROWS)
            points.append({'iteration':it,'transitions':checkpoint['transitions'],'checkpoint':checkpoint,
                           'record_path':str(path),'record_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                           'own_family':own,'all_family_columns':off_family,
                           'own_family_pooled':pooled_cell([record],list(ROWS),family,manifest['spawn_steps'],manifest['min_commanded_path'])})
        points.sort(key=lambda p:p['iteration'])
        result['experts'][family]={'points':points,'thresholds':{str(row):threshold_hits(points,str(row)) for row in ROWS},
                                   'row_mean_thresholds':threshold_hits(points)}
    result['evaluations']=sum(len(v['points']) for v in result['experts'].values())
    result['episodes']=result['evaluations']*800
    return result


def display(value,percent=False):
    if value is None:return '—'
    return f'{value:.1%}' if percent else f'{value:.2f}'


def render(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    lines=['# Brief CT — how much training the Go2 experts needed','',
           '**Robot:** Go2. **Task:** `Unitree-Go2-Rough-G1Cmd` (recipe A).','',
           f"{data['evaluations']} checkpoint evaluations cover {data['episodes']:,} first episodes. Iteration 750 does not exist (checkpoints every 100 iterations; the orchestrator's spec erred); the lane's recommended default, leave the gap, was applied. No adjacent checkpoint replaces it. The final checkpoint of each run matches its ratified expert SHA-256.",'',
           '**Primary:** own-family return and fall rate after excluding episodes with length ≤2 steps, exactly as `scripts/brief/extract.py record_cell` and the 10-02/10-03 reports do. Full return and fall rate remain alongside. Each checkpoint evaluates 200 mixed-grid episodes per row (50 own-family) at rows 0/3/6/9. A row mean gives these four difficulties equal weight; it is unavailable if any primary row value is undefined. The canonical pooled retained-episode mean is also in the JSON.','',
           '**Transitions:** `(zero-based checkpoint iteration + 1) × 98,304`, from 24 rollout steps × 4,096 environments. Thus model_100 represents 9,928,704 transitions and model_9999 represents 983,040,000. This is the producer’s training clock, not evaluation transitions.','',
           '## First evaluated checkpoint within final return','',
           '“Within” means absolute distance ≤1 or ≤2 from the same sweep’s final own-family spawn-excluded return. The headline uses the mean over four terrain rows. A first hit does not imply that later checkpoints stay inside the band; the curve is sampled, one seed per expert, and 750 is absent. The JSON separately records the first checkpoint at or above final minus 1/2, including early overshoots.','',
           '| Expert | Final mean return (spawn-excluded / full) | Within 1: iteration / transitions | Within 2: iteration / transitions |',
           '|---|---:|---:|---:|']
    def hit(h): return 'unavailable' if h is None else f"{h['iteration']} / {h['transitions']:,}"
    for f,expert in data['experts'].items():
        final=expert['points'][-1]['own_family']['mean']
        thresholds=expert['row_mean_thresholds']['within']
        lines.append(f"| {f} | {display(final['return_excl_spawn'])} / {display(final['return_mean'])} | {hit(thresholds['1'])} | {hit(thresholds['2'])} |")
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    colors=['#136f9b','#d17b0f','#59803c','#8b4c9b']
    for ax,(family,expert) in zip(axes.flat,data['experts'].items()):
        points=expert['points']; x=[p['transitions']/1e6 for p in points]
        for color,row in zip(colors,ROWS):
            ax.plot(x,[p['own_family'][str(row)]['return_excl_spawn'] for p in points],color=color,marker='o',markersize=3,label=f'row {row}')
            ax.plot(x,[p['own_family'][str(row)]['return_mean'] for p in points],color=color,linestyle=':',alpha=.5)
        ax.plot(x,[p['own_family']['mean']['return_excl_spawn'] for p in points],color='#111111',linewidth=2.4,label='row mean')
        ax.plot(x,[p['own_family']['mean']['return_mean'] for p in points],color='#111111',linestyle=':',alpha=.6)
        ax.set(title=f'{family} expert · own terrain',xlabel='Training transitions (millions)',ylabel='Mean task return')
        ax.grid(alpha=.15)
        if family=='stairs':ax.legend(fontsize=8,ncol=3)
    fig.suptitle('Go2 expert learning curves · solid: spawn-excluded, dotted: full',fontsize=13)
    fig.savefig(out/'learning-curves.png',dpi=180);plt.close(fig)
    lines+=['','![Own-family return curves]('+str(out/'learning-curves.png')+')','',
            '## Thresholds by terrain row','',
            '| Expert | Terrain row | Final spawn-excluded return | Within 1: iteration / transitions | Within 2: iteration / transitions |',
            '|---|---:|---:|---:|---:|']
    for f,expert in data['experts'].items():
        for row,t in expert['thresholds'].items():
            lines.append(f"| {f} | {row} | {display(t['final_return_excl_spawn'])} | {hit(t['within']['1'])} | {hit(t['within']['2'])} |")
    lines+=['','## Own-family return and fall rate at every checkpoint','',
            'Each cell reads **spawn-excluded return / full return; spawn-excluded fall / full fall**. `—` means no retained episodes, never zero. The JSON keeps retained counts, spawn terminations, every off-family column, per-row thresholds and the source hashes.','']
    for f,expert in data['experts'].items():
        lines += [f'### {f}','', '| Iteration | Transitions | Row 0 | Row 3 | Row 6 | Row 9 | Row mean |',
                  '|---:|---:|---:|---:|---:|---:|---:|']
        for p in expert['points']:
            cells=[]
            for row in ('0','3','6','9','mean'):
                c=p['own_family'][row]
                cells.append(f"{display(c['return_excl_spawn'])} / {display(c['return_mean'])}; {display(c['fall_rate_excl_spawn'],True)} / {display(c['fall_rate'],True)}")
            lines.append(f"| {p['iteration']} | {p['transitions']:,} | "+' | '.join(cells)+' |')
        lines.append('')
    lines+=['SHA pins and internal checkpoint iterations are checked before use. Protocol SHA-256: `'+data['reference_checkpoint_sha256']+'`. Rows use identical condition fingerprints and episode tile assignments across checkpoints. W&B is disabled to avoid generic oracle evaluation identity collisions. The raw records retain episode-level results.','',
            'This measures when the sampled checkpoints approached their own final return. It does not identify a minimum sufficient training budget, prove convergence, or average over independent expert seeds.','']
    (out/'learning-curves.json').write_text(json.dumps(data,indent=2)+'\n')
    (out/'report.md').write_text('\n'.join(lines))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    render(build(args.source_dir,json.loads(args.manifest.read_text()),json.loads(args.reference.read_text())),args.output)
