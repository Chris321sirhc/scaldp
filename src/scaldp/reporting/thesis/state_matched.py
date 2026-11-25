"""Saved F18 paired-state evidence: fixed mode screen and comparison render.

Reads frozen arrays only; no policy, simulator, teacher loading or training.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

GRID = np.linspace(-1.0, 1.0, 401)
BANDWIDTHS = (0.10, 0.15)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kernel_density(values, grid, bandwidth):
    """Absolute bandwidth in normalized action units, not a covariance factor."""
    z = (np.asarray(grid)[:, None] - np.asarray(values)[None, :]) / bandwidth
    return np.exp(-0.5 * z * z).mean(axis=1) / (bandwidth * np.sqrt(2 * np.pi))


def replicate_screen(values, bandwidth):
    density = kernel_density(values, GRID, bandwidth)
    peaks, _ = find_peaks(density, prominence=0.20 * density.max())
    pairs = []
    for i, left in enumerate(peaks):
        for right in peaks[i + 1:]:
            if GRID[right] - GRID[left] < 0.30 - 1e-12:
                continue
            valley = left + int(np.argmin(density[left:right + 1]))
            split = GRID[valley]
            masses = [float(np.mean(values <= split)), float(np.mean(values > split))]
            if min(masses) >= 0.10:
                pairs.append({'peaks': [float(GRID[left]), float(GRID[right])],
                              'valley': float(split), 'side_mass': masses})
    return {'pass': bool(pairs), 'peaks': GRID[peaks].tolist(), 'qualifying_pairs': pairs}


def joint_screen(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (512,) or not np.isfinite(values).all():
        raise ValueError('production joint screen requires exactly 512 finite draws')
    if np.max(np.abs(values)) > 1.00001:
        raise ValueError('diffusion draws outside recorded action box')
    replicates = []
    for bandwidth in BANDWIDTHS:
        for name, subset in (('full', values), ('first_half', values[:256]),
                             ('second_half', values[256:])):
            replicates.append({'bandwidth': bandwidth, 'subset': name,
                               **replicate_screen(subset, bandwidth)})
    return {'pass': all(r['pass'] for r in replicates), 'replicates': replicates}


def verify_inputs(archive):
    raw = archive / 'raw'
    for line in (raw / 'harvest.sha256').read_text().splitlines():
        expected, name = line.split(None, 1)
        if name.strip() not in ('inputs.json', 'receipt.json', 'samples.npz'):
            raise ValueError('unexpected harvest path')
        if sha256(raw / name.strip()) != expected:
            raise ValueError(f'harvest hash mismatch: {name}')
    receipt = json.loads((raw / 'receipt.json').read_text())
    if receipt['smoke'] or receipt['draws'] != 512 or receipt['purpose'] != 'probe':
        raise ValueError('only the admitted production probe may enter the analysis')
    if sha256(raw / 'samples.npz') != receipt['samples_sha256']:
        raise ValueError('sample receipt mismatch')
    if sha256(archive / 'preregistration.md') != receipt['preregistration_sha256']:
        raise ValueError('pre-registration changed since collection')
    root = archive.resolve().parents[2]
    spec_path = root / 'eval/configs/f18-state-matched/spec.json'
    spec = json.loads(spec_path.read_text())
    if sha256(spec_path) != receipt['spec_sha256']:
        raise ValueError('collection spec changed')
    if sha256(spec_path.parent / spec['suite']['path']) != receipt['suite_sha256']:
        raise ValueError('collection suite changed')
    if receipt['checkpoint_sha256'] != {k: v['checkpoint']['sha256'] for k, v in spec['policies'].items()}:
        raise ValueError('student checkpoint pins differ')
    records = receipt['records']
    expected = [(r, t, f) for r in (0, 3, 6, 9) for t in (50, 150)
                for f in ('stairs', 'rough', 'waves')]
    if [(r['row'], r['step'], r['family']) for r in records] != expected or receipt['missing']:
        raise ValueError('this completed harvest must contain the 24 registered strata')
    shapes = {'actor': (1, 47), 'camera': (1, 1, 58, 87), 'teacher_scan': (1, 388),
              'teacher_action': (1, 12), 'diffusion': (512, 12),
              'gaussian_mu': (1, 12), 'gaussian_sigma': (12,),
              'gaussian_action': (1, 12), 'gaussian_b': (12,), 'gaussian_c': (12,),
              'diffusion_b': (12,), 'diffusion_c': (12,)}
    with np.load(raw / 'samples.npz', allow_pickle=False) as arrays:
        if len(arrays.files) != len(records) * len(shapes):
            raise ValueError('unexpected paired-array fields')
        for i, record in enumerate(records):
            if record['index'] != i or record['diffusion_seed'] != 181600 + i or not record['wandb_run_id']:
                raise ValueError('record ordering/seed/W&B identity mismatch')
            if len(record['joint_order']) != 12 or record['joint_order'][0] != 'FL_hip_joint':
                raise ValueError('joint identity mismatch')
            for key, shape in shapes.items():
                a = arrays[f'obs{i}_{key}']
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError(f'invalid paired array {i}/{key}')
            for key in ('gaussian_sigma', 'gaussian_c', 'diffusion_c'):
                if np.any(arrays[f'obs{i}_{key}'] <= 0):
                    raise ValueError(f'nonpositive {key}')
    return receipt


def analyse(archive):
    receipt = verify_inputs(archive)
    results = []
    with np.load(archive / 'raw/samples.npz', allow_pickle=False) as arrays:
        for record in receipt['records']:
            i = record['index']
            z = ((arrays[f'obs{i}_diffusion'] - arrays[f'obs{i}_diffusion_b'])
                 / arrays[f'obs{i}_diffusion_c'])
            joints = [{'joint': name, **joint_screen(z[:, j])}
                      for j, name in enumerate(record['joint_order'])]
            results.append({**record, 'pass': any(j['pass'] for j in joints), 'joints': joints})
    result = {'schema': 'f18-mode-screen/v1', 'observations': len(results),
              'observations_passing': sum(r['pass'] for r in results),
              'joint_conditionals': 12 * len(results),
              'joint_conditionals_passing': sum(j['pass'] for r in results for j in r['joints']),
              'missing': receipt['missing'], 'display_index': 0, 'display_joint': 0,
              'grid': [-1, 1, 401], 'bandwidths': list(BANDWIDTHS),
              'prominence_fraction': 0.20, 'separation': 0.30, 'side_mass': 0.10,
              'replicates': ['full', 'first_half', 'second_half'],
              'interpretation': 'descriptive screen only; not a significance test or mechanism claim',
              'records': results}
    (archive / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    with (archive / 'joint-screen.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['observation', 'row', 'step', 'family', 'env_id', 'joint', 'passes_all_six'])
        for r in results:
            for j in r['joints']:
                writer.writerow([r['index'], r['row'], r['step'], r['family'], r['env_id'], j['joint'], int(j['pass'])])
    return result


def joint_law(arrays, i, j):
    """One joint's laws at saved observation i, in common manager-action coordinates.

    The Gaussian curve is the exact tanh change of variables of the recorded latent
    law, not a Gaussian fitted after tanh. TruDi uses the registered 0.10 KDE
    bandwidth in normalized units, mapped back to manager units.
    """
    values = arrays[f'obs{i}_diffusion'][:, j]
    mu, sigma = float(arrays[f'obs{i}_gaussian_mu'][0, j]), float(arrays[f'obs{i}_gaussian_sigma'][j])
    b, c = float(arrays[f'obs{i}_gaussian_b'][j]), float(arrays[f'obs{i}_gaussian_c'][j])
    db, dc = float(arrays[f'obs{i}_diffusion_b'][j]), float(arrays[f'obs{i}_diffusion_c'][j])
    teacher = float(arrays[f'obs{i}_teacher_action'][0, j])
    deterministic = float(arrays[f'obs{i}_gaussian_action'][0, j])
    lo, hi = min(db-dc, b-c, teacher), max(db+dc, b+c, teacher)
    x = np.linspace(lo, hi, 1201)
    normal = (x-b)/c
    density = np.zeros_like(x)
    inside = np.abs(normal) < 1
    latent = np.arctanh(normal[inside])
    density[inside] = np.exp(-0.5*((latent-mu)/sigma)**2) / (
        sigma*np.sqrt(2*np.pi)*c*(1-normal[inside]**2))
    diffusion = kernel_density((values-db)/dc, (x-db)/dc, .10) / dc
    return {'x': x, 'gaussian': density, 'trudi': diffusion, 'lo': lo, 'hi': hi, 'mu': mu,
            'sigma': sigma, 'deterministic': deterministic, 'teacher': teacher}


def draw_law(ax, law):
    """Panel (b) encoding: Gaussian black dotted, TruDi blue, expert dashed reference."""
    from . import style
    ax.plot(law['x'], law['gaussian'], color=style.CLASS_COLOUR['gaussian'], ls=':', lw=1.6,
            label='Gaussian law (tanh)')
    ax.plot(law['x'], law['trudi'], color=style.CLASS_COLOUR['trudi'], lw=1.6,
            label='TruDi draws (KDE)')
    ax.axvline(law['deterministic'], color=style.CLASS_COLOUR['gaussian'], lw=1.1,
               label='Gaussian action')
    ax.axvline(law['teacher'], color=style.REFERENCE, ls='--', lw=1.3,
               label='Routed expert action')


def render(archive, toy_path):
    """Preserve the complete published toy export as the left panel, unchanged."""
    from . import style
    from matplotlib.ticker import FormatStrFormatter
    plt = style.mpl()
    toy = plt.imread(toy_path)
    receipt = json.loads((archive / 'raw/receipt.json').read_text())
    record = receipt['records'][0]
    if (record['row'], record['step'], record['family'], record['joint_order'][0]) != (0, 50, 'stairs', 'FL_hip_joint'):
        raise ValueError('registered display observation missing; refuse replacement')
    with np.load(archive / 'raw/samples.npz', allow_pickle=False) as a:
        law = joint_law(a, 0, 0)
    x, lo, hi = law['x'], law['lo'], law['hi']
    fig = plt.figure(figsize=(10.6, 3.45), facecolor=style.SURFACE)
    left = fig.add_axes([.005, .04, .61, .88]); left.imshow(toy); left.axis('off')
    ax = fig.add_axes([.69, .22, .29, .61])
    draw_law(ax, law)
    style.style_axes_eval(ax, 'FL hip action (manager units)', 'density')
    ax.set_xlim(lo, hi); ax.set_ylim(bottom=0)
    # Nordwand lacks U+2212: these numeric labels use an ASCII minus.
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.legend(fontsize=6.7, loc='upper left')
    fig.text(.025, .95, 'hypothetically', color=style.INK, fontsize=10)
    fig.text(.69, .95, 'actually', color=style.INK, fontsize=10)
    fig.text(.69, .87, f"stairs / row 0 / step 50 / env {record['env_id']}", color=style.BASE, fontsize=7)
    fig.text(.69, .045, 'One fixed state; seed-0 KD checkpoints', color=style.BASE, fontsize=7)
    fig.savefig(archive/'F18-state-matched.png', dpi=300, facecolor=style.SURFACE, metadata={'Software':None})
    fig.savefig(archive/'F18-state-matched.pdf', facecolor=style.SURFACE,
                metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    with (archive/'display-density.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['action','gaussian_tanh_density','trudi_kde_density'])
        w.writerows(zip(x,law['gaussian'],law['trudi']))
    return {'toy_path': str(toy_path), 'toy_sha256': sha256(toy_path), 'observation': record,
            'joint': 'FL_hip_joint', 'gaussian_latent_mu': law['mu'], 'gaussian_latent_sigma': law['sigma'],
            'gaussian_deterministic_action': law['deterministic'], 'routed_teacher_action': law['teacher'],
            'display_kde_bandwidth_normalized': .10}


LEGS = ('FL', 'FR', 'RL', 'RR')
PARTS = ('hip', 'thigh', 'calf')
FAMILIES = ('stairs', 'rough', 'waves')


def verify_archive(archive):
    """Every archived file against artifact-hashes.json, then the harvest and its receipt."""
    hashes = json.loads((archive / 'artifact-hashes.json').read_text())
    if hashes['schema'] != 'f18-artifact-hashes/v1':
        raise ValueError('unexpected artifact hash schema')
    for name, expected in hashes['files'].items():
        if sha256(archive / name) != expected:
            raise ValueError(f'archive hash mismatch: {name}')
    return verify_inputs(archive)


def screen_matrix(archive, receipt):
    """Re-run the registered screen in memory; it must reproduce joint-screen.csv exactly."""
    with np.load(archive / 'raw/samples.npz', allow_pickle=False) as arrays:
        passes = np.array([[joint_screen(((arrays[f'obs{r["index"]}_diffusion'] - arrays[f'obs{r["index"]}_diffusion_b'])
                                          / arrays[f'obs{r["index"]}_diffusion_c'])[:, j])['pass']
                            for j in range(12)] for r in receipt['records']])
    with (archive / 'joint-screen.csv').open() as f:
        rows = list(csv.DictReader(f))
    archived = np.array([int(r['passes_all_six']) for r in rows], dtype=bool).reshape(len(receipt['records']), 12)
    names = [r['joint'] for r in rows[:12]]
    if not np.array_equal(passes, archived) or names != receipt['records'][0]['joint_order']:
        raise ValueError('recomputed screen differs from archived joint-screen.csv')
    return passes


def _joint_label(name):
    leg, part, _ = name.split('_')
    return f'{leg} {part}'


def _law_grid(plt, arrays, panels, ncols, header, path):
    from . import style
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.05 * nrows + .9),
                             facecolor=style.SURFACE, squeeze=False)
    for ax, (i, j, title, flagged) in zip(axes.flat, panels):
        law = joint_law(arrays, i, j)
        draw_law(ax, law)
        style.style_axes_eval(ax, None, '')
        ax.set_xlim(law['lo'], law['hi']); ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(3))
        # Nordwand lacks U+2212: numeric labels use an ASCII minus.
        ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.tick_params(labelsize=6.5)
        ax.set_title(title, fontsize=8, loc='left', color=style.INK,
                     fontweight='bold' if flagged else 'normal')
        if flagged:
            for side in ('left', 'bottom'):
                ax.spines[side].set_linewidth(1.6)
    for ax in axes.flat[len(panels):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('action (manager units)', fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel('density', fontsize=7.5)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    height = fig.get_figheight()
    top = 1 - .72 / height
    fig.text(.01, 1 - .1 / height, header, ha='left', va='top', fontsize=8, color=style.BASE)
    fig.legend(handles, labels, loc='upper left', ncol=4, fontsize=7, bbox_to_anchor=(.005, 1 - .3 / height))
    fig.tight_layout(rect=(0, 0, 1, top), h_pad=1.1, w_pad=.8)
    style.finish(fig)
    fig.savefig(path, dpi=300, facecolor=style.SURFACE, metadata={'Software': None})
    plt.close(fig)


def render_all_joints(archive, out):
    """Candidates 1-3 of the all-joints overview, read only from the hashed archive."""
    from . import style
    receipt = verify_archive(archive)
    passes = screen_matrix(archive, receipt)
    records = receipt['records']
    order = records[0]['joint_order']
    if order != [f'{leg}_{part}_joint' for leg in LEGS for part in PARTS]:
        raise ValueError('joint order is not 4 legs x (hip, thigh, calf)')
    out.mkdir(parents=True, exist_ok=True)
    plt = style.mpl()
    display = records[0]
    with np.load(archive / 'raw/samples.npz', allow_pickle=False) as arrays:
        panels = [(0, j, _joint_label(name) + ('  passes screen' if passes[0, j] else ''), bool(passes[0, j]))
                  for j, name in enumerate(order)]
        _law_grid(plt, arrays, panels, 3,
                  f"{display['family']} / row {display['row']} / step {display['step']} / env {display['env_id']}"
                  f"  (displayed observation)   {int(passes[0].sum())}/12 joints pass the screen",
                  out / 'F18-all-joints-displayed.png')
        flagged = [(r['index'], j) for r in records for j in range(12) if passes[r['index'], j]]
        panels = [(i, j, f"obs {i} {records[i]['family']} r{records[i]['row']} s{records[i]['step']} / "
                         f"{_joint_label(order[j])}", False) for i, j in flagged]
        _law_grid(plt, arrays, panels, 4,
                  f'All {len(flagged)}/{passes.size} joint conditionals that pass the pre-registered screen',
                  out / 'F18-passing-joints.png')
    _screen_heatmap(plt, records, passes, order, out / 'F18-screen-overview.png')
    return {'observations': len(records), 'observations_passing': int(passes.any(axis=1).sum()),
            'joint_conditionals': int(passes.size), 'joint_conditionals_passing': int(passes.sum()),
            'displayed_observation_passing_joints': [order[j] for j in np.flatnonzero(passes[0])],
            'passing': [{'observation': i, 'joint': order[j]} for i, j in flagged]}


def _screen_heatmap(plt, records, passes, order, path):
    from . import style
    from matplotlib.colors import ListedColormap
    rows = sorted(records, key=lambda r: (FAMILIES.index(r['family']), r['row'], r['step']))
    matrix = np.array([passes[r['index']] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 7.4), facecolor=style.SURFACE)
    ax.imshow(matrix, cmap=ListedColormap([style.SURFACE, style.KD]), vmin=0, vmax=1,
              aspect='auto', interpolation='nearest')
    ax.set_xticks(np.arange(-.5, 12), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which='minor', color=style.GRID, alpha=1, linewidth=.5)
    ax.tick_params(which='minor', length=0)
    for x in (2.5, 5.5, 8.5):
        ax.axvline(x, color=style.INK, lw=1.2)
    for y in (7.5, 15.5):
        ax.axhline(y, color=style.INK, lw=1.2)
    ax.set_xticks(range(12), [p for _ in LEGS for p in PARTS], rotation=90, fontsize=7)
    ax.set_yticks(range(len(rows)), [f"row {r['row']} step {r['step']}" + ('  *' if r['index'] == 0 else '')
                                     for r in rows], fontsize=6.8)
    ax.xaxis.tick_top()
    for k, leg in enumerate(LEGS):
        ax.text(3 * k + 1, -2.6, leg, ha='center', fontsize=8.5, color=style.INK)
    from matplotlib.transforms import blended_transform_factory
    beside = blended_transform_factory(ax.transAxes, ax.transData)
    for k, family in enumerate(FAMILIES):
        ax.text(-.36, 8 * k + 3.5, family, transform=beside, ha='center', va='center', rotation=90,
                fontsize=8.5, color=style.INK)
    for y, r in enumerate(rows):
        ax.text(12.0, y, f"{int(passes[r['index']].sum())}", va='center', fontsize=7, color=style.BASE)
    ax.text(12.0, -1.1, 'n', fontsize=7, color=style.BASE)
    for side in ('left', 'bottom', 'top', 'right'):
        ax.spines[side].set_visible(False)
    fig.text(.03, .045, f'blue: joint passes all six checks ({int(passes.sum())}/{passes.size}); white: fails.',
             fontsize=6.6, color=style.BASE)
    fig.text(.03, .022, '* displayed observation.  n: passing joints per observation.',
             fontsize=6.6, color=style.BASE)
    fig.subplots_adjust(left=.30, right=.92, top=.86, bottom=.08)
    style.finish(fig)
    fig.savefig(path, dpi=300, facecolor=style.SURFACE, metadata={'Software': None})
    plt.close(fig)
