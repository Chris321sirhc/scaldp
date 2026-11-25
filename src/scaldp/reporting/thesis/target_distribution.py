"""F18 target distribution: routed-expert actions over student-indistinguishable states.

Two stages, both reading frozen arrays only (no policy, simulator, teacher or training):

``analyse`` verifies the harvested pool against its remote-before-copy manifest, applies the
pre-registered neighbourhood rule and screens, and writes small derived files into the
archive. ``render`` reads only the archive and draws the panel (b) candidates.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

import numpy as np

from .state_matched import (BANDWIDTHS, FAMILIES, LEGS, PARTS, _joint_label, _screen_heatmap,
                            joint_law, joint_screen, kernel_density, replicate_screen, sha256)

K = 128
PER_TRAJECTORY = 8
ACTOR_DIM = 47
LOCALITY_SAMPLE = 2000
REFERENCE_SHAPES = {'actor': (1, 47), 'camera': (1, 1, 58, 87), 'teacher_scan': (1, 388),
                    'teacher_action': (1, 12), 'diffusion': (512, 12),
                    'gaussian_mu': (1, 12), 'gaussian_sigma': (12,), 'gaussian_action': (1, 12),
                    'gaussian_b': (12,), 'gaussian_c': (12,), 'diffusion_b': (12,), 'diffusion_c': (12,)}
POOL_FIELDS = ('actor', 'actor_input', 'camera', 'teacher_action', 'family', 'row', 'step', 'env_id')
HARVEST_FILES = ('inputs.json', 'receipt.json', 'pool.npz', 'references.npz')
EXPECTED_REFERENCES = [(r, t, f) for r in (0, 3, 6, 9) for t in (50, 150) for f in FAMILIES]
SPEC = 'eval/configs/f18-target-distribution/spec.json'
DEPTH_GROUPS = ('actor', 'camera')


def student_groups(receipt):
    """Observation groups the student network reads; receipts without the field are depth students."""
    return tuple((receipt or {}).get('student_input_groups', DEPTH_GROUPS))


def look_alike_camera(receipt, pool):
    """The camera block of the look-alike space, or None when the student reads no camera (blind)."""
    return pool['camera'] if 'camera' in student_groups(receipt) else None


# ------------------------------------------------------------------ verification

def manifest_path(harvest, name):
    """A manifest entry as a path inside the harvest root: relative, no '..', resolved inside the root."""
    relative = Path(name)
    if not name or relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'unexpected harvest path {name}')
    root = Path(harvest).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f'unexpected harvest path {name}')
    return path


def verify_harvest(harvest, archive, spec=SPEC):
    """Manifest first, then receipt, pins and array contracts. Refuses smoke and drift.

    The manifest must cover the four registered outputs; further entries (offline W&B files) must hash.
    """
    harvest = Path(harvest)
    names = []
    for line in (harvest / 'harvest.sha256').read_text().splitlines():
        expected, name = line.split(None, 1)
        name = name.strip().removeprefix('./')
        if sha256(manifest_path(harvest, name)) != expected:
            raise ValueError(f'harvest hash mismatch: {name}')
        names.append(name)
    if not set(HARVEST_FILES) <= set(names):
        raise ValueError('harvest manifest does not cover every output file')
    receipt = json.loads((harvest / 'receipt.json').read_text())
    if receipt['smoke'] or receipt['draws'] != 512 or receipt['purpose'] != 'probe':
        raise ValueError('only the admitted production probe may enter the analysis')
    if receipt['schema'] != 'f18-target-distribution/v1':
        raise ValueError('unexpected receipt schema')
    for name, key in (('pool.npz', 'pool_sha256'), ('references.npz', 'references_sha256')):
        if sha256(harvest / name) != receipt[key]:
            raise ValueError(f'{name} receipt mismatch')
    if sha256(Path(archive) / 'preregistration.md') != receipt['preregistration_sha256']:
        raise ValueError('pre-registration changed since collection')
    root = Path(archive).resolve().parents[2]
    spec_path = root / spec
    spec = json.loads(spec_path.read_text())
    if sha256(spec_path) != receipt['spec_sha256']:
        raise ValueError('collection spec changed')
    if sha256(spec_path.parent / spec['suite']['path']) != receipt['suite_sha256']:
        raise ValueError('collection suite changed')
    if receipt['checkpoint_sha256'] != {k: v['checkpoint']['sha256'] for k, v in spec['policies'].items()}:
        raise ValueError('student checkpoint pins differ')
    if receipt['families'] != list(FAMILIES) or receipt['rows'] != [0, 3, 6, 9]:
        raise ValueError('pool strata differ from the registration')
    if receipt['sample_steps'] != list(range(10, 991, 10)) or receipt['reference_steps'] != [50, 150]:
        raise ValueError('sampling steps differ from the registration')
    references = receipt['references']
    got = [(r['row'], r['step'], r['family']) for r in references]
    missing = [(m['row'], m['step'], m['family']) for m in receipt['missing']]
    if sorted(got + missing, key=EXPECTED_REFERENCES.index) != EXPECTED_REFERENCES or got != [
            s for s in EXPECTED_REFERENCES if s not in missing]:
        raise ValueError('references are not the registered strata in registered order')
    with np.load(harvest / 'references.npz', allow_pickle=False) as arrays:
        if len(arrays.files) != len(references) * len(REFERENCE_SHAPES):
            raise ValueError('unexpected reference fields')
        for i, record in enumerate(references):
            if record['index'] != i or record['diffusion_seed'] != 181600 + i or not record['wandb_run_id']:
                raise ValueError('reference ordering/seed/W&B identity mismatch')
            if record['joint_order'] != [f'{leg}_{part}_joint' for leg in LEGS for part in PARTS]:
                raise ValueError('joint identity mismatch')
            for key, shape in REFERENCE_SHAPES.items():
                a = arrays[f'obs{i}_{key}']
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError(f'invalid reference array {i}/{key}')
            for key in ('gaussian_sigma', 'gaussian_c', 'diffusion_c'):
                if np.any(arrays[f'obs{i}_{key}'] <= 0):
                    raise ValueError(f'nonpositive {key}')
    pool = load_pool(harvest, receipt['pool_states'])
    for record in references:
        p = record['pool_index']
        if (pool['row'][p], pool['step'][p], pool['env_id'][p], FAMILIES[pool['family'][p]]) != (
                record['row'], record['step'], record['env_id'], record['family']):
            raise ValueError('reference is not the pool state it names')
    return receipt, pool


def load_pool(harvest, size):
    with np.load(Path(harvest) / 'pool.npz', allow_pickle=False) as raw:
        if sorted(raw.files) != sorted(POOL_FIELDS):
            raise ValueError('unexpected pool fields')
        pool = {k: raw[k] for k in POOL_FIELDS}
    shapes = {'actor': (size, 47), 'actor_input': (size, 47), 'camera': (size, 1, 58, 87),
              'teacher_action': (size, 12)}
    for key, shape in shapes.items():
        if pool[key].shape != shape or not np.isfinite(pool[key]).all():
            raise ValueError(f'invalid pool array {key}')
    if pool['camera'].dtype != np.float16:
        raise ValueError('pool camera must be the registered float16 storage')
    for key in ('family', 'row', 'step', 'env_id'):
        if pool[key].shape != (size,):
            raise ValueError(f'invalid pool label {key}')
    if pool['family'].min() < 0 or pool['family'].max() >= len(FAMILIES):
        raise ValueError('pool family outside stairs/rough/waves')
    return pool


# ------------------------------------------------------------------ neighbourhoods

def features(actor_input, camera):
    """Block-mean squared distance as plain Euclidean: scale each block by 1/sqrt(dim).

    ``camera=None`` is the blind student's input: the actor block alone.
    """
    actor_input = np.asarray(actor_input, dtype=np.float64)
    if camera is None:
        return actor_input / np.sqrt(actor_input.shape[1])
    camera = np.asarray(camera, dtype=np.float64).reshape(len(camera), -1)
    return np.concatenate((actor_input / np.sqrt(actor_input.shape[1]),
                           camera / np.sqrt(camera.shape[1])), axis=1)


def _part(array, index):
    return None if array is None else array[index]


def squared_distances(queries, pool_actor_input, pool_camera, chunk=4096):
    """(len(queries), pool) squared registered distances, exact in float64 per chunk."""
    q = np.asarray(queries, dtype=np.float64)
    qq = (q * q).sum(1)[:, None]
    out = np.empty((len(q), len(pool_actor_input)))
    for start in range(0, len(pool_actor_input), chunk):
        x = features(pool_actor_input[start:start + chunk], _part(pool_camera, slice(start, start + chunk)))
        out[:, start:start + chunk] = np.maximum(qq + (x * x).sum(1)[None, :] - 2.0 * q @ x.T, 0.0)
    return out


def neighbourhood(d2, rows, env_ids, row, env_id, k=K, cap=PER_TRAJECTORY):
    """k nearest pool states outside the reference trajectory, <= cap per other trajectory.

    Ties break by pool index (stable lexicographic order on distance, then index).
    """
    order = np.lexsort((np.arange(len(d2)), d2))
    taken, counts = [], {}
    for i in order:
        trajectory = (int(rows[i]), int(env_ids[i]))
        if trajectory == (row, env_id) or counts.get(trajectory, 0) >= cap:
            continue
        counts[trajectory] = counts.get(trajectory, 0) + 1
        taken.append(int(i))
        if len(taken) == k:
            return np.array(taken)
    raise ValueError(f'fewer than {k} admissible neighbours')


def nearest_other_trajectory(d2, rows, env_ids, row, env_id):
    mask = (rows == row) & (env_ids == env_id)
    return float(np.min(np.where(mask, np.inf, d2)))


# ------------------------------------------------------------------ screens and shares

def target_screen(values):
    """F18 replicate screen unchanged on 128 targets; halves by neighbour-rank parity."""
    values = np.asarray(values, dtype=float)
    if values.shape != (K,) or not np.isfinite(values).all():
        raise ValueError(f'target screen requires exactly {K} finite values')
    replicates = []
    for bandwidth in BANDWIDTHS:
        for name, subset in (('full', values), ('even_rank', values[0::2]), ('odd_rank', values[1::2])):
            replicates.append({'bandwidth': bandwidth, 'subset': name, **replicate_screen(subset, bandwidth)})
    return {'pass': all(r['pass'] for r in replicates), 'replicates': replicates,
            'outside_box': int(np.sum(np.abs(values) > 1.0))}


def between_share(values, groups):
    """Between-group / total sum of squares; per column for 2-D input, also trace for 12-D."""
    values = np.asarray(values, dtype=float)
    centred = values - values.mean(0)
    total = (centred ** 2).sum(0)
    between = np.zeros_like(total)
    for g in np.unique(groups):
        part = values[groups == g]
        between += len(part) * (part.mean(0) - values.mean(0)) ** 2
    per = np.divide(between, total, out=np.zeros_like(total), where=total > 0)
    trace = float(between.sum() / total.sum()) if total.sum() > 0 else 0.0
    return per, trace


def analyse(harvest, archive, spec=SPEC):
    """Verify the harvest, copy its small files into ``archive/raw``, write derived files."""
    import shutil
    archive = Path(archive)
    receipt, pool = verify_harvest(harvest, archive, spec)
    (archive / 'raw').mkdir(exist_ok=True)
    for name in ('harvest.sha256', 'inputs.json', 'receipt.json', 'references.npz'):
        shutil.copyfile(Path(harvest) / name, archive / 'raw' / name)
    references = receipt['references']
    rows, envs = pool['row'].astype(int), pool['env_id'].astype(int)
    with np.load(Path(harvest) / 'references.npz', allow_pickle=False) as arrays:
        boxes = [(arrays[f'obs{r["index"]}_diffusion_b'], arrays[f'obs{r["index"]}_diffusion_c'])
                 for r in references]
        trudi = [(arrays[f'obs{r["index"]}_diffusion'] - b) / c for r, (b, c) in zip(references, boxes)]
    camera = look_alike_camera(receipt, pool)
    at = [r['pool_index'] for r in references]
    queries = features(pool['actor_input'][at], _part(camera, at))
    d2 = squared_distances(queries, pool['actor_input'], camera)
    sample = np.sort(np.random.default_rng(0).choice(len(rows), LOCALITY_SAMPLE, replace=False))
    floor = []
    for start in range(0, LOCALITY_SAMPLE, 250):
        part = sample[start:start + 250]
        sd2 = squared_distances(features(pool['actor_input'][part], _part(camera, part)),
                                pool['actor_input'], camera)
        floor.extend(nearest_other_trajectory(sd2[n], rows, envs, rows[i], envs[i]) for n, i in enumerate(part))
    floor = np.sqrt(np.array(floor))
    results, neighbour_index, neighbour_distance = [], [], []
    for n, record in enumerate(references):
        idx = neighbourhood(d2[n], rows, envs, record['row'], record['env_id'])
        dist = np.sqrt(d2[n][idx])
        b, c = boxes[n]
        target = (pool['teacher_action'][idx] - b) / c
        fam = pool['family'][idx].astype(int)
        own = FAMILIES.index(record['family'])
        per, trace = between_share(target, fam)
        joints = [{'joint': name, 'target': target_screen(target[:, j]),
                   'trudi': joint_screen(trudi[n][:, j]), 'between_expert_share': float(per[j])}
                  for j, name in enumerate(record['joint_order'])]
        trajectories = {(int(rows[i]), int(envs[i])) for i in idx}
        results.append({**record,
                        'target_pass': any(j['target']['pass'] for j in joints),
                        'trudi_pass': any(j['trudi']['pass'] for j in joints),
                        'between_expert_trace_share': trace,
                        'other_expert_fraction': float(np.mean(fam != own)),
                        'expert_counts': {f: int(np.sum(fam == i)) for i, f in enumerate(FAMILIES)},
                        'row_counts': {str(r): int(np.sum(rows[idx] == r)) for r in (0, 3, 6, 9)},
                        'distinct_trajectories': len(trajectories),
                        'distance_median': float(np.median(dist)), 'distance_max': float(dist.max()),
                        'distance_max_percentile_of_nearest_other_trajectory':
                            float(100.0 * np.mean(floor <= dist.max())),
                        'joints': joints})
        neighbour_index.append(idx)
        neighbour_distance.append(dist)
    passes_t = np.array([[j['target']['pass'] for j in r['joints']] for r in results], dtype=bool)
    passes_s = np.array([[j['trudi']['pass'] for j in r['joints']] for r in results], dtype=bool)
    index = np.array(neighbour_index).reshape(len(references), K)
    np.savez_compressed(archive / 'neighbourhoods.npz',
                        pool_index=index, distance=np.array(neighbour_distance).reshape(index.shape),
                        teacher_action=pool['teacher_action'][index],
                        family=pool['family'][index], row=pool['row'][index], step=pool['step'][index],
                        env_id=pool['env_id'][index], locality_sample=sample, nearest_other_trajectory=floor)
    blind = {} if student_groups(receipt) == DEPTH_GROUPS else {'student_input_groups': list(student_groups(receipt))}
    summary = {'schema': 'f18-target-screen/v1', **blind, 'pool_states': receipt['pool_states'],
               'pool_by_expert': {f: int(np.sum(pool['family'] == i)) for i, f in enumerate(FAMILIES)},
               'references': len(results), 'missing': receipt['missing'],
               'references_target_passing': int(passes_t.any(1).sum()),
               'references_trudi_passing': int(passes_s.any(1).sum()),
               'joint_targets': int(passes_t.size), 'joint_targets_passing': int(passes_t.sum()),
               'joint_trudi_passing': int(passes_s.sum()),
               'k': K, 'per_trajectory_cap': PER_TRAJECTORY, 'locality_sample': LOCALITY_SAMPLE,
               'nearest_other_trajectory_quantiles': {q: float(np.quantile(floor, float(q)))
                                                      for q in ('0.05', '0.5', '0.95')},
               'display_index': 0, 'display_joint': 0,
               'bandwidths': list(BANDWIDTHS), 'grid': [-1, 1, 401], 'prominence_fraction': 0.20,
               'separation': 0.30, 'side_mass': 0.10,
               'replicates_target': ['full', 'even_rank', 'odd_rank'],
               'replicates_trudi': ['full', 'first_half', 'second_half'],
               'teacher_smoothing': receipt['teacher_smoothing'],
               'interpretation': 'descriptive screen only; not a significance test or mechanism claim',
               'records': results}
    (archive / 'analysis.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (archive / 'target-screen.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['reference', 'row', 'step', 'family', 'env_id', 'joint', 'target_passes_all_six',
                    'trudi_passes_all_six', 'between_expert_share', 'target_outside_box'])
        for r in results:
            for j in r['joints']:
                w.writerow([r['index'], r['row'], r['step'], r['family'], r['env_id'], j['joint'],
                            int(j['target']['pass']), int(j['trudi']['pass']),
                            f"{j['between_expert_share']:.6f}", j['target']['outside_box']])
    return summary


# ------------------------------------------------------------------ render

# Identity fills only (no red/green). Waves is a light fill with a grey edge: BASE and REFERENCE
# are indistinguishable as translucent fills side by side.
EXPERT_STYLE_KEYS = {'stairs': ('AM', 'AM'), 'rough': ('REFERENCE', 'REFERENCE'), 'waves': ('LIGHT_FILL', 'BASE')}


def _target_values(neigh, i, j):
    return neigh['teacher_action'][i, :, j], neigh['family'][i]


def draw_target(ax, law, values, families, box, split, labels=None):
    """Panel (b) encoding: target histogram, TruDi KDE, Gaussian tanh law and action.

    ``labels`` overrides legend text by key (a family name, 'trudi', 'gaussian'); families
    with no target are left out of the stack and the legend."""
    labels = labels or {}
    from . import style
    bins = np.linspace(box[0], box[1], 31)
    # Both forms normalise by all 128 targets, so mass outside the action box stays visibly missing.
    width = np.diff(bins)
    if split:
        bottoms = np.zeros(len(width))
        for k, f in enumerate(FAMILIES):
            if not np.any(families == k):
                continue
            fill, edge = (getattr(style, key) for key in EXPERT_STYLE_KEYS[f])
            height = np.histogram(values[families == k], bins=bins)[0] / (len(values) * width)
            label = labels.get(f, f'routed {f} expert')
            ax.bar(bins[:-1], height, width=width, bottom=bottoms, align='edge', color=fill,
                   edgecolor=edge, linewidth=.5, alpha=.7, label=label)
            bottoms += height
    else:
        ax.bar(bins[:-1], np.histogram(values, bins=bins)[0] / (len(values) * width), width=width,
               align='edge', color=style.BASE, alpha=.45, label='routed-expert actions (target)')
    ax.plot(law['x'], law['trudi'], color=style.CLASS_COLOUR['trudi'], lw=1.6,
            label=labels.get('trudi', 'TruDi draws (KDE)'))
    ax.plot(law['x'], law['gaussian'], color=style.CLASS_COLOUR['gaussian'], ls=':', lw=1.6,
            label=labels.get('gaussian', 'Gaussian law (tanh)'))
    ax.axvline(law['deterministic'], color=style.CLASS_COLOUR['gaussian'], lw=1.1, label='Gaussian action')


def _box(arrays, i, j):
    b, c = float(arrays[f'obs{i}_diffusion_b'][j]), float(arrays[f'obs{i}_diffusion_c'][j])
    return b - c, b + c


def _limits(law, box, values):
    return min(law['lo'], box[0], float(values.min())), max(law['hi'], box[1], float(values.max()))


def verify_archive(archive):
    hashes = json.loads((archive / 'artifact-hashes.json').read_text())
    if hashes['schema'] != 'f18-target-artifact-hashes/v1':
        raise ValueError('unexpected artifact hash schema')
    for name, expected in hashes['inputs'].items():
        if sha256(archive / name) != expected:
            raise ValueError(f'archive hash mismatch: {name}')
    return json.loads((archive / 'analysis.json').read_text())


def render(archive, toy_path, footer='Seed-0 KD checkpoints; targets before smoothing'):
    from . import style
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    archive = Path(archive)
    summary = verify_archive(archive)
    records = summary['records']
    plt = style.mpl()
    outputs = {}
    display = records[0] if records else None
    registered = display is not None and (display['row'], display['step'], display['family']) == (0, 50, 'stairs')
    with np.load(archive / 'raw/references.npz', allow_pickle=False) as arrays, \
            np.load(archive / 'neighbourhoods.npz', allow_pickle=False) as neigh:
        neigh = {k: neigh[k] for k in neigh.files}
        toy = plt.imread(toy_path)
        for split, name in ((False, 'F18T-composite.png'), (True, 'F18T-composite-by-expert.png')):
            fig = plt.figure(figsize=(10.6, 3.45), facecolor=style.SURFACE)
            left = fig.add_axes([.005, .04, .61, .88]); left.imshow(toy); left.axis('off')
            ax = fig.add_axes([.69, .22, .29, .61])
            fig.text(.025, .95, 'hypothetically', color=style.INK, fontsize=10)
            fig.text(.69, .95, 'actually', color=style.INK, fontsize=10)
            if not registered:
                ax.axis('off')
                ax.text(.5, .5, 'registered display reference missing', ha='center', transform=ax.transAxes)
            else:
                law = joint_law(arrays, 0, 0)
                values, families = _target_values(neigh, 0, 0)
                box = _box(arrays, 0, 0)
                draw_target(ax, law, values, families, box, split)
                style.style_axes_eval(ax, 'FL hip action (manager units)', 'density')
                ax.set_xlim(*_limits(law, box, values)); ax.set_ylim(bottom=0)
                ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
                ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
                ax.legend(fontsize=6.2, loc='best', framealpha=.85)
                fig.text(.69, .87, f"{K} look-alike states; stairs r0 s50 env {display['env_id']}",
                         color=style.BASE, fontsize=7)
                fig.text(.69, .045, footer,
                         color=style.BASE, fontsize=7)
            style.finish(fig)
            fig.savefig(archive / name, dpi=300, facecolor=style.SURFACE, metadata={'Software': None})
            plt.close(fig)
            outputs[name] = sha256(archive / name)
        if registered:
            fig, axes = plt.subplots(4, 3, figsize=(9.6, 9.1), facecolor=style.SURFACE)
            for j, ax in enumerate(axes.flat):
                law = joint_law(arrays, 0, j)
                values, families = _target_values(neigh, 0, j)
                box = _box(arrays, 0, j)
                draw_target(ax, law, values, families, box, False)
                style.style_axes_eval(ax, None, '')
                ax.set_xlim(*_limits(law, box, values)); ax.set_ylim(bottom=0)
                ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(3))
                ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
                ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
                ax.tick_params(labelsize=6.5)
                flagged = display['joints'][j]['target']['pass']
                ax.set_title(_joint_label(display['joint_order'][j]) + ('  target passes screen' if flagged else ''),
                             fontsize=8, loc='left', color=style.INK, fontweight='bold' if flagged else 'normal')
            for ax in axes[-1]:
                ax.set_xlabel('action (manager units)', fontsize=7.5)
            for ax in axes[:, 0]:
                ax.set_ylabel('density', fontsize=7.5)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            n_pass = sum(j['target']['pass'] for j in display['joints'])
            fig.text(.01, .995, f"stairs / row 0 / step 50 / env {display['env_id']}: {K} look-alike states. "
                                f"{n_pass}/12 joint targets pass the screen", ha='left', va='top',
                     fontsize=8, color=style.BASE)
            fig.legend(handles, labels, loc='upper left', ncol=4, fontsize=7, bbox_to_anchor=(.005, .975))
            fig.tight_layout(rect=(0, 0, 1, .94), h_pad=1.1, w_pad=.8)
            style.finish(fig)
            fig.savefig(archive / 'F18T-all-joints.png', dpi=300, facecolor=style.SURFACE,
                        metadata={'Software': None})
            plt.close(fig)
            outputs['F18T-all-joints.png'] = sha256(archive / 'F18T-all-joints.png')
            law = joint_law(arrays, 0, 0)
            values, families = _target_values(neigh, 0, 0)
            with (archive / 'display-data.csv').open('w') as f:
                w = csv.writer(f, lineterminator='\n')
                w.writerow(['kind', 'action', 'value'])
                w.writerows(('target', float(v), FAMILIES[int(k)]) for v, k in zip(values, families))
                w.writerows(('gaussian_tanh_density', float(x), float(g)) for x, g in zip(law['x'], law['gaussian']))
                w.writerows(('trudi_kde_density', float(x), float(t)) for x, t in zip(law['x'], law['trudi']))
            outputs['display-data.csv'] = sha256(archive / 'display-data.csv')
    passes = np.array([[j['target']['pass'] for j in r['joints']] for r in records], dtype=bool)
    if len(records) == len(EXPECTED_REFERENCES):
        _screen_heatmap(plt, records, passes, records[0]['joint_order'], archive / 'F18T-screen-overview.png')
        outputs['F18T-screen-overview.png'] = sha256(archive / 'F18T-screen-overview.png')
    return outputs


# ------------------------------------------------------------------ single panels (slides 8a/8b)

# One layout for both panels so 8a -> 8b reads like for like: same size, axes box and legend slot.
SINGLE_FIGSIZE = (6.4, 3.45)
SINGLE_AXES = (.1, .2, .55, .63)


def verify_archived_raw(archive):
    """The archived raw files against the remote-before-copy manifest; the pool stays in the harvest."""
    archive = Path(archive)
    hashes = json.loads((archive / 'artifact-hashes.json').read_text())
    for line in (archive / 'raw/harvest.sha256').read_text().splitlines():
        expected, name = line.split(None, 1)
        name = name.strip().removeprefix('./')
        if name not in HARVEST_FILES:
            raise ValueError(f'unexpected harvest path {name}')
        if name == 'pool.npz':
            if hashes['pool']['sha256'] != expected:
                raise ValueError('pool hash differs between harvest manifest and artifact hashes')
        elif sha256(archive / 'raw' / name) != expected:
            raise ValueError(f'harvest hash mismatch: {name}')


def _single_panel(plt, style, draw, xlabel, header, footer):
    """One panel in the shared frame, drawn but not saved, so a caller can align y-limits first."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter
    fig = plt.figure(figsize=SINGLE_FIGSIZE, facecolor=style.SURFACE)
    ax = fig.add_axes(SINGLE_AXES)
    draw(ax)
    style.style_axes_eval(ax, xlabel, 'density')
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    # Same entry order in both panels: the policy curves first, then the data they are judged against.
    entries = sorted(zip(*ax.get_legend_handles_labels()), key=lambda e: not isinstance(e[0], Line2D))
    ax.legend(*zip(*entries), fontsize=7, loc='upper left', bbox_to_anchor=(1.03, 1), frameon=False)
    fig.text(SINGLE_AXES[0], .9, header, color=style.BASE, fontsize=7)
    fig.text(SINGLE_AXES[0], .02, footer, color=style.BASE, fontsize=7)
    return fig, ax


def _save_panel(plt, style, fig, path):
    style.finish(fig)
    fig.savefig(path, dpi=300, facecolor=style.SURFACE, metadata={'Software': None})
    plt.close(fig)
    return sha256(path)


def toy_law(toy_target, frame):
    """The seeded toy's laws on 8b's x grid, with 8b's KDE rule (0.10 in that joint's box units).

    The Gaussian is the toy's MSE fit with its residual sigma: a plain normal, the toy has no tanh."""
    x, db, dc = frame['x'], frame['db'], frame['dc']
    mean, sigma = toy_target['gaussian_mean'], toy_target['gaussian_sigma']
    return {'x': x, 'deterministic': mean,
            'gaussian': np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)),
            'trudi': kernel_density((toy_target['diffusion'] - db) / dc, (x - db) / dc, .10) / dc}


# The toy's hidden choice z plays the routed expert; two of the identity fills, nothing else of 8b's experts.
TOY_EXPERTS = {-1.0: 'stairs', 1.0: 'waves'}
TOY_LABELS = {'stairs': 'toy expert z = -1', 'waves': 'toy expert z = +1',
              'trudi': 'TruDi-form draws (KDE)', 'gaussian': 'Gaussian law'}


def render_single_panels(archive, out_dir, shared_ylim=False):
    """8b: the registered display reference's routed-expert target stacked by expert, with TruDi
    draws and the Gaussian law. 8a: the seeded toy drawn in 8b's exact frame (joint axis, range,
    bins, KDE rule, encoding, size), labelled illustrative. Only 8b's plotted numbers are written.

    ``shared_ylim`` gives both panels one density axis, 0 to the larger of the two autoscaled tops,
    and writes ``*-sharedy.png`` beside the free-axis panels; 8b's numbers are unchanged, so no CSV.
    Returns the output hashes, the toy generator and the shared top (None without ``shared_ylim``)."""
    from . import method_figures, style
    archive, out_dir = Path(archive), Path(out_dir)
    summary = verify_archive(archive)
    verify_archived_raw(archive)
    display = summary['records'][0]
    if (display['row'], display['step'], display['family']) != (0, 50, 'stairs'):
        raise ValueError('registered display reference missing')
    out_dir.mkdir(parents=True, exist_ok=True)
    plt = style.mpl()
    with np.load(archive / 'raw/references.npz', allow_pickle=False) as arrays, \
            np.load(archive / 'neighbourhoods.npz', allow_pickle=False) as neigh:
        law = joint_law(arrays, 0, 0)
        values, families = _target_values(neigh, 0, 0)
        box = _box(arrays, 0, 0)
    limits = _limits(law, box, values)
    xlabel = 'FL hip action (manager units)'

    toy_target = method_figures.toy_lookalike_target(k=K)
    toy = toy_law(toy_target, {'x': law['x'], 'db': (box[0] + box[1]) / 2, 'dc': (box[1] - box[0]) / 2})
    toy_families = np.array([FAMILIES.index(TOY_EXPERTS[m]) for m in toy_target['mode']])
    if np.any((toy_target['action'] < limits[0]) | (toy_target['action'] > limits[1])):
        raise ValueError("toy targets fall outside 8b's frame")

    def draw_8a(ax):
        draw_target(ax, toy, toy_target['action'], toy_families, box, split=True, labels=TOY_LABELS)
        ax.set_xlim(*limits)
        ax.text(1.03, .02, 'illustrative, not data', transform=ax.transAxes, ha='left', va='bottom',
                fontsize=9, color=style.INK, fontweight='bold')

    def draw_8b(ax):
        draw_target(ax, law, values, families, box, split=True)
        ax.set_xlim(*limits)

    seed = toy_target['generator']['toy']['seed']
    panels = {
        'F18-8a-toy': _single_panel(
            plt, style, draw_8a, xlabel,
            f'{K} toy look-alike states nearest s = 0; toy seed {seed}',
            'Seeded F18 toy in the 8b frame; no thesis data'),
        'F18-8b-target': _single_panel(
            plt, style, draw_8b, xlabel,
            f"{K} look-alike states; stairs r0 s50 env {display['env_id']}",
            'Seed-0 KD checkpoints; targets before smoothing'),
    }
    top = None
    if shared_ylim:
        top = max(ax.get_ylim()[1] for _, ax in panels.values())
        for _, ax in panels.values():
            ax.set_ylim(0, top)
    suffix = '-sharedy' if shared_ylim else ''
    outputs = {f'{stem}{suffix}.png': _save_panel(plt, style, fig, out_dir / f'{stem}{suffix}.png')
               for stem, (fig, _) in panels.items()}
    if shared_ylim:
        return outputs, toy_target['generator'], top
    with (out_dir / '8b-data.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['kind', 'action', 'value'])
        w.writerows(('target', float(v), FAMILIES[int(k)]) for v, k in zip(values, families))
        w.writerows(('gaussian_tanh_density', float(x), float(g)) for x, g in zip(law['x'], law['gaussian']))
        w.writerows(('trudi_kde_density', float(x), float(t)) for x, t in zip(law['x'], law['trudi']))
        w.writerow(('gaussian_action', law['deterministic'], ''))
    outputs['8b-data.csv'] = sha256(out_dir / '8b-data.csv')
    return outputs, toy_target['generator'], top
