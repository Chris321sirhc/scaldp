"""F18 selected two-peaked target cases: the pre-registered whole-pool search (rule F18M-1).

Reads frozen arrays only (no policy, simulator, teacher or training). Stages:

``search``      verify a harvested pool, build every pool state's look-alike set under PR #115's rule,
                screen every joint target with PR #115's ``target_screen``, rank passing sets by the
                between-expert share, select N diverse cases and write the probe inputs.
``attach``      verify a probe harvest (TruDi draws and Gaussian law at the selected cases) and record
                peak alignment and the storage check.
``render``      draw the selected cases in the panel (b) encoding from the archive alone.

Any harvest with ``harvest.sha256``, ``pool.npz`` (PR #115 pool fields) and ``references.npz`` (the
TruDi action box) runs through ``search`` unchanged; only the harvest path differs.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

from .state_matched import FAMILIES, _joint_label, joint_law, joint_screen, replicate_screen, sha256
from .target_distribution import (DEPTH_GROUPS, K, PER_TRAJECTORY, between_share, draw_target, features,
                                  load_pool, look_alike_camera, manifest_path, student_groups, target_screen, _box, _limits)

RULE = 'F18M-1'
N = 6
PREFIX = 1024
ALIGN_TOLERANCE = 0.15
PROBE_SEED = 186100
CHECK_SEED = 181600
SCREEN_BANDWIDTH = 0.10
PROBE_KEYS = ('diffusion', 'gaussian_mu', 'gaussian_sigma', 'gaussian_action', 'gaussian_b', 'gaussian_c',
              'diffusion_b', 'diffusion_c', 'teacher_action')


# ------------------------------------------------------------------ inputs

def verify_pool_harvest(harvest):
    """Every manifest line must hash (nested relative paths allowed); pool and references must be
    covered; no smoke receipts."""
    harvest = Path(harvest)
    names = []
    for line in (harvest / 'harvest.sha256').read_text().splitlines():
        expected, name = line.split(None, 1)
        name = name.strip().removeprefix('./')
        if sha256(manifest_path(harvest, name)) != expected:
            raise ValueError(f'harvest hash mismatch: {name}')
        names.append(name)
    for required in ('pool.npz', 'references.npz'):
        if required not in names:
            raise ValueError(f'harvest manifest does not cover {required}')
    receipt = None
    if (harvest / 'receipt.json').is_file():
        if 'receipt.json' not in names:
            raise ValueError('harvest manifest does not cover receipt.json')
        receipt = json.loads((harvest / 'receipt.json').read_text())
        if receipt.get('smoke'):
            raise ValueError('a smoke harvest never enters the search')
        if 'pool_sha256' in receipt and sha256(harvest / 'pool.npz') != receipt['pool_sha256']:
            raise ValueError('pool.npz receipt mismatch')
    return receipt


def action_box(harvest):
    """The TruDi box (b, c), required identical at every saved reference."""
    with np.load(Path(harvest) / 'references.npz', allow_pickle=False) as arrays:
        keys = sorted(k for k in arrays.files if k.endswith('_diffusion_b'))
        if not keys:
            raise ValueError('references.npz holds no TruDi action box')
        b = arrays[keys[0]].astype(np.float64)
        c = arrays[keys[0].replace('_diffusion_b', '_diffusion_c')].astype(np.float64)
        for key in keys:
            if not (np.array_equal(arrays[key], b.astype(arrays[key].dtype))
                    and np.array_equal(arrays[key.replace('_diffusion_b', '_diffusion_c')],
                                       c.astype(arrays[key].dtype))):
                raise ValueError('TruDi action box differs between references')
    if b.shape != (12,) or np.any(c <= 0):
        raise ValueError('invalid TruDi action box')
    return b, c


def trajectories(rows, env_ids):
    """Dense trajectory id per state: one id per (row, env id)."""
    keys = np.asarray(rows, np.int64) * (int(np.max(env_ids)) + 1) + np.asarray(env_ids, np.int64)
    return np.unique(keys, return_inverse=True)[1]


# ------------------------------------------------------------------ look-alike sets

def admit(order, traj, own, k=K, cap=PER_TRAJECTORY):
    """PR #115's walk over an ordered candidate list: skip own trajectory, <= cap per other one.

    Returns the first k admitted positions of ``order`` or None if fewer than k are admitted.
    """
    t = traj[order]
    keep = t != own
    order, t = order[keep], t[keep]
    sort = np.argsort(t, kind='stable')
    st = t[sort]
    starts = np.r_[0, np.flatnonzero(np.diff(st)) + 1]
    rank = np.empty(len(t), np.int64)
    rank[sort] = np.arange(len(t)) - np.repeat(starts, np.diff(np.r_[starts, len(t)]))
    admitted = order[rank < cap]
    return admitted[:k] if len(admitted) >= k else None


def look_alike_rows(d2, traj, own, k=K, cap=PER_TRAJECTORY, prefix=PREFIX):
    """One query row: exact PR #115 neighbourhood via the tie-inclusive prefix, full fallback."""
    n = len(d2)
    if prefix < n:
        threshold = np.partition(d2, prefix - 1)[prefix - 1]
        candidates = np.flatnonzero(d2 <= threshold)
        order = candidates[np.lexsort((candidates, d2[candidates]))]
        taken = admit(order, traj, own, k, cap)
        if taken is not None:
            return taken
    order = np.lexsort((np.arange(n), d2))
    taken = admit(order, traj, own, k, cap)
    if taken is None:
        raise ValueError(f'fewer than {k} admissible neighbours')
    return taken


def fast_target_pass(values):
    """``target_screen(values)['pass']``, short-circuiting on the full-set 0.10 replicate."""
    if not replicate_screen(np.asarray(values, dtype=float), SCREEN_BANDWIDTH)['pass']:
        return False
    return target_screen(values)['pass']


def screen_pool(x, rows, env_ids, family, targets, k=K, cap=PER_TRAJECTORY, chunk=256, log=None, screen=True):
    """All look-alike sets, screens and shares for a feature matrix ``x`` (Euclidean distance).

    ``targets`` are the normalised routed-expert actions (states, joints). ``screen=False`` builds the
    look-alike sets only.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    n, joints = targets.shape
    traj = trajectories(rows, env_ids)
    xx = (x * x).sum(1)
    out = {'index': np.empty((n, k), np.int32), 'distance': np.empty((n, k), np.float64),
           'nearest_other': np.empty(n, np.float64), 'passes': np.zeros((n, joints), bool),
           'share': np.zeros((n, joints), np.float64), 'trace_share': np.zeros(n, np.float64),
           'expert_counts': np.zeros((n, len(FAMILIES)), np.int16),
           'distinct_trajectories': np.zeros(n, np.int16), 'screened': np.zeros(n, bool)}
    for start in range(0, n, chunk):
        q = x[start:start + chunk]
        d2 = np.maximum(xx[start:start + chunk, None] + xx[None, :] - 2.0 * q @ x.T, 0.0)
        own = traj[start:start + chunk]
        out['nearest_other'][start:start + chunk] = np.sqrt(
            np.where(traj[None, :] == own[:, None], np.inf, d2).min(1))
        for r in range(len(q)):
            i = start + r
            try:
                idx = look_alike_rows(d2[r], traj, own[r], k, cap)
            except ValueError:
                out['index'][i] = -1
                out['distance'][i] = np.nan
                continue
            out['screened'][i] = True
            out['index'][i] = idx
            out['distance'][i] = np.sqrt(d2[r, idx])
            if not screen:
                continue
            values, fam = targets[idx], family[idx].astype(int)
            out['passes'][i] = [fast_target_pass(values[:, j]) for j in range(joints)]
            out['share'][i], out['trace_share'][i] = between_share(values, fam)
            out['expert_counts'][i] = np.bincount(fam, minlength=len(FAMILIES))
            out['distinct_trajectories'][i] = len(np.unique(traj[idx]))
        if log:
            log(min(start + chunk, n), n)
    return out


# ------------------------------------------------------------------ ranking and selection

def scores(passes, share):
    """Case score = max share over passing joints (-inf if none); shown joint = its argmax (lowest index)."""
    masked = np.where(passes, share, -np.inf)
    joint = np.argmax(masked, axis=1)
    return masked[np.arange(len(masked)), joint], joint


def select_cases(score, index, rows, env_ids, n=N):
    """Greedy in descending score (ties: lower pool index); diversity rule of F18M-1."""
    traj = trajectories(rows, env_ids)
    passing = np.flatnonzero(np.isfinite(score))
    order = passing[np.lexsort((passing, -score[passing]))]
    chosen = []
    for i in order:
        if any(traj[i] == traj[s] or i in index[s] or s in index[i] for s in chosen):
            continue
        chosen.append(int(i))
        if len(chosen) == n:
            break
    return chosen


def side_composition(values, family):
    """Peaks of the full-set 0.10 replicate and, for its qualifying pair with the largest smaller side
    mass, the routed-expert counts on each side of the valley."""
    result = replicate_screen(np.asarray(values, float), SCREEN_BANDWIDTH)
    out = {'peaks': result['peaks'], 'pair': None}
    if result['qualifying_pairs']:
        pair = max(result['qualifying_pairs'], key=lambda p: min(p['side_mass']))
        left = values <= pair['valley']
        out['pair'] = {**pair,
                       'left': {f: int(np.sum(left & (family == k))) for k, f in enumerate(FAMILIES)},
                       'right': {f: int(np.sum(~left & (family == k))) for k, f in enumerate(FAMILIES)}}
    return out


def peak_alignment(target_values, trudi_values, gaussian_value, tolerance=ALIGN_TOLERANCE):
    """F18M-1 alignment on one joint, all values in normalised TruDi-box units."""
    target_peaks = replicate_screen(np.asarray(target_values, float), SCREEN_BANDWIDTH)['peaks']
    trudi_peaks = replicate_screen(np.asarray(trudi_values, float), SCREEN_BANDWIDTH)['peaks']
    trudi_pass = joint_screen(trudi_values)['pass']
    matched = [any(abs(t - s) <= tolerance for s in trudi_peaks) for t in target_peaks]
    if matched and all(matched) and trudi_pass:
        label = 'aligned'
    elif any(matched):
        label = 'partial'
    else:
        label = 'not aligned'
    nearest = min(abs(gaussian_value - t) for t in target_peaks)
    return {'alignment': label, 'target_peaks': target_peaks, 'trudi_peaks': trudi_peaks,
            'matched': matched, 'trudi_screen_pass': bool(trudi_pass),
            'gaussian_action': float(gaussian_value), 'gaussian_to_nearest_target_peak': float(nearest),
            'gaussian_at_a_target_peak': bool(nearest <= tolerance)}


# ------------------------------------------------------------------ stage 1: search

def _strata(passes, screened, labels, names):
    return {str(name): {'passing': int(passes[screened & (labels == v)].any(1).sum()),
                        'screened': int((screened & (labels == v)).sum())} for v, name in names}


def search(harvest, out, reference_archive=None, log=None, space=None, probe_seed=PROBE_SEED):
    """Run rule F18M-1 on a verified harvest; write search.json, candidates.npz, cases.npz, probe-inputs.npz.

    ``space(pool)`` returns ``(x, meta)``: another distance space (Euclidean on ``x``); default is the
    student network input recorded in the receipt (PR #115's actor ⊕ camera, or the blind actor alone).
    """
    harvest, out = Path(harvest), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    receipt = verify_pool_harvest(harvest)
    with np.load(harvest / 'pool.npz', allow_pickle=False) as raw:
        size = len(raw['row'])
    pool = load_pool(harvest, size)
    b, c = action_box(harvest)
    targets = (pool['teacher_action'].astype(np.float64) - b) / c
    rows, envs = pool['row'].astype(int), pool['env_id'].astype(int)
    if space:
        x, space_meta = space(pool)
    else:
        x = features(pool['actor_input'], look_alike_camera(receipt, pool))
        space_meta = {'space': 'input' if student_groups(receipt) == DEPTH_GROUPS else 'blind-input'}
    result = screen_pool(x, rows, envs, pool['family'], targets, log=log)
    del x
    score, joint = scores(result['passes'], result['share'])
    chosen = select_cases(score, result['index'], rows, envs)
    gate = reproduce(result, receipt, reference_archive) if reference_archive else None
    screened = result['screened']
    passes = result['passes'] & screened[:, None]
    floor = result['nearest_other'][screened]
    joint_names = (receipt['references'][0]['joint_order'] if receipt and receipt.get('references')
                   else None)
    cases = []
    for k, i in enumerate(chosen):
        idx = result['index'][i]
        j = int(joint[i])
        fam = pool['family'][idx].astype(int)
        cases.append({'case': k, 'pool_index': i, 'row': int(rows[i]), 'step': int(pool['step'][i]),
                      'env_id': int(envs[i]), 'family': FAMILIES[int(pool['family'][i])],
                      'joint_index': j, 'joint': joint_names[j] if joint_names else j,
                      'score': float(score[i]), 'passes': result['passes'][i].tolist(),
                      'share': result['share'][i].tolist(), 'trace_share': float(result['trace_share'][i]),
                      'expert_counts': dict(zip(FAMILIES, result['expert_counts'][i].tolist())),
                      'distinct_trajectories': int(result['distinct_trajectories'][i]),
                      'distance_median': float(np.median(result['distance'][i])),
                      'distance_max': float(result['distance'][i].max()),
                      'distance_max_percentile_of_nearest_other_trajectory':
                          float(100.0 * np.mean(floor <= result['distance'][i].max())),
                      'target_peaks': side_composition(targets[idx, j], fam),
                      'probe_seed': None if probe_seed is None else probe_seed + k})
    families = pool['family'].astype(int)
    summary = {
        'schema': 'f18-multimodal-search/v1', 'rule': RULE, 'space': space_meta,
        'harvest': {'path': str(harvest), 'pool_sha256': sha256(harvest / 'pool.npz'),
                    'manifest_sha256': sha256(harvest / 'harvest.sha256')},
        'pool_states': int(size), 'screened': int(screened.sum()), 'not_screened': int((~screened).sum()),
        'candidates_passing': int(passes.any(1).sum()),
        'joint_passes': int(passes.sum()), 'joint_targets': int(12 * screened.sum()),
        'trajectories_with_a_passing_candidate': int(len(np.unique(trajectories(rows, envs)[passes.any(1)]))),
        'by_family': _strata(passes, screened, families, list(enumerate(FAMILIES))),
        'by_row': _strata(passes, screened, rows, [(r, r) for r in np.unique(rows)]),
        'per_joint_passes': passes.sum(0).tolist(),
        'nearest_other_trajectory_quantiles': {q: float(np.quantile(floor, float(q)))
                                               for q in ('0.05', '0.5', '0.95')},
        'k': K, 'per_trajectory_cap': PER_TRAJECTORY, 'n': N, 'selected': len(cases),
        'shortfall': N - len(cases), 'action_box': {'b': b.tolist(), 'c': c.tolist()},
        'reproduction_gate': gate, 'interpretation':
            'selected cases under a registered rule; overlapping look-alike sets are not independent cases',
        'cases': cases}
    (out / 'search.json').write_text(json.dumps(summary, indent=2) + '\n')
    np.savez_compressed(out / 'candidates.npz', passes=result['passes'], share=result['share'].astype(np.float32),
                        trace_share=result['trace_share'].astype(np.float32), screened=screened,
                        nearest_other=result['nearest_other'].astype(np.float32),
                        distance_max=np.nanmax(result['distance'], 1).astype(np.float32),
                        expert_counts=result['expert_counts'],
                        distinct_trajectories=result['distinct_trajectories'])
    sel = np.array(chosen, dtype=np.int64)
    index = result['index'][sel] if len(sel) else np.zeros((0, K), np.int32)
    np.savez_compressed(out / 'cases.npz', pool_index=sel, neighbour_index=index,
                        distance=result['distance'][sel] if len(sel) else np.zeros((0, K)),
                        teacher_action=pool['teacher_action'][index], family=pool['family'][index],
                        row=pool['row'][index], step=pool['step'][index], env_id=pool['env_id'][index])
    if probe_seed is None:
        return summary, result
    check = [r['pool_index'] for r in receipt['references']] if receipt and receipt.get('references') else []
    check_seed = [r['diffusion_seed'] for r in receipt['references']] if check else []
    np.savez(out / 'probe-inputs.npz',
             case_pool_index=sel, case_seed=probe_seed + np.arange(len(sel)),
             case_actor=pool['actor'][sel], case_camera=pool['camera'][sel],
             case_teacher_action=pool['teacher_action'][sel],
             check_pool_index=np.array(check, np.int64), check_seed=np.array(check_seed, np.int64),
             check_actor=pool['actor'][check], check_camera=pool['camera'][check],
             check_teacher_action=pool['teacher_action'][check])
    return summary, result


# ------------------------------------------------------------------ task 3: learned feature space (F18M-1F)

def feature_space(proprio, latent, eps=1e-6):
    """F18M-1F metric: per-block mean squared distance; latent z-scored per dimension over the pool."""
    std = latent.std(0)
    keep = std >= eps
    z = (latent[:, keep] - latent[:, keep].mean(0)) / std[keep]
    x = np.concatenate((proprio / np.sqrt(proprio.shape[1]), z / np.sqrt(z.shape[1])), axis=1)
    return x, {'latent_dims_kept': int(keep.sum()), 'latent_dims_dropped': int((~keep).sum())}


def overlap(a, b):
    """Row-wise |a ∩ b| / k for two (n, k) look-alike index arrays."""
    return np.array([len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(a, b)]) / a.shape[1]


def expert_mix(candidates, family):
    """Medians over all screened look-alike sets: the 12-D between-expert share of the 128 targets and the
    fraction of the set routed to an expert other than the candidate's own (``family`` per pool state)."""
    screened = np.asarray(candidates['screened'], bool)
    counts = np.asarray(candidates['expert_counts'], np.float64)[screened]
    own = counts[np.arange(len(counts)), np.asarray(family, int)[screened]]
    return {'screened': int(screened.sum()),
            'median_between_expert_trace_share': float(np.median(np.asarray(candidates['trace_share'])[screened])),
            'median_other_expert_fraction': float(np.median(1.0 - own / counts.sum(1)))}


def reproduce(result, receipt, archive):
    """PR #115 gate: its references' neighbourhoods and target pass matrix must reproduce exactly."""
    archive = Path(archive)
    refs = [r['pool_index'] for r in receipt['references']]
    analysis = json.loads((archive / 'analysis.json').read_text())
    with np.load(archive / 'neighbourhoods.npz', allow_pickle=False) as n:
        index, distance = n['pool_index'], n['distance']
    archived = np.array([[j['target']['pass'] for j in r['joints']] for r in analysis['records']], bool)
    gate = {'references': len(refs),
            'neighbour_index_equal': bool(np.array_equal(result['index'][refs], index)),
            'distance_max_abs_difference': float(np.abs(result['distance'][refs] - distance).max()),
            'pass_matrix_equal': bool(np.array_equal(result['passes'][refs], archived))}
    gate['pass'] = (gate['neighbour_index_equal'] and gate['pass_matrix_equal']
                    and gate['distance_max_abs_difference'] <= 1e-6)
    if not gate['pass']:
        raise ValueError(f'PR #115 reproduction gate failed: {gate}')
    return gate


# ------------------------------------------------------------------ stage 2: attach the probe

def verify_probe_harvest(probe, archive, preregistration=None):
    probe, archive = Path(probe), Path(archive)
    preregistration = Path(preregistration) if preregistration else archive / 'preregistration.md'
    for line in (probe / 'harvest.sha256').read_text().splitlines():
        expected, name = line.split(None, 1)
        name = name.strip().removeprefix('./')
        if sha256(manifest_path(probe, name)) != expected:
            raise ValueError(f'probe harvest hash mismatch: {name}')
    receipt = json.loads((probe / 'receipt.json').read_text())
    if receipt['smoke'] or receipt['draws'] != 512 or receipt['purpose'] != 'probe':
        raise ValueError('only the production probe enters the analysis')
    if sha256(probe / 'probe.npz') != receipt['probe_sha256']:
        raise ValueError('probe.npz receipt mismatch')
    if sha256(archive / 'probe-inputs.npz') != receipt['inputs_sha256']:
        raise ValueError('probe ran on other inputs')
    if sha256(preregistration) != receipt['preregistration_sha256']:
        raise ValueError('pre-registration changed since the probe')
    return receipt


def probe_index(case):
    """Row of the case in probe.npz: its own index, or its slot in a pooled probe (F18M-1F)."""
    return case.get('pooled_probe_index', case['case'])


def attach(probe, archive, reference_archive=None, preregistration=None):
    """Peak alignment per selected case and the storage check; updates search.json."""
    import shutil
    archive = Path(archive)
    receipt = verify_probe_harvest(probe, archive, preregistration)
    (archive / 'probe').mkdir(exist_ok=True)
    for name in ('harvest.sha256', 'receipt.json', 'probe.npz'):
        shutil.copyfile(Path(probe) / name, archive / 'probe' / name)
    summary = json.loads((archive / 'search.json').read_text())
    with np.load(archive / 'probe/probe.npz', allow_pickle=False) as arrays, \
            np.load(archive / 'cases.npz', allow_pickle=False) as cases:
        align_cases(summary, arrays, cases)
        summary['storage_check'] = storage_check(arrays, receipt, reference_archive) if reference_archive else None
    summary['probe'] = {'receipt_sha256': sha256(archive / 'probe/receipt.json'),
                        'probe_sha256': receipt['probe_sha256'], 'slurm_job': receipt.get('slurm_job')}
    (archive / 'search.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def align_cases(summary, arrays, cases):
    """Peak alignment and TruDi's own screen for every selected case, in place."""
    for case in summary['cases']:
        k, j, p = case['case'], case['joint_index'], probe_index(case)
        b, c = arrays[f'obs{p}_diffusion_b'][j], arrays[f'obs{p}_diffusion_c'][j]
        target = (cases['teacher_action'][k, :, j] - b) / c
        trudi = (arrays[f'obs{p}_diffusion'][:, j] - b) / c
        gauss = (arrays[f'obs{p}_gaussian_action'][0, j] - b) / c
        case['alignment'] = peak_alignment(target, trudi, float(gauss))
        case['trudi_screen_all_joints'] = [
            joint_screen((arrays[f'obs{p}_diffusion'][:, jj] - arrays[f'obs{p}_diffusion_b'][jj])
                         / arrays[f'obs{p}_diffusion_c'][jj])['pass'] for jj in range(12)]


def storage_check(arrays, receipt, reference_archive):
    """Pool-storage re-run of the PR #115 references against their archived full-precision outputs."""
    reference_archive = Path(reference_archive)
    analysis = json.loads((reference_archive / 'analysis.json').read_text())
    archived = np.array([[j['trudi']['pass'] for j in r['joints']] for r in analysis['records']], bool)
    with np.load(reference_archive / 'raw/references.npz', allow_pickle=False) as ref:
        n = len(analysis['records'])
        mu = max(float(np.abs(arrays[f'check{i}_gaussian_mu'] - ref[f'obs{i}_gaussian_mu']).max())
                 for i in range(n))
        action = max(float(np.abs(arrays[f'check{i}_gaussian_action'] - ref[f'obs{i}_gaussian_action']).max())
                     for i in range(n))
    rerun = np.array([[joint_screen((arrays[f'check{i}_diffusion'][:, j] - arrays[f'check{i}_diffusion_b'][j])
                                    / arrays[f'check{i}_diffusion_c'][j])['pass'] for j in range(12)]
                      for i in range(n)], bool)
    return {'references': n, 'gaussian_mu_max_abs_difference': mu,
            'gaussian_action_max_abs_difference': action,
            'trudi_joint_outcomes_equal': int((rerun == archived).sum()), 'trudi_joint_outcomes': int(rerun.size),
            'trudi_references_passing_rerun': int(rerun.any(1).sum()),
            'trudi_references_passing_archived': int(archived.any(1).sum())}


# ------------------------------------------------------------------ stage 3: render

EXPERT_SHORT = {'stairs': 'stairs', 'rough': 'rough', 'waves': 'waves'}


def _case_title(case):
    return (f"case {case['case'] + 1}: {case['family']} r{case['row']} s{case['step']} env {case['env_id']}\n"
            f"{_joint_label(case['joint'])}; expert share {case['score']:.2f}; "
            f"{case['alignment']['alignment'] if 'alignment' in case else 'no probe'}")


def _draw_case(ax, arrays, cases, case):
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    from . import style
    k, j, p = case['case'], case['joint_index'], probe_index(case)
    law = joint_law(arrays, p, j)
    values, families = cases['teacher_action'][k, :, j], cases['family'][k]
    box = _box(arrays, p, j)
    draw_target(ax, law, values, families, box, True)
    style.style_axes_eval(ax, None, '')
    ax.set_xlim(*_limits(law, box, values)); ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.tick_params(labelsize=6.5)


def render(archive, typical='unselected PR #115 references: 0/24 pass (the typical picture)', probe=None,
           checkpoints='seed-0 KD checkpoints'):
    from . import style
    archive = Path(archive)
    probe = Path(probe) if probe else archive / 'probe/probe.npz'
    summary = json.loads((archive / 'search.json').read_text())
    selected = summary['cases']
    space = summary.get('space', {}).get('space', 'input')
    space_label = {'input': 'TruDi network input',
                   'blind-input': 'blind TruDi network input: proprioception only'}.get(
        space, f'{space} depth-encoder features')
    plt = style.mpl()
    outputs = {}
    count = (f"{summary['candidates_passing']:,}/{summary['screened']:,} pool look-alike sets pass in "
             f"≥1 joint (overlapping, not independent)")
    header = f"Selected cases (rule {summary['rule']}, top {summary['n']} by between-expert share). {count}; {typical}."
    if not selected:
        fig = plt.figure(figsize=(9.6, 1.6), facecolor=style.SURFACE)
        fig.text(.02, .5, f"None found under rule {summary['rule']}. {count}; {typical}.", fontsize=9,
                 color=style.INK, va='center')
        fig.savefig(archive / 'F18M-cases.png', dpi=300, facecolor=style.SURFACE, metadata={'Software': None})
        plt.close(fig)
        return {'F18M-cases.png': sha256(archive / 'F18M-cases.png')}
    with np.load(probe, allow_pickle=False) as arrays, \
            np.load(archive / 'cases.npz', allow_pickle=False) as cases:
        cases = {key: cases[key] for key in cases.files}
        fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.4), facecolor=style.SURFACE, squeeze=False)
        for ax in axes.flat[len(selected):]:
            ax.axis('off')
        for ax, case in zip(axes.flat, selected):
            _draw_case(ax, arrays, cases, case)
            ax.set_title(_case_title(case), fontsize=7.5, loc='left', color=style.INK)
        for ax in axes[-1]:
            ax.set_xlabel('action (manager units)', fontsize=7.5)
        for ax in axes[:, 0]:
            ax.set_ylabel('density', fontsize=7.5)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.text(.01, .995, header, ha='left', va='top', fontsize=7.5, color=style.BASE, wrap=True)
        fig.legend(handles, labels, loc='upper left', ncol=6, fontsize=7, bbox_to_anchor=(.005, .965))
        fig.text(.01, .005, f"{K} look-alike states per case ({space_label}); routed-expert actions before "
                            f"smoothing; {checkpoints}; these states only", fontsize=6.8, color=style.BASE)
        fig.tight_layout(rect=(0, .02, 1, .92), h_pad=1.4, w_pad=.8)
        style.finish(fig)
        fig.savefig(archive / 'F18M-cases.png', dpi=300, facecolor=style.SURFACE, metadata={'Software': None})
        plt.close(fig)
        outputs['F18M-cases.png'] = sha256(archive / 'F18M-cases.png')
        for case in selected:
            fig, ax = plt.subplots(figsize=(4.2, 3.3), facecolor=style.SURFACE)
            _draw_case(ax, arrays, cases, case)
            ax.set_title(_case_title(case), fontsize=7.5, loc='left', color=style.INK)
            ax.set_xlabel('action (manager units)', fontsize=7.5); ax.set_ylabel('density', fontsize=7.5)
            ax.legend(fontsize=5.8, loc='best', framealpha=.85)
            footer = f"Selected (rule {summary['rule']}); {typical}"
            wrapped = len(footer) > 90
            fig.text(.01, .005, footer.replace('; ', ';\n', 1) if wrapped else footer, fontsize=5.6,
                     color=style.BASE)
            fig.tight_layout(rect=(0, .06 if wrapped else .03, 1, 1))
            style.finish(fig)
            name = f"F18M-case-{case['case'] + 1}.png"
            fig.savefig(archive / name, dpi=300, facecolor=style.SURFACE, metadata={'Software': None})
            plt.close(fig)
            outputs[name] = sha256(archive / name)
    return outputs
