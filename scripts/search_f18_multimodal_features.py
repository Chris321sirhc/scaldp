#!/usr/bin/env python
"""Rule F18M-1F: the F18M-1 search in the students' learned feature spaces (CPU, no GPU).

Per (network, checkpoint): depth-encoder rows of every pool state, per-dimension z-scored latent, then
``multimodal_search.search`` unchanged except for the space. Adds the overlap with the raw-input look-alike
sets and writes one pooled probe-inputs file for the selected cases of all spaces.
"""
from pathlib import Path
import argparse
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np  # noqa: E402
from scaldp.reporting.thesis import multimodal_search as ms  # noqa: E402
from scaldp.reporting.thesis.target_distribution import features, load_pool  # noqa: E402
from scaldp.reporting.thesis.state_matched import sha256  # noqa: E402

ARCHIVE = ROOT / 'docs/reports/2026-11-17-f18-multimodal-search/task3'
TRUDI = 'go2-depth.g1cmd.trudi-base-mixed-uniformnoise-s0-job7840267-3'
GAUSSIAN = 'go2-depth.g1cmd.trudi-base-mixed-uniformnoise-s0-job16783128-24'
# preregistration-task3.md: final headline pins and the first managed-grid checkpoint of the same runs.
SPACES = {
    'trudi-final': (f'kit/2026-10-17-go2-depth-final-mixed/production/runs/{TRUDI}/model_150208512.pt',
                    '2fce734f813b66bf102721afc6693df6540a8f417b39d0be7b7c58799ca5e503'),
    'trudi-early': (f'kit/2026-10-17-go2-depth-final-mixed/production/runs/{TRUDI}/model_15204352.pt',
                    '04f84f562bf20fc1c6331fd7bf3c0cc96704aa57d016445a00688a0bf9b66d48'),
    'gaussian-final': (f'kisski/2026-10-17-go2-depth-final-mixed/production/runs/{GAUSSIAN}/model_150208512.pt',
                       '57c6400f7d3abe76286fe05c3d0803479096d75fe55e4a043a483aa67a3dc200'),
    'gaussian-early': (f'kisski/2026-10-17-go2-depth-final-mixed/production/runs/{GAUSSIAN}/model_15204352.pt',
                       '870042ec815b304f8f03ad9b4b99db19f3bd92322c879c8147d6c93d5499db20'),
}
PROBE_SEED = 187100


def _encoder_rows(checkpoint, expected_sha256, actor, camera, batch=2048):
    """Each pool state's depth-encoder output under one hash-pinned student checkpoint (CPU).

    Returns (normalised proprio (n, 47), CNN latent (n, L), meta). TruDi: ``forward_score.depth_encoder``,
    the score network's state input; Gaussian: ``depth_encoder``, the mean MLP's input.
    """
    import torch
    from scaldp.inference.loading import base_model
    if sha256(checkpoint) != expected_sha256:
        raise ValueError(f'checkpoint hash mismatch: {checkpoint}')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model, normalizer, profile, _ = base_model(payload, 'cpu')
    del payload
    gaussian = type(model).__name__ == 'GaussianActor'
    encoder = model.depth_encoder if gaussian else model.forward_score.depth_encoder
    if encoder is None:
        raise ValueError('checkpoint has no depth encoder')
    proprio, latent = [], []
    with torch.inference_mode():
        for start in range(0, len(actor), batch):
            packed = torch.cat((torch.as_tensor(actor[start:start + batch], dtype=torch.float32),
                                torch.as_tensor(camera[start:start + batch].astype(np.float32)).flatten(1)), 1)
            row = encoder(normalizer(packed))
            proprio.append(row[:, :47].numpy().astype(np.float64))
            latent.append(row[:, 47:].numpy().astype(np.float64))
    meta = {'checkpoint': str(checkpoint), 'sha256': expected_sha256, 'class': type(model).__name__,
            'profile': profile.name, 'encoder': 'depth_encoder' if gaussian else 'forward_score.depth_encoder',
            'latent_dim': int(encoder.latent_dim)}
    return np.concatenate(proprio), np.concatenate(latent), meta


def attach_and_render(probe, archive):
    """Verify the pooled probe once, then align and render every space against it."""
    import shutil
    receipt = ms.verify_probe_harvest(probe, archive, archive.parent / 'preregistration.md')
    (archive / 'probe').mkdir(exist_ok=True)
    for name in ('harvest.sha256', 'receipt.json', 'probe.npz'):
        shutil.copyfile(probe / name, archive / 'probe' / name)
    summary = json.loads((archive / 'features.json').read_text())
    hashes = {'schema': 'f18-multimodal-features-hashes/v1', 'inputs': {}, 'outputs': {}}
    for name in SPACES:
        space = archive / name
        result = json.loads((space / 'search.json').read_text())
        result['rule'] = f'F18M-1F, {name}'
        with np.load(archive / 'probe/probe.npz', allow_pickle=False) as arrays, \
                np.load(space / 'cases.npz', allow_pickle=False) as cases:
            ms.align_cases(result, arrays, cases)
        result['probe'] = {'probe_sha256': receipt['probe_sha256'], 'slurm_job': receipt.get('slurm_job')}
        (space / 'search.json').write_text(json.dumps(result, indent=2) + '\n')
        outputs = ms.render(space, probe=archive / 'probe/probe.npz')
        summary['spaces'][name]['alignment'] = [c['alignment']['alignment'] for c in result['cases']]
        for file in ('search.json', 'candidates.npz', 'cases.npz'):
            hashes['inputs'][f'{name}/{file}'] = sha256(space / file)
        hashes['outputs'].update({f'{name}/{k}': v for k, v in outputs.items()})
        print(f"{name}: {summary['spaces'][name]['alignment']}")
    for file in ('features.json', 'probe-inputs.npz', 'probe/harvest.sha256', 'probe/receipt.json', 'probe/probe.npz'):
        hashes['inputs'][file] = sha256(archive / file)
    summary['probe'] = {'probe_sha256': receipt['probe_sha256'], 'slurm_job': receipt.get('slurm_job')}
    (archive / 'features.json').write_text(json.dumps(summary, indent=2) + '\n')
    hashes['inputs']['features.json'] = sha256(archive / 'features.json')
    (archive / 'artifact-hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
    for k, v in hashes['outputs'].items():
        print(f'{v}  {k}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--harvest', type=Path)
    p.add_argument('--logs', type=Path, help='scaldp main checkout logs/ holding the run dirs')
    p.add_argument('--probe', type=Path, help='verified pooled probe harvest: align and render instead')
    p.add_argument('--archive', type=Path, default=ARCHIVE)
    args = p.parse_args()
    if args.probe:
        return attach_and_render(args.probe, args.archive)
    if not (args.harvest and args.logs):
        p.error('--harvest and --logs are required for the search')
    start = time.time()
    ms.verify_pool_harvest(args.harvest)
    with np.load(args.harvest / 'pool.npz', allow_pickle=False) as raw:
        size = len(raw['row'])
    pool = load_pool(args.harvest, size)
    rows, envs = pool['row'].astype(int), pool['env_id'].astype(int)
    raw_sets = ms.screen_pool(features(pool['actor_input'], pool['camera']), rows, envs, pool['family'],
                              np.zeros((size, 12)), screen=False)['index']
    print(f'F18M-1F raw look-alike sets rebuilt ({time.time() - start:.0f}s)', flush=True)
    summary = {'schema': 'f18-multimodal-features/v1', 'rule': 'F18M-1F', 'spaces': {}}
    pooled = []
    for name, (relative, digest) in SPACES.items():
        proprio, latent, meta = _encoder_rows(args.logs / relative, digest, pool['actor'], pool['camera'])
        if name == 'trudi-final':
            meta['proprio_vs_pool_actor_input_max_abs'] = float(np.abs(proprio - pool['actor_input']).max())
        x, kept = ms.feature_space(proprio, latent)
        meta.update(kept, space=name, checkpoint=relative)
        result_summary, result = ms.search(args.harvest, args.archive / name, space=lambda _: (x, meta),
                                           probe_seed=None)
        ov = ms.overlap(result['index'], raw_sets)
        for case in result_summary['cases']:
            case['overlap_with_raw_input_set'] = float(ov[case['pool_index']])
            if case['pool_index'] not in pooled:
                pooled.append(case['pool_index'])
            case['pooled_probe_index'] = pooled.index(case['pool_index'])
        result_summary['overlap_with_raw_input_sets_quantiles'] = {
            q: float(np.quantile(ov, float(q))) for q in ('0.05', '0.5', '0.95')}
        (args.archive / name / 'search.json').write_text(json.dumps(result_summary, indent=2) + '\n')
        summary['spaces'][name] = {k: result_summary[k] for k in (
            'space', 'screened', 'candidates_passing', 'joint_passes', 'joint_targets', 'selected', 'shortfall',
            'overlap_with_raw_input_sets_quantiles')}
        print(f"F18M-1F {name}: {result_summary['candidates_passing']}/{result_summary['screened']} pass; "
              f"selected {result_summary['selected']} ({time.time() - start:.0f}s)", flush=True)
        del x, proprio, latent, result
    sel = np.array(pooled, dtype=np.int64)
    np.savez(args.archive / 'probe-inputs.npz', case_pool_index=sel, case_seed=PROBE_SEED + np.arange(len(sel)),
             case_actor=pool['actor'][sel], case_camera=pool['camera'][sel],
             case_teacher_action=pool['teacher_action'][sel],
             check_pool_index=np.zeros(0, np.int64), check_seed=np.zeros(0, np.int64),
             check_actor=pool['actor'][:0], check_camera=pool['camera'][:0],
             check_teacher_action=pool['teacher_action'][:0])
    summary['pooled_probe_cases'] = pooled
    (args.archive / 'features.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
