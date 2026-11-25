#!/usr/bin/env python
"""Rule F18M-1 probe: TruDi draws and the Gaussian law at selected pool states.

Networks only: two hash-pinned KD students (seed-0 depth by default, or the policies named on the
command line) read each state's stored actor and camera. No simulator, teacher, learner, optimizer or
training.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

PREREGISTRATION = 'docs/reports/2026-11-17-f18-multimodal-search/preregistration.md'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task')
    p.add_argument('--spec', required=True)
    p.add_argument('--inputs', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--purpose', choices=('probe',), default='probe')
    p.add_argument('--preregistration', default=PREREGISTRATION)
    p.add_argument('--policies', nargs=2, metavar=('GAUSSIAN', 'TRUDI'), default=('gaussian-kd-s0', 'trudi-kd-s0'),
                   help='spec policy ids of the Gaussian and TruDi students')
    args = p.parse_args()
    import numpy as np
    import torch
    from scaldp.eval.adapters import _construct
    from scaldp.eval.spec import load_spec
    from scripts.eval_f18_target_distribution import student_groups, student_row

    if args.task != 'Unitree-Go2-Rough-G1Cmd-Depth':
        raise ValueError('only the pinned Go2 depth task is admitted')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    spec = load_spec(args.spec)
    gref, dref = spec.policies[args.policies[0]], spec.policies[args.policies[1]]
    device = 'cuda:0'
    ddesc, dm, _, dpredict = _construct(dref, device)
    gdesc, gm, gn, _ = _construct(gref, device)
    names = student_groups(ddesc)
    if student_groups(gdesc) != names:
        raise ValueError('both students must read the same observation groups')
    draws = 32 if args.smoke else 512
    with np.load(args.inputs, allow_pickle=False) as raw:
        inputs = {k: raw[k] for k in raw.files}
    if args.smoke:
        stages = [('obs', 'check', slice(0, 2))]
    else:
        stages = [('obs', 'case', slice(None)), ('check', 'check', slice(None))]
    receipt = {'schema': 'f18-multimodal-probe/v1', 'purpose': args.purpose, 'smoke': args.smoke,
               'draws': draws, 'spec_sha256': digest(args.spec), 'inputs_sha256': digest(args.inputs),
               'preregistration_sha256': digest(ROOT / args.preregistration), 'student_input_groups': list(names),
               'checkpoint_sha256': {gref.id: gref.checkpoint.sha256, dref.id: dref.checkpoint.sha256},
               'slurm_job': f"{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'manual'))}"
                            f"_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}",
               'node': os.environ.get('SLURMD_NODENAME'), 'stages': {}}
    arrays = {}
    with torch.inference_mode():
        for prefix, source, part in stages:
            actor = inputs[f'{source}_actor'][part]
            camera = inputs[f'{source}_camera'][part]
            seeds = inputs[f'{source}_seed'][part]
            teacher = inputs[f'{source}_teacher_action'][part]
            receipt['stages'][prefix] = {'source': source, 'count': len(actor),
                                         'pool_index': inputs[f'{source}_pool_index'][part].tolist(),
                                         'seeds': seeds.tolist()}
            for i in range(len(actor)):
                groups = {'actor': torch.as_tensor(actor[i:i + 1], dtype=torch.float32, device=device),
                          'camera': torch.as_tensor(camera[i:i + 1].astype(np.float32), device=device)}
                packed = student_row(groups, names)
                generator = torch.Generator(device=device).manual_seed(int(seeds[i]))
                ds = []
                for start in range(0, draws, 64):
                    repeated = {k: v.repeat(min(64, draws - start), *([1] * (v.ndim - 1)))
                                for k, v in groups.items()}
                    ds.append(dpredict(repeated, None, generator))
                values = {'diffusion': torch.cat(ds), 'gaussian_mu': gm.mean(gn(packed)),
                          'gaussian_sigma': gm.sigma(), 'gaussian_action': gm.sample(gn(packed), sampler='ode'),
                          'gaussian_b': gm.action_b, 'gaussian_c': gm.action_c,
                          'diffusion_b': dm.action_b, 'diffusion_c': dm.action_c}
                for key, value in values.items():
                    if not torch.isfinite(value).all():
                        raise ValueError(f'nonfinite {key}')
                    arrays[f'{prefix}{i}_{key}'] = value.detach().cpu().numpy()
                arrays[f'{prefix}{i}_teacher_action'] = teacher[i:i + 1].astype(np.float32)
                z = (arrays[f'{prefix}{i}_diffusion'] - arrays[f'{prefix}{i}_diffusion_b']) / arrays[f'{prefix}{i}_diffusion_c']
                if np.abs(z).max() > 1.00001:
                    raise ValueError('TruDi draw outside its action box')
            print(f'F18M stage={prefix} states={len(actor)} draws={draws}', flush=True)
    np.savez_compressed(out / 'probe.npz', **arrays)
    receipt['probe_sha256'] = digest(out / 'probe.npz')
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(f"F18M COMPLETE smoke={args.smoke} stages={ {k: v['count'] for k, v in receipt['stages'].items()} } "
          f"-> {out}", flush=True)


if __name__ == '__main__':
    main()
