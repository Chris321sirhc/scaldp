#!/usr/bin/env python
"""Collect pre-registered paired depth/teacher states and frozen conditional draws.

No learner, optimizer, training or density-based observation selection.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def select_ids(active, labels, valid, families):
    """Lowest first-episode valid ID per predeclared non-slopes family."""
    result = {}
    for family in ('stairs', 'rough', 'waves'):
        matches = [i for i in sorted(active)
                   if bool(valid[i]) and families[int(labels[i])] == family]
        result[family] = matches[0] if matches else None
    return result


def admitted_forward_signature():
    """Use the registered noisy native forward-scan definition, not a width guess."""
    from mjlab.tasks.registry import load_env_cfg
    from scaldp.observations.contracts import actor_observation_signature, facts

    native = load_env_cfg('Unitree-Go2-Rough-G1Cmd-FwdScan', play=False)
    return actor_observation_signature({
        'profile': 'scan', 'schema_version': 1, 'groups': {'actor': [388]},
        'manager': {'actor': facts(native.observations['actor'])},
        'sensors': facts(native.scene.sensors),
    })


def validate_teacher_observation(signature, scan, expected_signature, batch_size):
    """Fail closed on recipe/sensor drift even if the tensor still has 388 columns."""
    from scaldp.eval.resolve import verify_facts

    verify_facts(signature, expected_signature, 'F18 admitted forward-scan teacher')
    if tuple(scan.shape) != (batch_size, 388):
        raise ValueError('teacher observation must be the admitted forward scan: '
                         f'expected {(batch_size, 388)}, got {tuple(scan.shape)}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task')
    p.add_argument('--spec', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--purpose', choices=('probe',), default='probe')
    args = p.parse_args()
    import numpy as np
    import torch
    from scaldp.eval.adapters import describe_policy, load_actor, _construct
    from scaldp.eval.interfaces import ActorContext, RuntimeOptions
    from scaldp.eval.resolve import resolve_cell
    from scaldp.eval.spec import load_spec, load_suite, expand_cells
    from scaldp.checkpoints.source import read_payload
    from scaldp.supervision.ppo import load_ppo_teacher
    from scaldp.runs.telemetry import RunLogger
    from scripts.tools.action_distribution import _managed_probe_identity

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    spec = load_spec(args.spec)
    suite = load_suite(spec.suite.path)
    ref = spec.policies['gaussian-kd-s0']
    dref = spec.policies['trudi-kd-s0']
    if args.task != 'Unitree-Go2-Rough-G1Cmd-Depth':
        raise ValueError('only the pinned Go2 depth task is admitted')
    device = 'cuda:0'
    ddesc, dm, dn, dpredict = _construct(dref, device)
    gdesc, gm, gn, _ = _construct(ref, device)
    if 'history' in ddesc.observation:
        raise ValueError('this probe requires current-observation actors')
    payload = read_payload(dref)
    config = payload['resolved_config']
    if config['contract']['teacher_kind'] != 'fwdscan_actor':
        raise ValueError('F18 requires checkpoint-declared fwdscan_actor teachers')
    expected_teacher_signature = admitted_forward_signature()
    if suite.conditions['mixed'].observation_profiles['depth'].get('diagnostic_teacher') != 'fwdscan_actor':
        raise ValueError('F18 suite must request fwdscan_actor diagnostic input')
    block = config['guided_distillation']
    expert_refs = block['teacher']['experts']
    manifest_path = ROOT / block['teacher']['manifest']
    manifest = json.loads(manifest_path.read_text())
    # Match RoutedTeacherTargets, the training-target loader, exactly.
    epsilon = 1e-8
    teachers = {}
    teacher_pins = {}
    for family in ('stairs', 'rough', 'waves'):
        entry = expert_refs[family]
        path = Path(entry['path'])
        if digest(path) != entry['sha256']:
            raise ValueError(f'{family} teacher hash mismatch')
        teachers[family] = load_ppo_teacher(path, device, expected_contract=(388, 12), normalizer_epsilon=epsilon)
        teacher_pins[family] = dict(entry)
    del payload
    cells = [c for c in expand_cells(spec, suite) if c.policy.id == ref.id]
    rows = (0,) if args.smoke else (0, 3, 6, 9)
    steps = (50,) if args.smoke else (50, 150)
    draws = 32 if args.smoke else 512
    arrays, records, missing = {}, [], []
    prereg = ROOT / 'docs/reports/2026-11-16-f18-state-matched/preregistration.md'
    receipt = {'schema': 'f18-state-matched/v1', 'purpose': args.purpose,
               'smoke': args.smoke, 'spec_sha256': digest(args.spec),
               'suite_sha256': digest(spec.suite.path),
               'preregistration_sha256': digest(prereg),
               'checkpoint_sha256': {ref.id: ref.checkpoint.sha256,
                                     dref.id: dref.checkpoint.sha256},
               'teacher_pins': teacher_pins,
               'teacher_observation_signature': expected_teacher_signature,
               'teacher_manifest_sha256': digest(manifest_path),
               'teacher_normalizer_epsilon': epsilon,
               'manifest_native_epsilon': manifest['loading']['normalizer_epsilon'],
               'teacher_loader_basis': 'RoutedTeacherTargets load_ppo_teacher default, training-target parity',
               'teacher_smoothing': block['smoothing_std'],
               'teacher_target': 'one oracle-routed expert, not an expert mixture',
               'draws': draws, 'records': records, 'missing': missing}
    (out / 'inputs.json').write_text(json.dumps(receipt, indent=2) + '\n')
    with torch.inference_mode():
        for row in rows:
            cell = next(c for c in cells if c.row == row)
            if args.smoke:
                condition = replace(cell.condition, batch_envs=20, episodes=20)
                cell = replace(cell, condition=condition, episodes=20)
            description = describe_policy(ref)
            trial = resolve_cell(cell, description, spec.runtime,
                                 runtime_options=RuntimeOptions(device))
            # Both independent loaders must admit this identical world.
            resolve_cell(replace(cell, policy=dref), ddesc, spec.runtime,
                         runtime_options=RuntimeOptions(device))
            actor = load_actor(ref, trial, device)
            batch = trial.batches[0]
            runtime = trial.runtime_factory(batch.num_envs, batch.env_seed)
            identity = _managed_probe_identity(cell, description, purpose='probe')
            logger = RunLogger(True, project='mjlab', run_name=identity['name'],
                               config={'diagnostic': 'F18 paired states', 'smoke': args.smoke,
                                       'preregistration_sha256': digest(prereg)},
                               log_root=out / f'row-{row}', group=identity['group'],
                               job_type=identity['job_type'], tags=identity['tags'])
            selected = []
            try:
                obs = runtime.reset(batch.env_seed)
                active = set(range(batch.num_envs))
                actor.reset(tuple(sorted(active)))
                for step in range(max(steps) + 1):
                    if step in steps:
                        labels = runtime.oracle.labels(runtime.env.scene['robot'].data.root_link_pos_w[:, :2])
                        ids = select_ids(active, labels.labels, labels.valid, runtime.oracle.families)
                        signature, scan = runtime.diagnostic_teacher_observation()
                        validate_teacher_observation(signature, scan, expected_teacher_signature,
                                                     batch.num_envs)
                        for family, env_id in ids.items():
                            if env_id is None:
                                missing.append({'row': row, 'step': step, 'family': family})
                                continue
                            selected.append((row, step, family, env_id,
                                             {k: v[env_id:env_id+1].clone() for k,v in obs.groups.items()},
                                             scan[env_id:env_id+1].clone()))
                    if step == max(steps) or not active:
                        for later in steps:
                            if later > step:
                                missing.extend({'row': row, 'step': later, 'family': f}
                                               for f in ('stairs', 'rough', 'waves'))
                        break
                    ctx = ActorContext(cell.id, tuple(sorted(active)), batch.actor_seed, {})
                    result = runtime.step(actor.act(obs, ctx))
                    active.difference_update(result.reset_env_ids)
                    if result.reset_env_ids:
                        actor.reset(result.reset_env_ids)
                    obs = result.observations
                # Sampling after the rollout cannot alter its random streams.
                for row, step, family, env_id, groups, scan in selected:
                    index = len(records)
                    seed = 181600 + index
                    packed = torch.cat((groups['actor'], groups['camera'].flatten(1)), dim=1)
                    generator = torch.Generator(device=device).manual_seed(seed)
                    ds = []
                    for start in range(0, draws, 64):
                        repeated = {k: v.repeat(min(64, draws-start), *([1]*(v.ndim-1)))
                                    for k,v in groups.items()}
                        ds.append(dpredict(repeated, None, generator))
                    values = {'diffusion': torch.cat(ds), 'gaussian_mu': gm.mean(gn(packed)),
                              'gaussian_sigma': gm.sigma(), 'gaussian_action': gm.sample(gn(packed), sampler='ode'),
                              'gaussian_b': gm.action_b, 'gaussian_c': gm.action_c,
                              'diffusion_b': dm.action_b, 'diffusion_c': dm.action_c,
                              'teacher_action': teachers[family](scan),
                              'actor': groups['actor'], 'camera': groups['camera'], 'teacher_scan': scan}
                    for key, value in values.items():
                        if not torch.isfinite(value).all():
                            raise ValueError(f'nonfinite {key}')
                        arrays[f'obs{index}_{key}'] = value.detach().cpu().numpy()
                    records.append({'wandb_run_id': logger.run_id, 'index': index, 'row': row, 'step': step, 'family': family,
                                    'env_id': env_id, 'diffusion_seed': seed,
                                    'joint_order': list(description.action['joint_order'])})
                logger.log({'selected_states': len(selected)}, prefix='probe', step=150208512)
                print(f'F18 row={row} selected={len(selected)} missing={len(missing)}', flush=True)
            finally:
                runtime.close()
                actor.close()
                logger.finish()
    np.savez_compressed(out / 'samples.npz', **arrays)
    receipt['samples_sha256'] = digest(out / 'samples.npz')
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(f'F18 COMPLETE smoke={args.smoke} observations={len(records)} -> {out}', flush=True)


if __name__ == '__main__':
    main()
