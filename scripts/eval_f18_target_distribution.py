#!/usr/bin/env python
"""Collect the pre-registered F18 state pool, routed-expert targets and reference draws.

Frozen Gaussian KD behaviour in the unchanged F18 world. Every pool state stores the
student network input and its own oracle-routed expert's deterministic action; other
experts are never queried for a state. No learner, optimizer or training.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from scripts.eval_f18_state_matched import (  # noqa: E402
    admitted_forward_signature, digest, select_ids, validate_teacher_observation)

FAMILIES = ('stairs', 'rough', 'waves')
REFERENCE_STEPS = (50, 150)
STRIDE = 10
PREREGISTRATION = 'docs/reports/2026-11-17-f18-target-distribution/preregistration.md'


def sample_steps(smoke):
    """Pre-action steps 10, 20, ... ; the reset observation (step 0) is never pooled."""
    return tuple(range(STRIDE, (150 if smoke else 990) + 1, STRIDE))


def pool_members(active, labels, valid, families):
    """First-episode, route-valid, non-slopes env ids in ascending order with their family."""
    return [(i, families[int(labels[i])]) for i in sorted(active)
            if bool(valid[i]) and families[int(labels[i])] in FAMILIES]


def student_groups(description):
    """Groups the student network reads: the blind actor declares ``actor_groups``, depth reads the camera."""
    return tuple(description.architecture.get('actor_groups', ('actor', 'camera')))


def student_row(groups, names):
    """The student's packed network row: actor, then the flattened camera when the student reads it."""
    import torch
    if 'camera' not in names:
        return groups['actor']
    return torch.cat((groups['actor'], groups['camera'].flatten(1)), dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task')
    p.add_argument('--spec', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--purpose', choices=('probe',), default='probe')
    p.add_argument('--preregistration', default=PREREGISTRATION)
    p.add_argument('--policies', nargs=2, metavar=('GAUSSIAN', 'TRUDI'), default=('gaussian-kd-s0', 'trudi-kd-s0'),
                   help='spec policy ids: frozen Gaussian behaviour and the TruDi student')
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
    ref = spec.policies[args.policies[0]]
    dref = spec.policies[args.policies[1]]
    if args.task != 'Unitree-Go2-Rough-G1Cmd-Depth':
        raise ValueError('only the pinned Go2 depth task is admitted')
    device = 'cuda:0'
    ddesc, dm, dn, dpredict = _construct(dref, device)
    gdesc, gm, gn, _ = _construct(ref, device)
    if 'history' in ddesc.observation:
        raise ValueError('this probe requires current-observation actors')
    names = student_groups(ddesc)
    if student_groups(gdesc) != names:
        raise ValueError('both students must read the same observation groups')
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
    epsilon = 1e-8  # RoutedTeacherTargets, the training-target loader, exactly.
    teachers, teacher_pins = {}, {}
    for family in FAMILIES:
        entry = expert_refs[family]
        path = Path(entry['path'])
        if digest(path) != entry['sha256']:
            raise ValueError(f'{family} teacher hash mismatch')
        teachers[family] = load_ppo_teacher(path, device, expected_contract=(388, 12), normalizer_epsilon=epsilon)
        teacher_pins[family] = dict(entry)
    del payload
    cells = [c for c in expand_cells(spec, suite) if c.policy.id == ref.id]
    rows = tuple(suite.conditions['mixed'].rows)
    if args.smoke:
        rows = rows[:1]
    steps = sample_steps(args.smoke)
    draws = 32 if args.smoke else 512
    prereg = ROOT / args.preregistration
    pool = {k: [] for k in ('actor', 'actor_input', 'camera', 'teacher_action',
                            'family', 'row', 'step', 'env_id')}
    pool_size = 0
    arrays, references, missing, run_ids = {}, [], [], []
    receipt = {'schema': 'f18-target-distribution/v1', 'purpose': args.purpose,
               'smoke': args.smoke, 'spec_sha256': digest(args.spec),
               'suite_sha256': digest(spec.suite.path),
               'preregistration_sha256': digest(prereg),
               'checkpoint_sha256': {ref.id: ref.checkpoint.sha256, dref.id: dref.checkpoint.sha256},
               'teacher_pins': teacher_pins,
               'teacher_observation_signature': expected_teacher_signature,
               'teacher_manifest_sha256': digest(manifest_path),
               'teacher_normalizer_epsilon': epsilon,
               'manifest_native_epsilon': manifest['loading']['normalizer_epsilon'],
               'teacher_smoothing': block['smoothing_std'],
               'teacher_target': "each state's own oracle-routed expert, deterministic, pre-smoothing",
               # The blind actor's frozen EmpiricalNormalizer has no schema(); its description records it.
               'student_input_normalizer': dn.schema() if hasattr(dn, 'schema') else dict(ddesc.normalizer),
               'student_input_groups': list(names),
               'families': list(FAMILIES), 'rows': list(rows), 'sample_steps': list(steps),
               'reference_steps': list(REFERENCE_STEPS), 'draws': draws,
               'references': references, 'missing': missing, 'wandb_run_ids': run_ids}
    (out / 'inputs.json').write_text(json.dumps(receipt, indent=2, default=str) + '\n')
    with torch.inference_mode():
        for row in rows:
            cell = next(c for c in cells if c.row == row)
            if args.smoke:
                condition = replace(cell.condition, batch_envs=20, episodes=20)
                cell = replace(cell, condition=condition, episodes=20)
            description = describe_policy(ref)
            trial = resolve_cell(cell, description, spec.runtime, runtime_options=RuntimeOptions(device))
            resolve_cell(replace(cell, policy=dref), ddesc, spec.runtime,
                         runtime_options=RuntimeOptions(device))
            actor = load_actor(ref, trial, device)
            batch = trial.batches[0]
            runtime = trial.runtime_factory(batch.num_envs, batch.env_seed)
            identity = _managed_probe_identity(cell, description, purpose='probe')
            logger = RunLogger(True, project='mjlab', run_name=identity['name'],
                               config={'diagnostic': 'F18 target distribution', 'smoke': args.smoke,
                                       'preregistration_sha256': digest(prereg)},
                               log_root=out / f'row-{row}', group=identity['group'],
                               job_type=identity['job_type'], tags=identity['tags'])
            run_ids.append(logger.run_id)
            selected, row_states = [], 0
            try:
                obs = runtime.reset(batch.env_seed)
                active = set(range(batch.num_envs))
                actor.reset(tuple(sorted(active)))
                for step in range(max(steps) + 1):
                    if step in steps:
                        labels = runtime.oracle.labels(runtime.env.scene['robot'].data.root_link_pos_w[:, :2])
                        families = runtime.oracle.families
                        signature, scan = runtime.diagnostic_teacher_observation()
                        validate_teacher_observation(signature, scan, expected_teacher_signature,
                                                     batch.num_envs)
                        members = pool_members(active, labels.labels, labels.valid, families)
                        index_of = {}
                        if members:
                            ids = torch.tensor([i for i, _ in members], device=scan.device)
                            packed = student_row({k: v[ids] for k, v in obs.groups.items()}, names)
                            action = torch.empty((len(members), 12), device=scan.device)
                            for family in FAMILIES:
                                where = [k for k, (_, f) in enumerate(members) if f == family]
                                if where:
                                    action[where] = teachers[family](scan[ids[where]])
                            for name, value in (('packed', packed), ('action', action)):
                                if not torch.isfinite(value).all():
                                    raise ValueError(f'nonfinite pool {name}')
                            pool['actor'].append(obs.groups['actor'][ids].float().cpu().numpy())
                            pool['actor_input'].append(dn(packed)[:, :47].float().cpu().numpy())
                            pool['camera'].append(obs.groups['camera'][ids].to(torch.float16).cpu().numpy())
                            pool['teacher_action'].append(action.float().cpu().numpy())
                            pool['family'].append(np.array([FAMILIES.index(f) for _, f in members], np.int8))
                            pool['row'].append(np.full(len(members), row, np.int16))
                            pool['step'].append(np.full(len(members), step, np.int16))
                            pool['env_id'].append(np.array([i for i, _ in members], np.int32))
                            index_of = {i: pool_size + k for k, (i, _) in enumerate(members)}
                            pool_size += len(members)
                            row_states += len(members)
                        if step in REFERENCE_STEPS:
                            for family, env_id in select_ids(active, labels.labels, labels.valid, families).items():
                                if env_id is None:
                                    missing.append({'row': row, 'step': step, 'family': family})
                                    continue
                                selected.append((row, step, family, env_id, index_of[env_id],
                                                 {k: v[env_id:env_id+1].clone() for k, v in obs.groups.items()},
                                                 scan[env_id:env_id+1].clone()))
                    if step == max(steps) or not active:
                        for later in REFERENCE_STEPS:
                            if later > step:
                                missing.extend({'row': row, 'step': later, 'family': f} for f in FAMILIES)
                        break
                    ctx = ActorContext(cell.id, tuple(sorted(active)), batch.actor_seed, {})
                    result = runtime.step(actor.act(obs, ctx))
                    active.difference_update(result.reset_env_ids)
                    if result.reset_env_ids:
                        actor.reset(result.reset_env_ids)
                    obs = result.observations
                # Sampling after the rollout cannot alter its random streams.
                for row_, step, family, env_id, pool_index, groups, scan in selected:
                    index = len(references)
                    seed = 181600 + index
                    packed = student_row(groups, names)
                    generator = torch.Generator(device=device).manual_seed(seed)
                    ds = []
                    for start in range(0, draws, 64):
                        repeated = {k: v.repeat(min(64, draws - start), *([1] * (v.ndim - 1)))
                                    for k, v in groups.items()}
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
                    references.append({'wandb_run_id': logger.run_id, 'index': index, 'row': row_,
                                       'step': step, 'family': family, 'env_id': env_id,
                                       'pool_index': pool_index, 'diffusion_seed': seed,
                                       'joint_order': list(description.action['joint_order'])})
                logger.log({'pool_states': row_states, 'references': len(selected)},
                           prefix='probe', step=150208512)
                print(f'F18T row={row} pool={row_states} references={len(selected)} '
                      f'missing={len(missing)}', flush=True)
            finally:
                runtime.close()
                actor.close()
                logger.finish()
    if pool_size == 0:
        raise ValueError('empty state pool')
    np.savez(out / 'pool.npz', **{k: np.concatenate(v) for k, v in pool.items()})
    np.savez_compressed(out / 'references.npz', **arrays)
    receipt['pool_states'] = pool_size
    receipt['pool_sha256'] = digest(out / 'pool.npz')
    receipt['references_sha256'] = digest(out / 'references.npz')
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2, default=str) + '\n')
    print(f'F18T COMPLETE smoke={args.smoke} pool={pool_size} references={len(references)} -> {out}',
          flush=True)


if __name__ == '__main__':
    main()
