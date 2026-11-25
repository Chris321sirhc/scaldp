"""Post-hoc RGB recording through the scored mixed-world runtime and frozen actors.

One single-environment episode per selected tile; stops at its first terminal step.
No training, metric publication, checkpoint mutation or clean-profile intervention.
"""
from __future__ import annotations
import copy
import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path


def read_scored(directory):
    """Bind the copied resolved world to the saved status before using it."""
    directory = Path(directory)
    raw = (directory / 'resolved.json').read_bytes()
    status = json.loads((directory / 'status.json').read_text())
    if status['state'] != 'complete' or hashlib.sha256(raw).hexdigest() != status['input_hashes']['resolved_sha256']:
        raise ValueError('incomplete or changed scored world')
    data = json.loads(raw)
    from scaldp.eval.protocols.spawn import SPAWN_RULE
    if data['cell']['condition']['id'] not in ('mixed', 'mixed-noslopes') or data['provenance']['terrain_exposure']['spawn_rule'] != SPAWN_RULE:
        raise ValueError('corrected mixed scored world required')
    return data


def rehydrate(data, checkpoint, producer):
    from scaldp.eval.interfaces import Condition, EvalCell, FileRef, PolicyRef
    cell = copy.deepcopy(data['cell'])
    ref = cell.pop('policy')
    ref['checkpoint'] = FileRef(Path(checkpoint), ref['checkpoint']['sha256'])
    ref['provenance']['source']['path'] = str(producer)
    cell['condition'] = Condition(**cell['condition'])
    cell['policy'] = PolicyRef(**ref)
    return EvalCell(**cell)


def scored_tiles(starts, families, columns=None):
    """Select saved columns, preserving the historical first-column default."""
    by_column = dict(zip(starts['terrain_column'], starts['family']))
    if columns is not None:
        if len(set(columns)) != len(columns) or any(c not in by_column for c in columns):
            raise ValueError('scored columns must be distinct saved terrain columns')
        if any(by_column[c] not in families for c in columns):
            raise ValueError('scored column family is outside requested terrains')
        return [(by_column[c], c) for c in columns]
    return [(family, next(c for c, f in by_column.items() if f == family)) for family in families]


def illustration_row(cell, trial, row, device):
    """Resolve a presentation-only start; never invent a completed scoring attempt."""
    from scaldp.eval.interfaces import RuntimeOptions
    from scaldp.eval.resolve import resolve_cell
    from scaldp.observations.contracts import facts

    terrain = cell.condition.terrain
    if cell.condition.protocol != 'mixed_grid_v1' or not 0 <= row < terrain['num_rows']:
        raise ValueError('illustration row must belong to the source mixed grid')
    if row in cell.condition.rows:
        raise ValueError('illustration override is only for an unscored row')
    row_cell = replace(cell, id=f'posthoc-illustration--r{row}', row=row, weight=0.0)
    resolved = resolve_cell(row_cell, trial.policy, trial.pins,
                            runtime_options=RuntimeOptions(device))
    resolution = facts({
        'cell': row_cell, 'pins': trial.pins, 'world': resolved.world,
        'observation': resolved.observation, 'action': resolved.action,
        'provenance': resolved.provenance,
    })
    return row_cell, resolved, resolution


def render_scored(args, *, teacher=None, burn_label=True):
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from scaldp.eval.adapters import describe_policy, load_actor
    from scaldp.eval.interfaces import ActorContext, RuntimeOptions, RuntimePins, TrialBatch
    from scaldp.eval.resolve import resolve_cell, verify_facts
    from scaldp.eval.protocols.mixed import build_mixed_config, MixedRuntime
    from scaldp.eval.protocols.native import config_facts
    from scaldp.envs.instrumentation import make_e3_snapshot_env_class
    from scaldp.media.video import _patch_large_renderer, _burn_deployment_label
    from scaldp.envs.recipe import configure_scan_teacher_input
    from scaldp.observations.contracts import facts
    from scaldp.playback.visuals import actor_reads_depth, draw_viser_frustum, hide_sensor_vis, viser_frustum_facts

    data = read_scored(args.scored_attempt)
    illustration = getattr(args, 'illustration_row', None)
    if illustration is not None and args.rows != [illustration]:
        raise ValueError('--illustration-row requires --rows with that single row')
    if teacher is not None and illustration is None:
        raise ValueError('teacher clips require an unscored illustration row')
    label_mode = 'burned' if burn_label else 'none'
    teacher_act, teacher_identity = teacher if teacher is not None else (None, None)
    checkpoint = args.checkpoint or args.run_dir / 'model_final.pt'
    producer = args.scored_attempt.parent.parent / 'producer.json'
    cell = rehydrate(data, checkpoint, producer)
    device = args.device or 'cuda:0'
    trial = resolve_cell(cell, describe_policy(cell.policy), RuntimePins(**data['pins']),
                         runtime_options=RuntimeOptions(device))
    verify_facts(trial.world, data['world'], 'scored world')
    verify_facts(trial.observation, data['observation'], 'scored observation')
    verify_facts(trial.action, data['action'], 'scored action')
    # The visual follows the driving actor's declared inputs: a depth actor shows the
    # mounted camera's frustum without scan pins; scan experts keep their scan pins.
    # The depth inset stays off here: it needs Chris's decision each time.
    depth_visual = None
    if teacher_act is None and actor_reads_depth(trial.policy.observation):
        depth_visual = {'depth_visual': 'frustum', 'scan_vis': False, 'depth_inset': False,
                        'depth_frustum': viser_frustum_facts()}
    if args.fps != cell.condition.control_hz:
        raise ValueError('scored clips require fps equal to control rate')
    if not 0 < args.seconds <= cell.condition.horizon_steps / cell.condition.control_hz:
        raise ValueError('clip duration must fit scored episode horizon')
    _patch_large_renderer()
    out = args.out_dir or args.run_dir / 'videos'
    out.mkdir(parents=True, exist_ok=True)
    exposure = data['provenance']['terrain_exposure']
    starts = exposure['starts']
    # Explicit columns replay every requested tile; omitted columns keep the family default.
    tiles = scored_tiles(starts, args.terrains, args.columns)
    base_type = make_e3_snapshot_env_class(ManagerBasedRlEnv)

    class RGBEnv(base_type):
        def __init__(self, cfg, **kwargs):
            if depth_visual:
                # After config admission, so the recorded world stays the scored one.
                hide_sensor_vis(cfg)
            super().__init__(cfg, render_mode='rgb_array', **kwargs)

        if depth_visual:
            def update_visualizers(self, visualizer):
                super().update_visualizers(visualizer)
                draw_viser_frustum(self, visualizer)

    root = Path(__file__).resolve().parents[1]
    if illustration is None:
        commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip())
    else:
        # The cluster receives an exact archived tree, not a Git checkout.
        commit = os.environ['SCALDP_WORKING_COMMIT']
        if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
            raise ValueError('illustration requires a full deployed renderer commit')
        dirty = False
    records = []
    for row in args.rows:
        runtime = None
        try:
            for family, column in tiles:
                print(f'[scored-posthoc] start {args.variant_label} {family} r{row}c{column}', flush=True)
                if illustration is None:
                    # Use the scored row's saved record for identity, not a fabricated row.
                    row_dir = args.scored_attempt.parent / args.scored_attempt.name.replace(f'--r{cell.row}--', f'--r{row}--')
                    row_data = read_scored(row_dir)
                    row_cell = rehydrate(row_data, checkpoint, producer)
                    row_trial = resolve_cell(row_cell, trial.policy, trial.pins, runtime_options=RuntimeOptions(device))
                    verify_facts(row_trial.world, row_data['world'], 'scored row world')
                else:
                    row_dir = args.scored_attempt
                    row_cell, row_trial, resolution = illustration_row(cell, trial, row, device)
                    # MixedRuntime admits the JSON rule record, not frozen tuple-valued facts.
                    row_data = {'world': resolution['world'], 'provenance': resolution['provenance']}
                cfg = build_mixed_config(row_cell)
                cfg.scene.num_envs = 1
                cfg.seed = cell.condition.seeds['terrain']
                # Camera changes are presentation only and are explicitly recorded.
                cfg.viewer.width, cfg.viewer.height = 960, 540
                if teacher_act is not None:
                    # Keep the verified showcase geometry and camera.
                    configure_scan_teacher_input(cfg, 'Unitree-Go2-Rough-G1Cmd-FwdScan')
                    viewer = facts(cfg.viewer)
                start_values = row_data['provenance']['terrain_exposure']['starts']
                index = start_values['terrain_column'].index(column)
                batch_starts = {key: [value[index]] for key, value in start_values.items()}
                if runtime is None:
                    runtime = MixedRuntime(cfg, cell.condition.observation_profiles['depth']['task_id'],
                        config_facts(cfg), env_type=RGBEnv, device=device,
                        exposure=row_data['provenance']['terrain_exposure'], batch_starts=batch_starts)
                runtime.starts = copy.deepcopy(batch_starts)
                batch = TrialBatch(0, 0, 1, cfg.seed, cell.condition.seeds['actor'])
                single = replace(row_trial, batches=(batch,))
                actor = None
                path = out / f'scored_{family}_r{row}c{column}.mp4'
                if illustration is not None:
                    path = out / f'illustration_{family}_r{row}c{column}.mp4'
                frames = steps = 0
                try:
                    if teacher_act is None:
                        actor = load_actor(cell.policy, single, device)
                    else:
                        expert = teacher_identity['experts'][family]
                    # Sensor buffers allocated during inference steps must also
                    # be reset under inference mode on subsequent episodes.
                    with torch.inference_mode():
                        observation = runtime.reset(batch.env_seed)
                    initial = {k: v[0].item() if hasattr(v[0], 'item') else v[0]
                               for k, v in runtime.snapshot().values.items() if k.startswith('start_')}
                    if actor is not None:
                        actor.reset((0,))
                    terminated = truncated = False
                    with torch.inference_mode(), imageio.get_writer(path, fps=args.fps, macro_block_size=1) as writer:
                        for step_index in range(round(args.seconds * args.fps)):
                            rgb = np.asarray(runtime.env.render())
                            if burn_label:
                                lines = ('SCORED-WORLD POSTHOC', args.variant_label,
                                         *[args.run_dir.name[i:i+70] for i in range(0, len(args.run_dir.name), 70)],
                                         f'LAMBDA {args.variant_lambda} TRAIN SEED {args.training_seed}',
                                         f'{family} ROW {row} COL {column} ENV SEED {batch.env_seed}',
                                         f'STEP {step_index} FPS {args.fps}')
                                if illustration is not None:
                                    lines = (f'POSTHOC ILLUSTRATION (unscored row {row})', *lines[1:])
                                if teacher_act is not None:
                                    lines = (lines[0], f'Go2 {family} | frozen forward-scan PPO expert',
                                             expert['task_id'], *lines[-2:])
                                rgb = _burn_deployment_label(rgb.copy(), lines)
                            writer.append_data(rgb)
                            frames += 1
                            if teacher_act is None:
                                capabilities = runtime.actor_inputs(trial.policy.required_capabilities)
                                context = ActorContext(row_cell.id, (0,), batch.actor_seed, capabilities)
                                action = actor.act(observation, context)
                            else:
                                scan_signature, scan = runtime.diagnostic_teacher_observation()
                                action = teacher_act(scan, family)
                            result = runtime.step(action)
                            steps += 1
                            terminated, truncated = result.terminated[0], result.truncated[0]
                            if terminated or truncated:
                                break
                            observation = result.observations
                    record = {'path': str(path), 'family': family, 'row': row, 'column': column,
                        'frames': frames, 'steps': steps, 'fps': args.fps, 'seconds': frames / args.fps,
                        'terminated': terminated, 'truncated': truncated, 'initial': initial,
                        'seeds': dict(cell.condition.seeds), 'saved_resolved_sha256': hashlib.sha256((row_dir/'resolved.json').read_bytes()).hexdigest(),
                        'world_identity': row_data['world'],
                        'presentation_changes': {'num_envs': 1, 'viewer.width': 960, 'viewer.height': 540,
                                                 'reuse_terrain_between_episodes': args.columns is not None},
                        'episode_selection': 'saved scored columns; fresh single-env reset with common role seeds; not the original 200-env batch trajectory'}
                    if illustration is not None:
                        source_hash = record.pop('saved_resolved_sha256')
                        record.update(
                            label=f'POSTHOC ILLUSTRATION (unscored row {row})',
                            scoring_status='unscored illustration; no metrics',
                            source_attempt=str(args.scored_attempt),
                            source_resolved_sha256=source_hash,
                            fresh_resolution=resolution,
                            fresh_resolution_sha256=hashlib.sha256(
                                json.dumps(resolution, sort_keys=True, separators=(',', ':')).encode()
                            ).hexdigest(),
                            spawn_rule=dict(row_trial.provenance['terrain_exposure']['spawn_rule']),
                            episode_selection='newly resolved illustration row; fresh single-env reset with common role seeds; not a scored trajectory',
                        )
                    if teacher_act is not None:
                        record.update(expert=expert, scan_actor_observation=facts(scan_signature),
                                      viewer=viewer, renderer='MuJoCo EGL RGB / imageio FFmpeg')
                    # Burned student output predates label_mode; record it only when suppressed
                    # so the default output stays byte-identical.
                    if teacher_act is not None or not burn_label:
                        record['label_mode'] = label_mode
                    if depth_visual:
                        record.update(depth_visual)
                    path.with_suffix('.metadata.json').write_text(json.dumps(record, indent=2)+'\n')
                    records.append(record)
                finally:
                    if actor is not None:
                        actor.close()
                    if args.columns is None:
                        runtime.close()
                        runtime = None
                print(f'[scored-posthoc] done {family} row {row}: {frames} frames / {steps} steps', flush=True)
        finally:
            if runtime is not None:
                runtime.close()
    manifest = {'schema': 'scored-posthoc/v1', 'run_id': args.run_dir.name,
                'checkpoint_sha256': cell.policy.checkpoint.sha256,
                'renderer_commit': commit, 'renderer_dirty': dirty,
                'variant': args.variant_label, 'lambda': args.variant_lambda,
                'training_seed': args.training_seed, 'world_identity': cell.condition.id + '-waves_surface_lift_v1',
                'records': records}
    if illustration is not None:
        manifest.update(
            schema='posthoc-illustration/v1',
            label=f'POSTHOC ILLUSTRATION (unscored row {illustration})',
            scoring_status='unscored illustration; no metrics',
            source_resolved_sha256=records[0]['source_resolved_sha256'],
            fresh_resolution=records[0]['fresh_resolution'],
            fresh_resolution_sha256=records[0]['fresh_resolution_sha256'],
            spawn_rule=records[0]['spawn_rule'],
        )
    if teacher_act is not None:
        for key in ('variant', 'lambda', 'training_seed'):
            del manifest[key]
        manifest['source_checkpoint_sha256'] = manifest.pop('checkpoint_sha256')
        manifest.update(producer='ppo', teacher=teacher_identity)
    if teacher_act is not None or not burn_label:
        manifest['label_mode'] = label_mode
    if depth_visual:
        manifest.update(depth_visual)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return 0
