#!/usr/bin/env python3
"""Unscored slide media. One preregistered ascent search and one four-tile still."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from eval_posthoc_clips import TASK, TEACHER_MANIFEST, REPO_ROOT, load_teacher
from scored_posthoc import illustration_row, read_scored, rehydrate, scored_tiles
from scaldp.playback.visuals import VISER_GREY, draw_viser_frustum, hide_sensor_vis, viser_frustum_facts

ROW = 5
FPS = 50
FRAMES = 500
STILL_FRAME = 25
COLUMNS = (0, 5, 10, 15)
FAMILIES = ('stairs', 'slopes', 'rough', 'waves')
DEPTH_SCALE = 4
DEPTH_INSET_POSITION = (16, 16)
# All use the west (+world X uphill) face of positive pyramid stairs r5c0.
# x is 0.40 m before the first riser. Values are fixed before any rollout.
CANDIDATES = ((0.0, 0.20), (-0.35, 0.24), (0.35, 0.27))  # y offset (m), forward command (m/s)
# Fixed expert-only candidate set within the native Go2 G1Cmd play range.
EXPERT_RETRY_CANDIDATES = ((0.0, 0.40), (-0.35, 0.50), (0.35, 0.60))
# Start on the negative-y side of the same corridor to test the observed +y drift.
EXPERT_RETRY_2_CANDIDATES = ((-0.60, 0.55), (-0.80, 0.60), (-0.60, 0.50))
# Student stairs at row 4 (Chris, 2026-11-22): same west face, same 0.40 m lead-in, fixed before
# any row-4 rollout. Centre and the drift-opposing -y side, each at three commands.
STUDENT_ROW4_CANDIDATES = ((0.0, 0.20), (-0.35, 0.20), (0.0, 0.27), (-0.35, 0.27), (0.0, 0.35), (-0.35, 0.35))
# Expert walking clip for slide 3 (Chris, 2026-11-22): climbing speed, fixed before any rollout.
# The two starts that climbed all six risers at 0.60 m/s come first; selection is offline (rule W).
EXPERT_WALK_CANDIDATES = ((-0.80, 0.60), (0.35, 0.60), (-0.60, 0.60), (0.0, 0.60), (-0.35, 0.60), (-0.60, 0.65))
SHA = {
    'student': '57c6400f7d3abe76286fe05c3d0803479096d75fe55e4a043a483aa67a3dc200',
    'student_world': 'b32dc97d4ad2fb72bdeac139df90e5a210ead298ea1364eaea3e16dec1e00cca',
    'showcase_world': '4d6460bf102da34ccdb8529be3eb9074b3fdd6f1880bacbf0c676e0479ca312d',
    'stairs': '67d2d2a565431fb55ed65a2e1b61fc87d95c28a015bb12a119f9c8f79190f373',
}
# Frozen depth students at the declared KD weight 0.005, training seed 0, step 150,208,512.
# Each pins the checkpoint, its corrected rescore world and the loader; only the policy differs.
STUDENTS = {
    'gaussian': {'student': SHA['student'], 'student_world': SHA['student_world'],
                 'loader': 'go2_depth_gaussian'},
    'trudi': {'student': '2fce734f813b66bf102721afc6693df6540a8f417b39d0be7b7c58799ca5e503',
              'student_world': '2bce8c58e4d37a5f7a7bc3854d5c7d92bfab2eda86f2c3ff38391e65adf99696',
              'loader': 'go2_depth_trudi'},
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def resolve_world(attempt, checkpoint, device, expected, student='gaussian', row=ROW):
    from scaldp.eval.adapters import describe_policy
    from scaldp.eval.interfaces import RuntimeOptions, RuntimePins
    from scaldp.eval.resolve import resolve_cell, verify_facts

    pins = STUDENTS[student] if expected == 'student_world' else None
    if digest(attempt / 'resolved.json') != (pins['student_world'] if pins else SHA[expected]):
        raise ValueError(f'{expected} differs from the frozen corrected world')
    data = read_scored(attempt)
    cell = rehydrate(data, checkpoint, attempt.parent.parent / 'producer.json')
    if pins and (
        cell.policy.checkpoint.sha256 != pins['student'] or cell.policy.loader != pins['loader']
        or cell.policy.provenance['training_seed'] != 0
    ):
        raise ValueError(f'not the pinned {student} depth student')
    trial = resolve_cell(cell, describe_policy(cell.policy), RuntimePins(**data['pins']),
                         runtime_options=RuntimeOptions(device))
    for name in ('world', 'observation', 'action'):
        verify_facts(getattr(trial, name), data[name], name)
    if data['observation']['groups'] != {'actor': [47], 'camera': [1, 58, 87]}:
        raise ValueError('actor camera contract changed')
    return illustration_row(cell, trial, row, device)


def stair_boxes(model, origin, size):
    """World-space boxes on the pinned tile, from its actual compiled MuJoCo terrain."""
    import mujoco

    body = next(i for i in range(model.nbody) if model.body(i).name.rsplit('/', 1)[-1] == 'terrain')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    centers = data.geom_xpos
    ids = np.flatnonzero((model.geom_bodyid == body)
                         & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
                         & (np.abs(centers[:, :2] - origin[:2]) < np.asarray(size) / 2).all(axis=1))
    if not len(ids) or not np.allclose(data.geom_xmat[ids], np.eye(3).ravel()):
        raise ValueError('expected axis-aligned positive stair boxes')
    return np.stack((centers[ids] - model.geom_size[ids], centers[ids] + model.geom_size[ids]), axis=1)


def ground(boxes, x, y):
    hit = ((boxes[:, 0, :2] - 1e-6 <= (x, y)) & ((x, y) <= boxes[:, 1, :2] + 1e-6)).all(axis=1)
    if not hit.any():
        raise ValueError('no stair-tile ground under sample')
    return float(boxes[hit, 1, 2].max())


def riser_profile(boxes, origin):
    """Measure the positive west-face risers, not the robot's root-height changes."""
    xs = sorted({round(float(x), 5) for x in boxes[:, :, 0].flat if x < origin[0] - .01})
    edges = []
    for x in xs[1:]:
        lo, hi = (ground(boxes, x + dx, origin[1]) for dx in (-.01, .01))
        if hi > lo + .015:
            edges.append([x, lo, hi])
        elif hi < lo - .015:
            raise ValueError('west stair corridor descends towards the centre')
    if len(edges) < 3 or not np.isclose(edges[-1][2], origin[2], atol=1e-4):
        raise ValueError('positive pyramid stair profile missing')
    return edges


def ascent_gate(trace, boxes, edges, origin, start_x):
    """Require new progress in six one-second bins and three retained risers."""
    xyz = np.asarray(trace)
    if xyz.shape != (FRAMES + 1, 3) or not np.isfinite(xyz).all():
        return {'eligible': False, 'reason': 'incomplete or non-finite rollout'}
    if np.max(np.abs(xyz[:, 1] - origin[1])) > .85 or np.max(xyz[:, 0]) > origin[0] + .15:
        return {'eligible': False, 'reason': 'left the west-face stair corridor'}
    x = xyz[:, 0]
    if abs(x[0] - start_x) > .01:
        return {'eligible': False, 'reason': 'actual start differs from candidate'}
    try:
        floor = np.array([ground(boxes, px, py) for px, py in xyz[:, :2]])
    except ValueError:
        return {'eligible': False, 'reason': 'left the measured stair surface'}
    clearance = xyz[:, 2] - floor
    crossings = []
    for edge, lower, upper in edges:
        # Count once, only if beyond the same riser for at least the final 0.5 s.
        on_riser = (x >= edge + .05) & (floor >= upper - 1e-5) & (clearance >= .12) & (clearance <= .65)
        if x[0] < edge - .05 and on_riser[-25:].all():
            step = int(np.flatnonzero(on_riser)[0])
            crossings.append({'x_m': edge, 'lower_m': lower, 'upper_m': upper, 'step': step})
    # Ignore motion past the top riser or behind the preregistered start; compare
    # end-of-bin x against all earlier x so backing up and repeating cannot count.
    uphill = np.clip(x, edges[0][0], edges[-1][0])
    bins = [i for i in range(10) if uphill[(i + 1) * FPS] - np.max(uphill[:i * FPS + 1]) >= .05]
    return {'eligible': len(crossings) >= 3 and len(bins) >= 6,
            'retained_riser_crossings': crossings, 'uphill_one_second_bins': bins}


def front_depth(env):
    return env.scene['front_depth'].data.depth[0, :, :, 0].cpu().numpy()


VISER_DEPTH_SCALE = 1.0
VISER_BORDER = 2
VISER_SOURCES = {
    'depth': 'mjlab/viewer/viser/camera_viewer.py:55–67,134–144',
    'camera': 'mjlab/viewer/viser/camera_viewer.py:75–114',
    'geometry': 'viser/client/src/CameraFrustumVariants.tsx:29–79',
    'line_width': 'viser/_scene_api.py:1197–1205',
    'mujoco_line': 'MuJoCo 3.5.0 src/render/render_gl3.c:368–379',
    'mujoco_passes': 'MuJoCo 3.5.0 src/render/render_gl3.c:825–848,1183–1193,1292–1315',
}


def viser_depth_image(depth):
    grey = (np.clip(depth / VISER_DEPTH_SCALE, 0.0, 1.0) * 255).astype(np.uint8)
    return np.repeat(grey[:, :, np.newaxis], 3, axis=-1)


def viser_depth_inset(depth):
    from PIL import Image, ImageOps

    image = Image.fromarray(viser_depth_image(depth))
    image = image.resize((image.width * DEPTH_SCALE, image.height * DEPTH_SCALE),
                         Image.Resampling.NEAREST)
    return ImageOps.expand(image, border=VISER_BORDER, fill=VISER_GREY)


def compose_viser_depth(frame, depth):
    from PIL import Image

    panel = Image.fromarray(frame)
    panel.paste(viser_depth_inset(depth), DEPTH_INSET_POSITION)
    return np.asarray(panel)


def viser_depth_facts(env):
    sensor = env.scene['front_depth']
    width, height = sensor.cfg.width, sensor.cfg.height
    return {
        'source_lines': VISER_SOURCES,
        'depth_scale_m': VISER_DEPTH_SCALE,
        'mapping': 'clip(raw depth / depth_scale, 0, 1) × 255, truncated to uint8 RGB grey',
        'camera': {
            'sensor': sensor.cfg.name, 'name': sensor.camera_name, 'idx': sensor.camera_idx,
            'fovy_deg': float(env.sim.mj_model.cam_fovy[sensor.camera_idx]),
            'width_px': width, 'height_px': height, 'data_types': sensor.cfg.data_types,
        },
        'inset_top_left_px': DEPTH_INSET_POSITION,
        'magnification': {'factor': DEPTH_SCALE, 'resampling': 'nearest'},
        'inset_border_px': VISER_BORDER, 'inset_border_rgb': VISER_GREY,
        'frustum': viser_frustum_facts(),
        'scan_vis': False,
    }


def open_runtime(bundle, columns, device, *, teacher_scan=False, scan_vis=True):
    from mjlab.envs import ManagerBasedRlEnv
    from scaldp.envs.instrumentation import make_e3_snapshot_env_class
    from scaldp.envs.recipe import configure_scan_teacher_input
    from scaldp.eval.protocols.mixed import MixedRuntime, build_mixed_config
    from scaldp.eval.protocols.native import config_facts
    from scaldp.observations.contracts import facts

    cell, _, resolution = bundle
    cfg = build_mixed_config(cell)
    cfg.scene.num_envs = 1
    cfg.seed = cell.condition.seeds['terrain']
    cfg.viewer.width, cfg.viewer.height = 960, 540
    if teacher_scan:
        configure_scan_teacher_input(cfg, 'Unitree-Go2-Rough-G1Cmd-FwdScan')
    viewer = facts(cfg.viewer)
    exposure = resolution['provenance']['terrain_exposure']
    starts = exposure['starts']
    tiles = scored_tiles(starts, FAMILIES, columns)

    class RGBEnv(make_e3_snapshot_env_class(ManagerBasedRlEnv)):
        viser_frustum = False

        def __init__(self, config, **kwargs):
            if not scan_vis:
                # NativeRuntime admits the teacher recipe before constructing RGBEnv.
                # Its signature includes the sensor's visualization settings.
                hide_sensor_vis(config)
            super().__init__(config, render_mode='rgb_array', **kwargs)

        def update_visualizers(self, visualizer):
            super().update_visualizers(visualizer)
            if self.viser_frustum:
                draw_viser_frustum(self, visualizer)

    batches = []
    for family, column in tiles:
        i = starts['terrain_column'].index(column)
        batches.append({key: [values[i]] for key, values in starts.items()})
    runtime = MixedRuntime(cfg, cell.condition.observation_profiles['depth']['task_id'],
                           config_facts(cfg), env_type=RGBEnv, device=device,
                           exposure=exposure, batch_starts=batches[0])
    return runtime, batches, viewer


def candidate_plan(boxes, origin, edges, candidates=CANDIDATES, row=ROW):
    x = edges[0][0] - .40
    return [{'index': i, 'row': row, 'column': 0, 'world_x_m': x,
             'world_y_m': float(origin[1]) + dy, 'yaw_rad': 0.0,
             'forward_m_s': speed, 'ground_z_m': ground(boxes, x, origin[1] + dy)}
            for i, (dy, speed) in enumerate(candidates, 1)]


def configure_start(runtime, origin, candidate):
    env = runtime.env
    reset = env.event_manager.get_term_cfg('reset_base')
    values = (candidate['world_x_m'] - origin[0], candidate['world_y_m'] - origin[1],
              candidate['ground_z_m'] - origin[2], 0., 0., candidate['yaw_rad'])
    reset.params['pose_range'] = {k: (float(v), float(v)) for k, v in zip(
        ('x', 'y', 'z', 'roll', 'pitch', 'yaw'), values, strict=True)}
    reset.params['velocity_range'] = {}
    configure_forward(env, candidate['forward_m_s'])
    env.command_manager.get_term('twist').cfg.rel_heading_envs = 1.


def configure_forward(env, speed):
    twist = env.command_manager.get_term('twist').cfg
    twist.ranges.lin_vel_x, twist.ranges.lin_vel_y = (speed, speed), (0., 0.)
    twist.ranges.ang_vel_z = (0., 0.)
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_standing_envs, twist.init_velocity_prob = 0., 0.
    twist.resampling_time_range = (20., 20.)


def render_ascent(bundle, teacher, device, out, candidates=CANDIDATES):
    from contextlib import nullcontext

    act, identity = teacher
    if identity['experts']['stairs']['sha256'] != SHA['stairs']:
        raise ValueError('not the pinned stairs expert')
    runtime, batches, viewer = open_runtime(bundle, (0,), device, teacher_scan=True)
    try:
        def action(_obs):
            nonlocal signature
            signature, scan = runtime.diagnostic_teacher_observation()
            return act(scan, 'stairs')

        signature = None
        records = run_ascent(runtime, batches[0], lambda: nullcontext(action), device, out, 'stairs', candidates)
        for record in records:
            record['scan_actor_observation'] = facts_for_json(signature)
        return {'teacher': identity, 'viewer': viewer, 'records': records,
                'selection': 'first ordered geometry-eligible candidate also visibly climbing; manual frame gate'}
    finally:
        runtime.close()


def run_ascent(runtime, starts, episode_actor, device, out, stem, candidates=CANDIDATES, *, compose=None):
    if starts['sub_terrain'] != ['pyramid_stairs']:
        raise ValueError('stair candidate is not positive pyramid stairs')
    runtime.starts = starts
    env = runtime.env
    row = starts['terrain_row'][0]
    origin = env.scene.terrain.terrain_origins[row, 0].cpu().numpy()
    boxes = stair_boxes(env.sim.mj_model, origin, env.cfg.scene.terrain.terrain_generator.size)
    edges = riser_profile(boxes, origin)
    plan = candidate_plan(boxes, origin, edges, candidates, row)
    write_json(out / f'{stem}-plan.json', {'origin_m': origin.tolist(), 'risers_m': edges, 'candidates': plan})
    records = []
    for candidate in plan:
        configure_start(runtime, origin, candidate)
        path = out / f'{stem}-candidate-{candidate["index"]}.mp4'
        trace, record = capture(runtime, episode_actor, device, path, FRAMES, compose=compose)
        records.append({'candidate': candidate, **record, 'candidate_only': True,
                        **ascent_gate(trace, boxes, edges, origin, candidate['world_x_m'])})
        if stem == 'stairs':
            records[-1]['trace_xyz_m'] = trace.tolist()
    return records


def capture(runtime, episode_actor, device, path, frames, *, compose=None):
    import imageio.v2 as imageio
    import torch

    env = runtime.env
    root = env.scene['robot'].data
    # Per state: root xyz, root orientation wxyz and actual applied twist command.
    states = torch.empty((frames + 1, 10), device=device)
    command = env.command_manager.get_term('twist')

    def save_state(i):
        states[i, :3] = root.root_link_pos_w[0]
        states[i, 3:7] = root.root_link_quat_w[0]
        states[i, 7:] = command.command[0]

    with episode_actor() as action, torch.inference_mode():
        obs = runtime.reset(0)
        save_state(0)
        with imageio.get_writer(path, fps=FPS, macro_block_size=1) as writer:
            for i in range(frames):
                frame = np.asarray(env.render())
                if compose is not None:
                    frame = compose(frame, front_depth(env))
                writer.append_data(frame)
                step = runtime.step(action(obs))
                terminated, truncated = step.terminated[0], step.truncated[0]
                if terminated or truncated:
                    break
                obs = step.observations
                save_state(i + 1)
        trace = states[:i + 2 - int(terminated or truncated)].cpu().numpy()
    trace_path = path.with_suffix('.steps.npy')
    with trace_path.open('xb') as f:
        np.save(f, trace, allow_pickle=False)
    return trace[:, :3], {
        'clip': path.name, 'clip_sha256': digest(path), 'frames': i + 1, 'fps': FPS,
        'terminated': terminated, 'truncated': truncated, 'reset': {'env_seed': 0, 'actor_seed': 0},
        'steps': trace_path.name, 'steps_sha256': digest(trace_path),
        'step_columns': ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz', 'vx_cmd', 'vy_cmd', 'yaw_rate_cmd'],
    }


REVIEW_FRAMES = 225
REVIEW_FORWARD = 0.40


def render_student_motion(bundle, device, out, source_world_sha256, stairs_bundle=None, candidates=CANDIDATES):
    """Review tiles come from `bundle`; stairs from `stairs_bundle` (another row) when given."""
    cell, trial, _ = bundle
    runtime, batches, viewer = open_runtime(bundle, COLUMNS, device, teacher_scan=True, scan_vis=False)
    try:
        runtime.env.viser_frustum = True
        episode_actor = student_episode_actor(runtime, trial, device)
        configure_forward(runtime.env, REVIEW_FORWARD)
        # Keep the ordinary mixed reset position (including the waves lift),
        # but align the robot with +world X before sensing.
        reset = runtime.env.event_manager.get_term_cfg('reset_base')
        reset.params['pose_range']['yaw'] = (0., 0.)
        segments = {}
        terrain = runtime.env.scene.terrain
        half_size = np.asarray(runtime.env.cfg.scene.terrain.terrain_generator.size) / 2
        for starts in batches[1:]:
            family = starts['family'][0]
            row, column = starts['terrain_row'][0], starts['terrain_column'][0]
            runtime.starts = starts
            trace, record = capture(runtime, episode_actor, device,
                                    out / f'student-{family}.mp4', REVIEW_FRAMES, compose=compose_viser_depth)
            origin = terrain.terrain_origins[row, column].cpu().numpy()
            progress = float(trace[-1, 0] - trace[0, 0])
            eligible = (
                record['frames'] == REVIEW_FRAMES and not record['terminated'] and not record['truncated']
                and np.isfinite(trace).all() and (np.abs(trace[:, :2] - origin[:2]) < half_size).all()
                and progress >= .25
            )
            segments[family] = {**record, 'eligible': bool(eligible), 'row': row, 'column': column,
                                'family': family, 'sub_terrain': starts['sub_terrain'][0],
                                'forward_m_s': REVIEW_FORWARD,
                                'progress_m': progress if np.isfinite(progress) else None}
        depth_visual = viser_depth_facts(runtime.env)
        if stairs_bundle is None:
            stairs = run_ascent(runtime, batches[0], episode_actor, device, out, 'student-stairs',
                                candidates, compose=compose_viser_depth)
    finally:
        runtime.close()
    if stairs_bundle is not None:
        stairs = render_student_stairs(stairs_bundle, device, out, candidates)
    return {'checkpoint': str(cell.policy.checkpoint.path), 'sha256': cell.policy.checkpoint.sha256,
            'actor_observation': facts_for_json(trial.observation), 'viewer': viewer,
            'depth_visual': depth_visual,
            'label_mode': 'none', 'candidate_order': stairs, 'segments': segments,
            'sequence_order': ['stairs', 'rough', 'waves'],
            'separate_review': 'slopes', 'source_world_sha256': source_world_sha256}


def render_student_stairs(bundle, device, out, candidates):
    """The stair ascent alone, in a runtime resolved for the stairs bundle's own row."""
    _, trial, _ = bundle
    runtime, batches, _ = open_runtime(bundle, (0,), device, teacher_scan=True, scan_vis=False)
    try:
        runtime.env.viser_frustum = True
        return run_ascent(runtime, batches[0], student_episode_actor(runtime, trial, device), device, out,
                          'student-stairs', candidates, compose=compose_viser_depth)
    finally:
        runtime.close()


def student_episode_actor(runtime, trial, device):
    from contextlib import contextmanager
    from dataclasses import replace
    from scaldp.eval.adapters import load_actor
    from scaldp.eval.interfaces import ActorContext, TrialBatch

    cell = trial.cell
    seeds = cell.condition.seeds
    batch = TrialBatch(0, 0, 1, seeds['terrain'], seeds['actor'])
    single = replace(trial, batches=(batch,))

    @contextmanager
    def episode():
        # A scored actor's reset() does not rewind the batch horizon or RNG.
        actor = load_actor(cell.policy, single, device)
        try:
            actor.reset((0,))

            def action(obs):
                capabilities = runtime.actor_inputs(trial.policy.required_capabilities)
                return actor.act(obs, ActorContext(cell.id, (0,), batch.actor_seed, capabilities))

            yield action
        finally:
            actor.close()

    return episode



def facts_for_json(value):
    from scaldp.observations.contracts import facts
    return facts(value)


def render_student(bundle, device, out):
    from dataclasses import replace
    from PIL import Image
    import torch
    from scaldp.eval.adapters import load_actor
    from scaldp.eval.interfaces import ActorContext, TrialBatch

    cell, trial, _ = bundle
    runtime, batches, viewer = open_runtime(bundle, COLUMNS, device, scan_vis=False)
    try:
        runtime.env.viser_frustum = True
        batch = TrialBatch(0, 0, 1, cell.condition.seeds['terrain'], cell.condition.seeds['actor'])
        actor = load_actor(cell.policy, replace(trial, batches=(batch,)), device)
        try:
            mosaic = Image.new('RGB', (1920, 1080))
            records = []
            for k, starts in enumerate(batches):
                runtime.starts = starts
                with torch.inference_mode():
                    obs = runtime.reset(batch.env_seed)
                    actor.reset((0,))
                    for _ in range(STILL_FRAME):
                        context = ActorContext(cell.id, (0,), batch.actor_seed,
                                               runtime.actor_inputs(trial.policy.required_capabilities))
                        result = runtime.step(actor.act(obs, context))
                        if result.terminated[0] or result.truncated[0]:
                            raise ValueError(f'student ended before frame {STILL_FRAME}: {starts}')
                        obs = result.observations
                    # Raw mounted sensor, exactly the RGB frame's simulator state.
                    # The *actor* reads the separate noisy, seven-step delayed camera group.
                    frame = np.asarray(runtime.env.render())
                    depth = front_depth(runtime.env)
                    terrain = runtime.env.scene.terrain
                    root = runtime.env.scene['robot'].data.root_link_pos_w[0].cpu().numpy()
                    origin = terrain.terrain_origins[starts['terrain_row'][0], starts['terrain_column'][0]].cpu().numpy()
                if not np.all(np.abs(root[:2] - origin[:2]) < np.asarray(terrain.cfg.terrain_generator.size) / 2):
                    raise ValueError(f'student left its assigned tile before capture: {starts}')
                if depth.shape != (58, 87) or np.isnan(depth).any() or not np.any(np.isfinite(depth) & (depth > 0)):
                    raise ValueError(f'invalid mounted depth at {starts}')
                panel = Image.fromarray(frame)
                panel.paste(viser_depth_inset(depth), DEPTH_INSET_POSITION)
                mosaic.paste(panel, ((k % 2) * 960, (k // 2) * 540))
                records.append({key: value[0] for key, value in starts.items()} |
                               {'frame': STILL_FRAME, 'time_s': STILL_FRAME / FPS, 'root_xyz_m': root.tolist()})
            mosaic.save(out / 'student-four-terrain.png')
            return {'checkpoint': str(cell.policy.checkpoint.path), 'sha256': cell.policy.checkpoint.sha256,
                    'actor_observation': facts_for_json(trial.observation), 'viewer': viewer, 'tiles': records,
                    'depth': 'same-frame raw front_depth with the native Viser greyscale at depth scale 1.0 m',
                    'depth_visual': viser_depth_facts(runtime.env)}
        finally:
            actor.close()
    finally:
        runtime.close()


def main():
    import os
    from scaldp.media.video import _patch_large_renderer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=[TASK])
    for name in ('showcase-attempt', 'showcase-checkpoint', 'student-attempt', 'student-checkpoint',
                 'teacher-root', 'out-dir'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    retry = parser.add_mutually_exclusive_group()
    retry.add_argument('--expert-retry', dest='candidates', action='store_const',
                       const=EXPERT_RETRY_CANDIDATES, default=CANDIDATES)
    retry.add_argument('--expert-retry-2', dest='candidates', action='store_const',
                       const=EXPERT_RETRY_2_CANDIDATES)
    retry.add_argument('--expert-walk', dest='candidates', action='store_const',
                       const=EXPERT_WALK_CANDIDATES)
    parser.add_argument('--student-motion-only', action='store_true')
    parser.add_argument('--student-policy', choices=tuple(STUDENTS), default='gaussian')
    parser.add_argument('--student-stairs-row4', action='store_true',
                        help='student stairs on row 4 with STUDENT_ROW4_CANDIDATES; review tiles stay on row 5')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.student_stairs_row4 and not args.student_motion_only:
        parser.error('--student-stairs-row4 needs --student-motion-only')
    commit = os.environ['SCALDP_WORKING_COMMIT']
    if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('exact renderer commit required')
    student = resolve_world(args.student_attempt, args.student_checkpoint, args.device, 'student_world',
                            args.student_policy)
    pins = {'student_policy': args.student_policy, 'student_pins': STUDENTS[args.student_policy]}
    stairs_bundle, student_candidates = None, CANDIDATES
    if args.student_stairs_row4:
        stairs_bundle = resolve_world(args.student_attempt, args.student_checkpoint, args.device, 'student_world',
                                      args.student_policy, row=4)
        student_candidates = STUDENT_ROW4_CANDIDATES
        pins |= {'student_stairs_row': 4, 'student_stairs_candidates': student_candidates,
                 'student_stairs_resolution': stairs_bundle[2]}
    if not args.student_motion_only:
        stairs = resolve_world(args.showcase_attempt, args.showcase_checkpoint, args.device, 'showcase_world')
        teacher = load_teacher(REPO_ROOT / TEACHER_MANIFEST, args.teacher_root, ['stairs'], args.device)
    _patch_large_renderer()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    if args.student_motion_only:
        write_json(args.out_dir / 'manifest.json', {'renderer_commit': commit, 'label_mode': 'none',
            'mode': 'student-motion-only', 'source_hashes': SHA, **pins, 'student_resolution': student[2]})
    else:
        ascent = render_ascent(stairs, teacher, args.device, args.out_dir, args.candidates)
        still = render_student(student, args.device, args.out_dir)
        write_json(args.out_dir / 'manifest.json', {'renderer_commit': commit, 'label_mode': 'none',
            'scoring_status': 'unscored illustration; no metrics', 'source_hashes': SHA, **pins,
            'student_resolution': student[2], 'stairs_resolution': stairs[2], 'student': still, 'stairs': ascent})
    motion = render_student_motion(student, args.device, args.out_dir,
                                   STUDENTS[args.student_policy]['student_world'], stairs_bundle, student_candidates)
    write_json(args.out_dir / 'student-motion.json', {'renderer_commit': commit, **motion})


if __name__ == '__main__':
    main()
