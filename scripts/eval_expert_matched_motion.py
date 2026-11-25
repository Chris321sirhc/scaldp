#!/usr/bin/env python3
"""Unscored slide-3 media: three experts, one scripted motion and one camera rule.

Plan (fixed before rollout): logs/herdr-scratch/render-coord/matched-motion/plan.md in the hub.
Every terrain gets the same tile-relative starts, the same command script and the same
heading-relative camera, so only terrain and expert differ. Selection happens offline.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np

from eval_posthoc_clips import TASK, TEACHER_MANIFEST, REPO_ROOT, load_teacher
from eval_stairs_ascent_student_still import (
    FPS, configure_forward, digest, open_runtime, resolve_world, riser_profile, stair_boxes, write_json,
)

FAMILIES = {'stairs': 0, 'rough': 10, 'waves': 15}  # row-5 columns, as production-9054608
FRAMES = 550  # 11 s
SPEED = 0.60  # m/s, where the stairs expert climbs
STRAIGHT_S, RAMP_S, YAW_RATE = 8.0, 1.0, -0.50  # right turn after the straight
START_X = -3.40  # tile-relative; on stairs 0.40 m before riser 1
START_Y = (-0.80, -0.35, 0.0, -0.60)  # tile-relative, in selection order
FOOTPRINT_M = 0.25
CAMERA_OFFSET_DEG = 225.0  # azimuth = commanded yaw + offset: front-left quarter


def yaw_rate(t):
    """Scripted yaw-rate command (rad/s) at time t (s)."""
    if t < STRAIGHT_S:
        return 0.0
    return YAW_RATE * min(1.0, (t - STRAIGHT_S) / RAMP_S)


def commanded_yaw(t):
    """Integral of yaw_rate from 0 to t (rad): the heading the camera follows."""
    if t <= STRAIGHT_S:
        return 0.0
    ramp = min(t, STRAIGHT_S + RAMP_S) - STRAIGHT_S
    hold = max(0.0, t - STRAIGHT_S - RAMP_S)
    return YAW_RATE * (ramp ** 2 / (2 * RAMP_S) + hold)


def terrain_ground(model, x, y):
    """Highest terrain surface within the footprint, from downward rays."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    terrain = {i for i in range(model.nbody) if model.body(i).name.rsplit('/', 1)[-1] == 'terrain'}
    heights = []
    for a in [None] + [k * math.pi / 4 for k in range(8)]:
        px, py = (x, y) if a is None else (x + FOOTPRINT_M * math.cos(a), y + FOOTPRINT_M * math.sin(a))
        geom = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(model, data, np.array([px, py, 10.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geom)
        if dist < 0 or model.geom_bodyid[geom[0]] not in terrain:
            raise ValueError(f'no terrain under spawn sample ({px:.2f}, {py:.2f})')
        heights.append(10.0 - dist)
    return max(heights)


def scripted_capture(runtime, act, family, path):
    import imageio.v2 as imageio
    import torch

    env = runtime.env
    root = env.scene['robot'].data
    twist = env.command_manager.get_term('twist')
    camera = env._offline_renderer._cam
    device = twist.vel_command_b.device
    states = torch.empty((FRAMES + 1, 10), device=device)

    def save_state(i):
        states[i, :3] = root.root_link_pos_w[0]
        states[i, 3:7] = root.root_link_quat_w[0]
        states[i, 7:] = twist.command[0]

    with torch.inference_mode():
        runtime.reset(0)
        twist.vel_command_b[0] = torch.tensor([SPEED, 0.0, yaw_rate(0.0)], device=device)
        save_state(0)
        with imageio.get_writer(path, fps=FPS, macro_block_size=1) as writer:
            for i in range(FRAMES):
                camera.azimuth = math.degrees(commanded_yaw(i / FPS)) + CAMERA_OFFSET_DEG
                writer.append_data(np.asarray(env.render()))
                action = act(runtime.diagnostic_teacher_observation()[1], family)
                # The command for the next control step is in place before this step's
                # observation pass, so observation i+1 carries command(t_{i+1}).
                twist.vel_command_b[0] = torch.tensor([SPEED, 0.0, yaw_rate((i + 1) / FPS)], device=device)
                step = runtime.step(action)
                terminated, truncated = step.terminated[0], step.truncated[0]
                if terminated or truncated:
                    break
                save_state(i + 1)
        trace = states[:i + 2 - int(terminated or truncated)].cpu().numpy()
    steps = path.with_suffix('.steps.npy')
    with steps.open('xb') as f:
        np.save(f, trace, allow_pickle=False)
    return {'clip': path.name, 'clip_sha256': digest(path), 'frames': i + 1, 'fps': FPS,
            'terminated': bool(terminated), 'truncated': bool(truncated),
            'steps': steps.name, 'steps_sha256': digest(steps),
            'step_columns': ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz', 'vx_cmd', 'vy_cmd', 'yaw_rate_cmd']}


def render(bundle, teacher, device, out):
    act, identity = teacher
    runtime, batches, viewer = open_runtime(bundle, tuple(FAMILIES.values()), device, teacher_scan=True)
    try:
        env = runtime.env
        configure_forward(env, SPEED)
        reset = env.event_manager.get_term_cfg('reset_base')
        reset.params['velocity_range'] = {}
        tiles = {}
        for starts in batches:
            family = starts['family'][0]
            row, column = starts['terrain_row'][0], starts['terrain_column'][0]
            origin = env.scene.terrain.terrain_origins[row, column].cpu().numpy()
            tile = {'family': family, 'sub_terrain': starts['sub_terrain'][0], 'row': row, 'column': column,
                    'origin_m': origin.tolist(), 'records': []}
            if family == 'stairs':
                boxes = stair_boxes(env.sim.mj_model, origin, env.cfg.scene.terrain.terrain_generator.size)
                tile['risers_m'] = riser_profile(boxes, origin)
            runtime.starts = starts
            for index, dy in enumerate(START_Y, 1):
                x, y = float(origin[0]) + START_X, float(origin[1]) + dy
                z = terrain_ground(env.sim.mj_model, x, y)
                values = (START_X, dy, z - float(origin[2]), 0.0, 0.0, 0.0)
                reset.params['pose_range'] = {k: (float(v), float(v)) for k, v in zip(
                    ('x', 'y', 'z', 'roll', 'pitch', 'yaw'), values, strict=True)}
                record = scripted_capture(runtime, act, family, out / f'{family}-start-{index}.mp4')
                tile['records'].append({'index': index, 'world_x_m': x, 'world_y_m': y, 'ground_z_m': z,
                                        'y_offset_m': dy, **record})
            tiles[family] = tile
        return {'viewer': viewer, 'experts': identity, 'tiles': tiles}
    finally:
        runtime.close()


def main():
    from scaldp.media.video import _patch_large_renderer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=[TASK])
    for name in ('showcase-attempt', 'showcase-checkpoint', 'teacher-root', 'out-dir'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    commit = os.environ['SCALDP_WORKING_COMMIT']
    if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('exact renderer commit required')
    bundle = resolve_world(args.showcase_attempt, args.showcase_checkpoint, args.device, 'showcase_world')
    teacher = load_teacher(REPO_ROOT / TEACHER_MANIFEST, args.teacher_root, list(FAMILIES), args.device)
    _patch_large_renderer()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    result = render(bundle, teacher, args.device, args.out_dir)
    write_json(args.out_dir / 'manifest.json', {
        'renderer_commit': commit, 'label_mode': 'none', 'scoring_status': 'unscored illustration; no metrics',
        'script': {'frames': FRAMES, 'fps': FPS, 'forward_m_s': SPEED, 'straight_s': STRAIGHT_S, 'ramp_s': RAMP_S,
                   'yaw_rate_rad_s': YAW_RATE, 'command_update': 'twist command written every control step'},
        'camera': {'rule': 'tracking base_link; azimuth = commanded yaw (deg) + offset',
                   'azimuth_offset_deg': CAMERA_OFFSET_DEG},
        'starts': {'tile_x_m': START_X, 'tile_y_m': START_Y, 'yaw_rad': 0.0, 'footprint_m': FOOTPRINT_M},
        'world_resolution': bundle[2], **result})


if __name__ == '__main__':
    main()
