#!/usr/bin/env python3
"""Record matched specialist versus ``teacher_v2`` PPO locomotion clips.

This runs inside ``unitree-rl-mjlab:latest``.  The two policies in a family
are launched in separately constructed but identically seeded environments, so
the policy identity is the intended experimental difference.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]

from ppo_router_demo import (  # noqa: E402
    CONTRACT,
    DEFAULT_TEACHER_MANIFEST,
    FAMILY_ALIASES,
    git_commit,
    load_manifest,
    resolve_ppo_alias,
    terrain_fingerprint,
    verify_alias_checkpoint,
)


FAMILY_TASKS = {
    "stairs": "Unitree-G1-Stairs",
    "slopes": "Unitree-G1-Slopes",
    "rough": "Unitree-G1-RandomRough",
    "waves": "Unitree-G1-Waves",
}
COMMAND = {"vx": 0.6, "vy": 0.0, "yaw": 0.0}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("family", choices=(*FAMILY_TASKS, "all"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default="logs/ppo_router_demo/comparisons")
    parser.add_argument("--cam-distance", type=float, default=None)
    parser.add_argument("--cam-elevation", type=float, default=None)
    parser.add_argument("--cam-azimuth", type=float, default=None)
    return parser


def _patch_large_renderer() -> None:
    import mujoco

    base_renderer = mujoco.Renderer

    class BigRenderer(base_renderer):
        def __init__(self, model, height=240, width=320, max_geom=300_000, **kwargs):
            super().__init__(model, height, width, max_geom, **kwargs)

    mujoco.Renderer = BigRenderer


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_fixed_play(cfg: Any, *, seconds: float, seed: int, width: int, height: int, args: Any) -> dict[str, Any]:
    cfg.scene.num_envs = 1
    cfg.viewer.width = width
    cfg.viewer.height = height
    if args.cam_distance is not None:
        cfg.viewer.distance = args.cam_distance
    if args.cam_elevation is not None:
        cfg.viewer.elevation = args.cam_elevation
    if args.cam_azimuth is not None:
        cfg.viewer.azimuth = args.cam_azimuth
    cfg.episode_length_s = max(float(cfg.episode_length_s), seconds + 1.0)

    actor_cfg = cfg.observations["actor"]
    if actor_cfg.enable_corruption:
        raise AssertionError("play configuration unexpectedly enables actor corruption")
    if "push_robot" in cfg.events:
        raise AssertionError("play configuration unexpectedly retains push_robot")

    command = cfg.commands["twist"]
    command.ranges.lin_vel_x = (COMMAND["vx"], COMMAND["vx"])
    command.ranges.lin_vel_y = (COMMAND["vy"], COMMAND["vy"])
    command.ranges.ang_vel_z = (COMMAND["yaw"], COMMAND["yaw"])
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.init_velocity_prob = 0.0
    command.resampling_time_range = (seconds + 10.0, seconds + 10.0)

    terrain_cfg = getattr(getattr(cfg.scene, "terrain", None), "terrain_generator", None)
    if terrain_cfg is None:
        raise AssertionError("comparison task has no procedural terrain generator")
    terrain_cfg.seed = seed
    terrain_cfg.curriculum = False
    fingerprint, terrain_payload = terrain_fingerprint(
        size=terrain_cfg.size,
        border_width=terrain_cfg.border_width,
        num_rows=terrain_cfg.num_rows,
        num_cols=terrain_cfg.num_cols,
        curriculum=terrain_cfg.curriculum,
        seed=terrain_cfg.seed,
        sub_terrains=terrain_cfg.sub_terrains,
    )
    return {
        "fingerprint": fingerprint,
        "config": terrain_payload,
        "camera": {
            "width": width,
            "height": height,
            "distance": float(cfg.viewer.distance),
            "elevation": float(cfg.viewer.elevation),
            "azimuth": float(cfg.viewer.azimuth),
        },
    }


def _actor_observation(observation: Any) -> Any:
    import torch

    if isinstance(observation, torch.Tensor):
        return observation
    return observation["actor"]


def _annotate(frame: Any, *, policy: str, role: str, family: str, actual_vx: float, seed: int, time_s: float) -> Any:
    import numpy as np
    from PIL import Image, ImageDraw

    image = Image.fromarray(np.asarray(frame).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    lines = (
        f"policy: {policy} ({role})",
        f"terrain: {family}    cmd vx: +{COMMAND['vx']:.2f}    actual vx: {actual_vx:+.2f}",
        f"seed: {seed}    t: {time_s:.2f}s",
    )
    draw.rectangle((8, 8, 610, 78), fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text((16, 14 + index * 20), line, fill=(255, 255, 255))
    return np.asarray(image)


def _term(base_env: Any, name: str) -> bool:
    try:
        return bool(base_env.termination_manager.get_term(name)[0])
    except Exception:
        return False


def _run_clip(args: Any, family: str, policy_alias: str, output: Path) -> dict[str, Any]:
    import imageio.v2 as imageio
    import mjlab.tasks  # noqa: F401
    import numpy as np
    import src.tasks  # noqa: F401
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from mjlab.utils.torch import configure_torch_backends
    from scaldp.supervision.ppo import load_ppo_teacher

    configure_torch_backends()
    _seed_everything(args.seed)
    manifest_path = REPO_ROOT / DEFAULT_TEACHER_MANIFEST
    manifest = load_manifest(manifest_path)
    policy_entry = verify_alias_checkpoint(manifest_path, REPO_ROOT, policy_alias)
    task_id = FAMILY_TASKS[family]
    cfg = load_env_cfg(task_id, play=True)
    terrain_metadata = _configure_fixed_play(
        cfg,
        seconds=args.seconds,
        seed=args.seed,
        width=args.width,
        height=args.height,
        args=args,
    )
    device = args.device
    base_env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
    env = RslRlVecEnvWrapper(
        base_env,
        clip_actions=load_rl_cfg(task_id).clip_actions,
    )

    checkpoint = REPO_ROOT / policy_entry.container_checkpoint
    policy = load_ppo_teacher(checkpoint, device=device)
    policy.eval()

    env.seed(args.seed)
    observation, _ = env.reset()
    n_steps = max(1, int(round(args.seconds / float(base_env.step_dt))))
    stride = max(1, round((1.0 / float(base_env.step_dt)) / args.fps))
    falls = 0
    frames = 0
    actual_vx: list[float] = []
    cumulative_distance = 0.0
    output.parent.mkdir(parents=True, exist_ok=True)

    with imageio.get_writer(output, fps=args.fps, macro_block_size=1) as writer:
        for step in range(n_steps):
            actor_observation = _actor_observation(observation)
            if not torch.isfinite(actor_observation).all():
                raise FloatingPointError(f"non-finite actor observation for {policy_alias}")
            with torch.inference_mode():
                action = policy(actor_observation.to(device))
            if action.shape != (1, CONTRACT["action_dim"]):
                raise ValueError(f"policy returned unexpected shape {tuple(action.shape)}")
            if not torch.isfinite(action).all():
                raise FloatingPointError(f"non-finite action from {policy_alias}")
            x_before = float(base_env.scene["robot"].data.root_link_pos_w[0, 0].item())
            step_result = env.step(action)
            observation = step_result[0]
            done = bool(step_result[2][0].item())
            falls += int(_term(base_env, "fell_over"))
            x_after = float(base_env.scene["robot"].data.root_link_pos_w[0, 0].item())
            if not done:
                cumulative_distance += x_after - x_before
            vx = float(base_env.scene["robot"].data.root_link_lin_vel_b[0, 0].item())
            if not np.isfinite(vx):
                raise FloatingPointError("non-finite actual velocity")
            actual_vx.append(vx)
            if step % stride == 0:
                frame = base_env.render()
                if frame is None:
                    raise RuntimeError("environment returned no RGB frame")
                frame_array = np.asarray(frame)
                if frame_array.ndim != 3 or frame_array.shape[2] != 3 or frame_array.std() <= 1.0:
                    raise RuntimeError("recorded frame is blank or not RGB")
                writer.append_data(
                    _annotate(
                        frame_array,
                        policy=policy_alias,
                        role=policy_entry.role,
                        family=family,
                        actual_vx=vx,
                        seed=args.seed,
                        time_s=step * float(base_env.step_dt),
                    )
                )
                frames += 1

    if frames == 0:
        raise RuntimeError("no frames were recorded")
    metadata = {
        "schema_version": 1,
        "policy_alias": policy_alias,
        "policy_role": policy_entry.role,
        "checkpoint_relative_path": policy_entry.container_checkpoint,
        "checkpoint_sha256": policy_entry.sha256,
        "task": task_id,
        "terrain_family": family,
        "seed": args.seed,
        "command": COMMAND,
        "requested_duration_s": args.seconds,
        "duration_s": frames / args.fps,
        "steps": n_steps,
        "control_frequency_hz": 1.0 / float(base_env.step_dt),
        "step_dt_s": float(base_env.step_dt),
        "render_frequency_hz": args.fps,
        "frames": frames,
        "video_width": args.width,
        "video_height": args.height,
        "camera": terrain_metadata["camera"],
        "terrain_config_fingerprint": terrain_metadata["fingerprint"],
        "terrain_config": terrain_metadata["config"],
        "falls": falls,
        "distance_m": cumulative_distance,
        "mean_actual_vx": float(np.mean(actual_vx)),
        "parent_commit": git_commit(REPO_ROOT),
        "unitree_rl_mjlab_commit": git_commit(REPO_ROOT / "unitree_rl_mjlab"),
        "command_line": " ".join(sys.argv),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    base_env.close()
    print(
        f"[comparison] {policy_alias} {family}: {output} "
        f"frames={frames} falls={falls} distance={cumulative_distance:.2f}m",
        flush=True,
    )
    return metadata


def _identity(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: metadata[key]
        for key in (
            "task",
            "terrain_family",
            "seed",
            "command",
            "requested_duration_s",
            "steps",
            "control_frequency_hz",
            "step_dt_s",
            "render_frequency_hz",
            "video_width",
            "video_height",
            "camera",
            "terrain_config_fingerprint",
            "terrain_config",
        )
    }


def main() -> None:
    args = _parser().parse_args()
    _patch_large_renderer()
    families = tuple(FAMILY_TASKS) if args.family == "all" else (args.family,)
    output_root = Path(args.out_dir) / f"seed_{args.seed:04d}"
    summary: dict[str, Any] = {
        "schema_version": 1,
        "seed": args.seed,
        "requested_seconds": args.seconds,
        "families": {},
        "command_line": " ".join(sys.argv),
    }
    for family in families:
        specialist = _run_clip(
            args,
            family,
            FAMILY_ALIASES[family],
            output_root / f"{family}_specialist.mp4",
        )
        generalist = _run_clip(
            args,
            family,
            "teacher-v2",
            output_root / f"{family}_teacher_v2.mp4",
        )
        summary["families"][family] = {
            "specialist": specialist,
            "teacher_v2": generalist,
            "matched_identity": _identity(specialist) == _identity(generalist),
        }
        if not summary["families"][family]["matched_identity"]:
            raise RuntimeError(f"matched comparison identity mismatch for {family}")
    summary_path = output_root / "matrix_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[comparison] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
