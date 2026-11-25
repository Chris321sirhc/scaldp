#!/usr/bin/env python3
"""Record the same simulator-ground-truth oracle PPO router used by Viser."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]

from ppo_router_demo import (  # noqa: E402
    CONTRACT,
    FAMILY_ALIASES,
    git_commit,
    resolve_ppo_alias,
)
from view_ppo_oracle_router import (  # noqa: E402
    _patch_large_renderer,
    _root_xy,
    build_oracle_runtime,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default="logs/ppo_router_demo/oracle")
    return parser


def _annotate(frame: Any, *, family: str, alias: str, tile: Any, actual_vx: float, time_s: float) -> Any:
    import numpy as np
    from PIL import Image, ImageDraw

    image = Image.fromarray(np.asarray(frame).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    tile_text = "unknown" if tile is None else f"row {tile.row} / col {tile.col}"
    lines = (
        "ORACLE PPO ROUTER | simulator tile, not learned prediction",
        f"route: {family} ({alias})    tile: {tile_text}",
        f"cmd vx: +0.60    actual vx: {actual_vx:+.2f}    t: {time_s:.2f}s",
    )
    draw.rectangle((8, 8, 760, 78), fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text((16, 14 + index * 20), line, fill=(255, 255, 255))
    return np.asarray(image)


def main() -> None:
    args = _parser().parse_args()
    if args.seconds <= 0.0 or args.fps <= 0:
        raise ValueError("seconds and fps must be positive")
    _patch_large_renderer()
    import imageio.v2 as imageio
    import numpy as np
    import torch

    runtime = build_oracle_runtime(args, render_mode="rgb_array")
    env = runtime["env"]
    base_env = runtime["base_env"]
    dispatcher = runtime["dispatcher"]
    observation = runtime["observation"]
    n_steps = max(1, int(round(args.seconds / float(base_env.step_dt))))
    stride = max(1, round((1.0 / float(base_env.step_dt)) / args.fps))
    output = Path(args.out_dir) / f"seed_{args.seed:04d}" / "oracle_router.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    route_counts: Counter[str] = Counter()
    actual_vx: list[float] = []
    falls = 0
    frames = 0
    cumulative_distance = 0.0
    previous_x = float(base_env.scene["robot"].data.root_link_pos_w[0, 0].item())

    with imageio.get_writer(output, fps=args.fps, macro_block_size=1) as writer:
        for step in range(n_steps):
            action = dispatcher(observation, _root_xy(base_env))
            if action.shape != (1, CONTRACT["action_dim"]):
                raise ValueError(f"oracle action shape is {tuple(action.shape)}")
            if not torch.isfinite(action).all():
                raise FloatingPointError("oracle recorder produced a non-finite action")
            family = dispatcher.route[0]
            alias = dispatcher.route_alias[0]
            route_counts[family or "unknown"] += 1
            result = env.step(action)
            observation = result[0]
            done = bool(result[2][0].item())
            current_x = float(base_env.scene["robot"].data.root_link_pos_w[0, 0].item())
            if not done:
                cumulative_distance += current_x - previous_x
            previous_x = current_x
            try:
                falls += int(bool(base_env.termination_manager.get_term("fell_over")[0]))
            except Exception:
                pass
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
                    raise RuntimeError("recorded oracle frame is blank or not RGB")
                writer.append_data(
                    _annotate(
                        frame_array,
                        family=family or "unknown",
                        alias=alias or "unknown",
                        tile=dispatcher.tile[0],
                        actual_vx=vx,
                        time_s=step * float(base_env.step_dt),
                    )
                )
                frames += 1

    if dispatcher.stop_requested:
        raise RuntimeError(dispatcher.stop_reason or "oracle router stopped")
    manifest = runtime["manifest"]
    checkpoint_provenance = {
        family: {
            "alias": FAMILY_ALIASES[family],
            "path": resolve_ppo_alias(FAMILY_ALIASES[family], manifest).container_checkpoint,
            "sha256": resolve_ppo_alias(FAMILY_ALIASES[family], manifest).sha256,
        }
        for family in FAMILY_ALIASES
    }
    route_sequence: list[dict[str, Any]] = []
    switch_timestamps: list[float] = []
    for entry in dispatcher.route_log:
        if not route_sequence or route_sequence[-1]["family"] != entry["family"]:
            route_sequence.append(
                {
                    "family": entry["family"],
                    "policy_alias": entry["policy_alias"],
                    "row": entry["row"],
                    "col": entry["col"],
                    "step": entry["step"],
                    "time_s": entry["step"] * float(base_env.step_dt),
                }
            )
        if entry["switched"]:
            switch_timestamps.append(entry["step"] * float(base_env.step_dt))
    metadata = {
        "schema_version": 1,
        "oracle": True,
        "source": "simulator ground-truth terrain tile; not learned prediction",
        "policy_alias": "oracle-router",
        "policy_role": "oracle_hard_switch",
        "task": "Unitree-G1-Rough",
        "seed": args.seed,
        "requested_duration_s": args.seconds,
        "duration_s": frames / args.fps,
        "steps": n_steps,
        "frames": frames,
        "control_frequency_hz": 1.0 / float(base_env.step_dt),
        "step_dt_s": float(base_env.step_dt),
        "render_frequency_hz": args.fps,
        "video_width": args.width,
        "video_height": args.height,
        "camera": {
            "width": args.width,
            "height": args.height,
            "distance": float(runtime["cfg"].viewer.distance),
            "elevation": float(runtime["cfg"].viewer.elevation),
            "azimuth": float(runtime["cfg"].viewer.azimuth),
        },
        "command": {"vx": 0.6, "vy": 0.0, "yaw": 0.0},
        "terrain_config_fingerprint": runtime["terrain_hash"],
        "terrain_config": runtime["terrain_payload"],
        "ordered_column_map": [column.__dict__ for column in runtime["column_map"]],
        "checkpoint_provenance": checkpoint_provenance,
        "route_sequence": route_sequence,
        "switch_timestamps_s": switch_timestamps,
        "switch_count": dispatcher.switch_count,
        "time_per_family_s": {
            family: route_counts.get(family, 0) * float(base_env.step_dt)
            for family in ("rough", "slopes", "stairs", "waves")
        },
        "falls": falls,
        "distance_m": cumulative_distance,
        "mean_actual_vx": float(np.mean(actual_vx)),
        "parent_commit": git_commit(REPO_ROOT),
        "unitree_rl_mjlab_commit": git_commit(REPO_ROOT / "unitree_rl_mjlab"),
        "command_line": " ".join(sys.argv),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    base_env.close()
    print(f"[oracle] wrote {output} and {output.with_suffix('.json')}", flush=True)


if __name__ == "__main__":
    main()
