#!/usr/bin/env python
"""Gate G's smoke test (hub ADR 2026-09-23 "Candidate A teacher target").

The teacher runs through the TruDi environment wrapper -- the same
`trudi.envs.mjlab.build_mjlab_env` adapter, gate G and action term a Candidate-A run
uses -- and must still walk. It also records the teacher's action statistics
against the student's box: how often each joint's command leaves the box and how
often a projection margin ``delta`` would clip it, which is the evidence the
per-box ``delta`` choice rests on.

Pass rule: the teacher's mean return over the fixed-seed episodes reaches
``--min-return`` (default 40, i.e. 80% of the ~50 the Ant-Flat PPO seeds score under
the shared evaluator, `docs/current/ant-trudi-vs-ppo.md`). The run exits non-zero
when the teacher does not walk or when gate G refuses it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[4]

from scaldp.config import load_config  # noqa: E402
from scaldp.supervision.guided_kd import TeacherGate, resolve_guided_config  # noqa: E402
from scaldp.config_guided import parse_guided_settings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs/trudi/candidate_a_ant_flat_kd.yaml"),
    )
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-return", type=float, default=40.0)
    parser.add_argument(
        "--deltas", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1]
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    sys.path[:0] = [
        str(REPO_ROOT / "src"),
        str(REPO_ROOT),
        str(REPO_ROOT / "unitree_rl_mjlab"),
    ]
    os.environ.setdefault("MUJOCO_GL", "egl")

    from scaldp.envs.mjlab import build_mjlab_env  # noqa: PLC0415

    config = load_config(args.config)
    resolution = resolve_guided_config(config, args.teacher)
    settings = parse_guided_settings(config)
    contract = config["contract"]
    env = build_mjlab_env(
        config["task_id"],
        args.episodes,
        args.device,
        args.seed,
        play=True,
        curriculum=None,
        capture_twist_snapshot=False,
        expected_contract=(
            int(contract["actor_observation_dim"]),
            int(contract["critic_observation_dim"]),
            int(contract["action_dim"]),
        ),
        expected_step_dt=1.0 / float(contract["control_frequency_hz"]),
        trudi_config=config,
    )
    gate = TeacherGate(
        settings,
        task_id=config["task_id"],
        terrain_family=config["terrain_family"],
        actor_observation_dim=int(contract["actor_observation_dim"]),
        device=args.device,
    )
    action_contract = gate.validate_environment(env)
    bounds = config["diffusion"]["action_bounds"]
    center = torch.tensor(bounds["b"], dtype=torch.float32, device=args.device)
    half = torch.tensor(bounds["c"], dtype=torch.float32, device=args.device)

    max_steps = int(config["evaluation"]["max_episode_steps"])
    actor_raw, _ = env.reset()
    pending = torch.ones(args.episodes, dtype=torch.bool, device=args.device)
    running = torch.zeros(args.episodes, device=args.device)
    steps = torch.zeros(args.episodes, device=args.device)
    returns: list[float | None] = [None] * args.episodes
    lengths: list[float | None] = [None] * args.episodes
    terminated_by_env: list[int | None] = [None] * args.episodes
    rows = 0
    outside = torch.zeros(len(bounds["b"]), device=args.device)
    clipped = {
        delta: torch.zeros(len(bounds["b"]), device=args.device)
        for delta in args.deltas
    }
    ratio_abs_sum = torch.zeros(len(bounds["b"]), device=args.device)
    with torch.no_grad():
        while bool(pending.any()):
            action = gate.query(actor_raw)
            ratio = ((action - center) / half)[pending]
            rows += int(ratio.shape[0])
            outside += (ratio.abs() > 1.0).float().sum(dim=0)
            ratio_abs_sum += ratio.abs().sum(dim=0)
            for delta in args.deltas:
                clipped[delta] += (ratio.abs() > 1.0 - delta).float().sum(dim=0)
            actor_raw, _, reward, terminated, truncated, _ = env.step(action)
            running += torch.where(pending, reward, torch.zeros_like(reward))
            steps += pending.float()
            done = pending & (terminated | truncated | (steps >= max_steps))
            for env_id in done.nonzero(as_tuple=False).flatten().tolist():
                returns[env_id] = float(running[env_id])
                lengths[env_id] = float(steps[env_id])
                terminated_by_env[env_id] = int(terminated[env_id])
            pending &= ~done
    env.close()
    completed = [value for value in returns if value is not None]
    joints = list(settings.teacher.joint_order)
    mean_return = sum(completed) / len(completed)
    report = {
        "check": "gate G teacher-walks smoke (hub ADR 2026-09-23)",
        "teacher": resolution["teacher"],
        "task": config["task_id"],
        "episodes": len(completed),
        "env_seed": args.seed,
        "max_episode_steps": max_steps,
        "action_contract": {
            key: action_contract[key]
            for key in ("joint_order", "scale", "offset", "sha256")
        },
        "return_mean": mean_return,
        "return_min": min(completed),
        "episode_length_mean": sum(lengths) / len(lengths),
        "terminated_fraction": sum(terminated_by_env) / len(terminated_by_env),
        "min_return": args.min_return,
        "passed": mean_return >= args.min_return,
        "teacher_box_statistics": {
            "rows": rows,
            "outside_box_rate": {
                j: float(outside[i]) / rows for i, j in enumerate(joints)
            },
            "abs_ratio_mean": {
                j: float(ratio_abs_sum[i]) / rows for i, j in enumerate(joints)
            },
            "projection_rate_by_delta": {
                str(delta): {j: float(values[i]) / rows for i, j in enumerate(joints)}
                for delta, values in clipped.items()
            },
            "projection_rate_by_delta_overall": {
                str(delta): float(values.sum()) / (rows * len(joints))
                for delta, values in clipped.items()
            },
        },
        "smoothing_std": resolution.get("smoothing_std"),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "teacher_box_statistics"}, indent=2
        )
    )
    print(
        json.dumps(report["teacher_box_statistics"]["projection_rate_by_delta_overall"])
    )
    if not report["passed"]:
        raise SystemExit(
            f"teacher does not walk: return {mean_return:.2f} < {args.min_return}"
        )


if __name__ == "__main__":
    main()
