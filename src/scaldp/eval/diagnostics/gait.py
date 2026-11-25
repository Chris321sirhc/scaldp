"""Live gait collection: per-step robot state during the stratified_v2 evaluation.

``record`` runs ``CTrudiMjlabRunner.evaluate`` with exactly one condition,
``stratified_v2`` at the requested rows, and taps two points without changing
either: the actor's output (the env-space action, the thing the box bounds) and
the evaluation environment's ``step`` (the robot state the action produced).
Moved unchanged from ``scaldp.analysis.gait_probe``, which keeps the offline
``summarize`` and still accepts ``record`` with the same flags by delegating here.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from scaldp.tasks import get_robot_spec

REPO_ROOT = Path(__file__).resolve().parents[4]
FOOT_BODIES = get_robot_spec("g1").foot_bodies


def _unwrapped(env):
    """The mjlab env behind the wrapper chain (same walk as _action_term_scale)."""
    node, seen = env, set()
    while node is not None and id(node) not in seen:
        if hasattr(node, "scene"):
            return node
        seen.add(id(node))
        node = getattr(node, "env", None) or getattr(node, "unwrapped", None)
    raise RuntimeError("no mjlab scene behind the evaluation env wrapper chain")


class _StateTap:
    """Wraps one evaluation env's ``step`` and stores the state after each step."""

    def __init__(self, env, action_names: list[str]) -> None:
        import torch

        self.env = env
        base = _unwrapped(env)
        self.robot = base.scene["robot"]
        self.sensor = base.scene.sensors["feet_ground_contact"]
        self.command = base.command_manager.get_term("twist")
        joint_names = list(self.robot.joint_names)
        self.joint_idx = torch.tensor([joint_names.index(n) for n in action_names])
        body_names = list(self.robot.body_names)
        self.foot_idx = torch.tensor([body_names.index(n) for n in FOOT_BODIES])
        geom_names = list(self.robot.geom_names)
        self.geom_labels = [
            f"{side}_foot{i}_collision"
            for side in ("left", "right")
            for i in range(1, 8)
        ]
        self.geom_idx = torch.tensor(
            [
                next(k for k, g in enumerate(geom_names) if g.endswith(label))
                for label in self.geom_labels
            ]
        )
        self.frames: list[dict[str, Any]] = []
        original = env.step

        def step(action):
            out = original(action)
            self._capture(action, out)
            return out

        env.step = step

    def _capture(self, action, out) -> None:
        import torch

        data = self.robot.data
        n = action.shape[0]
        terminated, truncated = out[3], out[4]
        sensor = self.sensor.data
        found = sensor.found.reshape(n, 2, -1)[..., 0]
        force = sensor.force.reshape(n, 2, -1)[..., :3]
        frame = {
            "action": action,
            "joint_pos": data.joint_pos[:, self.joint_idx],
            "joint_vel": data.joint_vel[:, self.joint_idx],
            "root_pos": data.root_link_pos_w,
            "root_quat": data.root_link_quat_w,
            "root_lin_vel_b": data.root_link_lin_vel_b,
            "root_ang_vel_b": data.root_link_ang_vel_b,
            "foot_pos": data.body_link_pos_w[:, self.foot_idx],
            "foot_quat": data.body_link_quat_w[:, self.foot_idx],
            "geom_pos": data.geom_pos_w[:, self.geom_idx],
            "contact_found": found,
            "contact_force": force,
            "command": self.command.command[:, :3],
            "done": (terminated.bool() | truncated.bool()).reshape(n),
            "terminated": terminated.bool().reshape(n),
        }
        self.frames.append(
            {
                k: v.detach()
                .to("cpu", torch.float32 if v.dtype != torch.bool else torch.bool)
                .numpy()
                for k, v in frame.items()
            }
        )


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 -- provenance is best effort inside the container
        return "unknown"


def record(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from scaldp.training_eval.diagnostic_policy import _action_term_scale, build_policy
    from eval_ppo_reference import _TeacherTrainer
    import scaldp.envs.mjlab as _mjlab
    from scaldp.envs.mjlab import build_mjlab_env
    from scaldp.runs.runner import CTrudiMjlabRunner
    from scaldp.envs.stratified import STRATIFIED_EVALUATION_PROFILE

    policy = build_policy(args.policy, args.device, args.family, args.task)
    config = policy.config
    config["evaluation"]["conditions"] = [STRATIFIED_EVALUATION_PROFILE]
    config["evaluation"]["stratified_rows"] = list(args.rows)

    # The step tap sees the env-space action, so neither actor needs wrapping. A PPO
    # teacher gets the same unclipped stand-in trainer eval_ppo_reference.py uses.
    trainer = (
        policy.trainer if policy.is_diffusion else _TeacherTrainer(policy.forward, None)
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_mjlab_env(policy.task_id, 1, args.device, int(config["seed"]))
    taps: list[_StateTap] = []
    original_builder = _mjlab.build_mjlab_env
    try:
        scale, offset, action_names = _action_term_scale(env, 29, args.device)

        def tapped_builder(*call_args, **call_kwargs):
            built = original_builder(*call_args, **call_kwargs)
            taps.append(_StateTap(built, action_names))
            return built

        # R9 retained: scaldp.envs.mjlab.build_mjlab_env only in record. Intercept only the existing
        # environment factory for this explicit diagnostic and preserve its restoration path. Never
        # leave the replacement installed, expand task/teacher loading at import time, or change the
        # rollout protocol.
        _mjlab.build_mjlab_env = tapped_builder
        runner_dir = out_dir / f"{args.tag}-runner"
        runner_dir.mkdir(exist_ok=True)
        runner = CTrudiMjlabRunner(env, config, runner_dir, REPO_ROOT)
        runner.trainer = trainer
        evaluation = runner.evaluate(args.episodes)
    finally:
        # R9 retained: scaldp.envs.mjlab.build_mjlab_env only in record. Intercept only the existing
        # environment factory for this explicit diagnostic and preserve its restoration path. Never
        # leave the replacement installed, expand task/teacher loading at import time, or change the
        # rollout protocol.
        _mjlab.build_mjlab_env = original_builder
        env.close()

    if len(taps) != len(args.rows):
        raise RuntimeError(
            f"expected {len(args.rows)} evaluation envs, tapped {len(taps)}"
        )
    for row, tap in zip(args.rows, taps):
        stacked = {k: np.stack([f[k] for f in tap.frames]) for k in tap.frames[0]}
        np.savez_compressed(out_dir / f"{args.tag}-row{row}.npz", **stacked)
    meta = {
        "tag": args.tag,
        "policy_spec": args.policy,
        **policy.provenance(),
        "task_id": policy.task_id,
        "rows": list(args.rows),
        "episodes": args.episodes,
        "sampler": config["evaluation"].get("sampler"),
        "terrain_seed": int(config["evaluation"]["terrain_seed"]),
        "command_seed": int(config["evaluation"]["command_seed"]),
        "action_names": action_names,
        "action_scale": scale.tolist(),
        "action_offset": offset.tolist(),
        "geom_labels": taps[0].geom_labels,
        "box": (config.get("diffusion") or {}).get("action_bounds"),
        "evaluation": {
            k: v for k, v in evaluation.items() if "episodes_detail" not in k
        },
        "code_commit": _git_head(),
        "invocation": " ".join(sys.argv),
    }
    (out_dir / f"{args.tag}-meta.json").write_text(
        json.dumps(meta, indent=2, default=float) + "\n"
    )
    print(
        f"[gait_probe] {args.tag}: wrote {len(taps)} row recording(s) to {out_dir}",
        flush=True,
    )
