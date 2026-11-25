#!/usr/bin/env python
"""Measure the Go2 recipe A teacher's action demand for the teacherbox (H-E32).

The scratch-wrapper pattern of the 2026-09-14 G1 measurement
(``docs/reports/2026-09-14-teacher-demand-vs-action-box/README.md``): the
action-distribution probe's ``Recorder`` and ``action_statistics`` code driven
unchanged over ONE evaluation condition per process, under
``CTrudiMjlabRunner.evaluate`` -- the same protocol the evaluation records came
from. One process per condition keeps each measurement file's action stream on a
single rollout, so its SHA-256 says which rollout it describes.

Two modes:

``(default)``
    The teacher's raw actions, unclipped. This is the demand the teacherbox
    rule pools (per-joint signed p1/p99, min p1, max p99 across conditions).

``--box-record``
    The teacher's raw action re-expressed in box coordinates,
    ``(a - b) / c``, passed through unclipped to the recorder and clipped to
    +-1 afterwards (the recorder's own contract). The recorded stream is then
    the new task's pre-clip action, so ``binding_fraction`` IS the saturation
    of the teacherbox mapping, and the rollout runs on ``--task``, which folds
    the same box into the env action term. This is the "teacher inside the box"
    fit check.

Per-family measurement (H-E54): ``--terrain-key`` selects which manifest record
supplies the teacher and ``--config`` the family's evaluation overlay; together
with ``--task`` they point one process at one expert on its own terrain. The
stairs family keeps the original defaults. ``--save-actions`` additionally dumps
the full stacked action stream and the per-episode lengths next to the report
(``<condition>_actions.npz``), gitignored local evidence that lets an exact
outside-box rate be recomputed later without re-running the rollout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scripts.tools.action_distribution import (  # noqa: E402
    Recorder,
    _ProbeActor,
    _ProbeTrainer,
    action_statistics,
)
from scaldp.training_eval.diagnostic_policy import _action_term_scale  # noqa: E402
from scaldp.config import load_config, sha256  # noqa: E402
from scaldp.supervision.manifests import (  # noqa: E402
    canonical_family,
    load_teacher_records,
    load_teacher_records_for_robot,
)

# The Go2 recipe A overlay: task id, the measured 234/261/12 @ 50 Hz contract,
# and the evaluation condition set. The condition this process measures is
# narrowed onto the config below; nothing in the file is edited.
CONFIG = "configs/trudi/go2/stairs_g1cmd.yaml"
TERRAIN_KEY = "go2_stairs_g1cmd"
CONDITIONS = ("play_headline", "training_bridge")
# O6M (H-E68): the stairs depth PPO is no manifest expert. Its checkpoint and pin
# come from the command line, its overlay carries the schema-2 contract.
DEPTH_CONFIG = "configs/trudi/go2/stairs_g1cmd_depth.yaml"


def _load_teacher(
    device: str,
    terrain_key: str = TERRAIN_KEY,
    *,
    manifest: Path | None = None,
    expected_contract: tuple[int, int] = (234, 12),
    expected_task: str | None = None,
):
    """The manifest's Go2 recipe A teacher (H-E29 cell 4), gated on the robot's contract."""
    from scaldp.supervision.ppo import load_ppo_teacher

    records = (
        load_teacher_records(manifest, require_all_families=False)
        if manifest is not None
        else load_teacher_records_for_robot("go2", REPO_ROOT)
    )
    record = records[canonical_family(terrain_key)]
    if expected_task is not None and record.task_id != expected_task:
        raise SystemExit(
            f"teacher task mismatch: {record.task_id} != {expected_task}"
        )
    checkpoint = record.resolve(REPO_ROOT)
    if not checkpoint.exists():
        raise SystemExit(f"teacher artifact missing: {checkpoint}")
    digest = sha256(checkpoint)
    if digest != record.sha256:
        raise SystemExit(f"teacher hash mismatch: {digest} != {record.sha256}")
    teacher = load_ppo_teacher(
        checkpoint,
        device=device,
        expected_contract=expected_contract,
        normalizer_epsilon=record.normalizer_epsilon,
    )
    return teacher, record, checkpoint, digest


def _load_depth_teacher(checkpoint: Path | None, digest: str | None, task_id: str, device: str):
    """The native rsl_rl CNN depth PPO, played back as trained (H-E83): never FrozenPpoTeacher."""
    from scaldp.supervision.depth_teacher import load_depth_ppo_teacher

    if checkpoint is None or digest is None:
        raise SystemExit("a depth task needs --checkpoint and --checkpoint-sha256 (no manifest record)")
    if not checkpoint.exists():
        raise SystemExit(f"teacher artifact missing: {checkpoint}")
    # The loader refuses a wrong pin, a schema-2 stamp of another task and a strict-load mismatch.
    return load_depth_ppo_teacher(checkpoint, digest, task_id=task_id, device=device)


def _load_box_vectors(path: Path, action_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(b, c) of a committed derivation record, as float64 CPU tensors."""
    record = json.loads(path.read_text(encoding="utf-8"))
    bounds = record["action_bounds"]
    b = torch.tensor([float(value) for value in bounds["b"]], dtype=torch.float64)
    c = torch.tensor([float(value) for value in bounds["c"]], dtype=torch.float64)
    if b.numel() != action_dim or c.numel() != action_dim:
        raise SystemExit(f"{path}: box covers {b.numel()} joints, the contract is {action_dim}")
    return b, c


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Go2 teacher action demand, one condition per process")
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", default="Unitree-Go2-Stairs-G1Cmd")
    parser.add_argument("--config", help=f"evaluation overlay; default {CONFIG}, or {DEPTH_CONFIG} for a depth task")
    parser.add_argument("--checkpoint", type=Path, help="(depth task) native depth PPO checkpoint")
    parser.add_argument("--checkpoint-sha256", help="(depth task) its pinned SHA-256")
    parser.add_argument(
        "--teacher-manifest", type=Path,
        help="scan PPO manifest; required with --config for -FwdScan tasks",
    )
    parser.add_argument(
        "--terrain-key",
        default=TERRAIN_KEY,
        help="manifest family key that selects the teacher record (go2_<family>_g1cmd)",
    )
    parser.add_argument(
        "--save-actions",
        action="store_true",
        help="dump the full stacked action stream and episode lengths next to the report",
    )
    parser.add_argument(
        "--box-record",
        type=Path,
        help="committed derivation record whose b/c re-express the teacher's raw action in box coordinates",
    )
    args = parser.parse_args(argv)
    if "-FwdScan" in args.task and (
        args.teacher_manifest is None or args.config is None
    ):
        parser.error("-FwdScan requires --teacher-manifest and --config")
    from scaldp.tasks import get_task_spec

    depth = get_task_spec(args.task).camera_shape is not None
    args.config = args.config or (DEPTH_CONFIG if depth else CONFIG)

    config = load_config(REPO_ROOT / args.config)
    contract_block = config["contract"]
    action_dim = int(contract_block["action_dim"])
    config["task_id"] = args.task
    # One condition per process: the recorder cannot see which condition a step
    # belongs to, and a mixed stream would hash as one measurement of neither.
    config["evaluation"]["conditions"] = [args.condition]

    if depth:
        if args.teacher_manifest is not None:
            parser.error("--teacher-manifest selects a scan PPO, not a depth PPO")
        teacher = _load_depth_teacher(args.checkpoint, args.checkpoint_sha256, args.task, args.device)
        checkpoint, digest, task_as_trained = args.checkpoint, teacher.digest, args.task
        policy = "go2 stairs depth PPO (native rsl_rl CNNModel, trudi.supervision.depth_teacher)"
    else:
        manifest = args.teacher_manifest
        if manifest is not None and not manifest.is_absolute():
            manifest = REPO_ROOT / manifest
        teacher, record, checkpoint, digest = _load_teacher(
            args.device, args.terrain_key, manifest=manifest,
            expected_contract=(int(contract_block["actor_observation_dim"]), action_dim),
            expected_task=args.task if manifest is not None else None,
        )
        task_as_trained, policy = record.task_id, "go2 recipe A manifest teacher (H-E29 cell 4)"

    if args.box_record:
        b, c = _load_box_vectors(args.box_record, action_dim)
        b = b.to(args.device)
        c = c.to(args.device)

        def forward(observation: torch.Tensor) -> torch.Tensor:
            raw = teacher(observation).to(torch.float64)
            return ((raw - b) / c).to(torch.float32)

        # The recorder stores the PRE-clip action and applies this clip to the
        # stream the env sees: box coordinates are recorded raw, +-1 is applied.
        clip = 1.0
        mode = "teacherbox"
    else:
        forward = teacher
        clip = None
        mode = "raw"

    recorder = Recorder(action_dim=action_dim, clip=clip, obs_cap=0)
    actor = _ProbeActor(forward, recorder, diffusion=False)
    trainer = _ProbeTrainer(actor, lambda raw: raw, recorder)

    from scaldp.envs.mjlab import build_mjlab_env
    from scaldp.runs.runner import CTrudiMjlabRunner

    runner_kwargs: dict[str, Any] = {
        "expected_contract": (
            int(contract_block["actor_observation_dim"]),
            int(contract_block["critic_observation_dim"]),
            action_dim,
        ),
        "expected_step_dt": 1.0 / int(contract_block["control_frequency_hz"]),
    }
    env = build_mjlab_env(
        config["task_id"], 1, args.device, config["seed"], **runner_kwargs,
        trudi_config=config,
    )
    try:
        scale, offset, joint_names = _action_term_scale(env, action_dim, args.device)
        out_dir = Path(args.output).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        runner = CTrudiMjlabRunner(env, config, out_dir, REPO_ROOT, **runner_kwargs)
        runner.trainer = trainer
        evaluation = runner.evaluate(args.episodes)
    finally:
        env.close()

    # Bridged conditions prefix every key with the condition name.
    lengths = evaluation[f"{args.condition}/episodes_detail"]["length"]
    actions = recorder.stacked_actions()
    statistics = action_statistics(actions, lengths, clip, scale, offset, joint_names)

    if args.save_actions:
        # The raw stream the statistics summarize, gitignored like the report
        # itself. Exact outside-box rates recompute from this without a rerun.
        actions_path = args.output.with_name(f"{args.condition}_actions.npz")
        np.savez_compressed(
            actions_path,
            actions=actions.numpy(),
            lengths=np.asarray(lengths, dtype=np.float32),
            joint_names=np.asarray(joint_names),
        )
        print(f"[go2-teacher-demand] wrote {actions_path}", flush=True)

    report: dict[str, Any] = {
        "mode": mode,
        "task_id": args.task,
        "condition": args.condition,
        "episodes": args.episodes,
        "clip": clip,
        "box_record": str(args.box_record) if args.box_record else None,
        "policy": policy,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "task_id_as_trained": task_as_trained,
        "teacher_normalization": getattr(teacher, "normalization", None),
        "teacher_manifest": str(args.teacher_manifest) if args.teacher_manifest else None,
        "teacher_manifest_sha256": sha256(manifest) if not depth and manifest else None,
        "measurement_config": str(args.config),
        "measurement_config_sha256": sha256(REPO_ROOT / args.config),
        "fall_rate": evaluation[f"{args.condition}/fall_rate"],
        "episode_length_mean": evaluation[f"{args.condition}/episode_length_mean"],
        "return_mean": evaluation[f"{args.condition}/return_mean"],
        "return_std": evaluation[f"{args.condition}/return_std"],
        "terminated_fraction": evaluation[f"{args.condition}/terminated_fraction"],
        "episodes_detail": evaluation[f"{args.condition}/episodes_detail"],
        "action_statistics": statistics,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[go2-teacher-demand] {args.condition} mode={mode} "
        f"return_mean={report['return_mean']:.3f} "
        f"max|a|={statistics['max_abs_action']:.3f} "
        f"any-dim-over-clip={statistics['fraction_steps_any_dim_over_clip']:.3f} "
        f"dim-steps-over-clip={statistics['fraction_dimsteps_over_clip']:.4f}",
        flush=True,
    )
    print(f"[go2-teacher-demand] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
