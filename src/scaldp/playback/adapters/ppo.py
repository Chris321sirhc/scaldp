"""The ppo family: view a PPO expert with Viser, optionally under C-TruDi's action bound.

Same env construction, same play config, same teleop GUI as the trudi family
(`viewers/trudi.py`), so an expert and a C-TruDi checkpoint seen side by side
differ only in the policy. Playing the expert through unitree's own
scripts/play.py instead would change several things at once.

``--clip 1.0`` reproduces the measurement in
docs/stale/trudi-week-plan.md 5a (archived 2026-08-17): the diffusion actor is tanh-bounded to
(-1, 1) while the experts emit |a| up to 17-53, and clipping an expert to that
range drops it to roughly where C-TruDi@512 sits.

Moved from `scripts/view_ppo_viser.py` (Batch F1); `--terrain` became the
specialist family names on `view.py --family` (stairs/slopes/rough/waves) and
`--checkpoint` became `--ckpt`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scaldp.playback.shared import (
    REPO_ROOT,
    TeleopCfg,
    _patch_velocity_gui,
    hold_command,
    make_play_env,
    play_env_cfg,
    teleop_banner,
    unwrap_actor_obs,
)


def resolve_robot(args: argparse.Namespace) -> str:
    from scaldp.tasks import get_task_spec

    explicit = getattr(args, "robot", None)
    inferred = get_task_spec(args.task).robot if args.task else None
    if explicit is not None and inferred is not None and explicit != inferred:
        raise SystemExit(
            f"--robot {explicit} conflicts with task robot {inferred}: {args.task}"
        )
    return explicit or inferred or "g1"


def specialist_record(robot: str, family: str, repo_root: Path):
    # R9 retained: scaldp.supervision.manifests.canonical_family,
    # scaldp.supervision.manifests.load_teacher_records_for_robot only. Playback may read and verify
    # this manifest only. Never load a teacher, trainer or managed evaluator through this reader
    # edge, or import runs lifecycle.
    from scaldp.supervision.manifests import (
        canonical_family,
        load_teacher_records_for_robot,
    )
    from scaldp.tasks import get_task_spec

    records = load_teacher_records_for_robot(robot, repo_root)
    matches = [
        record
        for record in records.values()
        if get_task_spec(record.task_id).family == canonical_family(family)
    ]
    if len(matches) != 1:
        raise SystemExit(
            f"{robot} manifest has {len(matches)} experts for family {family}"
        )
    return matches[0]


def _resolve_checkpoint(args: argparse.Namespace, specialist: str | None) -> Path:
    """The explicit --ckpt, else the manifest record for the specialist family or task."""
    robot = resolve_robot(args)
    if args.ckpt:
        if not args.task:
            raise SystemExit("--ckpt needs an explicit --task id; nothing records it")
        return Path(args.ckpt)

    # R9 retained: scaldp.supervision.manifests.load_teacher_records_for_robot,
    # scaldp.supervision.manifests.verify_record only. Playback may read and verify this manifest
    # only. Never load a teacher, trainer or managed evaluator through this reader edge, or import
    # runs lifecycle.
    from scaldp.supervision.manifests import (
        load_teacher_records_for_robot,
        verify_record,
    )

    if specialist is not None:
        record = specialist_record(robot, specialist, REPO_ROOT)
    else:
        if not args.task:
            raise SystemExit(
                "pass --task, --ckpt, or pick a specialist with "
                "--family stairs|slopes|rough|waves"
            )
        # The task's robot owns the manifest (RobotSpec.teacher_manifest): the
        # G1 specialist set for a G1 task, the Go2 expert for a Go2 task (H-E29),
        # so `--task Unitree-Go2-Stairs-G1Cmd` resolves its own teacher.
        records = load_teacher_records_for_robot(robot, REPO_ROOT)
        matches = [k for k, v in records.items() if v.task_id == args.task]
        if len(matches) != 1:
            raise SystemExit(
                f"pass a specialist --family: {args.task} maps to {matches or 'no expert'}"
            )
        specialist = matches[0]
        record = records[specialist]
    # The manifest is authoritative for WHICH environment a specialist belongs in;
    # defaulting the task to it keeps `--family waves` from silently viewing the
    # waves expert on stairs. An explicit task id still wins.
    if args.task and args.task != record.task_id:
        raise SystemExit(f"specialist task mismatch: {args.task} != {record.task_id}")
    if not args.task:
        args.task = record.task_id
    return verify_record(record, REPO_ROOT)


def main(args: argparse.Namespace, specialist: str | None = None) -> None:
    checkpoint = _resolve_checkpoint(args, specialist)
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint missing: {checkpoint}")

    teleop = TeleopCfg(
        lin_x=args.lin_x,
        ang_z=args.ang_z,
        lateral_max=args.lateral_max,
        hotkeys=not args.no_teleop,
    )

    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    import torch
    import viser
    from mjlab.viewer import ViserPlayViewer

    from scaldp.tasks import teacher_contract_for_task
    from scaldp.inference.adapters.ppo import load_ppo_actor

    # Gate the checkpoint against its task's robot pair (g1 285->29, go2
    # 234->12), not the loader's G1 default: an explicit Go2 checkpoint must be
    # loadable here, and a contract mismatch still fails loudly.
    teacher = load_ppo_actor(
        checkpoint,
        device=args.device,
        expected_contract=teacher_contract_for_task(args.task),
    )

    env_config = play_env_cfg(args.task)
    if args.hold_command:
        hold_command(env_config, args.hold_lin_x, args.hold_ang_z)
    env = make_play_env(args.task, args.device, env_config)

    class Policy:
        def __call__(self, observation: torch.Tensor) -> torch.Tensor:
            with torch.inference_mode():
                # FrozenPpoTeacher normalizes internally; do not normalize twice.
                action = teacher(unwrap_actor_obs(observation).to(args.device))
                if args.clip is not None:
                    action = action.clamp(-args.clip, args.clip)
                return action

    _patch_velocity_gui(teleop)
    server = viser.ViserServer(port=args.port)
    label = f"ppo/{checkpoint.parent.name}" + (
        f" clipped +/-{args.clip:g}" if args.clip else ""
    )
    print(f"[{label}] Viser: http://localhost:{args.port}", flush=True)
    for line in teleop_banner("ppo", teleop):
        print(line, flush=True)
    if args.clip:
        print(
            f"[ppo] actions clipped to +/-{args.clip:g} — this is the C-TruDi action bound, "
            "not how the expert was trained",
            flush=True,
        )
    ViserPlayViewer(env, Policy(), viser_server=server).run()
    env.close()
