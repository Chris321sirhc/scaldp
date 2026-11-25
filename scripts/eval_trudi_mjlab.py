#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scaldp.runs import naming as kit_naming  # noqa: E402
from scaldp.config import (  # noqa: E402
    DEFAULT_QUALITATIVE_LEVEL_ROWS,
    PUBLIC_QUALITATIVE_PROFILES,
    QUALITATIVE_MEDIA_KEYS,
)
from scaldp.training_eval.latency import latency_report, measure_policy_latency  # noqa: E402
from scaldp.envs.mjlab import build_mjlab_env  # noqa: E402
from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint, sha256  # noqa: E402
from scaldp.runs.runner import CTrudiMjlabRunner  # noqa: E402
from scaldp.envs.stratified import STRATIFIED_EVALUATION_PROFILE  # noqa: E402
from scaldp.training_eval.publish import publish_evaluation_report, record_media_status  # noqa: E402
from scaldp.runs.telemetry import RunLogger, run_provenance, write_provenance  # noqa: E402
from scaldp.media.video import (  # noqa: E402
    qualitative_clip_filename,
    record_qualitative_clip,
    write_qualitative_media_manifest,
)


SUPPORTED_PROFILES = ("canonical_reverse_base", "forward_trajectory_kl_base")
_PHASE_MARKERS_ENV = "SCALDP_EVAL_PHASE_MARKERS"
_DEPLOYMENT_CLIP_SKIP_REASON = (
    "deployment clip intentionally skipped: KIT offscreen-render SIGABRT (7232412_0)"
)


def _phase_marker(name: str, state: str) -> None:
    if os.environ.get(_PHASE_MARKERS_ENV) == "1":
        print(f"[eval-phase] {name}:{state}", file=sys.stderr, flush=True)


def _requested_profile(cli_profile: str | None) -> str | None:
    env_profile = os.environ.get("PROFILE")
    if cli_profile and env_profile and cli_profile != env_profile:
        raise SystemExit(f"profile mismatch: --profile {cli_profile!r} != PROFILE={env_profile!r}")
    requested = cli_profile or env_profile
    if requested is not None and requested not in SUPPORTED_PROFILES:
        raise SystemExit(f"unsupported Base profile {requested!r}; choose from {SUPPORTED_PROFILES}")
    return requested


def _checkpoint_identity(payload: dict[str, Any]) -> tuple[str, int, bool]:
    format_version = int(payload.get("format_version", 1))
    profile = str(payload.get("profile") or f"legacy_reverse_v{format_version}")
    return profile, format_version, format_version in {1, 2}


def validate_depth_eval_schema(config: dict[str, Any], requested_task: str) -> None:
    from scaldp.tasks import get_task_spec

    training_task = config["task_id"]
    training = get_task_spec(training_task)
    requested = get_task_spec(requested_task)
    if training.camera_shape is None and requested.camera_shape is None:
        return
    if requested_task != training_task:
        raise SystemExit("state/depth evaluation transfer is unsupported")
    contract = config.get("contract") or {}
    if contract.get("camera_shape") != list(training.camera_shape or ()):
        raise SystemExit("checkpoint camera schema does not match the requested depth task")


def _difficulty_band(text: str) -> tuple[float, float]:
    """Parse `LOW:HIGH` (or a bare point) into an increasing band inside [0, 1].

    A row of the 10-row curriculum grid is a band, not a point: mjlab draws
    `difficulty = (row + U[0,1)) / num_rows` (`terrains/terrain_generator.py:266`), so
    row 0 is [0.0, 0.1). Pinning exactly 0.0 is degenerate -- pyramid stairs at
    difficulty 0 has zero step height and MuJoCo rejects the resulting geom.
    """
    parts = text.split(":")
    if len(parts) not in (1, 2):
        raise argparse.ArgumentTypeError(f"expected LOW:HIGH or a single value, got {text!r}")
    try:
        values = tuple(float(part) for part in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"difficulty band is not numeric: {text!r}") from None
    low, high = (values * 2)[:2] if len(values) == 1 else values
    if not 0.0 <= low <= high <= 1.0:
        raise argparse.ArgumentTypeError(
            f"difficulty band must satisfy 0 <= low <= high <= 1, got {text!r}"
        )
    return (low, high)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a C-TruDi mjlab checkpoint")
    parser.add_argument("task")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--profile", choices=SUPPORTED_PROFILES)
    parser.add_argument("--episodes", type=int, default=100)
    # TruDi evaluates with the deterministic probability-flow ODE (paper Fig. 4, right).
    parser.add_argument("--sampler", choices=("sde", "ode"), default="ode")
    parser.add_argument(
        "--difficulty",
        type=_difficulty_band,
        metavar="LOW:HIGH",
        help="pin the terrain difficulty band instead of spreading it over the grid, "
        "e.g. 0.5:0.6. A single value pins a point. This drops the named evaluation "
        "conditions for the run -- the bridged profiles fix difficulty_range at "
        "(0.0, 1.0) so their numbers stay comparable -- and the report records the "
        "band it used, so a pinned result can never be tabulated as a headline. "
        "Exists because 91-100%% of training happens on terrain row 0, i.e. [0.0, 0.1).",
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="add the stratified_v2 condition: one evaluation per curriculum terrain "
        "row, reporting the path the robot walked, its net displacement, their ratio "
        "and three commanded-path efficiencies beside the usual gate set, with the "
        "resolved terrain of each row recorded in the report. Additive -- the "
        "checkpoint's own conditions still run and still emit the same numbers, so one "
        "report carries both the headline claim and the stratified one.",
    )
    parser.add_argument(
        "--stratified-rows",
        nargs="+",
        type=int,
        metavar="ROW",
        help="curriculum rows to measure (default: 0 3 6 9). Row n spans difficulty "
        "band [n/10, (n+1)/10), the same map `_set_play_levels` uses.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help=(
            "seed for the single construction environment ONLY. It does not reach the "
            "evaluation protocol: evaluate() builds its own environment from the "
            "checkpoint's evaluation.terrain_seed and evaluation.command_seed, which are "
            "pinned so every policy is measured identically. Reported as construction_seed."
        ),
    )
    parser.add_argument("--output")
    parser.add_argument(
        "--transfer",
        action="store_true",
        help=(
            "allow the eval task to differ from the checkpoint's training task. Off by "
            "default: the equality check is what stops a noisy-trained policy being "
            "measured on the clean scan by accident. Use it for the declared clean/noisy "
            "transfer condition, which reports training_task_id next to task_id."
        ),
    )
    parser.add_argument("--latency-only", action="store_true", help="benchmark 200 one-environment policy calls")
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="log the evaluation metrics and one deployment clip to wandb (online)",
    )
    parser.add_argument(
        "--skip-deployment-clip",
        action="store_true",
        help="publish evaluation metrics without rendering or uploading the deployment clip",
    )
    # Defaults to `mjlab` -- where the PPO baseline runs actually land (mjlab hardcodes
    # it and rsl_rl passes it to wandb.init explicitly). An eval in a different
    # project cannot be charted against its counterpart.
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "mjlab"))
    parser.add_argument("--wandb-name", help="run name; defaults to the checkpoint's own path stem")
    parser.add_argument("--video-seconds", type=float, default=10.0)
    parser.add_argument(
        "--qualitative-profile",
        choices=PUBLIC_QUALITATIVE_PROFILES,
        help="explicitly record clean-qualitative or stress-qualitative media",
    )
    parser.add_argument(
        "--qualitative-levels",
        nargs="+",
        choices=tuple(DEFAULT_QUALITATIVE_LEVEL_ROWS),
        default=("low", "middle", "high"),
        help="representative levels for qualitative media (default: low middle high)",
    )
    parser.add_argument("--terrain-row", type=int, help="override the explicit terrain row")
    parser.add_argument("--terrain-column", type=int, default=0, help="explicit terrain column")
    parser.add_argument(
        "--qualitative-command",
        nargs=3,
        type=float,
        metavar=("VX", "VY", "WZ"),
        default=(0.5, 0.0, 0.0),
        help="explicit qualitative command (default: 0.5 0.0 0.0)",
    )
    args = parser.parse_args()
    if args.skip_deployment_clip and (not args.wandb or args.latency_only):
        raise SystemExit("--skip-deployment-clip requires --wandb and cannot be used with --latency-only")
    if args.stratified_rows is not None and not args.stratified:
        raise SystemExit("--stratified-rows requires --stratified")
    if args.stratified and args.difficulty is not None:
        # --difficulty pins one band and drops the named conditions; --stratified pins a
        # band per row and keeps them. Running both would leave the report unable to say
        # which band produced which number.
        raise SystemExit("--stratified and --difficulty cannot be combined")
    requested_profile = _requested_profile(args.profile)

    # The shared W4-E2 loading path (trudi/policy_adapters.py): load_checkpoint ->
    # Base profile registry dispatch -> load_checkpoint_payload(restore_rng=False,
    # load_training_state=False). The trainer is constructed before the (throwaway,
    # single) environment; nothing between the two points reads or writes anything
    # outside this process.
    trainer, payload = load_ctrudi_checkpoint(args.checkpoint, args.device)
    profile, checkpoint_format, evaluation_only = _checkpoint_identity(payload)
    if requested_profile is not None and requested_profile != profile:
        # A legacy reverse checkpoint remains compatible with the canonical loader
        # surface, but is explicitly evaluation-only rather than a current v3 run.
        if not (evaluation_only and requested_profile == "canonical_reverse_base"):
            raise SystemExit(
                f"checkpoint profile {profile!r} != requested profile {requested_profile!r}"
            )
    config = payload["resolved_config"]
    training_task = config["task_id"]
    validate_depth_eval_schema(config, args.task)
    checkpoint_digest = sha256(args.checkpoint)
    config["profile"] = profile
    config["checkpoint_format"] = checkpoint_format
    config["checkpoint_sha256"] = checkpoint_digest
    config["evaluation_only"] = evaluation_only
    config["training_task_id"] = training_task
    config["requested_task_id"] = args.task
    if training_task != args.task:
        # This refusal is the G1 protection: it is what makes this evaluator
        # self-correcting, so it stays on by default. A DELIBERATE cross-task
        # evaluation -- the clean/noisy transfer probe -- has to say so explicitly,
        # and the report records both tasks so the result can never be read as
        # same-task.
        if not args.transfer:
            raise SystemExit(
                f"checkpoint task {training_task!r} != requested task {args.task!r}. "
                "Pass --transfer to evaluate a policy outside the task it was trained "
                "on (e.g. a -Noisy policy on the clean scan); the report then records "
                "training_task_id alongside task_id."
            )
        config["task_id"] = args.task
    # The checkpoint's own contract gates both env builds, exactly as in
    # eval_ppo_reference.py: without it the builds fall back to the G1
    # defaults and a Go2 TeacherBox checkpoint refuses loudly at the eval env
    # (surfaced by the AZ smoke, job 7231332). A config without a contract
    # block keeps the loader default.
    contract_block = config.get("contract") or {}
    runner_kwargs: dict[str, Any] = {}
    if contract_block:
        runner_kwargs["expected_contract"] = (
            int(contract_block["actor_observation_dim"]),
            int(contract_block["critic_observation_dim"]),
            int(contract_block["action_dim"]),
        )
        runner_kwargs["expected_step_dt"] = 1.0 / int(contract_block["control_frequency_hz"])
    env = build_mjlab_env(
        args.task, 1, args.device, args.seed,
        play=False, trudi_config=config,
        expected_contract=runner_kwargs.get("expected_contract"),
        expected_step_dt=runner_kwargs.get("expected_step_dt"),
    )
    generator = torch.Generator(device=args.device).manual_seed(config["diffusion"]["deployment_seed"])
    actor_raw, _ = env.reset()
    evaluation: dict[str, Any] = {}

    # The box the ACTOR was built with, not the identity box. A `rom_capped` or
    # `s = 3.5` checkpoint emits actions outside +-1 by construction, and asserting
    # +-1 here aborted its offline evaluation on the latency benchmark -- a claim
    # about the bound, not about the policy. `action_b`/`action_c` are the resolved
    # coefficients of `a = b + c * tanh(x)` (`trudi/diffusion.py:132-133`), so they
    # give the exact per-joint box whether it is scalar or per-joint.
    action_low = (trainer.actor.action_b - trainer.actor.action_c).to(args.device)
    action_high = (trainer.actor.action_b + trainer.actor.action_c).to(args.device)
    # tanh never reaches its asymptotes, so the box is open; allow a float32 epsilon
    # rather than tightening a bound the policy can legitimately approach.
    ACTION_BOX_TOLERANCE = 1e-5

    def _validate(action: torch.Tensor) -> None:
        expected = (1, config["contract"]["action_dim"])
        if action.shape != expected or not torch.isfinite(action).all():
            raise RuntimeError(
                f"policy produced invalid action: shape {tuple(action.shape)}, "
                f"expected {expected}, finite={bool(torch.isfinite(action).all())}"
            )
        below = (action < action_low - ACTION_BOX_TOLERANCE).any()
        above = (action > action_high + ACTION_BOX_TOLERANCE).any()
        if bool(below) or bool(above):
            raise RuntimeError(
                "policy produced an action outside its own resolved box "
                f"[{action_low.min().item():.4f}, {action_high.max().item():.4f}]: "
                f"observed [{action.min().item():.4f}, {action.max().item():.4f}]"
            )

    try:
        # Latency is measured on BOTH paths, not only under --latency-only. The
        # previous non-latency branch timed a single call and reported
        # np.percentile([x], 95) as a p95, so every recorded "p95" was one sample.
        actor_obs = trainer.actor_normalizer(actor_raw)
        latencies = measure_policy_latency(
            lambda: trainer.actor.sample(actor_obs, sampler=args.sampler, generator=generator),
            args.device,
            validate=_validate,
        )
        if not args.latency_only:
            # One definition of the evaluation protocol: the runner's, which fixes the
            # terrain difficulty spread instead of measuring the curriculum's level 0.
            config["evaluation"]["sampler"] = args.sampler
            if args.stratified:
                # Appended, never substituted: the point of the condition is that the
                # headline number and the stratified numbers come out of the same run,
                # on the same checkpoint, into the same file.
                conditions = list(config["evaluation"].get("conditions") or [])
                if STRATIFIED_EVALUATION_PROFILE not in conditions:
                    conditions.append(STRATIFIED_EVALUATION_PROFILE)
                config["evaluation"]["conditions"] = conditions
                if args.stratified_rows is not None:
                    config["evaluation"]["stratified_rows"] = list(args.stratified_rows)
                rows = CTrudiMjlabRunner._stratified_rows_from(config)
                print(
                    f"[trudi] stratified_v2 on rows {list(rows)}: "
                    f"{len(rows)} x {args.episodes} episodes on top of "
                    f"{[c for c in conditions if c != STRATIFIED_EVALUATION_PROFILE]}",
                    flush=True,
                )
            if args.difficulty is not None:
                dropped = config["evaluation"].pop("conditions", None)
                if dropped:
                    print(
                        f"[trudi] pinned difficulty {args.difficulty}: dropping evaluation "
                        f"conditions {dropped} for this run. The report records the band, "
                        "so this is a diagnostic and not a headline.",
                        flush=True,
                    )
            # evaluate() writes its own evaluation_<transitions>.json side-car into
            # this directory, and the runner does not create it. Do it before the
            # rollout rather than discovering it afterwards.
            log_dir = Path(args.output or ".").parent
            log_dir.mkdir(parents=True, exist_ok=True)
            runner = CTrudiMjlabRunner(env, config, log_dir, REPO_ROOT, **runner_kwargs)
            runner.trainer = trainer
            runner._evaluation_difficulty = args.difficulty
            evaluation = runner.evaluate(args.episodes)
    finally:
        env.close()
    qualitative_media: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "profile": profile,
        "checkpoint_format": checkpoint_format,
        "checkpoint_sha256": checkpoint_digest,
        "evaluation_only": evaluation_only,
        "task_id": args.task,
        # Equal to task_id for every headline cell. When they differ this is a transfer
        # measurement and must not be tabulated as a same-task result.
        "training_task_id": training_task,
        "requested_task_id": args.task,
        "transfer": training_task != args.task,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "policy": "ctrudi",
        "sampler": args.sampler,
        # Three seeds, three different jobs. `training_seed` identifies the run and is
        # what the summarizer groups by; the protocol seeds are pinned and identical
        # across every policy, which is what makes the comparison matched;
        # `construction_seed` reaches only the throwaway single environment above.
        "training_seed": int(config["seed"]),
        "protocol_terrain_seed": int(config["evaluation"]["terrain_seed"]),
        "protocol_command_seed": int(config["evaluation"]["command_seed"]),
        "construction_seed": args.seed,
        # From the checkpoint's own config rather than a literal, so the target and
        # the 50 Hz control period it comes from cannot drift apart. Defaulted because
        # an evaluation must not die on a checkpoint predating the deployment block.
        **latency_report(latencies, float(config.get("deployment", {}).get("latency_p95_ms", 20.0))),
    }
    if not args.latency_only:
        report.update({key: value for key, value in evaluation.items() if key != "transitions"})
    # Aggregates to the console, the full per-episode record to the file.
    print(json.dumps({k: v for k, v in report.items() if k != "episodes_detail"},
                     indent=2, sort_keys=True))
    # Provenance beside the record, written whether or not --wandb was given (LA
    # cadence: the disk copy is what survives a run that never opened a logger).
    # The evaluator's resolved config exists only as the checkpoint payload's
    # dict, so the hash is over its canonical JSON.
    provenance = run_provenance(
        Path(args.output).parent if args.output else Path(args.checkpoint).parent,
        None,
        resolved_config=config,
    )
    write_provenance(
        (Path(args.output).parent if args.output else Path(args.checkpoint).parent)
        / "provenance.json",
        provenance,
    )

    # AZ WP4: the eval run opens BEFORE the record is written, so the record can
    # name the W&B run that carries it (LA: every new record has a non-null id).
    # An explicit WANDB_MODE is honoured, not overwritten -- offline capture has
    # to stay reachable when wandb is flaky (eval_ppo_reference.py's rule).
    eval_logger: RunLogger | None = None
    wandb_log_root = Path(args.output).parent if args.output else Path(args.checkpoint).parent
    if args.wandb and not args.latency_only:
        os.environ.setdefault("WANDB_MODE", "online")
        # §4.5 identity from the ONE naming function: job type `eval`, twin tags.
        wandb_fields = kit_naming.wandb_fields(
            config["task_id"],
            algo=config.get("run_algorithm"),
            kind="eval",
            seed=config["seed"],
        )
        try:
            eval_logger = RunLogger(
                True,
                project=args.wandb_project,
                # §4.1 eval name via the twin (H-E31): kind=eval, task and seed
                # from the resolved config, algorithm from the checkpoint's own
                # config.
                run_name=args.wandb_name or kit_naming.run_name(
                    config["task_id"], algo=config.get("run_algorithm"), kind="eval", seed=config["seed"]
                ),
                group=wandb_fields["group"],
                job_type=wandb_fields["job_type"],
                tags=wandb_fields["tags"],
                config=config,
                log_root=wandb_log_root / "wandb",
            )
        except Exception as error:  # noqa: BLE001 - the record is durable without W&B
            print(f"[trudi] wandb logger failed to open; record carries no eval run id: {error}", flush=True)
        if eval_logger is not None:
            eval_logger.set_axes(
                iteration=int(payload.get("iteration", trainer.iteration)),
                transitions=int(payload.get("global_transitions", trainer.global_transitions)),
            )
            report["evaluation_wandb_run_id"] = eval_logger.run_id
            eval_logger.note("provenance", provenance)
    if eval_logger is None:
        report["evaluation_wandb_run_id"] = None
        report["evaluation_wandb_run_id_unavailable_reason"] = (
            "the eval run opened no wandb logger (--wandb off, --latency-only, or open failed)"
        )
    # The training run this checkpoint came from (metadata.wandb_run_id), for the
    # eval-run → training-run join. Absent stays null, never guessed.
    report["source_wandb_run_id"] = (payload.get("metadata") or {}).get("wandb_run_id")

    if args.output:
        destination = Path(args.output)
        # Created here, not assumed: this write happens AFTER the rollout, so a
        # missing parent directory would throw away a completed evaluation.
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.qualitative_profile is not None:
        rows = (
            [args.terrain_row]
            if args.terrain_row is not None
            else [DEFAULT_QUALITATIVE_LEVEL_ROWS[level] for level in args.qualitative_levels]
        )
        media_key = QUALITATIVE_MEDIA_KEYS[args.qualitative_profile]
        qualitative_log_dir = Path(args.output or ".").parent
        manifest_records: list[dict[str, Any]] = []
        for row in rows:
            output = qualitative_log_dir / media_key / qualitative_clip_filename(
                args.task,
                args.qualitative_profile,
                row,
                args.terrain_column,
                int(config["diffusion"]["deployment_seed"]),
                checkpoint_digest,
            )
            try:
                _phase_marker("record_qualitative_clip", "start")
                try:
                    result = record_qualitative_clip(
                        trainer, config, args.device, output,
                        profile=args.qualitative_profile,
                        row=row,
                        column=args.terrain_column,
                        command=tuple(args.qualitative_command),
                        environment_seed=args.seed,
                        seconds=args.video_seconds,
                        checkpoint_identity=checkpoint_digest,
                    )
                finally:
                    _phase_marker("record_qualitative_clip", "end")
                item = {
                    "profile": args.qualitative_profile,
                    "media_key": media_key,
                    "path": str(result["path"]),
                    "sidecar": str(result["sidecar"]),
                    "metadata": result["metadata"],
                    "status": "ok",
                    "checkpoint_identity": checkpoint_digest,
                    "row": row,
                    "column": args.terrain_column,
                    "error": None,
                }
            except Exception as error:  # noqa: BLE001 - fixed report is already durable
                item = {
                    "profile": args.qualitative_profile,
                    "media_key": media_key,
                    "path": str(output),
                    "sidecar": None,
                    "metadata": {},
                    "status": "error",
                    "checkpoint_identity": checkpoint_digest,
                    "row": row,
                    "column": args.terrain_column,
                    "error": str(error),
                }
                print(f"[trudi] qualitative media failed for row {row}: {error}", flush=True)
            qualitative_media.append(item)
            manifest_records.append(item)
        write_qualitative_media_manifest(
            qualitative_log_dir, args.qualitative_profile, manifest_records, checkpoint_digest
        )

    if eval_logger is not None:
        # Evaluation-only runs go straight to wandb.ai rather than through the
        # offline capture the training path uses -- there is no queue to batch
        # and nothing to sync later. Step is the checkpoint's transition count so
        # an eval lands on the same x-axis as the training curve it came from.
        # AZ WP4: publication goes through the shared publisher, so this wire
        # carries the same evaluation/*, eval/* and media/* keys a training run
        # emits for the same report shape.
        from scaldp.media.video import record_deployment_clip

        media_status: dict[str, int] | None = None
        try:
            step = int(payload.get("global_transitions", 0))
            _phase_marker("publish_evaluation_report", "start")
            try:
                publish_evaluation_report(eval_logger, report, step=step)
            finally:
                _phase_marker("publish_evaluation_report", "end")
            if args.skip_deployment_clip:
                media_status = record_media_status(
                    eval_logger,
                    media_status,
                    written=False,
                    step=step,
                    reason=_DEPLOYMENT_CLIP_SKIP_REASON,
                )
            else:
                try:
                    _phase_marker("record_deployment_clip", "start")
                    try:
                        clip = record_deployment_clip(
                            trainer,
                            config,
                            args.device,
                            wandb_log_root / f"{Path(args.checkpoint).stem}.mp4",
                            seconds=args.video_seconds,
                            curriculum=False,
                        )
                    finally:
                        _phase_marker("record_deployment_clip", "end")
                    _phase_marker("log_video", "start")
                    try:
                        eval_logger.log_video(clip, step=step)
                    finally:
                        _phase_marker("log_video", "end")
                except Exception as clip_error:  # noqa: BLE001 - a clip never fails an eval
                    print(f"[trudi] clip recording failed: {clip_error}", flush=True)
                    media_status = record_media_status(
                        eval_logger, media_status, written=False, step=step, reason=str(clip_error)
                    )
                else:
                    media_status = record_media_status(eval_logger, media_status, written=True, step=step)
            successful_media = [item for item in qualitative_media if item["status"] == "ok"]
            if successful_media:
                eval_logger.log_qualitative_videos(
                    successful_media,
                    profile=args.qualitative_profile,
                    step=step,
                )
        finally:
            _phase_marker("eval_logger.finish", "start")
            try:
                eval_logger.finish()
            finally:
                _phase_marker("eval_logger.finish", "end")
    _phase_marker("main", "end")


if __name__ == "__main__":
    from scaldp.eval import legacy_routes

    if legacy_routes.requested(sys.argv[1:]):
        raise SystemExit(legacy_routes.main("eval_trudi_mjlab"))
    main()
