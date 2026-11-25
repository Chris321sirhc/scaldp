"""P9's arm: trudi/'s core under trudi/runner.py's OWN loop.

Our other arm (`ours.py`) runs the same core under a transcription of the reference's
outer loop, so a green P8 licenses exactly one sentence -- "the algorithm core is
faithful". It does not license "the code path that produced the G1 results is sound",
because W-0e through W-0g went through `CTrudiMjlabRunner`, which owns collection,
normalisation, bootstrapping and update scheduling. This arm closes that gap, and it
is the difference between those two sentences.

Ant-Flat, and only Ant-Flat. `runner.py` reaches its environment through
`MjlabAdapter`, so a task has to BE an mjlab environment; every DMC task runs on
MuJoCo Playground and cannot reach this loop without a second adapter. State it in the
write-up rather than let a reader assume otherwise: this arm's evidence is one task on
our own simulator with no paper anchor. It answers "does our runner behave like our
transcribed loop", never "does our runner match the paper".

The `trudi/` edits this needs are the two P9 assertions, lifted with Chris's approval
on 2026-08-28 and defaulting to G1 so the existing callers are byte-identical. The
whole 551-test suite is unchanged either side of them.
"""

from __future__ import annotations

import json
import os
import random
import re
import signal
import sys
from pathlib import Path

# Before any jax import, same as ours.py. mjlab itself runs on warp and needs no GL.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import torch

SUBDIR = Path(__file__).resolve().parents[2]
REPO = SUBDIR.parent


def _enable_mjlab_src() -> None:
    """Put unitree's `src` in front, and do it only when this arm actually runs.

    `unitree_rl_mjlab`, NOT `unitree_rl_mjlab/src`: trudi/mjlab.py does
    `import src.tasks`, so `src` has to resolve to unitree's package, which means its
    PARENT goes on the path. The launcher's preflight uses the same pair
    (PREFLIGHT_PYTHONPATH).

    At MODULE scope this was a live bug. `ours.py` takes the opposite route -- the
    vendored tree's `src`, which is `src.env_utils` -- and both insert at position 0,
    so importing this module at all repointed `src` for the whole process and broke
    the other arm. Register entry D2 is the collision; this is it happening.
    """
    for path in (str(REPO), str(REPO / "unitree_rl_mjlab")):
        if path not in sys.path:
            sys.path.insert(0, path)


from ..provenance import build_our_config, provenance_table  # noqa: E402
from ..recipe import Plan  # noqa: E402
from .ours import WANDB_ENTITY, WANDB_PROJECT, assert_identity_action_box, trudi_sha  # noqa: E402

# Ant-Flat's contract and control rate, measured from the compiled model rather than
# assumed. The runner checks against these instead of G1's (285, 300, 29) at 50 Hz.
ANT_CONTRACT = (48, 48, 8)
ANT_STEP_DT = 1.0 / 60.0


def _runner_schedule(plan: Plan, config: dict) -> dict:
    """Add the keys `CTrudiMjlabRunner` schedules on, and nothing else.

    These are cadences, not algorithm parameters: every value `build_our_config`
    traced to the reference stays exactly as it produced it, or this arm would be
    comparing something other than what `ours` compares.
    """
    training = config["training"]
    for key in ("total_transitions", "evaluation_interval_transitions"):
        assert key not in training, f"{key} would overwrite a traced value"

    interval = plan.total_steps // max(1, len(plan.eval_iterations))
    evaluations = len(plan.eval_iterations)
    # Honour --videos, the way the other two arms do. The runner has no off switch: it
    # records whenever `(transitions // interval) % video_every == 0`, and that index
    # runs 1..evaluations, so a stride of `evaluations + 1` is how you say never.
    # Hard-coding 1 meant a cell recorded on EVERY evaluation even with video switched
    # off, which is what gate 6735238 did.
    video_every = max(1, evaluations // plan.num_videos) if plan.num_videos else evaluations + 1
    training.update(
        total_transitions=plan.total_steps,
        evaluation_interval_transitions=interval,
        # One checkpoint at the end, like ours.py. RESUME mode overrides this in run()
        # to a real interval, so a scheduler-killed cell loses only the work since its
        # last checkpoint; fresh submissions keep the end-only schedule.
        checkpoint_interval_transitions=plan.total_steps,
        # The runner restarts once if the critic's support saturates. Upstream has no
        # equivalent, so these are ours; the divergence register carries them.
        critic_boundary_restart_threshold=0.01,
        critic_boundary_expansion=1.5,
        max_boundary_restarts=1,
        video_every_n_evaluations=video_every,
    )
    # trudi/video.py reads this, and nothing else does -- three call sites, all in that
    # file. Without it `record_clip` raises KeyError('deployment_sampler'), which the
    # runner catches and reports, so gate 6735238 finished green having recorded no
    # video at all. `ode` matches configs/trudi/shared.yaml:57 and the evaluation
    # sampler set below. A video setting, not an algorithm parameter: build_our_config
    # traced no such key because the reference has no counterpart to trace.
    assert "deployment_sampler" not in config["diffusion"], "would overwrite a traced value"
    config["diffusion"]["deployment_sampler"] = "ode"
    config["task_id"] = plan.task.upstream_env
    config["evaluation"] = {
        # One episode per env, which is what repro/evaluate.py does for the other two
        # arms, at the same count so the three numbers are comparable.
        "episodes": plan.num_envs,
        "sampler": "ode",
        "terrain_seed": plan.seed,
        "command_seed": plan.seed,
        "terrain_levels_curriculum": False,
    }
    return config


def _write_records(run_dir: Path, plan: Plan, sha: str, source: str) -> int:
    """Translate the runner's own reports into the schema compare.py reads.

    The runner writes `evaluation_<transitions>.json` with `return_mean` and
    `episode_length_mean`; the other two arms write `eval_<transitions>.json` with
    `episode_return_ode_100`. Translating here rather than changing either side keeps
    `compare.py` untouched and keeps the runner's own artifact intact for anyone
    reading it directly.
    """
    written = 0
    for report_path in sorted(run_dir.glob("evaluation_*.json")):
        report = json.loads(report_path.read_text())
        step = int(report["transitions"])
        record = {
            "step": step,
            "seed": plan.seed,
            "arm": "ours_runner",
            "task": plan.task.name,
            "trudi_sha": sha,
            "trudi_sha_source": source,
            "wandb_run": report.get("wandb_run_id"),
            "episode_return_ode_100": float(report["return_mean"]),
            "episode_length": float(report["episode_length_mean"]),
            "num_episodes": int(report["episodes"]),
            "sampler": report["sampler"],
            "ode_coef": 1.0,
        }
        (run_dir / f"eval_{step}.json").write_text(json.dumps(record, indent=2))
        written += 1
    return written


def resume_state(run_dir: Path, budget: int) -> tuple[Path | None, bool]:
    """Checkpoint to continue a cell from, and whether the cell is already complete.

    The numbered `model_<transitions>.pt` checkpoints are the interval artefacts a
    killed cell leaves behind; the newest one is the resume point. `model_final.pt`
    is the completed cell's artefact: a resubmission that finds only it, at or past
    the budget, has nothing to continue. The wandb run id that ties the chain
    together rides in the checkpoint's metadata and is read by the caller.
    """
    final = run_dir / "model_final.pt"
    numbered = []
    for path in run_dir.glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if match:
            numbered.append((int(match.group(1)), path))
    if numbered:
        newest, path = max(numbered, key=lambda item: item[0])
        if newest >= budget:
            return None, True
        return path, False
    if final.is_file():
        payload = torch.load(final, map_location="cpu", weights_only=False)
        if int(payload.get("global_transitions", 0)) >= budget:
            return None, True
        return final, False
    return None, False


def run(plan: Plan, *, run_name: str, tags: list[str], wandb_mode: str, dry_run: bool = False) -> int:
    if plan.task.backend != "mjlab":
        raise NotImplementedError(
            f"{plan.task.name} runs on {plan.task.backend}, and trudi/runner.py reaches its "
            "environment through MjlabAdapter. Only an mjlab task can exercise this loop; "
            "use --arm ours for the DMC tasks."
        )
    if dry_run:
        print(f"would run the RUNNER arm: {plan.describe()}")
        print(f"trudi sha: {trudi_sha()[0]}  (via {trudi_sha()[1]})")
        print(f"contract {ANT_CONTRACT} at step_dt {ANT_STEP_DT:.6f}")
        return 0

    _enable_mjlab_src()

    from trudi.envs.mjlab import build_mjlab_env
    from trudi.runs.runner import CTrudiMjlabRunner
    from trudi.runs.telemetry import RunLogger

    random.seed(plan.seed)
    np.random.seed(plan.seed)
    torch.manual_seed(plan.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = build_mjlab_env(
        plan.task.upstream_env,
        plan.num_envs,
        device,
        plan.seed,
        # None, not False. False pins a procedural terrain generator's difficulty, and
        # Ant-Flat is flat -- it has no generator to pin.
        curriculum=None,
        expected_contract=ANT_CONTRACT,
        expected_step_dt=ANT_STEP_DT,
    )

    # Taken from the contract rather than re-measured: build_mjlab_env has just
    # asserted the env matches ANT_CONTRACT exactly, so reading the shapes again would
    # cost a second reset to learn what the assertion already guarantees.
    observation_dim, _critic_dim, action_dim = ANT_CONTRACT
    config = _runner_schedule(plan, build_our_config(plan, observation_dim, action_dim))

    # Resume knob (the launcher exports RESUME=1; kit-repro-campaign.sbatch passes it
    # through). A cell the scheduler killed is continued from its newest checkpoint
    # instead of starting over, and the checkpoint interval shrinks so a kill can
    # only lose the work since the last one. Fresh submissions keep the one-checkpoint
    #-at-the-end schedule unchanged.
    resume = os.environ.get("RESUME", "0") == "1"
    if resume:
        default_interval = max(1, plan.total_steps // 8)
        # An exported-but-empty value means unset: the launcher exports the knob
        # whether or not the submitter set it.
        interval_override = os.environ.get("RESUME_CKPT_INTERVAL", "").strip()
        config["training"]["checkpoint_interval_transitions"] = int(
            interval_override or default_interval
        )

    run_dir = SUBDIR / "runs" / plan.task.name / "ours_runner" / f"seed{plan.seed}"
    if not resume and run_dir.is_dir() and (
        list(run_dir.glob("model_*.pt")) or list(run_dir.glob("eval_*.json"))
    ):
        # A fresh submission into a finished or half-finished cell would overwrite
        # its checkpoints and re-translate its evaluation reports. Refuse instead;
        # RESUME=1 is how a cell continues.
        raise SystemExit(
            f"{run_dir} already holds a run; a fresh submission would overwrite it. "
            "Submit with RESUME=1 to continue it."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "provenance.md").write_text(provenance_table(plan, observation_dim, action_dim))

    resume_checkpoint: Path | None = None
    resume_id: str | None = None
    if resume:
        resume_checkpoint, complete = resume_state(
            run_dir, config["training"]["total_transitions"]
        )
        if complete:
            print(
                f"[ours_runner] {run_dir} already holds a completed cell "
                "(model_final.pt at budget); nothing to do.",
                flush=True,
            )
            return 0
        if resume_checkpoint is not None:
            from trudi.checkpoints.io import load_checkpoint

            payload = load_checkpoint(resume_checkpoint, map_location="cpu")
            resume_id = payload.get("metadata", {}).get("wandb_run_id")
            print(
                f"[ours_runner] resuming from {resume_checkpoint.name} at "
                f"{payload.get('global_transitions', '?')} transitions, "
                f"wandb run {resume_id or '<none recorded>'}",
                flush=True,
            )
        else:
            print("[ours_runner] no resumable checkpoint found; starting fresh", flush=True)

    # RunLogger has no `entity` parameter -- it reads WANDB_ENTITY from the
    # environment, which kit_launch_init already exports. Set it here too so a local
    # run lands in the same project as a cluster one.
    os.environ.setdefault("WANDB_ENTITY", WANDB_ENTITY)
    os.environ["WANDB_MODE"] = wandb_mode
    logger = RunLogger(
        wandb_mode != "disabled",
        project=WANDB_PROJECT,
        run_name=run_name,
        config=config,
        log_root=run_dir,
        tags=tags,
        # One wandb run across every kill-and-resubmit of the cell: the id comes
        # from the checkpoint's metadata, and RunLogger reattaches with
        # resume="must", raising if the id comes back different.
        resume_id=resume_id,
    )
    runner = CTrudiMjlabRunner(
        env,
        config,
        run_dir,
        REPO,
        logger=logger,
        # Ant defines neither a `twist` command nor a `fell_over` termination, so the
        # E3 snapshot cannot be produced. Return and episode length, which are the two
        # things this comparison reads, are emitted either way.
        twist_metrics=False,
        fix_evaluation_terrain=False,
        expected_contract=ANT_CONTRACT,
        expected_step_dt=ANT_STEP_DT,
    )
    assert_identity_action_box(runner.trainer.actor)

    # Arm the runner's existing stop contract for the scheduler's warning signal
    # (--signal=B:USR1@N) and the end-of-wall SIGTERM. This arms request_stop from
    # the cell; it changes nothing about how the trainer handles interrupts. The
    # current iteration finishes, a checkpoint boundary crossed on the way is
    # written, and the run closes on the latest checkpoint.
    def _request_stop(signum: int, _frame: object) -> None:
        runner.request_stop()
        print(
            f"[ours_runner] signal {signum}: stopping after the current iteration",
            flush=True,
        )

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGUSR1, _request_stop)

    if resume_checkpoint is not None:
        runner.load(resume_checkpoint)

    try:
        runner.train(max_iterations=plan.iterations)
    finally:
        sha, source = trudi_sha()
        count = _write_records(run_dir, plan, sha, source)
        print(f"runner arm: translated {count} evaluation reports into eval_*.json")
        runner.close()

    print(f"runner arm finished: {plan.iterations} iterations, artifacts in {run_dir}")
    return 0
