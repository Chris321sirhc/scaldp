"""Our arm: trudi/'s core under a transcription of the reference's outer loop.

Decision 1, core first. Every line here that is not the seam is traceable to
`vendor/trudi-b564c531/src/torchrl/reppo_dime_rev_kl.py`, cited inline. The seam is
`create_base_trainer` and its four public methods; nothing else of trudi/ is imported,
so `trudi/config.py`, `trudi/mjlab.py` and `trudi/runner.py` and their G1 contract stay
out of the picture entirely.

What the reference does inside its own update -- TD(lambda) targets, four epochs of
128 minibatches, critic then actor, the hard copy of the old actor -- `BaseTrainer.update()`
already does. So the transcription here is the collection loop, and `update()` is one call.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

# Transcribed from `reppo_dime_rev_kl.py:43-51`, and load-bearing: without
# XLA_PYTHON_CLIENT_PREALLOCATE=false, JAX grabs ~75% of the card the moment
# mujoco_playground imports, and torch then OOMs with 91 MiB of its own allocated.
# These must be set before jax is imported anywhere.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import numpy as np
import torch

torch.set_float32_matmul_precision("high")

SUBDIR = Path(__file__).resolve().parents[2]
REPO = SUBDIR.parent
VENDOR = SUBDIR / "vendor" / "trudi-b564c531"
for path in (str(REPO), str(VENDOR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from ..checkpoints import save_policy  # noqa: E402
from ..evaluate import evaluate  # noqa: E402
from ..provenance import build_our_config, provenance_table  # noqa: E402
from ..recipe import Plan  # noqa: E402
from ..render import as_wandb_video, make_render_env, render_episode  # noqa: E402

WANDB_ENTITY = "chrismitschmiss"
WANDB_PROJECT = "paper-repro-trudi-base"


def trudi_sha() -> tuple[str, str]:
    """The commit of the code under test, and where the value came from.

    The whole provenance claim is that `trudi/` was byte-identical to a named
    commit, so an artifact stamped "unknown" would quietly void it. The KIT
    workspace has no git at all (see containers/kit-env.sh), which is exactly why
    the repo already writes `.scaldp-commit` on rsync. Try git, fall back to that
    file, and refuse rather than invent a value.
    """
    result = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", "trudi"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip(), "git log -- trudi"

    stamp = REPO / ".scaldp-commit"
    if stamp.is_file() and stamp.read_text().strip():
        # Pins the whole tree rather than trudi/ specifically, which is a weaker but
        # still sound anchor. Named honestly in the artifact.
        return stamp.read_text().strip(), ".scaldp-commit (whole-tree)"

    raise SystemExit(
        "cannot determine the trudi commit: no git and no .scaldp-commit. "
        "Refusing to write artifacts with unverifiable provenance."
    )


def assert_identity_action_box(actor) -> None:
    """W-0g's action bounds must stay inert for the whole comparison.

    At c = 1 the box is bit-identical to a bare tanh and `bounds_log_det` is exactly
    0.0, which is what makes register entry C1 inert. A non-identity box would add a
    term the reference has no counterpart for and quietly invalidate the comparison.
    """
    if not actor.action_bounds.is_uniform or float(actor.action_bounds.scalar) != 1.0:
        raise SystemExit(f"action box is not the identity: {actor.action_bounds}")
    if float(actor.bounds_log_det) != 0.0:
        raise SystemExit(f"bounds_log_det is {actor.bounds_log_det}, must be exactly 0.0")


def run(plan: Plan, *, run_name: str, tags: list[str], wandb_mode: str, dry_run: bool = False) -> int:
    if dry_run:
        print(f"would run OUR arm: {plan.describe()}")
        sha, source = trudi_sha()
        print(f"trudi sha: {sha}  (via {source})")
        return 0

    import wandb

    from trudi.trainers.base.registry import create_base_trainer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # `reppo_dime_rev_kl.py:943-945`: one seed drives python, numpy and torch, and is
    # handed to the env constructor as well.
    random.seed(plan.seed)
    np.random.seed(plan.seed)
    torch.manual_seed(plan.seed)

    if plan.task.backend == "mjx":
        from src.env_utils.torch_wrappers.mujoco_playground_env import make_env

        envs, eval_envs = make_env(
            env_name=plan.task.upstream_env,
            seed=plan.seed,
            num_envs=plan.num_envs,
            num_eval_envs=plan.num_envs,
            device_rank=0,
            use_tuned_reward=False,
            use_domain_randomization=False,
            use_push_randomization=False,
        )
    elif plan.task.backend == "mjlab":
        from ..backends.mjlab import make_mjlab_env

        envs, eval_envs = make_mjlab_env(
            task_id=plan.task.upstream_env,
            seed=plan.seed,
            num_envs=plan.num_envs,
            num_eval_envs=plan.num_envs,
            device=device.type,
        )
    else:
        raise NotImplementedError(f"unknown backend {plan.task.backend!r}")

    observation_dim = envs.num_obs if isinstance(envs.num_obs, int) else envs.num_obs[0]
    action_dim = envs.num_actions

    config = build_our_config(plan, observation_dim, action_dim)
    trainer = create_base_trainer(config, plan.num_envs, device)
    assert_identity_action_box(trainer.actor)

    wandb.init(
        mode=wandb_mode,
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=run_name,
        tags=tags,
        config={
            "plan": plan.describe(),
            "trudi_sha": trudi_sha()[0],
            "trudi_sha_source": trudi_sha()[1],
            "our_config": config,
        },
    )

    run_dir = SUBDIR / "runs" / plan.task.name / "ours" / f"seed{plan.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "provenance.md").write_text(provenance_table(plan, observation_dim, action_dim))

    # The deterministic policy, defined once: the eval number and the video must show
    # the same thing, or the clip is evidence for a policy nobody measured.
    def deterministic(normalized):
        return trainer.actor.sample(normalized, sampler="ode")

    # Built once and only if this plan actually records video. A second copy of the
    # environment costs GPU memory, and the campaign default is VIDEO=0.
    render_env = make_render_env(plan, plan.seed) if plan.video_iterations else None

    obs = envs.reset()
    gamma = config["training"]["gamma"]
    start = time.time()

    for iteration in range(1, plan.iterations + 1):
        # --- collection, `reppo_dime_rev_kl.py:96-172` ------------------------
        for _ in range(plan.num_steps):
            actor_obs, critic_obs = trainer.normalize_collection(obs, obs)
            action, value = trainer.action_and_value(actor_obs, critic_obs, sampler="sde")

            # RandomizeInitialWrapper.step returns (obs, reward, done, done, info):
            # the truncation flag IS `done` on this path, so every DMC episode
            # boundary is a truncation, which is correct -- DMC never terminates.
            next_obs, rewards, dones, truncations, _ = envs.step(action)

            # Normalising next_obs separately double-counts every raw observation in
            # the running statistics, which is exactly what the reference does
            # (register B9). Deliberate: decision 1 is to transcribe the reference's
            # outer loop, so its statistics, not ours.
            next_actor_obs, next_critic_obs = trainer.normalize_collection(next_obs, next_obs)

            # `bootstrap_value` is stored and then provably discarded on this path:
            # `storage.compute_soft_returns` takes `next_q_values` as an argument and
            # never reads `self.bootstrap_values`, and `engine.update` supplies that
            # argument from its own `_compute_soft_rollout_targets`. Computing it here
            # would cost a second 8-step diffusion chain per env step, doubling
            # collection for a number nothing consumes.
            bootstrap_value = torch.zeros_like(value)

            trainer.add_transition(
                actor_observation=actor_obs,
                critic_observation=critic_obs,
                next_actor_observation=next_actor_obs,
                next_critic_observation=next_critic_obs,
                action=action,
                reward=rewards,
                terminated=dones.bool(),
                truncated=truncations.bool(),
                value=value,
                bootstrap_value=bootstrap_value,
                episode_length=torch.zeros_like(rewards),
            )
            obs = next_obs

        # --- update: TD(lambda), 4 epochs x 128 minibatches, then the hard copy ---
        metrics = trainer.update()

        transitions = iteration * plan.num_envs * plan.num_steps
        elapsed = time.time() - start
        # return_target_* and critic_boundary_fraction are how a wrong critic support
        # announces itself: mass piling on the end atoms means the range is too narrow.
        span = ""
        if "return_target_min" in metrics:
            span = (
                f"  target [{metrics['return_target_min']:.2f}, {metrics['return_target_max']:.2f}]"
                f"  boundary {metrics.get('critic_boundary_fraction', float('nan')):.3f}"
            )
        print(
            f"iter {iteration}/{plan.iterations}  {transitions:,} steps  "
            f"{transitions / max(elapsed, 1e-9):.0f} sps{span}",
            flush=True,
        )
        logs = {f"train/{key}": value for key, value in metrics.items()}
        logs["train/transitions"] = transitions
        logs["train/sps"] = transitions / max(time.time() - start, 1e-9)

        if iteration in plan.eval_iterations:
            result = evaluate(
                eval_envs,
                act=deterministic,
                normalize=lambda raw: trainer.actor_normalizer(raw),
                device=device,
            )
            record = {
                "step": transitions,
                "iteration": iteration,
                "seed": plan.seed,
                "arm": "ours",
                "task": plan.task.name,
                "trudi_sha": trudi_sha()[0],
                "trudi_sha_source": trudi_sha()[1],
                # The reference arm has written this since P3 (`reference.py:168`).
                # Ours did not, so all 880 records of campaign 6726574 carry null and
                # cannot be traced back to the run that produced them.
                "wandb_run": wandb.run.id if wandb.run is not None else None,
                **result,
            }
            (run_dir / f"eval_{transitions}.json").write_text(json.dumps(record, indent=2))
            logs["eval/episode_return_ode_100"] = result["episode_return_ode_100"]
            logs["eval/episode_length_ode_100"] = result["episode_length"]
            print(
                f"Eval return: {result['episode_return_ode_100']:.2f}, "
                f"length: {result['episode_length']:.2f}, env steps: {transitions}"
            )

        if render_env is not None and iteration in plan.video_iterations:
            # A failed render must not cost a training run 30 minutes from its end.
            # Upstream swallows this too (`reppo_dime_rev_kl.py:1225`); the difference
            # is that we say which iteration lost its clip.
            try:
                frames = render_episode(
                    render_env, act=deterministic, normalize=lambda raw: trainer.actor_normalizer(raw)
                )
                if frames is None:
                    print(f"iteration {iteration}: render produced no frames")
                else:
                    clip = as_wandb_video(frames)
                    # Two keys for one clip, the same trick as trudi/telemetry.py:227.
                    # `eval/render_video` is what this arm has always written;
                    # `media/clip` is the destination logging-authority.md ratifies,
                    # and patch 0004 makes the reference arm write it too. Before that
                    # the two arms landed in different wandb panes, so a workspace
                    # keyed on the reference's `render_video` showed no clip of ours.
                    logs["eval/render_video"] = clip
                    logs["media/clip"] = clip
                    print(f"Video recorded with {len(frames)} frames")
            except Exception as error:  # noqa: BLE001 - reported, never fatal
                print(f"iteration {iteration}: video failed ({type(error).__name__}: {error})")

        wandb.log(logs, step=transitions)

    # One checkpoint, at the end. Evaluation-only (see repro/checkpoints.py), which is
    # what post-hoc rendering and any later re-evaluation need; resuming this run is
    # not a use case the comparison has.
    checkpoint = save_policy(
        trainer,
        run_dir / f"policy_{trainer.global_transitions}.pt",
        metadata={
            "arm": "ours",
            "task": plan.task.name,
            "seed": plan.seed,
            "iteration": plan.iterations,
            "wandb_run": wandb.run.id if wandb.run is not None else None,
            "trudi_sha": trudi_sha()[0],
        },
    )
    print(f"policy saved: {checkpoint}")

    wandb.finish()
    print(f"our arm finished: {plan.iterations} iterations, artifacts in {run_dir}")
    return 0
