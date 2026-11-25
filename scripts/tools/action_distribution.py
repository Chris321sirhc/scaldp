#!/usr/bin/env python
"""Is the policy bad, or was it badly measured? Action-distribution diagnostic.

Handoff A (`planning/handoffs/2026-08-22-A-action-distribution-diagnostic.md`).
This is a MEASUREMENT tool. It changes no policy, no ratified config, and nothing
in ``trudi/diffusion.py``.

Three modes, deliberately separated so each one is small and each one can be
re-run without the others:

``probe``
    One evaluation cell. Drives ``CTrudiMjlabRunner.evaluate`` -- the same
    protocol the record's numbers came from -- with the actor wrapped in a
    recorder, so the 2x2 metrics (`fall_rate`, `episode_length_mean`,
    `return_mean`) and the full per-joint action record come out of ONE rollout
    and cannot disagree with each other. Writes a cell JSON plus an observation
    dump for ``replay``.

``replay``
    Offline, no simulator. Pushes ONE policy's recorded observations through
    several policies, so their action distributions are compared on a shared
    state set instead of on each policy's own visitation. Also carries the
    C-TruDi-only diffusion diagnostics, which need no environment: per-denoising
    -step displacement, terminal sample width, the entropy proxy, and the
    per-state trust-region KL.

``figures``
    Reads the JSONs the other two modes wrote and emits the PNGs.

The 2x2 axes
------------
``--rows``  which terrain rows the policy is measured on:
    ``full``   ``curriculum=False``, full difficulty spread. THE CURRENT NUMBER.
    ``row0``   ``curriculum=False, difficulty=(0.0, 0.1)`` -- the row the
               terrain curriculum collapsed onto, i.e. what the specialists
               actually trained on. Row 0 of a 10-row grid is the BAND [0.0, 0.1),
               not the point 0.0: mjlab draws ``(row + U[0,1)) / num_rows``
               (mjlab/terrains/terrain_generator.py:266). Pinning it at exactly
               0.0 is also degenerate -- pyramid stairs then has zero step height
               and MuJoCo refuses the geom. Stationary, so it is comparable to
               ``full`` cell for cell; only ``difficulty_range`` differs.
    ``train``  ``curriculum=True`` -- the training distribution as it really is,
               starting at ``max_init_terrain_level`` and demoting live. The
               control that separates "row 0 is genuinely hard" from "the
               demotion rule is the artifact".
``--clip``  ``1.0`` reproduces the eval contract's bound; ``none`` lifts it.

Both are applied by patching ``trudi.envs.mjlab.build_mjlab_env`` at call time and by
wrapping the actor -- the same technique ``eval_ppo_reference.py --curriculum``
already uses. No shared code is edited, so a cell here and a cell from the
existing evaluators run the identical protocol.

Policy specs
------------
One string selects the policy everywhere::

    teacher:<family>          a row of configs/karam_specialists/artifacts.json
    ppo:<path/to/model.pt>    an RSL-RL / safe_rl PPO checkpoint (ours or theirs)
    ctrudi:<path/to/model.pt> a C-TruDi checkpoint

``teacher:`` resolves its task and its provenance hash from the manifest, so
**swapping in a different teacher later is a manifest row, not a code change** --
which is what makes this reusable for the distillation-path question.

Scope: action_distribution CLI admission and execution; delegates learning, environment and records to their existing owners.
Non-goals: No algorithm, logging payload or evaluation changes.
Shapes: Original argparse namespace and family configuration.
Dtype/device: Original defaults and explicit device overrides.
RNG: Preserve construction, seeding and execution order.
Gradients: CLI owns no training math.
State identity: Existing profile, checkpoint and run identities.
Configuration: Original arguments, defaults and cwd-relative path resolution.
"""

from __future__ import annotations

__all__ = ['Recorder', 'PolicyUnderTest', 'build_policy', 'action_statistics', 'run_probe', 'observation_dependence', 'diffusion_diagnostics', 'run_replay', 'run_figures', 'parser', 'main']

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scaldp.config import load_config, sha256  # noqa: E402
from scaldp.supervision.manifests import (  # noqa: E402
    DEFAULT_TEACHER_MANIFEST,
    canonical_family,
    load_teacher_records,
)

# Keep the split diagnostic policy objects available at their historical lookups.
from scaldp.training_eval.diagnostic_policy import (  # noqa: E402
    PolicyUnderTest, _parse_spec, build_policy, _family_from_task,
    _action_term_scale, CONFIGS,
)

# The saturation threshold for a tanh-bounded policy. C-TruDi's actions are
# `torch.tanh(latent)`, so a clip at 1.0 can never bind on them -- the honest
# analogue of "the clip binds" is "the tanh is saturated".
SATURATION = 0.99

ROWS_CHOICES = ("full", "row0", "train")

# Row 0 of the 10-row difficulty grid, as the curriculum itself defines it:
# `difficulty = (row + U[0,1)) / num_rows` mapped into difficulty_range
# (mjlab/terrains/terrain_generator.py:266), with the specialist helper's
# difficulty_range of (0.0, 1.0) (env_cfgs.py:262). So row 0 is [0.0, 0.1).
# NOT the point 0.0 -- that is both unrepresentative and degenerate, since
# pyramid stairs at difficulty 0 has zero step height and MuJoCo rejects the geom.
ROW0_BAND = (0.0, 0.1)
NUM_TERRAIN_ROWS = 10


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------


@dataclass
class Recorder:
    """Everything one rollout needs to answer the handoff's questions.

    Stored on the CPU as it arrives. A 100-episode cell is at most 1000 steps of
    (100, 29) actions -- ~12 MB -- and the observation stream is capped, so this
    never competes with the simulator for device memory.
    """

    action_dim: int
    clip: float | None
    obs_cap: int
    raw_actions: list[torch.Tensor] = field(default_factory=list)
    raw_observations: list[torch.Tensor] = field(default_factory=list)
    _obs_rows: int = 0
    calls: int = 0

    def observe(self, raw: torch.Tensor) -> torch.Tensor:
        # Capture the RAW observation, before any policy-specific normalizer, so
        # `replay` can push the same states through a policy that normalizes
        # differently. Subsampled by whole steps, which keeps the temporal
        # structure intact rather than scattering rows.
        if self._obs_rows < self.obs_cap:
            self.raw_observations.append(raw.detach().to("cpu", torch.float32))
            self._obs_rows += int(raw.shape[0])
        return raw

    def record(self, action: torch.Tensor) -> torch.Tensor:
        """Record the PRE-clip action, then apply the clip the cell declares."""
        self.calls += 1
        self.raw_actions.append(action.detach().to("cpu", torch.float32))
        if self.clip is not None:
            action = action.clamp(-self.clip, self.clip)
        return action

    def stacked_actions(self) -> torch.Tensor:
        return torch.stack(self.raw_actions) if self.raw_actions else torch.zeros(0, 0, self.action_dim)

    def stacked_observations(self) -> torch.Tensor:
        if not self.raw_observations:
            return torch.zeros(0, 0)
        return torch.stack(self.raw_observations)


class _ProbeActor:
    """The ``.sample`` interface ``evaluate`` calls, wrapped around any policy."""

    def __init__(self, forward: Callable[..., torch.Tensor], recorder: Recorder, diffusion: bool) -> None:
        self._forward = forward
        self._recorder = recorder
        self._diffusion = diffusion

    def sample(self, observation, sampler=None, generator=None):
        if self._diffusion:
            action = self._forward(observation, sampler=sampler, generator=generator)
        else:
            # A PPO actor is deterministic and takes neither argument.
            action = self._forward(observation)
        return self._recorder.record(action)


class _ProbeTrainer:
    """Stand-in for ``CTrudiTrainer`` covering only what ``evaluate`` touches."""

    def __init__(self, actor: _ProbeActor, normalizer: Callable, recorder: Recorder) -> None:
        self.actor = actor
        self.global_transitions = 0
        self._normalizer = normalizer
        self._recorder = recorder

    def actor_normalizer(self, raw: torch.Tensor) -> torch.Tensor:
        # The recorder taps the stream HERE, which is the only point where the
        # raw environment observation is visible to both policy families: a
        # FrozenPpoTeacher normalizes inside its own forward (so this stage is
        # the identity for it), while C-TruDi's normalizer is a real module.
        return self._normalizer(self._recorder.observe(raw))


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def _percentile(values: torch.Tensor, q: float) -> float:
    # torch.quantile refuses inputs above 2**24 elements; a per-joint column of a
    # 100-episode cell is ~100k, but sorting is cheap and has no such limit.
    if values.numel() == 0:
        return float("nan")
    ordered, _ = torch.sort(values)
    index = min(max(int(round(q * (ordered.numel() - 1))), 0), ordered.numel() - 1)
    return float(ordered[index])


def _correlation(left: torch.Tensor, right: torch.Tensor) -> float:
    """Pearson correlation, or NaN when either side never varies."""
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = left_centered.norm() * right_centered.norm()
    if float(denominator) < 1e-12:
        return float("nan")
    return float((left_centered * right_centered).sum() / denominator)


def action_statistics(
    actions: torch.Tensor,
    lengths: list[float],
    clip: float | None,
    scale: torch.Tensor,
    offset: torch.Tensor,
    joint_names: list[str],
    violin_sample: int = 1000,
) -> dict[str, Any]:
    """Per-joint and aggregate action statistics over the VALID steps only.

    ``evaluate`` keeps stepping every environment until the last one finishes and
    masks the finished ones out of its accounting. The recorder cannot see that
    mask, so it is rebuilt here from the per-episode lengths the same rollout
    reported: environment ``i`` contributes exactly its first ``lengths[i]``
    steps. Without this the tail of a short episode -- a fallen robot being driven
    by a policy far off its own distribution -- would be folded into the
    distribution being measured.
    """
    if actions.numel() == 0:
        return {"steps": 0}
    steps, num_envs, dims = actions.shape
    horizon = torch.arange(steps).unsqueeze(1)
    limits = torch.tensor(lengths, dtype=torch.float32).unsqueeze(0)
    valid = horizon < limits  # (steps, num_envs)

    flat = actions[valid]  # (valid_steps, dims)
    absolute = flat.abs()
    threshold = clip if clip is not None else 1.0

    generator = torch.Generator().manual_seed(0)
    per_joint: list[dict[str, Any]] = []
    for dim in range(dims):
        column = flat[:, dim]
        magnitude = column.abs()
        # A fixed-seed subsample so the violin plot draws the real distribution
        # rather than a five-number summary, without carrying every step into the
        # JSON. Seeded, so re-reading a cell always draws the same figure.
        if column.numel() > violin_sample:
            picks = torch.randperm(column.numel(), generator=generator)[:violin_sample]
            sample = column[picks]
        else:
            sample = column
        per_joint.append(
            {
                "joint": joint_names[dim] if dim < len(joint_names) else f"dim_{dim}",
                "mean": float(column.mean()),
                "std": float(column.std(unbiased=False)),
                "p1": _percentile(column, 0.01),
                "p5": _percentile(column, 0.05),
                "p25": _percentile(column, 0.25),
                "p50": _percentile(column, 0.50),
                "p75": _percentile(column, 0.75),
                "p95": _percentile(column, 0.95),
                "p99": _percentile(column, 0.99),
                "max_abs": float(magnitude.max()),
                "sample": [round(float(v), 5) for v in sample.tolist()],
                # The headline. `binding_fraction` is the share of this joint's
                # steps the clip would actually alter; `saturation_fraction` is
                # its tanh-bounded analogue, defined for every policy so the two
                # families overlay on one chart.
                "binding_fraction": float((magnitude > threshold).float().mean()),
                "saturation_fraction": float((magnitude > SATURATION).float().mean()),
            }
        )

    # Smoothness: consecutive-step difference, only where BOTH steps are valid.
    pairs = valid[1:] & valid[:-1]
    if bool(pairs.any()):
        deltas = (actions[1:] - actions[:-1])[pairs].abs()
        smoothness = [float(deltas[:, dim].mean()) for dim in range(dims)]
    else:
        smoothness = [float("nan")] * dims
    for entry, value in zip(per_joint, smoothness, strict=True):
        entry["mean_abs_delta"] = value

    # Post-scale joint target. `scale` and `offset` are read from the resolved
    # action manager, never from the G1_ACTION_SCALE constant -- the constant is
    # keyed by joint name and the action vector is keyed by position, and only
    # the resolved term knows the mapping between them.
    targets = flat * scale.reshape(1, -1) + offset.reshape(1, -1)
    per_joint_targets = [
        {
            "joint": entry["joint"],
            "scale": float(scale[dim]),
            "offset": float(offset[dim]),
            "mean": float(targets[:, dim].mean()),
            "std": float(targets[:, dim].std(unbiased=False)),
            "max_abs": float(targets[:, dim].abs().max()),
        }
        for dim, entry in enumerate(per_joint)
    ]

    max_abs_action = float(absolute.max())
    return {
        "steps": int(valid.sum()),
        "environments": num_envs,
        "clip": clip,
        "binding_threshold": threshold,
        # The handoff's "one headline scalar per policy". Far above 1.0 means the
        # policy's own output range was never what the protocol measured.
        "max_abs_action": max_abs_action,
        "max_abs_action_over_clip": max_abs_action / threshold,
        # Deliberately BOTH definitions, because the record's "binds on 100% of
        # steps" is the first one and it is much weaker than it reads: with 29
        # joints, a per-step max over all of them exceeds 1.0 near-trivially.
        "fraction_steps_any_dim_over_clip": float(
            (absolute.max(dim=-1).values > threshold).float().mean()
        ),
        "fraction_dimsteps_over_clip": float((absolute > threshold).float().mean()),
        "fraction_dimsteps_saturated": float((absolute > SATURATION).float().mean()),
        "mean_abs_action": float(absolute.mean()),
        "per_joint": per_joint,
        "per_joint_target": per_joint_targets,
    }


# --------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------




def _patch_rows(rows: str):
    """Install the terrain-row condition, returning the original builder.

    ``evaluate`` imports ``build_mjlab_env`` at call time and hardcodes
    ``curriculum=False``, so the condition is applied by replacing the attribute
    it resolves then -- exactly what ``eval_ppo_reference.py --curriculum``
    already does. Nothing in the ratified config is touched.
    """
    import scaldp.envs.mjlab as _mjlab

    original = _mjlab.build_mjlab_env

    def patched(*args, **kwargs):
        if rows == "row0":
            kwargs["curriculum"] = False
            kwargs["difficulty"] = ROW0_BAND
        elif rows == "train":
            kwargs["curriculum"] = True
            kwargs.pop("difficulty", None)
        return original(*args, **kwargs)

    # R9 retained: scaldp.envs.mjlab.build_mjlab_env only in _patch_rows. Intercept only the
    # existing environment factory for this explicit diagnostic and preserve its restoration path.
    # Never leave the replacement installed, expand task/teacher loading at import time, or change
    # the rollout protocol.
    _mjlab.build_mjlab_env = patched
    return original


def _managed_probe_identity(cell, description, *, purpose):
    from scaldp.eval.publish import naming

    identity = naming(cell, description, purpose=purpose)
    # Section 4.5 tags describe the run, not the full evaluator cell key.
    # Keep the latter losslessly in W&B config and the on-disk cell instead.
    identity["tags"] = [
        tag for tag in identity["tags"]
        if tag.partition(":")[0] not in {"suite", "cell"}
    ]
    identity["cell_id"] = cell.id
    identity["suite_id"] = cell.suite_id
    return identity


@torch.inference_mode()
def run_managed_probe(args: argparse.Namespace) -> None:
    """Tap the frozen evaluator, keeping each row and training seed separate."""
    from dataclasses import replace
    from scaldp.eval.adapters import describe_policy, load_actor
    from scaldp.eval.interfaces import RuntimeOptions
    from scaldp.eval.metrics import MetricSink
    from scaldp.eval.resolve import resolve_cell
    from scaldp.eval.results import atomic_write_json
    from scaldp.eval.runner import run_cell
    from scaldp.eval.spec import expand_cells, load_spec, load_suite
    from scaldp.runs.telemetry import RunLogger

    spec = load_spec(args.spec)
    suite = load_suite(spec.suite.path)
    cells = [cell for cell in expand_cells(spec, suite) if cell.policy.id == args.policy_id]
    if not cells:
        raise ValueError(f"no cells for policy {args.policy_id!r}")
    for cell in cells:
        if (
            cell.condition.robot != "go2"
            or cell.condition.protocol != "mixed_grid_v1"
            or cell.policy.observation_profile != "depth"
            or cell.condition.observation_profiles["depth"]["task_id"] != args.task
            or cell.episodes != cell.condition.batch_envs
        ):
            raise ValueError("action probe requires a single-batch Go2 depth mixed cell")
    description = describe_policy(cells[0].policy)
    for cell in cells:
        trial = resolve_cell(
            cell, description, spec.runtime, runtime_options=RuntimeOptions(args.device)
        )
        action_dim = len(description.action["joint_order"])
        recorder = Recorder(action_dim, None, 0)
        coordinates = {}
        factory = trial.runtime_factory

        def runtime_factory(n, seed):
            runtime = factory(n, seed)
            try:
                scale, offset, joints = _action_term_scale(
                    runtime.env, action_dim, args.device
                )
                if len(joints) != action_dim:
                    raise ValueError("resolved joint names do not cover the action vector")
                coordinates.update(scale=scale, offset=offset, joints=joints)
            except BaseException:
                runtime.close()
                raise
            return runtime

        actor = load_actor(cell.policy, trial, args.device)

        class Tap:
            def reset(self, env_ids):
                return actor.reset(env_ids)

            def act(self, observation, context):
                return recorder.record(actor.act(observation, context))

            def close(self):
                return actor.close()

        seed = cell.policy.provenance["training_seed"]
        identity = _managed_probe_identity(cell, description, purpose=args.purpose)
        name = identity["name"]
        out_dir = Path(args.output) / f"row-{cell.row}"
        out_dir.mkdir(parents=True, exist_ok=True)
        logger = RunLogger(
            True, project="mjlab", run_name=name,
            config={"spec_sha256": spec.source.sha256, "suite_sha256": suite.source.sha256,
                    "policy_id": cell.policy.id, "row": cell.row,
                    "checkpoint_sha256": cell.policy.checkpoint.sha256,
                    "diagnostic": "policy-visited action marginal", "identity": identity},
            log_root=out_dir,
            group=identity["group"], job_type=identity["job_type"], tags=identity["tags"],
        )
        try:
            outcome = run_cell(
                replace(trial, runtime_factory=runtime_factory),
                Tap(), MetricSink(cell.condition.metrics),
            )
            atomic_write_json(out_dir / "outcome.json", outcome)
            atomic_write_json(out_dir / "resolved.json", trial)
            if outcome.state != "complete":
                raise RuntimeError(outcome.error)
            lengths = [record.steps for record in sorted(outcome.records, key=lambda r: r.env_id)]
            stats = action_statistics(
                recorder.stacked_actions(), lengths, None,
                coordinates["scale"], coordinates["offset"], coordinates["joints"],
                violin_sample=args.samples_per_joint,
            )
            # The historical G1 thresholds assume a unit box. Final Go2 actors
            # have resolved joint boxes; a 0.99 threshold is not their saturation.
            for key in (
                "binding_threshold", "max_abs_action_over_clip",
                "fraction_steps_any_dim_over_clip", "fraction_dimsteps_over_clip",
                "fraction_dimsteps_saturated",
            ):
                stats.pop(key)
            for entry in stats["per_joint"]:
                entry.pop("binding_fraction")
                entry.pop("saturation_fraction")
            report = {
                "mode": "probe", "cell": cell.id, "rows": cell.row,
                "task_id": args.task, "robot": "go2", "family": "mixed",
                "policy_tag": cell.policy.id,
                "policy_kind": "gaussian" if "gaussian" in cell.policy.loader else "ctrudi",
                "checkpoint": str(cell.policy.checkpoint.path),
                "checkpoint_sha256": cell.policy.checkpoint.sha256,
                "training_seed": seed, "transitions": cell.policy.provenance["transitions"],
                "sampler": cell.policy.sampling, "protocol_seeds": dict(cell.condition.seeds),
                "spec_sha256": spec.source.sha256, "suite_sha256": suite.source.sha256,
                "stage": "post-tanh normalized manager action; no extra clip",
                "sampling": "policy-visited marginal; valid first-episode steps only",
                "samples_per_joint_cap": args.samples_per_joint,
                "wandb_run_id": logger.run_id, "wandb_name": name,
                "action_statistics": stats,
            }
            atomic_write_json(out_dir / "cell.json", report)
            logger.log({"valid_action_steps": stats["steps"]}, prefix="probe",
                       step=int(cell.policy.provenance["transitions"]))
            print(f"[action-probe] {cell.policy.id} row={cell.row} steps={stats['steps']} "
                  f"joints={len(coordinates['joints'])} -> {out_dir / 'cell.json'}", flush=True)
        finally:
            logger.finish()


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    from scaldp.envs.mjlab import build_mjlab_env
    from scaldp.runs.runner import CTrudiMjlabRunner

    policy = build_policy(args.policy, args.device, args.family, args.task)
    config = policy.config
    config["evaluation"]["sampler"] = args.sampler

    clip = None if args.clip is None or args.clip <= 0 else float(args.clip)
    clip_tag = "unclipped" if clip is None else f"clip{clip:g}"
    cell = f"{args.rows}-{clip_tag}"
    out_dir = Path(args.output or REPO_ROOT / "logs/trudi/action-probe" / policy.tag / policy.task_id / cell)
    out_dir.mkdir(parents=True, exist_ok=True)

    recorder = Recorder(action_dim=29, clip=clip, obs_cap=args.obs_cap)
    actor = _ProbeActor(policy.forward, recorder, policy.is_diffusion)
    trainer = _ProbeTrainer(actor, policy.normalizer, recorder)

    # Built BEFORE the row patch and with the unpatched builder: this environment
    # exists only to satisfy the runner's constructor and to read the resolved
    # action scale. `evaluate` builds its own, and that is the one the condition
    # must reach.
    env = build_mjlab_env(policy.task_id, 1, args.device, int(config["seed"]))
    original_builder = None
    try:
        scale, offset, joint_names = _action_term_scale(env, 29, args.device)
        # R9 retained: _patch_rows installs only this probe's row-selection factory. The existing
        # finally restores build_mjlab_env and closes the outer environment on success or failure.
        # Never reuse the interception as a library hook or change the rollout protocol.
        original_builder = _patch_rows(args.rows)
        runner = CTrudiMjlabRunner(env, config, out_dir, REPO_ROOT)
        runner.trainer = trainer
        evaluation = runner.evaluate(args.episodes)
    finally:
        if original_builder is not None:
            import scaldp.envs.mjlab as _mjlab

            # R9 retained: scaldp.envs.mjlab.build_mjlab_env only in run_probe. Intercept only the
            # existing environment factory for this explicit diagnostic and preserve its restoration
            # path. Never leave the replacement installed, expand task/teacher loading at import
            # time, or change the rollout protocol.
            _mjlab.build_mjlab_env = original_builder
        env.close()

    lengths = evaluation["episodes_detail"]["length"]
    actions = recorder.stacked_actions()
    statistics = action_statistics(actions, lengths, clip, scale, offset, joint_names)

    report: dict[str, Any] = {
        "mode": "probe",
        "cell": cell,
        "rows": args.rows,
        "rows_meaning": {
            "full": "curriculum=False, full difficulty spread (the current protocol)",
            "row0": f"curriculum=False, difficulty_range={ROW0_BAND} "
                    f"(row 0 of the {NUM_TERRAIN_ROWS}-row grid, the row training collapsed onto)",
            "train": "curriculum=True (the training distribution, non-stationary)",
        }[args.rows],
        "task_id": policy.task_id,
        "sampler": args.sampler,
        "episodes": args.episodes,
        "protocol_terrain_seed": int(config["evaluation"]["terrain_seed"]),
        "protocol_command_seed": int(config["evaluation"]["command_seed"]),
        **policy.provenance(),
        # The three the handoff asks for, and NOT velocity_tracking_error_*:
        # every pre-7b03cb8 value of that metric is void and mixing the two
        # vintages in one table is how a void number gets quoted.
        "fall_rate": evaluation["fall_rate"],
        "episode_length_mean": evaluation["episode_length_mean"],
        "return_mean": evaluation["return_mean"],
        "terminated_fraction": evaluation["terminated_fraction"],
        "action_statistics": statistics,
        "episodes_detail": evaluation["episodes_detail"],
    }

    destination = out_dir / "cell.json"
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    observations = recorder.stacked_observations()
    if observations.numel():
        dump = out_dir / "observations.pt"
        torch.save(
            {
                "observations": observations,
                "actions": actions[: observations.shape[0]],
                "lengths": lengths,
                "task_id": policy.task_id,
                "policy_tag": policy.tag,
                "rows": args.rows,
                "scale": scale,
                "offset": offset,
                "joint_names": joint_names,
            },
            dump,
        )
        print(f"[probe] observation dump -> {dump}", flush=True)

    print(json.dumps({k: v for k, v in report.items() if k not in {"episodes_detail", "action_statistics"}},
                     indent=2, sort_keys=True))
    print(f"[probe] {cell} fall_rate={report['fall_rate']:.3f} "
          f"len={report['episode_length_mean']:.1f} "
          f"max|a|={statistics['max_abs_action']:.3f} "
          f"any-dim-over-clip={statistics['fraction_steps_any_dim_over_clip']:.3f} "
          f"dim-steps-over-clip={statistics['fraction_dimsteps_over_clip']:.4f}", flush=True)
    print(f"[probe] wrote {destination}", flush=True)

    if args.wandb:
        _log_to_wandb(report, out_dir, config, args)
    return report


# --------------------------------------------------------------------------
# replay -- shared observations, and the diffusion diagnostics
# --------------------------------------------------------------------------


def observation_dependence(
    policy: "PolicyUnderTest",
    observations: torch.Tensor,
    device: str,
    draws: int = 64,
    sampler: str = "ode",
) -> dict[str, Any]:
    """How much of the action's variance is explained by the observation?

    The question a marginal action distribution cannot answer. Each observation is
    sampled ``draws`` times, and the variance is split:

        between  = Var over observations of the per-observation MEAN action
        total    = Var over every (observation, draw) pair
        ratio    = between / total

    A deterministic policy re-draws nothing, so every draw is identical, `between`
    equals `total`, and the ratio is exactly 1.0 -- which is the control that
    proves the estimator is wired up. A policy whose output does not depend on its
    input at all has a conditional mean that is constant, so `between` is ~0 and
    the ratio goes to 0. The ratio is therefore read directly as "the fraction of
    this policy's action variance that carries information about the state".

    Note this is measured under the DEPLOYMENT sampler. C-TruDi's ODE path is
    deterministic *given its initial latent*, but `sample` draws a fresh latent on
    every call, so at 50 Hz control the policy is stochastic in exactly this way.
    """
    observations = observations[: max(1, observations.shape[0])]
    count = observations.shape[0]
    per_joint_between = torch.zeros(policy_action_dim := 29)
    per_joint_total = torch.zeros(policy_action_dim)
    conditional_means: list[torch.Tensor] = []
    everything: list[torch.Tensor] = []

    with torch.no_grad():
        for index in range(count):
            single = observations[index : index + 1].to(device).repeat(draws, 1)
            conditioned = policy.normalizer(single)
            if policy.is_diffusion:
                actions = policy.forward(conditioned, sampler=sampler, generator=None)
            else:
                actions = policy.forward(conditioned)
            actions = actions.detach().to("cpu", torch.float32)
            conditional_means.append(actions.mean(dim=0))
            everything.append(actions)

    means = torch.stack(conditional_means)            # (count, 29)
    pooled = torch.cat(everything)                    # (count * draws, 29)
    per_joint_between = means.var(dim=0, unbiased=False)
    per_joint_total = pooled.var(dim=0, unbiased=False)
    ratio = (per_joint_between / per_joint_total.clamp_min(1e-12))
    return {
        "observations": count,
        "draws_per_observation": draws,
        "sampler": sampler,
        "variance_explained_by_observation": float(
            per_joint_between.sum() / per_joint_total.sum().clamp_min(1e-12)
        ),
        "per_joint_variance_explained": [round(float(v), 5) for v in ratio.tolist()],
        "mean_within_observation_std": float(
            torch.stack([a.std(dim=0, unbiased=False) for a in everything]).mean()
        ),
        "marginal_std": float(pooled.std(dim=0, unbiased=False).mean()),
    }


def diffusion_diagnostics(
    policy: PolicyUnderTest, observations: torch.Tensor, device: str, batch: int = 2048
) -> dict[str, Any]:
    """The TruDi-only quantities, all of them from the checkpoint alone.

    ``DiffusionActor.sample(..., return_trace=True)`` already returns every
    intermediate latent, so nothing here needs a change to ``trudi/diffusion.py``.
    The trace is stochastic (SDE), which is what the entropy proxy and the
    per-step displacement are defined against; the ODE path used for deployment
    has zero injected noise and would report a displacement that is a property of
    the schedule alone.
    """
    actor = policy.trainer.actor
    normalizer = policy.trainer.actor_normalizer
    steps = int(actor.steps)

    latent_displacement = torch.zeros(steps)
    action_displacement = torch.zeros(steps)
    entropy_per_step = torch.zeros(steps)
    drift_norm = torch.zeros(steps)
    noise_norm = torch.zeros(steps)
    score_norm = torch.zeros(steps)
    prior_norm = torch.zeros(steps)
    eta_per_step: list[float] = []
    std_per_step: list[float] = []
    kl_per_state: list[torch.Tensor] = []
    terminal_std: list[float] = []
    initial_std: list[float] = []
    counted = 0

    reference = policy.trainer.reference_actor if hasattr(policy.trainer, "reference_actor") else None

    with torch.no_grad():
        for start in range(0, observations.shape[0], batch):
            chunk = observations[start : start + batch].to(device)
            conditioned = normalizer(chunk)
            _, trace = actor.sample(conditioned, sampler="sde", return_trace=True)
            size = chunk.shape[0]
            counted += size
            initial_std.append(float(trace.latents[0].std()))
            terminal_std.append(float(trace.latents[-1].std()))
            for step in range(steps):
                before, after = trace.latents[step], trace.latents[step + 1]
                latent_displacement[step] += float(
                    torch.linalg.vector_norm(after - before, dim=-1).sum()
                )
                action_displacement[step] += float(
                    torch.linalg.vector_norm(torch.tanh(after) - torch.tanh(before), dim=-1).sum()
                )
                # The entropy proxy `l`: the per-step transition entropy the DIME
                # objective rewards, read off the same trace the objective uses.
                entropy_per_step[step] += float(
                    (-actor.transition_log_prob(after, before, conditioned, step)).sum()
                )
                eta, transition_std = actor.transition_coefficients(step)
                score = actor.denoising_score(before, conditioned, step)
                prior_score = -before / (actor.initial_std ** 2)
                drift = eta * (prior_score + score)
                drift_norm[step] += float(torch.linalg.vector_norm(drift, dim=-1).sum())
                noise_norm[step] += float(
                    torch.linalg.vector_norm(transition_std * trace.noises[step], dim=-1).sum()
                )
                score_norm[step] += float(torch.linalg.vector_norm(score, dim=-1).sum())
                prior_norm[step] += float(torch.linalg.vector_norm(prior_score, dim=-1).sum())
                if start == 0:
                    eta_per_step.append(float(eta.mean()))
                    std_per_step.append(float(transition_std.mean()))
            if reference is not None:
                # The per-state trust-region estimate, computed with the SAME
                # formula per_step_dime_loss uses, against the checkpoint's own
                # stored reference actor.
                per_state = torch.zeros(size, device=device)
                for step in range(steps):
                    latent = trace.latents[step]
                    mean = actor.transition_mean(latent, conditioned, step)
                    _, std = actor.transition_coefficients(step)
                    old_mean = reference.transition_mean(latent, conditioned, step)
                    _, old_std = reference.transition_coefficients(step)
                    kl = (
                        torch.log(old_std / std)
                        + (std.square() + (mean - old_mean).square()) / (2.0 * old_std.square())
                        - 0.5
                    )
                    per_state += kl.sum(dim=-1)
                kl_per_state.append((per_state / steps).cpu())

    scale = max(counted, 1)
    result: dict[str, Any] = {
        # Per-step decomposition of the displacement into the two things that
        # actually move the latent. `transition_mean` is
        # `latent + eta * (prior_score + score)`, so the drift is the eta term and
        # the rest is the injected `std * noise`. Splitting them is what turns
        # "the profile is flat" into a statement about WHICH term is flat, and it
        # is computed entirely from the trace the sampler already returns.
        "drift_norm": [float(v / scale) for v in drift_norm.tolist()],
        "noise_norm": [float(v / scale) for v in noise_norm.tolist()],
        "score_norm": [float(v / scale) for v in score_norm.tolist()],
        "prior_score_norm": [float(v / scale) for v in prior_norm.tolist()],
        "eta": eta_per_step,
        "transition_std": std_per_step,
        "denoising_steps": steps,
        # Reported newest-noise-first (n = steps..1), the handoff's indexing.
        "latent_displacement": [float(v / scale) for v in latent_displacement.tolist()],
        "action_displacement": [float(v / scale) for v in action_displacement.tolist()],
        "entropy_per_step": [float(v / scale) for v in entropy_per_step.tolist()],
        "entropy_proxy_mean": float(entropy_per_step.sum() / (scale * steps)),
        "initial_sample_std": float(sum(initial_std) / max(len(initial_std), 1)),
        "initial_std_config": float(actor.initial_std),
        "terminal_latent_std": float(sum(terminal_std) / max(len(terminal_std), 1)),
        "states": counted,
    }
    if kl_per_state:
        flat = torch.cat(kl_per_state)
        result["trust_region"] = {
            "kl_bound": float(policy.config["diffusion"]["kl_bound"]),
            "mean": float(flat.mean()),
            "max": float(flat.max()),
            "fraction_over_bound": float(
                (flat > float(policy.config["diffusion"]["kl_bound"])).float().mean()
            ),
            "histogram": flat[: min(flat.numel(), 20000)].tolist(),
            # Read this before reading the numbers above. `polyak: 1.0`
            # (configs/trudi/shared.yaml) overwrites reference_actor with actor
            # after EVERY update, and a checkpoint is written after an update, so
            # the stored reference is bit-identical to the stored actor and this
            # KL is identically zero by construction. It is not evidence that the
            # trust region never binds during training -- that quantity is a
            # TRAINING-time measurement and is out of this handoff's scope.
            "degenerate_by_construction": True,
        }
    return result


def run_replay(args: argparse.Namespace) -> dict[str, Any]:
    dump = torch.load(args.observations, map_location="cpu", weights_only=False)
    observations: torch.Tensor = dump["observations"]
    flat_obs = observations.reshape(-1, observations.shape[-1])
    if args.max_states and flat_obs.shape[0] > args.max_states:
        stride = math.ceil(flat_obs.shape[0] / args.max_states)
        flat_obs = flat_obs[::stride]
    scale = dump["scale"]
    offset = dump["offset"]
    joint_names = dump["joint_names"]

    source_tag = dump["policy_tag"]
    entries: dict[str, Any] = {}
    for spec in args.policy:
        policy = build_policy(spec, args.device, args.family, None)
        with torch.no_grad():
            chunks = []
            for start in range(0, flat_obs.shape[0], args.batch):
                chunk = flat_obs[start : start + args.batch].to(args.device)
                conditioned = policy.normalizer(chunk)
                if policy.is_diffusion:
                    generator = torch.Generator(device=args.device).manual_seed(
                        int(policy.config["diffusion"]["deployment_seed"])
                    )
                    action = policy.forward(conditioned, sampler=args.sampler, generator=generator)
                else:
                    action = policy.forward(conditioned)
                chunks.append(action.detach().to("cpu", torch.float32))
            actions = torch.cat(chunks)
        # One "episode" of every state, since a replay has no episode structure:
        # the validity mask is all-true by construction here.
        stats = action_statistics(
            actions.unsqueeze(1),
            [float(actions.shape[0])],
            None if args.clip is None or args.clip <= 0 else float(args.clip),
            scale,
            offset,
            joint_names,
        )
        entry: dict[str, Any] = {**policy.provenance(), "action_statistics": stats}
        if args.observation_dependence:
            # Run for EVERY policy, not just the diffusion one: a deterministic PPO
            # actor must come back at exactly 1.0, and that is the control which
            # shows the estimator is measuring what it claims to.
            entry["observation_dependence"] = observation_dependence(
                policy, flat_obs[: args.dependence_states], args.device,
                args.dependence_draws, args.sampler,
            )
        if policy.is_diffusion and args.diffusion_diagnostics:
            entry["diffusion"] = diffusion_diagnostics(
                policy, flat_obs[: args.diffusion_states], args.device
            )
        entries[policy.tag] = entry
        entry["_actions"] = actions

    # Pairwise agreement on the SHARED states. This is the number that separates
    # "these policies want different action magnitudes" from "these policies
    # visited different states" -- the marginal distributions of two independent
    # rollouts cannot tell them apart.
    pairs: list[dict[str, Any]] = []
    tags = list(entries)
    for i, left in enumerate(tags):
        for right in tags[i + 1 :]:
            a, b = entries[left]["_actions"], entries[right]["_actions"]
            difference = a - b
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "mean_abs_difference": float(difference.abs().mean()),
                    "mean_l2_difference": float(torch.linalg.vector_norm(difference, dim=-1).mean()),
                    "per_joint": [
                        {
                            "joint": joint_names[dim] if dim < len(joint_names) else f"dim_{dim}",
                            "mean_abs_difference": float(difference[:, dim].abs().mean()),
                            # Per joint the two policies are scalars, so a cosine is
                            # meaningless; the informative pair is how much bigger one
                            # asks for (ratio) and whether they move together at all
                            # (correlation). A joint with ratio ~1 and correlation ~0
                            # is two policies of the same scale doing different things.
                            "magnitude_ratio": float(
                                a[:, dim].abs().mean() / b[:, dim].abs().mean().clamp_min(1e-9)
                            ),
                            "correlation": _correlation(a[:, dim], b[:, dim]),
                        }
                        for dim in range(difference.shape[-1])
                    ],
                    "cosine_similarity": float(
                        torch.nn.functional.cosine_similarity(a, b, dim=-1).mean()
                    ),
                    "magnitude_ratio": float(a.abs().mean() / b.abs().mean().clamp_min(1e-9)),
                }
            )
    for entry in entries.values():
        entry.pop("_actions", None)

    report = {
        "mode": "replay",
        "observation_source": {
            "policy_tag": source_tag,
            "task_id": dump["task_id"],
            "rows": dump["rows"],
            "dump": str(args.observations),
        },
        "states": int(flat_obs.shape[0]),
        "sampler": args.sampler,
        "policies": entries,
        "pairwise": pairs,
    }
    destination = Path(args.output or REPO_ROOT / "logs/trudi/action-probe/replay") / (
        f"replay-from-{source_tag}-{dump['rows']}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[replay] {report['states']} shared states from {source_tag}", flush=True)
    for pair in pairs:
        print(
            f"[replay] {pair['left']} vs {pair['right']}: "
            f"mean|da|={pair['mean_abs_difference']:.4f} "
            f"cos={pair['cosine_similarity']:.3f} "
            f"magnitude_ratio={pair['magnitude_ratio']:.3f}",
            flush=True,
        )
    print(f"[replay] wrote {destination}", flush=True)
    return report


# --------------------------------------------------------------------------
# wandb
# --------------------------------------------------------------------------


def _flat_scalars(report: dict[str, Any]) -> dict[str, float]:
    stats = report.get("action_statistics", {})
    scalars = {
        "fall_rate": report["fall_rate"],
        "episode_length_mean": report["episode_length_mean"],
        "return_mean": report["return_mean"],
        "terminated_fraction": report["terminated_fraction"],
    }
    for key in (
        "max_abs_action",
        "max_abs_action_over_clip",
        "fraction_steps_any_dim_over_clip",
        "fraction_dimsteps_over_clip",
        "fraction_dimsteps_saturated",
        "mean_abs_action",
    ):
        if key in stats:
            scalars[key] = stats[key]
    return {k: float(v) for k, v in scalars.items() if isinstance(v, (int, float))}


def _log_to_wandb(report: dict[str, Any], out_dir: Path, config: dict[str, Any], args) -> None:
    from scaldp.runs.telemetry import RunLogger

    os.environ.setdefault("WANDB_MODE", "online")
    logger = RunLogger(
        True,
        project=args.wandb_project,
        run_name=args.wandb_name or f"probe-{report['policy_tag']}-{report['cell']}",
        config=config,
        log_root=out_dir / "wandb",
    )
    try:
        logger.log(_flat_scalars(report), prefix="probe", step=args.step)
    finally:
        logger.finish()


# --------------------------------------------------------------------------
# figures — v2 helpers (2026-08-24)
#
# Improvements requested after the study record closed: kinematic-group
# ordering + a radians secondary axis for figures 1-2, on-curve annotations
# + a drift/noise decomposition for figure 3, and a G1 kinematic-tree
# overlay (figure 4). Everything here writes NEW filenames alongside the
# originals, which stay the study doc's reference artifacts.
#
# Honesty rules carried over from the record (action-distribution-study.md
# §3-§4): binding (PPO, clip at 1.0) and saturation (TruDi, |a|>0.99) are
# DIFFERENT quantities and every shared visual says so; titles stay
# diagnostic, never "result" framing; policy tags are kept verbatim.
# --------------------------------------------------------------------------

# Kinematic grouping of the 29-dimensional action vector, in tree order:
# hip -> knee -> ankle per leg, then the waist chain, then shoulder ->
# elbow -> wrist per arm. This is also the order the action manager
# resolves, but it is declared here explicitly so the figures state their
# own ordering instead of inheriting it by accident.
_KINEMATIC_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("left leg", (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    )),
    ("right leg", (
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    )),
    ("waist", ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")),
    ("left arm", (
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
        "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    )),
    ("right arm", (
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
        "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    )),
)

# Left/right distinguished by lightness within a limb family (legs blue,
# arms orange, waist neutral) so the grouping survives greyscale printing.
_GROUP_COLORS = {
    "left leg": "#2166AC",
    "right leg": "#92C5DE",
    "waist": "#8A8A8A",
    "left arm": "#B35806",
    "right arm": "#F4A962",
}

_FAMILY_ORDER = {"stairs": 0, "slopes": 1, "rough": 2, "waves": 3}


def _kinematic_order(joints: list[str]) -> list[str] | None:
    """The 29 joints in kinematic order, or None if the data disagrees."""
    flat = [name for _, members in _KINEMATIC_GROUPS for name in members]
    if sorted(flat) == sorted(joints):
        return flat
    return None


def _short_joint(name: str) -> str:
    return name.removesuffix("_joint")


def _joint_scales(cells: list[dict[str, Any]]) -> dict[str, float]:
    """Per-joint action scale, keyed by joint NAME.

    Read from the stored `per_joint_target` blocks, which the probe filled
    from the RESOLVED action manager (study §3: the constant is keyed by
    name, the action vector by position, and only the resolved term knows
    the mapping). Verified identical across all five cells at render time.
    """
    for cell in cells:
        targets = cell["action_statistics"].get("per_joint_target")
        if targets:
            return {entry["joint"]: float(entry["scale"]) for entry in targets}
    return {}


def _sorted_cells(cells: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """PPO experts first (stairs, slopes, rough, waves), ctrudi last."""
    ppo = sorted(
        (c for c in cells if c["policy_kind"] == "ppo"),
        key=lambda c: _FAMILY_ORDER.get(str(c.get("family")), 9),
    )
    others = [c for c in cells if c["policy_kind"] != "ppo"]
    return ppo, others


# ---- G1 kinematic tree -----------------------------------------------------

_G1_XML = REPO_ROOT / "unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/g1.xml"
# NOTE: g1.xml, not g1_23dof.xml -- the 23-DoF model lacks waist_roll/pitch
# and wrist_pitch/yaw, i.e. 6 of the 29 action dimensions. g1.xml is the
# model g1_constants.G1_XML points at, so it is the tree the probe's action
# vector is ordered by. Read-only; nothing in the submodule is touched.


def _quat_multiply(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_rotate(q: tuple[float, ...], v: tuple[float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = q
    vx, vy, vz = v
    cross1 = (y * vz - z * vy, z * vx - x * vz, x * vy - y * vx)
    cross2 = (
        y * cross1[2] - z * cross1[1],
        z * cross1[0] - x * cross1[2],
        x * cross1[1] - y * cross1[0],
    )
    return (
        vx + 2.0 * (w * cross1[0] + cross2[0]),
        vy + 2.0 * (w * cross1[1] + cross2[1]),
        vz + 2.0 * (w * cross1[2] + cross2[2]),
    )


def _g1_tree() -> dict[str, Any]:
    """Zero-configuration forward kinematics of the G1, parsed from the MJCF.

    Only body `pos`/`quat` attributes are used (the zero-configuration tree
    geometry), plus the foot/palm sites and the head collision sphere as
    terminal effectors. No MuJoCo, no meshes, no dynamic pose: this is a
    schematic of WHICH joints exist and where they sit, not a state.
    """
    import xml.etree.ElementTree as ET

    def _vec(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
        # Length-generic: positions are 3-vectors, quaternions (w, x, y, z)
        # are 4-vectors.
        if text is None:
            return default
        return tuple(float(token) for token in text.split())

    joints: dict[str, tuple[float, float, float]] = {}
    sites: dict[str, tuple[float, float, float]] = {}
    edges: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []

    def walk(body: ET.Element, parent_pos, parent_quat) -> tuple[float, float, float]:
        origin = parent_pos if parent_pos is not None else (0.0, 0.0, 0.0)
        pos = _vec(body.get("pos"), (0.0, 0.0, 0.0))
        quat = _vec(body.get("quat"), (1.0, 0.0, 0.0, 0.0))
        rotated = _quat_rotate(parent_quat, pos)
        world = (origin[0] + rotated[0], origin[1] + rotated[1], origin[2] + rotated[2])
        world_quat = _quat_multiply(parent_quat, quat)
        if parent_pos is not None:
            edges.append((parent_pos, world))
        for joint in body.findall("joint"):
            name = joint.get("name")
            if name and name != "floating_base_joint":
                joints[name] = world
        for site in body.findall("site"):
            site_pos = _vec(site.get("pos"), (0.0, 0.0, 0.0))
            site_name = site.get("name", "")
            offset = _quat_rotate(world_quat, site_pos)
            site_world = (world[0] + offset[0], world[1] + offset[1], world[2] + offset[2])
            sites[site_name] = site_world
            edges.append((world, site_world))
        for child in body.findall("body"):
            walk(child, world, world_quat)
        return world

    root = ET.parse(_G1_XML).getroot().find("worldbody").find("body")  # type: ignore[union-attr]
    pelvis = walk(root, None, (1.0, 0.0, 0.0, 0.0))
    # Head marker for the schematic: the head collision sphere sits 0.43 m
    # above the torso origin (g1.xml `head_collision`), and the torso origin
    # is exactly the waist_pitch joint location in this tree.
    torso_top = joints.get("waist_pitch_joint", pelvis)
    head = (torso_top[0], torso_top[1], torso_top[2] + 0.43)
    return {"joints": joints, "edges": edges, "sites": sites, "pelvis": pelvis, "head": head}


def _group_spans(axis, label_y: float = 1.035, fontsize: float = 7.5) -> None:
    """Alternating background spans + colored headers per kinematic group.

    Assumes the x axis is slot-indexed in `_KINEMATIC_GROUPS` order.
    """
    start = 0
    for index, (name, members) in enumerate(_KINEMATIC_GROUPS):
        end = start + len(members)
        if index % 2 == 1:
            axis.axvspan(start - 0.5, end - 0.5, color="0.88", alpha=0.45, zorder=0, lw=0)
        mid = (start + end - 1) / 2.0
        axis.text(
            mid, label_y, name.upper(), transform=axis.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=fontsize, fontweight="bold",
            color=_GROUP_COLORS[name],
        )
        start = end


def _figure1_v2(save, cells: list[dict[str, Any]], ordered: list[str],
                scales: dict[str, float], plt) -> None:
    """Per-joint binding/saturation, joints in kinematic order.

    Same honesty contract as the original figure 1 — PPO bars show the share
    of steps the clip at 1.0 would alter, the ctrudi bar shows the share of
    steps pinned against its own tanh rail (|a| > 0.99); solid vs hatched
    keeps the two apart. v2 adds the kinematic grouping, group colors and
    the radians note.
    """
    slot = {name: index for index, name in enumerate(ordered)}
    group_of = {name: group for group, members in _KINEMATIC_GROUPS for name in members}
    knee = scales.get("left_knee_joint", 0.3507)
    ankle = scales.get("left_ankle_pitch_joint", 0.4386)

    figure, axis = plt.subplots(figsize=(16, 6.8))
    width = 0.8 / max(len(cells), 1)
    for index, cell in enumerate(cells):
        stats = {entry["joint"]: entry for entry in cell["action_statistics"]["per_joint"]}
        diffusion = cell["policy_kind"] == "ctrudi"
        key = "saturation_fraction" if diffusion else "binding_fraction"
        for name in ordered:
            axis.bar(
                slot[name] + index * width, stats[name][key], width=width * 0.94,
                color=_GROUP_COLORS[group_of[name]],
                hatch="//" if diffusion else None,
                edgecolor="#3a3a3a" if diffusion else "#5a5a5a",
                linewidth=0.4,
            )
        axis.plot([], [], color="0.35", linewidth=8,
                  label=f"{cell['policy_tag']} ({cell['task_id'].replace('Unitree-G1-', '')}) — "
                        + ("tanh-saturated |a|>0.99" if diffusion else "clipped at 1.0"))
    _group_spans(axis)
    axis.set_xticks([j + 0.4 for j in range(len(ordered))])
    axis.set_xticklabels([_short_joint(name) for name in ordered], rotation=90, fontsize=6)
    axis.set_ylabel("fraction of steps")
    axis.set_xlim(-0.5, len(ordered) - 0.5)
    axis.set_title(
        "Per-joint action-limit contact — joints in kinematic order\n"
        "Solid = unbounded PPO cut by a clip at 1.0.  Hatched = tanh-bounded ctrudi pinned at |a|>0.99.\n"
        "DIFFERENT QUANTITIES: a clip removes authority the policy asked for; saturation is the policy's own ceiling.\n"
        f"In radians: the clip at 1.0 = {knee:.3f} rad knee travel, {ankle:.3f} rad ankle-pitch "
        f"(raw action x per-joint scale).",
        fontsize=9,
    )
    axis.legend(fontsize=7, loc="upper left")
    save(figure, "1-binding-saturation-per-joint-v2.png")


def _figure2_v2(save, cells: list[dict[str, Any]], ordered: list[str],
                scales: dict[str, float], plt) -> None:
    """Per-joint action distributions, kinematic order + radians axis.

    Violin bodies are group-colored, the per-policy median is a policy-
    colored dot, and a secondary y-axis converts raw action to commanded
    joint offset in radians at the knee's calibration (per-joint scales
    differ, so the axis is a reference calibration, stated as such).
    """
    import numpy as np
    from matplotlib.ticker import FuncFormatter

    slot = {name: index for index, name in enumerate(ordered)}
    group_of = {name: group for group, members in _KINEMATIC_GROUPS for name in members}
    knee = scales.get("left_knee_joint", 0.3507)
    ankle = scales.get("left_ankle_pitch_joint", 0.4386)
    hip = scales.get("left_hip_pitch_joint", 0.5475)
    wrist = scales.get("left_wrist_pitch_joint", 0.0745)

    figure, axis = plt.subplots(figsize=(16, 7))
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    offsets = [(index - (len(cells) - 1) / 2) * (0.8 / max(len(cells), 1)) for index in range(len(cells))]
    for index, cell in enumerate(cells):
        stats = {entry["joint"]: entry for entry in cell["action_statistics"]["per_joint"]}
        data = [stats[name]["sample"] for name in ordered]
        positions = [slot[name] + offsets[index] for name in ordered]
        parts = axis.violinplot(
            data, positions=positions, widths=0.8 / max(len(cells), 1) * 0.95,
            showextrema=False, showmedians=False,
        )
        colour = palette[index % len(palette)]
        for name, body in zip(ordered, parts["bodies"]):
            group_colour = _GROUP_COLORS[group_of[name]]
            body.set_facecolor(group_colour)
            body.set_edgecolor(group_colour)
            body.set_alpha(0.5)
        # Median of the drawn subsample, as a policy-coloured dot: the violin
        # is the distribution, the dot says which policy it belongs to.
        medians = [float(np.median(stats[name]["sample"])) for name in ordered]
        axis.scatter(positions, medians, s=7, color=colour, zorder=5,
                     edgecolor="white", linewidth=0.3)
        axis.plot([], [], color=colour, marker="o", markersize=4, linestyle="none",
                  label=f"{cell['policy_tag']} ({cell['task_id'].replace('Unitree-G1-', '')})")
    _group_spans(axis)
    axis.axhline(1.0, color="k", linestyle="--", linewidth=0.8)
    axis.axhline(-1.0, color="k", linestyle="--", linewidth=0.8)
    axis.set_xticks(range(len(ordered)))
    axis.set_xticklabels([_short_joint(name) for name in ordered], rotation=90, fontsize=6)
    axis.set_xlim(-0.5, len(ordered) - 0.5)
    axis.set_ylabel("raw action (pre-scale)")
    axis.set_title(
        "Per-joint action distribution, each policy on its own rollout — joints in kinematic order\n"
        "Violin = stored subsample; dot = its median. Group colour = kinematic group.\n"
        f"Dashed rails: action limit ±1.0 = ±{knee:.3f} rad knee / ±{ankle:.3f} rad ankle-pitch commanded offset.",
        fontsize=9,
    )
    axis.legend(fontsize=7, loc="upper left")

    # Secondary axis: raw -> commanded joint offset, calibrated at the knee.
    # Per-joint scales differ (hip pitch/yaw 0.548 ... wrist pitch/yaw 0.075),
    # so this is a stated reference calibration, not an exact per-joint read.
    twin = axis.twinx()
    twin.set_ylim(axis.get_ylim())
    twin.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * knee:.2f}"))
    twin.set_ylabel(f"commanded joint offset (rad) — knee calibration x{knee:.3f} rad/unit\n"
                    f"per-joint scale varies: {hip:.3f} hip pitch/yaw ... {wrist:.3f} wrist pitch/yaw",
                    fontsize=8)

    # One worked example, computed from the stored stats (not hardcoded).
    for cell in cells:
        if cell["policy_kind"] != "ppo":
            continue
        entry = next(e for e in cell["action_statistics"]["per_joint"] if e["joint"] == "left_knee_joint")
        index = cells.index(cell)
        x_pos = slot["left_knee_joint"] + offsets[index]
        p99 = entry["p99"]
        axis.scatter([x_pos], [p99], marker="*", s=90, color="#B35806", zorder=6,
                     edgecolor="k", linewidth=0.4)
        axis.annotate(
            f"{cell['policy_tag']} left knee p99 = {p99:.2f} raw\n"
            f"= {p99 * knee:.2f} rad commanded (clip at 1.0 would give {knee:.2f} rad)",
            xy=(x_pos, p99), xytext=(0.60, 0.93), textcoords="axes fraction",
            fontsize=7.5, ha="left", va="top",
            arrowprops=dict(arrowstyle="->", color="#B35806", lw=0.9,
                            connectionstyle="arc3,rad=-0.15"),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#B35806", lw=0.7, alpha=0.9),
        )
        break
    save(figure, "2-action-distribution-violins-v2.png")


def _figure3_v2(save, diffusion: list[tuple[str, dict[str, Any]]], plt) -> None:
    """Denoising displacement, annotated, plus the drift/noise decomposition.

    Honesty contract: legend keeps the FULL checkpoint tags; the untrained
    control keeps its tag with a parenthetical descriptor; every annotated
    number is computed from the stored blocks, never hardcoded.
    """
    import numpy as np
    from matplotlib.lines import Line2D

    if not diffusion:
        return
    # The one-iteration smoke checkpoint named in study §1 -- kept, but drawn
    # thin and marked, so its flat profile is never read as a trained result.
    def _is_control(tag: str) -> bool:
        return "2026-08-18_14-54-45" in tag

    trained = [(tag, block) for tag, block in diffusion if not _is_control(tag)]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10.5, 9.2), sharex=True)
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for index, (tag, block) in enumerate(diffusion):
        steps = block["denoising_steps"]
        xs = list(range(steps, 0, -1))
        colour = palette[index % len(palette)]
        thin = _is_control(tag)
        label = f"{tag} (untrained control)" if thin else tag
        top.plot(xs, block["latent_displacement"], marker="o", color=colour,
                 linewidth=1.1 if thin else 1.6, markersize=3.5, alpha=0.6 if thin else 1.0)
        top.plot(xs, block["action_displacement"], marker="s", linestyle="--", color=colour,
                 linewidth=1.0 if thin else 1.3, markersize=3.0, alpha=(0.5 if thin else 0.85))
        bottom.plot(xs, block["drift_norm"], linestyle="-", color=colour,
                    linewidth=1.0 if thin else 2.0, alpha=0.55 if thin else 1.0,
                    label=label)
        bottom.plot(xs, block["noise_norm"], linestyle=":", color=colour,
                    linewidth=0.9 if thin else 1.2, alpha=0.5 if thin else 0.8)

    for axis in (top, bottom):
        axis.invert_xaxis()
        axis.set_ylabel(r"mean $\|a^{n-1}-a^{n}\|_2$")
        axis.grid(True, axis="y", alpha=0.25, linewidth=0.5)
    bottom.set_xlabel("denoising step n  (noisiest first; SDE traces)")

    # (ii) initial vs terminal latent std, per policy, computed from the blocks.
    std_lines = ["latent std, initial $\\to$ terminal (EXPANDS, not contracts):"]
    for tag, block in diffusion:
        marker = "  (control)" if _is_control(tag) else ""
        std_lines.append(f"  {tag}: {block['initial_sample_std']:.2f} $\\to$ "
                         f"{block['terminal_latent_std']:.2f}{marker}")
    top.text(0.985, 0.975, "\n".join(std_lines), transform=top.transAxes,
             fontsize=6.8, ha="right", va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.35", fc="#fffbe8", ec="0.6", lw=0.6))

    # Reference line: the initial latent's own norm, initial_std * sqrt(dim).
    z0_norm = diffusion[0][1]["initial_std_config"] * np.sqrt(29)
    top.axhline(z0_norm, color="0.45", linestyle=":", linewidth=1.0)
    top.text(0.01, z0_norm, f"  $\\|z_0\\| \\approx$ {diffusion[0][1]['initial_std_config']:.1f}$\\cdot\\sqrt{{29}}$ "
             f"= {z0_norm:.1f}", transform=top.get_yaxis_transform(), fontsize=7,
             va="bottom", color="0.35")

    # (i) the step 8 -> 7 drop, with the ratio computed from the trained blocks.
    if trained:
        ratios = [block["latent_displacement"][0] / block["latent_displacement"][1]
                  for _, block in trained]
        tag0, block0 = trained[0]
        top.annotate(
            f"8$\\to$7 drop x{min(ratios):.1f}-{max(ratios):.1f} (trained):\n"
            "step 0 replaces the latent;\nthe remaining 7 steps correct",
            xy=(7, block0["latent_displacement"][1]),
            xytext=(0.42, 0.55), textcoords="axes fraction",
            fontsize=7.5, ha="left",
            arrowprops=dict(arrowstyle="->", color="0.25", lw=1.0,
                            connectionstyle="arc3,rad=0.2"),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", lw=0.6),
        )
        drift_ratios = [block["drift_norm"][0] / max(block["noise_norm"][0], 1e-9)
                        for _, block in trained]
        tail_ratios = [block["noise_norm"][-1] / max(block["drift_norm"][-1], 1e-9)
                       for _, block in trained]
        bottom.text(
            0.02, 0.97,
            f"step 8: drift exceeds injected noise\nx{min(drift_ratios):.1f}-{max(drift_ratios):.1f} "
            f"(trained checkpoints)\nlate steps: noise $\\geq$ drift\n(median x{float(np.median(tail_ratios)):.1f})",
            transform=bottom.transAxes, fontsize=7.5, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#eef6ee", ec="0.5", lw=0.6),
        )

    style_handles = [
        Line2D([0], [0], color="k", marker="o", markersize=4, label="latent displacement"),
        Line2D([0], [0], color="k", marker="s", linestyle="--", markersize=3.5,
               label="post-tanh action displacement"),
    ]
    top.legend(handles=style_handles, fontsize=7.5, loc="upper left")
    bottom.legend(fontsize=7, loc="center left", title="drift (—) vs injected noise (···)",
                  title_fontsize=7.5)
    figure.suptitle(
        "Per-denoising-step displacement, annotated, with drift/noise decomposition\n"
        "Each checkpoint on its own replay's shared states (its terrain expert's recorded observations).\n"
        "Diagnostic measurement of the sampler — not an evaluation result. Full checkpoint tags verbatim.",
        fontsize=9.5,
    )
    save(figure, "3-denoising-displacement-v2.png")


def _figure4_robot_overlay(save, cells: list[dict[str, Any]],
                           scales: dict[str, float], plt) -> None:
    """The G1 kinematic tree with per-joint action-limit contact.

    Front view (top row) and side view (bottom row) from zero-configuration
    FK of the MJCF. PPO panels: circles on a warm scale = clip binding.
    ctrudi panel: squares on a cool scale = tanh saturation. DIFFERENT
    quantities, separate colorbars, never one scale.
    """
    import math

    import matplotlib
    import numpy as np
    from matplotlib import cm as cm_mod
    from matplotlib.colors import Normalize

    tree = _g1_tree()
    joints = tree["joints"]
    ordered = _kinematic_order(list(joints.keys()))
    if ordered is None:
        print("[figures] figure 4 skipped: XML joints do not match the kinematic grouping", flush=True)
        return
    ppo_cells, other_cells = _sorted_cells(cells)
    panels = ppo_cells + other_cells

    bind_cmap = matplotlib.colormaps["YlOrRd"]
    sat_cmap = matplotlib.colormaps["BuPu"]
    knee = scales.get("left_knee_joint", 0.3507)
    ankle = scales.get("left_ankle_pitch_joint", 0.4386)
    hip = scales.get("left_hip_pitch_joint", 0.5475)
    wrist = scales.get("left_wrist_pitch_joint", 0.0745)

    abbreviations = {
        "hip_pitch_joint": "hip-p", "hip_roll_joint": "hip-r", "hip_yaw_joint": "hip-y",
        "knee_joint": "knee", "ankle_pitch_joint": "ank-p", "ankle_roll_joint": "ank-r",
        "waist_yaw_joint": "w-yaw", "waist_roll_joint": "w-roll", "waist_pitch_joint": "w-pitch",
        "shoulder_pitch_joint": "sh-p", "shoulder_roll_joint": "sh-r", "shoulder_yaw_joint": "sh-y",
        "elbow_joint": "elb", "wrist_roll_joint": "wr-r", "wrist_pitch_joint": "wr-p",
        "wrist_yaw_joint": "wr-y",
    }
    group_of = {name: group for group, members in _KINEMATIC_GROUPS for name in members}
    side_of = {
        "left leg": 1.0, "left arm": 1.0, "right leg": -1.0, "right arm": -1.0, "waist": 1.0,
    }

    def project(point, view: str, shift: float = 0.0):
        x, y, z = point
        return ((y + shift) if view == "front" else (x + shift), z)

    def spread(names: list[str], view: str, shift: float = 0.0):
        """Explode nodes that coincide in this projection (leader lines drawn).

        Deterministic greedy spiral; runs in kinematic order so the figure is
        reproducible. Coincidence is real here: the three wrist joints share
        a front-view position, and left/right limbs overlap in side view.
        """
        gap, radius = 0.024, 0.036
        originals = [project(joints[name], view, shift) for name in names]
        placed: list[tuple[float, float]] = []
        result: dict[str, tuple[float, float, bool, float, float]] = {}
        for index, name in enumerate(names):
            h, v = originals[index]
            untouched = [p for i, p in enumerate(originals) if i != index]

            def clash(candidate, existing):
                return any(abs(candidate[0] - q[0]) < gap and abs(candidate[1] - q[1]) < gap
                           for q in existing)

            moved = False
            # Only a node that collides with an ALREADY-placed node moves, so
            # the first of a coincident pair keeps its true position and the
            # duplicate is the one with the leader line.
            if clash((h, v), placed):
                for angle in range(0, 360, 30):
                    candidate = (h + radius * math.cos(math.radians(angle)),
                                 v + radius * math.sin(math.radians(angle)))
                    if not clash(candidate, placed + untouched):
                        h, v, moved = candidate[0], candidate[1], True
                        break
            result[name] = (h, v, moved, originals[index][0], originals[index][1])
            placed.append((h, v))
        return result

    def draw_skeleton(axis, view: str, shift: float = 0.0, lw: float = 1.6):
        for start, end in tree["edges"]:
            (h1, v1), (h2, v2) = project(start, view, shift), project(end, view, shift)
            if abs(h1 - h2) < 1e-9 and abs(v1 - v2) < 1e-9:
                continue
            axis.plot([h1, h2], [v1, v2], color="0.62", lw=lw, alpha=0.55, zorder=2,
                      solid_capstyle="round")
        # Cosmetic anatomy bars between existing tree nodes: pelvis (hip
        # anchors) and shoulders. Grey, thin, no data attached.
        for left, right in (("left_hip_pitch_joint", "right_hip_pitch_joint"),
                            ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint")):
            (h1, v1), (h2, v2) = project(joints[left], view, shift), project(joints[right], view, shift)
            axis.plot([h1, h2], [v1, v2], color="0.7", lw=lw * 0.8, alpha=0.5, zorder=2)
        (hv, vv) = project(joints["waist_pitch_joint"], view, shift)
        (hx, vx) = project(tree["head"], view, shift)
        axis.plot([hv, hx], [vv, vx], color="0.62", lw=lw * 0.8, alpha=0.55, zorder=2)
        axis.scatter(*project(tree["head"], view, shift), marker="o", s=24, facecolor="none",
                     edgecolor="0.45", linewidth=1.0, zorder=3)
        axis.scatter(*project(tree["pelvis"], view, shift), marker="D", s=26, facecolor="0.75",
                     edgecolor="0.35", linewidth=0.8, zorder=3)
        axis.axhline(0.0, color="k", lw=0.8, alpha=0.5, zorder=1)

    def draw_whisker(axis, entry: dict[str, Any], h: float, v: float, outward: float):
        """Raw-action IQR whisker: thin p1-p99, thick p25-p75, tick p50,
        grey ticks at the +/-1 rails. Full whisker width = +/-4 raw units."""
        def sx(action: float) -> float:
            return h + outward * (0.075 + (max(-4.0, min(4.0, action)) / 4.0) * 0.05)

        lo, hi = max(entry["p1"], -4.0), min(entry["p99"], 4.0)
        axis.plot([sx(lo), sx(hi)], [v, v], color="#39393f", lw=0.7, alpha=0.85, zorder=4)
        axis.plot([sx(max(entry["p25"], -4.0)), sx(min(entry["p75"], 4.0))], [v, v],
                  color="#39393f", lw=2.8, alpha=0.9, zorder=4, solid_capstyle="butt")
        axis.vlines(sx(entry["p50"]), v - 0.020, v + 0.020, color="k", lw=0.9, zorder=5)
        for rail in (-1.0, 1.0):
            axis.vlines(sx(rail), v - 0.013, v + 0.013, color="#9a9aa2", lw=0.8, zorder=3)

    def draw_policy_panel(axis, cell: dict[str, Any], view: str):
        stats = {entry["joint"]: entry for entry in cell["action_statistics"]["per_joint"]}
        diffusion = cell["policy_kind"] == "ctrudi"
        key = "saturation_fraction" if diffusion else "binding_fraction"
        positions = spread(ordered, view)
        draw_skeleton(axis, view)
        for name in ordered:
            h, v, moved, h0, v0 = positions[name]
            if moved:
                axis.plot([h0, h], [v0, v], color="0.55", lw=0.6, alpha=0.7, zorder=2)
            if view == "front":
                draw_whisker(axis, stats[name], h, v, side_of[group_of[name]])
            fraction = stats[name][key]
            axis.scatter([h], [v], s=16 + 130 * fraction, c=[fraction],
                         cmap=sat_cmap if diffusion else bind_cmap,
                         vmin=0.0, vmax=1.0, marker="s" if diffusion else "o",
                         edgecolor="#20242b", linewidth=0.5, zorder=6)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_edgecolor("0.8")

    figure = plt.figure(figsize=(19.5, 12.2))
    grid = figure.add_gridspec(
        2, 7, width_ratios=[1.5, 1, 1, 1, 1, 1, 0.22],
        wspace=0.04, hspace=0.10, left=0.02, right=0.965, top=0.90, bottom=0.10,
    )

    # Reference anatomy panel: labelled front + side robots.
    reference = figure.add_subplot(grid[:, 0])
    draw_skeleton(reference, "front")
    draw_skeleton(reference, "side", shift=0.62)
    front_positions = spread(ordered, "front")
    for name in ordered:
        h, v, moved, h0, v0 = front_positions[name]
        if moved:
            reference.plot([h0, h], [v0, v], color="0.55", lw=0.6, alpha=0.7, zorder=2)
        suffix = name.split("_", 1)[1] if name.split("_", 1)[0] in {"left", "right"} else name
        label = abbreviations.get(suffix, suffix)
        colour = _GROUP_COLORS[group_of[name]]
        left_side = group_of[name] in {"left leg", "left arm"}
        if left_side:
            reference.text(h - 0.016, v, label, ha="right", va="center", fontsize=5.2, color=colour)
        else:
            reference.text(h + 0.016, v, label, ha="left", va="center", fontsize=5.2, color=colour)
        reference.scatter([h], [v], s=8, color=colour, edgecolor="#20242b", linewidth=0.4, zorder=6)
    for name, tag in (("left_foot", "foot"), ("left_palm", "palm")):
        point = tree["sites"].get(name)
        if point:
            reference.text(point[1] - 0.012, point[2], tag, ha="right", va="center",
                           fontsize=5.0, color="0.4")
    reference.text(-0.16, -0.045, "FRONT", fontsize=8, fontweight="bold", color="0.3")
    reference.text(0.60, -0.045, "SIDE", fontsize=8, fontweight="bold", color="0.3")
    reference.text(-0.16, 1.29, "z = 1.3 m", fontsize=5.5, color="0.5")
    reference.text(0.005, 0.795, "pelvis (base,\nnot in action vec.)", fontsize=5.0,
                   color="0.35", ha="left", va="bottom")
    reference.set_xlim(-0.44, 0.97)
    reference.set_ylim(-0.07, 1.33)
    reference.set_aspect("equal")
    reference.set_xticks([])
    reference.set_yticks([])
    reference.set_title("anatomy (labels)", fontsize=8.5)

    for column, cell in enumerate(panels, start=1):
        diffusion = cell["policy_kind"] == "ctrudi"
        quantity = ("tanh saturation |a|>0.99\n(its own ceiling)" if diffusion
                    else "clip binding at +/-1\n(external cut)")
        front_axis = figure.add_subplot(grid[0, column])
        draw_policy_panel(front_axis, cell, "front")
        front_axis.set_xlim(-0.37, 0.37)
        front_axis.set_ylim(-0.07, 1.33)
        front_axis.set_title(
            f"{cell['policy_tag']}\n({cell['task_id'].replace('Unitree-G1-', '')}) — {quantity}",
            fontsize=7.5,
        )
        side_axis = figure.add_subplot(grid[1, column])
        draw_policy_panel(side_axis, cell, "side")
        side_axis.set_xlim(-0.10, 0.34)
        side_axis.set_ylim(-0.07, 1.33)
        headline = (cell["action_statistics"]["fraction_dimsteps_saturated"] if diffusion
                    else cell["action_statistics"]["fraction_dimsteps_over_clip"])
        word = "saturated" if diffusion else "altered by clip"
        side_axis.set_xlabel(f"dim-steps {word}: {headline * 100:.1f}%", fontsize=7)

    binding_bar = figure.add_subplot(grid[0, 6])
    first = cm_mod.ScalarMappable(norm=Normalize(0.0, 1.0), cmap=bind_cmap)
    figure.colorbar(first, cax=binding_bar)
    binding_bar.set_title("PPO — CLIP BINDING\n(circles)", fontsize=7.5)
    binding_bar.set_ylabel("fraction of steps altered\nby the clip at +/-1", fontsize=7.5)
    saturation_bar = figure.add_subplot(grid[1, 6])
    second = cm_mod.ScalarMappable(norm=Normalize(0.0, 1.0), cmap=sat_cmap)
    saturation_bar_ = figure.colorbar(second, cax=saturation_bar)
    saturation_bar_.set_label(
        "ctrudi — TANH SATURATION\nfraction of steps |a|>0.99\nA DIFFERENT QUANTITY (squares)",
        fontsize=7.5,
    )
    saturation_bar_.outline.set_linestyle("--")

    figure.suptitle(
        "G1 kinematic tree with per-joint action-limit contact — diagnostic overlay",
        fontsize=13,
    )
    figure.text(0.02, 0.955,
                "Circles, warm scale: PPO experts, clip binding. Squares, cool scale: ctrudi, tanh saturation. "
                "DIFFERENT QUANTITIES on separate color scales — never one.",
                fontsize=9, color="0.25")
    figure.text(0.02, 0.045,
                f"Whisker beside each joint (front view): raw-action distribution — thin p1-p99, thick p25-p75, black tick p50, "
                f"grey ticks the +/-1 rails; full width = +/-4 raw units.\n"
                f"+/-1 raw action = +/-{knee:.3f} rad knee, +/-{ankle:.3f} rad ankle-pitch commanded offset "
                f"(per-joint scale: {hip:.3f} hip pitch/yaw ... {wrist:.3f} wrist pitch/yaw).\n"
                f"Skeleton: zero-configuration FK from the MJCF (schematic tree, not a pose); coincident joints exploded "
                f"with leader lines for legibility; grey diamond = pelvis base (not in the action vector).\n"
                f"Policy tags verbatim — ctrudi-2026-08-11_23-13-23 is a legacy local 50M run name. "
                f"Diagnostic, not an evaluation result.",
                fontsize=7.5, color="0.3", va="top")
    save(figure, "4-robot-overlay.png")


def run_figures(args: argparse.Namespace) -> None:
    """The three figures the narrowed scope asks for.

    Scope note: the fall_rate cell chart, the max|a|/clip headline bar and the
    c(s_i) histogram are deliberately NOT drawn. The 2x2 evaluation matrix was
    dropped on 2026-08-22 -- this is an action-scale study, not an evaluation
    campaign -- and the trust-region histogram would be a picture of a constant
    zero (see `degenerate_by_construction` in the replay JSON).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(args.root)
    cells = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.rglob("cell.json"))]
    if not cells:
        raise SystemExit(f"no cell.json under {root}")
    out_dir = Path(args.output or root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def _save(figure, name: str) -> None:
        path = out_dir / name
        try:
            figure.tight_layout()
        except ValueError:
            # Gridspec figures with manually placed text can defeat the
            # layout engine; the margins were already set explicitly.
            pass
        figure.savefig(path, dpi=150)
        plt.close(figure)
        written.append(path)
        print(f"[figures] wrote {path}", flush=True)

    joints = [entry["joint"] for entry in cells[0]["action_statistics"]["per_joint"]]

    def _label(cell: dict[str, Any]) -> str:
        return f"{cell['policy_tag']} ({cell['task_id'].replace('Unitree-G1-', '')})"

    # ------------------------------------------------------------------
    # 1. Per-joint binding / saturation. THE headline.
    #
    # These are two DIFFERENT quantities and the figure says so rather than
    # implying one scale. An unbounded PPO actor can ask for 3.8 and be cut to
    # 1.0, so its bar is the share of steps the clip would alter. A C-TruDi actor
    # is tanh-bounded and can never exceed 1.0, so a clip-binding fraction is
    # identically zero for it and carries no information; its bar is the share of
    # steps pinned against the tanh rail (|a| > 0.99) instead.
    # ------------------------------------------------------------------
    figure, axis = plt.subplots(figsize=(15, 5.5))
    width = 0.8 / max(len(cells), 1)
    for index, cell in enumerate(cells):
        stats = cell["action_statistics"]["per_joint"]
        diffusion = cell["policy_kind"] == "ctrudi"
        key = "saturation_fraction" if diffusion else "binding_fraction"
        axis.bar(
            [j + index * width for j in range(len(stats))],
            [entry[key] for entry in stats],
            width=width,
            hatch="//" if diffusion else None,
            label=f"{_label(cell)} — " + ("tanh-saturated |a|>0.99" if diffusion else "clipped at 1.0"),
        )
    axis.set_xticks([j + 0.4 for j in range(len(joints))])
    axis.set_xticklabels(joints, rotation=90, fontsize=6)
    axis.set_ylabel("fraction of steps")
    axis.set_title(
        "Per-joint action-limit contact\n"
        "Solid = unbounded PPO cut by a clip at 1.0.  Hatched = tanh-bounded C-TruDi pinned at |a|>0.99.\n"
        "DIFFERENT QUANTITIES: a clip removes authority the policy asked for; saturation is the policy's own ceiling.",
        fontsize=9,
    )
    axis.legend(fontsize=7)
    _save(figure, "1-binding-saturation-per-joint.png")

    # ------------------------------------------------------------------
    # 2. Per-joint action distribution, as real violins from the stored
    #    subsample rather than a five-number summary.
    # ------------------------------------------------------------------
    figure, axis = plt.subplots(figsize=(15, 5.5))
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    offsets = [(index - (len(cells) - 1) / 2) * (0.8 / max(len(cells), 1)) for index in range(len(cells))]
    for index, cell in enumerate(cells):
        stats = cell["action_statistics"]["per_joint"]
        data = [entry["sample"] for entry in stats]
        positions = [j + offsets[index] for j in range(len(stats))]
        parts = axis.violinplot(data, positions=positions, widths=0.8 / max(len(cells), 1) * 0.95,
                                showextrema=False, showmedians=True)
        colour = palette[index % len(palette)]
        for body in parts["bodies"]:
            body.set_facecolor(colour)
            body.set_alpha(0.55)
        if "cmedians" in parts:
            parts["cmedians"].set_color(colour)
        axis.plot([], [], color=colour, linewidth=6, alpha=0.55, label=_label(cell))
    axis.axhline(1.0, color="k", linestyle="--", linewidth=0.8)
    axis.axhline(-1.0, color="k", linestyle="--", linewidth=0.8, label="action limit ±1")
    axis.set_xticks(range(len(joints)))
    axis.set_xticklabels(joints, rotation=90, fontsize=6)
    axis.set_ylabel("raw action (pre-scale)")
    axis.set_title("Per-joint action distribution, each policy on its own rollout", fontsize=10)
    axis.legend(fontsize=7)
    _save(figure, "2-action-distribution-violins.png")

    # ------------------------------------------------------------------
    # 3. Per-denoising-step displacement, from the replay JSONs.
    # ------------------------------------------------------------------
    replays = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.rglob("replay-*.json"))]
    seen: set[str] = set()
    diffusion = []
    for replay in replays:
        for tag, entry in replay["policies"].items():
            if "diffusion" in entry and tag not in seen:
                seen.add(tag)
                diffusion.append((tag, entry["diffusion"]))
    if diffusion:
        figure, axis = plt.subplots(figsize=(8, 5))
        for tag, block in diffusion:
            steps = block["denoising_steps"]
            xs = list(range(steps, 0, -1))
            axis.plot(xs, block["latent_displacement"], marker="o", label=f"{tag} — latent")
            axis.plot(xs, block["action_displacement"], marker="s", linestyle="--", label=f"{tag} — post-tanh action")
        axis.invert_xaxis()
        axis.set_xlabel("denoising step n  (noisiest first)")
        axis.set_ylabel(r"mean $\|a^{n-1}-a^{n}\|_2$")
        block = diffusion[0][1]
        axis.set_title(
            "Per-denoising-step displacement\n"
            f"initial latent std {block['initial_sample_std']:.3f}  ->  "
            f"terminal latent std {block['terminal_latent_std']:.3f}  "
            f"(config initial_std {block['initial_std_config']})",
            fontsize=10,
        )
        axis.legend(fontsize=7)
        _save(figure, "3-denoising-displacement.png")
    else:
        print("[figures] no replay carried diffusion diagnostics; skipping figure 3", flush=True)

    # ------------------------------------------------------------------
    # v2 (2026-08-24): improved variants + the robot overlay, per the
    # post-record review. NEW filenames only -- the three artifacts above
    # stay the study doc's reference figures. All numbers annotated on the
    # v2 figures are computed from the stored JSONs, never hardcoded.
    # ------------------------------------------------------------------
    scales = _joint_scales(cells)
    ordered = _kinematic_order(joints)
    if ordered is None:
        print("[figures] v2 figures 1-2 skipped: cell joints do not match the "
              "kinematic grouping", flush=True)
    else:
        ppo_cells, other_cells = _sorted_cells(cells)
        for group_name, members in _KINEMATIC_GROUPS:
            print(f"[figures] v2 kinematic group '{group_name}': "
                  f"{', '.join(_short_joint(name) for name in members)}", flush=True)
        _figure1_v2(_save, ppo_cells + other_cells, ordered, scales, plt)
        _figure2_v2(_save, ppo_cells + other_cells, ordered, scales, plt)
    _figure3_v2(_save, diffusion, plt)
    if _G1_XML.exists():
        _figure4_robot_overlay(_save, cells, scales, plt)
    else:
        print("[figures] figure 4 skipped: G1 MJCF not found", flush=True)

    if args.wandb:
        from scaldp.runs.telemetry import RunLogger

        os.environ.setdefault("WANDB_MODE", "online")
        logger = RunLogger(
            True,
            project=args.wandb_project,
            run_name=args.wandb_name or "action-probe-figures",
            config={},
            log_root=out_dir / "wandb",
        )
        try:
            import wandb

            logger.run.log({path.stem: wandb.Image(str(path)) for path in written}, step=args.step)
        finally:
            logger.finish()


# --------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\nScope:", 1)[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("probe", "replay", "figures"))
    parser.add_argument(
        "--policy",
        action="append",
        default=[],
        help="teacher:<family> | ppo:<path> | ctrudi:<path>. Repeat for replay.",
    )
    parser.add_argument("--family", help="terrain family; required for ppo:<path>")
    parser.add_argument("--task", help="mjlab task id; required for ppo:<path>")
    parser.add_argument("--rows", choices=ROWS_CHOICES, default="full")
    parser.add_argument(
        "--clip",
        type=float,
        default=None,
        help="bound actions to [-CLIP, CLIP]; omit or pass 0 to lift the clip",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--sampler", choices=("sde", "ode"), default="ode")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output")
    parser.add_argument("--obs-cap", type=int, default=60_000, help="max observation ROWS to dump")
    parser.add_argument("--observations", help="replay: the observations.pt a probe wrote")
    parser.add_argument("--max-states", type=int, default=50_000, help="replay: subsample the shared set")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--diffusion-diagnostics", action="store_true")
    parser.add_argument("--diffusion-states", type=int, default=8192)
    parser.add_argument("--observation-dependence", action="store_true")
    parser.add_argument("--dependence-states", type=int, default=128)
    parser.add_argument("--dependence-draws", type=int, default=64)
    parser.add_argument("--root", help="figures: directory to scan for cell.json / replay-*.json")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "scaldp-eval"))
    parser.add_argument("--wandb-name")
    parser.add_argument("--step", type=int, default=0)
    return parser


def main() -> None:
    parser_instance = parser()
    args = parser_instance.parse_args()

    if args.mode == "probe":
        if len(args.policy) != 1:
            raise SystemExit("probe takes exactly one --policy")
        args.policy = args.policy[0]
        run_probe(args)
    elif args.mode == "replay":
        if not args.observations:
            raise SystemExit("replay needs --observations")
        if not args.policy:
            raise SystemExit("replay needs at least one --policy")
        run_replay(args)
    else:
        if not args.root:
            raise SystemExit("figures needs --root")
        run_figures(args)


if __name__ == "__main__":
    main()
