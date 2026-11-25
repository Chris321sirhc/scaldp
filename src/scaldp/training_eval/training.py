"""Scope: training functions; family-specific loops preserve their contracts; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations

from scaldp.runs.memory_probe import log_update_memory
from scaldp.actions.projection import ACTION_SUPPORT_TOLERANCE
from typing import Any
from scaldp.envs.stratified import DEFAULT_STRATIFIED_ROWS
from scaldp.envs.mjlab import EVALUATION_MAX_EPISODE_STEPS
from scaldp.envs.mjlab import EVALUATION_PROFILES
from scaldp.envs.mjlab import EVALUATION_PROFILE_SAMPLERS
from scaldp.envs.mjlab import PLAY_EVALUATION_PROFILES
from pathlib import Path
from scaldp.training_eval.legacy_identity import REASON_ZERO_EPISODE
from scaldp.training_eval.routed_stratified import (
    POSTHOC_ATTRIBUTE as ROUTED_POSTHOC_ATTRIBUTE,
)
from scaldp.training_eval.routed_stratified import ROUTED_STRATIFIED_PROFILE
from scaldp.training_eval.common import STAIRS_SLICE_SCHEMA_VERSION
from scaldp.envs.stratified import STRATIFIED_EVALUATION_PROFILE
from scaldp.envs.stratified import TRAIN_TERRAIN_ROWS
from scaldp.training_eval.common import _consume_e3_snapshot
from scaldp.training_eval.common import _evaluation_max_episode_steps
from scaldp.training_eval.common import _fallback_condition_metadata
from scaldp.training_eval.common import _guided_evaluation_diagnostics
from scaldp.training_eval.common import _is_guided_evaluation_key
from scaldp.training_eval.common import _mean_or_none
from scaldp.training_eval.common import _phase_sentinel
from scaldp.envs.mjlab import _pin_terrain_tiles
from scaldp.training_eval.common import _posture_mean
from scaldp.training_eval.common import _requested_evaluation_conditions
from scaldp.training_eval.common import action_support_record
from scaldp.training_eval.legacy_identity import base_condition_identity
from scaldp.envs.builders import build_flat_task_env
from scaldp.envs.builders import build_mixed_family_env
from typing import cast
from scaldp.training_eval.legacy_identity import condition_fingerprint
from scaldp.envs.stratified import efficiency
from scaldp.training_eval.routed_stratified import family_summaries
import json
from scaldp.training_eval.publish import promote_condition_metadata
from scaldp.training_eval.publish import publish_evaluation_report
from scaldp.training_eval.publish import publish_stratified_condition
from scaldp.training_eval.common import release_cached_memory
from scaldp.training_eval.legacy_identity import resolved_env_facts
from scaldp.envs import builders as routed_envs
from scaldp.training_eval.routed_stratified import (
    episode_stamps as routed_episode_stamps,
)
from scaldp.training_eval.routed_stratified import routed_row_metadata
from scaldp.training_eval.routed_stratified import (
    row_tile_assignment as routed_row_tile_assignment,
)
from scaldp.runs.telemetry import set_logger_axes
from scaldp.training_eval.common import stairs_terrain_identity
from scaldp.envs.stratified import straightness
from scaldp.training_eval.legacy_identity import student_condition_identity
from scaldp.actions.projection import support_limits
import torch
from scaldp.envs.stratified import validate_stratified_rows


@torch.no_grad()
def base_evaluate(self, episodes: int, *, both_configs: bool = False) -> dict[str, Any]:
    """Evaluate the configured condition, or explicitly with both old configs.

    ``both_configs`` is an on-demand diagnostic rather than a training/campaign
    default. Its scalar results use ``play/`` and ``training/`` keys so the
    returned report and the caller's prefixed telemetry cannot conflate them.
    A config's explicit ``evaluation.conditions`` list opts into the bridged
    ``play_headline`` and ``training_bridge`` profiles used by the training loop.
    Runners assembled as old test stubs still fall back to the historical training
    config when ``_eval_play_env`` is absent.
    """
    set_logger_axes(getattr(self, "logger", None), self.trainer)
    if both_configs:
        reports = {
            name: self._evaluate_single(episodes, play_env=play)
            for name, play in (("play", True), ("training", False))
        }
        report: dict[str, Any] = {
            "episodes": episodes,
            "evaluation_config": "both",
            "evaluation_configs": ["play", "training"],
        }
        for name, values in reports.items():
            report.update({f"{name}/{key}": value for key, value in values.items()})
        self._write_evaluation_report(report)
        return report

    conditions = _requested_evaluation_conditions(self.config)
    if conditions:
        reports = {
            condition: (
                self._evaluate_stratified(episodes)
                if condition == STRATIFIED_EVALUATION_PROFILE
                else self._evaluate_single(
                    episodes,
                    play_env=condition in PLAY_EVALUATION_PROFILES,
                    condition=condition,
                )
            )
            for condition in conditions
        }
        report = {
            "episodes": episodes,
            "evaluation_config": "bridged",
            "evaluation_configs": list(conditions),
        }
        for condition, values in reports.items():
            report.update(
                {f"{condition}/{key}": value for key, value in values.items()}
            )
        self._write_evaluation_report(report)
        return report

    # Stub-built runners predate the play-config switch and retain the old path.
    play_env = bool(getattr(self, "_eval_play_env", False))
    report = self._evaluate_single(episodes, play_env=play_env)
    guided = getattr(self.trainer, "guided_settings", None)
    if guided is not None and guided.sde_pass and episodes > 0:
        # Candidate A's evaluation ADR: the run-wide ODE sampler stays the headline
        # comparable with Base, and every evaluation adds the stochastic chain the
        # KD identity is about. A gridless task cannot run the bridged
        # `sde_headline` condition, so the same protocol runs a second time under
        # the SDE sampler and nests its report.
        report["sde_evaluation"] = self._evaluate_single(
            episodes, play_env=play_env, sampler_override="sde"
        )
    self._write_evaluation_report(report)
    return report


def base_stratified_rows_from(config: dict[str, Any]) -> tuple[int, ...]:
    """The curriculum rows the stratified condition measures, in order."""
    rows = (config.get("evaluation") or {}).get(
        "stratified_rows", list(DEFAULT_STRATIFIED_ROWS)
    )
    return validate_stratified_rows(rows)


def base_stratified_rows(self) -> tuple[int, ...]:
    return self._stratified_rows_from(self.config)


@torch.no_grad()
def base_evaluate_stratified(self, episodes: int) -> dict[str, Any]:
    """One full evaluation per curriculum row, reported per row and never pooled.

    Pooling the rows would rebuild exactly the number this condition exists to
    replace: `play_headline` spreads difficulty over the whole axis and reports one
    mean, and that mean says nothing about where the policy actually works. Each row
    keeps its own metrics and its own resolved terrain.
    """
    rows = self._stratified_rows()
    report: dict[str, Any] = {
        "evaluation_config": STRATIFIED_EVALUATION_PROFILE,
        "rows": list(rows),
        "terrain_grid_rows": TRAIN_TERRAIN_ROWS,
    }
    for row in rows:
        values = self._evaluate_single(
            episodes,
            play_env=True,
            condition=STRATIFIED_EVALUATION_PROFILE,
            terrain_row=row,
        )
        report.update({f"row_{row}/{key}": value for key, value in values.items()})
    return report


def base_attach_condition_identity(
    self,
    report: dict[str, Any],
    *,
    condition: str | None,
    evaluation_config: str,
    sampler: str,
    episodes: int,
    max_episode_steps: int,
    metadata: dict[str, Any] | None,
    env_facts: dict[str, Any],
    env_reasons: dict[str, str],
) -> None:
    """Add the additive condition_identity block and its fingerprint to a report.

    AZ WP1 (overview G2): the block is what makes a Base condition, a student
    report and a stairs slice comparable without a hand diff. The dict never
    reaches W&B history (the scalar filter drops it) and touches no existing
    key.
    """
    identity = base_condition_identity(
        task_id=str(self.config["task_id"]),
        condition=condition or evaluation_config,
        sampler=sampler,
        episodes=episodes,
        max_episode_steps=max_episode_steps,
        metadata=metadata,
        facts=env_facts,
        reasons=env_reasons,
        command_seed=int(self.config["evaluation"]["command_seed"]),
        terrain_seed=int(self.config["evaluation"]["terrain_seed"]),
    )
    # Standalone adapters declare the reset rule they actually install. Omit
    # this extension for legacy/native resets to preserve their exact hashes.
    spawn_rule = getattr(self, "_evaluation_spawn_rule", None)
    if spawn_rule is not None:
        identity["spawn_rule"] = dict(spawn_rule)
    report["condition_identity"] = identity
    report["condition_fingerprint"] = condition_fingerprint(identity)
    # Evaluation-only adapters compose additive report fields without overriding methods.
    report.update(getattr(self, "condition_report_extras", {}))


@torch.no_grad()
def base_evaluate_single(
    self,
    episodes: int,
    *,
    play_env: bool,
    condition: str | None = None,
    terrain_row: int | None = None,
    sampler_override: str | None = None,
    routed_row: int | None = None,
) -> dict[str, Any]:
    from scaldp.envs.mjlab import build_mjlab_env

    # H-E51/H-E55: `routed_row` is `stratified_v2` on a routed run's own mixed grid
    # (trudi/routed_stratified.py). Post hoc only: a training runner never opens it,
    # so training evaluation and `evaluation.conditions: []` are untouched.
    routed_posthoc = routed_row is not None
    if routed_posthoc:
        if not getattr(self, ROUTED_POSTHOC_ATTRIBUTE, False):
            raise ValueError(
                "a routed terrain row is a post-hoc evaluation; only "
                "scripts/eval_routed_stratified.py opens it"
            )
        if condition is not None or terrain_row is not None:
            raise ValueError(
                "a routed terrain row cannot be combined with a named condition"
            )
    evaluation_config = (
        ROUTED_STRATIFIED_PROFILE
        if routed_posthoc
        else condition or ("play" if play_env else "training")
    )
    if condition is not None and condition not in EVALUATION_PROFILES:
        raise ValueError(f"unknown evaluation condition {condition!r}")
    stratified = condition == STRATIFIED_EVALUATION_PROFILE
    # Travel is reported by both stratified paths and by nothing else.
    reports_travel = stratified or routed_posthoc
    routed_stamps: dict[str, list[Any]] = {}
    if stratified and terrain_row is None:
        raise ValueError(f"{condition} requires an explicit terrain row")
    if terrain_row is not None and not stratified:
        raise ValueError(
            f"terrain_row belongs to the {STRATIFIED_EVALUATION_PROFILE} condition only"
        )
    evaluation_profile = condition
    metadata = (
        _fallback_condition_metadata(condition, terrain_row)
        if condition is not None
        else None
    )
    condition_sampler = (
        EVALUATION_PROFILE_SAMPLERS[condition] if condition is not None else None
    )
    if episodes <= 0:
        report = {
            "episodes": 0,
            "sampler": condition_sampler
            or self.config["evaluation"].get("sampler", "ode"),
            "evaluation_config": evaluation_config,
            "episode_sampling": {
                "rule": "one_episode_per_env",
                "num_envs": 0,
                "length_bias": "none",
            },
        }
        if condition is not None:
            report.update(metadata or {})
            report["condition_metadata"] = dict(metadata or {})
        # No environment is built, so every resolved field publishes its
        # zero-episode reason instead of a value (WP1: never guessed).
        zero_reasons = {
            field: REASON_ZERO_EPISODE
            for field in (
                "terrain_sha256",
                "grid_shape",
                "difficulty_range",
                "observation_mode",
                "lateral_command",
                "max_episode_steps",
                "control_frequency_hz",
                "terrain_curriculum",
                "terrain_levels_curriculum",
            )
        }
        self._attach_condition_identity(
            report,
            condition=condition,
            evaluation_config=evaluation_config,
            sampler=report["sampler"],
            episodes=episodes,
            max_episode_steps=_evaluation_max_episode_steps(self.config),
            metadata=metadata,
            env_facts={},
            env_reasons=zero_reasons,
        )
        return report
    release_cached_memory()
    num_envs = episodes
    seed = int(self.config["evaluation"]["terrain_seed"])
    # A bridged condition is scored under ITS OWN sampler, not the run-wide one.
    # That is what lets `sde_headline` sit beside `play_headline` on the same
    # environment and report the gap between the greedy and stochastic policies.
    sampler = (
        sampler_override
        or condition_sampler
        or self.config["evaluation"].get("sampler", "ode")
    )
    if sampler_override is not None and condition is not None:
        raise ValueError(
            "a sampler override cannot retitle a named evaluation condition"
        )
    max_episode_steps = _evaluation_max_episode_steps(self.config)
    if condition is not None or routed_posthoc:
        if max_episode_steps != EVALUATION_MAX_EPISODE_STEPS:
            raise ValueError("bridged evaluation requires max_episode_steps=1000")
    from scaldp.envs.mjlab import G1_CONTRACT, G1_STEP_DT

    # Read through getattr, not attribute access. An absent attribute means G1,
    # which is the guarantee P9 has to keep: a runner built without going through
    # __init__ -- which is how tests/test_trudi.py constructs its stubs -- behaves
    # exactly as it did before these three parameters existed.
    twist_metrics = getattr(self, "_twist_metrics", True)
    fix_terrain = getattr(self, "_fix_evaluation_terrain", True)
    contract = getattr(self, "_expected_contract", None) or G1_CONTRACT
    step_dt = getattr(self, "_expected_step_dt", None) or G1_STEP_DT

    build_kwargs: dict[str, Any] = {
        "play": play_env,
        # False pins the difficulty spread; None leaves the task's own config
        # alone, which is the only option for a task with no terrain generator.
        "curriculum": False if fix_terrain else None,
        "capture_twist_snapshot": twist_metrics,
        "expected_contract": contract,
        "expected_step_dt": step_dt,
    }
    # Pin the terrain band instead of spreading difficulty over the whole grid.
    # Set only by the offline evaluator, and only outside a named condition: the
    # bridged profiles assert `difficulty_range == (0.0, 1.0)` because that is part
    # of what makes them comparable across runs. It exists to answer one question --
    # 91-100% of training happens on row 0, so does a policy scored at [0.5, 0.6)
    # behave like the one scored at [0.0, 0.1)?
    difficulty = getattr(self, "_evaluation_difficulty", None)
    if difficulty is not None:
        if condition is not None:
            raise ValueError(
                "a pinned difficulty band cannot be combined with a named evaluation "
                "condition; the bridged profiles fix difficulty_range at (0.0, 1.0)"
            )
        if not fix_terrain:
            raise ValueError(
                "a pinned difficulty band requires fixed evaluation terrain"
            )
        build_kwargs["difficulty"] = difficulty
    if evaluation_profile is not None:
        build_kwargs["evaluation_profile"] = evaluation_profile
    if terrain_row is not None:
        build_kwargs["stratified_row"] = int(terrain_row)
    guided_settings = getattr(self.trainer, "guided_settings", None)
    routed = guided_settings is not None and guided_settings.routing is not None
    if routed:
        # H-E41: the routed run evaluates on its own mixed grid with row promotion
        # off, the action-matching student's evaluation env, so the oracle can label
        # every step for the per-family teacher distance.
        if evaluation_profile is not None or difficulty is not None:
            raise ValueError(
                "a routed Candidate-A run evaluates on its mixed grid only"
            )
        eval_env = routed_envs.build_routed_mixed_env(
            self.config,
            num_envs,
            str(self.env.device),
            seed,
            terrain_levels_curriculum=False,
            capture_twist_snapshot=twist_metrics,
        )
        if routed_posthoc:
            assert routed_row is not None
            metadata, routed_stamps = self._pin_routed_row(
                eval_env, int(routed_row), num_envs
            )
    elif routed_posthoc:
        raise ValueError("a routed terrain row needs a routed guided_distillation run")
    elif self.config.get(
        "task_id"
    ) == "Unitree-Go2-Rough-G1Cmd-Depth" and "families" in self.config.get(
        "terrain", {}
    ):
        if evaluation_profile is not None or difficulty is not None:
            raise ValueError(
                "an explicit mixed run evaluates on its declared mixed grid only"
            )
        eval_env = routed_envs.build_mixed_run_env(
            self.config,
            num_envs,
            str(self.env.device),
            seed,
            terrain_levels_curriculum=False,
            capture_twist_snapshot=twist_metrics,
        )
    else:
        eval_env = build_mjlab_env(
            self.config["task_id"],
            num_envs,
            str(self.env.device),
            seed,
            **build_kwargs,
            trudi_config=self.config,
        )
    # H-E158: an offline evaluator may wrap each evaluation env right after it is
    # built (the PPO reference evaluator's every-reset waves spawn lift). No
    # training runner sets it, so their evaluation envs are untouched.
    env_hook = getattr(self, "_evaluation_env_hook", None)
    if env_hook is not None:
        env_hook(eval_env)
    if routed_posthoc:
        # The oracle router reads each environment's family from this env.
        bind = getattr(self.trainer.actor, "bind_evaluation_env", None)
        if callable(bind):
            bind(eval_env)
    if evaluation_profile is not None:
        resolved = getattr(eval_env, "evaluation_metadata", None)
        if isinstance(resolved, dict) and resolved:
            metadata = dict(resolved)
        elif metadata is None:
            raise ValueError("bridged evaluation returned no resolved metadata")
    # Read the resolved identity facts while the environment is alive (WP1).
    env_facts, env_reasons = resolved_env_facts(eval_env, str(self.config["task_id"]))
    generator = torch.Generator(device=self.env.device).manual_seed(
        int(self.config["evaluation"]["command_seed"])
    )
    actor_raw, _ = eval_env.reset()
    if routed_posthoc:
        # The stamp is only true if the reset put every robot on its pinned tile.
        start = eval_env.terrain_labels()
        pinned_rows = torch.tensor(
            routed_stamps["terrain_row"], device=start.rows.device
        )
        pinned_columns = torch.tensor(
            routed_stamps["terrain_column"], device=start.columns.device
        )
        if not (
            torch.equal(start.rows, pinned_rows)
            and torch.equal(start.columns, pinned_columns)
        ):
            raise RuntimeError(
                "the routed row reset did not start every robot on its pinned tile"
            )
    running = torch.zeros(num_envs, device=self.env.device)
    steps = torch.zeros(num_envs, device=self.env.device)
    # W4 item E3. Accumulated per step and averaged per episode, because the
    # quantity is computed DURING the rollout: nothing on disk can reconstruct it
    # afterwards, so adding it after a wave lands means re-running every cell.
    err_xy = torch.zeros(num_envs, device=self.env.device)
    err_yaw = torch.zeros(num_envs, device=self.env.device)
    # Posture accumulators, same per-step / per-episode-mean shape as the errors.
    # Keyed by field so a task that publishes neither carries no accumulator and
    # reports None rather than a zero.
    posture_sums: dict[str, torch.Tensor] = {}
    # Travel, for the stratified condition only. Three different shapes on purpose:
    # displacement is TERMINAL (the value at the step the episode ends), path length
    # and commanded path are INTEGRALS over the episode, and the path integral needs
    # the previous position to difference against.
    commanded_path = torch.zeros(num_envs, device=self.env.device)
    command_progress = torch.zeros(num_envs, device=self.env.device)
    path_length = torch.zeros(num_envs, device=self.env.device)
    previous_x: torch.Tensor | None = None
    previous_y: torch.Tensor | None = None
    # The episode's own start, not `env_origins`: on the play grid `randomize_terrain`
    # runs after `reset_base`, so the origin names the NEXT tile.
    start_x: torch.Tensor | None = None
    start_y: torch.Tensor | None = None
    displacement_by_env: list[float | None] = [None] * episodes
    path_length_by_env: list[float | None] = [None] * episodes
    commanded_path_by_env: list[float | None] = [None] * episodes
    command_progress_by_env: list[float | None] = [None] * episodes
    pending = torch.ones(num_envs, dtype=torch.bool, device=self.env.device)
    # Candidate A: student-to-teacher action distance on these rollouts.
    teacher_distance = None
    guided = getattr(self.trainer, "guided_settings", None)
    if (
        guided is not None
        and guided.teacher_action_distance
        and getattr(self, "_guided_gate", None) is not None
    ):
        from scaldp.supervision.guided_kd import EvaluationTeacherDistance

        teacher_distance = EvaluationTeacherDistance(
            self._guided_gate,
            self.trainer.actor.action_bounds,
            guided.distance_huber_delta,
        )
        teacher_distance.begin(num_envs, self.env.device)
    completed_by_env: list[float | None] = [None] * episodes
    lengths_by_env: list[float | None] = [None] * episodes
    ended_terminated_by_env: list[int | None] = [None] * episodes
    ended_truncated_by_env: list[int | None] = [None] * episodes
    ended_fell_by_env: list[int | None] = [None] * episodes
    episode_err_xy_by_env: list[float | None] = [None] * episodes
    episode_err_yaw_by_env: list[float | None] = [None] * episodes
    episode_posture_by_env: dict[str, list[float | None]] = {}
    # PF4-fix A B3: a window actor consumes the flat window, not the raw
    # 5093-wide row. The same per-env carry the eval loaders use serves the
    # in-run evaluation; legacy actors keep the exact call below.
    window_predictor = None
    if getattr(self.trainer, "window_layout", None) is not None:
        from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM
        from scaldp.inference.window import WindowEvalPredictor

        window_predictor = WindowEvalPredictor(
            self.trainer.actor,
            self.trainer.actor_normalizer,
            self.trainer.window_layout,
            sampler=sampler,
        )
    try:
        while bool(pending.any()):
            if window_predictor is not None:
                action = window_predictor(
                    {
                        "actor": actor_raw[:, :PROPRIO_DIM],
                        "camera": actor_raw[:, PROPRIO_DIM:].reshape(-1, *CAMERA_SHAPE),
                    },
                    generator=generator,
                )
            else:
                action = self.trainer.actor.sample(
                    self.trainer.actor_normalizer(actor_raw),
                    sampler=sampler,
                    generator=generator,
                )
            if teacher_distance is not None:
                self._observe_teacher_distance(
                    eval_env, actor_raw, action, pending, teacher_distance, routed
                )
            actor_raw, _, reward, terminated, truncated, info = eval_env.step(action)
            if window_predictor is not None:
                # PF4-fix A B3: the row returned after a done is the first
                # frame of the next episode; mark those envs so their next
                # window repeats it (repeat_first). The metric cap
                # (cap_done below) is not an env reset and must not move
                # the carry.
                ended = (terminated | truncated).nonzero(as_tuple=False).flatten()
                if ended.numel():
                    window_predictor.reset(ended)
            running += torch.where(pending, reward, torch.zeros_like(reward))
            steps += pending.to(steps.dtype)
            if twist_metrics:
                (
                    step_err_xy,
                    step_err_yaw,
                    fell,
                    step_posture,
                    step_travel,
                ) = _consume_e3_snapshot(info, num_envs, self.env.device)
            else:
                # No snapshot was requested, so there is nothing to consume. These
                # placeholders keep the accumulators' arithmetic valid; the report
                # below emits None for every metric derived from them rather than
                # publishing a zero that reads like a measurement.
                step_err_xy = torch.zeros(num_envs, device=self.env.device)
                step_err_yaw = torch.zeros(num_envs, device=self.env.device)
                fell = torch.zeros(num_envs, dtype=torch.bool, device=self.env.device)
                step_posture = {}
                step_travel = {}
            err_xy += torch.where(pending, step_err_xy, torch.zeros_like(step_err_xy))
            err_yaw += torch.where(
                pending, step_err_yaw, torch.zeros_like(step_err_yaw)
            )
            for field, value in step_posture.items():
                if field not in posture_sums:
                    posture_sums[field] = torch.zeros(num_envs, device=self.env.device)
                    episode_posture_by_env[field] = [None] * episodes
                posture_sums[field] += torch.where(
                    pending, value, torch.zeros_like(value)
                )
            step_x = step_travel.get("planar_position_x")
            if step_x is not None:
                step_y = step_travel["planar_position_y"]
                if start_x is None:
                    start_x, start_y = step_x.clone(), step_y.clone()
                if previous_x is not None:
                    # The path the robot actually walked, differenced step by step.
                    # An environment whose episode already ended is masked out by
                    # `pending`, so a post-reset teleport back to a tile origin never
                    # enters anyone's path. The first step has no predecessor and
                    # contributes nothing -- at most 0.02 s of path.
                    assert previous_y is not None
                    travelled = torch.linalg.vector_norm(
                        torch.stack((step_x - previous_x, step_y - previous_y), dim=-1),
                        dim=-1,
                    )
                    path_length += torch.where(
                        pending, travelled, torch.zeros_like(travelled)
                    )
                previous_x, previous_y = step_x, step_y
                step_command = step_travel["commanded_speed"]
                commanded_path += torch.where(
                    pending, step_command * step_dt, torch.zeros_like(step_command)
                )
                step_progress = step_travel["command_progress_rate"]
                command_progress += torch.where(
                    pending, step_progress * step_dt, torch.zeros_like(step_progress)
                )
            first_done = pending & (terminated | truncated)
            cap_done = pending & (steps >= max_episode_steps)
            done = first_done | cap_done
            cap_only = cap_done & ~first_done
            for env_id in done.nonzero(as_tuple=False).flatten().tolist():
                completed_by_env[env_id] = float(running[env_id])
                lengths_by_env[env_id] = float(steps[env_id])
                ended_terminated_by_env[env_id] = int(terminated[env_id])
                ended_truncated_by_env[env_id] = int(
                    bool(truncated[env_id]) or bool(cap_only[env_id])
                )
                ended_fell_by_env[env_id] = int(
                    bool(fell[env_id]) and not bool(cap_only[env_id])
                )
                episode_err_xy_by_env[env_id] = float(err_xy[env_id] / steps[env_id])
                episode_err_yaw_by_env[env_id] = float(err_yaw[env_id] / steps[env_id])
                for field, total in posture_sums.items():
                    episode_posture_by_env[field][env_id] = float(
                        total[env_id] / steps[env_id]
                    )
                if step_x is not None:
                    assert start_x is not None and start_y is not None
                    # Read at the step the episode ended, before the environment
                    # reset teleported the robot to its next tile.
                    displacement_by_env[env_id] = float(
                        torch.hypot(
                            step_x[env_id] - start_x[env_id],
                            step_y[env_id] - start_y[env_id],
                        )
                    )
                    path_length_by_env[env_id] = float(path_length[env_id])
                    commanded_path_by_env[env_id] = float(commanded_path[env_id])
                    command_progress_by_env[env_id] = float(command_progress[env_id])
            pending[done] = False
    finally:
        eval_env.close()
    if any(
        value is None
        for records in (
            completed_by_env,
            lengths_by_env,
            ended_terminated_by_env,
            ended_truncated_by_env,
            ended_fell_by_env,
            episode_err_xy_by_env,
            episode_err_yaw_by_env,
        )
        for value in records
    ):
        raise RuntimeError(
            "E3 evaluation ended without one episode for every environment"
        )
    completed = cast(list[float], completed_by_env)
    lengths = cast(list[float], lengths_by_env)
    ended_terminated = cast(list[int], ended_terminated_by_env)
    ended_truncated = cast(list[int], ended_truncated_by_env)
    ended_fell = cast(list[int], ended_fell_by_env)
    episode_err_xy = cast(list[float], episode_err_xy_by_env)
    episode_err_yaw = cast(list[float], episode_err_yaw_by_env)
    values = torch.tensor(completed)
    episode_steps = torch.tensor(lengths)
    terminations = sum(ended_terminated)
    travel: dict[str, Any] = {}
    if reports_travel:
        # The condition exists to report travel. A stratified report without it is
        # not a degraded report, it is the wrong report -- fail rather than emit a
        # row that says nothing about whether the robot went anywhere.
        if any(value is None for value in displacement_by_env):
            raise RuntimeError(
                f"{STRATIFIED_EVALUATION_PROFILE} measured no travel; the task must "
                "expose a robot root link so the evaluator can read its planar "
                "position"
            )
        displacements = cast(list[float], displacement_by_env)
        walked = cast(list[float], path_length_by_env)
        commanded = cast(list[float], commanded_path_by_env)
        progress = cast(list[float], command_progress_by_env)
        path_efficiencies = [
            efficiency(value, denominator)
            for value, denominator in zip(walked, commanded)
        ]
        displacement_efficiencies = [
            efficiency(value, denominator)
            for value, denominator in zip(displacements, commanded)
        ]
        progress_efficiencies = [
            efficiency(value, denominator)
            for value, denominator in zip(progress, commanded)
        ]
        straightnesses = [
            straightness(displacement, distance)
            for displacement, distance in zip(displacements, walked)
        ]
        displacement_tensor = torch.tensor(displacements)
        walked_tensor = torch.tensor(walked)
        travel = {
            # What the robot actually walked, integrated step by step. This is the
            # travel number; the two below qualify it.
            "path_length_mean": float(walked_tensor.mean()),
            "path_length_std": float(walked_tensor.std(unbiased=False)),
            "path_length_max": float(walked_tensor.max()),
            # Straight-line distance from where THIS episode started to where it
            # ended. Circling-blind by construction -- the Waves 500M policy reads
            # 0.39 m of it at every terrain row -- so it is kept for continuity with
            # earlier readings and never reported without the path beside it.
            "displacement_mean": float(displacement_tensor.mean()),
            "displacement_std": float(displacement_tensor.std(unbiased=False)),
            "displacement_max": float(displacement_tensor.max()),
            # The circling detector: 1.0 is a straight run, 0.0 is a closed loop.
            "straightness_mean": _mean_or_none(straightnesses),
            # The denominator of the three efficiencies, and the commanded length in
            # its own right.
            "commanded_path_mean": float(sum(commanded) / len(commanded)),
            "path_efficiency_mean": _mean_or_none(path_efficiencies),
            "displacement_efficiency_mean": _mean_or_none(displacement_efficiencies),
            # Signed progress along the commanded direction, which is what the
            # reward asks for. Negative means the robot moved against its command.
            "command_progress_mean": float(sum(progress) / len(progress)),
            "command_progress_efficiency_mean": _mean_or_none(progress_efficiencies),
            # Completeness for the three ratios: a standing command is excluded, not
            # counted as zero efficiency.
            "travel_episodes": sum(1 for value in path_efficiencies if value == value),
        }
    report: dict[str, Any] = {
        "episodes": episodes,
        "sampler": sampler,
        "evaluation_config": evaluation_config,
        "max_episode_steps": max_episode_steps,
        "episode_sampling": {
            "rule": "one_episode_per_env",
            "num_envs": num_envs,
            "length_bias": "none",
        },
        "terrain_curriculum": False,
        # Present only when a band was pinned, so an ordinary report is unchanged and
        # a pinned one can never be mistaken for the spread-difficulty headline.
        **({"difficulty_range": list(difficulty)} if difficulty is not None else {}),
        "return_mean": float(values.mean()),
        "return_std": float(values.std(unbiased=False)),
        # A return is dominated by the -200 termination penalty, so it cannot be
        # read without knowing how often episodes ended early and how long they ran.
        "episode_length_mean": float(episode_steps.mean()),
        "episode_length_max": float(episode_steps.max()),
        "terminated_fraction": terminations / len(completed),
        # W4 E3's three P metrics. The first two are the non-saturating pair the
        # comparison needs: terminated_fraction and episode_length_mean both
        # saturate where every episode runs to truncation, and a saturated proxy
        # cannot rank policies.
        "velocity_tracking_error_mean": (
            _mean_or_none(episode_err_xy) if twist_metrics else None
        ),
        "velocity_tracking_error_yaw_mean": (
            _mean_or_none(episode_err_yaw) if twist_metrics else None
        ),
        # None, not 0.0. A task with no `fell_over` term has no fall rate, and a
        # zero here would be read as "it never fell".
        "fall_rate": (sum(ended_fell) / len(completed)) if twist_metrics else None,
        # Diagnostic, not gate metrics. `fall_rate` is the `fell_over` termination
        # and nothing else -- a 70-degree pelvis tilt -- so a robot that kneels,
        # crouches, crawls or drags both feet scores 0.00 and runs to the cap. These
        # two can see that posture: a walking G1 carries its pelvis near 0.75 m with
        # roughly one foot down at a time. None where the scene cannot report them.
        "pelvis_height_mean": _posture_mean(episode_posture_by_env, "pelvis_height"),
        "feet_contact_mean": _posture_mean(episode_posture_by_env, "feet_contact"),
        # base_contact_rate is deliberately absent (D26, 2026-08-18). This env has
        # no base or torso contact sensing -- it terminates on `time_out` and
        # `fell_over` (bad_orientation > 70 deg) only, and its sole contact sensor
        # is `feet_ground_contact` -- so the metric has no signal behind it and was
        # dropped from the contract rather than carried as a permanent null.
        # `fall_rate` above covers the failure mode.
        # Travel, present for the stratified condition and absent everywhere else.
        # `play_headline` and `training_bridge` keep the exact key set they had.
        **travel,
        "transitions": self.trainer.global_transitions,
        # The join key for scripts/verify_wandb_evidence.py (W4 item E8): without it
        # the verifier cannot resolve which wandb run this cell became.
        "wandb_run_id": self.logger.run_id,
        # The per-episode record, kept because the aggregates above cannot be
        # given a confidence interval after the fact. A mean without an interval
        # is what got the first campaign rejected. Placed under its own key so
        # the six comparison metrics stay exactly as they were for every existing
        # consumer, and so RunLogger (numeric scalars only) drops it from wandb.
        "episodes_detail": {
            "env_id": list(range(episodes)),
            "return": [float(value) for value in completed],
            "length": [float(value) for value in lengths],
            "terminated": ended_terminated,
            "truncated": ended_truncated,
            "fell": ended_fell if twist_metrics else None,
            "velocity_error_xy": episode_err_xy if twist_metrics else None,
            "velocity_error_yaw": episode_err_yaw if twist_metrics else None,
            **(
                {
                    "path_length": walked,
                    "displacement": displacements,
                    "commanded_path": commanded,
                    "command_progress": progress,
                }
                if reports_travel
                else {}
            ),
            **(routed_stamps if routed_posthoc else {}),
        },
    }
    if routed_posthoc:
        # Per start-tile family, never pooled across rows: the brief's per family x
        # row table is these blocks side by side.
        report["by_family"] = family_summaries(
            report["episodes_detail"], tuple(guided_settings.routing.families)
        )
    if teacher_distance is not None:
        report.update(teacher_distance.report())
    if condition is not None or routed_posthoc:
        report.update(metadata or {})
        report["condition_metadata"] = dict(metadata or {})
    self._attach_condition_identity(
        report,
        condition=condition,
        evaluation_config=evaluation_config,
        sampler=sampler,
        episodes=episodes,
        max_episode_steps=max_episode_steps,
        metadata=metadata,
        env_facts=env_facts,
        env_reasons=env_reasons,
    )
    return report


def base_pin_routed_row(
    eval_env: Any, row: int, num_envs: int
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Start every environment on row `row` of the mixed grid; return its record.

    Called after the build and before the runner's first reset, the point where
    `build_mjlab_env` pins monitor tiles too. Row promotion is off on this env, so
    nothing moves the origins afterwards.
    """
    from scaldp.envs.mjlab import _pin_terrain_tiles

    generator = eval_env.env.cfg.scene.terrain.terrain_generator
    num_rows, num_cols = int(generator.num_rows), int(generator.num_cols)
    rows, columns = routed_row_tile_assignment(row, num_envs, num_rows, num_cols)
    _pin_terrain_tiles(eval_env.env, rows, columns)
    metadata = routed_row_metadata(
        row=row,
        num_rows=num_rows,
        column_map=eval_env.column_map,
        sub_terrains=generator.sub_terrains,
        difficulty_range=tuple(float(value) for value in generator.difficulty_range),
        families=tuple(eval_env.oracle.families),
    )
    # The adapter does not expose step_dt to resolved_env_facts; the built env does.
    step_dt = float(eval_env.env.step_dt)
    metadata["step_dt"] = step_dt
    metadata["control_frequency_hz"] = 1.0 / step_dt
    return metadata, routed_episode_stamps(eval_env.column_map, rows, columns)


def base_write_evaluation_report(self, report: dict[str, Any]) -> None:
    if report.get("episodes", 0) <= 0:
        return
    output = self.log_dir / f"evaluation_{self.trainer.global_transitions}.json"
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def base_log_evaluation_report(self, report: dict[str, Any]) -> None:
    """Publish one evaluation report; the shared implementation (AZ WP4).

    The bodies live in trudi/eval_publish.py so the standalone evaluators
    emit the identical wire. The runner keeps the method: callers and test
    stubs bind it.
    """
    set_logger_axes(self.logger, self.trainer)
    step = self.trainer.global_transitions
    guided_diag = _guided_evaluation_diagnostics(report)
    if guided_diag:
        # Keep teacher-distance and SDE diagnostics separate from the scored gate.
        report = {
            key: value
            for key, value in report.items()
            if not _is_guided_evaluation_key(key)
        }
    publish_evaluation_report(self.logger, report, step=step)
    if guided_diag:
        self.logger.log(guided_diag, prefix="trudi/teacher", step=step)


def base_log_stratified_condition(
    self, note: Any, namespace: str, sub_report: dict[str, Any], step: int
) -> None:
    set_logger_axes(self.logger, self.trainer)
    return publish_stratified_condition(
        self.logger, note, namespace, sub_report, step=step
    )


def base_promote_condition_metadata(
    note: Any, namespace: str, sub_report: dict[str, Any]
) -> None:
    return promote_condition_metadata(note, namespace, sub_report)


def action_matching_attach_condition_identity(
    self,
    report: dict[str, Any],
    *,
    condition: str,
    sampler: str,
    episodes: int,
    env_facts: dict[str, Any],
    env_reasons: dict[str, str],
    task_id: str | None = None,
) -> None:
    """Add the additive condition_identity block and its fingerprint (AZ WP1).

    The student resolves every field from the built environment read alone;
    the slice passes the slice task id so its block names the task it
    actually measured. The dict never reaches W&B history (the scalar
    filter drops it) and touches no existing key.
    """
    config = getattr(self, "config", None) or {}
    evaluation = config.get("evaluation") or {}
    command_seed = evaluation.get("command_seed")
    terrain_seed = evaluation.get("terrain_seed")
    identity = student_condition_identity(
        task_id=str(task_id if task_id is not None else config.get("task_id")),
        condition=condition,
        sampler=sampler,
        episodes=episodes,
        facts=env_facts,
        reasons=env_reasons,
        command_seed=command_seed if command_seed is not None else None,
        terrain_seed=terrain_seed if terrain_seed is not None else None,
    )
    report["condition_identity"] = identity
    report["condition_fingerprint"] = condition_fingerprint(identity)


@torch.no_grad()
def action_matching_evaluate(
    self,
    episodes: int,
    *,
    eval_env: Any | None = None,
    report_filename: str | None = None,
) -> dict[str, Any]:
    """Evaluate task reward only; no labels and no teacher query occur here."""
    set_logger_axes(getattr(self, "logger", None), self.trainer)
    if episodes <= 0:
        report = {
            "episodes": 0,
            "evaluation_objective": "task_only",
            "teacher_queries": 0,
            "return_mean": None,
            "return_std": None,
            "episode_length_mean": None,
            "episode_length_max": None,
            "terminated_fraction": None,
            "fall_rate": None,
            "velocity_tracking_error_mean": None,
            "velocity_tracking_error_yaw_mean": None,
        }
        # No environment is built, so every resolved field publishes its
        # zero-episode reason instead of a value (WP1: never guessed).
        zero_reasons = {
            field: REASON_ZERO_EPISODE
            for field in (
                "terrain_sha256",
                "grid_shape",
                "difficulty_range",
                "observation_mode",
                "lateral_command",
                "max_episode_steps",
                "control_frequency_hz",
                "terrain_curriculum",
                "terrain_levels_curriculum",
            )
        }
        self._attach_condition_identity(
            report,
            condition="own_env",
            sampler=str(
                ((getattr(self, "config", None) or {}).get("evaluation") or {}).get(
                    "sampler"
                )
                or "ode"
            ),
            episodes=episodes,
            env_facts={},
            env_reasons=zero_reasons,
        )
        return report
    release_cached_memory()
    owns_env = eval_env is None
    # With no route the build call carries no route kwarg at all, so a unit-box run
    # makes exactly the call it always made.
    route = self._action_rate_half_widths()
    env_kwargs: dict[str, Any] = (
        {"action_rate_half_widths": route} if route is not None else {}
    )
    # Twist metrics need the E3 snapshot, which reads the G1 `twist` command term
    # and the `fell_over` termination. A gridless task defines neither, so it
    # evaluates twist-free (the Base lane's `twist_metrics=False` path) and the
    # report emits None for every twist-only field rather than a fake zero.
    twist_metrics = not self.task_contract.gridless
    if self.task_contract.gridless:
        if route is not None:
            raise ValueError(
                "the tanh action-rate route rewires G1 reward terms; it has no "
                f"meaning on {self.task_contract.task_id}"
            )
        env = (
            eval_env
            if eval_env is not None
            else build_flat_task_env(
                episodes,
                str(self.env.device),
                int(self.config["evaluation"]["terrain_seed"]),
                task_id=self.task_contract.task_id,
                family=self.families[0],
                expected_contract=(
                    self.task_contract.actor_obs_dim,
                    self.task_contract.critic_obs_dim,
                    self.task_contract.action_dim,
                ),
                expected_step_dt=self.task_contract.dt,
            )
        )
    else:
        settings = self.config.get("terrain") or {}
        env = (
            eval_env
            if eval_env is not None
            else build_mixed_family_env(
                episodes,
                str(self.env.device),
                int(self.config["evaluation"]["terrain_seed"]),
                task_id=self.task_contract.task_id,
                families=self.families,
                num_rows=int(settings["num_rows"]),
                num_cols=int(settings["num_cols"]),
                family_allocation=str(
                    settings.get("family_allocation", "proportional")
                ),
                difficulty_range=tuple(settings["difficulty_range"]),
                restrict_to_teacher_subterrains=bool(
                    settings["restrict_to_teacher_subterrains"]
                ),
                terrain_levels_curriculum=False,
                capture_twist_snapshot=True,
                **env_kwargs,
            )
        )
    sampler = str(self.config["evaluation"]["sampler"])
    if sampler != "ode":
        raise ValueError(
            "action-matching evaluation is locked to the seeded ODE sampler"
        )
    # Read the resolved identity facts while the environment is alive (WP1).
    # For the stairs slice this env is the slice env; the slice then
    # overwrites the block under its own task id and condition name.
    env_facts, env_reasons = resolved_env_facts(env, str(self.config["task_id"]))
    generator = torch.Generator(device=self.env.device).manual_seed(
        int(self.config["evaluation"]["command_seed"])
    )
    raw, _ = env.reset()
    running = torch.zeros(episodes, device=self.env.device)
    steps = torch.zeros(episodes, device=self.env.device)
    error_xy = torch.zeros(episodes, device=self.env.device)
    error_yaw = torch.zeros(episodes, device=self.env.device)
    pending = torch.ones(episodes, dtype=torch.bool, device=self.env.device)
    finished: list[float | None] = [None] * episodes
    lengths: list[float | None] = [None] * episodes
    terminated_values: list[int | None] = [None] * episodes
    fell_values: list[int | None] = [None] * episodes
    error_xy_values: list[float | None] = [None] * episodes
    error_yaw_values: list[float | None] = [None] * episodes
    posture_sums: dict[str, torch.Tensor] = {}
    episode_posture_by_env: dict[str, list[float | None]] = {}
    try:
        while bool(pending.any()):
            action = self.trainer.base.actor.sample(
                self.trainer.base.actor_normalizer(raw),
                sampler=sampler,
                generator=generator,
            )
            eval_lower, eval_upper = support_limits(self.support, action)
            if not torch.isfinite(action).all() or bool(
                (
                    (action < eval_lower - ACTION_SUPPORT_TOLERANCE)
                    | (action > eval_upper + ACTION_SUPPORT_TOLERANCE)
                ).any()
            ):
                raise FloatingPointError(
                    "non-finite or out-of-support action during evaluation"
                )
            raw, _, reward, terminated, truncated, info = env.step(action)
            running += torch.where(pending, reward, torch.zeros_like(reward))
            steps += pending.to(steps.dtype)
            if twist_metrics:
                # Five values, not three: the snapshot grew posture on 2026-09-03 and
                # travel on 2026-09-08, and this call site was never updated for the
                # first -- it raised ValueError on the first evaluated step.
                step_xy, step_yaw, fell, step_posture, _travel = _consume_e3_snapshot(
                    info, episodes, self.env.device
                )
            else:
                # No snapshot was requested, so there is nothing to consume. The
                # zero placeholders keep the accumulators' arithmetic valid; the
                # report below emits None for every metric derived from them.
                step_xy = torch.zeros(episodes, device=self.env.device)
                step_yaw = torch.zeros(episodes, device=self.env.device)
                fell = torch.zeros(episodes, dtype=torch.bool, device=self.env.device)
                step_posture = {}
            error_xy += torch.where(pending, step_xy, torch.zeros_like(step_xy))
            error_yaw += torch.where(pending, step_yaw, torch.zeros_like(step_yaw))
            for field, value in step_posture.items():
                if field not in posture_sums:
                    posture_sums[field] = torch.zeros(episodes, device=self.env.device)
                    episode_posture_by_env[field] = [None] * episodes
                posture_sums[field] += torch.where(
                    pending, value, torch.zeros_like(value)
                )
            done = pending & (terminated | truncated)
            for index in done.nonzero(as_tuple=False).flatten().tolist():
                finished[index] = float(running[index])
                lengths[index] = float(steps[index])
                terminated_values[index] = int(terminated[index])
                fell_values[index] = int(fell[index])
                error_xy_values[index] = float(error_xy[index] / steps[index])
                error_yaw_values[index] = float(error_yaw[index] / steps[index])
                for field, sums in posture_sums.items():
                    episode_posture_by_env[field][index] = float(
                        sums[index] / steps[index]
                    )
            pending[done] = False
    finally:
        if owns_env:
            env.close()
    checked = [finished, lengths, terminated_values]
    if twist_metrics:
        checked += [fell_values, error_xy_values, error_yaw_values]
    if any(value is None for values in checked for value in values):
        raise RuntimeError(
            "action-matching evaluation did not finish exactly one episode per environment"
        )
    values = cast(list[float], finished)
    step_values = cast(list[float], lengths)
    ended_terminated = cast(list[int], terminated_values)
    ended_fell = cast(list[int], fell_values)
    episode_error_xy = cast(list[float], error_xy_values)
    episode_error_yaw = cast(list[float], error_yaw_values)
    report = {
        "episodes": episodes,
        "evaluation_objective": "task_only",
        "teacher_queries": 0,
        "sampler": sampler,
        "episode_sampling": {
            "rule": "one_episode_per_env",
            "num_envs": episodes,
            "length_bias": "none",
        },
        "terrain_curriculum": False,
        "return_mean": float(torch.tensor(values).mean()),
        "return_std": float(torch.tensor(values).std(unbiased=False)),
        "episode_length_mean": float(torch.tensor(step_values).mean()),
        "episode_length_max": float(max(step_values)),
        "terminated_fraction": sum(ended_terminated) / episodes,
        "fall_rate": (sum(ended_fell) / episodes) if twist_metrics else None,
        "velocity_tracking_error_mean": _mean_or_none(episode_error_xy)
        if twist_metrics
        else None,
        "velocity_tracking_error_yaw_mean": _mean_or_none(episode_error_yaw)
        if twist_metrics
        else None,
        "transitions": self.trainer.global_transitions,
        "wandb_run_id": self.logger.run_id,
        "pelvis_height_mean": _posture_mean(episode_posture_by_env, "pelvis_height"),
        "feet_contact_mean": _posture_mean(episode_posture_by_env, "feet_contact"),
        "episodes_detail": {
            "env_id": list(range(episodes)),
            "return": values,
            "length": step_values,
            "terminated": ended_terminated,
            "fell": ended_fell if twist_metrics else None,
            "velocity_error_xy": episode_error_xy if twist_metrics else None,
            "velocity_error_yaw": episode_error_yaw if twist_metrics else None,
        },
    }
    self._attach_condition_identity(
        report,
        condition="own_env",
        sampler=sampler,
        episodes=episodes,
        env_facts=env_facts,
        env_reasons=env_reasons,
    )
    output_name = (
        report_filename or f"evaluation_{self.trainer.global_transitions}.json"
    )
    (self.log_dir / output_name).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def action_matching_log_evaluation_report(self, report: dict[str, Any]) -> None:
    """Publish the student's own-env condition through the shared v2 publisher."""
    from scaldp.training_eval.publish import publish_evaluation_report

    set_logger_axes(self.logger, self.trainer)
    publish_evaluation_report(self.logger, report, step=self.trainer.global_transitions)


def action_matching_evaluate_stairs_slice(
    self, checkpoint: Path | None = None
) -> dict[str, Any] | None:
    """Read the mixed student on the registered stairs task alone (W-0g D3)."""
    if not self.stairs_slice["enabled"]:
        return None
    with _phase_sentinel("stairs_slice", self.trainer.global_transitions):
        return self._evaluate_stairs_slice(checkpoint)


def action_matching_evaluate_stairs_slice_impl(
    self, checkpoint: Path | None
) -> dict[str, Any]:
    from scaldp.envs.mjlab import build_mjlab_env

    settings = self.stairs_slice
    episodes = int(settings["episodes"])
    task_id = str(settings["task_id"])
    release_cached_memory()
    # The same call the Base specialist runner evaluates with: `curriculum=False`
    # drops the generator curriculum AND the `terrain_levels` promotion term, and
    # leaves the specialist recipe's own difficulty range alone. Matching that call
    # is what makes the slice comparable to the W0e stairs curve.
    #
    # A boxed run's slice must read the tanh route too, or a routed training reward
    # would be compared against an unrouteated task reward. `trudi_config` is
    # `build_mjlab_env`'s route channel (trudi/mjlab.py). With no route the call
    # stays exactly as it was.
    slice_kwargs: dict[str, Any] = {}
    if self._action_rate_half_widths() is not None:
        slice_kwargs["trudi_config"] = self.config
    slice_env = build_mjlab_env(
        task_id,
        episodes,
        str(self.env.device),
        int(self.config["evaluation"]["terrain_seed"]),
        curriculum=False,
        capture_twist_snapshot=True,
        **slice_kwargs,
    )
    filename = f"stairs_slice_{self.trainer.global_transitions}.json"
    try:
        identity = stairs_terrain_identity(slice_env, task_id)
        # `evaluate` owns the protocol: ODE only, the configured command seed, one
        # episode per environment, task reward only, and no teacher query. Reusing it
        # is the point -- a second copy of that loop would drift from it.
        report = self.evaluate(episodes, eval_env=slice_env, report_filename=filename)
        # The slice is its own condition on its own task: the block evaluate()
        # attached under `own_env` is replaced by one that names the slice task
        # and the `stairs_slice` condition (AZ WP1), read from the same env.
        slice_facts, slice_reasons = resolved_env_facts(slice_env, task_id)
        self._attach_condition_identity(
            report,
            condition="stairs_slice",
            sampler=str(
                report.get("sampler")
                or (self.config.get("evaluation") or {}).get("sampler")
                or "ode"
            ),
            episodes=episodes,
            env_facts=slice_facts,
            env_reasons=slice_reasons,
            task_id=task_id,
        )
    finally:
        slice_env.close()
    report["schema_version"] = STAIRS_SLICE_SCHEMA_VERSION
    report["evidence_role"] = "fixed_stairs_slice"
    report["stairs_slice"] = True
    report["task_id"] = task_id
    stairs_only_student = self.families == ("stairs",)
    report["task_interpretation"] = {
        "name": (
            "registered_stairs_read_of_a_stairs_only_student"
            if stairs_only_student
            else "registered_stairs_read_of_a_mixed_student"
        ),
        "slice_task_id": task_id,
        "training_task_id": str(self.config["task_id"]),
        "relation": "the slice task is the training recipe filtered to its stairs sub-terrains",
        "student_families": list(self.families),
        "stairs_only_student": stairs_only_student,
    }
    report["terrain_identity"] = identity
    report["action_support"] = action_support_record(self.support)
    report["command_seed"] = int(self.config["evaluation"]["command_seed"])
    report["terrain_seed"] = int(self.config["evaluation"]["terrain_seed"])
    report["terrain_levels_curriculum"] = False
    report["checkpoint"] = str(checkpoint) if checkpoint is not None else None
    report["output"] = str(self.log_dir / filename)
    report["log_dir"] = str(self.log_dir)
    (self.log_dir / filename).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


@torch.no_grad()
def multihead_evaluate(self, episodes: int) -> dict[str, Any]:
    from scaldp.envs.builders import build_mixed_family_env
    from scaldp.training_eval.common import _consume_e3_snapshot

    sampler = self.config["evaluation"]["sampler"]
    if episodes <= 0:
        return {
            "episodes": 0,
            "sampler": sampler,
            "episode_sampling": {
                "rule": "one_episode_per_env",
                "num_envs": 0,
                "length_bias": "none",
            },
        }
    release_cached_memory()
    num_envs = episodes
    terrain = self.config["terrain"]
    eval_env = build_mixed_family_env(
        num_envs,
        str(self.env.device),
        int(self.config["evaluation"]["terrain_seed"]),
        families=self.trainer.families,
        num_rows=int(terrain["num_rows"]),
        num_cols=int(terrain["num_cols"]),
        difficulty_range=tuple(terrain["difficulty_range"]),
        restrict_to_teacher_subterrains=bool(
            terrain["restrict_to_teacher_subterrains"]
        ),
        terrain_levels_curriculum=bool(
            self.config["evaluation"].get("terrain_levels_curriculum", False)
        ),
        capture_twist_snapshot=True,
    )
    generator = torch.Generator(device=self.env.device).manual_seed(
        int(self.config["evaluation"]["command_seed"])
    )
    actor_raw, _ = eval_env.reset()
    running = torch.zeros(num_envs, device=self.env.device)
    steps = torch.zeros(num_envs, device=self.env.device)
    err_xy = torch.zeros(num_envs, device=self.env.device)
    err_yaw = torch.zeros(num_envs, device=self.env.device)
    pending = torch.ones(num_envs, dtype=torch.bool, device=self.env.device)
    completed_by_env: list[float | None] = [None] * episodes
    lengths_by_env: list[float | None] = [None] * episodes
    ended_terminated_by_env: list[int | None] = [None] * episodes
    ended_fell_by_env: list[int | None] = [None] * episodes
    ended_family_by_env: list[str | None] = [None] * episodes
    episode_err_xy_by_env: list[float | None] = [None] * episodes
    episode_err_yaw_by_env: list[float | None] = [None] * episodes
    valid_fractions: list[float] = []
    try:
        while bool(pending.any()):
            labels = eval_env.terrain_labels()
            active_valid = labels.valid[pending]
            valid_fractions.append(float(active_valid.float().mean()))
            action = self.trainer.student.sample(
                self.trainer.actor_normalizer(actor_raw), labels.labels, sampler=sampler
            )
            actor_raw, _, reward, terminated, truncated, info = eval_env.step(action)
            running += torch.where(pending, reward, torch.zeros_like(reward))
            steps += pending.to(steps.dtype)
            # The posture fields are dropped here on purpose. This runner is the
            # retained multi-head KD candidate's evaluation, not a headline gate,
            # and adding a metric to it would imply a comparability with the Base
            # reports that it does not have.
            step_err_xy, step_err_yaw, fell, _posture, _travel = _consume_e3_snapshot(
                info, num_envs, self.env.device
            )
            err_xy += torch.where(pending, step_err_xy, torch.zeros_like(step_err_xy))
            err_yaw += torch.where(
                pending, step_err_yaw, torch.zeros_like(step_err_yaw)
            )
            first_done = pending & (terminated | truncated)
            for env_id in first_done.nonzero(as_tuple=False).flatten().tolist():
                completed_by_env[env_id] = float(running[env_id])
                lengths_by_env[env_id] = float(steps[env_id])
                ended_terminated_by_env[env_id] = int(terminated[env_id])
                ended_fell_by_env[env_id] = int(fell[env_id])
                ended_family_by_env[env_id] = self.trainer.families[
                    int(labels.labels[env_id])
                ]
                episode_err_xy_by_env[env_id] = float(err_xy[env_id] / steps[env_id])
                episode_err_yaw_by_env[env_id] = float(err_yaw[env_id] / steps[env_id])
            pending[first_done] = False
    finally:
        eval_env.close()
    if any(
        value is None
        for records in (
            completed_by_env,
            lengths_by_env,
            ended_terminated_by_env,
            ended_fell_by_env,
            ended_family_by_env,
            episode_err_xy_by_env,
            episode_err_yaw_by_env,
        )
        for value in records
    ):
        raise RuntimeError(
            "E3 evaluation ended without one episode for every environment"
        )
    completed = cast(list[float], completed_by_env)
    lengths = cast(list[float], lengths_by_env)
    ended_terminated = cast(list[int], ended_terminated_by_env)
    ended_fell = cast(list[int], ended_fell_by_env)
    ended_family = cast(list[str], ended_family_by_env)
    episode_err_xy = cast(list[float], episode_err_xy_by_env)
    episode_err_yaw = cast(list[float], episode_err_yaw_by_env)
    values = torch.tensor(completed)
    episode_steps = torch.tensor(lengths)
    report: dict[str, Any] = {
        "episodes": episodes,
        "sampler": sampler,
        "episode_sampling": {
            "rule": "one_episode_per_env",
            "num_envs": num_envs,
            "length_bias": "none",
        },
        "routing_mode": self.routing_mode,
        "terrain_curriculum": False,
        "return_mean": float(values.mean()),
        "return_std": float(values.std(unbiased=False)),
        "episode_length_mean": float(episode_steps.mean()),
        "episode_length_max": float(episode_steps.max()),
        "terminated_fraction": sum(ended_terminated) / len(completed),
        "velocity_tracking_error_mean": _mean_or_none(episode_err_xy),
        "velocity_tracking_error_yaw_mean": _mean_or_none(episode_err_yaw),
        "fall_rate": sum(ended_fell) / len(completed),
        "oracle_valid_fraction": _mean_or_none(valid_fractions),
        "transitions": self.trainer.global_transitions,
        "wandb_run_id": self.logger.run_id,
        "episodes_detail": {
            "env_id": list(range(episodes)),
            "return": [float(value) for value in completed],
            "length": [float(value) for value in lengths],
            "terminated": ended_terminated,
            "fell": ended_fell,
            "family": ended_family,
            "velocity_error_xy": episode_err_xy,
            "velocity_error_yaw": episode_err_yaw,
        },
    }
    output = self.log_dir / f"evaluation_{self.trainer.global_transitions}.json"
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


__all__ = [
    "action_matching_attach_condition_identity",
    "action_matching_evaluate_stairs_slice",
    "action_matching_evaluate_stairs_slice_impl",
    "action_matching_log_evaluation_report",
    "action_matching_evaluate",
    "action_matching_evaluate_stairs_slice",
    "multihead_evaluate",
    "base_attach_condition_identity",
    "base_evaluate_single",
    "base_evaluate_stratified",
    "base_log_evaluation_report",
    "base_log_stratified_condition",
    "base_pin_routed_row",
    "base_promote_condition_metadata",
    "base_stratified_rows",
    "base_stratified_rows_from",
    "base_write_evaluation_report",
    "base_evaluate",
]
