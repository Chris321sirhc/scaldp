"""Scope: Base training orchestration; composes RunSession, Base learner and evaluation/media helpers.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.
"""

from __future__ import annotations

from scaldp.runs.memory_probe import log_update_memory

import gc
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

from scaldp.runs.lifecycle import RunSession

import torch

from scaldp.actions.bounds import (
    assert_joint_order,
    env_joint_order,
    resolve_action_bounds,
    verify_g1_reference,
)
from scaldp.trainers.base import create_base_trainer
from scaldp.checkpoints.contracts import (
    checkpoint_format_for_config,
    depth_checkpoint_schemas,
    validate_base_checkpoint_payload,
)
from scaldp.checkpoints.io import load_checkpoint
from scaldp.envs.mjlab import EVALUATION_MAX_EPISODE_STEPS
from scaldp.envs.stratified import STRATIFIED_EVALUATION_PROFILE
from scaldp.training_eval.publish import (
    bump_evaluation_status,
    note_evaluation_status,
    record_failed_evaluation,
)
from scaldp.runs.telemetry import (
    RunLogger,
    finished_episode_metrics,
    live_actor_metrics,
    public_update_metrics,
    set_logger_axes,
)


from scaldp.training_eval.common import _evaluation_max_episode_steps


from scaldp.training_eval.common import _requested_evaluation_conditions


from scaldp.training_eval.common import _scalar_log


from scaldp.training_eval.common import release_cached_memory


from scaldp.runs.metadata import checkpoint_metadata


class CTrudiMjlabRunner:
    def __init__(
        self,
        env: Any,
        config: dict[str, Any],
        log_dir: Path,
        repo_root: Path,
        logger: RunLogger | None = None,
        video_seconds: float = 10.0,
        curriculum_audit: bool = False,
        expected_contract: tuple[int, int, int] | None = None,
        expected_step_dt: float | None = None,
        twist_metrics: bool | None = None,
        fix_evaluation_terrain: bool | None = None,
        eval_play_env: bool = True,
        double_normalizer_update: bool = False,
    ) -> None:
        """Runner compatibility parameters default to the established G1 behaviour.

        `expected_contract` and `expected_step_dt` are handed to the evaluation env this
        runner builds for itself; None means the G1 values in `trudi/mjlab.py`, so a
        caller that predates P9 gets the identical checks it always did.
        `twist_metrics` is what a non-G1 task must turn off: the E3 snapshot reads
        `command_manager.get_term("twist")` and `termination_manager.get_term("fell_over")`,
        and a task defining neither cannot produce it. Return and episode length are
        emitted either way. None resolves the task's registry row
        (`spec.has_twist_command`, H-E27 Phase B).

        `fix_evaluation_terrain` pins the evaluation env's terrain difficulty, which is
        what makes a G1 specialist get measured on the terrain it is named for rather
        than on the near-flat start of its curriculum. It requires a procedural terrain
        generator; a flat task such as Ant-Flat has none and must turn it off. None
        resolves the task's registry row (`spec.has_terrain_grid`).

        Evaluation-only adapters may set `condition_report_extras` to add report
        fields after the shared identity builder, without subclass overrides.

        `eval_play_env` selects the task's play configuration for evaluation. The
        runner-side reference double update is controlled independently by
        `double_normalizer_update` and remains disabled unless requested.
        """
        self.env = env
        self.config = config
        # Documented evaluation hook: adapters append fields after condition identity.
        self.condition_report_extras: dict[str, Any] = {}
        self.log_dir = log_dir
        self.repo_root = repo_root
        self.session = RunSession.attach(
            logger
            or RunSession.open(
                False, project="", run_name="", config=config, log_root=log_dir
            ),
            log_dir,
        )
        self.logger = self.session
        self.video_seconds = video_seconds
        self._expected_contract = expected_contract
        self._expected_step_dt = expected_step_dt
        if twist_metrics is None or fix_evaluation_terrain is None:
            from scaldp.tasks import get_task_spec

            spec = get_task_spec(str(config.get("task_id")))
            if twist_metrics is None:
                twist_metrics = spec.has_twist_command
            if fix_evaluation_terrain is None:
                fix_evaluation_terrain = spec.has_terrain_grid
        self._twist_metrics = twist_metrics
        self._fix_evaluation_terrain = fix_evaluation_terrain
        self._eval_play_env = eval_play_env
        self._double_normalizer_update = double_normalizer_update
        self._curriculum_audit_requested = curriculum_audit
        _evaluation_max_episode_steps(config)
        conditions = _requested_evaluation_conditions(config)
        if conditions:
            if _evaluation_max_episode_steps(config) != EVALUATION_MAX_EPISODE_STEPS:
                raise ValueError("bridged evaluation requires max_episode_steps=1000")
            # The RUN-WIDE sampler stays ODE; a condition that wants the stochastic
            # policy asks for it by name (`sde_headline`) so the report says which
            # policy each number describes. A run-wide `sde` would silently retitle
            # every condition.
            if (config.get("evaluation") or {}).get("sampler", "ode") != "ode":
                raise ValueError(
                    "bridged evaluation requires the run-wide ODE sampler; "
                    "add the 'sde_headline' condition to score the stochastic policy"
                )
            if STRATIFIED_EVALUATION_PROFILE in conditions:
                # Resolve the row list now. A bad row is a config error, and finding it
                # at the first 5M evaluation boundary costs hours of training.
                self._stratified_rows_checked = self._stratified_rows_from(config)
        self.curriculum_audit = None
        self._audit_target = None
        self._d1_gate = config.get("d1_gate")
        self._d1_progress_path = (
            log_dir / "d1_progress.jsonl" if self._d1_gate is not None else None
        )
        if self._d1_progress_path is not None:
            self._d1_progress_path.parent.mkdir(parents=True, exist_ok=True)
            self._d1_progress_path.write_text("", encoding="utf-8")
        self._stop_requested = False
        self.trainer = create_base_trainer(config, env.num_envs, env.device)
        set_logger_axes(self.logger, self.trainer)
        self._verify_action_bounds_joint_order()
        self._setup_guided_teacher(env)
        self.actor_raw, self.critic_raw = env.reset()
        self.actor_obs, self.critic_obs = self.trainer.normalize_collection(
            self.actor_raw, self.critic_raw
        )
        # The constructor reset above is an environment initialisation, not an ended
        # episode.  Do not create or attach the recorder until it has completed.
        if curriculum_audit:
            self._start_curriculum_audit()
        self.episode_return = torch.zeros(env.num_envs, device=env.device)
        self.episode_length = torch.zeros(env.num_envs, device=env.device)

    def _setup_guided_teacher(self, env: Any) -> None:
        """Candidate A (H-E21): load the gated teacher when the run needs one.

        The teacher serves two readers. At ``lambda > 0`` the collection loop records
        its gated mean action as the KD target; at any ``lambda`` the evaluator
        compares the student's evaluation actions with it. Gate G's contract checks
        (observation width, sha256, joint order, units, routing family) run here,
        once, before the first transition. A Base run has no guided block and sets
        nothing.
        """
        self._guided_gate = None
        self._guided_collection_stats = None
        settings = getattr(self.trainer, "guided_settings", None)
        if settings is None or not (
            settings.active or settings.teacher_action_distance
        ):
            return
        from scaldp.supervision.guided_kd import TeacherCollectionStats, TeacherGate

        contract = self.config["contract"]
        if contract.get("teacher_kind") == "privileged_critic":
            # The privileged teacher reads the clean critic row; its width is the
            # critic's, not the packed actor_camera row's.
            teacher_observation_dim = int(contract["critic_observation_dim"])
            if settings.teacher.observation_dim != teacher_observation_dim:
                raise ValueError(
                    f"privileged teacher observation_dim {settings.teacher.observation_dim} != "
                    f"contract.critic_observation_dim {teacher_observation_dim}"
                )
        else:
            teacher_observation_dim = int(
                contract.get(
                    "teacher_observation_dim", contract["actor_observation_dim"]
                )
            )
        gate = TeacherGate(
            settings,
            task_id=str(self.config["task_id"]),
            terrain_family=str(self.config["terrain_family"]),
            teacher_observation_dim=teacher_observation_dim,
            device=env.device,
        )
        gate.validate_environment(env)
        if settings.routing is not None:
            # H-E41: the oracle's label order must be the gate's expert order.
            oracle = getattr(env, "oracle", None)
            if oracle is None or not hasattr(env, "terrain_labels"):
                raise RuntimeError(
                    "a routed guided_distillation run needs the mixed-family env and its oracle"
                )
            gate.validate_routing(oracle.families)
        self._guided_gate = gate
        if settings.active:
            self._guided_collection_stats = TeacherCollectionStats(
                settings.teacher.joint_order,
                settings.delta,
                families=settings.routing.families
                if settings.routing is not None
                else None,
                teacher_families=(
                    getattr(gate.spec, "family", None)
                    or self.config.get("terrain_family"),
                )
                if settings.routing is None
                else settings.routing.families,
            )

    def _teacher_input(self, env: Any, actor_raw: torch.Tensor) -> torch.Tensor:
        contract = self.config.get("contract", {})
        actor_dim = contract.get("actor_observation_dim")
        if contract.get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
            return env.diagnostic_teacher_observation()[1]
        if contract.get("teacher_kind") == "privileged_critic":
            cached = getattr(env, "critic_observations", None)
            if not callable(cached):
                raise RuntimeError(
                    "privileged critic teacher requires cached critic observations"
                )
            return cached()
        if (
            actor_dim is None
            or contract.get("teacher_observation_dim", actor_dim) == actor_dim
        ):
            return actor_raw
        cached = getattr(env, "teacher_observations", None)
        if not callable(cached):
            raise RuntimeError(
                "depth teacher diagnostics require cached privileged observations"
            )
        return cached()

    def _observe_teacher_distance(
        self,
        env: Any,
        actor_raw: torch.Tensor,
        action: torch.Tensor,
        pending: torch.Tensor,
        metric: Any,
        routed: bool,
    ) -> None:
        observation = self._teacher_input(env, actor_raw)
        if routed:
            labels = env.terrain_labels()
            metric.observe(observation, action, pending, labels.labels, labels.valid)
        else:
            metric.observe(observation, action, pending)

    def _verify_action_bounds_joint_order(self) -> None:
        """Refuse a per-joint bounds vector built in a different order than the env's.

        W-0g section 5, requirement 5. A permutation is the failure with no symptom:
        training would proceed, converge on something, and be a policy for a robot whose
        joints are wired differently from the one in the simulator. There is nothing to
        detect it downstream, so it is checked once, here, before the first rollout.

        Uniform bounds need no check -- every coordinate carries the same b and c, so
        no permutation can change them -- and per-joint bounds that recorded no joint
        order are refused rather than trusted.
        """
        # Resolved from the config rather than read off the trainer: they are the same
        # bounds, and the config is available whatever the trainer is.
        spec = (self.config.get("diffusion") or {}).get("action_bounds")
        if not isinstance(spec, dict):
            return  # absent or a bare scalar: one b and one c for every coordinate
        bounds = resolve_action_bounds(spec, int(self.config["contract"]["action_dim"]))
        if bounds.is_uniform:
            return
        if bounds.joint_names is None:
            raise RuntimeError(
                "per-joint action bounds carry no joint order; refusing to train, because "
                "a permuted bounds vector cannot be detected after the fact"
            )
        verify_g1_reference()
        assert_joint_order(
            env_joint_order(self.env, expected_dim=len(bounds.c)), bounds.joint_names
        )

    def _underlying_env(self) -> Any:
        underlying = self.env
        seen: set[int] = set()
        while hasattr(underlying, "env") and id(underlying) not in seen:
            seen.add(id(underlying))
            underlying = underlying.env
        return underlying

    def _start_curriculum_audit(self) -> None:
        from src.tasks.velocity.mdp.curriculums import TerrainCurriculumAudit

        self.curriculum_audit = TerrainCurriculumAudit(
            self.log_dir / "curriculum_audit.jsonl",
            str(self.config["task_id"]),
            str(
                self.config.get("terrain_family", self.config.get("teacher", "unknown"))
            ),
        )
        self._attach_curriculum_audit()

    def _attach_curriculum_audit(self) -> None:
        if self.curriculum_audit is None:
            return
        self._audit_target = self._underlying_env()
        setattr(self._audit_target, "_curriculum_audit", self.curriculum_audit)

    def _detach_curriculum_audit(self) -> None:
        if self._audit_target is None or self.curriculum_audit is None:
            return
        if (
            getattr(self._audit_target, "_curriculum_audit", None)
            is self.curriculum_audit
        ):
            delattr(self._audit_target, "_curriculum_audit")
        self._audit_target = None

    def request_stop(self) -> None:
        """Request a clean stop at the next learner iteration boundary."""
        self._stop_requested = True

    def _record_d1_progress(self, metrics: dict[str, float]) -> None:
        progress_path = getattr(self, "_d1_progress_path", None)
        if progress_path is None:
            return
        terrain = self._underlying_env().scene.terrain
        levels = getattr(terrain, "terrain_levels", None)
        if not isinstance(levels, torch.Tensor) or levels.numel() == 0:
            raise RuntimeError(
                "D1 gate requires terrain_levels after every learner iteration"
            )
        levels = levels.detach().float()
        row = {
            "iteration": int(self.trainer.iteration),
            "terrain_level_mean": float(levels.mean()),
            "resets": float(metrics.get("curriculum_audit/resets", 0.0)),
            "replay_consistency": float(
                metrics.get("curriculum_audit/replay_consistency", 0.0)
            ),
        }
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def collect_and_update(self) -> dict[str, float]:
        rollout_steps = self.config["training"]["rollout_steps"]
        measure_video_cost = bool(
            self.config["training"].get("video_cost_timing", False)
        )
        env_step_seconds = 0.0
        cuda_available = measure_video_cost and torch.cuda.is_available()
        if cuda_available:
            torch.cuda.reset_peak_memory_stats()
        finished_returns: list[float] = []
        finished_lengths: list[float] = []
        terminated_count = 0.0
        environment_log: dict[str, list[float]] = {}
        for _ in range(rollout_steps):
            episode_length = self.env.episode_length_buf.clone()
            guided_columns: dict[str, torch.Tensor] | None = None
            guided_stats = getattr(self, "_guided_collection_stats", None)
            if guided_stats is not None:
                # Gate G on every sample, before any target arithmetic. Ant-Flat has
                # one family and one teacher, so routing is fixed at construction.
                teacher_observation = self._teacher_input(self.env, self.actor_raw)
                if self._guided_gate.routing is None:
                    teacher_actions = self._guided_gate.query(teacher_observation)
                    guided_stats.observe(
                        teacher_actions,
                        self.trainer.actor.action_b,
                        self.trainer.actor.action_c,
                    )
                    guided_columns = {
                        "teacher_actions": teacher_actions,
                        "teacher_valid": torch.ones(
                            teacher_actions.shape[0],
                            dtype=torch.bool,
                            device=teacher_actions.device,
                        ),
                    }
                else:
                    # H-E41: the oracle label of the tile each robot stands on picks its
                    # expert. An out-of-grid robot keeps a clamped label (a finite target)
                    # and v = 0, so the KD term never reads a guessed route.
                    labels = self.env.terrain_labels()
                    teacher_actions = self._guided_gate.query(
                        teacher_observation, labels.labels
                    )
                    guided_stats.observe(
                        teacher_actions,
                        self.trainer.actor.action_b,
                        self.trainer.actor.action_c,
                    )
                    guided_stats.observe_routes(
                        teacher_actions,
                        self.trainer.actor.action_b,
                        self.trainer.actor.action_c,
                        labels.labels,
                        labels.valid,
                    )
                    guided_columns = {
                        "teacher_actions": teacher_actions,
                        "teacher_valid": labels.valid.clone(),
                        "teacher_labels": labels.labels.clone(),
                    }
            with torch.no_grad():
                action, value = self.trainer.action_and_value(
                    self.actor_obs, self.critic_obs, sampler="sde"
                )
            env_step_started = time.perf_counter() if measure_video_cost else 0.0
            next_actor_raw, next_critic_raw, reward, terminated, truncated, info = (
                self.env.step(action)
            )
            if measure_video_cost:
                env_step_seconds += time.perf_counter() - env_step_started
            self.episode_return += reward
            self.episode_length += 1
            done = terminated | truncated
            if bool(done.any()):
                done_ids = done.nonzero(as_tuple=False).flatten()
                finished_returns.extend(self.episode_return[done_ids].tolist())
                finished_lengths.extend(self.episode_length[done_ids].tolist())
                terminated_count += float(terminated[done_ids].sum())
                self.episode_return[done_ids] = 0.0
                self.episode_length[done_ids] = 0.0
            for log_key, log_value in _scalar_log(info).items():
                environment_log.setdefault(log_key, []).append(log_value)
            with torch.no_grad():
                next_actor_obs, next_critic_obs = self.trainer.normalize_collection(
                    next_actor_raw, next_critic_raw
                )
                if getattr(self.trainer, "window_layout", None) is not None:
                    # PF4a item 2: window mode computes the soft bootstrap
                    # exactly once, inside add_transition after the carry has
                    # advanced. Sampling here would act on a stale window (the
                    # carry still ends at t-1) and waste an SDE chain; the
                    # value is filled engine-side with no placeholder. The
                    # legacy path below is byte-identical (hash probe).
                    bootstrap = None
                else:
                    next_action, bootstrap = self.trainer.action_and_value(
                        next_actor_obs, next_critic_obs, sampler="sde"
                    )
                    del next_action
            self.trainer.add_transition(
                self.actor_obs,
                self.critic_obs,
                next_actor_obs,
                next_critic_obs,
                action,
                reward,
                terminated,
                truncated,
                value,
                bootstrap,
                episode_length,
                **(
                    {"guided_kd_columns": guided_columns}
                    if guided_columns is not None
                    else {}
                ),
            )
            self.actor_raw, self.critic_raw = next_actor_raw, next_critic_raw
            self.actor_obs, self.critic_obs = next_actor_obs, next_critic_obs
            if getattr(self, "_double_normalizer_update", False):
                # The reference updates its statistics on the acting observation and
                # again on the next observation. Keep this runner-side compatibility
                # path explicit; the default runner update remains single-counted.
                self.actor_obs, self.critic_obs = self.trainer.normalize_collection(
                    self.actor_raw, self.critic_raw
                )
        update_started = time.perf_counter()
        metrics = self.trainer.update()
        self._learning_seconds = time.perf_counter() - update_started
        metrics.update(live_actor_metrics(getattr(self.trainer, "actor", None)))
        if getattr(self, "_guided_collection_stats", None) is not None:
            metrics.update(self._guided_collection_stats.drain())
        if measure_video_cost:
            metrics["env_step_seconds"] = env_step_seconds
            metrics["update_seconds"] = self._learning_seconds
            metrics["peak_gpu_memory_mb"] = (
                torch.cuda.max_memory_allocated() / (1024**2) if cuda_available else 0.0
            )
        if self.curriculum_audit is not None:
            metrics.update(self.curriculum_audit.consume_metrics())
        # Losses alone cannot say whether the robot walks, so report the behaviour the
        # rollout actually produced alongside them.
        if finished_returns:
            metrics["episode_return_mean"] = sum(finished_returns) / len(
                finished_returns
            )
            metrics["episode_length_mean"] = sum(finished_lengths) / len(
                finished_lengths
            )
            metrics["episodes_finished"] = float(len(finished_returns))
            metrics["terminated_fraction"] = terminated_count / len(finished_returns)
        metrics.update(
            finished_episode_metrics(self, finished_returns, finished_lengths)
        )
        for key, values in environment_log.items():
            metrics[f"env/{key}"] = sum(values) / len(values)
        return metrics

    def save(self, name: str | None = None) -> Path:
        path = self.log_dir / (name or f"model_{self.trainer.global_transitions}.pt")
        if path.name == "model_final.pt":
            raise ValueError(
                "save the numbered checkpoint first, then publish its final copy"
            )
        metadata = checkpoint_metadata(self.config, self.repo_root, "sde")
        environment_config = self.env.env.cfg
        # mjlab configs contain local lambdas that are not pickleable after
        # ``dataclasses.asdict``. The complete resolved dataclass repr is stable
        # checkpoint provenance without retaining those executable objects.
        metadata["resolved_environment_config"] = {
            "type": f"{type(environment_config).__module__}.{type(environment_config).__qualname__}",
            "repr": repr(environment_config),
        }
        # Carry the wandb run id so `--resume` can reattach to the same run instead of
        # opening a second one and splitting the metric history at the break. Absent for
        # runs captured with wandb disabled, which is why the reader treats it as optional.
        if self.logger.run_id is not None:
            metadata["wandb_run_id"] = self.logger.run_id
        payload = self.trainer.checkpoint_payload(metadata)
        RunSession.write_checkpoint(path, payload)
        loaded = load_checkpoint(path, map_location=self.env.device)
        for key in (
            "actor",
            "reference_actor",
            "critic",
            "actor_normalizer",
            "critic_normalizer",
        ):
            original = payload[key]
            if original.keys() != loaded[key].keys() or any(
                not torch.equal(original[item], loaded[key][item]) for item in original
            ):
                raise RuntimeError(f"checkpoint round-trip differs for {key}")
        return path

    @torch.no_grad()
    def evaluate(self, episodes: int, *, both_configs: bool = False) -> dict[str, Any]:
        from scaldp.training_eval.training import base_evaluate

        return base_evaluate(self, episodes, both_configs=both_configs)

    @staticmethod
    def _stratified_rows_from(config: dict[str, Any]) -> tuple[int, ...]:
        from scaldp.training_eval.training import base_stratified_rows_from

        return base_stratified_rows_from(config)

    def _stratified_rows(self) -> tuple[int, ...]:
        from scaldp.training_eval.training import base_stratified_rows

        return base_stratified_rows(self)

    @torch.no_grad()
    def _evaluate_stratified(self, episodes: int) -> dict[str, Any]:
        from scaldp.training_eval.training import base_evaluate_stratified

        return base_evaluate_stratified(self, episodes)

    def _attach_condition_identity(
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
        from scaldp.training_eval.training import base_attach_condition_identity

        return base_attach_condition_identity(
            self,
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

    @torch.no_grad()
    def _evaluate_single(
        self,
        episodes: int,
        *,
        play_env: bool,
        condition: str | None = None,
        terrain_row: int | None = None,
        sampler_override: str | None = None,
        routed_row: int | None = None,
    ) -> dict[str, Any]:
        from scaldp.training_eval.training import base_evaluate_single

        return base_evaluate_single(
            self,
            episodes,
            play_env=play_env,
            condition=condition,
            terrain_row=terrain_row,
            sampler_override=sampler_override,
            routed_row=routed_row,
        )

    @staticmethod
    def _pin_routed_row(
        eval_env: Any, row: int, num_envs: int
    ) -> tuple[dict[str, Any], dict[str, list[Any]]]:
        from scaldp.training_eval.training import base_pin_routed_row

        return base_pin_routed_row(eval_env, row, num_envs)

    def _write_evaluation_report(self, report: dict[str, Any]) -> None:
        from scaldp.training_eval.training import base_write_evaluation_report

        return base_write_evaluation_report(self, report)

    @torch.no_grad()
    def monitor_current(self) -> dict[str, Any] | None:
        from scaldp.training_eval.monitor import base_monitor_current

        return base_monitor_current(self)

    def load(self, path: str | Path) -> None:
        payload = load_checkpoint(path, map_location=self.env.device)
        if payload["metadata"]["task_id"] != self.config["task_id"]:
            raise ValueError("checkpoint task does not match requested environment")
        self.trainer.load_checkpoint_payload(payload)
        set_logger_axes(self.logger, self.trainer)
        # T32: a bounds mismatch (or an unrecorded box) is warned by the trainer; put
        # it where a batch log cannot swallow it -- the run log, the run's wandb
        # metadata, and a marker beside the checkpoints.
        note = getattr(self.trainer, "action_bounds_note", None)
        if note:
            print(f"[trudi] {note['message']}", flush=True)
            record = dict(note, resumed_from=str(path))
            try:
                self.log_dir.joinpath("action_bounds_resume_warning.json").write_text(
                    json.dumps(record, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            except OSError as error:
                print(
                    f"[trudi] could not write the bounds warning marker: {error}",
                    flush=True,
                )
            if self.logger is not None and hasattr(self.logger, "note"):
                self.logger.note("action_bounds_resume", record)
        # The simulator starts a fresh episode on process resume. Recompute its
        # already-collected reset observation with the restored (frozen) statistics;
        # retaining the pre-load normalization would mix two normalizer states.
        with torch.no_grad():
            self.actor_obs = self.trainer.actor_normalizer(self.actor_raw)
            self.critic_obs = self.trainer.critic_normalizer(self.critic_raw)

    def close(self) -> None:
        """Flush and close opt-in audit output."""
        if self.curriculum_audit is not None:
            self._detach_curriculum_audit()
            self.curriculum_audit.close()
            self.curriculum_audit = None

    def train(self, max_iterations: int | None = None) -> Path | None:
        from scaldp.runs.depth_witness import write_initial_encoder

        encoder = None
        if self.config.get("task_id") in {
            "Unitree-Go2-Rough-G1Cmd-Depth",
            "Unitree-Go2-Stairs-G1Cmd-Depth",
        }:
            encoder = self.trainer.actor.encoder_witness
        write_initial_encoder(
            task_id=self.config.get("task_id"), encoder=encoder, run_dir=self.log_dir
        )
        budget = int(self.config["training"]["total_transitions"])
        checkpoint_interval = int(
            self.config["training"]["checkpoint_interval_transitions"]
        )
        evaluation_interval = int(
            self.config["training"]["evaluation_interval_transitions"]
        )
        # Clips are the expensive half of an evaluation and the metrics are the
        # evidence half, so they get separate cadences: every evaluation reports,
        # every Nth evaluation also records. Derived from the transition grid
        # rather than a running counter so a resumed run keeps the same phase.
        video_every = int(self.config["training"].get("video_every_n_evaluations", 1))
        video_enabled = video_every > 0
        next_checkpoint = (
            (self.trainer.global_transitions // checkpoint_interval) + 1
        ) * checkpoint_interval
        next_evaluation = (
            (self.trainer.global_transitions // evaluation_interval) + 1
        ) * evaluation_interval
        monitor_settings = self.config.get("monitor_current") or {}
        monitor_enabled = bool(monitor_settings.get("enabled", False))
        monitor_interval = int(monitor_settings.get("interval_transitions", 0))
        next_monitor = (
            ((self.trainer.global_transitions // monitor_interval) + 1)
            * monitor_interval
            if monitor_enabled and monitor_interval > 0
            else None
        )
        latest: Path | None = None
        updates_since_start = False

        def reusable_current_checkpoint(expected: Path) -> bool:
            if updates_since_start or not expected.is_file():
                return False
            try:
                payload = load_checkpoint(expected, map_location="cpu")
                metadata = payload.get("metadata")
                if not (
                    isinstance(payload, dict)
                    and isinstance(metadata, dict)
                    and payload.get("global_transitions")
                    == self.trainer.global_transitions
                    and payload.get("iteration") == self.trainer.iteration
                    and metadata.get("task_id") == self.config.get("task_id")
                    and payload.get("profile") == self.trainer.PROFILE_NAME
                    and all(
                        key in payload for key in ("actor", "critic", "storage", "rng")
                    )
                ):
                    return False
                if self.config.get("task_id") in {
                    "Unitree-Go2-Rough-G1Cmd-Depth",
                    "Unitree-Go2-Stairs-G1Cmd-Depth",
                }:
                    identity = validate_base_checkpoint_payload(payload)
                    schemas = depth_checkpoint_schemas(self.config)
                    if (
                        identity.format_version
                        != checkpoint_format_for_config(self.config)
                        or any(
                            payload.get(key) != schemas[key]
                            for key in ("observation_schema", "actor_normalizer_schema")
                        )
                        or payload.get("score_architecture")
                        != self.trainer.architecture_manifest()
                    ):
                        return False
                for key in ("actor", "critic"):
                    # R9 retained: getattr only in
                    # CTrudiMjlabRunner.train.reusable_current_checkpoint. Use only the existing
                    # support-restart flag or saved normalizer/cache attribute roster in its named
                    # scope. Keep relocation read-only and restores unchanged. Never update
                    # normalization while checking it, broaden foreign mutation, or import
                    # analysis/playback.
                    current = getattr(self.trainer, key).state_dict()
                    saved = payload[key]
                    if current.keys() != saved.keys() or any(
                        not torch.equal(current[name].cpu(), saved[name].cpu())
                        for name in current
                    ):
                        return False
                return True
            except (
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                AttributeError,
                KeyError,
            ):
                return False

        def save_leg_end() -> Path:
            nonlocal latest
            expected = self.log_dir / f"model_{self.trainer.global_transitions}.pt"
            if latest != expected:
                if reusable_current_checkpoint(expected):
                    latest = expected
                else:
                    latest = self.save()
            return latest

        while self.trainer.global_transitions < budget:
            if self._stop_requested:
                # An interrupted diagnostic must get its small audit artefact out
                # before any final checkpoint round-trip can consume the signal
                # grace window.  The caller's finally block remains idempotent.
                self.close()
                return save_leg_end()
            if max_iterations is not None and self.trainer.iteration >= max_iterations:
                break
            started = time.perf_counter()
            transition_start = self.trainer.global_transitions
            metrics = self.collect_and_update()
            log_update_memory(self.trainer.iteration)
            updates_since_start = True
            metrics.update(
                iteration=self.trainer.iteration,
                transitions=self.trainer.global_transitions,
                seconds=time.perf_counter() - started,
            )
            self._record_d1_progress(metrics)
            print(json.dumps(metrics, sort_keys=True), flush=True)
            step = self.trainer.global_transitions
            set_logger_axes(self.logger, self.trainer)
            # Keep raw JSON and scheduler/readout keys above; only the public wire
            # uses v2 names and shared top-level clocks.
            RunSession.attach(self.logger, self.log_dir).emit_update(
                lambda: public_update_metrics(
                    metrics,
                    student=False,
                    learning_seconds=getattr(
                        self,
                        "_learning_seconds",
                        float(metrics.get("update_seconds", 0.0)),
                    ),
                    rollout_transitions=step - transition_start,
                    guided_kd_enabled=getattr(self.trainer, "guided_kd", None)
                    is not None,
                ),
                prefix="",
                step=step,
            )
            if self._stop_requested:
                self.close()
                return save_leg_end()
            if (
                metrics["critic_boundary_fraction"]
                > self.config["training"]["critic_boundary_restart_threshold"]
            ):
                if (
                    self.trainer.support_restarts
                    >= self.config["training"]["max_boundary_restarts"]
                ):
                    raise RuntimeError(
                        "critic support boundary threshold exceeded after the one allowed restart"
                    )
                low, high = self.config["network"]["critic_support"]
                factor = self.config["training"]["critic_boundary_expansion"]
                self.config["network"]["critic_support"] = [low * factor, high * factor]
                self.trainer = create_base_trainer(
                    self.config, self.env.num_envs, self.env.device
                )
                set_logger_axes(self.logger, self.trainer)
                # R9 retained: self.trainer.support_restarts only in CTrudiMjlabRunner.train. Use
                # only the existing support-restart flag or saved normalizer/cache attribute roster
                # in its named scope. Keep relocation read-only and restores unchanged. Never update
                # normalization while checking it, broaden foreign mutation, or import
                # analysis/playback.
                self.trainer.support_restarts = 1
                self._detach_curriculum_audit()
                self.actor_raw, self.critic_raw = self.env.reset()
                self.actor_obs, self.critic_obs = self.trainer.normalize_collection(
                    self.actor_raw, self.critic_raw
                )
                self._attach_curriculum_audit()
                next_checkpoint = checkpoint_interval
                latest = None
                print(
                    "[trudi] critic support expanded once; task restarted from transition zero",
                    flush=True,
                )
                continue
            if self._stop_requested:
                self.close()
                return save_leg_end()
            if self.trainer.global_transitions >= next_checkpoint:
                latest = self.save()
                next_checkpoint += checkpoint_interval
            if self._stop_requested:
                self.close()
                return save_leg_end()
            if (
                self.config.get("logging", {}).get("eval", {}).get("enabled", True)
                and self.trainer.global_transitions >= next_evaluation
            ):
                # Evaluation and clip recording are reporting steps: they stand up a
                # second simulator next to the live one, and losing that allocation
                # must not discard hours of training that is itself healthy.
                evaluation_started = time.perf_counter()
                # AZ WP7: a failed evaluation leaves evidence -- a record on
                # disk, the trudi/diag/evaluation_status counters, and the
                # evaluation_last_error note -- instead of a console line only.
                bridge_conditions = (self.config.get("evaluation") or {}).get(
                    "conditions"
                ) or None
                failed_condition = (
                    "+".join(bridge_conditions) if bridge_conditions else None
                )
                try:
                    report = self.evaluate(int(self.config["evaluation"]["episodes"]))
                except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                    self._evaluation_status = record_failed_evaluation(
                        self.logger,
                        getattr(self, "_evaluation_status", None),
                        run_dir=self.log_dir,
                        transitions=self.trainer.global_transitions,
                        condition=failed_condition,
                        error=str(error),
                        wandb_run_id=getattr(self.logger, "run_id", None),
                        step=self.trainer.global_transitions,
                    )
                    evaluation_elapsed = time.perf_counter() - evaluation_started
                    print(
                        f"[trudi] evaluation elapsed_seconds={evaluation_elapsed:.6f} "
                        f"transitions={self.trainer.global_transitions} status=failed",
                        flush=True,
                    )
                    print(
                        f"[trudi] evaluation failed at {self.trainer.global_transitions}: {error}",
                        flush=True,
                    )
                    release_cached_memory()
                else:
                    self._evaluation_status = bump_evaluation_status(
                        getattr(self, "_evaluation_status", None), completed=True
                    )
                    note_evaluation_status(
                        self.logger,
                        self._evaluation_status,
                        step=self.trainer.global_transitions,
                    )
                    evaluation_elapsed = time.perf_counter() - evaluation_started
                    print(
                        f"[trudi] evaluation elapsed_seconds={evaluation_elapsed:.6f} "
                        f"transitions={self.trainer.global_transitions} status=passed",
                        flush=True,
                    )
                    # Aggregates only on the console: the per-episode record is 300
                    # numbers per evaluation, and at a 5M cadence that buries the
                    # training trace in the slurm log it is monitored from. The full
                    # record still goes to evaluation_<transitions>.json.
                    console = {
                        k: v for k, v in report.items() if k != "episodes_detail"
                    }
                    print(json.dumps(console, sort_keys=True), flush=True)
                    RunSession.attach(self.logger, self.log_dir).report(
                        "log", lambda: self._log_evaluation_report(report)
                    )
                # The budget is a whole multiple of the interval, so the final
                # evaluation index is divisible by any N that divides the count --
                # at 50M/5M and N=2 that is indices 2,4,...,10, and the trained
                # policy's own clip is the last one recorded rather than a
                # casualty of the thinning.
                if (
                    video_enabled
                    and (self.trainer.global_transitions // evaluation_interval)
                    % video_every
                    == 0
                ):
                    RunSession.attach(self.logger, self.log_dir).report(
                        "media", lambda: self.record_clip()
                    )
                next_evaluation += evaluation_interval
            if (
                next_monitor is not None
                and self.trainer.global_transitions >= next_monitor
            ):
                try:
                    self.monitor_current()
                except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                    print(
                        f"[trudi] monitor_current failed at {self.trainer.global_transitions}: {error}",
                        flush=True,
                    )
                    release_cached_memory()
                while next_monitor <= self.trainer.global_transitions:
                    next_monitor += monitor_interval
        numbered = save_leg_end()
        return (
            RunSession.publish_final(numbered)
            if self.trainer.global_transitions >= budget and not self._stop_requested
            else numbered
        )

    def _log_evaluation_report(self, report: dict[str, Any]) -> None:
        from scaldp.training_eval.training import base_log_evaluation_report

        return base_log_evaluation_report(self, report)

    def _log_stratified_condition(
        self, note: Any, namespace: str, sub_report: dict[str, Any], step: int
    ) -> None:
        from scaldp.training_eval.training import base_log_stratified_condition

        return base_log_stratified_condition(self, note, namespace, sub_report, step)

    @staticmethod
    def _promote_condition_metadata(
        note: Any, namespace: str, sub_report: dict[str, Any]
    ) -> None:
        from scaldp.training_eval.training import base_promote_condition_metadata

        return base_promote_condition_metadata(note, namespace, sub_report)

    def record_clip(self) -> Path | None:
        from scaldp.media.schedule import base_record_clip

        return base_record_clip(self)

    def _record_clip_variant(self, *, perturbed: bool) -> Path | None:
        from scaldp.media.schedule import base_record_clip_variant

        return base_record_clip_variant(self, perturbed=perturbed)

    def _record_media_status(
        self,
        *,
        written: bool,
        step: int,
        reason: str | None = None,
        variant: str = "clean",
    ) -> None:
        from scaldp.media.schedule import base_record_media_status

        return base_record_media_status(
            self, written=written, step=step, reason=reason, variant=variant
        )

    def record_qualitative_clip(
        self,
        profile: str,
        row: int,
        column: int,
        output: Path,
        *,
        command: tuple[float, float, float] = (0.5, 0.0, 0.0),
        environment_seed: int | None = None,
        seconds: float = 10.0,
    ) -> dict[str, Any]:
        from scaldp.media.schedule import base_record_qualitative_clip

        return base_record_qualitative_clip(
            self,
            profile,
            row,
            column,
            output,
            command=command,
            environment_seed=environment_seed,
            seconds=seconds,
        )


__all__ = [
    "Any",
    "CTrudiMjlabRunner",
    "Callable",
    "DEFAULT_EVALUATION_MAX_EPISODE_STEPS",
    "DEFAULT_STRATIFIED_ROWS",
    "DEFAULT_TEACHER_MANIFEST",
    "E3_POSTURE_SNAPSHOT_FIELDS",
    "E3_TRAVEL_SNAPSHOT_FIELDS",
    "E3_TWIST_SNAPSHOT_FIELDS",
    "E3_TWIST_SNAPSHOT_KEY",
    "EVALUATION_CONDITION_NAMESPACES",
    "EVALUATION_MAX_EPISODE_STEPS",
    "EVALUATION_PROFILES",
    "EVALUATION_PROFILE_SAMPLERS",
    "EVAL_EMIT_DROPPED_CONFIG_CONSTANTS",
    "Mapping",
    "PLAY_EVALUATION_PROFILES",
    "Path",
    "REASON_ZERO_EPISODE",
    "ROUTED_POSTHOC_ATTRIBUTE",
    "ROUTED_STRATIFIED_PROFILE",
    "RunLogger",
    "STRATIFIED_EVALUATION_PROFILE",
    "TRAINING_CURRENT_SIDECAR_SCHEMAS",
    "TRAIN_TERRAIN_ROWS",
    "TRAVEL_METRIC_DEFINITIONS",
    "VIDEO_BURN_IN_EVALUATIONS",
    "_consume_e3_snapshot",
    "_evaluation_max_episode_steps",
    "_fallback_condition_metadata",
    "_fell_over",
    "_git_commit",
    "_guided_evaluation_diagnostics",
    "_is_guided_evaluation_key",
    "_managers",
    "_mean_or_none",
    "_monitor_terrain_manager",
    "_optional_snapshot_fields",
    "_posture_mean",
    "_recorded_action_bounds",
    "_requested_evaluation_conditions",
    "_scalar_log",
    "_twist_errors",
    "allocate_monitor_current_pairs",
    "assert_joint_order",
    "assert_video_artifact",
    "assert_video_schedule",
    "base_condition_identity",
    "bump_evaluation_status",
    "cast",
    "checkpoint_format_for_config",
    "checkpoint_metadata",
    "condition_fingerprint",
    "create_base_trainer",
    "depth_checkpoint_schemas",
    "efficiency",
    "env_joint_order",
    "family_summaries",
    "finished_episode_metrics",
    "gc",
    "json",
    "live_actor_metrics",
    "load_checkpoint",
    "load_teacher_records",
    "math",
    "monitor_current_row_fractions",
    "note_evaluation_status",
    "os",
    "parse_guided_settings",
    "promote_condition_metadata",
    "public_update_metrics",
    "publish_evaluation_report",
    "publish_final_checkpoint",
    "publish_stratified_condition",
    "random",
    "record_failed_evaluation",
    "record_media_status",
    "release_cached_memory",
    "resolve_action_bounds",
    "resolved_env_facts",
    "routed_envs",
    "routed_episode_stamps",
    "routed_row_metadata",
    "routed_row_tile_assignment",
    "save_numbered_checkpoint",
    "scheduled_video_evaluation_indices",
    "select_training_current_terrain",
    "set_logger_axes",
    "snapshot_monitor_current_occupancy",
    "straightness",
    "stratified_difficulty_band",
    "subprocess",
    "time",
    "torch",
    "validate_base_checkpoint_payload",
    "validate_stratified_rows",
    "verify_g1_reference",
]
