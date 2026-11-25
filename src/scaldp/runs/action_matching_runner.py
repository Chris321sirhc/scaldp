"""Scope: Action-matching orchestration; composes existing learner, logger and media; shared lifecycle from runs.lifecycle.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Existing family observation/action and checkpoint shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scaldp.runs.lifecycle import RunSession

import torch

from scaldp.config_action_matching import (
    ACTION_MATCHING_MODE,
    ACTION_MATCHING_OBJECTIVE,
    ACTION_MATCHING_TASK_CONTRACTS,
    _finite_number,
)
from scaldp.actions.projection import (
    DEFAULT_DT,
    DEFAULT_HUBER_DELTA,
    DEFAULT_LAMBDA,
    envside_box_coefficients,
    project_teacher_mean,
    resolve_action_contract,
    support_limits,
    teacher_box_coordinates,
)
from scaldp.trainers.action_matching import (
    ActionMatchingTrainer,
)
from scaldp.runs.action_matching_checkpoint import action_matching_metadata
from scaldp.rewards.action_matching import (
    action_matching_reward,
    normalized_action_distance,
)
from scaldp.actions.bounds import assert_joint_order
from scaldp.checkpoints.io import load_checkpoint
from scaldp.training_eval.publish import (
    bump_evaluation_status,
    note_evaluation_status,
    record_failed_evaluation,
)
from scaldp.envs.oracle_labels import route_switches
from scaldp.envs.mixed_recipe import mixed_task_for
from scaldp.training_eval.common import _scalar_log, release_cached_memory
from scaldp.runs.telemetry import (
    RunLogger,
    finished_episode_metrics,
    live_actor_metrics,
    public_update_metrics,
    set_logger_axes,
)
from scaldp.supervision.teacher_stats import TeacherActionStats
from scaldp.runs.startup import maybe_seeded_startup


# W-0g decision D3. The student trains on `Unitree-G1-Rough`, the unfiltered parent
# recipe, so every number `evaluate()` returns averages stairs, slopes, rough and waves.
# The comparison curve for this work package is a stairs curve (W0e run 6625085), and a
# four-terrain average cannot be compared to it in either direction. This slice reads the
# same mixed student on stairs alone.
#
# It runs on the REGISTERED stairs task, not on `build_mixed_family_env(families=("stairs",))`.
# Chris chose the registered task because 6625085 ran in exactly that environment, and
# reproducing that environment is the whole point. `unitree_g1_stairs_env_cfg` is the
# rough recipe with `sub_terrains` filtered to the stairs keyword, so the terrain is the
# parent's stairs columns either way; what the registered task also carries is the
# specialist's nconmax, difficulty range and curriculum shape.
#
# A slice number is a stairs read OF A MIXED STUDENT. It is not a stairs-only student and
# must never be tabulated as one.
#
# The slice task is per robot (`RobotSpec.stairs_slice_task_id`, S-T-GO2-STUDENT-AM):
# this constant is the G1 row's value, `Unitree-G1-Stairs`, pinned equal by test, and
# `stairs_slice_task_for` resolves any robot.
# Fixed by D3, not inherited from `evaluation.episodes`. The slice and the mixed
# evaluation are two separate reads, and tying the slice's population to the mixed one
# would let a change to either silently move the other.


from scaldp.training_eval.common import stairs_slice_settings


from scaldp.training_eval.common import _percentile


from scaldp.training_eval.common import _phase_sentinel


from scaldp.training_eval.common import refuse_gridless_g1_machinery


class ActionMatchingMjlabRunner:
    """One Base actor/critic with oracle teacher queries during collection only."""

    def __init__(
        self,
        env: Any,
        config: dict[str, Any],
        log_dir: Path,
        repo_root: Path,
        teachers: Any,
        logger: RunLogger | None = None,
        video_seconds: float = 10.0,
        curriculum_audit: bool = False,
    ) -> None:
        self.env = env
        self.config = config
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.repo_root = repo_root
        self.teachers = teachers
        self.video_seconds = float(video_seconds)
        self.session = RunSession.attach(
            logger
            or RunSession.open(
                False, project="", run_name="", config=config, log_root=log_dir
            ),
            log_dir,
        )
        self.logger = self.session
        task = ACTION_MATCHING_TASK_CONTRACTS.get(str(config.get("task_id")))
        if task is None:
            raise ValueError(
                f"action matching has no contract row for task {config.get('task_id')!r}; "
                f"allowed: {sorted(ACTION_MATCHING_TASK_CONTRACTS)}"
            )
        self.task = task
        # H-E32 (the control plane's choice, 2026-09-25): on an env-side teacherbox
        # task the frozen teacher's bare-unit mean is mapped into the env's box
        # coordinates before matching. Resolved once from the task's generated
        # env-side record; None on a bare task, where targets are byte-identical.
        self.teacher_box = envside_box_coefficients(
            task.task_id, action_dim=task.action_dim, repo_root=repo_root
        )
        self.trainer = ActionMatchingTrainer(config, env.num_envs, env.device)
        set_logger_axes(self.logger, self.trainer)
        self.action_contract = resolve_action_contract(
            env, expected_dim=task.action_dim, action_term=task.action_term
        )
        live_dt = getattr(
            env, "step_dt", getattr(getattr(env, "env", None), "step_dt", None)
        )
        if live_dt is None:
            raise RuntimeError("action matching requires the live environment step_dt")
        live_dt = _finite_number(live_dt, "live environment step_dt")
        config_dt = _finite_number(
            (config.get("action_matching") or {}).get("dt", DEFAULT_DT),
            "action_matching.dt",
        )
        if abs(live_dt - task.dt) > 1e-9 or abs(config_dt - live_dt) > 1e-9:
            raise ValueError(
                f"action matching requires config dt == live step_dt == {task.dt!r} for "
                f"{task.task_id}, got {config_dt} and {live_dt}"
            )
        control_hz = int((config.get("contract") or {}).get("control_frequency_hz", 0))
        if (
            control_hz != task.control_frequency_hz
            or abs((1.0 / live_dt) - control_hz) > 1e-6
        ):
            raise ValueError(
                f"action matching requires a {task.control_frequency_hz} Hz control contract "
                f"for {task.task_id}, got {control_hz} Hz at dt {live_dt}"
            )
        self.families = tuple(teachers.families)
        configured = tuple(
            (config.get("student") or {}).get("families") or self.families
        )
        if configured != self.families:
            raise ValueError(
                f"teacher family order {self.families} differs from configured order {configured}"
            )
        self.lambda_ = _finite_number(
            (config.get("action_matching") or {}).get("lambda", DEFAULT_LAMBDA),
            "action_matching.lambda",
        )
        self.delta = _finite_number(
            (config.get("action_matching") or {}).get("delta", DEFAULT_HUBER_DELTA),
            "action_matching.delta",
        )
        self.dt = config_dt
        self.distance_name = str(
            (config.get("action_matching") or {}).get("distance", "huber")
        )
        if self.distance_name != "huber":
            raise ValueError("only Huber action distance is implemented")
        # Resolved once and passed to every projection, distance, reward and telemetry
        # site below. The trainer already checked it against the Base actor's box.
        self.support = self.trainer.support
        self.support_is_unit = self.support.is_identity
        self._verify_support_joint_order()
        # Resolved in the constructor so a malformed slice block kills the run before it
        # spends a single transition, not at the first evaluation interval.
        self.stairs_slice = stairs_slice_settings(config)
        refuse_gridless_g1_machinery(task, config, self.stairs_slice)
        self.actor_raw, self.critic_raw = env.reset()
        self.actor_obs, self.critic_obs = self.trainer.normalize_collection(
            self.actor_raw, self.critic_raw
        )
        self.episode_return = torch.zeros(env.num_envs, device=env.device)
        self.task_episode_return = torch.zeros(env.num_envs, device=env.device)
        self.episode_length = torch.zeros(env.num_envs, device=env.device)
        self.previous_labels: torch.Tensor | None = None
        self._stop_requested = False
        # AZ WP10: the mixed-family training env runs the same terrain-levels
        # curriculum term the Base lane audits (submodule curriculums.py reads
        # `env._curriculum_audit`), so the same opt-in recorder attaches here.
        # The attribute and the two hooks below exist because the seeded-resume
        # coordinator (trudi/training_start.py) detaches and reattaches the
        # audit around its administrative reset on every runner it relocates.
        self._audit_target: Any = None
        self.curriculum_audit = None
        if curriculum_audit:
            self._start_curriculum_audit()

    def _underlying_env(self) -> Any:
        """Unwrap the adapter chain down to the env the curriculum term sees."""
        underlying = self.env
        seen: set[int] = set()
        while hasattr(underlying, "env") and id(underlying) not in seen:
            seen.add(id(underlying))
            underlying = underlying.env
        return underlying

    def _start_curriculum_audit(self) -> None:
        if self.task_contract.gridless:
            raise ValueError(
                f"{self.task_contract.task_id} runs no terrain-levels curriculum, "
                "so there is nothing to audit; --curriculum-audit needs the "
                "mixed-family grid"
            )
        from src.tasks.velocity.mdp.curriculums import TerrainCurriculumAudit

        self.curriculum_audit = TerrainCurriculumAudit(
            self.log_dir / "curriculum_audit.jsonl",
            str(self.config["task_id"]),
            str(self.config.get("terrain_family", "mixed")),
        )
        self._attach_curriculum_audit()

    def _attach_curriculum_audit(self) -> None:
        if getattr(self, "curriculum_audit", None) is None:
            return
        self._audit_target = self._underlying_env()
        setattr(self._audit_target, "_curriculum_audit", self.curriculum_audit)

    def _detach_curriculum_audit(self) -> None:
        target = getattr(self, "_audit_target", None)
        audit = getattr(self, "curriculum_audit", None)
        if target is None or audit is None:
            return
        if getattr(target, "_curriculum_audit", None) is audit:
            delattr(target, "_curriculum_audit")
        self._audit_target = None

    @property
    def task_contract(self) -> Any:
        """The runner's task row, read through getattr.

        A runner built without going through ``__init__`` -- which is how several
        test stubs construct this class -- carries no ``task`` attribute and reads
        as G1, exactly the guarantee the Base lane's stub compatibility keeps
        (``trudi/runner.py`` reads ``_twist_metrics`` the same way).
        """
        task = getattr(self, "task", None)
        if task is not None:
            return task
        return ACTION_MATCHING_TASK_CONTRACTS.get(
            str((getattr(self, "config", None) or {}).get("task_id")),
            ACTION_MATCHING_TASK_CONTRACTS[mixed_task_for("g1")],
        )

    def seeded_startup(
        self, environ: Mapping[str, str] | None = None
    ) -> dict[str, Any] | None:
        """Relocate onto the resume seed and stagger clocks before the first action.

        Calls the Base trainer's coordinator unchanged (Fix A and Fix B of
        docs/stale/resume-seed-fix.md). It returns ``None`` without touching anything
        unless ``TRUDI_CURRICULUM_SEED`` is set or the run config carries
        ``initial_episode_clocks: randomized``. The coordinator zeroes the two
        accumulators it knows; the shaped lane also keeps a task-only return and the
        previous oracle labels, and both belong to the pre-relocation state.
        """
        record = maybe_seeded_startup(self, environ)
        if record is not None:
            self.task_episode_return.zero_()
            self.previous_labels = None
        return record

    def _verify_support_joint_order(self) -> None:
        """Refuse a support whose joint order differs from the live action term's.

        `CTrudiMjlabRunner._verify_action_bounds_joint_order` guards the Base arm, and
        this arm never passes through it -- the student builds its support from the
        trainer, the live order from the action manager, and until now nothing compared
        the two. A permutation is the failure with no symptom: every clamp, projection
        and per-joint denominator below would use one joint's box on another joint's
        coordinate, the teacher would still be correctly ordered, and no metric here
        would move. A scalar support carries no order and has nothing to compare.
        """
        if self.support.joint_names is None:
            return
        assert_joint_order(
            self.action_contract["joint_order"], self.support.joint_names
        )

    def request_stop(self) -> None:
        """Stop at an iteration boundary so the final checkpoint remains usable."""
        self._stop_requested = True

    def _action_rate_half_widths(self) -> tuple[float, ...] | None:
        """The tanh route's half-widths from the support the trainer resolved, or None.

        Every student env build must read the same route the training env applies, and it
        must come from ``self.support`` -- the object ``_verify_support_joint_order``
        checked against the live action term -- not from a second resolution of
        ``diffusion.action_bounds``.
        """
        if (self.config.get("rewards") or {}).get("action_rate_space", "raw") != "tanh":
            return None
        return tuple(float(value) for value in self.support.c)

    @property
    def progress(self) -> float:
        budget = int(self.config["training"]["total_transitions"])
        return min(self.trainer.global_transitions / budget, 1.0) if budget else 1.0

    def _oracle_metrics(self, labels: Any) -> dict[str, float]:
        counts = labels.family_counts(len(self.families))
        total = max(int(counts.sum()), 1)
        result = {
            "oracle/valid_fraction": labels.valid_fraction,
            "oracle/family_switches": float(
                route_switches(self.previous_labels, labels.labels)
            ),
        }
        for index, family in enumerate(self.families):
            result[f"oracle/share_{family}"] = float(counts[index]) / total
        return result

    def collect_and_update(self) -> dict[str, float]:
        steps = int(self.config["training"]["rollout_steps"])
        task_rewards: list[float] = []
        shaped_rewards: list[float] = []
        matching_rewards: list[float] = []
        valid_penalties: list[float] = []
        distances: list[float] = []
        raw_max_abs: list[float] = []
        raw_mean_abs: list[float] = []
        raw_outside: list[float] = []
        raw_outside_envs: list[float] = []
        projection_deltas: list[float] = []
        student_saturation: list[float] = []
        oracle_log: dict[str, list[float]] = {}
        environment_log: dict[str, list[float]] = {}
        teacher_seconds = env_seconds = 0.0
        finished_returns: list[float] = []
        finished_task_returns: list[float] = []
        finished_lengths: list[float] = []
        terminated_count = 0.0
        family_stats: dict[str, dict[str, list[float]]] = {
            family: {
                key: [] for key in ("distance", "penalty", "projection", "outside")
            }
            for family in self.families
        }
        teacher_action_stats = TeacherActionStats(self.families)
        for _ in range(steps):
            episode_length = self.env.episode_length_buf.clone()
            labels = self.env.terrain_labels()
            for key, value in self._oracle_metrics(labels).items():
                oracle_log.setdefault(key, []).append(value)
            self.previous_labels = labels.labels.detach().clone()
            query_start = time.perf_counter()
            with torch.no_grad():
                if self.config.get("contract", {}).get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
                    raw_teacher = self.teachers.query(
                        self.env.diagnostic_teacher_observation()[1], labels.labels
                    )
                else:
                    raw_teacher = self.teachers.deterministic_targets(
                        self.actor_raw, labels.labels
                    )
                teacher_action_stats.observe(raw_teacher, labels.labels, labels.valid)
                # Box coordinates on an env-side teacherbox task (H-E32), the same
                # inverse mapping the fit check measured; unchanged on a bare task.
                raw_teacher = teacher_box_coordinates(raw_teacher, box=self.teacher_box)
            teacher_seconds += time.perf_counter() - query_start
            with torch.no_grad():
                action, value = self.trainer.action_and_value(
                    self.actor_obs, self.critic_obs, sampler="sde"
                )
            distance = normalized_action_distance(
                action,
                raw_teacher,
                delta=self.delta,
                distance=self.distance_name,
                support=self.support,
            )
            reward_start = time.perf_counter()
            (
                next_actor_raw,
                next_critic_raw,
                task_reward,
                terminated,
                truncated,
                info,
            ) = self.env.step(action)
            env_seconds += time.perf_counter() - reward_start
            shaped = action_matching_reward(
                task_reward,
                action,
                raw_teacher,
                labels.valid,
                lambda_=self.lambda_,
                dt=self.dt,
                delta=self.delta,
                distance=self.distance_name,
                support=self.support,
            )
            matching = shaped - task_reward
            penalty = task_reward - shaped
            self.episode_return += shaped
            self.task_episode_return += task_reward
            self.episode_length += 1
            task_rewards.extend(task_reward.detach().tolist())
            shaped_rewards.extend(shaped.detach().tolist())
            matching_rewards.extend(matching.detach().tolist())
            valid_distance = distance[labels.valid]
            distances.extend(valid_distance.detach().tolist())
            valid_penalties.extend(penalty[labels.valid].detach().tolist())
            # Support-aware telemetry. "Outside" is outside the STUDENT'S box, not
            # outside [-1, 1]: at a wider box the same teacher command is reachable and
            # is no longer being clipped, and a metric that kept saying otherwise would
            # be reporting a clip that did not happen.
            lower, upper = support_limits(self.support, raw_teacher)
            outside = (raw_teacher < lower) | (raw_teacher > upper)
            raw_max_abs.append(float(raw_teacher.abs().max()))
            raw_mean_abs.append(float(raw_teacher.abs().mean()))
            raw_outside.append(float(outside.float().mean()))
            raw_outside_envs.append(float(outside.any(dim=-1).float().mean()))
            projected = project_teacher_mean(raw_teacher, support=self.support)
            projection_deltas.append(float((raw_teacher - projected).abs().mean()))
            # Saturation is distance from the box's own CENTRE, so an asymmetric box is
            # measured against its own edges rather than against zero.
            centre = 0.5 * (lower + upper)
            half_width = 0.5 * (upper - lower)
            student_saturation.append(
                float(((action - centre).abs() >= 0.99 * half_width).float().mean())
            )
            for index, family in enumerate(self.families):
                selected = (labels.labels == index) & labels.valid
                if bool(selected.any()):
                    family_stats[family]["distance"].extend(
                        distance[selected].detach().tolist()
                    )
                    family_stats[family]["penalty"].extend(
                        penalty[selected].detach().tolist()
                    )
                    family_stats[family]["projection"].extend(
                        (raw_teacher[selected] - projected[selected])
                        .abs()
                        .mean(dim=-1)
                        .detach()
                        .tolist()
                    )
                    family_stats[family]["outside"].extend(
                        outside[selected].float().mean(dim=-1).detach().tolist()
                    )
            done = terminated | truncated
            if bool(done.any()):
                ids = done.nonzero(as_tuple=False).flatten()
                finished_returns.extend(self.episode_return[ids].tolist())
                finished_task_returns.extend(self.task_episode_return[ids].tolist())
                finished_lengths.extend(self.episode_length[ids].tolist())
                terminated_count += float(terminated[ids].sum())
                self.episode_return[ids] = 0.0
                self.task_episode_return[ids] = 0.0
                self.episode_length[ids] = 0.0
            for key, log_value in _scalar_log(info).items():
                environment_log.setdefault(key, []).append(log_value)
            with torch.no_grad():
                next_actor_obs, next_critic_obs = self.trainer.normalize_collection(
                    next_actor_raw, next_critic_raw
                )
                _, bootstrap = self.trainer.action_and_value(
                    next_actor_obs, next_critic_obs, sampler="sde"
                )
            self.trainer.add_transition(
                self.actor_obs,
                self.critic_obs,
                next_actor_obs,
                next_critic_obs,
                action,
                shaped,
                terminated,
                truncated,
                value,
                bootstrap,
                episode_length,
                # S-T-TERM-LOGGING step 4: the diagnostic value heads fit the two
                # reward components. The trainer refuses the columns when the heads
                # are off and requires them when they are on.
                reward_task=task_reward
                if self.trainer.diagnostic_value_heads_enabled
                else None,
                reward_penalty=penalty
                if self.trainer.diagnostic_value_heads_enabled
                else None,
            )
            self.actor_raw, self.critic_raw = next_actor_raw, next_critic_raw
            self.actor_obs, self.critic_obs = next_actor_obs, next_critic_obs
        update_start = time.perf_counter()
        metrics = self.trainer.update()
        self._learning_seconds = time.perf_counter() - update_start
        metrics.update(teacher_action_stats.drain())
        metrics.update(live_actor_metrics(getattr(self.trainer, "actor", None)))
        # AZ WP10: retain raw per-reset aggregates for audit/readout consumers.
        # The public boundary later routes them to trudi/diag/, as in Base.
        audit = getattr(self, "curriculum_audit", None)
        if audit is not None:
            metrics.update(audit.consume_metrics())
        update_seconds = self._learning_seconds
        metrics.update(
            task_reward_mean=float(sum(task_rewards) / max(len(task_rewards), 1)),
            shaped_reward_mean=float(sum(shaped_rewards) / max(len(shaped_rewards), 1)),
            matching_reward_mean=float(
                sum(matching_rewards) / max(len(matching_rewards), 1)
            ),
            distance_mean=float(sum(distances) / max(len(distances), 1)),
            distance_p50=_percentile(distances, 0.50),
            distance_p95=_percentile(distances, 0.95),
            distance_max=max(distances, default=0.0),
            matching_penalty_mean=float(
                sum(valid_penalties) / max(len(valid_penalties), 1)
            ),
            matching_penalty_p50=_percentile(valid_penalties, 0.50),
            matching_penalty_p95=_percentile(valid_penalties, 0.95),
            matching_penalty_max=max(valid_penalties, default=0.0),
            lambda_value=self.lambda_,
            distance_delta=self.delta,
            dt=self.dt,
            teacher_raw_max_abs=max(raw_max_abs, default=0.0),
            teacher_raw_mean_abs=float(sum(raw_mean_abs) / max(len(raw_mean_abs), 1)),
            projection_delta_mean=float(
                sum(projection_deltas) / max(len(projection_deltas), 1)
            ),
            student_saturation_fraction=float(
                sum(student_saturation) / max(len(student_saturation), 1)
            ),
            teacher_query_seconds=teacher_seconds,
            teacher_query_seconds_per_step=teacher_seconds / max(steps, 1),
            teacher_queries=float(steps),
            env_step_seconds=env_seconds,
            step_seconds=env_seconds,
            update_seconds=update_seconds,
            transitions_per_second=(steps * self.env.num_envs)
            / max(teacher_seconds + env_seconds + update_seconds, 1e-9),
            peak_gpu_memory_mb=(
                torch.cuda.max_memory_allocated(self.env.device) / 2**20
                if self.env.device.type == "cuda"
                else 0.0
            ),
        )
        # Which regime this run is in, in the metrics rather than only in the config.
        # `distance_*` and the three `*_outside_support` fractions are NOT comparable
        # across supports -- widening a joint's box shrinks the same absolute error's
        # normalised contribution and makes fewer teacher commands count as clipped --
        # so a reader needs to be able to see the support beside them. At the unit box
        # the diameter is exactly 2.0.
        metrics["action_support_unit_box"] = 1.0 if self.support_is_unit else 0.0
        metrics["action_support_mean_diameter"] = (
            2.0 * sum(self.support.c) / len(self.support.c)
        )
        metrics["teacher_raw_fraction_outside_support"] = float(
            sum(raw_outside) / max(len(raw_outside), 1)
        )
        metrics["teacher_raw_fraction_coordinates_outside_support"] = metrics[
            "teacher_raw_fraction_outside_support"
        ]
        metrics["teacher_raw_fraction_envs_outside_support"] = float(
            sum(raw_outside_envs) / max(len(raw_outside_envs), 1)
        )
        if finished_returns:
            metrics.update(
                episode_return_mean=sum(finished_returns) / len(finished_returns),
                task_episode_return_mean=sum(finished_task_returns)
                / len(finished_task_returns),
                episode_length_mean=sum(finished_lengths) / len(finished_lengths),
                episodes_finished=float(len(finished_returns)),
                terminated_fraction=terminated_count / len(finished_returns),
            )
        metrics.update(
            finished_episode_metrics(self, finished_task_returns, finished_lengths)
        )
        for key, values in environment_log.items():
            metrics[f"env/{key}"] = sum(values) / len(values)
        for key, values in oracle_log.items():
            metrics[key] = sum(values) / len(values)
        for family, values in family_stats.items():
            if not values["distance"]:
                continue
            metrics[f"family/{family}/distance_mean"] = sum(values["distance"]) / len(
                values["distance"]
            )
            metrics[f"family/{family}/distance_p50"] = _percentile(
                values["distance"], 0.50
            )
            metrics[f"family/{family}/distance_p95"] = _percentile(
                values["distance"], 0.95
            )
            metrics[f"family/{family}/distance_max"] = max(values["distance"])
            metrics[f"family/{family}/penalty_mean"] = sum(values["penalty"]) / len(
                values["penalty"]
            )
            metrics[f"family/{family}/projection_delta_mean"] = sum(
                values["projection"]
            ) / len(values["projection"])
            metrics[f"family/{family}/raw_fraction_outside_support"] = sum(
                values["outside"]
            ) / len(values["outside"])
        return metrics

    def save(self, name: str | None = None) -> Path:
        path = self.log_dir / (name or f"model_{self.trainer.global_transitions}.pt")
        if path.name == "model_final.pt":
            raise ValueError(
                "save the numbered checkpoint first, then publish its final copy"
            )
        with _phase_sentinel("checkpoint_save", self.trainer.global_transitions):
            metadata = action_matching_metadata(
                self.config,
                self.repo_root,
                action_contract=self.action_contract,
                families=self.families,
            )
            environment_config = getattr(getattr(self.env, "env", None), "cfg", None)
            if environment_config is not None:
                metadata["resolved_environment_config"] = {
                    "type": f"{type(environment_config).__module__}.{type(environment_config).__qualname__}",
                    "repr": repr(environment_config),
                }
            if self.logger.run_id is not None:
                metadata["wandb_run_id"] = self.logger.run_id
            payload = self.trainer.checkpoint_payload(metadata)
            RunSession.write_checkpoint(path, payload)
            loaded = load_checkpoint(path, map_location="cpu")
            if (
                loaded.get("training_mode") != ACTION_MATCHING_MODE
                or loaded.get("objective") != ACTION_MATCHING_OBJECTIVE
            ):
                raise RuntimeError(
                    "action-matching checkpoint marker did not survive round-trip"
                )
        return path

    def load(self, path: str | Path) -> None:
        payload = load_checkpoint(path, map_location=self.env.device)
        expected_metadata = action_matching_metadata(
            self.config,
            self.repo_root,
            action_contract=self.action_contract,
            families=self.families,
        )
        saved_contract = payload.get("metadata", {}).get("shaping_contract")
        if saved_contract != expected_metadata["shaping_contract"]:
            raise ValueError(
                "checkpoint shaping contract differs from the live action-matching configuration"
            )
        self.trainer.load_checkpoint_payload(payload)
        set_logger_axes(self.logger, self.trainer)
        with torch.no_grad():
            self.actor_obs = self.trainer.actor_normalizer(self.actor_raw)
            self.critic_obs = self.trainer.critic_normalizer(self.critic_raw)

    def _attach_condition_identity(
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
        from scaldp.training_eval.training import (
            action_matching_attach_condition_identity,
        )

        return action_matching_attach_condition_identity(
            self,
            report,
            condition=condition,
            sampler=sampler,
            episodes=episodes,
            env_facts=env_facts,
            env_reasons=env_reasons,
            task_id=task_id,
        )

    @torch.no_grad()
    def evaluate(
        self,
        episodes: int,
        *,
        eval_env: Any | None = None,
        report_filename: str | None = None,
    ) -> dict[str, Any]:
        from scaldp.training_eval.training import action_matching_evaluate

        return action_matching_evaluate(
            self, episodes, eval_env=eval_env, report_filename=report_filename
        )

    def _log_evaluation_report(self, report: dict[str, Any]) -> None:
        from scaldp.training_eval.training import action_matching_log_evaluation_report

        return action_matching_log_evaluation_report(self, report)

    def monitor_current(self) -> dict[str, Any] | None:
        from scaldp.training_eval.monitor import action_matching_monitor_current

        return action_matching_monitor_current(self)

    def _monitor_current(self) -> dict[str, Any] | None:
        from scaldp.training_eval.monitor import action_matching_monitor_current_impl

        return action_matching_monitor_current_impl(self)

    def evaluate_stairs_slice(
        self, checkpoint: Path | None = None
    ) -> dict[str, Any] | None:
        from scaldp.training_eval.training import action_matching_evaluate_stairs_slice

        return action_matching_evaluate_stairs_slice(self, checkpoint)

    def _evaluate_stairs_slice(self, checkpoint: Path | None) -> dict[str, Any]:
        from scaldp.training_eval.training import (
            action_matching_evaluate_stairs_slice_impl,
        )

        return action_matching_evaluate_stairs_slice_impl(self, checkpoint)

    def record_clip(self, checkpoint: Path | None) -> Path | None:
        from scaldp.media.schedule import action_matching_record_clip

        return action_matching_record_clip(self, checkpoint)

    def _clip_status(
        self,
        output: Path,
        checkpoint: Path | None,
        *,
        status: str,
        reason: str,
        returncode: int | None = None,
        error: str | None = None,
        selected_tile: dict[str, int] | None = None,
        disturbances: dict[str, Any] | None = None,
    ) -> None:
        from scaldp.media.schedule import action_matching_clip_status

        return action_matching_clip_status(
            self,
            output,
            checkpoint,
            status=status,
            reason=reason,
            returncode=returncode,
            error=error,
            selected_tile=selected_tile,
            disturbances=disturbances,
        )

    @staticmethod
    def _terminate_clip_worker(process: subprocess.Popen[Any]) -> None:
        from scaldp.media.schedule import action_matching_terminate_clip_worker

        return action_matching_terminate_clip_worker(process)

    @staticmethod
    def _remove_clip_outputs(output: Path) -> list[str]:
        from scaldp.media.schedule import action_matching_remove_clip_outputs

        return action_matching_remove_clip_outputs(output)

    @staticmethod
    def _consume_clip_disturbances(output: Path) -> dict[str, Any] | None:
        from scaldp.media.schedule import action_matching_consume_clip_disturbances

        return action_matching_consume_clip_disturbances(output)

    def _record_media_status(self, *, written: bool, reason: str | None = None) -> None:
        from scaldp.media.schedule import action_matching_record_media_status

        return action_matching_record_media_status(self, written=written, reason=reason)

    def _record_clip(self, checkpoint: Path | None) -> Path | None:
        from scaldp.media.schedule import action_matching_record_clip_impl

        return action_matching_record_clip_impl(self, checkpoint)

    def _clip_output(self) -> Path:
        from scaldp.media.schedule import action_matching_clip_output

        return action_matching_clip_output(self)

    def _record_clip_variant(self, checkpoint: Path | None) -> Path | None:
        from scaldp.media.schedule import action_matching_record_clip_variant

        return action_matching_record_clip_variant(self, checkpoint)

    def _record_clip_from_snapshot(
        self, checkpoint: Path | None, snapshot_path: Path
    ) -> Path | None:
        from scaldp.media.schedule import action_matching_record_clip_from_snapshot

        return action_matching_record_clip_from_snapshot(
            self, checkpoint, snapshot_path
        )

    def train(self, max_iterations: int | None = None) -> Path:
        budget = int(self.config["training"]["total_transitions"])
        checkpoint_interval = int(
            self.config["training"]["checkpoint_interval_transitions"]
        )
        evaluation_interval = int(
            self.config["training"]["evaluation_interval_transitions"]
        )
        video_every = int(self.config["training"].get("video_every_n_evaluations", 1))
        next_checkpoint = (
            (self.trainer.global_transitions // checkpoint_interval) + 1
        ) * checkpoint_interval
        next_evaluation = (
            (self.trainer.global_transitions // evaluation_interval) + 1
        ) * evaluation_interval
        monitor_settings = self.config.get("monitor_current") or {}
        monitor_interval = (
            int(monitor_settings.get("interval_transitions", 0))
            if monitor_settings.get("enabled", False)
            else 0
        )
        next_monitor = (
            ((self.trainer.global_transitions // monitor_interval) + 1)
            * monitor_interval
            if monitor_interval > 0
            else None
        )
        # The slice keeps its own cadence, so turning it on or off leaves the mixed
        # evaluation's schedule exactly where it was.
        stairs_interval = (
            int(self.stairs_slice["interval_transitions"])
            if self.stairs_slice["enabled"]
            else 0
        )
        next_stairs_slice = (
            ((self.trainer.global_transitions // stairs_interval) + 1) * stairs_interval
            if stairs_interval > 0
            else None
        )
        skip_mixed_evaluation = bool(
            self.stairs_slice["enabled"] and self.stairs_slice["replaces_mixed"]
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
                    and payload.get("training_mode") == ACTION_MATCHING_MODE
                    and payload.get("objective") == ACTION_MATCHING_OBJECTIVE
                    and isinstance(metadata, dict)
                    and metadata.get("training_mode") == ACTION_MATCHING_MODE
                    and metadata.get("objective") == ACTION_MATCHING_OBJECTIVE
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
                for key in ("actor", "critic"):
                    # R9 retained: getattr only in
                    # ActionMatchingMjlabRunner.train.reusable_current_checkpoint. Use only the
                    # existing support-restart flag or saved normalizer/cache attribute roster in
                    # its named scope. Keep relocation read-only and restores unchanged. Never
                    # update normalization while checking it, broaden foreign mutation, or import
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

        while self.trainer.global_transitions < budget and (
            max_iterations is None or self.trainer.iteration < max_iterations
        ):
            if self._stop_requested:
                return save_leg_end()
            started = time.perf_counter()
            transition_start = self.trainer.global_transitions
            metrics = self.collect_and_update()
            updates_since_start = True
            checkpoint_before_evaluation: Path | None = None
            metrics.update(
                iteration=self.trainer.iteration,
                transitions=self.trainer.global_transitions,
                progress=self.progress,
                seconds=time.perf_counter() - started,
            )
            print(json.dumps(metrics, sort_keys=True), flush=True)
            step = self.trainer.global_transitions
            set_logger_axes(self.logger, self.trainer)
            RunSession.attach(self.logger, self.log_dir).emit_update(
                lambda: public_update_metrics(
                    metrics,
                    student=True,
                    learning_seconds=getattr(
                        self,
                        "_learning_seconds",
                        float(metrics.get("update_seconds", 0.0)),
                    ),
                    rollout_transitions=step - transition_start,
                ),
                prefix="",
                step=step,
            )
            if self._stop_requested:
                return save_leg_end()
            if metrics["critic_boundary_fraction"] > float(
                self.config["training"]["critic_boundary_restart_threshold"]
            ):
                if self.trainer.support_restarts >= int(
                    self.config["training"]["max_boundary_restarts"]
                ):
                    raise RuntimeError(
                        "critic support boundary threshold exceeded after the one allowed restart"
                    )
                low, high = self.config["network"]["critic_support"]
                factor = float(self.config["training"]["critic_boundary_expansion"])
                self.config["network"]["critic_support"] = [
                    float(low) * factor,
                    float(high) * factor,
                ]
                restarts = self.trainer.support_restarts + 1
                self.trainer = ActionMatchingTrainer(
                    self.config, self.env.num_envs, self.env.device
                )
                set_logger_axes(self.logger, self.trainer)
                # R9 retained: self.trainer.base.support_restarts only in
                # ActionMatchingMjlabRunner.train. Use only the existing support-restart flag or
                # saved normalizer/cache attribute roster in its named scope. Keep relocation read-
                # only and restores unchanged. Never update normalization while checking it, broaden
                # foreign mutation, or import analysis/playback.
                self.trainer.base.support_restarts = restarts
                self.actor_raw, self.critic_raw = self.env.reset()
                self.actor_obs, self.critic_obs = self.trainer.normalize_collection(
                    self.actor_raw, self.critic_raw
                )
                self.episode_return.zero_()
                self.task_episode_return.zero_()
                self.episode_length.zero_()
                self.previous_labels = None
                next_checkpoint = checkpoint_interval
                latest = None
                print(
                    "[action-matching] critic support expanded once; task restarted from transition zero",
                    flush=True,
                )
                continue
            if self._stop_requested:
                return save_leg_end()
            if self.trainer.global_transitions >= next_checkpoint:
                latest = self.save()
                checkpoint_before_evaluation = latest
                next_checkpoint += checkpoint_interval
            if self._stop_requested:
                return save_leg_end()
            if (
                self.config.get("logging", {}).get("eval", {}).get("enabled", True)
                and self.trainer.global_transitions >= next_evaluation
            ):
                report: dict[str, Any] | None = None
                if not skip_mixed_evaluation:
                    with _phase_sentinel(
                        "fixed_evaluation", self.trainer.global_transitions
                    ):
                        try:
                            report = self.evaluate(
                                int(self.config["evaluation"]["episodes"])
                            )
                        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                            # AZ WP7: the failure leaves a record, counters and a
                            # note instead of a console line only.
                            self._evaluation_status = record_failed_evaluation(
                                self.logger,
                                getattr(self, "_evaluation_status", None),
                                run_dir=self.log_dir,
                                transitions=self.trainer.global_transitions,
                                condition="own_env",
                                error=str(error),
                                wandb_run_id=getattr(self.logger, "run_id", None),
                                step=self.trainer.global_transitions,
                            )
                            print(
                                f"[action-matching] evaluation failed at {self.trainer.global_transitions}: {error}",
                                flush=True,
                            )
                            release_cached_memory()
                if report is not None:
                    self._evaluation_status = bump_evaluation_status(
                        getattr(self, "_evaluation_status", None), completed=True
                    )
                    note_evaluation_status(
                        self.logger,
                        self._evaluation_status,
                        step=self.trainer.global_transitions,
                    )
                    RunSession.attach(self.logger, self.log_dir).report(
                        "log", lambda: self._log_evaluation_report(report)
                    )
                if (
                    video_every > 0
                    and (self.trainer.global_transitions // evaluation_interval)
                    % video_every
                    == 0
                ):
                    if self.task_contract.gridless:
                        # The clip worker reads the 10x20 G1 terrain occupancy grid to
                        # pick its tile; a gridless task has no grid to read.
                        print(
                            f"[action-matching] deployment clip skipped: "
                            f"{self.task_contract.task_id} has no G1 terrain grid",
                            flush=True,
                        )
                    else:
                        try:
                            RunSession.attach(self.logger, self.log_dir).report(
                                "media",
                                lambda: self.record_clip(checkpoint_before_evaluation),
                            )
                        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                            print(
                                f"[action-matching] deployment clip failed: {error}",
                                flush=True,
                            )
                            release_cached_memory()
                next_evaluation += evaluation_interval
            if (
                next_stairs_slice is not None
                and self.trainer.global_transitions >= next_stairs_slice
            ):
                slice_report: dict[str, Any] | None = None
                try:
                    slice_report = self.evaluate_stairs_slice(
                        checkpoint_before_evaluation
                    )
                except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                    # AZ WP7: a failed slice leaves its own evidence file.
                    self._evaluation_status = record_failed_evaluation(
                        self.logger,
                        getattr(self, "_evaluation_status", None),
                        run_dir=self.log_dir,
                        transitions=self.trainer.global_transitions,
                        condition="stairs_slice",
                        error=str(error),
                        wandb_run_id=getattr(self.logger, "run_id", None),
                        slice_failed=True,
                        step=self.trainer.global_transitions,
                    )
                    print(
                        f"[action-matching] stairs slice failed at {self.trainer.global_transitions}: {error}",
                        flush=True,
                    )
                    release_cached_memory()
                if slice_report is not None:
                    self._evaluation_status = bump_evaluation_status(
                        getattr(self, "_evaluation_status", None), completed=True
                    )
                    note_evaluation_status(
                        self.logger,
                        self._evaluation_status,
                        step=self.trainer.global_transitions,
                    )
                    from scaldp.training_eval.publish import (
                        publish_evaluation_condition,
                        promote_condition_metadata,
                    )

                    publish_evaluation_condition(
                        self.logger,
                        slice_report,
                        prefix="eval/slice",
                        step=self.trainer.global_transitions,
                    )
                    promote_condition_metadata(
                        getattr(self.logger, "note", None), "slice", slice_report
                    )
                while next_stairs_slice <= self.trainer.global_transitions:
                    next_stairs_slice += stairs_interval
            if (
                next_monitor is not None
                and self.trainer.global_transitions >= next_monitor
            ):
                try:
                    self.monitor_current()
                except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                    print(
                        f"[action-matching] monitor failed at {self.trainer.global_transitions}: {error}",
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

    def close(self) -> None:
        """Flush and close opt-in audit output; the environment is closed by the script."""
        audit = getattr(self, "curriculum_audit", None)
        if audit is not None:
            audit.close()
        return None


__all__ = [
    "ActionMatchingMjlabRunner",
    "refuse_gridless_g1_machinery",
    "stairs_slice_settings",
]
