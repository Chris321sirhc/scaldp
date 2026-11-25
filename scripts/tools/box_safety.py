#!/usr/bin/env python
"""Bounded safety diagnostic for a Base TruDi action box.

The diagnostic deliberately instruments the live objects rather than changing ``trudi``
or mjlab.  Reward functions are wrapped once, before ``RewardManager.compute`` applies
its ``nan_to_num`` call.  State is sampled from the reward manager immediately after
physics and before mjlab resets terminated environments.  The command performs exactly
``max_iterations`` 128-step collection rollouts and never enters the runner's evaluation
or checkpoint scheduling path.

Usage (inside ``unitree-rl-mjlab:latest``)::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
      python -B scripts/check_trudi_box_safety.py --config CONFIG --output OUTPUT \
      --device cuda:0

``OUTPUT`` is a directory containing ``safety.json`` and ``safety.md``.  This tool is a
diagnostic, not a proof of rare-event safety; its provisional gate is intentionally
fail-closed.

Scope: box_safety CLI admission and execution; delegates learning, environment and records to their existing owners.
Non-goals: No algorithm, logging payload or evaluation changes.
Shapes: Original argparse namespace and family configuration.
Dtype/device: Original defaults and explicit device overrides.
RNG: Preserve construction, seeding and execution order.
Gradients: CLI owns no training math.
State identity: Existing profile, checkpoint and run identities.
Configuration: Original arguments, defaults and cwd-relative path resolution.
"""
from __future__ import annotations

__all__ = ['SafetyFailure', 'resolve_seed', 'nominal_range_violation', 'past_stop_fractions', 'evaluate_gate', 'SafetyCapture', 'instrument_runner', 'close_resources', 'run', 'exit_status', 'parser']

import argparse
import copy
import json
import math
import os
import random
import sys
from contextlib import contextmanager
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
JOINT_COUNT = 29
CANONICAL_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
ROLLOUT_STEPS = 128
DEFAULT_NUM_ENVS = 1024
DEFAULT_MAX_ITERATIONS = 4
VELOCITY_LIMIT = 60.0
POSITION_VIOLATION_LIMIT = 0.25
CRITIC_BOUNDARY_LIMIT = 0.01
RANDOM_CLOCK_ENV_NAMES = (
    "TRUDI_RANDOM_CLOCK",
    "TRUDI_RANDOMIZE_CLOCK",
    "TRUDI_RANDOMIZED_CLOCK",
    "RANDOMIZE_EPISODE_CLOCKS",
)
RANDOM_CLOCK_CONFIG_KEYS = {
    "random_clock",
    "randomize_clock",
    "randomized_clock",
    "randomize_episode_clocks",
    "randomized_episode_clocks",
}


class SafetyFailure(RuntimeError):
    """An observed failure that should stop the diagnostic without masking its report."""


def _finite_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all().item())


def _finite_values(value: Any) -> bool:
    """Check tensors and numeric leaves while ignoring metadata strings and callables."""
    if isinstance(value, torch.Tensor):
        return _finite_tensor(value)
    if isinstance(value, dict):
        return all(_finite_values(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite_values(item) for item in value)
    if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return True


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _exact_nonnegative_int(value: Any, expected: int | None = None) -> bool:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return False
    return result >= 0 and (expected is None or value == result == expected)


def resolve_seed(config_seed: int, explicit_seed: int | None) -> int:
    """Use the config seed unless the caller explicitly overrides it."""
    return int(config_seed if explicit_seed is None else explicit_seed)


def nominal_range_violation(
    positions: torch.Tensor,
    lower: torch.Tensor | list[float] | tuple[float, ...],
    upper: torch.Tensor | list[float] | tuple[float, ...],
) -> torch.Tensor:
    """Return non-negative MJCF-range penetration for each position sample."""
    low = torch.as_tensor(lower, dtype=positions.dtype, device=positions.device)
    high = torch.as_tensor(upper, dtype=positions.dtype, device=positions.device)
    return torch.maximum(low - positions, positions - high).clamp_min(0.0)


def past_stop_fractions(
    actions: torch.Tensor,
    lower: torch.Tensor | list[float] | tuple[float, ...],
    upper: torch.Tensor | list[float] | tuple[float, ...],
) -> list[float]:
    """Fraction of actual actor actions outside each nominal action-unit range."""
    if actions.ndim != 2:
        raise ValueError("actions must have shape (samples, joints)")
    low = torch.as_tensor(lower, dtype=actions.dtype, device=actions.device)
    high = torch.as_tensor(upper, dtype=actions.dtype, device=actions.device)
    if actions.shape[1] != len(low) or len(low) != len(high):
        raise ValueError("action and nominal ranges disagree")
    outside = (actions < low) | (actions > high)
    return [float(item) for item in outside.float().mean(dim=0).cpu()]


def evaluate_gate(
    evidence: dict[str, Any], *, position_gating: bool = True, velocity_gating: bool = True
) -> dict[str, Any]:
    """Apply the provisional fail-closed acceptance gate to a report-like mapping.

    ``position_gating=False`` is the ``report`` mode: position evidence must still be
    present and finite, but nominal-range overshoot is reported, not gated (Chris,
    2026-09-15, docs/stale/hiproll-box.md).

    ``velocity_gating=False`` is ``--velocity-gate report``: velocity evidence must still
    be present and finite, but a joint speed above the limit is reported, not gated. The
    reward already penalises joint speed, so it is not a reason to stop (Chris,
    2026-09-21; array 7086140 aborted all five critic-range cells on this gate).
    """
    failures: list[str] = []
    required = (
        "joint_metrics", "reward_terms", "reward_totals", "worst_env_reward",
        "action_fractions", "critic", "integrity",
    )
    if not evidence or any(key not in evidence for key in required):
        failures.append("missing required evidence")
    joints = evidence.get("joint_metrics")
    if not isinstance(joints, dict) or tuple(joints) != CANONICAL_JOINT_NAMES:
        failures.append(f"joint evidence is missing or does not cover all {JOINT_COUNT} joints")
    else:
        for name, metric in joints.items():
            required_joint_fields = (
                "position_min_rad", "position_max_rad", "max_abs_velocity_rad_s",
                "max_nominal_mjcf_violation_rad", "nominal_action_range",
            )
            if not isinstance(metric, dict) or any(
                field not in metric or metric[field] is None or not _finite_number(metric[field])
                for field in required_joint_fields[:4]
            ) or not isinstance(metric.get("nominal_action_range"), (list, tuple)) or len(metric.get("nominal_action_range", ())) != 2 or any(
                not _finite_number(item) for item in metric.get("nominal_action_range", ())
            ):
                failures.append(f"joint evidence missing for {name}")
    terms = evidence.get("reward_terms")
    if not isinstance(terms, dict) or not terms:
        failures.append("reward-term evidence is missing or empty")
    elif any(
        not isinstance(value, dict) or not _exact_nonnegative_int(
            value.get("calls", -1), evidence.get("integrity", {}).get("physical_steps")
        )
        or any(
            key not in value or (value[key] is not None and not _finite_number(value[key]))
            for key in ("raw_min", "raw_max", "weighted_rate_min", "weighted_rate_max", "returned_dt_scaled_min", "returned_dt_scaled_max")
        )
        for value in terms.values()
    ):
        failures.append("reward-term evidence does not have exactly one call per physical step")
    expected_terms = evidence.get("expected_reward_terms")
    if not isinstance(expected_terms, (list, tuple)) or tuple(terms or ()) != tuple(expected_terms):
        failures.append("observed reward terms do not match expected active terms")
    totals = evidence.get("reward_totals")
    if not isinstance(totals, dict) or any(
        totals.get(key) is None or not _finite_number(totals[key])
        for key in ("weighted_rate_sum_min", "weighted_rate_sum_max", "returned_dt_scaled_sum_min", "returned_dt_scaled_sum_max")
    ):
        failures.append("reward total evidence is missing or non-finite")
    worst = evidence.get("worst_env_reward")
    if not isinstance(worst, dict) or not _finite_number(worst.get("reward")):
        failures.append("worst environment reward evidence is missing or non-finite")
    elif isinstance(totals, dict) and _finite_number(totals.get("returned_dt_scaled_sum_min")) and float(
        totals["returned_dt_scaled_sum_min"]
    ) != float(worst["reward"]):
        failures.append("returned reward minimum does not match worst environment reward")
    actions = evidence.get("action_fractions")
    if not isinstance(actions, dict) or len(actions) != JOINT_COUNT:
        failures.append("action-fraction evidence is missing or incomplete")
    elif tuple(actions) != CANONICAL_JOINT_NAMES or any(value is None or not _finite_number(value) for value in actions.values()):
        failures.append("action-fraction evidence contains missing or non-finite values")
    critic = evidence.get("critic")
    boundary = critic.get("boundary_fraction_max") if isinstance(critic, dict) else None
    if boundary is None or not _finite_number(boundary):
        failures.append("critic boundary fraction is missing or non-finite")
    elif float(boundary) > CRITIC_BOUNDARY_LIMIT:
        failures.append(f"critic boundary fraction {float(boundary):.6g} > {CRITIC_BOUNDARY_LIMIT}")
    restarts = evidence.get("support_restarts")
    if restarts is None:
        failures.append("support-restart evidence is missing")
    elif not _exact_nonnegative_int(restarts) or int(restarts) != 0:
        failures.append(f"critic support restarts={restarts!r}")
    if not isinstance(critic, dict) or any(
        critic.get(key) is None or not _finite_number(critic[key])
        for key in ("return_target_min", "return_target_max")
    ):
        failures.append("critic return-target range is missing or non-finite")
    if evidence.get("raw_nonfinite", False):
        failures.append("raw reward term was non-finite")
    if evidence.get("state_nonfinite", False):
        failures.append("joint state was non-finite")
    if evidence.get("action_nonfinite", False):
        failures.append("action or environment return was non-finite")
    for key in ("weighted_nonfinite", "returned_nonfinite"):
        if evidence.get(key, False):
            failures.append(f"{key.replace('_', ' ')}")
    max_violation = evidence.get("max_position_violation")
    if max_violation is None or not _finite_number(max_violation):
        failures.append("position-violation evidence is missing or non-finite")
    elif position_gating and float(max_violation) > POSITION_VIOLATION_LIMIT:
        failures.append(
            f"nominal MJCF range violation {float(max_violation):.6g} rad > "
            f"{POSITION_VIOLATION_LIMIT} rad"
        )
    max_velocity = evidence.get("max_abs_velocity")
    if max_velocity is None or not _finite_number(max_velocity):
        failures.append("velocity evidence is missing or non-finite")
    elif velocity_gating and float(max_velocity) > VELOCITY_LIMIT:
        failures.append(f"joint velocity {float(max_velocity):.6g} rad/s > {VELOCITY_LIMIT} rad/s")
    integrity = evidence.get("integrity")
    if not isinstance(integrity, dict):
        failures.append("capture integrity evidence is missing")
    else:
        pairs = (
            ("physical_steps", "expected_physical_steps"),
            ("state_samples", "expected_state_samples"),
            ("completed_rollouts", "expected_rollouts"),
            ("completed_updates", "expected_updates"),
            ("first_rollout_action_batches", "expected_first_rollout_action_batches"),
        )
        if any(integrity.get(actual) != integrity.get(expected) for actual, expected in pairs):
            failures.append("capture integrity counts do not match the requested contract")
        if integrity.get("capture_failures"):
            failures.append("capture instrumentation reported a failure")
    thresholds = {
        "critic_boundary_fraction_max": CRITIC_BOUNDARY_LIMIT,
        "nominal_position_violation_rad_max": POSITION_VIOLATION_LIMIT,
        "joint_velocity_rad_s_max": VELOCITY_LIMIT,
        "support_restarts_max": 0,
    }
    if not position_gating:
        del thresholds["nominal_position_violation_rad_max"]
    if not velocity_gating:
        del thresholds["joint_velocity_rad_s_max"]
    return {
        "passed": not failures,
        "failures": failures,
        "thresholds": thresholds,
    }


def _safe_min(values: torch.Tensor) -> float | None:
    finite = values[torch.isfinite(values)]
    return float(finite.min().item()) if finite.numel() else None


def _safe_max(values: torch.Tensor) -> float | None:
    finite = values[torch.isfinite(values)]
    return float(finite.max().item()) if finite.numel() else None


class SafetyCapture:
    """CPU-testable accumulator used by the live instrumentation."""

    def __init__(
        self,
        joint_names: tuple[str, ...] | list[str],
        nominal_action_ranges: tuple[tuple[float, float], ...],
        nominal_position_ranges: tuple[tuple[float, float], ...],
        *,
        num_envs: int,
        rollout_steps: int = ROLLOUT_STEPS,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        requested_device: str = "unknown",
        position_gate: str = "abort",
        velocity_gate: str = "abort",
        resolved_seed: int | None = None,
    ) -> None:
        self.joint_names = tuple(joint_names)
        self.nominal_action_ranges = tuple(nominal_action_ranges)
        self.nominal_position_ranges = tuple(nominal_position_ranges)
        if self.joint_names != CANONICAL_JOINT_NAMES:
            raise ValueError("safety check requires the canonical 29-joint G1 order")
        if len(self.nominal_action_ranges) != JOINT_COUNT or len(self.nominal_position_ranges) != JOINT_COUNT:
            raise ValueError("nominal ranges must cover all 29 joints")
        self.num_envs = int(num_envs)
        self.rollout_steps = int(rollout_steps)
        self.max_iterations = int(max_iterations)
        self.requested_device = str(requested_device)
        if position_gate not in {"abort", "record", "report"}:
            raise ValueError("position_gate must be 'abort', 'record' or 'report'")
        self.position_gate = position_gate
        if velocity_gate not in {"abort", "report"}:
            raise ValueError("velocity_gate must be 'abort' or 'report'")
        self.velocity_gate = velocity_gate
        self.resolved_seed = None if resolved_seed is None else int(resolved_seed)
        self.actual_env_device: str | None = None
        self.actual_trainer_device: str | None = None
        self.acceptance_mode = False
        self.step_count = 0
        self.rollout_index = -1
        self.actual_actions: list[torch.Tensor] = []
        self.boundary_count = 0
        self.transition_count = 0
        self.reward_terms: dict[str, dict[str, Any]] = {}
        self.expected_reward_terms: tuple[str, ...] = ()
        self._current_terms: dict[str, torch.Tensor] = {}
        self._current_weighted_rates: dict[str, torch.Tensor] = {}
        self._current_dt = 1.0
        self._scale_by_dt = True
        self.joint_min = torch.full((JOINT_COUNT,), float("inf"))
        self.joint_max = torch.full((JOINT_COUNT,), float("-inf"))
        self.max_abs_velocity = torch.zeros(JOINT_COUNT)
        self.max_position_violation = torch.zeros(JOINT_COUNT)
        self.position_samples = 0
        self.state_samples = 0
        self.state_nonfinite = False
        self.action_nonfinite = False
        self.raw_nonfinite = False
        self.return_nonfinite = False
        self.weighted_nonfinite = False
        self.returned_nonfinite = False
        self.failures: list[str] = []
        self.critic_boundaries: list[float] = []
        self.return_target_mins: list[float] = []
        self.return_target_maxs: list[float] = []
        self.support_restarts = 0
        self.worst_env_reward: dict[str, Any] | None = None
        self.worst_step_breakdown: dict[str, Any] | None = None
        self.reward_rate_sums: list[torch.Tensor] = []
        self.reward_return_sums: list[torch.Tensor] = []
        self.completed_rollouts = 0
        self.completed_updates = 0
        self.actor_action_batches_by_rollout: list[int] = []
        self._rollout_action_batches = 0
        self._rollout_events: list[tuple[Any, Any]] = []
        self._rollout_sample_events = 0
        self._last_action_step_events = 0

    def configure_reward_terms(self, names: list[str] | tuple[str, ...]) -> None:
        self.expected_reward_terms = tuple(names)

    def configure_devices(self, env: Any, trainer: Any) -> None:
        self.actual_env_device = str(getattr(env, "device", "unknown"))
        self.actual_trainer_device = str(getattr(trainer, "device", "unknown"))
        self.acceptance_mode = (
            self.requested_device.startswith("cuda")
            and self.actual_env_device.startswith("cuda")
            and self.actual_trainer_device.startswith("cuda")
            and self.num_envs == DEFAULT_NUM_ENVS
            and self.max_iterations == DEFAULT_MAX_ITERATIONS
            and self.rollout_steps == ROLLOUT_STEPS
        )

    def begin_rollout(self, index: int) -> None:
        self.rollout_index = int(index)
        self._rollout_events = []
        self._rollout_sample_events = 0
        self._rollout_action_batches = 0
        self._last_action_step_events = 0

    def end_rollout(self) -> None:
        if self.rollout_index >= 0:
            self.actor_action_batches_by_rollout.append(self._rollout_action_batches)
        self.rollout_index = -1

    def complete_rollout(self) -> None:
        self.completed_rollouts += 1
        self.completed_updates += 1

    def begin_reward_compute(self, dt: float, scale_by_dt: bool) -> None:
        self._current_dt = float(dt)
        self._scale_by_dt = bool(scale_by_dt)
        self._current_terms = {}
        self._current_weighted_rates = {}

    def observe_reward_term(self, name: str, raw: Any, weight: float) -> Any:
        if not isinstance(raw, torch.Tensor):
            self.raw_nonfinite = True
            self.failures.append(f"reward term {name} did not return a tensor")
            return raw
        raw = raw.detach()
        if raw.ndim != 1 or raw.shape[0] != self.num_envs:
            self.raw_nonfinite = True
            self.failures.append(f"reward term {name} has shape {tuple(raw.shape)}")
            return raw
        finite = torch.isfinite(raw)
        if not bool(finite.all()):
            self.raw_nonfinite = True
            self.failures.append(f"reward term {name} returned non-finite raw output")
        weighted = raw.float() * float(weight)
        returned = weighted * self._current_dt if self._scale_by_dt else weighted
        if not _finite_tensor(weighted):
            self.weighted_nonfinite = True
            self.failures.append(f"weighted reward term {name} became non-finite")
        if not _finite_tensor(returned):
            self.returned_nonfinite = True
            self.failures.append(f"dt-scaled reward term {name} became non-finite")
        record = self.reward_terms.setdefault(
            name,
            {
                "calls": 0,
                "raw_nonfinite_count": 0,
                "raw_min": None,
                "raw_max": None,
                "weighted_rate_min": None,
                "weighted_rate_max": None,
                "returned_dt_scaled_min": None,
                "returned_dt_scaled_max": None,
                "weight": float(weight),
                "units": {
                    "raw": "term-defined value",
                    "weighted_rate": "reward units before dt scaling per environment step",
                    "returned_dt_scaled": "environment reward units per step after dt scaling",
                },
            },
        )
        record["calls"] += 1
        record["raw_nonfinite_count"] += int((~finite).sum().item())
        for key, values, reducer in (
            ("raw_min", raw.float(), min),
            ("raw_max", raw.float(), max),
            ("weighted_rate_min", weighted, min),
            ("weighted_rate_max", weighted, max),
            ("returned_dt_scaled_min", returned, min),
            ("returned_dt_scaled_max", returned, max),
        ):
            value = _safe_min(values) if key.endswith("_min") else _safe_max(values)
            if value is not None:
                record[key] = value if record[key] is None else reducer(record[key], value)
        self._current_terms[name] = raw.float().clone()
        self._current_weighted_rates[name] = weighted.clone()
        return raw

    def observe_actor_sample(self, action: Any, sampler: Any) -> None:
        """Queue an actor sample for direct correspondence with the next env step."""
        if self.rollout_index < 0:
            return
        # The learner update samples batched actions after the final environment step.
        # It is outside the first rollout correspondence window and may not have the
        # environment batch shape.
        if self._rollout_action_batches >= self.rollout_steps:
            return
        if not isinstance(action, torch.Tensor) or action.shape != (self.num_envs, JOINT_COUNT):
            self.failures.append("actor sample has the wrong shape")
        elif not _finite_tensor(action):
            self.action_nonfinite = True
            self.failures.append("actor sample is non-finite")
        self._rollout_sample_events += 1
        self._rollout_events.append((action.detach().float().cpu() if isinstance(action, torch.Tensor) else action, sampler))

    def observe_action(self, action: Any) -> None:
        if not isinstance(action, torch.Tensor) or not _finite_tensor(action):
            self.action_nonfinite = True
            self.failures.append("non-finite action passed to env.step")
            return
        if self.rollout_index == 0:
            self.actual_actions.append(action.detach().float().cpu())
        if self.rollout_index >= 0:
            self._rollout_action_batches += 1
            if action.shape != (self.num_envs, JOINT_COUNT):
                self.failures.append(f"environment action has shape {tuple(action.shape)}, expected {(self.num_envs, JOINT_COUNT)}")
            expected_events = 1 if self._rollout_action_batches == 1 else 2
            if len(self._rollout_events) != expected_events:
                self.failures.append(
                    f"actor/env correspondence saw {len(self._rollout_events)} samples before "
                    f"step {self._rollout_action_batches}, expected {expected_events}"
                )
            if not self._rollout_events:
                return
            actor_action, sampler = self._rollout_events[-1]
            if sampler != "sde":
                self.failures.append(f"environment action used sampler {sampler!r}, expected 'sde'")
            if not isinstance(actor_action, torch.Tensor) or actor_action.shape != action.shape:
                self.failures.append("actor sample/action shape mismatch")
            elif not torch.equal(actor_action, action.detach().float().cpu()):
                self.failures.append("actor sample does not match environment action")
            self._rollout_events = []

    def observe_state(self, positions: Any, velocities: Any, mask: Any = None) -> None:
        if not isinstance(positions, torch.Tensor) or not isinstance(velocities, torch.Tensor):
            self.state_nonfinite = True
            self.failures.append("joint state is not tensor-valued")
            return
        positions = positions.detach().float()
        velocities = velocities.detach().float()
        if positions.ndim != 2 or velocities.shape != positions.shape or positions.shape != (self.num_envs, JOINT_COUNT):
            self.state_nonfinite = True
            self.failures.append("joint state shape does not cover all 29 joints")
            return
        if mask is not None:
            # Masks are retained only for non-authoritative diagnostic callers.  The
            # acceptance path captures the complete pre-reset population in compute().
            mask = torch.as_tensor(mask, dtype=torch.bool, device=positions.device)
            positions, velocities = positions[mask], velocities[mask]
        if positions.numel() == 0:
            return
        finite = torch.isfinite(positions).all() and torch.isfinite(velocities).all()
        if not bool(finite):
            self.state_nonfinite = True
            self.failures.append("joint position or velocity is non-finite")
        low = torch.tensor([item[0] for item in self.nominal_position_ranges], device=positions.device)
        high = torch.tensor([item[1] for item in self.nominal_position_ranges], device=positions.device)
        violation = nominal_range_violation(positions, low, high)
        self.joint_min = torch.minimum(self.joint_min, torch.nan_to_num(positions.cpu(), nan=0.0, posinf=0.0, neginf=0.0).min(dim=0).values)
        self.joint_max = torch.maximum(self.joint_max, torch.nan_to_num(positions.cpu(), nan=0.0, posinf=0.0, neginf=0.0).max(dim=0).values)
        self.max_abs_velocity = torch.maximum(self.max_abs_velocity, torch.nan_to_num(velocities.abs().cpu(), nan=0.0, posinf=0.0, neginf=0.0).max(dim=0).values)
        self.max_position_violation = torch.maximum(self.max_position_violation, torch.nan_to_num(violation.cpu(), nan=0.0, posinf=0.0, neginf=0.0).max(dim=0).values)
        self.position_samples += int(positions.shape[0])
        self.state_samples += int(positions.shape[0])

    def finish_step(self, reward: Any, done: Any) -> None:
        self.step_count += 1
        if isinstance(done, torch.Tensor):
            self.boundary_count += int(done.detach().bool().sum().item())
            self.transition_count += int(done.numel())
        if not isinstance(reward, torch.Tensor) or not _finite_tensor(reward):
            self.return_nonfinite = True
            self.failures.append("environment returned a non-finite reward")
        elif reward.numel():
            reward_cpu = reward.detach().float().cpu().reshape(-1)
            if self._current_weighted_rates:
                rate_sum = torch.stack(tuple(self._current_weighted_rates.values()), dim=0).sum(dim=0)
                if not _finite_tensor(rate_sum):
                    self.weighted_nonfinite = True
                    self.failures.append("weighted reward sum became non-finite")
                self.reward_rate_sums.append(rate_sum.detach().cpu())
                self.reward_return_sums.append(reward.detach().float().cpu().reshape(-1).clone())
            index = int(torch.argmin(reward_cpu).item())
            candidate = float(reward_cpu[index].item())
            if self.worst_env_reward is None or candidate < float(self.worst_env_reward["reward"]):
                self.worst_env_reward = {"reward": candidate, "step": self.step_count, "env": index}
                self.worst_step_breakdown = {
                    name: {
                        "raw": _json_float(values[index]),
                        "weighted_rate": _json_float(self._current_weighted_rates[name][index]),
                    }
                    for name, values in self._current_terms.items()
                    if index < values.numel()
                }

    def observe_metrics(self, metrics: dict[str, Any], trainer: Any) -> None:
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and not _finite_number(value):
                self.failures.append(f"metric {key} was non-finite")
        boundary = metrics.get("critic_boundary_fraction")
        low = metrics.get("return_target_min")
        high = metrics.get("return_target_max")
        if boundary is None or low is None or high is None:
            self.failures.append("critic boundary/return-target metrics are missing")
        elif not all(_finite_number(value) for value in (boundary, low, high)):
            self.failures.append("critic boundary/return-target metric was non-finite")
        else:
            self.critic_boundaries.append(float(boundary))
            self.return_target_mins.append(float(low))
            self.return_target_maxs.append(float(high))
        try:
            self.support_restarts = max(self.support_restarts, int(trainer.support_restarts))
        except (AttributeError, TypeError, ValueError):
            self.failures.append("support-restart metric is unavailable")

    def report(self, *, config: str, status: str, error: str | None = None) -> dict[str, Any]:
        # Prefer the actor hook: this is the requested SDE measurement.  The env.step
        # copy remains as a useful cross-check when both are available.
        action_source = self.actual_actions
        action_tensor = torch.cat(action_source, dim=0) if action_source else torch.empty((0, JOINT_COUNT))
        action_low = tuple(item[0] for item in self.nominal_action_ranges)
        action_high = tuple(item[1] for item in self.nominal_action_ranges)
        fractions = past_stop_fractions(action_tensor, action_low, action_high) if action_tensor.numel() else [None] * JOINT_COUNT
        action_fraction_map = dict(zip(self.joint_names, fractions, strict=True))
        joint_metrics = {
            name: {
                "position_min_rad": _json_float(self.joint_min[index]),
                "position_max_rad": _json_float(self.joint_max[index]),
                "max_abs_velocity_rad_s": _json_float(self.max_abs_velocity[index]),
                "max_nominal_mjcf_violation_rad": _json_float(self.max_position_violation[index]),
                "nominal_action_range": list(self.nominal_action_ranges[index]),
            }
            for index, name in enumerate(self.joint_names)
        }
        raw_nonfinite = self.raw_nonfinite or self.return_nonfinite
        integrity = {
            "physical_steps": self.step_count,
            "expected_physical_steps": self.rollout_steps * self.max_iterations,
            "state_samples": self.state_samples,
            "expected_state_samples": self.num_envs * self.rollout_steps * self.max_iterations,
            "completed_rollouts": self.completed_rollouts,
            "expected_rollouts": self.max_iterations,
            "completed_updates": self.completed_updates,
            "expected_updates": self.max_iterations,
            "first_rollout_action_batches": self.actor_action_batches_by_rollout[0] if self.actor_action_batches_by_rollout else 0,
            "expected_first_rollout_action_batches": self.rollout_steps,
            "capture_failures": list(dict.fromkeys(self.failures)),
        }
        evidence = {
            "joint_metrics": joint_metrics,
            "reward_terms": self.reward_terms,
            "expected_reward_terms": list(self.expected_reward_terms),
            "reward_totals": {
                "weighted_rate_sum_min": _safe_min(torch.cat(self.reward_rate_sums)) if self.reward_rate_sums else None,
                "weighted_rate_sum_max": _safe_max(torch.cat(self.reward_rate_sums)) if self.reward_rate_sums else None,
                "returned_dt_scaled_sum_min": _safe_min(torch.cat(self.reward_return_sums)) if self.reward_return_sums else None,
                "returned_dt_scaled_sum_max": _safe_max(torch.cat(self.reward_return_sums)) if self.reward_return_sums else None,
                "units": {
                    "weighted_rate_sum": "sum of raw terms multiplied by manager weights, before dt scaling",
                    "returned_dt_scaled_sum": "environment reward returned by step, after manager dt scaling and sanitisation",
                },
            },
            "worst_env_reward": self.worst_env_reward,
            "action_fractions": action_fraction_map,
            "critic": {
                "boundary_fraction_max": max(self.critic_boundaries) if self.critic_boundaries else None,
                "return_target_min": min(self.return_target_mins) if self.return_target_mins else None,
                "return_target_max": max(self.return_target_maxs) if self.return_target_maxs else None,
            },
            "support_restarts": self.support_restarts,
            "support_restart_policy": "automatic restarts disabled by diagnostic execution path; boundary gate checked",
            "raw_nonfinite": raw_nonfinite,
            "state_nonfinite": self.state_nonfinite,
            "action_nonfinite": self.action_nonfinite,
            "weighted_nonfinite": self.weighted_nonfinite,
            "returned_nonfinite": self.returned_nonfinite,
            "max_position_violation": float(self.max_position_violation.max().item()) if self.position_samples else None,
            "max_abs_velocity": float(self.max_abs_velocity.max().item()) if self.position_samples else None,
            "integrity": integrity,
        }
        gate = evaluate_gate(
            evidence,
            position_gating=self.position_gate != "report",
            velocity_gating=self.velocity_gate != "report",
        )
        position_gate_passed = bool(
            self.position_samples
            and float(self.max_position_violation.max().item()) <= POSITION_VIOLATION_LIMIT
        )
        if self.completed_rollouts != self.max_iterations or self.completed_updates != self.max_iterations:
            gate["passed"] = False
            gate["failures"].append(
                f"completed rollouts/updates {self.completed_rollouts}/{self.completed_updates}, "
                f"expected {self.max_iterations}/{self.max_iterations}"
            )
        if self.actor_action_batches_by_rollout[:1] != [self.rollout_steps]:
            gate["passed"] = False
            gate["failures"].append("first rollout actor/action batch count is incomplete")
        if self.step_count != self.rollout_steps * self.max_iterations:
            gate["passed"] = False
            gate["failures"].append(
                f"incomplete rollouts: captured {self.step_count} steps, expected "
                f"{self.rollout_steps * self.max_iterations}"
            )
        if tuple(self.reward_terms) != self.expected_reward_terms:
            gate["passed"] = False
            gate["failures"].append("observed reward terms do not match active nonzero reward terms")
        if self.failures:
            gate["passed"] = False
            gate["failures"].append("capture failures were observed")
        if status != "completed" or error is not None:
            gate["passed"] = False
            gate["failures"].append("execution did not complete cleanly")
        return {
            "schema_version": "trudi-box-safety/v1",
            "status": status,
            "config": config,
            "resolved_seed": self.resolved_seed,
            "device": {
                "requested": self.requested_device,
                "actual_env": self.actual_env_device,
                "actual_trainer": self.actual_trainer_device,
                "acceptance_mode": self.acceptance_mode,
            },
            "position_gate": (
                {
                    "mode": self.position_gate,
                    "gating": False,
                    "verdict": "NOT GATING",
                    "max_nominal_mjcf_violation_rad": (
                        float(self.max_position_violation.max().item()) if self.position_samples else None
                    ),
                }
                if self.position_gate == "report"
                else {
                    "mode": self.position_gate,
                    "threshold_rad": POSITION_VIOLATION_LIMIT,
                    "verdict": "PASS" if position_gate_passed else "FAIL",
                    "passed": position_gate_passed,
                }
            ),
            "velocity_gate": {
                "mode": self.velocity_gate,
                "gating": self.velocity_gate == "abort",
                "threshold_rad_s": VELOCITY_LIMIT,
                "max_abs_velocity_rad_s": (
                    float(self.max_abs_velocity.max().item()) if self.position_samples else None
                ),
            },
            "rollout": {
                "num_envs": self.num_envs,
                "rollout_steps": self.rollout_steps,
                "max_iterations": self.max_iterations,
                "steps_captured": self.step_count,
                "transitions_captured": self.step_count * self.num_envs,
                "episode_boundary_fraction": self.boundary_count / max(self.transition_count, 1),
                "actor_action_hook_matches_first_rollout": self.actor_action_batches_by_rollout[0] if self.actor_action_batches_by_rollout else 0,
                "actor_sample_correspondence_checked": True,
                "actual_action_batches_first_rollout": len(self.actual_actions),
                "actual_action_samples_first_rollout": int(action_tensor.shape[0]),
                "action_source": "env.step actions; actor.sample correspondence checked",
            },
            "units": {
                "position": "rad, physical joint position",
                "velocity": "rad/s, physical joint velocity",
                "nominal_action_range": "dimensionless MJCF q-range converted to raw action units",
                "action_fraction": "fraction of actual untrained SDE environment commands outside nominal range",
                "critic_boundary_fraction": "fraction of critic return targets at configured support edges",
            },
            "joints": list(self.joint_names),
            "joint_metrics": joint_metrics,
            "action_fractions": action_fraction_map,
            "reward_terms": self.reward_terms,
            "expected_reward_terms": list(self.expected_reward_terms),
            "reward_totals": evidence["reward_totals"],
            "worst_env_reward": self.worst_env_reward,
            "worst_step_breakdown": self.worst_step_breakdown,
            "critic": evidence["critic"],
            "support_restarts": self.support_restarts,
            "support_restart_policy": "automatic restarts disabled by diagnostic execution path; boundary gate checked",
            "integrity": integrity,
            "max_position_violation": evidence["max_position_violation"],
            "max_abs_velocity": evidence["max_abs_velocity"],
            "raw_nonfinite": self.raw_nonfinite,
            "state_nonfinite": self.state_nonfinite,
            "action_nonfinite": self.action_nonfinite or self.return_nonfinite,
            "weighted_nonfinite": self.weighted_nonfinite,
            "returned_nonfinite": self.returned_nonfinite,
            "failures_observed": list(dict.fromkeys(self.failures)),
            "gate": gate,
            "error": error,
        }


def _json_float(value: Any) -> float | None:
    if isinstance(value, torch.Tensor):
        value = value.item()
    return float(value) if isinstance(value, (int, float)) and math.isfinite(float(value)) else None


def _joint_state(env: Any) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene["robot"]
    positions = robot.data.joint_pos
    velocities = robot.data.joint_vel
    return positions, velocities


def _reset_mask(env_ids: Any, num_envs: int, device: torch.device) -> torch.Tensor:
    if env_ids is None:
        return torch.ones(num_envs, dtype=torch.bool, device=device)
    if isinstance(env_ids, slice):
        mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        mask[env_ids] = True
        return mask
    indices = torch.as_tensor(env_ids, device=device).reshape(-1).long()
    mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
    mask[indices] = True
    return mask


@contextmanager
def instrument_runner(runner: Any, capture: SafetyCapture) -> Iterator[None]:
    """Install and reliably remove all diagnostic wrappers around a live runner."""
    adapter = runner.env
    env = runner._underlying_env() if hasattr(runner, "_underlying_env") else getattr(adapter, "env", adapter)
    manager = env.reward_manager
    actor = runner.trainer.actor
    if not hasattr(env, "_reset_idx"):
        raise RuntimeError("environment reset hook is unavailable")

    with ExitStack() as stack:
        from scaldp.envs.instrumentation import simulator_override

        def patch(target: Any, name: str, value: Any) -> None:
            stack.enter_context(simulator_override(target, name, value))

        term_cfgs = list(getattr(manager, "_term_cfgs", ()))
        term_names = list(getattr(manager, "_term_names", ()))
        if len(term_cfgs) != len(term_names):
            raise RuntimeError("reward manager term metadata is unavailable")
        active_names: list[str] = []
        for name, cfg in zip(term_names, term_cfgs, strict=True):
            weight = float(cfg.weight)
            if weight != 0.0:
                active_names.append(name)
            original = cfg.func

            def wrapped_term(*args: Any, __name: str = name, __original: Any = original, __weight: float = weight, **kwargs: Any) -> Any:
                result = __original(*args, **kwargs)
                return capture.observe_reward_term(__name, result, __weight)

            patch(cfg, "func", wrapped_term)
        capture.configure_reward_terms(active_names)

        original_compute = manager.compute

        def wrapped_compute(dt: float) -> Any:
            # This is the authoritative state sample: termination has been computed,
            # physics has advanced, and mjlab has not yet called _reset_idx.
            capture.observe_state(*_joint_state(env))
            if capture.state_nonfinite:
                raise SafetyFailure("non-finite joint state observed before reward computation")
            capture.begin_reward_compute(dt, bool(getattr(manager, "_scale_by_dt", True)))
            return original_compute(dt)

        patch(manager, "compute", wrapped_compute)

        def observe_step(phase: str, value: Any) -> None:
            if phase == "before":
                capture.observe_action(value)
                return
            result = value
            if not _finite_values(result):
                capture.action_nonfinite = True
                capture.failures.append("environment returned a non-finite value")
                raise SafetyFailure("environment returned a non-finite value")
            if not isinstance(result, tuple) or len(result) != 6:
                raise SafetyFailure("adapter step returned an unexpected shape")
            _, _, reward, terminated, truncated, _ = result
            done = terminated.bool() | truncated.bool()
            capture.finish_step(reward, done)
            if capture.raw_nonfinite or capture.weighted_nonfinite or capture.returned_nonfinite or capture.return_nonfinite:
                raise SafetyFailure("non-finite reward evidence observed")
            if capture.position_gate == "abort" and capture.position_samples and float(capture.max_position_violation.max()) > POSITION_VIOLATION_LIMIT:
                raise SafetyFailure("provisional nominal-position violation gate exceeded")
            if capture.velocity_gate == "abort" and capture.position_samples and float(capture.max_abs_velocity.max()) > VELOCITY_LIMIT:
                raise SafetyFailure("provisional joint-velocity gate exceeded")

        stack.enter_context(adapter.step_observers.observe(observe_step))
        stack.enter_context(actor.sample_observers.observe(capture.observe_actor_sample))
        yield


def _nominal_ranges(env: Any) -> tuple[tuple[float, float], ...]:
    """Resolve raw action-unit nominal MJCF ranges from the live position action term."""
    robot = env.scene["robot"]
    names = tuple(robot.joint_names)
    limits = robot.data.default_joint_pos_limits[0].detach().float().cpu()
    action_ranges: dict[str, tuple[float, float]] = {}
    action_manager = env.action_manager
    offset = 0
    for term in action_manager._terms.values():
        scale = term.scale
        term_offset = term.offset
        if isinstance(scale, torch.Tensor):
            scale = scale[0].detach().float().cpu()
        if isinstance(term_offset, torch.Tensor):
            term_offset = term_offset[0].detach().float().cpu()
        for local, name in enumerate(term.target_names):
            scale_value = float(scale[local] if isinstance(scale, torch.Tensor) else scale)
            offset_value = float(term_offset[local] if isinstance(term_offset, torch.Tensor) else term_offset)
            index = names.index(name)
            if scale_value <= 0.0 or not math.isfinite(scale_value):
                raise RuntimeError(f"invalid action scale for {name}")
            action_ranges[name] = (
                (float(limits[index, 0]) - offset_value) / scale_value,
                (float(limits[index, 1]) - offset_value) / scale_value,
            )
            offset += 1
    if set(action_ranges) != set(names):
        raise RuntimeError("live action manager does not cover all 29 robot joints")
    return tuple(action_ranges[name] for name in names)


def _reject_inherited_optins(config: dict[str, Any]) -> None:
    if "TRUDI_CURRICULUM_SEED" in os.environ:
        raise SafetyFailure("TRUDI_CURRICULUM_SEED is set; safety check requires a fresh contract")
    present = [name for name in RANDOM_CLOCK_ENV_NAMES if os.environ.get(name, "") not in ("", "0", "false", "False")]
    if present:
        raise SafetyFailure(f"random-clock opt-in is set: {', '.join(present)}")

    def walk(value: Any, path: str = "config") -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in RANDOM_CLOCK_CONFIG_KEYS and bool(item):
                    raise SafetyFailure(f"random-clock opt-in is set at {path}.{key}")
                walk(item, f"{path}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(config)


def _write_outputs(output: Path, report: dict[str, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "safety.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    gate = report.get("gate") or {}
    rows = [
        ("status", report.get("status", "unknown")),
        ("gate", "PASS" if gate.get("passed") else "FAIL"),
        ("steps", report.get("rollout", {}).get("steps_captured")),
        ("max nominal violation (rad)", report.get("evidence", {}).get("max_position_violation", report.get("max_position_violation"))),
        ("max |velocity| (rad/s)", report.get("evidence", {}).get("max_abs_velocity", report.get("max_abs_velocity"))),
        ("position gate mode", report.get("position_gate", {}).get("mode")),
        ("position gate verdict", report.get("position_gate", {}).get("verdict")),
        ("velocity gate mode", report.get("velocity_gate", {}).get("mode")),
        ("critic boundary fraction", report.get("critic", {}).get("boundary_fraction_max")),
        ("support restarts", report.get("support_restarts")),
    ]
    text = ["# TruDi box safety check", "", "| Metric | Value |", "|---|---:|"]
    text.extend(f"| {name} | {value if value is not None else 'missing'} |" for name, value in rows)
    if gate.get("failures"):
        text.extend(["", "Gate failures:"])
        text.extend(f"- {failure}" for failure in gate["failures"])
    (output / "safety.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def close_resources(runner: Any = None, logger: Any = None, env: Any = None) -> list[str]:
    """Close every owned resource and retain every close failure for fail-closed output."""
    errors: list[str] = []
    for label, resource, method in (
        ("runner", runner, "close"),
        ("logger", logger, "finish"),
        ("environment", env, "close"),
    ):
        if resource is None:
            continue
        try:
            getattr(resource, method)()
        except BaseException as exc:
            errors.append(f"{label} close failed: {type(exc).__name__}: {exc}")
    return errors


def run(args: argparse.Namespace) -> int:
    output = Path(args.output)
    capture: SafetyCapture | None = None
    env: Any = None
    runner: Any = None
    logger: Any = None
    status = "failed"
    errors: list[str] = []
    try:
        if args.num_envs <= 0 or args.max_iterations <= 0:
            raise SafetyFailure("num-envs and max-iterations must be positive")
        if "TRUDI_CURRICULUM_SEED" in os.environ:
            raise SafetyFailure("TRUDI_CURRICULUM_SEED is set; safety check requires a fresh contract")
        sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
        from scaldp.runs.launch_base import load_profile_config
        from scaldp.envs.mjlab import build_mjlab_env
        from scaldp.runs.runner import CTrudiMjlabRunner
        from scaldp.runs.telemetry import RunLogger

        config = load_profile_config(args.config, "canonical_reverse_base")
        if args.expect_action_bounds_log_det is not None:
            # The trainer's own pin (scripts/train_trudi_mjlab.py), before any env is built.
            from scaldp.actions.bounds import assert_log_det, resolve_action_bounds

            assert_log_det(
                resolve_action_bounds(
                    (config.get("diffusion") or {}).get("action_bounds"),
                    int(config["contract"]["action_dim"]),
                ),
                args.expect_action_bounds_log_det,
            )
        _reject_inherited_optins(config)
        config = copy.deepcopy(config)
        os.environ["WANDB_MODE"] = "disabled"
        if int(config["training"].get("rollout_steps", 0)) != ROLLOUT_STEPS:
            raise SafetyFailure("safety contract requires training.rollout_steps=128")
        config["training"]["video_every_n_evaluations"] = 0
        if isinstance(config.get("monitor_current"), dict):
            config["monitor_current"]["enabled"] = False
        resolved_seed = resolve_seed(int(config["seed"]), args.seed)
        config["seed"] = resolved_seed
        random.seed(resolved_seed)
        torch.manual_seed(resolved_seed)
        env = build_mjlab_env(config["task_id"], args.num_envs, args.device, resolved_seed, trudi_config=config)
        live_env = env.env
        names = tuple(live_env.scene["robot"].joint_names)
        if len(names) != JOINT_COUNT:
            raise SafetyFailure(f"live robot has {len(names)} joints, expected {JOINT_COUNT}")
        nominal_actions = _nominal_ranges(live_env)
        raw_limits = live_env.scene["robot"].data.default_joint_pos_limits[0].detach().float().cpu()
        nominal_positions = tuple((float(row[0]), float(row[1])) for row in raw_limits)
        capture = SafetyCapture(names, nominal_actions, nominal_positions, num_envs=args.num_envs, max_iterations=args.max_iterations, requested_device=args.device, position_gate=args.position_gate, velocity_gate=args.velocity_gate, resolved_seed=resolved_seed)
        logger = RunLogger(False, project="", run_name="", config=config, log_root=output)
        runner = CTrudiMjlabRunner(env, config, output, REPO_ROOT, logger=logger, video_seconds=0.0)
        capture.configure_devices(env, runner.trainer)
        if str(env.device) != str(args.device) or str(runner.trainer.device) != str(args.device):
            raise SafetyFailure(
                f"requested device {args.device!r} resolved to env={env.device!s}, "
                f"trainer={runner.trainer.device!s}"
            )
        with instrument_runner(runner, capture):
            for iteration in range(args.max_iterations):
                capture.begin_rollout(iteration)
                try:
                    metrics = runner.collect_and_update()
                finally:
                    capture.end_rollout()
                capture.observe_metrics(metrics, runner.trainer)
                if capture.failures:
                    raise SafetyFailure("capture integrity failure observed")
                if capture.critic_boundaries and capture.critic_boundaries[-1] > CRITIC_BOUNDARY_LIMIT:
                    raise SafetyFailure("provisional critic-boundary gate exceeded")
                if capture.support_restarts:
                    raise SafetyFailure("critic support restart observed")
                capture.complete_rollout()
        status = "completed"
    except BaseException as exc:  # report all startup/runtime errors, including simulator errors
        errors.append(f"{type(exc).__name__}: {exc}")
        if capture is None:
            capture = SafetyCapture(
                CANONICAL_JOINT_NAMES,
                tuple((-1.0, 1.0) for _ in range(JOINT_COUNT)),
                tuple((-1.0, 1.0) for _ in range(JOINT_COUNT)),
                num_envs=args.num_envs,
                max_iterations=args.max_iterations,
                requested_device=args.device,
                position_gate=args.position_gate,
                velocity_gate=args.velocity_gate,
                resolved_seed=args.seed,
            )
    finally:
        errors.extend(close_resources(runner, logger, env))
        assert capture is not None
        if errors:
            status = "failed"
        report = capture.report(config=str(args.config), status=status, error="; ".join(errors) if errors else None)
        _write_outputs(output, report)
    return exit_status(report, status)


def exit_status(report: dict[str, Any], status: str) -> int:
    """Process exit code: 0 only when the gate passed and execution completed."""
    return 0 if report["gate"]["passed"] and status == "completed" else 1


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run the bounded TruDi box safety check")
    result.add_argument("--config", required=True)
    result.add_argument("--output", required=True)
    result.add_argument("--num-envs", type=int, default=DEFAULT_NUM_ENVS)
    result.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    result.add_argument("--device", default="cuda:0")
    result.add_argument(
        "--position-gate",
        choices=("abort", "record", "report"),
        default="abort",
        help="abort: stop past 0.25 rad; record: finish but fail the gate; report: finish, overshoot does not gate",
    )
    result.add_argument(
        "--velocity-gate",
        choices=("abort", "report"),
        default="abort",
        help="abort: stop above 60 rad/s; report: finish, joint speed is recorded and does not gate",
    )
    result.add_argument("--seed", type=int, default=None)
    result.add_argument("--expect-action-bounds-log-det", type=float, default=None)
    return result


if __name__ == "__main__":
    raise SystemExit(run(parser().parse_args()))
