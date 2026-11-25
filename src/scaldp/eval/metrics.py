"""Finite EF3 metric registry and streaming episode reducer.

The registry deliberately contains only the v1 rollout quantities in the approved
evaluation design. Values are JSON facts; absent or invalid observations retain a
reason and do not become a zero.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .interfaces import EpisodeRecord, EvalCell, RunOutcome, StepSnapshot

MIN_COMMANDED_PATH_M = 1e-3  # trudi.evaluation.stratified.MIN_COMMANDED_PATH_M; preserve legacy denominator rule


@dataclass(frozen=True)
class MetricDefinition:
    id: str
    unit: str
    capabilities: tuple[str, ...]
    fields: tuple[str, ...]
    aggregation: str
    comparison_fields: tuple[str, ...]


REGISTRY: dict[str, MetricDefinition] = {
    "task_return_v1": MetricDefinition(
        "task_return_v1",
        "native_reward",
        ("task_reward",),
        ("task_return",),
        "episode mean and population SD",
        (
            "world",
            "world.scene.terrain",
            "world.scene.entities.robot",
            "world.events",
            "world.commands",
            "world.sim",
            "world.decimation",
            "world.rewards",
            "world.terminations",
            "world.episode_length_s",
            "action",
            "protocol",
            "runtime",
        ),
    ),
    "survival_v1": MetricDefinition(
        "survival_v1",
        "seconds_and_fraction",
        ("end_flags",),
        ("steps", "terminated", "truncated", "horizon_censored"),
        "episode mean; event counts",
        (
            "world_without_reward",
            "world.commands",
            "world.terminations",
            "world.episode_length_s",
            "protocol",
            "runtime",
        ),
    ),
    "fall_v1": MetricDefinition(
        "fall_v1",
        "episode_fraction",
        ("fall",),
        ("fell_over",),
        "episode event fraction",
        (
            "world_without_reward",
            "world.commands",
            "world.terminations",
            "world.scene.entities.robot",
            "world.episode_length_s",
            "protocol",
            "runtime",
        ),
    ),
    "tracking_xy_v1": MetricDefinition(
        "tracking_xy_v1",
        "m/s",
        ("twist",),
        ("velocity_error_xy",),
        "time mean per episode, then episode mean",
        (
            "world_without_reward",
            "world.commands",
            "world.sim",
            "world.decimation",
            "world.scene.entities.robot",
            "world.episode_length_s",
            "protocol",
            "runtime",
            "action",
        ),
    ),
    "tracking_yaw_v1": MetricDefinition(
        "tracking_yaw_v1",
        "rad/s",
        ("twist",),
        ("velocity_error_yaw",),
        "time mean per episode, then episode mean",
        (
            "world_without_reward",
            "world.commands",
            "world.sim",
            "world.decimation",
            "world.scene.entities.robot",
            "world.episode_length_s",
            "protocol",
            "runtime",
            "action",
        ),
    ),
    "travel_v1": MetricDefinition(
        "travel_v1",
        "m_and_ratios",
        ("travel",),
        (
            "path_length",
            "displacement",
            "straightness",
            "commanded_path",
            "path_efficiency",
            "displacement_efficiency",
            "command_progress",
            "command_progress_efficiency",
        ),
        "per-episode values, then valid episode mean",
        (
            "world_without_reward",
            "world.commands",
            "world.sim",
            "world.decimation",
            "world.scene.terrain",
            "world.scene.entities.robot",
            "world.events",
            "world.episode_length_s",
            "action",
            "protocol",
            "runtime",
        ),
    ),
}

_FIELDS = {
    "velocity_error_xy": "velocity_error_xy",
    "velocity_error_yaw": "velocity_error_yaw",
    "fell_over": "fell_over",
    "planar_position_x": "planar_position_x",
    "planar_position_y": "planar_position_y",
    "commanded_speed": "commanded_speed",
    "command_progress_rate": "command_progress_rate",
}


def _number(value: Any) -> float | None:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        return None
    return float(value)


def _entry(
    value: Any, unit: str, count: int, requested: int, reason: str | None = None
) -> dict[str, Any]:
    return {
        "value": value,
        "unit": unit,
        "valid_count": count,
        "requested_count": requested,
        "reason": reason,
    }


def _null(unit: str, requested: int, reason: str) -> dict[str, Any]:
    return _entry(None, unit, 0, requested, reason)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


class MetricSink:
    """EF1-compatible sink; keeps one compact accumulator per active batch env."""

    def __init__(self, metric_ids: Iterable[str] | None = None):
        self.metric_ids = tuple(metric_ids or REGISTRY)
        unknown = set(self.metric_ids) - set(REGISTRY)
        if unknown:
            raise ValueError(f"unsupported metric IDs: {sorted(unknown)}")
        self._batch: dict[int, dict[str, Any]] = {}
        self._episodes: list[EpisodeRecord] = []
        self._cell: EvalCell | None = None
        self._batch_index: int | None = None

    def begin(self, cell: EvalCell, batch_index: int, initial: StepSnapshot) -> None:
        self._cell, self._batch_index = cell, batch_index
        n = min(
            cell.condition.batch_envs,
            cell.episodes - batch_index * cell.condition.batch_envs,
        )
        self._batch = {i: self._new_state(initial, i) for i in range(n)}

    @staticmethod
    def _new_state(initial: StepSnapshot, env_id: int) -> dict[str, Any]:
        values = initial.values
        x, y = (
            _number(values.get("planar_position_x", [None] * (env_id + 1))[env_id])
            if "planar_position_x" in values
            else None,
            _number(values.get("planar_position_y", [None] * (env_id + 1))[env_id])
            if "planar_position_y" in values
            else None,
        )
        return {
            "samples": {},
            "invalid": {},
            "invalid_counts": {},
            "previous_position": None,
            "path_length": 0.0,
            "first_position": None,
            "last_position": None,
            "commanded_path": 0.0,
            "command_progress": 0.0,
            "travel_valid_steps": 0,
            "seen_position": False,
            "initial_position": (x, y) if x is not None and y is not None else None,
        }

    def observe(
        self, snapshot: StepSnapshot, active_env_ids: tuple[int, ...], step_dt: float
    ) -> None:
        if snapshot.phase != "post_physics_pre_reset":
            raise ValueError("metric snapshots must be post-physics and pre-reset")
        dt = _number(step_dt)
        if dt is None or dt <= 0:
            raise ValueError("step_dt must be positive and finite")
        for env_id in active_env_ids:
            state = self._batch[env_id]
            for name in ("velocity_error_xy", "velocity_error_yaw"):
                if name not in snapshot.values:
                    self._invalidate(state, name, "snapshot_field_unavailable")
                    continue
                value = self._at(snapshot.values[name], env_id)
                number = _number(value)
                if number is None:
                    self._invalidate(state, name, "snapshot_value_invalid")
                else:
                    pair = state["samples"].setdefault(name, [0.0, 0.0, 0])
                    pair[0] += number * dt
                    pair[1] += dt
                    pair[2] += 1
            fall = snapshot.values.get("fell_over", _MISSING)
            if fall is _MISSING:
                self._invalidate(state, "fell_over", "fall_capability_unavailable")
            elif type(self._at(fall, env_id)) is not bool:
                self._invalidate(state, "fell_over", "snapshot_value_invalid")
            else:
                state["samples"].setdefault("fell_over", [0, 0])[0] += int(
                    self._at(fall, env_id)
                )
                state["samples"]["fell_over"][1] += 1

            x, y = self._vector_pair(
                snapshot.values, "planar_position_x", "planar_position_y", env_id
            )
            speed = self._vector_value(snapshot.values, "commanded_speed", env_id)
            progress = self._vector_value(
                snapshot.values, "command_progress_rate", env_id
            )
            if x is None or y is None:
                self._invalidate(
                    state,
                    "travel",
                    "travel_capability_unavailable"
                    if "planar_position_x" not in snapshot.values
                    else "snapshot_value_invalid",
                )
                continue
            if state["first_position"] is None:
                # Match the E3 legacy reducer: first post-physics position anchors
                # displacement; its first delta has no predecessor and adds no path.
                state["first_position"] = (x, y)
            if state["previous_position"] is not None:
                px, py = state["previous_position"]
                state["path_length"] += math.hypot(x - px, y - py)
            state["previous_position"] = (x, y)
            state["last_position"] = (x, y)
            if speed is None or progress is None:
                self._invalidate(state, "travel", "travel_snapshot_value_invalid")
            else:
                state["commanded_path"] += speed * dt
                state["command_progress"] += progress * dt
                state["travel_valid_steps"] += 1
            state["seen_position"] = True

    @staticmethod
    def _at(values: Any, env_id: int) -> Any:
        try:
            item = values[env_id]
        except (IndexError, KeyError, TypeError):
            return None
        if hasattr(item, "item"):
            item = item.item()
        return item

    @classmethod
    def _vector_value(
        cls, values: Mapping[str, Any], name: str, env_id: int
    ) -> float | None:
        if name not in values:
            return None
        return _number(cls._at(values[name], env_id))

    @classmethod
    def _vector_pair(
        cls, values: Mapping[str, Any], x_name: str, y_name: str, env_id: int
    ) -> tuple[float | None, float | None]:
        return cls._vector_value(values, x_name, env_id), cls._vector_value(
            values, y_name, env_id
        )

    @staticmethod
    def _invalidate(state: dict[str, Any], name: str, reason: str) -> None:
        state["invalid"].setdefault(name, reason)
        counts = state["invalid_counts"].setdefault(name, {})
        counts[reason] = counts.get(reason, 0) + 1

    def finish(self, env_id: int, record: EpisodeRecord) -> Mapping[str, Any]:
        state = self._batch.get(env_id)
        if state is None:
            raise ValueError(f"no metric accumulator for env {env_id}")
        result: dict[str, Any] = {}
        for metric_id in self.metric_ids:
            if metric_id == "task_return_v1":
                value = _number(record.task_return)
                result[metric_id] = _entry(
                    value,
                    "native_reward",
                    int(value is not None),
                    1,
                    None if value is not None else "task_return_invalid",
                )
            elif metric_id == "survival_v1":
                survived = (
                    not record.terminated
                    and record.steps >= self._cell.condition.horizon_steps
                )
                result[metric_id] = {
                    "survived_to_horizon": bool(survived),
                    "survival_seconds": record.steps
                    * (1 / self._cell.condition.control_hz),
                    "terminated": record.terminated,
                    "truncated": record.truncated,
                    "horizon_censored": record.horizon_censored,
                    "valid_count": 1,
                    "requested_count": 1,
                    "reason": None,
                }
            elif metric_id == "fall_v1":
                pair = state["samples"].get("fell_over")
                reason = state["invalid"].get("fell_over")
                result[metric_id] = (
                    (
                        _entry(
                            None,
                            "episode_event",
                            0,
                            1,
                            reason or "fall_capability_unavailable",
                        )
                        | {
                            "sample_count": 0 if pair is None else pair[1],
                            "invalid_sample_counts": state["invalid_counts"].get(
                                "fell_over", {}
                            ),
                        }
                    )
                    if not pair or reason
                    else (
                        _entry(bool(pair[0]), "episode_event", 1, 1)
                        | {"sample_count": pair[1], "invalid_sample_counts": {}}
                    )
                )
            elif metric_id in ("tracking_xy_v1", "tracking_yaw_v1"):
                field = (
                    "velocity_error_xy"
                    if metric_id == "tracking_xy_v1"
                    else "velocity_error_yaw"
                )
                pair = state["samples"].get(field)
                reason = state["invalid"].get(field)
                if pair and pair[1] > 0 and reason is None:
                    value = pair[0] / pair[1]
                    result[metric_id] = {
                        **_entry(
                            value,
                            "m/s" if metric_id == "tracking_xy_v1" else "rad/s",
                            1,
                            1,
                        ),
                        "sample_count": pair[2],
                        "invalid_sample_counts": state["invalid_counts"].get(field, {}),
                        "valid_time_seconds": pair[1],
                        "aggregation": "time_weighted_mean",
                    }
                else:
                    result[metric_id] = _entry(
                        None,
                        "m/s" if metric_id == "tracking_xy_v1" else "rad/s",
                        0,
                        1,
                        reason or "no_valid_samples",
                    ) | {
                        "sample_count": 0 if pair is None else pair[2],
                        "valid_time_seconds": 0.0 if pair is None else pair[1],
                        "invalid_sample_counts": state["invalid_counts"].get(field, {}),
                    }
            elif metric_id == "travel_v1":
                reason = state["invalid"].get("travel")
                if (
                    state["seen_position"]
                    and state["travel_valid_steps"]
                    and reason is None
                    and state["first_position"]
                    and state["last_position"]
                ):
                    displacement = math.dist(
                        state["first_position"], state["last_position"]
                    )
                    path = state["path_length"]
                    commanded = state["commanded_path"]
                    ratio_reason = (
                        "commanded_path_below_floor"
                        if commanded < MIN_COMMANDED_PATH_M
                        else None
                    )
                    straightness = (
                        displacement / path if path >= MIN_COMMANDED_PATH_M else None
                    )
                    result[metric_id] = {
                        "path_length": _entry(path, "m", 1, 1),
                        "displacement": _entry(displacement, "m", 1, 1),
                        "straightness": _entry(
                            straightness,
                            "ratio",
                            int(straightness is not None),
                            1,
                            "path_length_below_floor" if straightness is None else None,
                        ),
                        "commanded_path": _entry(commanded, "m", 1, 1),
                        "path_efficiency": _entry(
                            path / commanded if ratio_reason is None else None,
                            "ratio",
                            int(ratio_reason is None),
                            1,
                            ratio_reason,
                        ),
                        "displacement_efficiency": _entry(
                            displacement / commanded if ratio_reason is None else None,
                            "ratio",
                            int(ratio_reason is None),
                            1,
                            ratio_reason,
                        ),
                        "command_progress": _entry(
                            state["command_progress"], "m", 1, 1
                        ),
                        "command_progress_efficiency": _entry(
                            state["command_progress"] / commanded
                            if ratio_reason is None
                            else None,
                            "ratio",
                            int(ratio_reason is None),
                            1,
                            ratio_reason,
                        ),
                        "travel_episodes": int(ratio_reason is None),
                        "sample_count": state["travel_valid_steps"],
                        "invalid_sample_counts": state["invalid_counts"].get(
                            "travel", {}
                        ),
                        "reason": None,
                    }
                else:
                    result[metric_id] = {
                        key: _null(
                            "m_or_ratio", 1, reason or "travel_capability_unavailable"
                        )
                        for key in (
                            "path_length",
                            "displacement",
                            "straightness",
                            "commanded_path",
                            "path_efficiency",
                            "displacement_efficiency",
                            "command_progress",
                            "command_progress_efficiency",
                        )
                    } | {
                        "travel_episodes": 0,
                        "sample_count": state["travel_valid_steps"],
                        "invalid_sample_counts": state["invalid_counts"].get(
                            "travel", {}
                        ),
                        "reason": reason or "travel_capability_unavailable",
                    }
        del self._batch[env_id]
        return result

    def episode(self, record: EpisodeRecord) -> None:
        self._episodes.append(record)

    def outcome(self, outcome: RunOutcome) -> None:
        return None


_MISSING = object()


def summarize_records(
    records: Sequence[EpisodeRecord],
    metric_ids: Iterable[str] | None = None,
    *,
    requested_count: int | None = None,
    failure_reason: str | None = None,
    analysis_seed: int | None = None,
    bootstrap_replicates: int = 4000,
) -> dict[str, Any]:
    """Summarize episode facts and independently bootstrap trial episode samples.

    The seed is mandatory for confidence intervals. These intervals describe this
    evaluated trial population only, not variability across training seeds.
    """
    ids = tuple(metric_ids or (records[0].metrics.keys() if records else REGISTRY))
    if set(ids) - set(REGISTRY):
        raise ValueError("unsupported metric ID in summary")
    requested = len(records) if requested_count is None else requested_count
    if type(requested) is not int or requested < len(records):
        raise ValueError(
            "requested_count must be an integer at least as large as completed records"
        )
    summary: dict[str, Any] = {
        "episodes_requested": requested,
        "episodes_actual": len(records),
        "metrics": {},
        "failure_reason": failure_reason,
        "analysis": {
            "bootstrap": "independent_episode_resample",
            "analysis_seed": analysis_seed,
            "replicates": bootstrap_replicates,
            "claim_limit": "trial uncertainty only; not training-seed robustness",
        },
    }
    rng = random.Random(analysis_seed) if analysis_seed is not None else None
    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    for mid in ids:
        if mid == "survival_v1":
            observed = [r for r in records if isinstance(r.metrics.get(mid), Mapping)]
            survived = [float(r.metrics[mid]["survived_to_horizon"]) for r in observed]
            seconds = [float(r.metrics[mid]["survival_seconds"]) for r in observed]
            item = {
                "requested_count": len(records),
                "valid_count": len(observed),
                "invalid_reasons": {},
                "survived_to_horizon_fraction": _mean(survived),
                "survival_seconds_mean": _mean(seconds),
                "terminated_count": sum(r.terminated for r in records),
                "truncated_count": sum(r.truncated for r in records),
                "horizon_censored_count": sum(r.horizon_censored for r in records),
                "unit": REGISTRY[mid].unit,
            }
            item["survived_to_horizon_trial_ci_95"] = _bootstrap_ci(
                survived, rng, bootstrap_replicates
            )
            item["survival_seconds_trial_ci_95"] = _bootstrap_ci(
                seconds, rng, bootstrap_replicates
            )
            item["ci_reason"] = (
                None
                if rng is not None and observed
                else "analysis_seed_required"
                if rng is None
                else "no_valid_episodes"
            )
        elif mid == "travel_v1":
            names = (
                "path_length",
                "displacement",
                "straightness",
                "commanded_path",
                "path_efficiency",
                "displacement_efficiency",
                "command_progress",
                "command_progress_efficiency",
            )
            item = {
                "requested_count": len(records),
                "unit": REGISTRY[mid].unit,
                "fields": {},
            }
            for name in names:
                vals, invalid = _values(records, mid, name)
                item["fields"][name] = _aggregate(
                    vals, invalid, len(records), rng, bootstrap_replicates
                )
            item["travel_episodes"] = sum(
                bool(r.metrics.get(mid, {}).get("travel_episodes", 0))
                for r in records
                if isinstance(r.metrics.get(mid), Mapping)
            )
            item["valid_count"] = item["fields"]["path_length"]["valid_count"]
            item["invalid_reasons"] = item["fields"]["path_length"]["invalid_reasons"]
        else:
            vals, invalid = _values(records, mid, None)
            item = _aggregate(vals, invalid, len(records), rng, bootstrap_replicates)
            item["unit"] = REGISTRY[mid].unit
        summary["metrics"][mid] = item
    missing = requested - len(records)
    if missing:
        for mid in ids:
            item = summary["metrics"][mid]
            if mid == "travel_v1":
                for field_summary in item["fields"].values():
                    field_summary["requested_count"] = requested
                    reasons = field_summary.setdefault("invalid_reasons", {})
                    reasons["episode_not_completed"] = (
                        reasons.get("episode_not_completed", 0) + missing
                    )
            else:
                item["requested_count"] = requested
                reasons = item.setdefault("invalid_reasons", {})
                reasons["episode_not_completed"] = (
                    reasons.get("episode_not_completed", 0) + missing
                )
    return summary


def _values(
    records: Sequence[EpisodeRecord], metric_id: str, field: str | None
) -> tuple[list[float], dict[str, int]]:
    values: list[float] = []
    invalid: dict[str, int] = {}
    for record in records:
        result = record.metrics.get(metric_id)
        if field is not None:
            result = result.get(field) if isinstance(result, Mapping) else None
        if isinstance(result, Mapping):
            raw = result.get("value")
            reason = result.get("reason") or "metric_unavailable"
        else:
            raw, reason = result, "metric_unavailable"
        if type(raw) is bool:
            values.append(float(raw))
        elif _number(raw) is not None:
            values.append(float(raw))
        else:
            invalid[str(reason)] = invalid.get(str(reason), 0) + 1
    return values, invalid


def _aggregate(
    values: Sequence[float],
    invalid: Mapping[str, int],
    requested: int,
    rng: random.Random | None,
    reps: int,
) -> dict[str, Any]:
    mean = _mean(values)
    item: dict[str, Any] = {
        "requested_count": requested,
        "valid_count": len(values),
        "invalid_reasons": dict(invalid),
        "mean": mean,
        "population_sd": math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        if values
        else None,
    }
    ci = _bootstrap_ci(values, rng, reps)
    item["trial_ci_95"] = ci
    if ci is None:
        item["ci_reason"] = (
            "analysis_seed_required" if rng is None else "no_valid_episodes"
        )
    else:
        item["ci_method"] = "independent_episode_bootstrap_percentile"
    return item


def _bootstrap_ci(
    values: Sequence[float], rng: random.Random | None, reps: int
) -> list[float] | None:
    if rng is None or not values:
        return None
    means = [sum(rng.choices(values, k=len(values))) / len(values) for _ in range(reps)]
    means.sort()
    return [means[int(0.025 * (len(means) - 1))], means[int(0.975 * (len(means) - 1))]]


def bootstrap_difference(
    left: Sequence[float],
    right: Sequence[float],
    *,
    analysis_seed: int,
    replicates: int = 4000,
) -> dict[str, Any]:
    """Independent unpaired bootstrap of right minus left trial means."""
    if not left or not right:
        return {
            "estimate": None,
            "ci_95": None,
            "pairing": "unpaired",
            "valid_counts": [len(left), len(right)],
            "reason": "no_valid_episodes",
            "analysis_seed": analysis_seed,
        }
    rng = random.Random(analysis_seed)
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    estimate = _mean(right) - _mean(left)
    draws = []
    for _ in range(replicates):
        draws.append(
            _mean(rng.choices(right, k=len(right)))
            - _mean(rng.choices(left, k=len(left)))
        )
    draws.sort()
    return {
        "estimate": estimate,
        "ci_95": [
            draws[int(0.025 * (replicates - 1))],
            draws[int(0.975 * (replicates - 1))],
        ],
        "pairing": "unpaired",
        "valid_counts": [len(left), len(right)],
        "analysis_seed": analysis_seed,
        "method": "independent_episode_bootstrap_percentile",
    }


def summarize_rows(
    records_by_row: Mapping[int, Sequence[EpisodeRecord]],
    row_weights: Mapping[int, float],
    metric_ids: Iterable[str] | None = None,
    *,
    analysis_seed: int,
    bootstrap_replicates: int = 4000,
) -> dict[str, Any]:
    """Reduce each row first, then combine row means using the declared row weights.

    Bootstrap draws are independent within each row and preserve the declared weights;
    they do not treat rows with more episodes as more important.
    """
    if not records_by_row or set(records_by_row) != set(row_weights):
        raise ValueError("row weights must name every nonempty row exactly once")
    weights = {int(row): float(weight) for row, weight in row_weights.items()}
    if any(
        not math.isfinite(weight) or weight <= 0 for weight in weights.values()
    ) or not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("row weights must be positive, finite and sum to one")
    if any(not records_by_row[row] for row in records_by_row):
        raise ValueError("cannot aggregate an empty row")
    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    ids = tuple(metric_ids or REGISTRY)
    rows = {
        row: summarize_records(
            records,
            ids,
            analysis_seed=analysis_seed,
            bootstrap_replicates=bootstrap_replicates,
        )
        for row, records in records_by_row.items()
    }
    rng = random.Random(analysis_seed)
    aggregate: dict[str, Any] = {}
    for metric in ids:
        names = (
            ("survived_to_horizon_fraction", "survival_seconds_mean")
            if metric == "survival_v1"
            else (
                "path_length",
                "displacement",
                "straightness",
                "commanded_path",
                "path_efficiency",
                "displacement_efficiency",
                "command_progress",
                "command_progress_efficiency",
            )
            if metric == "travel_v1"
            else (None,)
        )
        fields: dict[str, Any] = {}
        for name in names:
            row_values: dict[int, list[float]] = {}
            for row, records in records_by_row.items():
                values: list[float] = []
                for record in records:
                    fact = record.metrics.get(metric)
                    if name is None:
                        raw = fact.get("value") if isinstance(fact, Mapping) else fact
                    elif metric == "survival_v1":
                        raw = (
                            fact.get(
                                "survived_to_horizon"
                                if name == "survived_to_horizon_fraction"
                                else "survival_seconds"
                            )
                            if isinstance(fact, Mapping)
                            else None
                        )
                    else:
                        detail = fact.get(name) if isinstance(fact, Mapping) else None
                        raw = (
                            detail.get("value") if isinstance(detail, Mapping) else None
                        )
                    if type(raw) is bool:
                        values.append(float(raw))
                    elif _number(raw) is not None:
                        values.append(float(raw))
                row_values[row] = values
            valid_rows = {row: vals for row, vals in row_values.items() if vals}
            if set(valid_rows) != set(records_by_row):
                fields[name or "mean"] = {
                    "value": None,
                    "reason": "row_has_no_valid_episodes",
                    "row_valid_counts": {str(r): len(v) for r, v in row_values.items()},
                    "row_weights": {str(r): weights[r] for r in weights},
                }
                continue
            estimate = sum(
                weights[row] * _mean(vals) for row, vals in valid_rows.items()
            )
            draws = []
            for _ in range(bootstrap_replicates):
                draws.append(
                    sum(
                        weights[row] * _mean(rng.choices(vals, k=len(vals)))
                        for row, vals in valid_rows.items()
                    )
                )
            draws.sort()
            fields[name or "mean"] = {
                "value": estimate,
                "trial_ci_95": [
                    draws[int(0.025 * (len(draws) - 1))],
                    draws[int(0.975 * (len(draws) - 1))],
                ],
                "valid_count": sum(map(len, valid_rows.values())),
                "row_valid_counts": {str(r): len(v) for r, v in valid_rows.items()},
                "row_weights": {str(r): weights[r] for r in weights},
                "aggregation": "declared_weighted_row_means",
                "analysis_seed": analysis_seed,
                "pairing": "unpaired_trial_population",
            }
        aggregate[metric] = fields
    return {
        "rows": {str(row): value for row, value in rows.items()},
        "aggregate": aggregate,
        "analysis": {
            "analysis_seed": analysis_seed,
            "replicates": bootstrap_replicates,
            "claim_limit": "trial uncertainty only; not training-seed robustness",
        },
    }
