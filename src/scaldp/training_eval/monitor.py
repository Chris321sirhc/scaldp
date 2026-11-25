"""Scope: monitor functions; family-specific loops preserve their contracts; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
from typing import Any
from scaldp.training_eval.common import _consume_e3_snapshot
from scaldp.training_eval.common import _mean_or_none
from scaldp.training_eval.common import _phase_sentinel
from scaldp.envs.mjlab import _pin_terrain_tiles
from scaldp.training_eval.common import _posture_mean
from scaldp.envs.builders import build_mixed_family_env
from typing import cast
import json
import math
import random
from scaldp.runs.telemetry import set_logger_axes
import torch


def _monitor_terrain_manager(env: Any) -> Any:
    """Resolve the live terrain manager without relying on an audit sidecar."""
    underlying = env
    seen: set[int] = set()
    while underlying is not None and id(underlying) not in seen:
        if hasattr(underlying, "scene") and hasattr(underlying.scene, "terrain"):
            return underlying.scene.terrain
        seen.add(id(underlying))
        underlying = getattr(underlying, "env", None) or getattr(
            underlying, "unwrapped", None
        )
    raise RuntimeError("live training environment has no terrain manager")


def snapshot_monitor_current_occupancy(
    env: Any, *, grid_rows: int = 10, grid_columns: int = 20
) -> dict[str, Any]:
    """Copy live terrain labels and form an exact joint occupancy matrix.

    This function only reads and clones the two live label tensors. It never steps,
    resets, or writes to the training environment.
    """
    if (grid_rows, grid_columns) != (10, 20):
        raise ValueError("monitor_current occupancy is locked to an exact 10x20 grid")
    terrain = _monitor_terrain_manager(env)
    levels = getattr(terrain, "terrain_levels", None)
    terrain_types = getattr(terrain, "terrain_types", None)
    if not isinstance(levels, torch.Tensor) or not isinstance(
        terrain_types, torch.Tensor
    ):
        raise RuntimeError(
            "monitor_current requires tensor terrain_levels and terrain_types"
        )
    levels_snapshot = levels.detach().clone()
    types_snapshot = terrain_types.detach().clone()
    if hasattr(levels_snapshot, "cpu"):
        levels_snapshot = levels_snapshot.cpu()
    if hasattr(types_snapshot, "cpu"):
        types_snapshot = types_snapshot.cpu()
    levels_values = [int(value) for value in levels_snapshot.reshape(-1).tolist()]
    types_values = [int(value) for value in types_snapshot.reshape(-1).tolist()]
    if len(levels_values) != len(types_values) or not levels_values:
        raise RuntimeError(
            "monitor_current terrain label tensors must have equal nonzero size"
        )
    if any(row < 0 or row >= grid_rows for row in levels_values) or any(
        column < 0 or column >= grid_columns for column in types_values
    ):
        raise RuntimeError(
            f"monitor_current labels exceed the configured {grid_rows}x{grid_columns} grid"
        )
    occupancy = [[0 for _ in range(grid_columns)] for _ in range(grid_rows)]
    for row, column in zip(levels_values, types_values):
        occupancy[row][column] += 1
    return {
        "occupancy": occupancy,
        "source": {
            "kind": "live_training_terrain_snapshot",
            "grid_shape": [grid_rows, grid_columns],
            "num_envs": len(levels_values),
            "terrain_levels_field": "terrain_levels",
            "terrain_types_field": "terrain_types",
            "terrain_levels_shape": list(levels.shape),
            "terrain_types_shape": list(terrain_types.shape),
            "terrain_levels_dtype": str(levels.dtype),
            "terrain_types_dtype": str(terrain_types.dtype),
        },
    }


def select_training_current_terrain(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Choose the occupied modal row, then occupied modal column in that row."""
    occupancy = snapshot.get("occupancy")
    if (
        not isinstance(occupancy, list)
        or len(occupancy) != 10
        or any(not isinstance(row, list) or len(row) != 20 for row in occupancy)
    ):
        raise ValueError("training-current occupancy must be exactly 10x20")
    row_counts = [sum(int(value) for value in row) for row in occupancy]
    if max(row_counts, default=0) <= 0:
        raise ValueError("training-current occupancy must contain a live population")
    row = min(
        (index for index, count in enumerate(row_counts) if count == max(row_counts))
    )
    column_counts = [int(value) for value in occupancy[row]]
    if max(column_counts, default=0) <= 0:
        raise ValueError("selected training-current row is empty")
    column = min(
        index
        for index, count in enumerate(column_counts)
        if count == max(column_counts)
    )
    return {
        "row": row,
        "column": column,
        "live_count": column_counts[column],
        "row_count": row_counts[row],
        "row_counts": row_counts,
        "column_counts": column_counts,
        "rule": "modal occupied row, then modal occupied terrain column within that row",
        "tie_break": "lowest row, then lowest column",
    }


def allocate_monitor_current_pairs(
    occupancy: list[list[int]], *, population: int = 100, seed: int = 0
) -> dict[str, Any]:
    """Allocate tiles with largest-remainder proportional rounding.

    Floors receive their exact quota first. Remaining slots go to the largest
    fractional remainders; equal remainders use a deterministic seed-derived tie
    rank. The resulting pair list is shuffled with the same stable seed.
    """
    if population <= 0:
        raise ValueError("monitor_current population must be positive")
    if len(occupancy) != 10 or any(len(row) != 20 for row in occupancy):
        raise ValueError("monitor_current occupancy must be exactly 10x20")
    values = [int(value) for row in occupancy for value in row]
    if any(value < 0 for value in values):
        raise ValueError("monitor_current occupancy cannot be negative")
    total = sum(values)
    if total <= 0:
        raise ValueError("monitor_current occupancy must contain a live population")
    quotas = [value * population / total for value in values]
    counts = [math.floor(quota) for quota in quotas]
    remaining = population - sum(counts)
    tie_rng = random.Random(seed)
    tie_rank = [tie_rng.random() for _ in values]
    order = sorted(
        range(len(values)),
        key=lambda index: (-(quotas[index] - counts[index]), tie_rank[index], index),
    )
    for index in order[:remaining]:
        counts[index] += 1
    pairs = [
        (index // 20, index % 20)
        for index, count in enumerate(counts)
        for _ in range(count)
    ]
    random.Random(seed).shuffle(pairs)
    sampled = [counts[row * 20 : (row + 1) * 20] for row in range(10)]
    return {
        "pairs": [[row, column] for row, column in pairs],
        "occupancy": sampled,
        "rule": "largest_remainder_floor_then_fractional_remainder_seeded_ties",
        "seed": int(seed),
        "population": int(population),
    }


def monitor_current_row_fractions(occupancy: list[list[int]]) -> dict[str, float]:
    """Return row shares for one exact 10x20 occupancy matrix."""
    if len(occupancy) != 10 or any(len(row) != 20 for row in occupancy):
        raise ValueError("monitor_current occupancy must be exactly 10x20")
    total = sum(sum(int(value) for value in row) for row in occupancy)
    if total <= 0:
        raise ValueError("monitor_current occupancy must contain a live population")
    return {str(row): sum(occupancy[row]) / total for row in range(10)}


@torch.no_grad()
def base_monitor_current(self) -> dict[str, Any] | None:
    """Measure one opt-in episode population from the live terrain occupancy."""
    settings = self.config.get("monitor_current") or {}
    if not bool(settings.get("enabled", False)):
        return None
    from scaldp.envs.mjlab import build_mjlab_env

    population = int(settings.get("population", 100))
    seed = int(settings.get("seed", 0))
    source_snapshot = snapshot_monitor_current_occupancy(
        self.env,
        grid_rows=int(settings.get("grid_rows", 10)),
        grid_columns=int(settings.get("grid_columns", 20)),
    )
    allocation = allocate_monitor_current_pairs(
        source_snapshot["occupancy"], population=population, seed=seed
    )
    rows = [pair[0] for pair in allocation["pairs"]]
    columns = [pair[1] for pair in allocation["pairs"]]
    sampler = self.config["evaluation"]["sampler"]
    monitor_env = build_mjlab_env(
        self.config["task_id"],
        population,
        str(self.env.device),
        int(self.config["evaluation"]["terrain_seed"]),
        monitor_current=True,
        capture_twist_snapshot=True,
        terrain_rows=rows,
        terrain_columns=columns,
        trudi_config=self.config,
    )
    generator = torch.Generator(device=self.env.device).manual_seed(
        int(self.config["evaluation"]["command_seed"])
    )
    actor_raw, _ = monitor_env.reset()
    running = torch.zeros(population, device=self.env.device)
    steps = torch.zeros(population, device=self.env.device)
    err_xy = torch.zeros(population, device=self.env.device)
    err_yaw = torch.zeros(population, device=self.env.device)
    posture_sums: dict[str, torch.Tensor] = {}
    pending = torch.ones(population, dtype=torch.bool, device=self.env.device)
    completed_by_env: list[float | None] = [None] * population
    lengths_by_env: list[float | None] = [None] * population
    ended_terminated_by_env: list[int | None] = [None] * population
    ended_fell_by_env: list[int | None] = [None] * population
    episode_err_xy_by_env: list[float | None] = [None] * population
    episode_err_yaw_by_env: list[float | None] = [None] * population
    episode_posture_by_env: dict[str, list[float | None]] = {}
    try:
        while bool(pending.any()):
            action = self.trainer.actor.sample(
                self.trainer.actor_normalizer(actor_raw),
                sampler=sampler,
                generator=generator,
            )
            actor_raw, _, reward, terminated, truncated, info = monitor_env.step(action)
            running += torch.where(pending, reward, torch.zeros_like(reward))
            steps += pending.to(steps.dtype)
            step_err_xy, step_err_yaw, fell, step_posture, _ = _consume_e3_snapshot(
                info, population, self.env.device
            )
            err_xy += torch.where(pending, step_err_xy, torch.zeros_like(step_err_xy))
            err_yaw += torch.where(
                pending, step_err_yaw, torch.zeros_like(step_err_yaw)
            )
            for field, value in step_posture.items():
                if field not in posture_sums:
                    posture_sums[field] = torch.zeros(
                        population, device=self.env.device
                    )
                    episode_posture_by_env[field] = [None] * population
                posture_sums[field] += torch.where(
                    pending, value, torch.zeros_like(value)
                )
            first_done = pending & (terminated | truncated)
            for env_id in first_done.nonzero(as_tuple=False).flatten().tolist():
                completed_by_env[env_id] = float(running[env_id])
                lengths_by_env[env_id] = float(steps[env_id])
                ended_terminated_by_env[env_id] = int(terminated[env_id])
                ended_fell_by_env[env_id] = int(fell[env_id])
                episode_err_xy_by_env[env_id] = float(err_xy[env_id] / steps[env_id])
                episode_err_yaw_by_env[env_id] = float(err_yaw[env_id] / steps[env_id])
                for field, total in posture_sums.items():
                    episode_posture_by_env[field][env_id] = float(
                        total[env_id] / steps[env_id]
                    )
            pending[first_done] = False
    finally:
        monitor_env.close()
    if any(
        value is None
        for records in (
            completed_by_env,
            lengths_by_env,
            ended_terminated_by_env,
            ended_fell_by_env,
            episode_err_xy_by_env,
            episode_err_yaw_by_env,
        )
        for value in records
    ):
        raise RuntimeError(
            "monitor_current ended without one episode per evaluation environment"
        )
    completed = cast(list[float], completed_by_env)
    lengths = cast(list[float], lengths_by_env)
    ended_terminated = cast(list[int], ended_terminated_by_env)
    ended_fell = cast(list[int], ended_fell_by_env)
    episode_err_xy = cast(list[float], episode_err_xy_by_env)
    episode_err_yaw = cast(list[float], episode_err_yaw_by_env)
    values = torch.tensor(completed)
    episode_steps = torch.tensor(lengths)
    sampled_occupancy = allocation["occupancy"]
    source_row_fractions = monitor_current_row_fractions(source_snapshot["occupancy"])
    sampled_row_fractions = monitor_current_row_fractions(sampled_occupancy)
    metrics: dict[str, Any] = {
        "episodes": population,
        "return_mean": float(values.mean()),
        "return_std": float(values.std(unbiased=False)),
        "episode_length_mean": float(episode_steps.mean()),
        "episode_length_max": float(episode_steps.max()),
        "terminated_fraction": sum(ended_terminated) / population,
        "velocity_tracking_error_mean": _mean_or_none(episode_err_xy),
        "velocity_tracking_error_yaw_mean": _mean_or_none(episode_err_yaw),
        "fall_rate": sum(ended_fell) / population,
        # Diagnostic, not gate metrics. `fall_rate` is the `fell_over` termination
        # and nothing else -- a 70-degree pelvis tilt -- so a robot that kneels,
        # crouches, crawls or drags both feet scores 0.00 and runs to the cap. These
        # two can see that posture: a walking G1 carries its pelvis near 0.75 m with
        # roughly one foot down at a time. None where the scene cannot report them.
        "pelvis_height_mean": _posture_mean(episode_posture_by_env, "pelvis_height"),
        "feet_contact_mean": _posture_mean(episode_posture_by_env, "feet_contact"),
    }
    report = {
        "schema_version": "trudi-monitor-current/v1",
        "evidence_role": "monitoring_only",
        "task_id": self.config["task_id"],
        "transitions": int(self.trainer.global_transitions),
        "source_occupancy": source_snapshot["occupancy"],
        "source": source_snapshot["source"],
        "sampled_occupancy": sampled_occupancy,
        "sampled_pairs": allocation["pairs"],
        "allocation_rule": allocation["rule"],
        "seed": seed,
        "population": population,
        "sampler": sampler,
        "terrain_generator_curriculum": True,
        "terrain_level_updates": False,
        "episode_sampling": {
            "rule": "one_episode_per_env",
            "num_envs": population,
            "length_bias": "none",
        },
        "metrics": metrics,
        **{
            f"source_row_fraction_{row}": fraction
            for row, fraction in source_row_fractions.items()
        },
        **{
            f"sampled_row_fraction_{row}": fraction
            for row, fraction in sampled_row_fractions.items()
        },
    }
    output = self.log_dir / f"monitor_current_{self.trainer.global_transitions}.json"
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    scalar_metrics = {
        **metrics,
        "transitions": int(self.trainer.global_transitions),
        **{
            f"source_row_fraction_{row}": fraction
            for row, fraction in source_row_fractions.items()
        },
        **{
            f"sampled_row_fraction_{row}": fraction
            for row, fraction in sampled_row_fractions.items()
        },
    }
    set_logger_axes(self.logger, self.trainer)
    log_monitor = getattr(self.logger, "log_monitor_current", None)
    if callable(log_monitor):
        log_monitor(scalar_metrics, step=int(self.trainer.global_transitions))
    else:
        self.logger.log(
            scalar_metrics,
            prefix="trudi/diag/monitor_current",
            step=int(self.trainer.global_transitions),
        )
    return report


def action_matching_monitor_current(self) -> dict[str, Any] | None:
    with _phase_sentinel("monitor_current", self.trainer.global_transitions):
        return self._monitor_current()


def action_matching_monitor_current_impl(self) -> dict[str, Any] | None:
    """Run the configured monitoring population with the same task-only contract."""
    settings = self.config.get("monitor_current") or {}
    if not bool(settings.get("enabled", False)):
        return None
    source = snapshot_monitor_current_occupancy(
        self.env,
        grid_rows=int(settings.get("grid_rows", 10)),
        grid_columns=int(settings.get("grid_columns", 20)),
    )
    allocation = allocate_monitor_current_pairs(
        source["occupancy"],
        population=int(settings.get("population", 100)),
        seed=int(settings.get("seed", 0)),
    )
    terrain = self.config["terrain"]
    route = self._action_rate_half_widths()
    env_kwargs: dict[str, Any] = (
        {"action_rate_half_widths": route} if route is not None else {}
    )
    monitor_env = build_mixed_family_env(
        int(settings.get("population", 100)),
        str(self.env.device),
        int(self.config["evaluation"]["terrain_seed"]),
        task_id=self.task_contract.task_id,
        families=self.families,
        num_rows=int(terrain["num_rows"]),
        num_cols=int(terrain["num_cols"]),
        difficulty_range=tuple(terrain["difficulty_range"]),
        restrict_to_teacher_subterrains=bool(
            terrain["restrict_to_teacher_subterrains"]
        ),
        terrain_levels_curriculum=False,
        capture_twist_snapshot=True,
        **env_kwargs,
    )
    rows = [pair[0] for pair in allocation["pairs"]]
    columns = [pair[1] for pair in allocation["pairs"]]
    try:
        _pin_terrain_tiles(monitor_env.env, rows, columns)
        report = self.evaluate(
            int(settings.get("population", 100)),
            eval_env=monitor_env,
            report_filename=f"monitor_current_{self.trainer.global_transitions}.json",
        )
    finally:
        monitor_env.close()
    report["schema_version"] = "trudi-action-matching-monitor/v1"
    report["evidence_role"] = "monitoring_only"
    report["monitor_current"] = True
    report["source_occupancy"] = source["occupancy"]
    report["sampled_occupancy"] = allocation["occupancy"]
    report["sampled_pairs"] = allocation["pairs"]
    report["source_row_fractions"] = monitor_current_row_fractions(source["occupancy"])
    report["sampled_row_fractions"] = monitor_current_row_fractions(
        allocation["occupancy"]
    )
    output = self.log_dir / f"monitor_current_{self.trainer.global_transitions}.json"
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # The logger drops non-scalars, so the two row-fraction dicts never reached W&B.
    # Flatten them the way the base lane does (`CTrudiMjlabRunner._monitor_current`)
    # and publish through the common monitor emitter.
    step = int(self.trainer.global_transitions)
    scalar_metrics = {
        **{
            key: report.get(key)
            for key in (
                "episodes",
                "return_mean",
                "return_std",
                "episode_length_mean",
                "episode_length_max",
                "terminated_fraction",
                "velocity_tracking_error_mean",
                "velocity_tracking_error_yaw_mean",
                "fall_rate",
                "pelvis_height_mean",
                "feet_contact_mean",
            )
        },
        "transitions": step,
        **{
            f"source_row_fraction_{row}": fraction
            for row, fraction in report["source_row_fractions"].items()
        },
        **{
            f"sampled_row_fraction_{row}": fraction
            for row, fraction in report["sampled_row_fractions"].items()
        },
    }
    set_logger_axes(self.logger, self.trainer)
    log_monitor = getattr(self.logger, "log_monitor_current", None)
    if callable(log_monitor):
        log_monitor(scalar_metrics, step=step)
    else:
        self.logger.log(scalar_metrics, prefix="trudi/diag/monitor_current", step=step)
    return report


__all__ = [
    "_monitor_terrain_manager",
    "action_matching_monitor_current",
    "action_matching_monitor_current_impl",
    "action_matching_monitor_current",
    "allocate_monitor_current_pairs",
    "monitor_current_row_fractions",
    "base_monitor_current",
    "select_training_current_terrain",
    "snapshot_monitor_current_occupancy",
]
