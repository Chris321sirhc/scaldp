"""Scope: common functions; family-specific loops preserve their contracts; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
from scaldp.actions.bounds import ActionBounds
from typing import Any
from scaldp.envs.mjlab import E3_POSTURE_SNAPSHOT_FIELDS
from scaldp.envs.mjlab import E3_TRAVEL_SNAPSHOT_FIELDS
from scaldp.envs.mjlab import E3_TWIST_SNAPSHOT_FIELDS
from scaldp.envs.mjlab import E3_TWIST_SNAPSHOT_KEY
from scaldp.envs.mjlab import EVALUATION_MAX_EPISODE_STEPS
from scaldp.envs.mjlab import EVALUATION_PROFILES
from scaldp.envs.mjlab import EVALUATION_PROFILE_SAMPLERS
from collections.abc import Iterator
from collections.abc import Mapping
from scaldp.envs.oracle_labels import OracleLabelBatch
from scaldp.envs.mjlab import PLAY_EVALUATION_PROFILES
from scaldp.tasks import ROBOT_SPECS
from scaldp.envs.stratified import STRATIFIED_EVALUATION_PROFILE
from scaldp.config import TASKS
from scaldp.envs.stratified import TRAIN_TERRAIN_ROWS
from scaldp.envs.stratified import TRAVEL_METRIC_DEFINITIONS
from contextlib import contextmanager
from scaldp.envs.terrain import family_for_subterrain
import gc
from scaldp.tasks import get_robot_spec
from scaldp.tasks import get_task_spec
import math
from scaldp.envs.oracle_labels import route_switches
from scaldp.envs.stratified import stratified_difficulty_band
from scaldp.training_eval.legacy_identity import terrain_identity
import torch

DEFAULT_EVALUATION_MAX_EPISODE_STEPS = 1000


def _evaluation_max_episode_steps(config: dict[str, Any]) -> int:
    """Return and validate the policy-step horizon used by headline evaluation.

    The default keeps runners assembled by older tests and callers compatible while
    the shared campaign config records the horizon explicitly.
    """
    if "evaluation" not in config:
        return DEFAULT_EVALUATION_MAX_EPISODE_STEPS
    evaluation = config["evaluation"]
    if not isinstance(evaluation, dict):
        raise ValueError("evaluation must be a mapping")
    value = evaluation.get("max_episode_steps", DEFAULT_EVALUATION_MAX_EPISODE_STEPS)
    if type(value) is not int or value <= 0:
        raise ValueError("evaluation.max_episode_steps must be a positive integer")
    return value


def _requested_evaluation_conditions(config: dict[str, Any]) -> tuple[str, ...]:
    """Resolve the opt-in bridged conditions without changing old callers.

    An explicitly empty list is the opt-out -- a gridless task such as Ant-Flat
    inherits shared.yaml's G1 conditions unless its overlay states ``[]``, and
    `trudi.config.validate_config` refuses any non-empty set on such a task.
    Anything present but not a list still refuses.
    """
    evaluation = config.get("evaluation") or {}
    if "conditions" not in evaluation:
        return ()
    conditions = evaluation["conditions"]
    if not isinstance(conditions, list):
        raise ValueError("evaluation.conditions must be a list")
    if not conditions:
        return ()
    if any(condition not in EVALUATION_PROFILES for condition in conditions):
        raise ValueError(
            f"evaluation.conditions must contain only {EVALUATION_PROFILES!r}"
        )
    if len(set(conditions)) != len(conditions):
        raise ValueError("evaluation.conditions must not contain duplicates")
    return tuple(conditions)


def _fallback_condition_metadata(
    condition: str, terrain_row: int | None = None
) -> dict[str, Any]:
    """Metadata for zero-episode/stub reports; real builds replace this."""
    stratified = condition == STRATIFIED_EVALUATION_PROFILE
    if stratified and terrain_row is None:
        raise ValueError(f"{condition} metadata requires the terrain row it measured")
    difficulty_range = (
        list(stratified_difficulty_band(int(terrain_row), (0.0, 1.0)))
        if stratified
        else [0.0, 1.0]
    )
    metadata = {
        "evaluation_config": condition,
        "observation_mode": "bare_unoise",
        "bare_unoise": True,
        "bare_unoise_range": [-0.1, 0.1],
        "lateral_command": [0.0, 0.0],
        "lin_vel_y": [0.0, 0.0],
        "terrain_source": (
            "play_terrain_grid"
            if condition in PLAY_EVALUATION_PROFILES
            else "recreated_training_condition"
        ),
        "grid_shape": [5, 5] if condition in PLAY_EVALUATION_PROFILES else [10, 20],
        "difficulty_range": difficulty_range,
        "terrain_curriculum": False,
        "max_episode_steps": EVALUATION_MAX_EPISODE_STEPS,
        "step_dt": 0.02,
        "control_frequency_hz": 50.0,
        "sampler": EVALUATION_PROFILE_SAMPLERS[condition],
    }
    if stratified:
        # No environment was built, so there are no resolved sub-terrain parameters to
        # report. Say that, rather than shipping a plausible-looking guess: the whole
        # point of the condition is that a number carries the terrain it was measured on.
        metadata.update(
            {
                "terrain_row": int(terrain_row),
                "terrain_grid_rows": TRAIN_TERRAIN_ROWS,
                "terrain_difficulty_axis": [0.0, 1.0],
                "difficulty_source": "terrain_row",
                "difficulty_sampling": "uniform_per_tile_within_band",
                "sub_terrains": None,
                "travel_metric_definitions": dict(TRAVEL_METRIC_DEFINITIONS),
            }
        )
    return metadata


def _scalar_log(info: Any) -> dict[str, float]:
    """Finite scalars from an mjlab step's ``log`` extras.

    The managers publish per-episode reward-term means, termination counts, and the
    curriculum level here whenever environments reset.
    """
    entries = info.get("log") if isinstance(info, dict) else None
    if not isinstance(entries, dict):
        return {}
    result: dict[str, float] = {}
    for key, value in entries.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                continue
            value = value.item()
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            result[key] = float(value)
    return result


def release_cached_memory() -> None:
    """Return a closed simulator's device memory to the driver.

    Evaluation and clip recording build additional simulators alongside the live
    training environment, and their warp allocations come from the same device
    memory that torch is holding in its caching allocator. A closed simulator is
    not freed by refcount alone -- an mjlab environment holds reference cycles --
    so the cycles are collected before torch's cache is emptied. Without the
    collection the blocks stay allocated and the next simulator build fails on a
    12 GB card after three conditions (H-E29).
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _posture_mean(episodes: dict[str, list[float | None]], field: str) -> float | None:
    """Mean of one posture field across episodes, or None if the scene never had it.

    An unfinished slot is a bug elsewhere -- the completeness guard below catches it --
    so this refuses rather than averaging around a hole.
    """
    values = episodes.get(field)
    if not values:
        return None
    if any(value is None for value in values):
        raise RuntimeError(f"posture field {field!r} has an unfilled episode slot")
    return _mean_or_none([float(value) for value in values])


def _mean_or_none(values: list[float]) -> float | None:
    """Mean, or None when the quantity could not be sampled at all.

    A metric that silently reports 0.0 when its source was unavailable is worse than
    one that reports nothing: the first ranks policies on an artifact, the second
    fails visibly.
    """
    usable = [value for value in values if value == value]  # drops NaN
    return float(sum(usable) / len(usable)) if usable else None


def _managers(env):
    """The mjlab env behind whatever wrapper `evaluate` was handed.

    `build_mjlab_env` returns a `MjlabAdapter`, which forwards reset/step and nothing
    else -- it has no `command_manager` and no `termination_manager`. The two readers
    below guard with `except Exception`, so before this unwrap existed they caught the
    adapter's AttributeError and reported NaN/False for every episode: every
    `velocity_tracking_error_*` came back None and every `fall_rate` came back 0.0,
    which reads as a perfect policy rather than as an unread sensor. Fixed 2026-08-18
    (W-0b item B). Walks the wrapper chain rather than reaching into `.env` once, so a
    second wrapper does not silently reintroduce the same nulls.
    """
    seen = set()
    while env is not None and id(env) not in seen:
        if hasattr(env, "command_manager") or hasattr(env, "termination_manager"):
            return env
        seen.add(id(env))
        env = getattr(env, "env", None) or getattr(env, "unwrapped", None)
    return env


def _twist_errors(env, num_envs: int, device) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Per-env instantaneous velocity tracking error from command and robot state.

    Read the current command and body-frame root velocities directly rather than the
    command term's accumulated metrics, so episode means do not depend on episode
    length. Returns NaN-filled tensors when the state does not expose them, which
    `_mean_or_none` then drops -- reporting nothing beats reporting a zero that looks
    like perfect tracking.
    """
    try:
        managers = _managers(env)
        twist = managers.command_manager.get_term("twist")
        robot = managers.scene["robot"]
        return (
            torch.linalg.vector_norm(
                twist.command[:, :2] - robot.data.root_link_lin_vel_b[:, :2], dim=-1
            )
            .to(device)
            .float()
            .view(-1),
            torch.abs(twist.command[:, 2] - robot.data.root_link_ang_vel_b[:, 2])
            .to(device)
            .float()
            .view(-1),
        )
    except Exception:
        nan = torch.full((num_envs,), float("nan"), device=device)
        return nan, nan.clone()


def _fell_over(env, num_envs: int, device) -> "torch.Tensor":
    """Per-env fall flag: the `fell_over` termination (bad_orientation > 70 deg).

    Distinct from `terminated`, which is every non-timeout termination. They coincide
    in today's velocity env because `fell_over` is the only one -- reading the term by
    name keeps that a fact about the env rather than an assumption baked in here.
    """
    try:
        return (
            _managers(env).termination_manager.get_term("fell_over").to(device).view(-1)
        )
    except Exception:
        return torch.zeros(num_envs, dtype=torch.bool, device=device)


def _optional_snapshot_fields(
    snapshot: dict[str, Any], fields: tuple[str, ...], num_envs: int, device
) -> dict[str, "torch.Tensor"]:
    """Validate whichever of an optional family the scene actually published."""
    resolved: dict[str, torch.Tensor] = {}
    for field in fields:
        if field not in snapshot:
            continue
        value = snapshot[field]
        if not isinstance(value, torch.Tensor) or value.numel() != num_envs:
            raise RuntimeError(
                f"E3 evaluation snapshot field {field!r} has the wrong shape"
            )
        value = value.to(device).float().view(-1)
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"E3 evaluation snapshot field {field!r} is nonfinite")
        resolved[field] = value
    return resolved


def _consume_e3_snapshot(
    info: Any, num_envs: int, device
) -> tuple[
    "torch.Tensor",
    "torch.Tensor",
    "torch.Tensor",
    dict[str, "torch.Tensor"],
    dict[str, "torch.Tensor"],
]:
    """Validate and consume the one post-physics E3 snapshot returned by a step.

    The three twist fields are required; posture and travel are two optional families,
    because they need a free-joint root, a `feet_ground_contact` sensor and a terrain
    grid, and not every task through this adapter has all three. An unknown field is
    still a hard error -- a snapshot that grew a key nobody reads is a writer/consumer
    drift, not a feature.

    Posture and travel come back separately because they are aggregated differently:
    posture is a per-step quantity averaged over an episode, travel is terminal.
    """
    if not isinstance(info, dict):
        raise RuntimeError(
            "E3 evaluation step did not return an info/extras dictionary"
        )
    snapshot = info.get(E3_TWIST_SNAPSHOT_KEY)
    if not isinstance(snapshot, dict):
        raise RuntimeError("E3 evaluation step is missing its twist snapshot")
    present = set(snapshot)
    if not set(E3_TWIST_SNAPSHOT_FIELDS) <= present:
        raise RuntimeError("E3 evaluation twist snapshot has the wrong fields")
    allowed = (
        set(E3_TWIST_SNAPSHOT_FIELDS)
        | set(E3_POSTURE_SNAPSHOT_FIELDS)
        | set(E3_TRAVEL_SNAPSHOT_FIELDS)
    )
    if not present <= allowed:
        raise RuntimeError("E3 evaluation twist snapshot has the wrong fields")

    errors: list[torch.Tensor] = []
    for field in E3_TWIST_SNAPSHOT_FIELDS[:2]:
        value = snapshot[field]
        if not isinstance(value, torch.Tensor) or value.numel() != num_envs:
            raise RuntimeError(
                f"E3 evaluation snapshot field {field!r} has the wrong shape"
            )
        if not torch.is_floating_point(value):
            raise RuntimeError(
                f"E3 evaluation snapshot field {field!r} is not floating point"
            )
        value = value.to(device).float().view(-1)
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"E3 evaluation snapshot field {field!r} is nonfinite")
        errors.append(value)

    fell_over = snapshot["fell_over"]
    if not isinstance(fell_over, torch.Tensor) or fell_over.numel() != num_envs:
        raise RuntimeError(
            "E3 evaluation snapshot field 'fell_over' has the wrong shape"
        )
    if fell_over.dtype != torch.bool:
        raise RuntimeError("E3 evaluation snapshot field 'fell_over' is not boolean")

    posture = _optional_snapshot_fields(
        snapshot, E3_POSTURE_SNAPSHOT_FIELDS, num_envs, device
    )
    travel = _optional_snapshot_fields(
        snapshot, E3_TRAVEL_SNAPSHOT_FIELDS, num_envs, device
    )
    return errors[0], errors[1], fell_over.to(device).view(-1), posture, travel


def _is_guided_evaluation_key(key: str) -> bool:
    return key == "sde_evaluation" or key.startswith("teacher_action_distance")


def _guided_evaluation_diagnostics(report: dict[str, Any]) -> dict[str, float]:
    """Candidate-A evaluation scalars; the publisher adds `trudi/teacher/`."""
    result: dict[str, float] = {}
    sources = [("eval_ode", report)]
    if isinstance(report.get("sde_evaluation"), dict):
        sources.append(("eval_sde", report["sde_evaluation"]))
    for label, source in sources:
        for key, value in source.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if label == "eval_ode" and not key.startswith("teacher_action_distance"):
                continue
            result[f"guided_kd/{label}/{key}"] = float(value)
    return result


STAIRS_SLICE_TASK_ID = str(ROBOT_SPECS["g1"].stairs_slice_task_id)


STAIRS_SLICE_SCHEMA_VERSION = "trudi-action-matching-stairs-slice/v1"


STAIRS_SLICE_EPISODES = 100


STAIRS_SLICE_KEYS = frozenset(
    {"enabled", "interval_transitions", "episodes", "task_id", "replaces_mixed"}
)


def stairs_slice_task_for(task_id: str) -> str | None:
    """The registered stairs task the slice reads for a student task's robot.

    ``Unitree-G1-Stairs`` for every G1 task, recipe A's ``Unitree-Go2-Stairs-G1Cmd``
    for Go2, ``None`` for a robot with no terrain grid (Ant). An unknown task raises
    in the registry; it never falls back to G1.
    """
    return get_robot_spec(get_task_spec(task_id).robot).stairs_slice_task_id


def stairs_slice_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve `evaluation.stairs_slice` against the run's own evaluation cadence.

    An absent block means the slice runs alongside the mixed evaluation at the same
    interval, which is the default Chris asked for while the alongside-versus-replaces
    question is still open. `replaces_mixed` is the other half of that question and lives
    here so answering it is one config line, not a code change.
    """
    evaluation = config.get("evaluation") or {}
    block = evaluation.get("stairs_slice")
    if block is None:
        block = {}
    if not isinstance(block, Mapping):
        raise ValueError("evaluation.stairs_slice must be a mapping")
    unknown = sorted(set(block) - STAIRS_SLICE_KEYS)
    if unknown:
        raise ValueError(f"unknown evaluation.stairs_slice keys {unknown}")
    enabled = bool(block.get("enabled", True))
    task_id = block.get("task_id")
    if task_id is None:
        task_id = stairs_slice_task_for(str(config.get("task_id")))
    if task_id is not None:
        task_id = str(task_id)
    episodes = int(block.get("episodes", STAIRS_SLICE_EPISODES))
    interval = int(
        block.get(
            "interval_transitions",
            (config.get("training") or {}).get("evaluation_interval_transitions", 0),
        )
    )
    replaces_mixed = bool(block.get("replaces_mixed", False))
    if enabled:
        # Only a live slice gets to refuse the run. A disabled block with a stale task id
        # is inert, and failing on it would make turning the slice off harder than
        # leaving it on.
        if task_id is None or TASKS.get(task_id) != "stairs":
            raise ValueError(
                f"evaluation.stairs_slice.task_id {task_id!r} is not a registered stairs task"
            )
        if episodes <= 0:
            raise ValueError("evaluation.stairs_slice.episodes must be positive")
        if interval <= 0:
            raise ValueError(
                "evaluation.stairs_slice.interval_transitions must be positive"
            )
    return {
        "enabled": enabled,
        "task_id": task_id,
        "episodes": episodes,
        "interval_transitions": interval,
        "replaces_mixed": replaces_mixed,
    }


def stairs_terrain_identity(env: Any, task_id: str) -> dict[str, Any]:
    """Record which stairs grid the slice actually ran on, digest included.

    Read from the RESOLVED config rather than from the yaml, so a build that silently
    resolved to something else is caught here instead of being reported as stairs. The
    sub-terrain names go through `family_for_subterrain`, which is the same mapping the
    oracle routes with, so a grid carrying one non-stairs cell refuses the slice.

    The identity dict itself is built (and hashed) by the shared
    `eval_identity.terrain_identity`, the one builder every record now reads
    (AZ WP1): the slice's keys, values and sha256 are byte-for-byte what this
    function has always produced.
    """
    inner = getattr(env, "env", env)
    resolved = getattr(inner, "cfg", None)
    terrain = getattr(getattr(resolved, "scene", None), "terrain", None)
    generator = (
        getattr(terrain, "terrain_generator", None) if terrain is not None else None
    )
    if generator is None:
        raise ValueError(
            f"{task_id} resolved no procedural terrain generator to record"
        )
    sub_terrains = dict(getattr(generator, "sub_terrains", None) or {})
    if not sub_terrains:
        raise ValueError(f"{task_id} resolved an empty sub-terrain set")
    families = sorted({family_for_subterrain(name) for name in sub_terrains})
    if families != ["stairs"]:
        raise ValueError(
            f"{task_id} resolved sub-terrains {sorted(sub_terrains)}, which map to "
            f"{families} rather than stairs alone"
        )
    curriculum = getattr(resolved, "curriculum", None)
    terrain_levels = bool(
        isinstance(curriculum, Mapping) and "terrain_levels" in curriculum
    )
    if terrain_levels or bool(getattr(generator, "curriculum", False)):
        raise ValueError(
            f"{task_id} resolved with a live terrain curriculum; the slice is fixed-terrain"
        )
    identity = terrain_identity(env, task_id)
    assert identity is not None  # the generator check above already refused this
    return identity


def action_support_record(support: ActionBounds) -> dict[str, Any]:
    """The action-support contract the slice ran under, in the slice's own report.

    `distance_*` and the saturation fractions are not comparable across supports, and
    neither is a return that a wider box helped earn. A reader who cannot see the box
    beside the number cannot tell which of those they are holding.
    """
    return {
        "source": "diffusion.action_bounds",
        "rule": support.rule,
        "cap": support.cap,
        "headroom": support.headroom,
        "scalar": support.scalar,
        "is_unit_box": support.is_identity,
        "action_dim": support.action_dim,
        "lower": list(support.lower),
        "upper": list(support.upper),
        "joint_order": list(support.joint_names)
        if support.joint_names is not None
        else None,
        "log_det": support.log_det,
        "mean_diameter": 2.0 * sum(support.c) / len(support.c),
        "config": support.to_config(),
    }


def select_modal_terrain_tile(occupancy: list[list[int]]) -> dict[str, int]:
    """Return the most occupied live terrain tile, with a stable row/column tie-break."""
    if len(occupancy) != 10 or any(len(row) != 20 for row in occupancy):
        raise ValueError("action-matching clip occupancy must be exactly 10x20")
    total = sum(int(value) for row in occupancy for value in row)
    if total <= 0:
        raise ValueError(
            "action-matching clip occupancy must contain a live population"
        )
    row, column = min(
        ((row, column) for row in range(10) for column in range(20)),
        key=lambda pair: (-int(occupancy[pair[0]][pair[1]]), pair[0], pair[1]),
    )
    return {
        "row": row,
        "column": column,
        "count": int(occupancy[row][column]),
        "total": total,
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    return float(torch.quantile(torch.tensor(values), fraction))


@contextmanager
def _phase_sentinel(name: str, step: int) -> Iterator[None]:
    print(f"[action-matching] BEGIN {name} step={step}", flush=True)
    try:
        yield
    finally:
        print(f"[action-matching] END {name} step={step}", flush=True)


def refuse_gridless_g1_machinery(
    task: Any, config: Mapping[str, Any], stairs_settings: Mapping[str, Any]
) -> None:
    """Fail a gridless task before the first transition if G1 terrain machinery is on.

    An enabled stairs slice would try to build a G1 stairs environment at the first
    evaluation boundary; an enabled monitor would try to read a 10x20 terrain
    occupancy grid that does not exist. Both are config errors, so both refuse at
    runner construction.
    """
    if not bool(getattr(task, "gridless", False)):
        return
    if bool(stairs_settings.get("enabled", False)):
        raise ValueError(
            f"{task.task_id} has no terrain grid; disable the G1 stairs slice "
            "(evaluation.stairs_slice.enabled: false)"
        )
    if bool((config.get("monitor_current") or {}).get("enabled", False)):
        raise ValueError(f"{task.task_id} has no terrain grid; disable monitor_current")


def oracle_metrics(
    batch: OracleLabelBatch, families: tuple[str, ...], previous: torch.Tensor | None
) -> dict[str, float]:
    """Per-step routing diagnostics.

    ``valid_fraction`` is the honest denominator for the distillation signal: it says
    what share of environments the simulator actually vouched for a label on. The switch
    count is deliberately measured WITHOUT hysteresis (see
    ``docs/reference/ppo-router-visualization-plan.md``); ``routing.py:Hysteresis`` is the
    named remedy if boundary chatter turns out to matter, not a default.
    """
    counts = batch.family_counts(len(families))
    total = max(int(counts.sum()), 1)
    metrics = {
        "oracle/valid_fraction": batch.valid_fraction,
        "oracle/on_grid_fraction": float(
            (batch.valid & batch.row_in_range).float().mean()
        ),
        "oracle/switches": float(route_switches(previous, batch.labels)),
    }
    for label, family in enumerate(families):
        metrics[f"oracle/share_{family}"] = float(counts[label]) / total
    return metrics


__all__ = [
    "DEFAULT_EVALUATION_MAX_EPISODE_STEPS",
    "STAIRS_SLICE_EPISODES",
    "STAIRS_SLICE_KEYS",
    "STAIRS_SLICE_SCHEMA_VERSION",
    "STAIRS_SLICE_TASK_ID",
    "_consume_e3_snapshot",
    "_evaluation_max_episode_steps",
    "_fallback_condition_metadata",
    "_fell_over",
    "_guided_evaluation_diagnostics",
    "_is_guided_evaluation_key",
    "_managers",
    "_mean_or_none",
    "_optional_snapshot_fields",
    "_percentile",
    "_phase_sentinel",
    "_posture_mean",
    "_requested_evaluation_conditions",
    "_scalar_log",
    "_twist_errors",
    "action_support_record",
    "oracle_metrics",
    "refuse_gridless_g1_machinery",
    "release_cached_memory",
    "select_modal_terrain_tile",
    "stairs_slice_settings",
    "stairs_slice_task_for",
    "stairs_terrain_identity",
]
