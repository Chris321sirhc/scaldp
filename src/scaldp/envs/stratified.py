"""Scope: evaluation.stratified; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

The `stratified_v2` evaluation condition: where a number was measured, and how far it went.

Added 2026-09-08 as an ADDITIVE fourth condition. `play_headline`, `training_bridge`
and `sde_headline` are untouched and keep emitting exactly what they always did, so
every claim already made from them stays citable.

Two defects in the headline protocol motivated it, both established on 2026-09-08 and
neither of them fixed here:

* **The headline spreads difficulty over `[0.0, 1.0]` and reports one number.** Each of
  the four terrain families means something different at difficulty 1.0 -- a 10 cm
  stair riser, a 45-degree slope, a 20 cm wave amplitude, and for `random_rough`
  nothing at all, because `HfRandomUniformTerrainCfg.function` deletes its difficulty
  argument outright. Four policies sat four different exams and were ranked against
  each other. This condition measures one row at a time and records the terrain that
  row resolves to.
* **No metric in `play_headline` can see whether the robot travels.** Its complete
  scalar set is return, episode length, fall rate, terminated fraction, the two
  tracking errors, pelvis height and feet contact. Travel distance exists only as the
  training-time diagnostic `curriculum_audit/distance_mean`. A pivoting robot scores
  well on all of them.

And two defects in the obvious repair, both found on 2026-09-08 and both fixed before
this condition ever ran. **Displacement from spawn is not a travel metric on this task.**
The curriculum's quantity is a straight line, and the command carries
`ang_vel_z ~ U(-1, 1)` with heading control on, so the robot circles. Measured by the
torque-probe lane across rows 2/4/5/6/8 at 256 episodes each, the Waves 500M policy read
0.39 m at every row -- the same number where it runs 19.9 s almost never falling and
where it falls in 80% of episodes. So this condition integrates the PATH the robot
walked, reports displacement beside it, and reports their ratio, which is what separates
walking from circling from standing still.

**And `env_origins` is the wrong reference point on the play grid.** The play config
appends `randomize_terrain` to the reset events; dicts keep insertion order, so the
resolved order is `reset_base, reset_robot_joints, randomize_terrain` and the origin is
moved to the next tile after the robot has been placed on the current one. On Stairs play
row 9, with zero actions and a robot that does not move, `||pos - env_origins||` reads
8.06 / 11.71 / 35.60 / 8.42 m. Displacement here is measured from the episode's own first
observed position instead. The curriculum's reading is correct where it runs -- during
training, which has no such event.

The condition differs from `play_headline` in WHAT it reports and WHERE it measures,
and in nothing else: same play grid, same bare-Unoise actor scan, same pinned lateral
command, same 1000-step horizon, same deterministic ODE sampler, same
one-episode-per-environment rule.
"""

from __future__ import annotations

import math
from typing import Any


STRATIFIED_EVALUATION_PROFILE = "stratified_v2"

# `_set_play_levels` (unitree_rl_mjlab/src/tasks/velocity/config/g1/env_cfgs.py:220-239)
# maps curriculum row n onto the band `(lo + span*n, lo + span*(n+1))` with
# `span = (hi - lo) / TRAIN_TERRAIN_ROWS`. Duplicated here because the band has to be
# resolvable without an mjlab import (metadata fallbacks, tests); `build_mjlab_env`
# cross-checks it against the upstream constant and refuses to build on a mismatch.
TRAIN_TERRAIN_ROWS = 10

# Four rows rather than ten. Row 0 is where 91-100% of training actually happened, row
# 9 is the terrain the task is named for, and 3 and 6 fix the shape of whatever curve
# runs between them. Ten rows would cost ten 100-episode rollouts per evaluation; four
# costs four. Override per config with `evaluation.stratified_rows`.
DEFAULT_STRATIFIED_ROWS = (0, 3, 6, 9)

# Below this the commanded path is too short to divide by: a standing environment
# (`rel_standing_envs = 0.05`) commands zero velocity, and 1/0 is not an efficiency of
# infinity, it is an undefined ratio. Those episodes report NaN and are counted out.
MIN_COMMANDED_PATH_M = 1e-3


def stratified_difficulty_band(
    row: int,
    difficulty_range: tuple[float, float],
    num_rows: int = TRAIN_TERRAIN_ROWS,
) -> tuple[float, float]:
    """The difficulty band of one curriculum row, as `_set_play_levels(cfg, row, row)`.

    `difficulty_range` is the generator's own range at the point the row is applied --
    `(0.0, 1.0)` for all four specialist tasks, because `_terrain_subset_env_cfg` lifts
    the rough recipe's cap before the play levels are set.
    """
    if not isinstance(row, int) or isinstance(row, bool):
        raise ValueError(f"terrain row must be an int, got {row!r}")
    if num_rows <= 0:
        raise ValueError(
            f"terrain grid must have a positive row count, got {num_rows!r}"
        )
    if not 0 <= row < num_rows:
        raise ValueError(
            f"terrain row {row} outside the trained grid 0..{num_rows - 1}"
        )
    low, high = (float(value) for value in difficulty_range)
    if not low <= high:
        raise ValueError(f"difficulty range must increase, got {difficulty_range!r}")
    span = (high - low) / num_rows
    return (low + span * row, low + span * (row + 1))


def validate_stratified_rows(
    rows: Any, num_rows: int = TRAIN_TERRAIN_ROWS
) -> tuple[int, ...]:
    """Validate an explicit row list; duplicates and off-grid rows are refused."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("evaluation.stratified_rows must be a non-empty list of rows")
    resolved: list[int] = []
    for row in rows:
        if type(row) is not int:
            raise ValueError(
                f"evaluation.stratified_rows must contain ints, got {row!r}"
            )
        if not 0 <= row < num_rows:
            raise ValueError(
                f"evaluation.stratified_rows entry {row} outside the trained grid "
                f"0..{num_rows - 1}"
            )
        resolved.append(row)
    if len(set(resolved)) != len(resolved):
        raise ValueError("evaluation.stratified_rows must not contain duplicates")
    return tuple(resolved)


def _linear(parameter: str, field: str, unit: str) -> dict[str, Any]:
    return {
        "parameter": parameter,
        "field": field,
        "unit": unit,
        "rule": "low + difficulty * (high - low)",
        "sign": 1.0,
    }


# Verified read-by-read against the pinned mjlab==1.2.0 source, and deliberately short:
# a class that is not in this table is recorded with its raw fields and an explicit
# "unmapped" resolution rather than a number this file guessed.
#
#   BoxPyramidStairsTerrainCfg          mjlab/terrains/primitive_terrains.py:91
#   BoxInvertedPyramidStairsTerrainCfg  mjlab/terrains/primitive_terrains.py:263
#   HfWaveTerrainCfg                    mjlab/terrains/heightfield_terrains.py:547
#   HfPyramidSlopedTerrainCfg           mjlab/terrains/heightfield_terrains.py:217-223
#   HfRandomUniformTerrainCfg           mjlab/terrains/heightfield_terrains.py:385
DIFFICULTY_PARAMETERS: dict[str, dict[str, Any]] = {
    "BoxPyramidStairsTerrainCfg": _linear("step_height", "step_height_range", "m"),
    "BoxInvertedPyramidStairsTerrainCfg": _linear(
        "step_height", "step_height_range", "m"
    ),
    "HfWaveTerrainCfg": _linear("amplitude", "amplitude_range", "m"),
    "HfPyramidSlopedTerrainCfg": {
        "parameter": "slope",
        "field": "slope_range",
        "unit": "rise/run",
        # The inverted pyramid negates the whole expression, so its band runs the other
        # way. Recording |slope| for both would erase the difference between a hill and
        # a pit, which is exactly the kind of collapse this condition exists to stop.
        "rule": "low + difficulty * (high - low), negated when inverted=True",
        "sign": -1.0,
        "sign_field": "inverted",
    },
}

# `HfRandomUniformTerrainCfg.function` opens with `del difficulty  # Unused.`. Its
# relief is the same at row 0 and row 9. This is why a RandomRough number stratified by
# row is a control, not a difficulty sweep -- and why the four families' difficulty-1.0
# numbers were never comparable in the first place.
DIFFICULTY_INDEPENDENT: dict[str, str] = {
    "HfRandomUniformTerrainCfg": (
        "HfRandomUniformTerrainCfg.function deletes its difficulty argument "
        "(mjlab/terrains/heightfield_terrains.py:385); relief is noise_range and "
        "noise_step alone, identical on every row"
    ),
}


def _scalar_fields(cfg: Any) -> dict[str, Any]:
    """Every plain configured value on a sub-terrain cfg, in one flat record."""
    fields: dict[str, Any] = {}
    for name in sorted(dir(cfg)):
        if name.startswith("_"):
            continue
        try:
            value = getattr(cfg, name)
        except Exception:  # noqa: BLE001 - a property that needs a built scene
            continue
        if callable(value):
            continue
        if isinstance(value, bool) or isinstance(value, (int, float, str)):
            fields[name] = value
        elif (
            isinstance(value, (tuple, list))
            and value
            and all(
                isinstance(item, (int, float)) and not isinstance(item, bool)
                for item in value
            )
        ):
            fields[name] = [float(item) for item in value]
    return fields


def resolve_sub_terrain(cfg: Any, band: tuple[float, float]) -> dict[str, Any]:
    """Describe one sub-terrain as the given difficulty band actually resolves it.

    A terminal metric that does not state its terrain means nothing, so this records
    three separate things and never blends them: the configured fields, which
    parameter difficulty drives, and the interval that parameter spans over the band.
    An unrecognised cfg class keeps the first and says so for the other two.
    """
    class_name = type(cfg).__name__
    record: dict[str, Any] = {
        "cfg_class": class_name,
        "configured": _scalar_fields(cfg),
    }
    if class_name in DIFFICULTY_INDEPENDENT:
        record["difficulty_dependent"] = False
        record["difficulty_parameter"] = None
        record["reason"] = DIFFICULTY_INDEPENDENT[class_name]
        return record
    spec = DIFFICULTY_PARAMETERS.get(class_name)
    if spec is None:
        record["difficulty_dependent"] = None
        record["difficulty_parameter"] = None
        record["reason"] = (
            f"{class_name} is not in trudi.stratified.DIFFICULTY_PARAMETERS; its "
            "difficulty rule was not read, so no resolved value is reported"
        )
        return record
    field = getattr(cfg, spec["field"], None)
    if not isinstance(field, (tuple, list)) or len(field) != 2:
        raise ValueError(
            f"{class_name}.{spec['field']} is not a two-element range: {field!r}"
        )
    low, high = (float(value) for value in field)
    sign = 1.0
    sign_field = spec.get("sign_field")
    if sign_field is not None and bool(getattr(cfg, sign_field, False)):
        sign = float(spec["sign"])
    values = [sign * (low + difficulty * (high - low)) for difficulty in band]
    record.update(
        {
            "difficulty_dependent": True,
            "difficulty_parameter": spec["parameter"],
            "difficulty_field": spec["field"],
            "unit": spec["unit"],
            "rule": spec["rule"],
            "configured_range": [low, high],
            "band_values": values,
        }
    )
    if spec["unit"] == "rise/run":
        record["band_values_deg"] = [math.degrees(math.atan(value)) for value in values]
    return record


def resolve_sub_terrains(
    sub_terrains: Any, band: tuple[float, float]
) -> dict[str, Any]:
    """One record per sub-terrain kept by the task's keyword filter."""
    if not isinstance(sub_terrains, dict) or not sub_terrains:
        raise ValueError(
            "the stratified condition requires a non-empty sub-terrain mapping"
        )
    return {name: resolve_sub_terrain(cfg, band) for name, cfg in sub_terrains.items()}


def efficiency(numerator_m: float, commanded_path_m: float) -> float:
    """One travelled length over the commanded path length, for the same episode.

    The denominator is always `sum_t ||command_xy(t)|| * dt` -- the path the command
    integrates to. Not a mean command magnitude times episode time: commands resample
    every 3-8 s, so a single magnitude is the wrong denominator for all but the shortest
    episode. An episode whose command never rose above the floor returns NaN and is
    counted out, because 0/0 is not an efficiency of zero.
    """
    if commanded_path_m < MIN_COMMANDED_PATH_M:
        return float("nan")
    return float(numerator_m) / float(commanded_path_m)


def straightness(displacement_m: float, path_length_m: float) -> float:
    """Displacement from spawn over the path actually walked. The circling detector.

    1.0 is a straight line. 0.0 is a closed loop -- the robot walked the whole time and
    ended where it started. This is the number whose absence made displacement look like
    a travel metric: the Waves 500M policy reads 0.39 m of displacement at every terrain
    row, and without a path length beside it there is no way to tell that from a robot
    that never moved.
    """
    if path_length_m < MIN_COMMANDED_PATH_M:
        return float("nan")
    return float(displacement_m) / float(path_length_m)


# Shipped inside every stratified report's condition metadata. A travel number that
# arrives without its definition is how the displacement-only reading survived as long as
# it did; these ride along so the next reader cannot repeat it.
TRAVEL_METRIC_DEFINITIONS: dict[str, str] = {
    "path_length": (
        "integral of ||d(root_link_pos_w[:2])|| over the episode, summed step by step at "
        "50 Hz; the distance the robot actually walked"
    ),
    "displacement": (
        "straight-line distance from the episode's own first observed position to its "
        "last. CIRCLING-BLIND: the command carries ang_vel_z ~ U(-1,1) with heading "
        "control on, so a closed loop scores near zero. Measured on the Waves 500M "
        "policy at rows 2/4/5/6/8 it read 0.39 m at every row. Never read it without "
        "path_length beside it."
    ),
    "spawn_reference": (
        "displacement is measured from the episode's first observed position, NOT from "
        "env_origins as terrain_levels_vel does. The play config appends "
        "randomize_terrain to the reset events, so the resolved order is reset_base, "
        "reset_robot_joints, randomize_terrain and env_origins names the NEXT tile: on "
        "Stairs play row 9 with a motionless robot ||pos - env_origins|| read 8.06 / "
        "11.71 / 35.60 / 8.42 m. The curriculum's own reading is correct during "
        "training, where no such event exists"
    ),
    "straightness": (
        "displacement / path_length per episode, then averaged. 1.0 is a straight run, "
        "0.0 is a closed loop"
    ),
    "commanded_path": (
        "integral of ||command_xy|| over the episode; the length the command asked for, "
        "and the denominator of every efficiency here"
    ),
    "path_efficiency": (
        "path_length / commanded_path. 1.0 means the robot kept up with the commanded "
        "speed, whatever direction it went"
    ),
    "displacement_efficiency": (
        "displacement / commanded_path. This is the quantity the original protocol "
        "brief called travel efficiency; it is kept because earlier readings used it, "
        "and it inherits displacement's circling blindness"
    ),
    "command_progress": (
        "integral of (body-frame planar velocity . command_xy) / ||command_xy||; signed "
        "progress along the direction the reward actually asks for. Negative means the "
        "robot moved against its command"
    ),
    "command_progress_efficiency": (
        "command_progress / commanded_path. 1.0 means every commanded metre was walked "
        "in the commanded direction"
    ),
    "travel_episodes": (
        "episodes whose commanded path cleared the floor and therefore contributed to "
        "the four efficiencies; standing-command episodes are excluded, not zeroed"
    ),
    "first_step": (
        "path_length starts accumulating at the second policy step, because the first "
        "has no predecessor to difference against -- at most 0.02 s of path is missing"
    ),
}

__all__ = [
    "Any",
    "DEFAULT_STRATIFIED_ROWS",
    "DIFFICULTY_INDEPENDENT",
    "DIFFICULTY_PARAMETERS",
    "MIN_COMMANDED_PATH_M",
    "STRATIFIED_EVALUATION_PROFILE",
    "TRAIN_TERRAIN_ROWS",
    "TRAVEL_METRIC_DEFINITIONS",
    "_linear",
    "_scalar_fields",
    "efficiency",
    "math",
    "resolve_sub_terrain",
    "resolve_sub_terrains",
    "straightness",
    "stratified_difficulty_band",
    "validate_stratified_rows",
]
