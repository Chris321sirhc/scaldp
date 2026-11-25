"""Scope: evaluation.routed_stratified; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

`stratified_v2` on a routed run's own mixed grid, post hoc (H-E51, H-E55; hub brief BV).

A routed Candidate-A run trains and evaluates on one mixed-family grid
(`build_routed_mixed_env`). The bridged conditions build per-task play grids that carry
no oracle, so a routed config refuses them (`trudi/config.py`, `_validate_routed_mixed_task`)
and the in-training evaluation stays the row-blind routed pass. This module is the
post-hoc half only: it measures one curriculum row at a time on the SAME grid the run
trained on, and stamps every episode with the tile it started on.

What differs from the specialist `stratified_v2`, and why:

* **The grid.** The specialist condition rebuilds a 5x5 play grid with the difficulty
  band pinned. The mixed grid keeps the generator's column curriculum on, because that is
  what makes each column one terrain type, so a row is selected by pinning every
  environment's start tile instead: row `r`, columns spread round-robin over the whole
  grid. mjlab draws tile difficulty `(r + U[0,1)) / num_rows` over `difficulty_range`,
  which is the same band `stratified_difficulty_band(r, ...)` reports.
* **The env config.** It is the routed run's own evaluation env (training config, row
  promotion off), not the play config. Observation noise, command ranges and events are
  whatever the run trained under; the condition identity records what was resolved.
* **The policies.** One evaluator, two policy kinds: a diffusion student under ODE or
  SDE, and the oracle router over the run's frozen PPO experts. Both go through the same
  runner path, so the condition fingerprint matches apart from the policy.

Nothing here runs during training. `CTrudiMjlabRunner._evaluate_single` refuses a routed
row unless the runner was explicitly opened for post-hoc evaluation.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch

from scaldp.envs.stratified import (
    TRAVEL_METRIC_DEFINITIONS,
    efficiency,
    resolve_sub_terrains,
    stratified_difficulty_band,
    straightness,
)
from scaldp.envs.terrain import TerrainColumn


ROUTED_STRATIFIED_PROFILE = "routed_stratified_v2"

# The runner attribute that opens the post-hoc path. Set only by
# scripts/eval_routed_stratified.py; a training runner never carries it.
POSTHOC_ATTRIBUTE = "_routed_posthoc_stratified"

# Per-episode fields the stamp adds to `episodes_detail`.
STAMP_FIELDS = ("terrain_row", "terrain_column", "family", "sub_terrain")

EXPERT_ACTION_MODES = ("unclipped", "box")


def row_tile_assignment(
    row: int, episodes: int, num_rows: int, num_cols: int
) -> tuple[list[int], list[int]]:
    """One start tile per environment: row `row`, columns round-robin over the grid.

    Environment `i` starts on column `i % num_cols`, so every column gets
    `episodes // num_cols` episodes and the first `episodes % num_cols` columns one more.
    Fewer episodes than columns would leave a family unmeasured, so that is refused.
    """
    if type(row) is not int or not 0 <= row < num_rows:
        raise ValueError(f"terrain row {row!r} outside the grid 0..{num_rows - 1}")
    if episodes < num_cols:
        raise ValueError(
            f"{episodes} episodes cannot cover the {num_cols} columns of the mixed grid"
        )
    return [row] * episodes, [index % num_cols for index in range(episodes)]


def episode_stamps(
    column_map: Sequence[TerrainColumn], rows: Sequence[int], columns: Sequence[int]
) -> dict[str, list[Any]]:
    """The per-episode start-tile record, written into `episodes_detail` as is."""
    if len(rows) != len(columns):
        raise ValueError("rows and columns must name one tile per episode")
    by_column = {entry.column: entry for entry in column_map}
    missing = sorted({int(column) for column in columns} - set(by_column))
    if missing:
        raise ValueError(f"columns {missing} are not in the column map")
    return {
        "terrain_row": [int(row) for row in rows],
        "terrain_column": [int(column) for column in columns],
        "family": [by_column[int(column)].family for column in columns],
        "sub_terrain": [by_column[int(column)].sub_terrain for column in columns],
    }


def _finite(values: Sequence[float]) -> list[float]:
    return [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]


def _mean_or_none(values: Sequence[float]) -> float | None:
    usable = _finite(values)
    return float(sum(usable) / len(usable)) if usable else None


def _tensor(values: Sequence[float]) -> torch.Tensor:
    # The runner's own dtype (torch.tensor of Python floats, float32), so a summary over
    # a whole row reproduces the row aggregate to the bit.
    return torch.tensor([float(value) for value in values])


def summarize_episodes(
    detail: Mapping[str, Any], indices: Sequence[int]
) -> dict[str, Any]:
    """The `stratified_v2` row metrics over a subset of one row's episodes.

    Same definitions as `CTrudiMjlabRunner._evaluate_single`: population sd, fall rate
    over all episodes, the three efficiencies and straightness per episode with NaN
    (standing command) excluded, not zeroed. Over all of a row's indices this reproduces
    the row's own aggregate; `tests/test_routed_stratified.py` pins that.
    """
    picked = [int(index) for index in indices]
    if not picked:
        raise ValueError("cannot summarize an empty episode subset")

    def take(field: str) -> list[Any] | None:
        values = detail.get(field)
        return None if values is None else [values[index] for index in picked]

    returns = take("return")
    lengths = take("length")
    terminated = take("terminated")
    fell = take("fell")
    err_xy = take("velocity_error_xy")
    err_yaw = take("velocity_error_yaw")
    walked = take("path_length")
    displacement = take("displacement")
    commanded = take("commanded_path")
    progress = take("command_progress")
    assert returns is not None and lengths is not None and terminated is not None
    count = len(picked)
    summary: dict[str, Any] = {
        "episodes": count,
        "return_mean": float(_tensor(returns).mean()),
        "return_std": float(_tensor(returns).std(unbiased=False)),
        "episode_length_mean": float(_tensor(lengths).mean()),
        "terminated_fraction": sum(terminated) / count,
        "fall_rate": (sum(fell) / count) if fell is not None else None,
        "velocity_tracking_error_mean": _mean_or_none(err_xy)
        if err_xy is not None
        else None,
        "velocity_tracking_error_yaw_mean": _mean_or_none(err_yaw)
        if err_yaw is not None
        else None,
    }
    if (
        walked is not None
        and displacement is not None
        and commanded is not None
        and progress is not None
    ):
        path_eff = [efficiency(value, base) for value, base in zip(walked, commanded)]
        summary.update(
            {
                "path_length_mean": float(_tensor(walked).mean()),
                "displacement_mean": float(_tensor(displacement).mean()),
                "straightness_mean": _mean_or_none(
                    [straightness(d, w) for d, w in zip(displacement, walked)]
                ),
                "commanded_path_mean": float(sum(commanded) / count),
                "path_efficiency_mean": _mean_or_none(path_eff),
                "displacement_efficiency_mean": _mean_or_none(
                    [
                        efficiency(value, base)
                        for value, base in zip(displacement, commanded)
                    ]
                ),
                "command_progress_mean": float(sum(progress) / count),
                "command_progress_efficiency_mean": _mean_or_none(
                    [
                        efficiency(value, base)
                        for value, base in zip(progress, commanded)
                    ]
                ),
                "travel_episodes": sum(1 for value in path_eff if value == value),
            }
        )
    return summary


def family_summaries(
    detail: Mapping[str, Any], families: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """`summarize_episodes` per start-tile family, in label order."""
    stamped = detail.get("family")
    if stamped is None:
        raise ValueError("episodes_detail carries no family stamp")
    result: dict[str, dict[str, Any]] = {}
    for family in families:
        indices = [index for index, value in enumerate(stamped) if value == family]
        if not indices:
            raise ValueError(f"no episode started on family {family!r}")
        result[family] = summarize_episodes(detail, indices)
    return result


def routed_row_metadata(
    *,
    row: int,
    num_rows: int,
    column_map: Sequence[TerrainColumn],
    sub_terrains: Mapping[str, Any],
    difficulty_range: tuple[float, float],
    families: Sequence[str],
) -> dict[str, Any]:
    """What a routed row resolves to: the band, the columns, and each family's terrain."""
    band = stratified_difficulty_band(int(row), tuple(difficulty_range), int(num_rows))
    return {
        "evaluation_config": ROUTED_STRATIFIED_PROFILE,
        "terrain_source": "routed_mixed_grid",
        "terrain_row": int(row),
        "terrain_grid_rows": int(num_rows),
        "terrain_difficulty_axis": [float(value) for value in difficulty_range],
        "difficulty_range": list(band),
        "difficulty_source": "terrain_row",
        "difficulty_sampling": "uniform_per_tile_within_band",
        "grid_shape": [int(num_rows), len(column_map)],
        "tile_assignment": "row pinned; environment i starts on column i % num_cols",
        "terrain_curriculum": True,
        "terrain_levels_curriculum": False,
        "families": list(families),
        "column_map": [
            {
                "column": entry.column,
                "sub_terrain": entry.sub_terrain,
                "family": entry.family,
            }
            for entry in column_map
        ],
        "sub_terrains": resolve_sub_terrains(dict(sub_terrains), band),
        "travel_metric_definitions": dict(TRAVEL_METRIC_DEFINITIONS),
    }


class OracleRouterActor:
    """The run's frozen PPO experts behind the actor interface `_evaluate_single` calls.

    Each step, every environment is routed to the expert of the family under its root
    link right now -- `MixedFamilyEnv.terrain_labels()`, the KD trainer's own oracle --
    so each expert acts on its own family's columns and hands over at a column boundary
    exactly as the KD target does. The label is the oracle's clamped one: off the grid's
    side edge it is the nearest column's family, which is what the KD target uses too
    (KD masks those steps; an evaluation has to act).

    `mode="box"` clamps the expert's output into the student's own action box
    `b +- c` (`diffusion.action_bounds`), the support the diffusion actor cannot leave;
    `"unclipped"` is the artifact as trained. The ratified Go2 experts were selected under
    a +-1 clip, which is neither of these; this evaluator does not use it.
    """

    def __init__(
        self,
        router: Any,
        *,
        mode: str,
        lower: torch.Tensor | None = None,
        upper: torch.Tensor | None = None,
    ) -> None:
        if mode not in EXPERT_ACTION_MODES:
            raise ValueError(
                f"expert action mode must be one of {EXPERT_ACTION_MODES}, got {mode!r}"
            )
        if mode == "box" and (lower is None or upper is None):
            raise ValueError("box mode needs the student's action box")
        self.router = router
        self.mode = mode
        self.lower = lower
        self.upper = upper
        self._env: Any = None
        self.reset_stats()

    def bind_evaluation_env(self, env: Any) -> None:
        if not callable(getattr(env, "terrain_labels", None)):
            raise ValueError(
                "the oracle router needs the mixed-family env and its oracle"
            )
        oracle = getattr(env, "oracle", None)
        if oracle is not None and tuple(oracle.families) != tuple(self.router.families):
            raise ValueError(
                f"oracle labels {list(oracle.families)} but the experts are {list(self.router.families)}"
            )
        self._env = env

    def reset_stats(self) -> None:
        self.steps = 0
        self.env_steps = 0
        self.off_grid_env_steps = 0
        self.max_abs_action = 0.0
        self.nonfinite_steps = 0
        self.clipped_fraction_sum = 0.0
        self.family_env_steps = {
            family: 0 for family in getattr(self.router, "families", ())
        }

    def sample(
        self, observation: torch.Tensor, sampler: Any = None, generator: Any = None
    ) -> torch.Tensor:
        del sampler, generator  # a PPO actor is deterministic
        if self._env is None:
            raise RuntimeError(
                "bind_evaluation_env must run before the oracle router acts"
            )
        batch = self._env.terrain_labels()
        labels = batch.labels.to(observation.device)
        action = self.router.deterministic_targets(observation, labels)
        self.steps += 1
        self.env_steps += int(labels.numel())
        self.off_grid_env_steps += int((~batch.valid).sum())
        for index, family in enumerate(self.router.families):
            self.family_env_steps[family] += int((labels == index).sum())
        if not torch.isfinite(action).all():
            self.nonfinite_steps += 1
            action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        self.max_abs_action = max(self.max_abs_action, float(action.abs().max()))
        if self.mode == "box":
            assert self.lower is not None and self.upper is not None
            lower = self.lower.to(action.device)
            upper = self.upper.to(action.device)
            outside = (action < lower) | (action > upper)
            self.clipped_fraction_sum += float(outside.float().mean())
            action = torch.max(torch.min(action, upper), lower)
        return action

    def stats(self) -> dict[str, Any]:
        return {
            "expert_action_mode": self.mode,
            "policy_steps": self.steps,
            "max_abs_action": self.max_abs_action,
            "nonfinite_steps": self.nonfinite_steps,
            "off_grid_env_step_fraction": (
                self.off_grid_env_steps / self.env_steps if self.env_steps else None
            ),
            "routed_env_step_fraction": {
                family: (count / self.env_steps if self.env_steps else None)
                for family, count in self.family_env_steps.items()
            },
            "box_clipped_coordinate_fraction": (
                self.clipped_fraction_sum / self.steps
                if self.mode == "box" and self.steps
                else None
            ),
        }


class OracleRouterTrainer:
    """Stand-in for the trainer, covering only what `_evaluate_single` reads."""

    def __init__(self, actor: OracleRouterActor, guided_settings: Any) -> None:
        self.actor = actor
        self.guided_settings = guided_settings
        self.global_transitions = 0
        self.iteration = 0

    @staticmethod
    def actor_normalizer(raw: torch.Tensor) -> torch.Tensor:
        # FrozenPpoTeacher normalizes internally; a second pass would push it off its
        # own input distribution (the eval_ppo_reference.py rule).
        return raw


class SinglePpoActor:
    """One frozen PPO policy behind the actor interface `_evaluate_single` calls.

    The single-policy arm of the routed stratified evaluator (hub brief CQ,
    2026-10-03): no routing and no per-family expert, one checkpoint acts on every
    family and row. Actions are the deterministic mean, the artifact as trained --
    there is no clip mode here, and the guided settings that reach the trainer
    describe the ENVIRONMENT's routing (which family tile each env sits on), not
    the policy: the actor never reads the labels.
    """

    def __init__(self, teacher: Any) -> None:
        self.teacher = teacher
        self.reset_stats()

    def reset_stats(self) -> None:
        self.steps = 0
        self.max_abs_action = 0.0
        self.nonfinite_steps = 0

    def sample(
        self, observation: torch.Tensor, sampler: Any = None, generator: Any = None
    ) -> torch.Tensor:
        del sampler, generator  # a PPO actor is deterministic
        action = self.teacher(observation)
        self.steps += 1
        self.max_abs_action = max(self.max_abs_action, float(action.abs().max()))
        if not torch.isfinite(action).all():
            self.nonfinite_steps += 1
            action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        return action

    def stats(self) -> dict[str, Any]:
        return {
            "policy_steps": self.steps,
            "max_abs_action": self.max_abs_action,
            "nonfinite_steps": self.nonfinite_steps,
        }


class SinglePpoTrainer:
    """Stand-in for the trainer under `--policy ppo`, covering what `_evaluate_single` reads.

    It carries the protocol's guided settings so the runner builds the same routed
    mixed grid the student and experts cells score on; the actor itself is family-blind.
    """

    def __init__(self, actor: SinglePpoActor, guided_settings: Any) -> None:
        self.actor = actor
        self.guided_settings = guided_settings
        self.global_transitions = 0
        self.iteration = 0

    @staticmethod
    def actor_normalizer(raw: torch.Tensor) -> torch.Tensor:
        # FrozenPpoTeacher normalizes internally; a second pass would push it off its
        # own input distribution (the eval_ppo_reference.py rule).
        return raw


def json_safe(value: Any) -> Any:
    """Non-finite floats become null (logging authority v2, disk mirrors)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


# Amendment 1 (Chris, 2026-10-01): matched comparison clips. Every policy gets the same
# tile, start pose, command and seed, so the clips differ in the policy and nothing else.
CLIP_COMMAND = (0.5, 0.0, 0.0)


def clip_column(
    column_map: Sequence[TerrainColumn],
    family: str,
    sub_terrains: Mapping[str, Any] | None = None,
) -> int:
    """Select a family column, preferring a flat uphill approach for slopes."""
    columns = [entry.column for entry in column_map if entry.family == family]
    if family == "slopes" and sub_terrains is not None:
        # The inverted tile's bottom platform is wide enough for a level,
        # stationary neutral pose; the 0.25 m outer border is not.
        inverted = [
            entry.column
            for entry in column_map
            if entry.family == family
            and bool(getattr(sub_terrains[entry.sub_terrain], "inverted", False))
        ]
        if inverted:
            return inverted[(len(inverted) - 1) // 2]
    if not columns:
        raise ValueError(f"no column serves family {family!r}")
    return columns[len(columns) // 2]


def clip_filename(family: str, row: int, policy: str) -> str:
    return f"{family}-row{int(row)}-{policy}.mp4"


# The clip path's clean profile (`trudi.media.video.apply_clean_clip_disturbances`) minus one
# term: it also pops `reset_robot_joints`, which on the Go2 leaves a start pose that trips
# `illegal_contact` on every step (local smoke, 2026-10-01: stairs/slopes row 0 and
# slopes row 9 reset each step; with the term kept, none did). The joint draw stays, and
# `record_matched_clips` reseeds torch before every clip reset so each policy gets the
# same draw.
CLIP_REMOVED_EVENTS = ("push_robot", "foot_friction", "encoder_bias", "base_com")


def configure_clip_env(
    width: int, height: int, command: tuple[float, float, float] = CLIP_COMMAND
):
    """Clean disturbances except the joint reset, one fixed command, the clip size."""

    def configure(config: Any) -> None:
        for event_name in CLIP_REMOVED_EVENTS:
            config.events.pop(event_name, None)
        reset_base = config.events.get("reset_base")
        if reset_base is not None:
            pose_range = reset_base.params["pose_range"]
            for axis in ("x", "y", "yaw"):
                pose_range[axis] = (0.0, 0.0)
        twist = config.commands["twist"]
        twist.ranges.lin_vel_x = (float(command[0]), float(command[0]))
        twist.ranges.lin_vel_y = (float(command[1]), float(command[1]))
        twist.ranges.ang_vel_z = (float(command[2]), float(command[2]))
        twist.ranges.heading = None
        twist.heading_command = False
        twist.rel_standing_envs = 0.0
        twist.rel_heading_envs = 0.0
        twist.resampling_time_range = (1.0e9, 1.0e9)
        if hasattr(twist, "init_velocity_prob"):
            twist.init_velocity_prob = 0.0
        config.viewer.width, config.viewer.height = int(width), int(height)
        twist.debug_vis = False
        for sensor in getattr(getattr(config, "scene", None), "sensors", ()):
            if hasattr(sensor, "debug_vis"):
                sensor.debug_vis = False
        config.viewer.azimuth = 135.0
        config.viewer.elevation = -22.0
        config.viewer.distance = 4.0
        config.viewer.entity_name = "robot"
        if hasattr(config.viewer, "OriginType"):
            config.viewer.origin_type = config.viewer.OriginType.ASSET_ROOT

    return configure


@torch.no_grad()
def record_matched_clips(
    trainer: Any,
    config: dict[str, Any],
    device: str,
    output_dir: Any,
    *,
    policy: str,
    rows: Sequence[int],
    sampler: str = "ode",
    seconds: float = 10.0,
    fps: float = 30,
    families: Sequence[str] | None = None,
    rough_row: int | None = None,
    width: int = 960,
    height: int = 540,
) -> list[dict[str, Any]]:
    """One continuous obstacle approach per selected family and row.

    The env is the routed run's own mixed grid (`build_routed_mixed_env`), row promotion
    off, re-pinned to the clip's tile and reset before each clip. The diffusion
    generator is reseeded per clip from `diffusion.deployment_seed`, so a student's
    clip does not depend on which clips ran before it. Episodes that end inside the
    horizon hold the last pre-terminal frame; resets never count as crossing.
    """
    import json
    from pathlib import Path

    import imageio.v2 as imageio
    import numpy as np
    import mujoco

    from scaldp.media.crossing import (
        capture_clock,
        crossing_route,
        crossing_evidence,
        slope_spawn,
    )
    from scaldp.envs.mjlab import _pin_terrain_tiles
    from scaldp.envs.builders import build_routed_mixed_env
    from scaldp.media.video import (
        _burn_deployment_label,
        _patch_large_renderer,
        _render_rgb,
    )

    _patch_large_renderer()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["evaluation"]["terrain_seed"])
    deployment_seed = int((config.get("diffusion") or {}).get("deployment_seed", 0))
    env = build_routed_mixed_env(
        config,
        1,
        str(device),
        seed,
        terrain_levels_curriculum=False,
        render_mode="rgb_array",
        configure_env_cfg=configure_clip_env(width, height),
    )
    records: list[dict[str, Any]] = []
    try:
        bind = getattr(trainer.actor, "bind_evaluation_env", None)
        if callable(bind):
            bind(env)
        step_dt = float(env.env.step_dt)
        clock = capture_clock(seconds, step_dt, fps)
        steps, stride = clock["steps"], clock["stride"]
        generator_cfg = env.env.cfg.scene.terrain.terrain_generator
        observation_manager = env.env.observation_manager
        names = observation_manager.active_terms["actor"]
        dims = observation_manager.group_obs_term_dim["actor"]
        command_index = names.index("command")
        command_offset = sum(math.prod(shape) for shape in dims[:command_index])
        twist_term = env.env.command_manager.get_term("twist")
        selected_families = (
            list(families) if families is not None else list(env.oracle.families)
        )
        if set(selected_families) - set(env.oracle.families):
            raise ValueError("clip family is outside the routed grid")
        for family in selected_families:
            column = clip_column(env.column_map, family, generator_cfg.sub_terrains)
            sub_name = env.column_map[column].sub_terrain
            route = crossing_route(
                family, generator_cfg.sub_terrains[sub_name], generator_cfg.size
            )
            family_rows = (
                [rough_row] if family == "rough" and rough_row is not None else rows
            )
            for row in family_rows:
                _pin_terrain_tiles(env.env, [int(row)], [column])
                origin = env.env.scene.terrain.env_origins[0].detach().cpu().tolist()
                # Raycast the actual generated tile (including its sampled row difficulty),
                # so off-centre starts never inherit the top/pit's spawn height.
                model = env.env.sim.mj_model
                ray_data = mujoco.MjData(model)
                mujoco.mj_forward(model, ray_data)
                ray_from = np.array(
                    [origin[0] + route["start_xy"][0], origin[1], origin[2] + 20.0]
                )
                geom_id = np.array([-1], dtype=np.int32)
                distance = mujoco.mj_ray(
                    model,
                    ray_data,
                    ray_from,
                    np.array([0.0, 0.0, -1.0]),
                    None,
                    1,
                    -1,
                    geom_id,
                )
                if distance < 0:
                    raise RuntimeError("no terrain beneath the clip start")
                ground_z = float(ray_from[2] - distance)
                spawn = {"pitch": 0.0, "z": ground_z - origin[2]}
                if family == "slopes" and not route.get("level_platform_start", False):
                    # Sample the generated surface, not the row band's midpoint.
                    # Level feet on a steep face caused illegal contact at step 1
                    # for all three policies in the first KIT set.
                    heights = []
                    for offset in (-0.15, 0.15):
                        probe = ray_from.copy()
                        probe[0] += offset
                        ray = mujoco.mj_ray(
                            model,
                            ray_data,
                            probe,
                            np.array([0.0, 0.0, -1.0]),
                            None,
                            1,
                            -1,
                            geom_id,
                        )
                        if ray < 0:
                            raise RuntimeError("no terrain beneath slope tangent probe")
                        heights.append(float(probe[2] - ray))
                    default_height = float(
                        env.env.scene["robot"].data.default_root_state[0, 2]
                    )
                    spawn = slope_spawn(
                        ground_z,
                        origin[2],
                        default_height,
                        (heights[1] - heights[0]) / 0.3,
                    )
                reset_cfg = env.env.event_manager.get_term_cfg("reset_base")
                pose_range = reset_cfg.params["pose_range"]
                for axis, value in zip(
                    ("x", "y", "z", "yaw"),
                    (*route["start_xy"], spawn["z"], route["yaw"]),
                ):
                    pose_range[axis] = (value, value)
                pose_range["pitch"] = (spawn["pitch"], spawn["pitch"])
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                actor_raw, _ = env.reset()
                actual_start = (
                    env.env.scene["robot"]
                    .data.root_link_pos_w[0]
                    .detach()
                    .cpu()
                    .tolist()
                )
                expected_xy = [origin[0] + route["start_xy"][0], origin[1]]
                if any(abs(actual_start[i] - expected_xy[i]) > 1e-4 for i in (0, 1)):
                    raise RuntimeError(
                        f"clip reset missed route start: {actual_start} vs {expected_xy}"
                    )
                expected_z = (
                    origin[2]
                    + float(env.env.scene["robot"].data.default_root_state[0, 2])
                    + spawn["z"]
                )
                if abs(actual_start[2] - expected_z) > 1e-4:
                    raise RuntimeError(
                        f"clip reset missed terrain-normal height: {actual_start[2]} vs {expected_z}"
                    )
                generator = torch.Generator(device=env.device).manual_seed(
                    deployment_seed
                )
                path = output_dir / clip_filename(family, int(row), policy)
                episode_ends: list[dict[str, Any]] = []
                trace: list[dict[str, Any]] = []
                frames = 0
                ended = False
                last_frame = None
                label = (
                    f"{policy}  {family} row {row}",
                    f"col {column}  cmd vx {CLIP_COMMAND[0]:.1f}",
                )
                with imageio.get_writer(
                    path, fps=clock["fps"], macro_block_size=1
                ) as writer:
                    for step in range(steps):
                        if not ended:
                            pos = (
                                env.env.scene["robot"]
                                .data.root_link_pos_w[0]
                                .detach()
                                .cpu()
                                .tolist()
                            )
                            live_command = (
                                env.env.command_manager.get_command("twist")[0]
                                .detach()
                                .cpu()
                                .tolist()
                            )
                            if any(
                                abs(a - b) > 1e-6
                                for a, b in zip(live_command, CLIP_COMMAND)
                            ):
                                raise RuntimeError(
                                    f"clip command changed: {live_command}"
                                )
                            if bool(twist_term.is_standing_env[0]) or bool(
                                twist_term.is_heading_env[0]
                            ):
                                raise RuntimeError(
                                    "clip command marked standing or heading"
                                )
                            observed_command = (
                                actor_raw[0, command_offset : command_offset + 3]
                                .detach()
                                .cpu()
                                .tolist()
                            )
                            if any(
                                abs(a - b) > 1e-6
                                for a, b in zip(observed_command, CLIP_COMMAND)
                            ):
                                raise RuntimeError(
                                    f"expert/student observation missed pinned command: {observed_command}"
                                )
                            trace.append(
                                dict(
                                    seconds=step * step_dt,
                                    root_z=pos[2],
                                    command=live_command,
                                    root_quaternion_wxyz=env.env.scene["robot"]
                                    .data.root_link_quat_w[0]
                                    .detach()
                                    .cpu()
                                    .tolist(),
                                    tile_x=pos[0] - origin[0],
                                    tile_y=pos[1] - origin[1],
                                    distance_along_heading=pos[0]
                                    - origin[0]
                                    - route["start_xy"][0],
                                )
                            )
                            if step % stride == 0:
                                last_frame = _burn_deployment_label(
                                    _render_rgb(env, np), label
                                )
                        if step % stride == 0:
                            writer.append_data(last_frame)
                            frames += 1
                        if ended:
                            continue
                        action = trainer.actor.sample(
                            trainer.actor_normalizer(actor_raw),
                            sampler=sampler,
                            generator=generator,
                        )
                        actor_raw, _, _, terminated, truncated, step_info = env.step(
                            action
                        )
                        if bool(terminated[0]) or bool(truncated[0]):
                            ended = True
                            episode_ends.append(
                                {
                                    "step": step + 1,
                                    "terminated": bool(terminated[0]),
                                    "truncated": bool(truncated[0]),
                                    "terms": {
                                        key: float(value)
                                        for key, value in step_info.get(
                                            "log", {}
                                        ).items()
                                        if "Termination" in key or "termination" in key
                                    },
                                }
                            )
                if frames == 0:
                    raise RuntimeError(f"no frames recorded for {path.name}")
                record = {
                    "path": path.name,
                    "policy": policy,
                    "family": family,
                    "terrain_row": int(row),
                    "terrain_column": int(column),
                    "sampler": sampler,
                    "command": list(CLIP_COMMAND),
                    "environment_seed": seed,
                    "deployment_seed": deployment_seed,
                    "seconds": clock["seconds"],
                    "fps": clock["fps"],
                    "capture_clock": clock,
                    "route": route,
                    "ground_z": ground_z,
                    "spawn": spawn,
                    "root_trace": trace,
                    "crossing": crossing_evidence(route, trace),
                    "end_behavior": "hold last pre-terminal frame; never join progress across resets",
                    "held_seconds": (steps - episode_ends[0]["step"]) * step_dt
                    if episode_ends
                    else 0.0,
                    "schema_version": "trudi-obstacle-crossing-media/v1",
                    "profile": "obstacle-crossing",
                    "task_id": config["task_id"],
                    "row": int(row),
                    "column": int(column),
                    "resolved_terrain": resolve_sub_terrains(
                        {sub_name: generator_cfg.sub_terrains[sub_name]},
                        stratified_difficulty_band(
                            int(row),
                            tuple(generator_cfg.difficulty_range),
                            int(generator_cfg.num_rows),
                        ),
                    ),
                    "seeds": {"environment": seed, "policy": deployment_seed},
                    "observation_mode": "run actor observations; configured observation noise retained",
                    "removed_disturbances": list(CLIP_REMOVED_EVENTS),
                    "retained_disturbances": [
                        "reset_robot_joints",
                        "actor observation noise",
                    ],
                    "termination": episode_ends[0] if episode_ends else None,
                    "episode_length": episode_ends[0]["step"]
                    if episode_ends
                    else steps,
                    "media_key": None,
                    "capture_iteration": int(getattr(trainer, "iteration", 0)),
                    "capture_transitions": int(
                        getattr(trainer, "global_transitions", 0)
                    ),
                    "camera": {
                        "azimuth": 135,
                        "elevation": -22,
                        "distance": 4,
                        "tracking": "robot root",
                    },
                    "sub_terrain": sub_name,
                    "rough_row_reason": "row 6 represents the nontrivial rough surface in one group"
                    if family == "rough" and rough_row is not None
                    else None,
                    "frames": frames,
                    "episode_ends": episode_ends,
                    "disturbances": (
                        f"removed {list(CLIP_REMOVED_EVENTS)}; reset_base pose derived from terrain route and ground ray; "
                        "reset_robot_joints kept, torch reseeded before the reset"
                    ),
                    "evidence_role": "qualitative_only",
                }
                path.with_suffix(".json").write_text(
                    json.dumps(record, indent=2, sort_keys=True) + "\n"
                )
                records.append(record)
    finally:
        env.close()
    return records


__all__ = [
    "Any",
    "CLIP_COMMAND",
    "CLIP_REMOVED_EVENTS",
    "EXPERT_ACTION_MODES",
    "Mapping",
    "OracleRouterActor",
    "OracleRouterTrainer",
    "POSTHOC_ATTRIBUTE",
    "ROUTED_STRATIFIED_PROFILE",
    "STAMP_FIELDS",
    "Sequence",
    "SinglePpoActor",
    "SinglePpoTrainer",
    "TRAVEL_METRIC_DEFINITIONS",
    "TerrainColumn",
    "_finite",
    "_mean_or_none",
    "_tensor",
    "clip_column",
    "clip_filename",
    "configure_clip_env",
    "efficiency",
    "episode_stamps",
    "family_summaries",
    "json_safe",
    "math",
    "record_matched_clips",
    "resolve_sub_terrains",
    "routed_row_metadata",
    "row_tile_assignment",
    "straightness",
    "stratified_difficulty_band",
    "summarize_episodes",
    "torch",
]
