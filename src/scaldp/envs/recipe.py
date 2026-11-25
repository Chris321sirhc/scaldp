"""Scope: Complete preconstruction recipes; composes task factories, rewards and actions.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations
import copy
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any, Callable
import torch
from scaldp.envs.stratified import (
    STRATIFIED_EVALUATION_PROFILE,
    TRAIN_TERRAIN_ROWS,
    TRAVEL_METRIC_DEFINITIONS,
    resolve_sub_terrains,
    stratified_difficulty_band,
)

D1_SLOPES_TASK = "Unitree-G1-Slopes"
D1_BASELINE_DIFFICULTY_RANGE = (0.0, 1.0)
D1_DIFFICULTY_RANGE = (0.0, 0.6)


# The G1 contract, and the control rate every G1 run was trained at. They stay the
# named G1 values the runner's stub fallback reads; the constructor defaults below
# are the task registry instead, so a caller that names nothing gets its task's own
# row and a mismatch stays LOUD (H-E27 Phase B). The evaluation-profile lock reads
# the registry row's `supports_bridged_eval` (H-E27 Phase C). P9 needed a second
# task through this adapter (Ant-Flat is (48, 48, 8) at 60 Hz), and the point of
# the checks is that a mismatch is LOUD, not that these particular numbers are
# magic.
G1_CONTRACT = (285, 300, 29)
G1_STEP_DT = 0.02


# A profile fixes two things: the environment it builds, and the sampler it is scored
# under. `sde_headline` builds the same environment as `play_headline` and differs only
# in the sampler, which is the comparison the reference makes and we never did -- it
# logs the stochastic SDE as its headline `eval/episode_return` and the deterministic
# ODE beside it as `eval/episode_return_ode_100`
# (`paper-repro/vendor/trudi-b564c531/src/torchrl/reppo_dime_rev_kl.py:1399-1440`).
# Reporting only the ODE reports only the greedier of the two.
#
# `stratified_v2` builds the same environment as `play_headline` under the same ODE
# sampler, and differs in two things only: it pins the difficulty band to one curriculum
# row instead of spreading it over the whole axis, and it reports travel. It is
# ADDITIVE -- the three conditions above keep emitting byte-identical numbers, so every
# claim already made from them stays citable and comparable to the reference.
EVALUATION_PROFILES = (
    "play_headline",
    "training_bridge",
    "sde_headline",
    STRATIFIED_EVALUATION_PROFILE,
)
PLAY_EVALUATION_PROFILES = (
    "play_headline",
    "sde_headline",
    STRATIFIED_EVALUATION_PROFILE,
)
EVALUATION_PROFILE_SAMPLERS = {
    "play_headline": "ode",
    "training_bridge": "ode",
    "sde_headline": "sde",
    STRATIFIED_EVALUATION_PROFILE: "ode",
}
# Registry short names used by the v2 evaluation publisher.
EVALUATION_CONDITION_NAMESPACES = {
    "play_headline": "play",
    "training_bridge": "bridge",
    "sde_headline": "sde",
    STRATIFIED_EVALUATION_PROFILE: "stratified",
}
EVALUATION_MAX_EPISODE_STEPS = 1000


@dataclass(frozen=True)
class MjlabRecipe:
    config: Any
    spec: Any
    expected_contract: tuple[int, int, int]
    expected_step_dt: float
    evaluation_profile: str | None
    stratified_row: int | None
    stratified_base_range: tuple[float, float] | None
    qualitative: bool
    profile_spec: Any
    requested_row: int | None
    requested_column: int | None
    monitor_tiles: bool


def configure_scan_teacher_input(
    env_cfg: Any, teacher_task_id: str = "Unitree-Go2-Rough-G1Cmd"
) -> None:
    """Copy a native scan actor and its sensor without changing student inputs.

    The depth critic already has a forward scan with a different ray grid.
    Give a conflicting teacher sensor its own name and rewrite only the copied
    teacher term. Admission compares the aliased recipe with the native source.
    """
    from mjlab.tasks.registry import load_env_cfg
    from scaldp.tasks import get_task_spec

    spec = get_task_spec(teacher_task_id)
    if spec.robot != "go2" or spec.actor_obs_dim not in (234, 388):
        raise ValueError("scan teacher task must declare a Go2 234-D or 388-D actor")
    native = load_env_cfg(teacher_task_id, play=False)
    group = copy.deepcopy(native.observations["actor"])
    sensor_name = group.terms["height_scan"].params["sensor_name"]
    source = next(s for s in native.scene.sensors if s.name == sensor_name)
    from scaldp.observations.contracts import facts

    sensors = list(env_cfg.scene.sensors or ())
    existing = next((s for s in sensors if s.name == sensor_name), None)
    if existing is None:
        sensors.append(copy.deepcopy(source))
    elif facts(existing) != facts(source):
        sensor = copy.deepcopy(source)
        sensor.name = "teacher_" + sensor_name
        if any(s.name == sensor.name for s in sensors):
            raise ValueError("scan teacher sensor alias already exists")
        group.terms["height_scan"].params["sensor_name"] = sensor.name
        sensors.append(sensor)
    env_cfg.scene.sensors = tuple(sensors)
    env_cfg.observations["teacher_scan"] = group


class _FrozenList(list):
    """Read-only list retaining list-shaped config validation semantics."""

    def _immutable(self, *args, **kwargs):
        raise TypeError("frozen environment recipe input")

    __setitem__ = __delitem__ = append = extend = insert = pop = remove = clear = (
        sort
    ) = reverse = __iadd__ = __imul__ = _immutable

    def __deepcopy__(self, memo):
        return self


def freeze_config(value):
    """Snapshot config containers; caller writes cannot change recipe inputs."""
    from collections.abc import Mapping
    from types import MappingProxyType

    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: freeze_config(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return _FrozenList(freeze_config(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze_config(item) for item in value)
    return copy.deepcopy(value)


def _resolve_expected(
    task_id: str,
    expected_contract: tuple[int, int, int] | None,
    expected_step_dt: float | None,
) -> tuple[tuple[int, int, int], float]:
    """The contract this call enforces: the registry row unless one is stated.

    ``None`` resolves from ``get_task_spec(task_id)``, which raises for an unknown
    id and never falls back to G1. An explicit value must equal the task's row, so
    naming a contract cannot widen what the row locks.
    """
    from scaldp.tasks import get_task_spec

    spec = get_task_spec(task_id)
    if expected_contract is None:
        expected_contract = spec.contract
    elif tuple(expected_contract) != spec.contract:
        raise ValueError(
            f"{task_id} contract {tuple(expected_contract)} contradicts its "
            f"registered spec {spec.contract}"
        )
    if expected_step_dt is None:
        expected_step_dt = spec.step_dt
    elif abs(float(expected_step_dt) - spec.step_dt) > 1e-9:
        raise ValueError(
            f"{task_id} step_dt {expected_step_dt} contradicts its "
            f"registered spec {spec.step_dt}"
        )
    return expected_contract, float(expected_step_dt)


def _restore_bare_actor_unoise(play_config: Any, bare_config: Any) -> None:
    """Copy only the authoritative bare task actor scan into a play config.

    Depth tasks have no actor height_scan (the critic keeps it; depth noise lives
    in the camera group, which play leaves corrupted), so only the flag returns.
    """
    play_group = play_config.observations["actor"]
    bare_group = bare_config.observations["actor"]
    if "height_scan" in bare_group.terms:
        play_group.terms["height_scan"] = copy.deepcopy(bare_group.terms["height_scan"])
    play_group.enable_corruption = bare_group.enable_corruption


def _set_zero_lateral_command(config: Any, lateral: tuple[float, float] | None) -> None:
    """Pin the command field to the task's evaluation contract value (Phase C)."""
    if lateral is None:
        raise ValueError("bridged evaluation requires a declared eval_lateral_command")
    config.commands["twist"].ranges.lin_vel_y = (float(lateral[0]), float(lateral[1]))


def _bare_unoise_fields(
    config: Any, expected: tuple[float, float] | None
) -> tuple[bool, float, float]:
    """Read the resolved actor scan corruption fields used by mjlab."""
    group = config.observations["actor"]
    term = group.terms["height_scan"]
    noise = getattr(term, "noise", None)
    if noise is None or not bool(getattr(group, "enable_corruption", False)):
        raise ValueError(
            "bridged evaluation requires actor height_scan Unoise corruption"
        )
    try:
        low = float(noise.n_min)
        high = float(noise.n_max)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(
            "bridged evaluation cannot introspect actor height_scan Unoise"
        ) from error
    if expected is None:
        raise ValueError(
            "bridged evaluation requires a declared eval_actor_scan_unoise"
        )
    if (low, high) != tuple(expected):
        raise ValueError(
            f"bridged evaluation requires bare actor height_scan Unoise{tuple(expected)!r}, "
            f"got {(low, high)!r}"
        )
    return True, low, high


def _depth_actor_corruption(config: Any) -> None:
    """Depth actors carry no scan; their bare training corruption must still be on."""
    group = config.observations["actor"]
    if "height_scan" in group.terms:
        raise ValueError(
            "bridged depth evaluation found an actor height_scan without a declared Unoise"
        )
    if not bool(getattr(group, "enable_corruption", False)):
        raise ValueError("bridged depth evaluation requires the bare actor corruption")


def _apply_qualitative_config(config: Any, profile_spec: dict[str, Any]) -> None:
    """Apply post-hoc-only changes to a private copy of a task config."""
    terrain = config.scene.terrain
    generator = (
        getattr(terrain, "terrain_generator", None) if terrain is not None else None
    )
    if generator is None:
        raise ValueError("qualitative media requires a procedural terrain generator")
    # Keep the generator's column assignment deterministic; disable the separate
    # terrain-level curriculum term below. This is not the live training curriculum.
    generator.curriculum = True
    if isinstance(config.curriculum, dict):
        config.curriculum.pop("terrain_levels", None)
    # The slopes progress metric integrates per-env state; with the curriculum
    # term gone it must go too, or a qualitative env keeps integrating.
    if isinstance(config.metrics, dict):
        config.metrics.pop("command_progress_rate", None)

    command = config.commands["twist"]
    values = profile_spec["command"]
    command.ranges.lin_vel_x = (values["lin_vel_x"], values["lin_vel_x"])
    command.ranges.lin_vel_y = (values["lin_vel_y"], values["lin_vel_y"])
    command.ranges.ang_vel_z = (values["ang_vel_z"], values["ang_vel_z"])
    command.ranges.heading = None
    command.heading_command = False
    command.rel_standing_envs = 0.0
    command.resampling_time_range = (1.0e9, 1.0e9)

    if profile_spec["profile"] != "clean-qualitative":
        return
    for event_name in ("push_robot", "foot_friction", "encoder_bias", "base_com"):
        config.events.pop(event_name, None)
    reset_base = config.events.get("reset_base")
    if reset_base is not None:
        pose_range = reset_base.params["pose_range"]
        for axis in ("x", "y", "yaw"):
            pose_range[axis] = (0.0, 0.0)


def _apply_monitor_current_config(config: Any) -> None:
    """Keep training terrain generation while removing only level updates."""
    terrain = config.scene.terrain
    generator = (
        getattr(terrain, "terrain_generator", None) if terrain is not None else None
    )
    if generator is None:
        raise ValueError("monitor_current requires a procedural terrain generator")
    generator.curriculum = True
    if isinstance(config.curriculum, dict):
        config.curriculum.pop("terrain_levels", None)
    # Paired with the curriculum pop above: the slopes progress metric is
    # stateful and must not keep integrating without its curriculum.
    if isinstance(config.metrics, dict):
        config.metrics.pop("command_progress_rate", None)


def resolve_mjlab_recipe(
    task_id: str,
    num_envs: int,
    device: str,
    seed: int,
    play: bool = False,
    render_mode: str | None = None,
    viewer_size: tuple[int, int] | None = None,
    curriculum: bool | None = None,
    difficulty: float | tuple[float, float] | None = None,
    training_difficulty_range: tuple[float, float] | None = None,
    capture_twist_snapshot: bool = False,
    monitor_current: bool = False,
    qualitative_profile: str = "task-default",
    terrain_row: int | None = None,
    terrain_column: int | None = None,
    qualitative_command: tuple[float, float, float] | None = None,
    terrain_rows: Sequence[int] | torch.Tensor | None = None,
    terrain_columns: Sequence[int] | torch.Tensor | None = None,
    expected_contract: tuple[int, int, int] | None = None,
    expected_step_dt: float | None = None,
    evaluation_profile: str | None = None,
    stratified_row: int | None = None,
    trudi_config: dict[str, Any] | None = None,
    configure_env_cfg: Callable[[Any], None] | None = None,
):
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg

    if task_id not in list_tasks():
        raise ValueError(f"unknown mjlab task: {task_id}")
    expected_contract, expected_step_dt = _resolve_expected(
        task_id, expected_contract, expected_step_dt
    )
    from scaldp.tasks import get_task_spec

    spec = get_task_spec(task_id)
    if evaluation_profile is not None and evaluation_profile not in EVALUATION_PROFILES:
        raise ValueError(
            f"unknown evaluation profile {evaluation_profile!r}; "
            f"expected one of {EVALUATION_PROFILES!r}"
        )
    if evaluation_profile is not None:
        if not spec.supports_bridged_eval:
            raise ValueError(
                "bridged evaluation profiles are locked to the G1 contract and 50 Hz"
            )
        play = evaluation_profile in PLAY_EVALUATION_PROFILES
    # `stratified_row` is a CURRICULUM row -- a difficulty band spread over the whole
    # play grid. It is not `terrain_row`, which pins one exact tile for qualitative
    # media. Two different jobs, two different names.
    if evaluation_profile == STRATIFIED_EVALUATION_PROFILE:
        if stratified_row is None:
            raise ValueError(
                f"{STRATIFIED_EVALUATION_PROFILE} requires an explicit stratified_row"
            )
        if difficulty is not None:
            raise ValueError(
                f"{STRATIFIED_EVALUATION_PROFILE} derives its band from stratified_row; "
                "a separate difficulty band would silently override the row"
            )
    elif stratified_row is not None:
        raise ValueError(
            f"stratified_row belongs to the {STRATIFIED_EVALUATION_PROFILE} condition only"
        )

    trudi_config = freeze_config(trudi_config) if trudi_config is not None else None
    config = load_env_cfg(task_id, play=play)
    if evaluation_profile in PLAY_EVALUATION_PROFILES:
        # mjlab's play factory deliberately disables actor corruption and widens
        # lateral commands for interactive viewing.  The bridged headline condition
        # needs its terrain/grid, but not either of those interactive conveniences.
        bare_config = load_env_cfg(task_id, play=False)
        _restore_bare_actor_unoise(config, bare_config)
        _set_zero_lateral_command(config, spec.eval_lateral_command)
        config.episode_length_s = EVALUATION_MAX_EPISODE_STEPS * float(expected_step_dt)
        curriculum = False
    elif evaluation_profile == "training_bridge":
        # Recreate the training factory, then use the same fixed-terrain evaluation
        # path below.  This keeps the bridge distinct from the compact play grid.
        _set_zero_lateral_command(config, spec.eval_lateral_command)
        config.episode_length_s = EVALUATION_MAX_EPISODE_STEPS * float(expected_step_dt)
        curriculum = False
    if (terrain_rows is None) != (terrain_columns is None):
        raise ValueError("terrain_rows and terrain_columns must be provided together")
    stratified_base_range: tuple[float, float] | None = None
    monitor_tiles = terrain_rows is not None
    if monitor_current != monitor_tiles:
        raise ValueError(
            "monitor_current requires one terrain tile assignment per environment"
        )
    if evaluation_profile is not None and monitor_current:
        raise ValueError("evaluation profiles cannot be combined with monitor_current")
    if monitor_tiles and (
        qualitative_profile != "task-default"
        or terrain_row is not None
        or terrain_column is not None
    ):
        raise ValueError(
            "monitor terrain assignments cannot be combined with qualitative media"
        )
    qualitative = (
        qualitative_profile != "task-default"
        or terrain_row is not None
        or terrain_column is not None
    )
    requested_row: int | None = None
    requested_column: int | None = None
    profile_spec: dict[str, Any] | None = None
    if qualitative:
        from scaldp.config import qualitative_profile_spec

        if terrain_row is None or terrain_column is None:
            raise ValueError(
                "qualitative media requires both terrain_row and terrain_column"
            )
        command = qualitative_command or (0.5, 0.0, 0.0)
        profile_spec = qualitative_profile_spec(qualitative_profile, task_id, command)
        requested_row = int(terrain_row)
        requested_column = int(terrain_column)
        config = copy.deepcopy(config)
        _apply_qualitative_config(config, profile_spec)
    from scaldp.rewards.specs import RewardRecipe

    reward_recipe = RewardRecipe.from_config(trudi_config)
    action_rate_half_widths = reward_recipe.action_rate_half_widths
    if action_rate_half_widths is not None:
        config = copy.deepcopy(config)
        reward_recipe.apply(config)
    config.scene.num_envs = num_envs
    config.seed = seed
    if viewer_size is not None:
        config.viewer.width, config.viewer.height = viewer_size
    if training_difficulty_range is not None:
        if curriculum is False:
            raise ValueError("training_difficulty_range requires curriculum=True")
        terrain = config.scene.terrain
        generator = (
            getattr(terrain, "terrain_generator", None) if terrain is not None else None
        )
        if generator is None:
            raise ValueError(
                f"{task_id} has no procedural terrain generator for the training override"
            )
        if not bool(getattr(generator, "curriculum", False)):
            raise ValueError(
                f"{task_id} training difficulty override requires an enabled terrain curriculum"
            )
        baseline = tuple(float(value) for value in generator.difficulty_range)
        if baseline != D1_BASELINE_DIFFICULTY_RANGE:
            raise ValueError(
                f"{task_id} D1 baseline difficulty range drifted: "
                f"expected {D1_BASELINE_DIFFICULTY_RANGE!r}, got {baseline!r}"
            )
        low, high = (float(value) for value in training_difficulty_range)
        if not 0.0 <= low < high <= 1.0:
            raise ValueError(
                f"{task_id} training difficulty range must increase within [0, 1], got "
                f"{training_difficulty_range!r}"
            )
        requested = (low, high)
        if task_id != D1_SLOPES_TASK or requested != D1_DIFFICULTY_RANGE:
            raise ValueError(
                "training_difficulty_range is reserved for the W-0d D1 Slopes contract "
                f"({D1_SLOPES_TASK}, {D1_DIFFICULTY_RANGE!r})"
            )
        generator.difficulty_range = requested
        actual = tuple(float(value) for value in generator.difficulty_range)
        if actual != requested:
            raise ValueError(
                f"{task_id} terrain generator rejected training difficulty range: "
                f"requested {requested!r}, resolved {actual!r}"
            )
    if monitor_current:
        _apply_monitor_current_config(config)
    elif curriculum is False:
        # The specialist tasks train with a terrain curriculum, so every environment
        # starts at difficulty ~0 — for pyramid stairs, near-flat ground. Measuring the
        # policy on the terrain the task is named for means fixing the difficulty
        # spread and removing the term that promotes environments between levels.
        terrain = config.scene.terrain
        generator = (
            getattr(terrain, "terrain_generator", None) if terrain is not None else None
        )
        if generator is None:
            raise ValueError(f"{task_id} has no procedural terrain generator to fix")
        generator.curriculum = False
        if isinstance(config.curriculum, dict):
            config.curriculum.pop("terrain_levels", None)
        # Fixed-row evaluation pops the curriculum term; the slopes progress
        # metric that feeds it is stateful and goes with it.
        if isinstance(config.metrics, dict):
            config.metrics.pop("command_progress_rate", None)
        if stratified_row is not None:
            # `_set_play_levels(cfg, row, row)` in one line, on the generator's own range
            # -- `_terrain_subset_env_cfg` has already lifted it to (0.0, 1.0) by here.
            # The grid height is imported rather than assumed: if upstream ever reshapes
            # the curriculum, this refuses to build instead of quietly measuring the
            # wrong band.
            from src.tasks.velocity.config.g1.env_cfgs import TRAIN_TERRAIN_ROWS as rows

            if int(rows) != TRAIN_TERRAIN_ROWS:
                raise ValueError(
                    f"upstream TRAIN_TERRAIN_ROWS is {int(rows)}, trudi.evaluation.stratified "
                    f"records {TRAIN_TERRAIN_ROWS}; the row-to-band map has drifted"
                )
            stratified_base_range = tuple(
                float(value) for value in generator.difficulty_range
            )
            generator.difficulty_range = stratified_difficulty_band(
                int(stratified_row), stratified_base_range, int(rows)
            )
        if difficulty is not None:
            # Evaluation spreads difficulty over the generated grid; a single-environment
            # clip would otherwise draw one patch at random and often show flat ground.
            #
            # A pair is accepted as well as a scalar, because a single ROW of the
            # curriculum's grid is a band and not a point: with `curriculum=True`
            # mjlab draws `difficulty = (row + U[0,1)) / num_rows` mapped into
            # difficulty_range (mjlab/terrains/terrain_generator.py:266), so row 0
            # of a 10-row grid is [0.0, 0.1) and never exactly 0.0. Pinning it at
            # exactly 0.0 is not just unrepresentative, it is degenerate --
            # pyramid stairs at difficulty 0 has zero step height and MuJoCo
            # rejects the resulting geom ("size 2 must be positive in geom").
            generator.difficulty_range = (
                (float(difficulty[0]), float(difficulty[1]))
                if isinstance(difficulty, (tuple, list))
                else (float(difficulty), float(difficulty))
            )
    elif difficulty is not None:
        raise ValueError("difficulty requires curriculum=False; the curriculum sets it")
    from scaldp.actions.specs import ActionRecipe

    ActionRecipe.from_config(trudi_config, expected_contract[2]).apply(config)
    if configure_env_cfg is not None:
        configure_env_cfg(config)
    return MjlabRecipe(
        config,
        spec,
        expected_contract,
        expected_step_dt,
        evaluation_profile,
        stratified_row,
        stratified_base_range,
        qualitative,
        profile_spec,
        requested_row,
        requested_column,
        monitor_tiles,
    )


__all__ = [
    "MjlabRecipe",
    "freeze_config",
    "resolve_mjlab_recipe",
    "D1_SLOPES_TASK",
    "D1_BASELINE_DIFFICULTY_RANGE",
    "D1_DIFFICULTY_RANGE",
    "G1_CONTRACT",
    "G1_STEP_DT",
    "EVALUATION_PROFILES",
    "PLAY_EVALUATION_PROFILES",
    "EVALUATION_PROFILE_SAMPLERS",
    "EVALUATION_CONDITION_NAMESPACES",
    "EVALUATION_MAX_EPISODE_STEPS",
]
