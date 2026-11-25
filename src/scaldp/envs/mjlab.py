"""Scope: Mjlab adapter and construction; recipe assembly lives in envs.recipe.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations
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
from scaldp.envs.recipe import (
    G1_CONTRACT,
    G1_STEP_DT,
    EVALUATION_PROFILES,
    PLAY_EVALUATION_PROFILES,
    EVALUATION_PROFILE_SAMPLERS,
    EVALUATION_CONDITION_NAMESPACES,
    EVALUATION_MAX_EPISODE_STEPS,
)
from scaldp.envs.recipe import (
    _resolve_expected,
    _bare_unoise_fields,
    _depth_actor_corruption,
)
from scaldp.envs.instrumentation import (
    make_e3_snapshot_env_class,
    E3_TWIST_SNAPSHOT_KEY,
    E3_TWIST_SNAPSHOT_FIELDS,
    E3_POSTURE_SNAPSHOT_FIELDS,
    E3_TRAVEL_SNAPSHOT_FIELDS,
)
from scaldp.observations.extract import (
    _groups,
    extract_observation_groups,
    extract_depth_observation_groups,
)
from scaldp.observations.observers import Observers
from scaldp.envs.scan_teacher import ScanTeacherObservation


class MjlabAdapter:
    # No scan-teacher provider unless __init__ admits a teacher_scan group, so
    # adapters assembled without __init__ keep the pre-provider refresh path.
    has_scan_teacher = False
    _scan_teacher = None
    actor_reads_camera = True

    def __init__(
        self,
        env: Any,
        task_id: str,
        expected: tuple[int, int, int] | None = None,
        expected_step_dt: float | None = None,
        *, actor_reads_camera: bool = True,
        training_spawn_lift: Any | None = None,
    ) -> None:
        expected, expected_step_dt = _resolve_expected(
            task_id, expected, expected_step_dt
        )
        from scaldp.tasks import get_task_spec

        self.actor_reads_camera = actor_reads_camera
        self.step_observers = Observers()
        self.task_spec = get_task_spec(task_id)
        self._teacher_observation: torch.Tensor | None = None
        self._critic_observation: torch.Tensor | None = None
        self.has_scan_teacher = "teacher_scan" in getattr(
            getattr(env, "cfg", None), "observations", {}
        )
        self._scan_teacher = (
            ScanTeacherObservation(env.cfg) if self.has_scan_teacher else None
        )
        self.env = env
        self.task_id = task_id
        self.training_spawn_lift = training_spawn_lift
        self.device = torch.device(env.device)
        self.num_envs = int(env.num_envs)
        self.episode_length_buf = env.episode_length_buf
        self.evaluation_metadata: dict[str, Any] = {}
        action_manager = getattr(env, "action_manager", None)
        action_dim = int(
            action_manager.total_action_dim
            if action_manager is not None
            else env.action_space.shape[-1]
        )
        actor, critic = self.reset()
        actor_dim = (
            self.task_spec.actor_obs_dim
            if self.task_spec.camera_shape
            else actor.shape[-1]
        )
        actual = (actor_dim, critic.shape[-1], action_dim)
        if actual != expected:
            raise ValueError(f"{task_id} contract is {actual}, expected {expected}")
        if abs(float(env.step_dt) - float(expected_step_dt)) > 1e-9:
            raise ValueError(
                f"{task_id} step_dt is {env.step_dt}, expected {expected_step_dt} s "
                f"({1.0 / float(expected_step_dt):.0f} Hz)"
            )

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        result = self.env.reset()
        observation, info = result if isinstance(result, tuple) else (result, {})
        return self.refresh_observations(observation, info)

    def refresh_observations(
        self, observation: Any, info: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract one env result and refresh its owned raw teacher cache."""
        if self._scan_teacher is not None:
            self._scan_teacher.refresh(
                observation, info, batch_size=self.num_envs, device=self.device
            )
        if self.task_spec.camera_shape is None or not self.actor_reads_camera:
            actor, critic = _groups(observation, info)
            self._critic_observation = critic.detach().clone()
            return actor, critic
        proprio, camera, critic, teacher = extract_depth_observation_groups(
            observation, info, task_id=self.task_id
        )
        self._teacher_observation = teacher.detach().clone()
        self._critic_observation = critic.detach().clone()
        packed = (
            teacher
            if self.task_spec.observation_schema_version == 2
            else torch.cat((proprio, camera.flatten(1)), dim=1)
        )
        return packed, critic

    def teacher_observations(self) -> torch.Tensor:
        if self._teacher_observation is None:
            raise RuntimeError(f"{self.task_id} has no cached teacher observation")
        return self._teacher_observation

    def scan_teacher_observations(self) -> torch.Tensor:
        return self.diagnostic_teacher_observation()[1]

    def diagnostic_teacher_observation(self):
        if self._scan_teacher is None:
            raise RuntimeError("scan_actor teacher requires an admitted teacher_scan group")
        return self._scan_teacher.observation()

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        self.step_observers.emit("before", action)
        result = self.env.step(action.to(self.device))
        if not isinstance(result, tuple) or len(result) != 5:
            raise RuntimeError(
                "mjlab step must return observation, reward, terminated, truncated, info"
            )
        observation, reward, terminated, truncated, info = result
        actor, critic = self.refresh_observations(observation, info)
        result = (
            actor,
            critic,
            reward.float(),
            terminated.bool(),
            truncated.bool(),
            info,
        )
        self.step_observers.emit("after", result)
        return result

    def close(self) -> None:
        self.env.close()

    def critic_observations(self) -> torch.Tensor:
        """The clean critic group row from the latest refresh (privileged teacher input)."""
        if self._critic_observation is None:
            raise RuntimeError(f"{self.task_id} has no cached critic observation")
        return self._critic_observation


def _terrain_grid_shape(env: Any, config: Any) -> list[int] | None:
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    origins = getattr(terrain, "terrain_origins", None)
    if origins is not None and len(getattr(origins, "shape", ())) >= 2:
        return [int(origins.shape[0]), int(origins.shape[1])]
    generator = getattr(terrain, "terrain_generator", None)
    if generator is None:
        generator = getattr(
            getattr(getattr(config, "scene", None), "terrain", None),
            "terrain_generator",
            None,
        )
    rows = getattr(generator, "num_rows", None)
    columns = getattr(generator, "num_cols", None)
    if rows is not None and columns is not None:
        return [int(rows), int(columns)]
    return None


def _resolved_evaluation_metadata(
    env: Any,
    profile: str,
    *,
    spec: Any,
    expected_step_dt: float,
    stratified_row: int | None = None,
    terrain_base_difficulty_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Validate and describe the actual resolved config behind a bridge.

    ``spec`` is the task's registry row (``trudi/tasks.TaskSpec``): the lateral
    command, actor scan noise and grid shapes this checks against come from it,
    not from G1 literals (H-E27 Phase C). Every message stays byte-identical for
    G1, whose row carries the values the literals held.
    """
    config = getattr(env, "cfg", None)
    if config is None:
        raise ValueError(
            "bridged evaluation cannot inspect the resolved environment config"
        )
    if spec.camera_shape is not None and spec.eval_actor_scan_unoise is None:
        _depth_actor_corruption(config)
    else:
        _bare_unoise_fields(config, spec.eval_actor_scan_unoise)
    if spec.eval_lateral_command is None:
        raise ValueError("bridged evaluation requires a declared eval_lateral_command")
    expected_lateral = tuple(float(value) for value in spec.eval_lateral_command)
    lateral = tuple(float(value) for value in config.commands["twist"].ranges.lin_vel_y)
    if lateral != expected_lateral:
        raise ValueError(f"bridged evaluation lateral command drifted: got {lateral!r}")
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    config_terrain = getattr(getattr(config, "scene", None), "terrain", None)
    generator = getattr(config_terrain, "terrain_generator", None)
    if generator is None:
        raise ValueError("bridged evaluation requires a procedural terrain generator")
    if bool(getattr(generator, "curriculum", True)):
        raise ValueError("bridged evaluation requires terrain curriculum disabled")
    if (
        isinstance(getattr(config, "curriculum", None), dict)
        and "terrain_levels" in config.curriculum
    ):
        raise ValueError("bridged evaluation requires terrain level updates disabled")
    difficulty = tuple(float(value) for value in generator.difficulty_range)
    stratified = profile == STRATIFIED_EVALUATION_PROFILE
    if stratified:
        if stratified_row is None or terrain_base_difficulty_range is None:
            raise ValueError(
                f"{profile} metadata requires the terrain row it measured and the "
                "generator's difficulty range before the row was applied"
            )
        # The band is not asserted against (0.0, 1.0) here -- pinning it to one row is
        # what this condition IS. It is asserted against the row it claims, computed
        # from the range the generator carried BEFORE the row narrowed it. That is the
        # check that matters: a report whose band and row disagree is unreadable.
        expected_band = stratified_difficulty_band(
            int(stratified_row), terrain_base_difficulty_range
        )
        if not all(
            abs(actual - wanted) < 1e-9
            for actual, wanted in zip(difficulty, expected_band)
        ):
            raise ValueError(
                f"{profile} row {stratified_row} resolved to difficulty band {difficulty!r}, "
                f"expected {expected_band!r}"
            )
    elif difficulty != (0.0, 1.0):
        raise ValueError(
            f"bridged evaluation difficulty range drifted: got {difficulty!r}"
        )
    grid_shape = _terrain_grid_shape(env, config)
    grid_values = (
        spec.play_grid if profile in PLAY_EVALUATION_PROFILES else spec.train_grid
    )
    expected_grid = list(grid_values) if grid_values is not None else None
    if grid_shape is not None and grid_shape != expected_grid:
        raise ValueError(
            f"{profile} terrain grid drifted: expected {expected_grid!r}, got {grid_shape!r}"
        )
    step_dt = float(getattr(env, "step_dt", expected_step_dt))
    if step_dt != float(expected_step_dt):
        raise ValueError(f"bridged evaluation step_dt drifted: got {step_dt!r}")
    episode_steps = float(config.episode_length_s) / step_dt
    if episode_steps != EVALUATION_MAX_EPISODE_STEPS:
        raise ValueError(
            f"bridged evaluation horizon drifted: got {episode_steps!r} steps"
        )
    metadata: dict[str, Any] = {
        "evaluation_config": profile,
        "observation_mode": "bare_unoise",
        "bare_unoise": True,
        "bare_unoise_range": (
            None
            if spec.eval_actor_scan_unoise is None
            else list(spec.eval_actor_scan_unoise)
        ),
        "lateral_command": list(expected_lateral),
        "lin_vel_y": list(expected_lateral),
        "terrain_source": (
            "play_terrain_grid"
            if profile in PLAY_EVALUATION_PROFILES
            else "recreated_training_condition"
        ),
        "grid_shape": grid_shape,
        "difficulty_range": list(difficulty),
        "terrain_curriculum": False,
        "max_episode_steps": EVALUATION_MAX_EPISODE_STEPS,
        "step_dt": step_dt,
        "control_frequency_hz": 1.0 / step_dt,
        "sampler": EVALUATION_PROFILE_SAMPLERS[profile],
    }
    if stratified:
        # The governing rule of this condition: a terminal metric that does not state
        # its terrain means nothing. Row, band, and the sub-terrain parameters the band
        # resolves to travel with every number measured under it.
        metadata.update(
            {
                "terrain_row": int(stratified_row),
                "terrain_grid_rows": TRAIN_TERRAIN_ROWS,
                "terrain_difficulty_axis": list(terrain_base_difficulty_range),
                "difficulty_source": "terrain_row",
                # Play draws each tile's difficulty as `uniform(*difficulty_range)`
                # (mjlab/terrains/terrain_generator.py:227), so the band is the claim,
                # not a single value the whole grid shares.
                "difficulty_sampling": "uniform_per_tile_within_band",
                "sub_terrains": resolve_sub_terrains(
                    generator.sub_terrains, difficulty
                ),
                # Definitions ride with the numbers. A travel figure that arrives
                # without one is how "displacement" passed for "distance walked".
                "travel_metric_definitions": dict(TRAVEL_METRIC_DEFINITIONS),
            }
        )
    return metadata


def _pin_terrain_tiles(
    env: Any,
    rows: Sequence[int] | torch.Tensor,
    columns: Sequence[int] | torch.Tensor,
) -> None:
    """Assign one legal terrain tile to each environment before its first reset."""
    terrain = env.scene.terrain
    origins = getattr(terrain, "terrain_origins", None)
    if origins is None or len(origins.shape) < 2:
        raise ValueError(
            "per-environment terrain assignment requires a two-dimensional terrain grid"
        )
    num_rows, num_columns = int(origins.shape[0]), int(origins.shape[1])
    row_tensor = torch.as_tensor(rows, device=env.device, dtype=torch.long).reshape(-1)
    column_tensor = torch.as_tensor(
        columns, device=env.device, dtype=torch.long
    ).reshape(-1)
    validate_terrain_tile_assignments(
        row_tensor.tolist(),
        column_tensor.tolist(),
        num_envs=int(env.num_envs),
        grid_rows=num_rows,
        grid_columns=num_columns,
    )
    terrain_levels = getattr(terrain, "terrain_levels", None)
    terrain_types = getattr(terrain, "terrain_types", None)
    env_origins = getattr(terrain, "env_origins", None)
    if terrain_levels is None or terrain_types is None or env_origins is None:
        raise ValueError(
            "per-environment terrain assignment requires terrain levels, types, and origins"
        )
    terrain_levels[:] = row_tensor.to(
        device=terrain_levels.device, dtype=terrain_levels.dtype
    )
    terrain_types[:] = column_tensor.to(
        device=terrain_types.device, dtype=terrain_types.dtype
    )
    env_origins[:] = terrain.terrain_origins[row_tensor, column_tensor]


def validate_terrain_tile_assignments(
    rows: Sequence[int],
    columns: Sequence[int],
    *,
    num_envs: int,
    grid_rows: int = 10,
    grid_columns: int = 20,
) -> None:
    """Validate the monitor's one-tile-per-environment assignment contract."""
    row_values = [int(value) for value in rows]
    column_values = [int(value) for value in columns]
    if len(row_values) != num_envs or len(column_values) != num_envs:
        raise ValueError("per-environment terrain assignments must match num_envs")
    if any(row < 0 or row >= grid_rows for row in row_values) or any(
        column < 0 or column >= grid_columns for column in column_values
    ):
        raise ValueError(
            f"per-environment terrain assignment is outside legal grid {grid_rows}x{grid_columns}"
        )


def _pin_qualitative_tile(env: Any, row: int, column: int) -> dict[str, Any]:
    from scaldp.envs.terrain import build_column_map

    terrain = env.scene.terrain
    origins = getattr(terrain, "terrain_origins", None)
    if origins is None or len(origins.shape) < 2:
        raise ValueError(
            "qualitative media requires a two-dimensional terrain origin grid"
        )
    num_rows, num_cols = int(origins.shape[0]), int(origins.shape[1])
    if not 0 <= row < num_rows or not 0 <= column < num_cols:
        raise ValueError(
            f"qualitative tile ({row}, {column}) outside legal grid {num_rows}x{num_cols}"
        )
    terrain.terrain_levels[:] = row
    if not hasattr(terrain, "terrain_types"):
        raise ValueError("qualitative media requires the terrain type grid")
    terrain.env_origins[:] = terrain.terrain_origins[row, column]
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    sub_terrains = (
        getattr(generator, "sub_terrains", {}) if generator is not None else {}
    )
    columns = build_column_map(sub_terrains, num_cols)
    selected = columns[column]
    terrain.terrain_types[:] = column
    return {
        "row": row,
        "column": column,
        "grid_rows": num_rows,
        "grid_columns": num_cols,
        "subterrain_keys": list(sub_terrains),
        "subterrain": selected.sub_terrain,
        "terrain_family": selected.family,
    }


def build_mjlab_env(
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
    waves_spawn_lift: bool = False,
    configure_env_cfg: Callable[[Any], None] | None = None,
):
    """Construct the fully resolved recipe, then attach runtime metadata."""
    from mjlab.envs import ManagerBasedRlEnv
    from scaldp.envs.recipe import resolve_mjlab_recipe

    recipe = resolve_mjlab_recipe(
        task_id=task_id,
        num_envs=num_envs,
        device=device,
        seed=seed,
        play=play,
        render_mode=render_mode,
        viewer_size=viewer_size,
        curriculum=curriculum,
        difficulty=difficulty,
        training_difficulty_range=training_difficulty_range,
        capture_twist_snapshot=capture_twist_snapshot,
        monitor_current=monitor_current,
        qualitative_profile=qualitative_profile,
        terrain_row=terrain_row,
        terrain_column=terrain_column,
        qualitative_command=qualitative_command,
        terrain_rows=terrain_rows,
        terrain_columns=terrain_columns,
        expected_contract=expected_contract,
        expected_step_dt=expected_step_dt,
        evaluation_profile=evaluation_profile,
        stratified_row=stratified_row,
        trudi_config=trudi_config,
        configure_env_cfg=configure_env_cfg,
    )
    config = recipe.config
    spec = recipe.spec
    expected_contract = recipe.expected_contract
    expected_step_dt = recipe.expected_step_dt
    evaluation_profile = recipe.evaluation_profile
    stratified_row = recipe.stratified_row
    stratified_base_range = recipe.stratified_base_range
    qualitative = recipe.qualitative
    profile_spec = recipe.profile_spec
    requested_row = recipe.requested_row
    requested_column = recipe.requested_column
    monitor_tiles = recipe.monitor_tiles
    env_class = (
        make_e3_snapshot_env_class(ManagerBasedRlEnv)
        if capture_twist_snapshot
        else ManagerBasedRlEnv
    )
    env = env_class(config, device=device, render_mode=render_mode)
    spawn_lift = None
    if waves_spawn_lift:
        from scaldp.envs.spawn_lift import TrainingWavesSpawnLift

        if spec.family != "waves":
            raise ValueError(
                f"{task_id} trains {spec.family!r}; terrain.spawn_lift is a "
                "waves-family option"
            )
        # Single-family waves world: every environment is lifted, initial and
        # auto-resets alike (no column lookup needed). Installed before the
        # adapter's first reset.
        spawn_lift = TrainingWavesSpawnLift(env, None)
        spawn_lift.install()
    if monitor_tiles:
        assert terrain_rows is not None and terrain_columns is not None
        _pin_terrain_tiles(env, terrain_rows, terrain_columns)
    if qualitative:
        assert requested_row is not None and requested_column is not None
        terrain_identity = _pin_qualitative_tile(env, requested_row, requested_column)
    else:
        terrain_identity = None
    adapter = MjlabAdapter(
        env, task_id, expected=expected_contract, expected_step_dt=expected_step_dt,
        actor_reads_camera=(trudi_config or {}).get("contract", {}).get("actor_reads_camera", True),
        training_spawn_lift=spawn_lift,
    )
    if evaluation_profile is not None:
        # R9 retained: adapter.evaluation_metadata only in build_mjlab_env. Attach only the existing
        # adapter metadata field after construction. These values describe the resolved environment.
        # Never import a teacher, trainer, run lifecycle or evaluation runner into environment
        # recipes.
        adapter.evaluation_metadata = _resolved_evaluation_metadata(
            env,
            evaluation_profile,
            spec=spec,
            expected_step_dt=expected_step_dt,
            stratified_row=stratified_row,
            terrain_base_difficulty_range=stratified_base_range,
        )
    if qualitative:
        assert profile_spec is not None
        # R9 retained: adapter.qualitative_profile only in build_mjlab_env. Attach only the existing
        # adapter metadata field after construction. These values describe the resolved environment.
        # Never import a teacher, trainer, run lifecycle or evaluation runner into environment
        # recipes.
        adapter.qualitative_profile = profile_spec
        # R9 retained: adapter.qualitative_terrain only in build_mjlab_env. Attach only the existing
        # adapter metadata field after construction. These values describe the resolved environment.
        # Never import a teacher, trainer, run lifecycle or evaluation runner into environment
        # recipes.
        adapter.qualitative_terrain = terrain_identity
    return adapter


__all__ = ["MjlabAdapter", "validate_terrain_tile_assignments", "build_mjlab_env"]
