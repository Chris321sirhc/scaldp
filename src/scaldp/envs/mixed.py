"""Resolved mixed terrain geometry and its simulator adapter.
Scope: MixedFamilyEnv and build_mixed_env; the grid recipe is resolved through
envs.mixed_recipe and one constructed mjlab environment is wrapped as an adapter.
Non-goals: No oracle labels, teacher sources, guidance routing, training or
logging; labeled composition lives in runs.environments.
Shapes: MixedFamilyEnv.root_xy returns the simulator's (num_envs, 2) XY root
positions; observation/action contracts stay the task's registry shapes and are
checked against them in MjlabAdapter.
Dtype/device: Tensors live on the simulator device named by build_mixed_env's
device argument; no dtype or device conversion happens here.
RNG: No random draws; seed and terrain_seed are forwarded to recipe resolution
and the constructed environment's reset/step order is untouched.
Gradients: Geometry resolution and adapter views add no learner graph.
State identity: The adapter wraps the environment exactly as constructed (no
extra reset); the recipe and its column_map stay attached to the adapter.
Configuration: build_mixed_env forwards families, num_rows/num_cols, terrain_seed,
difficulty_range, restrict_to_teacher_subterrains, family_allocation,
terrain_levels_curriculum, snapshot capture, action-rate, action-support and
waves_spawn_lift options into the recipe; defaults live in envs.mixed_recipe.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable
import torch

from scaldp.envs.mjlab import MjlabAdapter
from scaldp.envs.instrumentation import make_e3_snapshot_env_class
from scaldp.envs.mixed_recipe import (
    MixedGeometryRecipe,
    resolve_mixed_family_recipe,
    MIXED_FAMILY_TASK_ID,
    TEACHER_DIFFICULTY_RANGE,
)


class MixedFamilyEnv(MjlabAdapter):
    """Simulator adapter for a mixed grid; no labels or teacher source attached."""

    def __init__(
        self,
        env: Any,
        recipe: MixedGeometryRecipe,
        *,
        actor_reads_camera: bool = True,
        training_spawn_lift: Any | None = None,
    ) -> None:
        super().__init__(
            env, recipe.task_id, actor_reads_camera=actor_reads_camera,
            training_spawn_lift=training_spawn_lift,
        )
        self.recipe = recipe
        self.column_map = recipe.column_map

    def root_xy(self) -> torch.Tensor:
        return self.env.scene["robot"].data.root_link_pos_w[:, :2]


def build_mixed_env(
    num_envs: int,
    device: str,
    seed: int,
    *,
    task_id: str | None = None,
    families: Sequence[str] | None = None,
    num_rows: int = 10,
    num_cols: int = 20,
    terrain_seed: int | None = None,
    difficulty_range: tuple[float, float] = TEACHER_DIFFICULTY_RANGE,
    restrict_to_teacher_subterrains: bool = True,
    family_allocation: str = "proportional",
    terrain_levels_curriculum: bool = True,
    render_mode: str | None = None,
    viewer_size: tuple[int, int] | None = None,
    capture_twist_snapshot: bool = False,
    action_rate_half_widths: Sequence[float] | None = None,
    action_support: Any | None = None,
    configure_env_cfg: Callable[[Any], None] | None = None,
    actor_reads_camera: bool = True,
    waves_spawn_lift: bool = False,
) -> MixedFamilyEnv:
    from mjlab.envs import ManagerBasedRlEnv
    from scaldp.tasks import CANONICAL_FAMILIES

    resolved = CANONICAL_FAMILIES if families is None else families
    recipe = resolve_mixed_family_recipe(
        num_envs=num_envs,
        device=device,
        seed=seed,
        task_id=task_id,
        families=resolved,
        num_rows=num_rows,
        num_cols=num_cols,
        terrain_seed=terrain_seed,
        difficulty_range=difficulty_range,
        restrict_to_teacher_subterrains=restrict_to_teacher_subterrains,
        family_allocation=family_allocation,
        terrain_levels_curriculum=terrain_levels_curriculum,
        render_mode=render_mode,
        viewer_size=viewer_size,
        capture_twist_snapshot=capture_twist_snapshot,
        action_rate_half_widths=action_rate_half_widths,
        action_support=action_support,
        configure_env_cfg=configure_env_cfg,
    )
    env_class = (
        make_e3_snapshot_env_class(ManagerBasedRlEnv)
        if capture_twist_snapshot
        else ManagerBasedRlEnv
    )
    env = env_class(recipe.config, device=device, render_mode=render_mode)
    spawn_lift = None
    if waves_spawn_lift:
        from scaldp.envs.spawn_lift import TrainingWavesSpawnLift, waves_columns

        # Mixed world: the lift owns the waves-column environments, resolved per
        # reset from the terrain assignment (columns never change after
        # construction, so this equals the construction-time family split).
        spawn_lift = TrainingWavesSpawnLift(env, waves_columns(recipe.column_map))
        spawn_lift.install()
    return MixedFamilyEnv(
        env, recipe, actor_reads_camera=actor_reads_camera,
        training_spawn_lift=spawn_lift,
    )


__all__ = ["MixedFamilyEnv", "build_mixed_env", "MIXED_FAMILY_TASK_ID"]
