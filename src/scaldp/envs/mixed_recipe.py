"""Mixed-grid geometry configuration, independent of labels and teachers.
Scope: MixedGeometryRecipe and the pure geometry helpers (mixed_task_for,
restrict_sub_terrains, uniform_family_proportions, configure_mixed_family_terrain,
resolve_mixed_family_recipe); a registry task's terrain generator is resolved into
a frozen column map.
Non-goals: No environment construction, no oracle labels, no teacher manifests,
no guidance routing, training or logging.
Shapes: column_map is a tuple of TerrainColumn covering num_rows x num_cols; the
recipe records the resolved grid extents num_rows, num_cols, size_x, size_y; the
task config's observation/action contracts keep their registry shapes.
Dtype/device: Pure Python configuration over scalars and mappings; device is a
forwarded string and no tensors are created.
RNG: The generator seed is set from terrain_seed (else the run seed) and
difficulty_range is applied verbatim; no other random draws.
Gradients: Geometry configuration and column mapping add no learner graph.
State identity: resolve_mixed_family_recipe loads the task env config through the
registry, configures it in place (deep-copied only when action_rate_half_widths is
set) and returns it unstarted inside a frozen MixedGeometryRecipe.
Configuration: Closed keyword surface with the named defaults MIXED_FAMILY_TASK_ID,
TEACHER_DIFFICULTY_RANGE and MIXED_FAMILY_MIN_NCONMAX; families are validated in
envs.terrain's canonical order and unknown allocations or unserved families are
refused loudly.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

from scaldp.tasks import CANONICAL_FAMILIES, ordered_families
from scaldp.envs.terrain import (
    TerrainColumn,
    family_for_subterrain,
    build_column_map,
)

MIXED_FAMILY_TASK_ID = "Unitree-G1-Rough"
TEACHER_DIFFICULTY_RANGE = (0.0, 1.0)
MIXED_FAMILY_MIN_NCONMAX = 140
TEACHER_SUB_TERRAIN_KEYWORDS = {
    "stairs": "stairs",
    "slopes": "slope",
    "rough": "random_rough",
    "waves": "wave",
}


@dataclass(frozen=True)
class MixedGeometryRecipe:
    config: Any
    task_id: str
    families: tuple[str, ...]
    column_map: tuple[TerrainColumn, ...]
    num_rows: int
    num_cols: int
    size_x: float
    size_y: float


def mixed_task_for(robot: str, robot_specs: Mapping[str, Any] | None = None) -> str:
    from scaldp.tasks import get_robot_spec

    task_id = get_robot_spec(robot, robot_specs).mixed_task_id
    if task_id is None:
        raise ValueError(f"robot {robot!r} declares no mixed-family task id")
    return str(task_id)


def _terrain_generator(config: Any, task_id: str = MIXED_FAMILY_TASK_ID) -> Any:
    terrain = getattr(getattr(config, "scene", None), "terrain", None)
    generator = (
        getattr(terrain, "terrain_generator", None) if terrain is not None else None
    )
    if generator is None:
        raise ValueError(
            f"{task_id} has no procedural terrain generator; mixed geometry cannot be resolved"
        )
    return generator


def restrict_sub_terrains(
    sub_terrains: dict[str, Any], families: Sequence[str]
) -> dict[str, Any]:
    resolved = ordered_families(families)
    unknown = [
        family for family in resolved if family not in TEACHER_SUB_TERRAIN_KEYWORDS
    ]
    if unknown:
        raise ValueError(
            f"no specialist sub-terrain filter is recorded for families {unknown}"
        )
    keywords = [TEACHER_SUB_TERRAIN_KEYWORDS[family] for family in resolved]
    kept: dict[str, Any] = {}
    for name, value in sub_terrains.items():
        family = family_for_subterrain(name)
        if any(keyword in name for keyword in keywords):
            if family not in resolved:
                raise ValueError(
                    f"sub-terrain {name!r} matches a requested filter but maps to {family!r}"
                )
            kept[name] = value
    if not kept:
        raise ValueError(
            f"no sub-terrain in {sorted(sub_terrains)} serves any of {sorted(resolved)}"
        )
    return kept


def uniform_family_proportions(
    sub_terrains: dict[str, Any], families: Sequence[str]
) -> dict[str, Any]:
    from dataclasses import replace

    resolved = ordered_families(families)
    by_family: dict[str, list[str]] = {family: [] for family in resolved}
    for name in sub_terrains:
        family = family_for_subterrain(name)
        if family not in by_family:
            raise ValueError(
                f"sub-terrain {name!r} maps to {family!r}, outside {list(resolved)}"
            )
        by_family[family].append(name)
    empty = [family for family, names in by_family.items() if not names]
    if empty:
        raise ValueError(f"no sub-terrain serves families {empty}")
    share = 1.0 / len(resolved)
    return {
        name: replace(
            value, proportion=share / len(by_family[family_for_subterrain(name)])
        )
        for name, value in sub_terrains.items()
    }


def configure_mixed_family_terrain(
    generator: Any,
    *,
    families: Sequence[str],
    num_rows: int,
    num_cols: int,
    seed: int,
    difficulty_range: tuple[float, float] = TEACHER_DIFFICULTY_RANGE,
    restrict_to_teacher_subterrains: bool = True,
    family_allocation: str = "proportional",
) -> tuple[TerrainColumn, ...]:
    resolved = ordered_families(families)
    if not resolved:
        raise ValueError("a mixed-family grid needs at least one terrain family")
    if num_cols < len(resolved):
        raise ValueError(
            f"{num_cols} curriculum columns cannot serve {len(resolved)} families"
        )
    generator.curriculum = True
    if not getattr(generator, "curriculum", False):
        raise ValueError(
            "the terrain generator refused curriculum=True; column geometry requires it"
        )
    if restrict_to_teacher_subterrains:
        generator.sub_terrains = restrict_sub_terrains(
            dict(generator.sub_terrains), resolved
        )
    if family_allocation == "uniform":
        generator.sub_terrains = uniform_family_proportions(
            dict(generator.sub_terrains), resolved
        )
    elif family_allocation != "proportional":
        raise ValueError(f"unknown family_allocation {family_allocation!r}")
    generator.num_rows = int(num_rows)
    generator.num_cols = int(num_cols)
    generator.seed = int(seed)
    generator.difficulty_range = tuple(float(value) for value in difficulty_range)
    column_map = build_column_map(generator.sub_terrains, int(num_cols))
    served = {column.family for column in column_map}
    missing = [family for family in resolved if family not in served]
    if missing:
        raise ValueError(
            f"the {num_cols}-column grid serves {sorted(served)} and leaves {missing} "
            "without a single column"
        )
    return column_map


def resolve_mixed_family_recipe(
    num_envs: int,
    device: str,
    seed: int,
    *,
    task_id: str | None = None,
    families: Sequence[str] = CANONICAL_FAMILIES,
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
) -> MixedGeometryRecipe:
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg

    grid_task_id = mixed_task_for("g1") if task_id is None else str(task_id)
    if grid_task_id not in list_tasks():
        raise ValueError(f"unknown mjlab task: {grid_task_id}")
    config = load_env_cfg(grid_task_id, play=False)
    config.scene.num_envs = num_envs
    config.seed = seed
    if viewer_size is not None:
        config.viewer.width, config.viewer.height = viewer_size
    generator = _terrain_generator(config, grid_task_id)
    resolved_families = ordered_families(families)
    column_map = configure_mixed_family_terrain(
        generator,
        families=resolved_families,
        num_rows=num_rows,
        num_cols=num_cols,
        seed=terrain_seed if terrain_seed is not None else seed,
        difficulty_range=difficulty_range,
        restrict_to_teacher_subterrains=restrict_to_teacher_subterrains,
        family_allocation=family_allocation,
    )
    config.sim.nconmax = max(config.sim.nconmax or 0, MIXED_FAMILY_MIN_NCONMAX)
    if not terrain_levels_curriculum and isinstance(config.curriculum, dict):
        config.curriculum.pop("terrain_levels", None)
    if action_rate_half_widths is not None:
        from scaldp.rewards.specs import RewardRecipe

        config = copy.deepcopy(config)
        RewardRecipe(tuple(float(value) for value in action_rate_half_widths)).apply(
            config
        )
    if configure_env_cfg is not None:
        configure_env_cfg(config)
    if action_support is not None:
        from scaldp.actions.specs import ActionRecipe

        ActionRecipe(action_support).apply(config)
    return MixedGeometryRecipe(
        config=config,
        task_id=grid_task_id,
        families=resolved_families,
        column_map=column_map,
        num_rows=int(generator.num_rows),
        num_cols=int(generator.num_cols),
        size_x=float(generator.size[0]),
        size_y=float(generator.size[1]),
    )


__all__ = [
    "MixedGeometryRecipe",
    "MIXED_FAMILY_TASK_ID",
    "TEACHER_DIFFICULTY_RANGE",
    "MIXED_FAMILY_MIN_NCONMAX",
    "TEACHER_SUB_TERRAIN_KEYWORDS",
    "mixed_task_for",
    "_terrain_generator",
    "restrict_sub_terrains",
    "uniform_family_proportions",
    "configure_mixed_family_terrain",
    "resolve_mixed_family_recipe",
]
