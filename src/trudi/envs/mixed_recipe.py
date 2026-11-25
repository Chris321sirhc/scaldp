"""Compatibility forwarder. Logic lives in scaldp.envs.mixed_recipe.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.envs.mixed_recipe import (
    MIXED_FAMILY_MIN_NCONMAX,
    MIXED_FAMILY_TASK_ID,
    MixedGeometryRecipe,
    TEACHER_DIFFICULTY_RANGE,
    TEACHER_SUB_TERRAIN_KEYWORDS,
    _terrain_generator,
    configure_mixed_family_terrain,
    mixed_task_for,
    resolve_mixed_family_recipe,
    restrict_sub_terrains,
    uniform_family_proportions,
)

__all__ = [
    "MIXED_FAMILY_MIN_NCONMAX",
    "MIXED_FAMILY_TASK_ID",
    "MixedGeometryRecipe",
    "TEACHER_DIFFICULTY_RANGE",
    "TEACHER_SUB_TERRAIN_KEYWORDS",
    "_terrain_generator",
    "configure_mixed_family_terrain",
    "mixed_task_for",
    "resolve_mixed_family_recipe",
    "restrict_sub_terrains",
    "uniform_family_proportions",
]
