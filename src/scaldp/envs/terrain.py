"""Scope: Terrain geometry shared by oracle adapters.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


# Family vocabulary lives below geometry, policies and configuration.
from scaldp.tasks import (
    CANONICAL_FAMILIES,
    FAMILY_ALIASES,
    canonical_family,
    ordered_families,
)


@dataclass(frozen=True)
class Tile:
    row: int
    col: int


@dataclass(frozen=True)
class TerrainColumn:
    column: int
    sub_terrain: str
    family: str


class OutOfGridError(ValueError):
    """Raised by callers after a dispatcher emitted its required zero action."""


def family_for_subterrain(name: str) -> str:
    """Map a live rough-generator sub-terrain name to a supplied PPO family."""
    normalized = name.lower()
    if "stairs" in normalized:
        return "stairs"
    if "slope" in normalized:
        return "slopes"
    if "wave" in normalized:
        return "waves"
    if normalized in {"flat", "random_rough"}:
        return "rough"
    raise ValueError(
        f"unknown mixed-grid sub-terrain {name!r}; oracle routing fails closed"
    )


def _proportion(value: Any) -> float:
    proportion = getattr(value, "proportion", value)
    proportion = float(proportion)
    if not math.isfinite(proportion) or proportion < 0.0:
        raise ValueError(f"invalid sub-terrain proportion: {proportion!r}")
    return proportion


def build_column_map(
    sub_terrains: Mapping[str, Any], num_cols: int
) -> tuple[TerrainColumn, ...]:
    """Mirror mjlab's ordered curriculum column selection exactly."""
    if num_cols <= 0:
        raise ValueError("num_cols must be positive")
    if not sub_terrains:
        raise ValueError("the mixed grid has no sub-terrains")
    names = tuple(sub_terrains)
    proportions = tuple(_proportion(sub_terrains[name]) for name in names)
    total = sum(proportions)
    if total <= 0.0:
        raise ValueError("sub-terrain proportions must sum to a positive value")
    cumulative: list[float] = []
    running = 0.0
    for proportion in proportions:
        running += proportion / total
        cumulative.append(running)

    columns: list[TerrainColumn] = []
    for column in range(num_cols):
        threshold = column / num_cols + 0.001
        selected = next(
            (index for index, bound in enumerate(cumulative) if threshold < bound),
            None,
        )
        if selected is None:
            # This is only reachable through floating-point edge cases or a
            # malformed proportion set.  Silent fallback would alter mjlab's
            # mapping, so fail closed.
            raise ValueError(f"no sub-terrain selected for curriculum column {column}")
        name = names[selected]
        columns.append(
            TerrainColumn(
                column=column, sub_terrain=name, family=family_for_subterrain(name)
            )
        )
    return tuple(columns)


def tile_from_world_position(
    x: float,
    y: float,
    *,
    num_rows: int,
    num_cols: int,
    size_x: float,
    size_y: float,
) -> Tile:
    """Resolve a world-space robot position to the centered terrain grid tile."""
    values = (x, y, size_x, size_y)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("robot position and terrain sizes must be finite")
    if num_rows <= 0 or num_cols <= 0 or size_x <= 0.0 or size_y <= 0.0:
        raise ValueError("terrain grid dimensions and sizes must be positive")
    row = math.floor((float(x) + num_rows * size_x / 2.0) / size_x)
    col = math.floor((float(y) + num_cols * size_y / 2.0) / size_y)
    if not (0 <= row < num_rows and 0 <= col < num_cols):
        raise OutOfGridError(
            f"robot position ({x:.4f}, {y:.4f}) resolves to ({row}, {col}) "
            f"outside {num_rows}x{num_cols} grid"
        )
    return Tile(row=row, col=col)


__all__ = [
    "CANONICAL_FAMILIES",
    "FAMILY_ALIASES",
    "canonical_family",
    "ordered_families",
    "Tile",
    "TerrainColumn",
    "OutOfGridError",
    "family_for_subterrain",
    "build_column_map",
    "tile_from_world_position",
]
