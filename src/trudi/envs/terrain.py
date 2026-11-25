"""Compatibility forwarder. Logic lives in scaldp.envs.terrain.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.envs.terrain import (
    CANONICAL_FAMILIES,
    FAMILY_ALIASES,
    OutOfGridError,
    TerrainColumn,
    Tile,
    _proportion,
    build_column_map,
    canonical_family,
    family_for_subterrain,
    ordered_families,
    tile_from_world_position,
)

__all__ = [
    "CANONICAL_FAMILIES",
    "FAMILY_ALIASES",
    "OutOfGridError",
    "TerrainColumn",
    "Tile",
    "_proportion",
    "build_column_map",
    "canonical_family",
    "family_for_subterrain",
    "ordered_families",
    "tile_from_world_position",
]
