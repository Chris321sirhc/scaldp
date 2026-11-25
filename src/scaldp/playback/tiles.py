"""Reset onto a chosen or random tile of the routed mixed grid (brief BR).

mjlab fixes every env's tile when it builds the terrain: column
`floor(env_id / (num_envs / num_cols))` and a random row up to
`max_init_terrain_level` (`TerrainEntity._compute_env_origins_curriculum`). The
viewer runs one env, so without this module every reset lands in column 0
(`pyramid_stairs`), rows 0-2.

mjlab's reset events place the robot at `scene.env_origins[env_id]`, which is the
terrain's `env_origins` buffer. Writing a tile's origin there before `env.reset()`
moves the spawn; nothing in training code or the submodule changes. This is the
same write `trudi.envs.curriculum_seed.apply_curriculum_seed` does for resume.

Routed playback only: the non-routed play envs build with
`terrain_generator.curriculum = False`, so a column is not one family there and
the family choice would mean nothing.

Module level stays stdlib-only, like `viewers/shared.py`.
"""

from __future__ import annotations

import random as _random
from threading import Lock
from typing import Any, Sequence

RANDOM = "random"


def family_columns(column_map: Sequence[Any]) -> dict[str, tuple[int, ...]]:
    """Family -> its columns, in column-map order."""
    columns: dict[str, list[int]] = {}
    for entry in column_map:
        columns.setdefault(entry.family, []).append(int(entry.column))
    return {family: tuple(cols) for family, cols in columns.items()}


def choose_tile(
    column_map: Sequence[Any],
    num_rows: int,
    family: str = RANDOM,
    row: int | str = RANDOM,
    rng: _random.Random | None = None,
) -> tuple[int, int]:
    """Resolve a (family, row) choice to one (row, column) tile.

    `random` family draws uniformly over all columns, so each family appears in
    proportion to its column count; a named family draws among its own columns.
    """
    rng = rng or _random.Random()
    if family == RANDOM:
        candidates = tuple(int(entry.column) for entry in column_map)
    else:
        candidates = family_columns(column_map).get(family, ())
        if not candidates:
            raise ValueError(f"family {family!r} has no column in this grid")
    if row == RANDOM:
        chosen_row = rng.randrange(num_rows)
    else:
        chosen_row = int(row)
        if not 0 <= chosen_row < num_rows:
            raise ValueError(f"row {chosen_row} outside 0..{num_rows - 1}")
    return chosen_row, rng.choice(candidates)


def place_env_on_tile(terrain: Any, row: int, column: int, env_id: int = 0) -> Any:
    """Point env `env_id`'s level, type and origin at tile (row, column).

    Assignment only; the next reset puts the robot there. Returns the origin.
    """
    origins = getattr(terrain, "terrain_origins", None)
    if origins is None:
        raise RuntimeError(
            "the terrain has no per-tile origins; tile reset needs a generator grid"
        )
    num_rows, num_cols = int(origins.shape[0]), int(origins.shape[1])
    if not (0 <= row < num_rows and 0 <= column < num_cols):
        raise ValueError(
            f"tile ({row}, {column}) outside the {num_rows}x{num_cols} grid"
        )
    terrain.terrain_levels[env_id] = row
    terrain.terrain_types[env_id] = column
    terrain.env_origins[env_id] = origins[row, column]
    return origins[row, column]


def tile_readout(
    column_map: Sequence[Any], row: int, column: int, root_xyz=None
) -> str:
    """Panel markdown for the tile the last reset used."""
    entry = column_map[column]
    lines = [
        "**Reset tile**",
        f"row {row}, column {column}",
        f"family `{entry.family}`, sub-terrain `{entry.sub_terrain}`",
    ]
    if root_xyz is not None:
        x, y, z = (float(value) for value in root_xyz)
        lines.append(f"root after reset: ({x:.2f}, {y:.2f}, {z:.2f})")
    return "  \n".join(lines)


class TileChooser:
    """GUI family and row controls, plus the readout; applies the choice per reset."""

    def __init__(
        self,
        gui,
        terrain,
        column_map,
        num_rows: int,
        rng=None,
        *,
        family=RANDOM,
        row=RANDOM,
    ) -> None:
        self._terrain = terrain
        self._column_map = tuple(column_map)
        self._num_rows = int(num_rows)
        self._rng = rng or _random.Random()
        self._lock = Lock()
        self.family: str = family
        self.row: int | str = row
        self.last_tile: tuple[int, int] | None = None
        families = (RANDOM, *family_columns(self._column_map))
        rows = (RANDOM, *(str(r) for r in range(self._num_rows)))
        family_control = gui.add_dropdown(
            "Reset family", options=families, initial_value=self.family
        )
        row_control = gui.add_dropdown(
            "Reset row", options=rows, initial_value=str(self.row)
        )
        self._readout = gui.add_markdown("**Reset tile**  \nnot reset yet")

        @family_control.on_update
        def _family(event) -> None:
            with self._lock:
                self.family = event.target.value

        @row_control.on_update
        def _row(event) -> None:
            value = event.target.value
            with self._lock:
                self.row = RANDOM if value == RANDOM else int(value)

    def select(self, family: str = RANDOM, row: int | str = RANDOM) -> None:
        """Set the choice without the GUI (smoke scripts, tests)."""
        with self._lock:
            self.family, self.row = family, row

    def before_reset(self) -> tuple[int, int]:
        with self._lock:
            family, row = self.family, self.row
        tile = choose_tile(self._column_map, self._num_rows, family, row, self._rng)
        place_env_on_tile(self._terrain, *tile)
        self.last_tile = tile
        return tile

    def after_reset(self, root_xyz=None) -> str:
        assert self.last_tile is not None
        text = tile_readout(self._column_map, *self.last_tile, root_xyz)
        self._readout.content = text
        return text


class TileResetEnv:
    """Env proxy: every viewer reset first places env 0 on the chosen tile.

    Episode-end resets inside `step()` keep the current tile; only the viewer's
    reset (the Reset button, or the startup reset) draws a new one.
    """

    def __init__(self, env, chooser: TileChooser, root_xyz=None) -> None:
        self._env = env
        self._chooser = chooser
        self._root_xyz = root_xyz

    def reset(self):
        self._chooser.before_reset()
        result = self._env.reset()
        root = self._root_xyz() if self._root_xyz is not None else None
        line = self._chooser.after_reset(root)
        print("[trudi] " + line.replace("  \n", "; ").replace("**", ""), flush=True)
        return result

    def __getattr__(self, name: str):
        return getattr(self._env, name)
