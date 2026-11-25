"""Scope: Terrain column labels and independent learning-valid masks.
Inherits: manifests supplies family order; terrain_grid supplies column records.
Non-goals: No trainer orchestration, environment/reward identity definitions or logging lifecycle.
Shapes: Positions (B,3) to labels and validity (B,).
Dtype/device: Tensor math retains input dtype/device; loaders honor their requested device.
RNG: No random draws.
Gradients: Teacher targets and validity gates stay stopped; score/student loss remains differentiable.
State identity: File relocation adds no registered modules, buffers or parameter nesting.
Configuration: Existing validated options and refusal behavior remain; no RS-F1 support.

The oracle terrain-label source for the unified TruDi student (I6, D10 = oracle).

D10 is answered: a learned router is not a required contribution, so the student trains
and evaluates under **oracle routing**. That makes this module the crux of I6 -- it is
where the per-environment terrain label comes from at every step.

The mechanism is not new. ``scripts/ppo_router_demo.py``'s ``OraclePpoDispatcher``
already resolves a route from the robot's current world position, and its grid math now
lives in :mod:`trudi.envs.terrain`. This module is the batched form of the same rule:
one label per environment per step, in the locked ``ordered_families`` order, so student
head *i* and teacher *i* are the same terrain.

Three properties of mjlab's curriculum generator this leans on, each a fact rather than
an assumption (``mjlab/terrains/terrain_generator.py``):

1. With ``curriculum=True`` every column is ONE sub-terrain type, chosen deterministically
   from the normalized proportions. The row is the difficulty level.
2. So the terrain family depends on the COLUMN alone. A robot that walks past the last
   row still has a correct family label; only a column outside the grid makes the label
   untrustworthy. ``row_in_range`` is therefore reported but never gates learning.
3. The terrain-level curriculum moves environments between rows, never columns. An
   environment's family changes only when the robot itself moves in world *y*, which is
   exactly the case oracle routing exists to handle.

Why the labels are always in range while validity is a separate mask: acting must always
produce an action, so an out-of-grid column is clamped to the nearest one and the student
still has a head to sample from. Learning must never consume a guessed label, so
``valid`` is what the trainer uses to gate distillation. Neither half is silent.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from scaldp.envs.terrain import TerrainColumn, ordered_families


@dataclass(frozen=True)
class OracleLabelBatch:
    """One oracle resolution for a whole vectorized environment.

    ``labels`` is always a usable head index; ``valid`` says which of them the simulator
    actually vouches for.
    """

    labels: torch.Tensor  # (num_envs,) long, clamped into 0..len(families)-1
    columns: torch.Tensor  # (num_envs,) long, unclamped grid column
    rows: torch.Tensor  # (num_envs,) long, unclamped grid row
    column_in_range: torch.Tensor  # (num_envs,) bool -- the label is trustworthy
    row_in_range: torch.Tensor  # (num_envs,) bool -- diagnostic only

    @property
    def valid(self) -> torch.Tensor:
        """The mask that gates learning: a label resolved from a real grid column."""
        return self.column_in_range

    @property
    def valid_fraction(self) -> float:
        return float(self.column_in_range.float().mean())

    def family_counts(self, num_families: int) -> torch.Tensor:
        """Per-family visit counts over the valid environments, for telemetry."""
        return torch.bincount(self.labels[self.column_in_range], minlength=num_families)


class OracleTerrainLabels:
    """Batched position -> terrain label over one curriculum terrain grid.

    Constructed once per environment, then called every step with the robots' world XY.
    The per-environment Python loop in ``OraclePpoDispatcher`` is fine for one viewer
    environment and unusable at the 1024-4096 environments the campaign trains with, so
    the resolution here is a tensor operation over a precomputed column -> label table.
    """

    def __init__(
        self,
        column_map: Sequence[TerrainColumn],
        *,
        families: Sequence[str],
        num_rows: int,
        num_cols: int,
        size_x: float,
        size_y: float,
    ) -> None:
        self.families = ordered_families(families)
        if not self.families:
            raise ValueError("an oracle label source needs at least one terrain family")
        if num_rows <= 0 or num_cols <= 0:
            raise ValueError("terrain grid dimensions must be positive")
        if not (float(size_x) > 0.0 and float(size_y) > 0.0):
            raise ValueError("terrain cell sizes must be positive")
        column_map = tuple(column_map)
        if len(column_map) != num_cols:
            raise ValueError("column map length must equal num_cols")
        if tuple(item.column for item in column_map) != tuple(range(num_cols)):
            raise ValueError("column map must contain every column in order")
        unknown = sorted({item.family for item in column_map} - set(self.families))
        if unknown:
            # Fail closed rather than clamp: a column whose family has no head would
            # otherwise be silently routed to some other family's specialist.
            raise ValueError(
                f"terrain columns name families {unknown} that are not in {list(self.families)}"
            )
        self.column_map = column_map
        self.num_rows = int(num_rows)
        self.num_cols = int(num_cols)
        self.size_x = float(size_x)
        self.size_y = float(size_y)
        self.column_labels = tuple(
            self.families.index(item.family) for item in column_map
        )
        self._table: torch.Tensor | None = None

    def label_of(self, family: str) -> int:
        return self.families.index(family)

    def families_served(self) -> tuple[str, ...]:
        """The families this grid actually exposes, in label order."""
        present = {item.family for item in self.column_map}
        return tuple(family for family in self.families if family in present)

    def _lookup(self, device: torch.device) -> torch.Tensor:
        if self._table is None or self._table.device != device:
            self._table = torch.tensor(
                self.column_labels, dtype=torch.long, device=device
            )
        return self._table

    def labels(self, root_positions_xy: torch.Tensor) -> OracleLabelBatch:
        """Resolve one terrain label per environment from world XY positions."""
        if root_positions_xy.ndim != 2 or root_positions_xy.shape[1] != 2:
            raise ValueError(
                f"root positions must be (num_envs, 2), got {tuple(root_positions_xy.shape)}"
            )
        if not torch.isfinite(root_positions_xy).all():
            # A non-finite root position is a diverged simulator, not a routing event.
            raise FloatingPointError("non-finite robot root position")
        positions = root_positions_xy.to(dtype=torch.float32)
        rows = torch.floor(
            (positions[:, 0] + self.num_rows * self.size_x / 2.0) / self.size_x
        ).long()
        columns = torch.floor(
            (positions[:, 1] + self.num_cols * self.size_y / 2.0) / self.size_y
        ).long()
        row_in_range = (rows >= 0) & (rows < self.num_rows)
        column_in_range = (columns >= 0) & (columns < self.num_cols)
        clamped = columns.clamp(0, self.num_cols - 1)
        labels = self._lookup(positions.device)[clamped]
        return OracleLabelBatch(
            labels=labels,
            columns=columns,
            rows=rows,
            column_in_range=column_in_range,
            row_in_range=row_in_range,
        )


def route_switches(previous: torch.Tensor | None, current: torch.Tensor) -> int:
    """Count environments whose family changed between two steps.

    The honest switch measurement is the one without hysteresis
    (``docs/reference/ppo-router-visualization-plan.md``); ``routing.py:Hysteresis`` is the
    NAMED remedy if boundary chatter turns out to matter, not a default.
    """
    if previous is None:
        return 0
    if previous.shape != current.shape:
        raise ValueError("switch count needs two label tensors of the same shape")
    return int((previous != current).sum())


__all__ = [
    "dataclass",
    "Sequence",
    "ordered_families",
    "TerrainColumn",
    "OracleLabelBatch",
    "OracleTerrainLabels",
    "route_switches",
]

# Preserve historical __module__ for moved pickle-visible dataclasses/classes
OracleLabelBatch.__module__ = "scaldp.supervision.oracle"
OracleTerrainLabels.__module__ = "scaldp.supervision.oracle"
