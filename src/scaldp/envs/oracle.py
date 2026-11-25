"""Optional label wrappers for already constructed environment adapters.
Scope: ConstantFamilyLabels, OracleLabelEnv and the with_oracle /
with_constant_family composers; they attach a label source from the
supervision.oracle contract to an already built adapter.
Non-goals: No environment construction, reset, close or step; no teacher
loading, guidance selection or lifecycle assembly.
Shapes: OracleLabelBatch fields are (num_envs,) long/bool tensors;
ConstantFamilyLabels validates an optional root_positions_xy of shape
(num_envs, 2).
Dtype/device: Label tensors are built on the declared torch.device (long labels,
bool masks); root positions keep the adapter's own device and dtype.
RNG: No random draws; wrappers never reset or advance the wrapped adapter.
Gradients: Label construction adds no learner graph.
State identity: OracleLabelEnv keeps the adapter, labels and column_map identity
and delegates unknown attributes to the wrapped adapter; with_constant_family
records the family name on the wrapper.
Configuration: with_oracle builds OracleTerrainLabels from the adapter's mixed
geometry recipe (families, rows, columns, sizes); with_constant_family labels
every row with one explicit family for gridless tasks.
"""

from __future__ import annotations

from typing import Any
import torch

from scaldp.envs.oracle_labels import OracleLabelBatch, OracleTerrainLabels


class ConstantFamilyLabels:
    """Label every row with one declared family for a gridless task."""

    def __init__(self, num_envs: int, device: torch.device, family: str) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.families = (str(family),)

    def labels(self, root_positions_xy: torch.Tensor | None = None) -> OracleLabelBatch:
        if root_positions_xy is not None and (
            root_positions_xy.ndim != 2 or root_positions_xy.shape != (self.num_envs, 2)
        ):
            raise ValueError(
                "constant family labels require one XY row per environment"
            )
        one = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        zero = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        return OracleLabelBatch(
            labels=zero,
            columns=zero,
            rows=zero,
            column_in_range=one,
            row_in_range=one,
        )


class OracleLabelEnv:
    """Attach a label source to an adapter without resetting or closing it twice."""

    def __init__(self, adapter: Any, labels: Any) -> None:
        self.adapter = adapter
        self.oracle = labels
        self.column_map = getattr(labels, "column_map", ())

    def __getattr__(self, name: str) -> Any:
        # R9 retained: getattr only in OracleLabelEnv.__getattr__. Forward only the existing wrapper
        # attribute access to its wrapped environment. Labels and validity remain separate. Never
        # load teachers or select supervision through attribute delegation.
        return getattr(self.adapter, name)

    def root_xy(self) -> torch.Tensor:
        return self.adapter.root_xy()

    def terrain_labels(self) -> OracleLabelBatch:
        if isinstance(self.oracle, ConstantFamilyLabels):
            return self.oracle.labels()
        return self.oracle.labels(self.root_xy())


def with_oracle(adapter: Any) -> OracleLabelEnv:
    """Compose the geometry recipe's family/position metadata as an oracle source."""
    recipe = getattr(adapter, "recipe", None)
    if recipe is None:
        raise ValueError(
            "oracle labels require an adapter with a resolved mixed geometry recipe"
        )
    labels = OracleTerrainLabels(
        recipe.column_map,
        families=recipe.families,
        num_rows=recipe.num_rows,
        num_cols=recipe.num_cols,
        size_x=recipe.size_x,
        size_y=recipe.size_y,
    )
    return OracleLabelEnv(adapter, labels)


def with_constant_family(adapter: Any, family: str) -> OracleLabelEnv:
    labels = ConstantFamilyLabels(adapter.num_envs, adapter.device, family)
    wrapped = OracleLabelEnv(adapter, labels)
    wrapped.family = str(family)
    return wrapped


__all__ = [
    "ConstantFamilyLabels",
    "OracleLabelEnv",
    "with_oracle",
    "with_constant_family",
]
