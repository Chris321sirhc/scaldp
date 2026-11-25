"""Compatibility forwarder. Logic lives in trudi.supervision.oracle.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.supervision.oracle import (
    dataclass,
    Sequence,
    ordered_families,
    TerrainColumn,
    OracleLabelBatch,
    OracleTerrainLabels,
    route_switches,
)

__all__ = [
    "dataclass",
    "Sequence",
    "ordered_families",
    "TerrainColumn",
    "OracleLabelBatch",
    "OracleTerrainLabels",
    "route_switches",
]
