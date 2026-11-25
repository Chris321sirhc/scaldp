"""Compatibility forwarder. Logic lives in scaldp.supervision.oracle.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.supervision.oracle import (
    OracleLabelBatch,
    OracleTerrainLabels,
    Sequence,
    TerrainColumn,
    dataclass,
    ordered_families,
    route_switches,
)

__all__ = [
    "OracleLabelBatch",
    "OracleTerrainLabels",
    "Sequence",
    "TerrainColumn",
    "dataclass",
    "ordered_families",
    "route_switches",
]
