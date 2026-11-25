"""analysis-metrics/v1: normalized long-form scalar frames, coverage gaps,
and conflict handling. Missing data never becomes zero."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from . import METRICS_SCHEMA


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass
class MetricFrame:
    """One long-form scalar observation. Every lineage field is retained."""

    run_id: str
    source_id: str
    source_row: int | None
    raw_key: str
    canonical_metric: str
    value: float
    unit: str
    aggregation: str  # mean | sum | value | rate | count | share
    axis_kind: str  # transitions | datetime | index
    axis_value: float
    window_count: int | None = None
    sample_count: int | None = None
    segment_id: str | None = None  # resume segment
    task_id: str | None = None
    env_profile: str | None = None
    policy_profile: str | None = None
    condition_id: str | None = None
    protocol_id: str | None = None
    # AZ WP-Q1: sha256 of the record's condition_identity (without episodes and
    # the condition label). Two series may overlay only when this matches;
    # historical records carry None and keep the label split.
    condition_fingerprint: str | None = None
    terrain_family: str | None = None
    terrain_row: int | None = None
    joint: str | None = None
    statistic: str | None = None  # mean | std | min | max | raw ...
    evidence_role: str = "descriptive"
    derived: dict[str, Any] = field(default_factory=dict)  # declared derivation lineage

    def __post_init__(self) -> None:
        if not _finite(self.value):
            raise ValueError(
                f"non-finite scalar for {self.raw_key!r}; use a CoverageGap, never a value"
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"schema_version": METRICS_SCHEMA}
        for key, value in self.__dict__.items():
            if key == "derived" and not value:
                continue
            payload[key] = value
        return payload

    def lineage_key(self) -> tuple[Any, ...]:
        """Identity used for duplicate/conflict decisions: everything except
        the schema marker."""
        return tuple(sorted((k, v) for k, v in self.to_dict().items()))


@dataclass
class CoverageGap:
    """Missing coverage is a record, never zero."""

    run_id: str
    source_id: str
    canonical_metric: str
    axis_kind: str
    axis_value: float | None
    reason: str
    raw_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": METRICS_SCHEMA,
            "kind": "coverage_gap",
            "run_id": self.run_id,
            "source_id": self.source_id,
            "raw_key": self.raw_key,
            "canonical_metric": self.canonical_metric,
            "axis_kind": self.axis_kind,
            "axis_value": self.axis_value,
            "reason": self.reason,
        }


@dataclass
class AdapterResult:
    """What one adapter returns for one source."""

    source_id: str
    frames: list[MetricFrame] = field(default_factory=list)
    coverage: list[CoverageGap] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    producer: dict[str, Any] = field(default_factory=dict)  # name, version, schema
    inputs: list[dict[str, Any]] = field(
        default_factory=list
    )  # hashed input identities
    raw_row_refs: list[dict[str, Any]] = field(
        default_factory=list
    )  # file+row/line pointers
    typed_assets: dict[str, Any] = field(
        default_factory=dict
    )  # non-scalar assets (actions...)

    def merge(self, other: "AdapterResult") -> "AdapterResult":
        return AdapterResult(
            source_id=self.source_id,
            frames=self.frames + other.frames,
            coverage=self.coverage + other.coverage,
            warnings=self.warnings + other.warnings,
            producer={**self.producer, **other.producer},
            inputs=self.inputs + other.inputs,
            raw_row_refs=self.raw_row_refs + other.raw_row_refs,
            typed_assets={**self.typed_assets, **other.typed_assets},
        )


def resolve_duplicates(
    frames: list[MetricFrame], chosen_source_ids: set[str] | None = None
) -> tuple[list[MetricFrame], list[dict[str, Any]]]:
    """Apply the conflict rules:

    - exact byte-identical duplicate records deduplicate (all lineage retained
      on the kept record);
    - records from different sources covering the same
      (run, canonical_metric, axis, condition, terrain, joint, statistic)
      conflict unless the request explicitly selected one source; conflicts
      are returned, never averaged.

    When chosen_source_ids is given, conflicted groups keep only the chosen
    sources' frames instead of reporting a conflict; a chosen set that still
    spans conflicting sources still conflicts. Same-source records with
    distinct lineage stay distinct observations.
    """
    kept: list[MetricFrame] = []
    conflicts: list[dict[str, Any]] = []
    groups: dict[tuple[Any, ...], list[MetricFrame]] = {}
    for frame in frames:
        key = (
            frame.run_id,
            frame.canonical_metric,
            frame.condition_id,
            frame.terrain_family,
            frame.terrain_row,
            frame.joint,
            frame.statistic,
            frame.axis_kind,
            frame.axis_value,
            frame.segment_id,
        )
        groups.setdefault(key, []).append(frame)
    for key, group in groups.items():
        if chosen_source_ids is not None and len({f.source_id for f in group}) > 1:
            group = [frame for frame in group if frame.source_id in chosen_source_ids]
            if not group:
                continue
        lineages = {frame.lineage_key() for frame in group}
        if len(lineages) == 1:
            kept.append(group[0])
            continue
        sources = sorted({frame.source_id for frame in group})
        if len(sources) > 1:
            conflicts.append(
                {
                    "run_id": key[0],
                    "canonical_metric": key[1],
                    "axis_value": key[8],
                    "sources": sources,
                    "resolution": "conflict",
                }
            )
        else:
            # One source, divergent lineage: distinct observations, not a
            # conflict and never a merge. Keep every record.
            kept.extend(group)
    return kept, conflicts
