"""Deterministic output: stable artifact names, JSON/CSV writers, and the
runner-owned plan for reruns and stale-artifact removal."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import RequestError


@dataclass
class PlannedArtifact:
    analysis: str
    artifact_id: str
    media: str  # json | csv | png
    stable_name: str  # file name inside its directory
    relative_path: str  # posix path below the output root
    required: bool
    payload: Any = None  # tables: dict; figures: None (rendered later)
    csv_rows: list[dict[str, Any]] | None = None
    csv_compression: str | None = None
    figure_render: Any = None  # callable(out_path) -> bytes written


@dataclass
class OutputPlan:
    output_dir: Path
    artifacts: list[PlannedArtifact] = field(default_factory=list)
    bundle: dict[str, Any] = field(default_factory=dict)

    def by_relative(self) -> dict[str, PlannedArtifact]:
        return {item.relative_path: item for item in self.artifacts}


def _sanitize(text: str) -> str:
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", lowered)
    cleaned = re.sub(r"([._-])\1+", r"\1", cleaned)  # collapse separator repeats
    return cleaned.strip("-._")


def stable_name(
    analysis: str, run_id: str, condition: str | None, artifact_id: str, ext: str
) -> str:
    """Deterministic artifact file name from analysis, stable selector id,
    condition, and artifact id, sanitized to [a-z0-9._-] with repeated
    separators collapsed; ext is appended. Collisions are rejected by the
    duplicate-path check in plan_outputs."""
    base = f"{analysis}-{run_id}-{condition or 'all'}-{artifact_id}"
    name = _sanitize(base)
    suffix = _sanitize(ext)
    return f"{name}.{suffix}" if suffix else name


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """indent=2, sort_keys=True, trailing newline; bytes are deterministic."""
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def csv_text(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Deterministic CSV export of frame dicts; None becomes an empty cell."""
    if not rows:
        return ""
    if columns is None:
        seen: list[str] = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.append(key)
        columns = seen
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return buffer.getvalue()


FIGURE_MEDIA = ("png", "svg")


def plan_outputs(
    output_dir: Path,
    statuses: list[dict[str, Any]],
    prior_bundle: dict[str, Any] | None,
) -> OutputPlan:
    """Plan every artifact path, reject collisions, and decide which stale
    runner-owned artifacts from prior_bundle to remove (unless the prior
    manifest marked them stale-and-excluded).

    Each status entry carries: analysis, artifact_id, media, required, and
    optionally run_id, condition, payload, csv_rows, csv_compression,
    figure_render. Table
    media land under <analysis>/tables/, figure media under
    <analysis>/figures/.
    """
    artifacts: list[PlannedArtifact] = []
    claimed: set[str] = set()
    for status in statuses:
        media = status["media"]
        csv_compression = status.get("csv_compression")
        if csv_compression not in (None, "gzip"):
            raise RequestError(f"unsupported CSV compression {csv_compression!r}")
        if media != "csv" and csv_compression is not None:
            raise RequestError("CSV compression is only valid for CSV artifacts")
        extension = "csv.gz" if media == "csv" and csv_compression == "gzip" else media
        name = stable_name(
            status["analysis"],
            status.get("run_id") or "all",
            status.get("condition"),
            status["artifact_id"],
            extension,
        )
        folder = "figures" if media in FIGURE_MEDIA else "tables"
        relative = f"{status['analysis']}/{folder}/{name}"
        if relative in claimed:
            raise RequestError(f"artifact path collision: {relative}")
        claimed.add(relative)
        artifacts.append(
            PlannedArtifact(
                analysis=status["analysis"],
                artifact_id=status["artifact_id"],
                media=media,
                stable_name=name,
                relative_path=relative,
                required=bool(status.get("required", False)),
                payload=status.get("payload"),
                csv_rows=status.get("csv_rows"),
                csv_compression=csv_compression,
                figure_render=status.get("figure_render"),
            )
        )
    planned = {item.relative_path for item in artifacts}
    remove: list[str] = []
    if prior_bundle:
        for entry in prior_bundle.get("artifacts", []):
            relative = entry.get("relative_path") if isinstance(entry, dict) else None
            if not relative or relative in planned:
                continue
            if entry.get("stale") is True and entry.get("excluded") is True:
                continue
            remove.append(relative)
    return OutputPlan(
        output_dir=output_dir,
        artifacts=artifacts,
        bundle={"remove": sorted(remove)},
    )
