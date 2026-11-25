"""rendering_stills (R1-R3): contact sheets from post-hoc clips, per run.

Input is the `clip_stills` asset (one per posthoc-clip manifest). Three
sheets, each only when its clips exist:

- stills-pair (R1): student vs the tile family's frozen forward-scan expert at
  the student's latest rendered checkpoint, same tiles (teacher manifests are
  keyed by the paired student transitions).
- stills-progress (R3): the student's earliest vs latest rendered checkpoint.
- stills-perturbed (R2): clean vs perturbed student clips at one checkpoint.

Clips are descriptive evidence, never a gate (data contract §2.6); every
caption says so. The table lists each still's clip hash and frame index.
Set ``crop_top_px`` in the analysis options to remove that many source pixel
rows from the top of every still. Zero preserves the uncropped sheet.
"""

from __future__ import annotations

from typing import Any

from ..errors import RequestError, UnavailableError
from ..metrics import AdapterResult
from .. import figures
from .base import (
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    table_payload,
)

FAMILY_ORDER = ("stairs", "slopes", "rough", "waves")
CAPTION = "Rendered post-hoc clips; descriptive, never a gate. Frames at fixed fractions of each clip."


def _assets(
    ctx: AnalysisContext, run: Any
) -> list[tuple[Any, dict[str, Any], AdapterResult]]:
    found = []
    for source in run.sources:
        if source.kind != "clip_stills":
            continue
        result = ctx.prepared.get(run.run_id, {}).get(source.source_id)
        if isinstance(result, AdapterResult) and "clip_stills" in result.typed_assets:
            found.append((source, result.typed_assets["clip_stills"], result))
    return found


def _by_tile(
    stills: list[dict[str, Any]],
) -> dict[tuple[str, int, int], dict[str, Any]]:
    return {(s["family"], s["row"], s["column"]): s for s in stills}


def _merged(
    found: list[tuple[Any, dict[str, Any], AdapterResult]],
    producer: str,
    *,
    perturbed: bool,
) -> dict[int, dict[tuple[str, int, int], dict[str, Any]]]:
    """transitions -> tile -> still, over every manifest of one producer and variant."""
    merged: dict[int, dict[tuple[str, int, int], dict[str, Any]]] = {}
    for _source, asset, _result in found:
        if asset["producer"] != producer:
            continue
        tiles = _by_tile([s for s in asset["stills"] if s["perturbed"] == perturbed])
        if tiles:
            merged.setdefault(asset["transitions"], {}).update(tiles)
    return merged


def _family_key(tile: tuple[str, int, int]) -> tuple[int, int, int]:
    family, row, column = tile
    order = FAMILY_ORDER.index(family) if family in FAMILY_ORDER else len(FAMILY_ORDER)
    return (order, row, column)


def _sheet_rows(
    variants: list[tuple[str, dict[tuple[str, int, int], dict[str, Any]]]],
) -> list[tuple[str, list[Any]]]:
    """Interleave variants per tile present in all of them."""
    common = set.intersection(*(set(tiles) for _name, tiles in variants))
    rows = []
    for tile in sorted(common, key=_family_key):
        family, row, column = tile
        for name, tiles in variants:
            rows.append((f"{family} r{row}c{column}\n{name}", tiles[tile]["frames"]))
    return rows


def run(ctx: AnalysisContext) -> AnalysisOutput:
    crop_top = ctx.parameters.get("crop_top_px", 0)
    if type(crop_top) is not int or crop_top < 0:
        raise RequestError("rendering_stills.crop_top_px must be a non-negative integer")
    output = AnalysisOutput(analysis="rendering_stills")
    lines: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    for run_record in ctx.runs:
        found = _assets(ctx, run_record)
        if not found:
            output.warnings.append(
                f"run {run_record.run_id!r} has no clip_stills source"
            )
            continue
        label = run_record.label
        fractions = found[0][1]["fractions"]
        columns = [f"{fraction:.0%} through the clip" for fraction in fractions]
        # Clean, perturbed and teacher clip sets of one checkpoint arrive as
        # separate manifests; merge per (variant, transitions), never overwrite.
        clean = _merged(found, "student", perturbed=False)
        perturbed = _merged(found, "student", perturbed=True)
        teacher = _merged(found, "ppo", perturbed=False)
        for source, asset, result in found:
            inputs.extend(result.inputs)
            refs.extend(result.raw_row_refs)
            for still in asset["stills"]:
                for fraction, index in zip(asset["fractions"], still["frame_indices"]):
                    lines.append(
                        {
                            "run_id": run_record.run_id,
                            "label": label,
                            "source_id": source.source_id,
                            "producer": still["producer"],
                            "perturbed": still["perturbed"],
                            "transitions": asset["transitions"],
                            "family": still["family"],
                            "row": still["row"],
                            "column": still["column"],
                            "fraction": fraction,
                            "frame_index": index,
                            "frame_count": still["frame_count"],
                            "clip": still["clip"],
                            "clip_sha256": still["clip_sha256"],
                            "episodes": still.get("episodes"),
                        }
                    )
        sheets: list[tuple[str, str, list[tuple[str, list[Any]]]]] = []
        if clean:
            latest = max(clean)
            if latest in teacher:
                rows = _sheet_rows(
                    [
                        (f"student {latest / 1e6:.0f}M", clean[latest]),
                        ("forward-scan expert", teacher[latest]),
                    ]
                )
                sheets.append(("stills-pair", f"Student vs expert — {label}", rows))
            if len(clean) > 1:
                earliest = min(clean)
                rows = _sheet_rows(
                    [
                        (f"{earliest / 1e6:.0f}M", clean[earliest]),
                        (f"{latest / 1e6:.0f}M", clean[latest]),
                    ]
                )
                sheets.append(
                    ("stills-progress", f"Early vs final checkpoint — {label}", rows)
                )
        for transitions, tiles in sorted(perturbed.items()):
            if transitions in clean:
                rows = _sheet_rows(
                    [("clean", clean[transitions]), ("perturbed", tiles)]
                )
                sheets.append(
                    ("stills-perturbed", f"Clean vs perturbed inputs — {label}", rows)
                )
                break
        for artifact_id, title, rows in sheets:
            if not rows:
                output.warnings.append(
                    f"{label}: {artifact_id} has no tile common to its clips"
                )
                continue
            if crop_top:
                if any(
                    crop_top >= frame.shape[0]
                    for _, frames in rows
                    for frame in frames
                ):
                    raise RequestError(
                        "rendering_stills.crop_top_px must be less than every still's height"
                    )
                rows = [
                    (label, [frame[crop_top:] for frame in frames])
                    for label, frames in rows
                ]

            def render(out, rows=rows, title=title, columns=columns):
                figures.stills_grid_figure(
                    rows, columns, suptitle=title, caption=CAPTION, out=out
                )

            output.figures.append(
                FigureArtifact(
                    artifact_id=artifact_id,
                    ext="png",
                    render=render,
                    run_id=run_record.run_id,
                )
            )
    if not lines:
        raise UnavailableError("no run carries a rendered clip")
    payload = table_payload(
        ctx=ctx,
        analysis="rendering_stills",
        run_id=None,
        run_ids=sorted({line["run_id"] for line in lines}),
        frames=[],
        metadata={"rows": lines, "frame_policy": "floor(fraction * (frame_count - 1))"},
        inputs=inputs,
        row_refs=refs,
    )
    output.tables.append(
        TableArtifact(artifact_id="stills", payload=payload, csv_rows=lines)
    )
    return output
