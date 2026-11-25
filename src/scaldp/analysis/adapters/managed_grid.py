"""Managed checkpoint-grid reader (EF6b): `grid.json` plus its verified cells.

A checkpoint grid is the directory `scripts/eval_checkpoint_grid.py` writes:
`grid.json`, and per checkpoint `<transitions>/out/<cell-id>/` managed
attempts. Every listed cell goes through `read_managed_attempt_source`, the
V001 carve-out onto `read_verified_attempt`; this module verifies nothing
itself and imports nothing from `scaldp.eval`. On top of that it refuses a
grid that is not complete, a cell directory the grid does not list (or the
reverse), and a cell whose verified checkpoint or transitions disagree with
the grid record or whose training run differs from the other cells.

Managed metrics enter analysis under their own versioned canonical names
(`task_return_v1`, `travel_v1/path_length`, ...). They never take a legacy
name such as `return` or `path_efficiency`, so a shared wire name cannot pool
managed and legacy evidence. Each frame carries a managed condition
fingerprint: the hash of the cell identity without its cell and policy parts,
combined over the condition's rows at that checkpoint. Different sensors,
worlds, seeds, rows or runtimes therefore never share an overlay group.

A re-score (H-E157/H-E159) writes `<run>/rescore-<rule id>/` beside
`managed-grid/`: a grid of the same shape, `kind: rescore`, covering some
conditions at some checkpoints. Reading `managed-grid/` overlays it by default
(`overlay_rescore`): at each re-scored checkpoint, every re-scored condition the
managed grid scores there comes whole from the re-score. A condition never
takes rows from both, and every cell, frame and gap records its source
directory. Two artifact_map keys steer this and never reach the verifier:
`rescore: off` reads `managed-grid/` alone, and `runtime-evidence-candidates`
(paths joined by os.pathsep) lets each cell bind to the receipt whose sha256 its
`runtime-verification.json` recorded, because a re-score ran from another deploy.

A harvested correction (the 2026-10-27 correction campaign) keeps its re-score
grids outside the run directory, under
`<campaign>/harvest/<site>/<campaign>/<run>/rescore-*/`. Two further
artifact_map keys bind such a grid: `rescore-dir` (its directory) and
`rescore-root` (a local root that relocates the remote run directory its cells
recorded, holding the training checkpoints and the re-score producer files).
The same whole-condition overlay and every admission check apply unchanged; a
local re-score directory beside the grid and the declared one together refuse.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from ..errors import AnalysisError, ProfileConflictError
from ..metrics import AdapterResult, CoverageGap, MetricFrame
from ..selector import RunRecord, SourceRef
from .common import _finite, _read_json
from .managed import read_managed_attempt_source

GRID_FILE = "grid.json"
GRID_DIR = "managed-grid"
RESCORE_PREFIX = "rescore-"
RESCORE_KEY = "rescore"  # artifact_map: "off" reads managed-grid/ alone
CANDIDATES_KEY = (
    "runtime-evidence-candidates"  # artifact_map: os.pathsep-joined receipts
)
RESCORE_DIR_KEY = "rescore-dir"  # artifact_map: harvested re-score grid directory
RESCORE_ROOT_KEY = (
    "rescore-root"  # artifact_map: local root relocating the harvested run dir
)
EVIDENCE_KEY = "runtime-evidence"  # scaldp.eval.saved_results.EVIDENCE_MAP_KEY
_READER_KEYS = (RESCORE_KEY, CANDIDATES_KEY, RESCORE_DIR_KEY, RESCORE_ROOT_KEY)

# Scalar metrics: summary id -> [(canonical, mean key, CI key, sd key, unit)].
# Units are the evaluator's own unit strings, verbatim.
SCALAR_METRICS: dict[str, tuple[tuple[str, str, str, str | None, str], ...]] = {
    "task_return_v1": (
        ("task_return_v1", "mean", "trial_ci_95", "population_sd", "native_reward"),
    ),
    "survival_v1": (
        (
            "survived_to_horizon_v1",
            "survived_to_horizon_fraction",
            "survived_to_horizon_trial_ci_95",
            None,
            "fraction",
        ),
        (
            "survival_seconds_v1",
            "survival_seconds_mean",
            "survival_seconds_trial_ci_95",
            None,
            "s",
        ),
    ),
    "fall_v1": (
        ("fall_v1", "mean", "trial_ci_95", "population_sd", "episode_fraction"),
    ),
    "tracking_xy_v1": (
        ("tracking_xy_v1", "mean", "trial_ci_95", "population_sd", "m/s"),
    ),
    "tracking_yaw_v1": (
        ("tracking_yaw_v1", "mean", "trial_ci_95", "population_sd", "rad/s"),
    ),
}

# travel_v1 field -> unit (eval/metrics.py `travel_v1` episode units).
TRAVEL_FIELDS: dict[str, str] = {
    "path_length": "m",
    "displacement": "m",
    "straightness": "ratio",
    "commanded_path": "m",
    "path_efficiency": "ratio",
    "displacement_efficiency": "ratio",
    "command_progress": "m",
    "command_progress_efficiency": "ratio",
}

# Every canonical managed metric in emission order.
MANAGED_CANONICAL: tuple[tuple[str, str], ...] = tuple(
    (canonical, unit)
    for entries in SCALAR_METRICS.values()
    for canonical, _mean, _ci, _sd, unit in entries
) + tuple((f"travel_v1/{name}", unit) for name, unit in TRAVEL_FIELDS.items())

# Statistics a managed frame can carry besides the mean.
SPREAD_STATISTICS = ("std", "ci95_low", "ci95_high")

_HEX64 = re.compile("[a-f0-9]{64}")


def _refuse(source: SourceRef, message: str) -> AnalysisError:
    return AnalysisError(f"managed grid {source.source_id!r}: {message}")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def cell_condition_fingerprint(identity: dict[str, Any]) -> str:
    """Hash of a trial identity without the parts that name the cell or policy."""
    world = {
        key: value
        for key, value in identity.items()
        if key not in ("cell", "policy", "identity_sha256")
    }
    return hashlib.sha256(_canonical(world).encode()).hexdigest()


def _grid_record(source: SourceRef, grid: Any) -> list[dict[str, Any]]:
    if not isinstance(grid, dict):
        raise _refuse(source, "grid.json is not an object")
    if grid.get("state") != "complete":
        raise _refuse(
            source, f"grid state is {grid.get('state')!r}; only complete grids are read"
        )
    checkpoints = grid.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise _refuse(source, "grid lists no checkpoints")
    seen: set[int] = set()
    for entry in checkpoints:
        transitions = entry.get("transitions") if isinstance(entry, dict) else None
        cells = entry.get("cells") if isinstance(entry, dict) else None
        if (
            type(transitions) is not int
            or transitions <= 0
            or not isinstance(entry.get("checkpoint_sha256"), str)
            or not _HEX64.fullmatch(entry["checkpoint_sha256"])
            or not isinstance(cells, list)
            or not cells
            or any(not isinstance(cell, str) or not cell for cell in cells)
            or len(set(cells)) != len(cells)
        ):
            raise _refuse(source, f"malformed checkpoint record {entry!r}")
        if transitions in seen:
            raise _refuse(source, f"duplicate checkpoint transitions {transitions}")
        seen.add(transitions)
    return sorted(checkpoints, key=lambda entry: entry["transitions"])


def _evidence_sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _declared_rescore(source: SourceRef) -> tuple[Path, Path] | None:
    """(grid directory, relocation root) of a declared harvested re-score.

    None when the source declares none. The two keys come together or not at
    all, and both must name existing absolute paths; a re-score grid without
    its relocation root cannot be read.
    """
    declared = source.artifact_map.get(RESCORE_DIR_KEY)
    root = source.artifact_map.get(RESCORE_ROOT_KEY)
    if not declared and not root:
        return None
    if not declared or not root:
        raise _refuse(
            source,
            f"artifact_map keys {RESCORE_DIR_KEY!r} and {RESCORE_ROOT_KEY!r} name a "
            "harvested re-score together or not at all",
        )
    directory, relocation = Path(declared), Path(root)
    for path, key in ((directory, RESCORE_DIR_KEY), (relocation, RESCORE_ROOT_KEY)):
        if not path.is_absolute():
            raise _refuse(source, f"artifact_map {key!r} must be an absolute path")
        if not path.is_dir():
            raise _refuse(source, f"artifact_map {key!r} is not a directory: {path}")
    return directory, relocation


def _relocated_run_root(
    source: SourceRef, mapping: dict[str, str], relocation: Path
) -> dict[str, str]:
    """A child artifact_map whose run-dir relocation points at the mirror root.

    Harvested re-score cells record the same remote run directory as the base
    grid, but their checkpoints and producer files only exist together under
    the relocation root, so exactly that entry moves; receipt bindings and
    candidates pass through untouched, and the declaration keys stop here.
    """
    run_root = source.run_dir.resolve(strict=False)
    keep = {
        key: value
        for key, value in mapping.items()
        if key not in (RESCORE_DIR_KEY, RESCORE_ROOT_KEY)
    }
    return {
        key: str(relocation)
        if Path(value).resolve(strict=False) == run_root
        else value
        for key, value in keep.items()
    }


def _child_map(source: SourceRef, directory: Path) -> dict[str, str]:
    """The verifier's artifact_map for one cell: reader keys out, receipt chosen."""
    mapping = {k: v for k, v in source.artifact_map.items() if k not in _READER_KEYS}
    candidates = [
        p for p in source.artifact_map.get(CANDIDATES_KEY, "").split(os.pathsep) if p
    ]
    if not candidates:
        return mapping
    try:
        recorded = json.loads(
            (directory / "runtime-verification.json").read_text()
        ).get("evidence_sha256")
    except (OSError, ValueError):
        recorded = None
    matches = [p for p in candidates if recorded and _evidence_sha(Path(p)) == recorded]
    if not matches:
        raise _refuse(
            source,
            f"{directory.name}: recorded runtime evidence {str(recorded)[:12]}… matches "
            f"none of {len(candidates)} candidate receipts",
        )
    mapping[EVIDENCE_KEY] = matches[0]
    return mapping


def _attempt(
    source: SourceRef, run: RunRecord, transitions: int, cell: str, directory: Path
) -> dict[str, Any]:
    child = SourceRef(
        source_id=f"{source.source_id}/{transitions}/{cell}",
        kind="managed_attempt",
        declared_path=str(Path(str(transitions)) / "out" / cell),
        condition=None,
        schema="verified_attempt",
        axis_mapping={},
        run_dir=source.run_dir,
        resolved_path=directory,
        artifact_map=_child_map(source, directory),
    )
    try:
        return read_managed_attempt_source(child, run).typed_assets["verified_attempt"]
    except AnalysisError:
        raise
    except (ValueError, OSError, KeyError) as error:
        # The verifier refuses with ValueError (VerifiedAttemptRefused keeps its
        # reason); surface it as an input error that names the cell.
        raise _refuse(
            source, f"{transitions}/{cell}: {type(error).__name__}: {error}"
        ) from error


def _pair(value: Any) -> tuple[float, float] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(_finite(item) for item in value)
    ):
        return float(value[0]), float(value[1])
    return None


def _metric_entries(summary: dict[str, Any]):
    """(summary metric id, canonical, unit, item, mean, CI, SD) per recorded value."""
    metrics = summary.get("metrics", {})
    for metric_id, entries in SCALAR_METRICS.items():
        item = metrics.get(metric_id)
        if not isinstance(item, dict):
            continue
        for canonical, mean_key, ci_key, sd_key, unit in entries:
            yield (
                metric_id,
                canonical,
                unit,
                item,
                item.get(mean_key),
                item.get(ci_key),
                item.get(sd_key) if sd_key else None,
            )
    travel = metrics.get("travel_v1")
    if isinstance(travel, dict):
        fields = travel.get("fields") or {}
        for name, unit in TRAVEL_FIELDS.items():
            item = fields.get(name)
            if not isinstance(item, dict):
                continue
            yield (
                "travel_v1",
                f"travel_v1/{name}",
                unit,
                item,
                item.get("mean"),
                item.get("trial_ci_95"),
                item.get("population_sd"),
            )


def read_managed_grid_source(
    source: SourceRef, run: RunRecord, *, checkpoints: set[int] | None = None
) -> AdapterResult:
    """Verified MetricFrames, per-cell rows and gaps for one checkpoint grid,
    with the run's re-score overlaid (module doc).

    An explicit checkpoint set verifies only those checkpoints, including their
    re-scores. The default still requires the entire grid. Selection never
    relaxes cell admission, grid structure or whole-condition overlay checks.
    """
    if source.resolved_path is None:
        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")
    root = Path(source.resolved_path)
    result = _read_grid(source, run, root, checkpoints=checkpoints)
    label = root.name
    asset = result.typed_assets["managed_grid"]
    asset["cells"] = [{**cell, "source": label} for cell in asset["cells"]]
    for frame in result.frames:
        frame.derived["source"] = label
    mode = source.artifact_map.get(RESCORE_KEY, "auto")
    if mode not in ("auto", "off"):
        raise _refuse(
            source, f"artifact_map {RESCORE_KEY!r} is {mode!r}; use 'auto' or 'off'"
        )
    if mode == "off" or root.name != GRID_DIR:
        return result
    declared = _declared_rescore(source)
    found = rescore_dirs(root.parent)
    if declared is not None and found:
        raise _refuse(
            source,
            f"artifact_map {RESCORE_DIR_KEY!r} and local re-score directories "
            f"{[p.name for p in found]} both exist; which one holds the thesis "
            "numbers is ambiguous",
        )
    if not found and declared is None:
        return result
    if len(found) > 1:
        raise _refuse(
            source,
            f"{len(found)} re-score directories {[p.name for p in found]}; "
            "which one holds the thesis numbers is ambiguous",
        )
    if found:
        return _overlay_result(source, run, result, found[0], checkpoints=checkpoints)
    directory, relocation = declared
    return _overlay_result(
        source,
        run,
        result,
        directory,
        checkpoints=checkpoints,
        relocation=relocation,
    )


def _overlay_result(
    source: SourceRef,
    run: RunRecord,
    base: AdapterResult,
    directory: Path,
    *,
    checkpoints: set[int] | None = None,
    relocation: Path | None = None,
) -> AdapterResult:
    child = SourceRef(
        source_id=f"{source.source_id}/{directory.name}",
        kind=source.kind,
        declared_path=str(Path(source.declared_path).parent / directory.name),
        condition=source.condition,
        schema=source.schema,
        axis_mapping=dict(source.axis_mapping),
        run_dir=source.run_dir,
        resolved_path=directory,
        artifact_map=dict(source.artifact_map),
    )
    if relocation is not None:
        child.declared_path = str(directory)
        child.artifact_map = _relocated_run_root(source, source.artifact_map, relocation)
    record = _read_json(directory / GRID_FILE, what="re-score grid")
    selected = checkpoints
    if checkpoints is not None:
        selected = checkpoints & {
            entry["transitions"] for entry in _grid_record(child, record)
        }
        if not selected:
            return base
    other = _read_grid(child, run, directory, checkpoints=selected)
    asset = overlay_rescore(
        base.typed_assets["managed_grid"],
        other.typed_assets["managed_grid"],
        record,
        base_label=GRID_DIR,
        rescore_label=directory.name,
    )
    swapped = {
        (item["transitions"], item["condition"])
        for item in asset["sources"]["rescored"]
    }

    def replaced(transitions: Any, text: str) -> bool:
        # Gap reasons and row refs name the cell id, which carries --<condition>--.
        return any(t == transitions and f"--{c}--" in text for t, c in swapped)

    for frame in other.frames:
        frame.derived["source"] = directory.name
    base.frames = [
        f for f in base.frames if (f.axis_value, f.condition_id) not in swapped
    ] + other.frames
    base.coverage = [
        g for g in base.coverage if not replaced(g.axis_value, g.reason)
    ] + other.coverage
    base.inputs.extend(other.inputs)
    base.raw_row_refs = [
        r
        for r in base.raw_row_refs
        if not replaced(int(Path(r["path"]).parts[-4]), r["path"])
    ] + other.raw_row_refs
    base.typed_assets["managed_grid"] = asset
    return base


def _read_grid(
    source: SourceRef,
    run: RunRecord,
    root: Path,
    *,
    checkpoints: set[int] | None = None,
) -> AdapterResult:
    grid_path = root / GRID_FILE
    if not grid_path.is_file():
        raise _refuse(source, f"{grid_path} is missing")
    grid = _read_json(grid_path, what="managed grid")
    entries = _grid_record(source, grid)
    if checkpoints is not None:
        missing = checkpoints - {entry["transitions"] for entry in entries}
        if not checkpoints or missing:
            raise _refuse(
                source, f"empty or absent checkpoint selection: {sorted(checkpoints)}"
            )
        entries = [entry for entry in entries if entry["transitions"] in checkpoints]
    result = AdapterResult(source_id=source.source_id)
    result.producer = {
        "name": "scaldp.analysis.adapters.managed_grid",
        "verifier": "scaldp.eval.saved_results.read_verified_attempt",
        "schema": "managed-checkpoint-grid",
    }
    result.inputs.append(
        {
            "path": str(grid_path),
            "sha256": hashlib.sha256(grid_path.read_bytes()).hexdigest(),
        }
    )

    training: dict[str, Any] | None = None
    cells_out: list[dict[str, Any]] = []
    frames: list[MetricFrame] = []
    for entry in entries:
        transitions = entry["transitions"]
        out = root / str(transitions) / "out"
        on_disk = (
            {path.name for path in out.iterdir() if path.is_dir()}
            if out.is_dir()
            else set()
        )
        listed = set(entry["cells"])
        if on_disk != listed:
            raise _refuse(
                source,
                f"checkpoint {transitions}: cell directories "
                f"missing={sorted(listed - on_disk)} unlisted={sorted(on_disk - listed)}",
            )
        verified_cells = []
        for cell in entry["cells"]:
            verified = _attempt(source, run, transitions, cell, out / cell)
            resolved = verified["resolved"]
            provenance = resolved["policy"]["provenance"]
            if verified["checkpoint"]["sha256"] != entry["checkpoint_sha256"]:
                raise _refuse(
                    source,
                    f"{transitions}/{cell}: verified checkpoint "
                    f"{verified['checkpoint']['sha256']} differs from the grid record",
                )
            if provenance.get("transitions") != transitions:
                raise _refuse(
                    source,
                    f"{transitions}/{cell}: attempt records transitions "
                    f"{provenance.get('transitions')!r}",
                )
            if resolved["cell"]["id"] != cell:
                raise _refuse(
                    source, f"{transitions}/{cell}: attempt names another cell"
                )
            stamp = {
                "training_task_id": provenance.get("training_task_id"),
                "training_seed": provenance.get("training_seed"),
                "profile": verified["policy"].get("architecture", {}).get("profile"),
                "loader": resolved["cell"]["policy"]["loader"],
                "policy_id": resolved["cell"]["policy"]["id"],
            }
            if training is None:
                training = stamp
            elif stamp != training:
                raise _refuse(
                    source,
                    f"{transitions}/{cell}: cells come from different training runs "
                    f"({stamp} vs {training})",
                )
            verified_cells.append((cell, verified))
        _check_profile(source, run, training or {})

        # One condition fingerprint per (checkpoint, condition): every row's
        # cell fingerprint, so a missing or different row splits the group.
        per_condition: dict[str, list[tuple[int, str]]] = {}
        for cell, verified in verified_cells:
            condition = verified["resolved"]["cell"]["condition"]["id"]
            per_condition.setdefault(condition, []).append(
                (
                    verified["resolved"]["cell"]["row"],
                    cell_condition_fingerprint(verified["identity"]),
                )
            )
        condition_fp = {
            condition: hashlib.sha256(_canonical(sorted(rows)).encode()).hexdigest()
            for condition, rows in per_condition.items()
        }
        for cell, verified in verified_cells:
            row_frames, gaps, row = _cell_outputs(
                source, run, transitions, cell, verified, condition_fp
            )
            frames.extend(row_frames)
            result.coverage.extend(gaps)
            cells_out.append(row)
            result.raw_row_refs.append(
                {"path": str(out / cell / "summary.json"), "line": None}
            )

    result.frames = frames
    result.typed_assets["managed_grid"] = {
        "grid": {
            "path": str(grid_path),
            "requested_interval_transitions": grid.get(
                "requested_interval_transitions"
            ),
            "requested_total_transitions": grid.get("requested_total_transitions"),
            "checkpoints": [entry["transitions"] for entry in entries],
        },
        "training": training,
        "cells": cells_out,
    }
    return result


def _check_profile(source: SourceRef, run: RunRecord, training: dict[str, Any]) -> None:
    """The verified policy profile and training task must not contradict the run."""
    for field, observed in (
        ("policy_profile", training.get("profile")),
        ("task_id", training.get("training_task_id")),
    ):
        declared = getattr(run, field)
        if (
            isinstance(observed, str)
            and observed
            and declared
            and not declared.startswith("<FILL:")
            and observed != declared
        ):
            raise ProfileConflictError(
                f"source {source.source_id!r} of run {run.run_id!r}: verified "
                f"{field} {observed!r} contradicts declared {declared!r}"
            )


def _cell_outputs(source, run, transitions, cell, verified, condition_fp):
    resolved = verified["resolved"]
    condition = resolved["cell"]["condition"]
    summary = verified["summary"]
    families = (condition.get("terrain") or {}).get("families") or []
    family = families[0] if len(families) == 1 else None
    row_number = resolved["cell"]["row"]
    cell_fp = cell_condition_fingerprint(verified["identity"])
    episodes = summary.get("actual_count")
    common = dict(
        run_id=run.run_id,
        source_id=source.source_id,
        source_row=None,
        axis_kind="transitions",
        axis_value=transitions,
        sample_count=episodes,
        segment_id=f"grid:{transitions}",
        task_id=run.task_id or None,
        env_profile=run.env_profile or None,
        policy_profile=run.policy_profile or None,
        condition_id=condition["id"],
        protocol_id=condition.get("protocol"),
        condition_fingerprint=condition_fp[condition["id"]],
        terrain_family=family,
        terrain_row=row_number,
        joint=None,
        evidence_role="evaluation",
    )
    frames: list[MetricFrame] = []
    gaps: list[CoverageGap] = []
    metrics: dict[str, Any] = {}
    for metric_id, canonical, unit, item, mean, ci, sd in _metric_entries(summary):
        lineage = {
            "cell_id": cell,
            "cell_condition_fingerprint": cell_fp,
            "identity_sha256": verified["identity"].get("identity_sha256"),
            "valid_count": item.get("valid_count"),
            "requested_count": item.get("requested_count"),
            "invalid_reasons": dict(item.get("invalid_reasons") or {}),
        }
        interval = _pair(ci)
        metrics[canonical] = {
            "unit": unit,
            "mean": mean if _finite(mean) else None,
            "population_sd": sd if _finite(sd) else None,
            "trial_ci_95": list(interval) if interval else None,
            **{key: lineage[key] for key in ("valid_count", "requested_count")},
            "invalid_reasons": lineage["invalid_reasons"],
        }
        if not _finite(mean):
            gaps.append(
                CoverageGap(
                    run_id=run.run_id,
                    source_id=source.source_id,
                    canonical_metric=canonical,
                    axis_kind="transitions",
                    axis_value=transitions,
                    reason=f"{cell}: null mean, invalid reasons "
                    f"{_canonical(lineage['invalid_reasons'])}",
                    raw_key=f"summary.metrics.{metric_id}",
                )
            )
            continue
        values = [("mean", "mean", mean)]
        if _finite(sd):
            values.append(("std", "std", sd))
        if interval:
            values += [
                ("ci95_low", "ci95_low", interval[0]),
                ("ci95_high", "ci95_high", interval[1]),
            ]
        for statistic, aggregation, value in values:
            frames.append(
                MetricFrame(
                    raw_key=f"summary.metrics.{metric_id}:{canonical}:{statistic}",
                    canonical_metric=canonical,
                    value=float(value),
                    unit=unit,
                    aggregation=aggregation,
                    statistic=statistic,
                    derived=dict(lineage),
                    **common,
                )
            )
    survival = summary.get("metrics", {}).get("survival_v1") or {}
    row = {
        "transitions": transitions,
        "checkpoint_sha256": verified["checkpoint"]["sha256"],
        "cell_id": cell,
        "condition": condition["id"],
        "protocol": condition.get("protocol"),
        "terrain_family": family,
        "families": list(families),
        "row": row_number,
        "row_weight": resolved["cell"].get("weight"),
        "declared_rows": list(condition.get("rows") or []),
        "declared_row_weights": list(condition.get("row_weights") or []),
        "observation_profile": resolved["cell"]["policy"]["observation_profile"],
        "eval_task_id": condition["observation_profiles"][
            resolved["cell"]["policy"]["observation_profile"]
        ]["task_id"],
        "episodes_requested": summary.get("requested_count"),
        "episodes_actual": episodes,
        "state": summary.get("state"),
        "terminated_count": survival.get("terminated_count"),
        "truncated_count": survival.get("truncated_count"),
        "horizon_censored_count": survival.get("horizon_censored_count"),
        "analysis": summary.get("analysis"),
        "identity_sha256": verified["identity"].get("identity_sha256"),
        "cell_condition_fingerprint": cell_fp,
        "condition_fingerprint": condition_fp[condition["id"]],
        "attempt_dir": verified["directory"],
        "metrics": metrics,
    }
    # Evaluation-only grids carry their scoring rule in verified provenance.
    # Re-score label/record agreement remains the table's existing check.
    exposure = (
        (resolved.get("provenance") or {}).get("terrain_exposure")
        or (resolved["policy"].get("provenance") or {}).get("terrain_exposure")
        or {}
    )
    row["spawn_rule"] = (exposure.get("spawn_rule") or {}).get("id")
    return frames, gaps, row


def rescore_dirs(run_dir: Path) -> list[Path]:
    """`rescore-*` directories beside a run's managed grid, sorted."""
    return sorted(
        path
        for path in Path(run_dir).iterdir()
        if path.is_dir() and path.name.startswith(RESCORE_PREFIX)
    )


def overlay_rescore(
    base: dict[str, Any],
    rescore: dict[str, Any],
    record: dict[str, Any],
    *,
    base_label: str = GRID_DIR,
    rescore_label: str,
) -> dict[str, Any]:
    """The base asset with the re-scored conditions' cells swapped in.

    `base` and `rescore` are `managed_grid` assets of one run, `record` the
    re-score's grid.json. Refuses (AnalysisError, every reason at once) when
    the record is not a re-score, the training runs or checkpoints differ, or
    a re-scored condition misses one of its declared rows or one the base has,
    so a condition never takes rows from both sources.
    """
    reasons: list[str] = []
    scope = record.get("scope") or {}
    conditions = scope.get("conditions")
    rows = scope.get("rows")
    if record.get("kind") != "rescore":
        reasons.append(f"grid kind {record.get('kind')!r}, expected 'rescore'")
    if not isinstance(conditions, list) or not conditions:
        reasons.append(f"scope names no conditions ({scope!r})")
        conditions = []
    if not isinstance(rows, list) or not rows:
        reasons.append(f"scope names no rows ({scope!r})")
        rows = []
    if rescore.get("training") != base.get("training"):
        reasons.append(
            f"training run {rescore.get('training')!r} differs from the managed grid's "
            f"{base.get('training')!r}"
        )
    base_checkpoints = set(base["grid"]["checkpoints"])
    rescored: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for cell in rescore["cells"]:
        rescored.setdefault((cell["transitions"], cell["condition"]), []).append(cell)
    for transitions in sorted({key[0] for key in rescored}):
        if transitions not in base_checkpoints:
            reasons.append(f"checkpoint {transitions} is not in the managed grid")
        found = sorted(c for t, c in rescored if t == transitions)
        # Every scoped condition the managed grid scores at this checkpoint.
        scored = {
            c["condition"] for c in base["cells"] if c["transitions"] == transitions
        }
        expected = sorted(c for c in conditions if c in scored)
        if found != expected:
            reasons.append(
                f"checkpoint {transitions}: re-scored conditions {found}, the managed grid "
                f"scores {expected} of the scope {sorted(conditions)}"
            )
    for (transitions, condition), cells in sorted(rescored.items()):
        where = f"{transitions}/{condition}"
        got = sorted(cell["row"] for cell in cells)
        declared = sorted(cells[0]["declared_rows"])
        old = [
            cell
            for cell in base["cells"]
            if cell["transitions"] == transitions and cell["condition"] == condition
        ]
        if got != declared or got != sorted(rows):
            reasons.append(
                f"{where}: re-scored rows {got}, declared rows {declared}, scope rows "
                f"{sorted(rows)}; a condition never takes rows from two sources"
            )
        if sorted(cell["row"] for cell in old) != got:
            reasons.append(
                f"{where}: managed grid has rows {sorted(c['row'] for c in old)}, "
                f"re-score has {got}"
            )
        hashes = {
            cell.get("checkpoint_sha256")
            for cell in old + cells
            if cell.get("checkpoint_sha256")
        }
        if len(hashes) > 1:
            reasons.append(f"{where}: checkpoint hashes differ ({sorted(hashes)})")
    if reasons:
        raise AnalysisError(f"re-score {rescore_label!r}: " + "; ".join(reasons))
    cells = [
        {**cell, "source": base_label}
        for cell in base["cells"]
        if (cell["transitions"], cell["condition"]) not in rescored
    ] + [{**cell, "source": rescore_label} for cell in rescore["cells"]]
    cells.sort(key=lambda cell: (cell["transitions"], cell["condition"], cell["row"]))
    return {
        **base,
        "cells": cells,
        "sources": {
            "base": base_label,
            "rescore": rescore_label,
            "rescore_grid": rescore.get("grid", {}).get("path"),
            "spawn_rule": (record.get("spawn_rule") or {}).get("id"),
            "rescored": [
                {"transitions": t, "condition": c} for t, c in sorted(rescored)
            ],
        },
    }


def read_rescore_checkpoint_source(
    source: SourceRef, run: RunRecord, *, checkpoint: int
) -> AdapterResult | None:
    """Read a verified correction even when its original checkpoint is refused.

    This is a separate source, not an overlay onto unverified base values. Its
    checkpoint hash must match the base grid's declaration and every applicable
    scoped condition must contain its complete declared row set. The full-grid
    reader keeps its existing strict admission behavior.
    """
    from dataclasses import replace

    root = Path(source.resolved_path)
    declared = _declared_rescore(source)
    found = rescore_dirs(root.parent)
    if declared is not None and found:
        raise _refuse(
            source,
            f"artifact_map {RESCORE_DIR_KEY!r} and local re-score directories "
            f"{[p.name for p in found]} both exist; which one holds the thesis "
            "numbers is ambiguous",
        )
    if not found and declared is None:
        return None
    if len(found) > 1:
        raise _refuse(source, "ambiguous re-score directories")
    if found:
        directory, relocation = found[0], None
    else:
        directory, relocation = declared
    base = _grid_record(source, _read_json(root / GRID_FILE, what="managed grid"))
    record = _read_json(directory / GRID_FILE, what="re-score grid")
    entries = _grid_record(source, record)
    new = next((entry for entry in entries if entry["transitions"] == checkpoint), None)
    if new is None:
        return None
    old = next((entry for entry in base if entry["transitions"] == checkpoint), None)
    if old is None or old["checkpoint_sha256"] != new["checkpoint_sha256"]:
        raise _refuse(
            source, "re-score checkpoint hash differs from the base declaration"
        )
    scope = record.get("scope") or {}
    conditions, rows = scope.get("conditions"), scope.get("rows")
    if (
        record.get("kind") != "rescore"
        or not isinstance(conditions, list)
        or not conditions
        or not isinstance(rows, list)
        or not rows
    ):
        raise _refuse(source, "re-score kind/scope is missing")
    expected = {
        c for c in conditions if any(f"--{c}--" in name for name in old["cells"])
    }
    child = replace(
        source,
        source_id=f"{source.source_id}/{directory.name}",
        declared_path=str(directory),
        resolved_path=directory,
    )
    if relocation is not None:
        child.artifact_map = _relocated_run_root(source, source.artifact_map, relocation)
    result = read_managed_grid_source(child, run, checkpoints={checkpoint})
    cells = result.typed_assets["managed_grid"]["cells"]
    if {cell["condition"] for cell in cells} != expected:
        raise _refuse(
            source, "re-score does not cover its applicable scoped conditions"
        )
    for condition in expected:
        group = [cell for cell in cells if cell["condition"] == condition]
        if sorted(cell["row"] for cell in group) != sorted(rows) or any(
            sorted(cell["declared_rows"]) != sorted(rows) for cell in group
        ):
            raise _refuse(
                source, "re-score does not cover every declared difficulty row"
            )
    return result
