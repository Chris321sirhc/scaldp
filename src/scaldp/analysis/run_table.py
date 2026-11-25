"""Offline run catalogue, verified evaluation rows and verbatim training telemetry.

The pickle contains exactly three DataFrames: runs, evals and histories. Each
frame's attrs records schema, inputs and refusals. No checkpoint is unpickled,
no policy is loaded, and a failed reader never contributes evaluation values.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

from .adapters import read_source
from .adapters.managed_grid import (
    _grid_record,
    RESCORE_PREFIX,
    _metric_entries,
    read_managed_grid_source,
    read_rescore_checkpoint_source,
)
from .analyses.managed_grid_tables import aggregate_lines
from .errors import AnalysisError
from .hashing import sha256_file
from .selector import RunRecord, Selection, SourceRef, resolve_record

SCHEMA = "run-table/v2"
SLURM_LOGS = "slurm-logs"
RUN_COLUMNS = (
    "run_id",
    "robot",
    "task_id",
    "family",
    "student",
    "arm",
    "lambda",
    "seed",
    "observation_profile",
    "site",
    "job_id",
    "wandb_run_id",
    "transitions",
    "status",
    "source_path",
    "run_dir",
    "env_profile",
    "policy_profile",
    "group",
    "evaluation_status",
    "label",
    "cell",
    "gpu",
    # Launch provenance, read from each run's own files (provenance.json,
    # run_complete.json, the run's Slurm log). Null on pointer rows and on runs
    # predating the record; wandb_url nulls carry wandb_url_reason.
    "source_commit",
    "entry_point",
    "campaign",
    "slurm_array",
    "resolved_config_sha256",
    "wandb_entity",
    "wandb_project",
    "wandb_url",
    "wandb_url_reason",
    # Teacher rows only: run ids of the routed experts, sha-checked against the
    # run's own deployment spec, routing manifest and ratified artifacts.
    "routes_to",
)
EVAL_COLUMNS = (
    "run_id",
    "transitions",
    "checkpoint_sha256",
    "condition",
    "protocol",
    "terrain_row",
    "terrain_family",
    "observation_profile",
    "metric",
    "statistic",
    "raw_key",
    "sample_count",
    "value",
    "unit",
    "valid_count",
    "requested_count",
    "population_sd",
    "trial_ci_95",
    "invalid_reasons",
    "summary_path",
    "summary_sha256",
    "source",
    "condition_fingerprint",
    "declared_rows",
    "declared_row_weights",
)
HISTORY_COLUMNS = (
    "run_id",
    "key",
    "axis_kind",
    "axis_value",
    "transitions",
    "iteration",
    "value",
    "source_path",
    "source_sha256",
    "source_row",
)
# v2 additions are duplicated here, not imported from results.schema: F0's
# schema lazily imports this module for the v1 base columns, and the boundary
# checker refuses the reverse edge as a cycle.
RUN_COLUMNS_V2 = RUN_COLUMNS + (
    "cohort",
    "train_terrain",
    "inputs_ablation",
    "spawn_regime",
)
EVAL_COLUMNS_V2 = EVAL_COLUMNS + ("correction",)


def _json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object")
    return data


def _optional_json(path: Path) -> dict[str, Any]:
    return _json(path) if path.is_file() else {}


def _site(path: Path) -> str | None:
    # Only the explicit local logs/site layout, never an inference from a job id.
    parts = path.parts
    for index, part in enumerate(parts[:-1]):
        if part == "logs" and parts[index + 1] in ("kit", "kisski", "juwels"):
            return parts[index + 1]
    return None


_WANDB_MODE = re.compile(r"\bwandb=(?P<mode>online|offline|disabled)\b")
_WANDB_RUN_URL = re.compile(
    r"https://wandb\.ai/(?P<entity>[^/\s]+)/(?P<project>[^/\s]+)/runs/(?P<id>[A-Za-z0-9]+)"
)


def _slurm_array(provenance: dict[str, Any]) -> str | None:
    """The launch record's "<array job>_<array task>" id, or null."""
    job = provenance.get("slurm_array_job_id")
    task = provenance.get("slurm_array_task_id")
    if isinstance(job, str) and isinstance(task, str) and job and task:
        return f"{job}_{task}"
    return None


def _slurm_log(
    run_dir: Path, provenance: dict[str, Any], complete: dict[str, Any]
) -> tuple[Path | None, str | None]:
    """The run's one Slurm log, keyed by its own recorded array task id.

    Campaign layouts put `slurm-logs/` either beside the `runs/` production
    directory or beside the harvested `logs/` tree; both are checked and one
    exact match is required. No log, two logs or no recorded array task gives
    None with the reason.
    """
    task = provenance.get("slurm_array_task_id") or complete.get("slurm_array_task_id")
    if not isinstance(task, str) or not task:
        return None, "no recorded slurm array task id"
    job = provenance.get("slurm_array_job_id")
    directories = []
    for parent in (run_dir.parent.parent, run_dir.parent.parent.parent):
        candidate = parent / SLURM_LOGS
        if candidate.is_dir() and candidate not in directories:
            directories.append(candidate)
    if not directories:
        return None, "no slurm-logs directory beside the run"
    pattern = f"*-{job}_{task}.out" if isinstance(job, str) and job else f"*_{task}.out"
    matches = sorted(
        {path for directory in directories for path in directory.glob(pattern)}
    )
    if len(matches) != 1:
        return None, f"expected one slurm log matching {pattern}, found {len(matches)}"
    return matches[0], None


def _scan_wandb_log(path: Path) -> tuple[str | None, str | None, str | None, str | None]:
    """First recorded wandb mode banner and run URL with its entity/project."""
    mode = url = entity = project = None
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if mode is None and (found := _WANDB_MODE.search(line)):
                mode = found.group("mode")
            if url is None and (found := _WANDB_RUN_URL.search(line)):
                url, entity, project = found.group(0), found.group("entity"), found.group("project")
            if mode is not None and url is not None:
                break
    return mode, url, entity, project


def _wandb_fields(
    run_dir: Path,
    provenance: dict[str, Any],
    complete: dict[str, Any],
    run_id: str | None,
) -> dict[str, Any]:
    """Recorded W&B target from the run's own files, never from its name.

    The entity and URL come from the run's Slurm log; `online.json` (the PPO
    launcher's record) carries entity/project and composes the URL when the
    log is out of reach. A null URL carries `wandb_url_reason`.
    """
    online = _optional_json(run_dir / "online.json")
    log, log_reason = _slurm_log(run_dir, provenance, complete)
    if log is not None:
        mode, url, entity, url_project = _scan_wandb_log(log)
    else:
        mode = url = entity = url_project = None
    project = complete.get("wandb_project") or url_project or online.get("project")
    entity = entity or online.get("entity")
    if url is None and online.get("online_mode") == "online":
        parts = (online.get("entity"), project, run_id)
        if all(isinstance(part, str) and part for part in parts):
            url = f"https://wandb.ai/{online['entity']}/{project}/runs/{run_id}"
    reason = None
    if url is None:
        if not run_id:
            reason = "no wandb run id recorded"
        elif mode == "offline":
            reason = "offline at run time (slurm log wandb=offline)"
        elif online.get("online_mode") == "offline":
            reason = "offline at run time (online.json online_mode=offline)"
        elif log_reason is not None:
            reason = log_reason
        else:
            reason = "slurm log names no wandb run URL"
    return {
        "wandb_entity": entity,
        "wandb_project": project,
        "wandb_url": url,
        "wandb_url_reason": reason,
    }


def run_row(run: RunRecord) -> dict[str, Any]:
    """Identity comes from manifest/run records; launch provenance and the
    W&B target come from the run's own files; opaque IDs stay verbatim."""
    raw = run.raw
    cell = raw.get("thesis_cell") or {}
    complete = _optional_json(run.run_dir / "run_complete.json")
    provenance = _optional_json(run.run_dir / "provenance.json")
    meta = raw.get("run_table") or {}
    row = {
        "run_id": run.run_id,
        "robot": meta.get("robot"),
        "task_id": run.task_id or None,
        "family": meta.get("family"),
        "student": cell.get("student", meta.get("student")),
        "arm": cell.get("arm", meta.get("arm")),
        "lambda": cell.get("lambda", meta.get("lambda")),
        "seed": cell.get("seed", complete.get("seed", meta.get("seed"))),
        "observation_profile": meta.get("observation_profile"),
        "site": meta.get("site") or _site(run.run_dir) or provenance.get("site"),
        "job_id": complete.get("slurm_job_id", meta.get("job_id")),
        "wandb_run_id": raw.get("wandb_run_id", complete.get("wandb_run_id")),
        "transitions": complete.get("actual_transitions", meta.get("transitions")),
        "status": run.state,
        "source_path": str(run.manifest_path or meta.get("source_path") or run.run_dir),
        "run_dir": str(run.run_dir),
        "env_profile": run.env_profile,
        "policy_profile": run.policy_profile,
        "group": cell.get("group"),
        "evaluation_status": "no_source",
        "cohort": meta.get("cohort"),
        "train_terrain": meta.get("train_terrain"),
        "inputs_ablation": meta.get("inputs_ablation"),
        "spawn_regime": meta.get("spawn_regime"),
        "label": run.label,
        "cell": cell.get("cell"),
        "gpu": raw.get("gpu"),
        "source_commit": provenance.get("source_commit")
        or complete.get("source_commit"),
        "entry_point": provenance.get("entry_point"),
        "campaign": provenance.get("campaign"),
        "slurm_array": _slurm_array(provenance),
        "resolved_config_sha256": provenance.get("resolved_config_sha256")
        or complete.get("resolved_config_sha256"),
        "routes_to": None,
    }
    row.update(
        _wandb_fields(
            run.run_dir,
            provenance,
            complete,
            row["wandb_run_id"],
        )
    )
    return row


class CorrectionConflictError(ValueError):
    """A re-score's two declared spawn-rule identities disagree."""


def _cell_correction(cell: dict[str, Any], sources: dict[str, Any] | None) -> str | None:
    if "correction" in cell:
        return cell["correction"]
    label = cell.get("source")
    if not isinstance(label, str) or not label.startswith(RESCORE_PREFIX):
        return cell.get("spawn_rule") if label == "eval-mixed-noslopes" else None
    from_label = label[len(RESCORE_PREFIX) :]
    from_record = (sources or {}).get("spawn_rule")
    if from_record is not None and from_record != from_label:
        raise CorrectionConflictError(
            f"re-score label {label!r} disagrees with spawn_rule.id {from_record!r}"
        )
    return from_record or from_label


def _eval_rows(
    run: RunRecord,
    cells: Iterable[dict[str, Any]],
    *,
    sources: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for cell in cells:
        correction = _cell_correction(cell, sources)
        summary = Path(cell["attempt_dir"]) / "summary.json"
        digest = sha256_file(summary)[0]
        for metric, item in cell["metrics"].items():
            rows.append(
                {
                    "run_id": run.run_id,
                    "transitions": cell["transitions"],
                    "checkpoint_sha256": cell["checkpoint_sha256"],
                    "condition": cell["condition"],
                    "protocol": cell["protocol"],
                    "terrain_row": cell["row"],
                    "terrain_family": cell["terrain_family"],
                    "observation_profile": cell["observation_profile"],
                    "metric": metric,
                    "statistic": "mean",
                    "raw_key": None,
                    "value": item["mean"],
                    "unit": item["unit"],
                    "valid_count": item["valid_count"],
                    "requested_count": item["requested_count"],
                    "population_sd": item["population_sd"],
                    "trial_ci_95": item["trial_ci_95"],
                    "invalid_reasons": item["invalid_reasons"],
                    "summary_path": str(summary),
                    "summary_sha256": digest,
                    "source": cell.get("source"),
                    "correction": correction,
                    "condition_fingerprint": cell["cell_condition_fingerprint"],
                    "declared_rows": cell["declared_rows"],
                    "declared_row_weights": cell["declared_row_weights"],
                }
            )
    return rows


def _attempt_rows(run: RunRecord, source: SourceRef) -> list[dict[str, Any]]:
    """Single attempts (e.g. an oracle reference) use the same metric vocabulary."""
    verified = read_source(source, run).typed_assets["verified_attempt"]
    resolved = verified["resolved"]
    cell = resolved["cell"]
    condition = cell["condition"]
    metrics = {}
    for _, canonical, unit, item, mean, ci, sd in _metric_entries(verified["summary"]):
        metrics[canonical] = {
            "mean": mean,
            "unit": unit,
            "population_sd": sd,
            "trial_ci_95": ci,
            "valid_count": item.get("valid_count"),
            "requested_count": item.get("requested_count"),
            "invalid_reasons": item.get("invalid_reasons", {}),
        }
    from .adapters.managed_grid import cell_condition_fingerprint

    policy_provenance = resolved["policy"]["provenance"]
    run_provenance = resolved.get("provenance") or {}
    exposure = (
        run_provenance.get("terrain_exposure")
        or policy_provenance.get("terrain_exposure")
        or {}
    ).get("spawn_rule") or {}
    correction = exposure.get("id")
    return _eval_rows(
        run,
        [
            {
                "attempt_dir": verified["directory"],
                "transitions": policy_provenance.get("transitions"),
                "checkpoint_sha256": verified["checkpoint"]["sha256"],
                "condition": condition["id"],
                "protocol": condition.get("protocol"),
                "row": cell["row"],
                "terrain_family": (condition.get("terrain") or {}).get("families"),
                "observation_profile": cell["policy"]["observation_profile"],
                "source": source.source_id,
                "cell_condition_fingerprint": cell_condition_fingerprint(
                    verified["identity"]
                ),
                "declared_rows": condition.get("rows", []),
                "declared_row_weights": condition.get("row_weights", []),
                "correction": correction,
                "metrics": metrics,
            }
        ],
    )


def _history(run: RunRecord, source: SourceRef, result: Any):
    import pandas as pd

    asset = result.typed_assets["series"]
    axis = asset["axis"]
    values = axis["values"]
    series = asset["series"]
    transitions = series.get("transitions")
    iterations = series.get("iteration")
    if axis["kind"] == "transitions":
        transitions = values
    elif source.axis_mapping.get("iteration_zero_based"):
        if iterations is None:
            iterations = values
        if transitions is None:
            scale = source.axis_mapping["transitions_per_iteration"]
            transitions = [(step + 1) * scale for step in values]
    refs = result.raw_row_refs
    rows = [ref.get("line") for ref in refs] if len(refs) == len(values) else None
    digest = sha256_file(source.resolved_path)[0]
    frames = []
    for key, data in series.items():
        frame = pd.DataFrame(
            {
                "axis_value": values,
                "transitions": transitions,
                "iteration": iterations,
                "value": data,
                "source_row": rows,
            }
        )
        frame = frame.loc[
            frame["value"].map(
                lambda v: isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
            )
        ].copy()
        frame["run_id"] = run.run_id
        frame["key"] = key
        frame["axis_kind"] = axis["kind"]
        frame["source_path"] = str(source.resolved_path)
        frame["source_sha256"] = digest
        frames.append(frame)
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=HISTORY_COLUMNS)
    )


class RoutesMismatchError(ValueError):
    """The teacher's routing records disagree with each other or with the table."""


def _routes_to(run: RunRecord, rows_by_id: dict[str, dict[str, Any]]) -> list[str]:
    """A teacher row's routed expert set, sha-checked along its own records.

    The deployment spec names the routing manifest and the teacher source
    artifacts by path and sha256; the manifest's experts must equal the
    ratified specialists, and every routed specialist's recorded training run,
    seed and checkpoints must match the table's own rows. Any disagreement
    refuses the build with every mismatch named.
    """
    import yaml

    spec_path = run.run_dir / "deployment" / "deployment-spec.yaml"
    if not spec_path.is_file():
        raise RoutesMismatchError(f"{spec_path}: teacher row carries no deployment spec")
    spec = yaml.safe_load(spec_path.read_text())
    policies = [
        entry
        for entry in (spec.get("policies") or {}).values()
        if isinstance(entry, dict)
    ]
    if len(policies) != 1:
        raise RoutesMismatchError(
            f"{spec_path}: expected one routed policy, found {len(policies)}"
        )
    policy = policies[0]
    mapping: dict[str, str] = {}
    for source in run.sources:
        for prefix, root in (source.artifact_map or {}).items():
            if prefix.startswith("/"):
                mapping[prefix] = root

    def located(recorded: Any, what: str) -> Path:
        text = str(recorded or "")
        for prefix, root in sorted(mapping.items(), key=lambda item: -len(item[0])):
            if text.startswith(prefix):
                path = Path(root) / text[len(prefix) :].lstrip("/")
                if path.is_file():
                    return path
        raise RoutesMismatchError(
            f"{spec_path}: {what} {text!r} does not resolve to a file under "
            "the run's artifact map"
        )

    manifest_record = policy.get("checkpoint") or {}
    source_record = (policy.get("provenance") or {}).get("source") or {}
    manifest_path = located(manifest_record.get("path"), "routing manifest")
    artifacts_path = located(source_record.get("path"), "teacher artifacts")
    problems = []
    if sha256_file(manifest_path)[0] != manifest_record.get("sha256"):
        problems.append(f"routing manifest {manifest_path}: sha256 differs from the spec")
    if sha256_file(artifacts_path)[0] != source_record.get("sha256"):
        problems.append(f"teacher artifacts {artifacts_path}: sha256 differs from the spec")
    experts = _json(manifest_path).get("experts") or []
    specialists = _json(artifacts_path).get("specialists") or {}
    routed = []
    for expert in experts:
        record = expert.get("checkpoint") or {}
        key = Path(str(record.get("path", ""))).parent.name
        specialist = specialists.get(key)
        if not isinstance(specialist, dict):
            problems.append(f"routing manifest expert {key!r}: no such ratified specialist")
            continue
        if record.get("sha256") != (specialist.get("checkpoint") or {}).get("sha256"):
            problems.append(f"{key}: manifest checkpoint sha differs from the specialist")
        if (expert.get("source") or {}).get("sha256") != source_record.get("sha256"):
            problems.append(f"{key}: manifest teacher-source sha differs from the spec")
        if expert.get("training_task_id") != specialist.get("task_id_as_trained"):
            problems.append(f"{key}: manifest training task differs from the specialist")
        bundle = manifest_path.parent / str(record.get("path", ""))
        if not bundle.is_file():
            problems.append(f"{key}: routed actor bundle {bundle} is missing")
        elif sha256_file(bundle)[0] != record.get("sha256"):
            problems.append(f"{key}: actor bundle sha256 differs from the manifest")
        original = specialist.get("source_checkpoint") or {}
        name = (specialist.get("training_run") or {}).get("run_name")
        matched = rows_by_id.get(name)
        if matched is None:
            problems.append(f"{key}: routed training run {name!r} is not in the table")
            continue
        if matched.get("seed") != specialist.get("seed"):
            problems.append(
                f"{key}: routed run seed {matched.get('seed')!r} differs from "
                f"the specialist seed {specialist.get('seed')!r}"
            )
        checkpoint = Path(matched["run_dir"]) / Path(
            str(original.get("source_checkpoint_path", ""))
        ).name
        if not checkpoint.is_file():
            problems.append(f"{key}: routed training checkpoint {checkpoint} is missing")
        elif sha256_file(checkpoint)[0] != original.get("source_checkpoint_sha256"):
            problems.append(f"{key}: training checkpoint sha256 differs from the specialist")
        routed.append(name)
    if problems:
        raise RoutesMismatchError(
            f"{manifest_path}: routed-teacher mismatches:\n"
            + "\n".join(f"- {problem}" for problem in sorted(problems))
        )
    return sorted(routed)


def build_table(selection: Selection, *, pointer_rows: Iterable[dict[str, Any]] = ()):
    """Build three frames from explicit analysis records. Refusals live in attrs.

    A grid checkpoint is atomic: all its base and applicable re-score cells must
    pass the owner reader. Failed checkpoints contribute no rows. Other sources
    and runs remain available, and evaluation_status exposes partial coverage.
    """
    import pandas as pd

    runs, evals, histories, refusals, inputs = [], [], [], [], []
    seen = set()
    for run in selection.runs:
        if run.run_id in seen:
            raise ValueError(f"duplicate run id: {run.run_id}")
        seen.add(run.run_id)
        row = run_row(run)
        failures, admitted = 0, 0
        for source in run.sources:
            if source.kind not in (
                "managed_grid",
                "managed_attempt",
                "trainer_log",
                "tfevents",
                "wandb_export",
                "ppo_eval_json",
            ):
                continue
            try:
                # Resolve individually: one missing source cannot hide other evidence.
                resolve_record(
                    RunRecord(
                        run.run_id,
                        run.run_dir,
                        run.label,
                        run.env_profile,
                        run.policy_profile,
                        run.state,
                        run.task_id,
                        [source],
                    ),
                    selection.input_roots,
                )
                if source.kind == "managed_grid":
                    grid = _json(source.resolved_path / "grid.json")
                    checkpoints = (
                        _grid_record(source, grid)
                        if source.source_id == "eval-mixed-noslopes"
                        else grid["checkpoints"]
                    )
                    for checkpoint in checkpoints:
                        try:
                            result = read_managed_grid_source(
                                source, run, checkpoints={checkpoint["transitions"]}
                            )
                            asset = result.typed_assets["managed_grid"]
                            evals.extend(
                                _eval_rows(
                                    run, asset["cells"], sources=asset.get("sources")
                                )
                            )
                            inputs.extend(result.inputs)
                            admitted += 1
                        except CorrectionConflictError as error:
                            # A contradictory correction cannot be re-admitted
                            # through the correction-only fallback below.
                            failures += 1
                            refusals.append(
                                {
                                    "run_id": run.run_id,
                                    "source": source.source_id,
                                    "transitions": checkpoint["transitions"],
                                    "reason": str(error),
                                }
                            )
                        except (AnalysisError, ValueError, OSError) as error:
                            failures += 1
                            refusals.append(
                                {
                                    "run_id": run.run_id,
                                    "source": source.source_id,
                                    "transitions": checkpoint["transitions"],
                                    "reason": str(error),
                                }
                            )
                            # A correction is independently admissible even when
                            # the old checkpoint's runtime receipt was refused.
                            try:
                                corrected = read_rescore_checkpoint_source(
                                    source, run, checkpoint=checkpoint["transitions"]
                                )
                                if corrected is not None:
                                    asset = corrected.typed_assets["managed_grid"]
                                    evals.extend(
                                        _eval_rows(
                                            run,
                                            asset["cells"],
                                            sources=asset.get("sources"),
                                        )
                                    )
                                    inputs.extend(corrected.inputs)
                                    admitted += 1
                            except (
                                AnalysisError,
                                ValueError,
                                OSError,
                            ) as correction_error:
                                refusals.append(
                                    {
                                        "run_id": run.run_id,
                                        "source": f"{source.source_id}/rescore",
                                        "transitions": checkpoint["transitions"],
                                        "reason": str(correction_error),
                                    }
                                )
                elif source.kind == "managed_attempt":
                    evals.extend(_attempt_rows(run, source))
                    admitted += 1
                elif source.kind in ("trainer_log", "tfevents", "wandb_export"):
                    result = read_source(source, run)
                    histories.append(_history(run, source, result))
                    inputs.extend(result.inputs)
                else:
                    result = read_source(source, run)
                    digest = sha256_file(source.resolved_path)[0]
                    for frame in result.frames:
                        evals.append(
                            {
                                "run_id": run.run_id,
                                "transitions": frame.axis_value,
                                "condition": frame.condition_id,
                                "protocol": frame.protocol_id,
                                "terrain_row": frame.terrain_row,
                                "metric": frame.canonical_metric,
                                "statistic": frame.statistic,
                                "raw_key": frame.raw_key,
                                "sample_count": frame.sample_count,
                                "value": frame.value,
                                "unit": frame.unit,
                                "valid_count": None,
                                "requested_count": None,
                                "summary_path": str(source.resolved_path),
                                "summary_sha256": digest,
                                "source": source.source_id,
                                "correction": None,
                                "condition_fingerprint": frame.condition_fingerprint,
                            }
                        )
                    inputs.extend(result.inputs)
                    admitted += 1
            except (AnalysisError, ValueError, OSError) as error:
                failures += 1
                refusals.append(
                    {
                        "run_id": run.run_id,
                        "source": source.source_id,
                        "reason": str(error),
                    }
                )
        row["evaluation_status"] = (
            "partial"
            if failures and admitted
            else "refused"
            if failures
            else "verified"
            if admitted
            else "no_source"
        )
        runs.append(row)
    seen_dirs = {str(run.run_dir) for run in selection.runs}
    for row in pointer_rows:
        if row["run_id"] not in seen and row.get("run_dir") not in seen_dirs:
            runs.append(row)
            seen.add(row["run_id"])
            seen_dirs.add(row.get("run_dir"))
    rows_by_id = {row["run_id"]: row for row in runs}
    for run in selection.runs:
        if (run.raw.get("run_table") or {}).get("cohort") != "teacher-reference":
            continue
        row = rows_by_id.get(run.run_id)
        if row is not None:
            row["routes_to"] = _routes_to(run, rows_by_id)
    frames = {
        "runs": pd.DataFrame(runs, columns=RUN_COLUMNS_V2),
        "evals": pd.DataFrame(evals, columns=EVAL_COLUMNS_V2),
        "histories": pd.concat(histories, ignore_index=True).reindex(
            columns=HISTORY_COLUMNS
        )
        if histories
        else pd.DataFrame(columns=HISTORY_COLUMNS),
    }
    # Opaque IDs must survive nullable integer columns and pickle round trips.
    for name, columns in {
        "runs": ("seed", "transitions"),
        "evals": ("transitions", "terrain_row", "valid_count", "requested_count"),
        "histories": ("transitions", "iteration", "source_row"),
    }.items():
        for column in columns:
            frames[name][column] = pd.array(frames[name][column], dtype="Int64")
    for frame in frames.values():
        frame.attrs = {"schema_version": SCHEMA, "refusals": refusals, "inputs": inputs}
    return frames


def final_seed_values(frames):
    """Final native task returns, reduced by the existing declared-row owner."""
    import pandas as pd

    result = []
    for run in frames["runs"].to_dict("records"):
        if run["student"] not in ("trudi", "gaussian") or pd.isna(run["transitions"]):
            continue
        rows = (
            frames["evals"]
            .loc[
                (frames["evals"]["run_id"] == run["run_id"])
                & (frames["evals"]["transitions"] == run["transitions"])
                & (frames["evals"]["metric"] == "task_return_v1")
            ]
            .to_dict("records")
        )
        cells = [
            {
                "transitions": r["transitions"],
                "condition": r["condition"],
                "protocol": r["protocol"],
                "observation_profile": r["observation_profile"],
                "condition_fingerprint": r["condition_fingerprint"],
                "row": r["terrain_row"],
                "declared_rows": r["declared_rows"],
                "declared_row_weights": r["declared_row_weights"],
                "metrics": {
                    r["metric"]: {
                        "mean": None if pd.isna(r["value"]) else r["value"],
                        "unit": r["unit"],
                        "valid_count": r["valid_count"],
                        "requested_count": r["requested_count"],
                    }
                },
            }
            for r in rows
        ]
        record = RunRecord(
            run["run_id"], Path(run["run_dir"]), run["run_id"], "", "", "", "", []
        )
        source = SourceRef(
            "run-table",
            "managed_grid",
            ".",
            None,
            "managed-checkpoint-grid",
            {},
            record.run_dir,
        )
        for reduced in aggregate_lines(record, source, {"cells": cells}):
            if reduced["state"] != "complete":
                continue
            result.append(
                {
                    **{
                        k: run[k]
                        for k in ("run_id", "student", "arm", "lambda", "seed", "group")
                    },
                    "condition": reduced["condition"],
                    "transitions": reduced["transitions"],
                    "metric": reduced["metric"],
                    "value": reduced["equal_row_mean"],
                    "unit": reduced["unit"],
                    "valid_observations": reduced["valid_count"],
                    "requested_observations": reduced["requested_count"],
                }
            )
    return pd.DataFrame(result)


def save_table(frames, output: Path) -> None:
    """Atomically replace a local pickle. Load only pickles you trust."""
    import pandas as pd
    import tempfile

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, suffix=".tmp", delete=False
    ) as stream:
        temp = Path(stream.name)
    try:
        pd.to_pickle(frames, temp)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


def compare_seed_values(frames, csv_path: Path) -> dict[str, Any]:
    """Exact reproduction of the CSV's native-return slice; extra protocols stay separate."""
    import pandas as pd

    expected = pd.read_csv(csv_path, float_precision="round_trip")
    expected = expected.loc[expected.metric == "task_return_v1"]
    actual = final_seed_values(frames)
    keys = [
        "run_id",
        "student",
        "arm",
        "lambda",
        "seed",
        "condition",
        "transitions",
        "metric",
    ]
    columns = keys + ["value", "unit", "valid_observations", "requested_observations"]
    if expected.empty:
        raise ValueError("comparison CSV contains no task_return_v1 rows")
    if actual.empty:
        raise ValueError("table contains no final task_return_v1 rows")
    if expected.duplicated(keys).any() or actual.duplicated(keys).any():
        raise ValueError("duplicate native-return identity in comparison inputs")
    # The dated CSV may intentionally omit protocols/conditions pending correction.
    selected = actual.merge(expected[keys], on=keys, how="inner", validate="one_to_one")
    pd.testing.assert_frame_equal(
        selected[columns].sort_values(keys).reset_index(drop=True),
        expected[columns].sort_values(keys).reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    return {"native_return_rows": len(expected), "exact_match": True}
