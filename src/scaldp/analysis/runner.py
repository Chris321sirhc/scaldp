"""The runner: build_analysis_bundle, dry-run, and the bundle record."""

from __future__ import annotations

import gzip
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import BUNDLE_SCHEMA, __version__
from . import adapters
from . import analyses as analyses_mod
from . import pathsafety, provenance, registry
from . import export as export_mod
from .analyses.base import AnalysisContext, AnalysisOutput
from .errors import (
    AnalysisError,
    ExecutionError,
    NeedsFetch,
    ProfileConflictError,
    RequestError,
    UnavailableError,
    UnsafePathError,
)
from .export import csv_text, plan_outputs, write_json
from .hashing import sha256_bytes
from .provenance import code_state, generator_hashes, request_hash
from .request import AnalysisRequest
from .registry_results import RUN_TABLE_KEY
from .selector import PLACEHOLDER_PREFIX, OVERRIDABLE_FIELDS, RunRecord, Selection

SELECTED_RUNS_SCHEMA = "analysis-selected-runs/v1"


@dataclass
class AnalysisResult:
    output_dir: Path
    exit_code: int  # 0 complete, 1 partial/unavailable, 2 invalid
    bundle: dict[str, Any] = field(default_factory=dict)
    needs_fetch: list[dict[str, Any]] = field(default_factory=list)


def _apply_overrides(record: Any) -> None:
    """Fill a missing (placeholder) field from metadata_overrides; refuse a
    contradiction between an override and a declared value."""
    for field_name, value in record.metadata_overrides.items():
        if field_name not in OVERRIDABLE_FIELDS:
            raise RequestError(
                f"run {record.run_id!r}: metadata override of unknown field {field_name!r}"
            )
        current = getattr(record, field_name)
        missing = current is None or (
            isinstance(current, str)
            and (not current.strip() or current.startswith(PLACEHOLDER_PREFIX))
        )
        if missing:
            setattr(record, field_name, value)
        elif current != value:
            raise ProfileConflictError(
                f"run {record.run_id!r}: metadata override {field_name}={value!r} "
                f"contradicts declared {current!r}"
            )


def _check_profiles(record: Any) -> None:
    """Observed/declared profile metadata must name known profiles."""
    if record.env_profile not in registry.ENVIRONMENT_PROFILES:
        raise RequestError(
            f"run {record.run_id!r}: unknown environment profile {record.env_profile!r}; "
            f"known: {', '.join(sorted(registry.ENVIRONMENT_PROFILES))}"
        )
    if record.policy_profile and record.policy_profile not in registry.POLICY_PROFILES:
        raise RequestError(
            f"run {record.run_id!r}: unknown policy profile {record.policy_profile!r}; "
            f"known: {', '.join(registry.POLICY_PROFILES)}"
        )


def _reject_placeholders(record: Any) -> None:
    """A record with visible placeholders is not analyzable; name the run and
    the unfilled field."""
    for field_name in (
        "run_id",
        "label",
        "env_profile",
        "policy_profile",
        "state",
        "task_id",
    ):
        value = getattr(record, field_name)
        if isinstance(value, str) and value.startswith(PLACEHOLDER_PREFIX):
            raise RequestError(
                f"run {record.run_id!r}: field {field_name!r} still carries the placeholder "
                f"{value!r}; fill the selector record before analysis"
            )


def _validate_selection(selection: Selection) -> None:
    """Resolve, override, profile-check, and placeholder-check every record."""
    for record in selection.runs:
        from .selector import resolve_record

        resolve_record(record, selection.input_roots)
        _apply_overrides(record)
        _check_profiles(record)
        _reject_placeholders(record)
        if not record.run_dir.is_dir():
            raise RequestError(
                f"run {record.run_id!r}: run_dir is gone or not a directory: {record.run_dir}"
            )


def prepare_evidence(request: AnalysisRequest, selection: Selection) -> dict[str, Any]:
    """Read every selected source once. Returns run_id -> source_id ->
    AdapterResult plus bundle-level warnings. Conflict/duplicate policy is
    applied per analysis scope. NeedsFetch collects into needs_fetch;
    corrupt sources become warnings during dry-run and exit-2 errors in a
    real run."""
    dry_run = request.options.dry_run
    prepared: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    needs_fetch: list[dict[str, Any]] = []
    for record in selection.runs:
        per_source: dict[str, Any] = {}
        for source in record.sources:
            try:
                result = adapters.read_source(
                    source,
                    record,
                    fetch=request.options.fetch_wandb,
                    cache_dir=request.options.cache_dir,
                    dry_run=dry_run,
                )
            except NeedsFetch as error:
                needs_fetch.append(
                    {
                        "run_id": record.run_id,
                        "source_id": source.source_id,
                        "remote": error.remote,
                        "declared_path": source.declared_path,
                        "validated": False,
                    }
                )
                continue
            except ProfileConflictError:
                raise
            except AnalysisError as error:
                if dry_run:
                    warnings.append(
                        f"run {record.run_id!r} source {source.source_id!r}: {error}"
                    )
                    continue
                raise
            for warning in result.warnings:
                warnings.append(
                    f"run {record.run_id!r} source {source.source_id!r}: {warning}"
                )
            per_source[source.source_id] = result
        prepared[record.run_id] = per_source
    return {"prepared": prepared, "warnings": warnings, "needs_fetch": needs_fetch}


def _load_run_table(request: AnalysisRequest) -> tuple[Any, Selection]:
    """Run-table mode (H-R2): load and scope the table once, and synthesize
    the run selection from the scoped runs so path safety, selected-runs.json
    and the bundle record work unchanged. The table already admitted every
    source, so no adapter runs here."""
    from .results.table import load_scoped_table

    spec = request.run_table
    table = load_scoped_table(spec.path, spec.sha256, spec.scope)

    def text(value: Any) -> str:
        return "" if value is None or value != value else str(value)  # NaN -> ""

    runs = [
        RunRecord(
            run_id=str(row["run_id"]),
            run_dir=Path(text(row["run_dir"])) if text(row["run_dir"]) else Path(),
            label=str(row["run_id"]),
            env_profile=text(row["env_profile"]),
            policy_profile=text(row["policy_profile"]),
            state=text(row["status"]),
            task_id=text(row["task_id"]),
            sources=[],
        )
        for row in table.runs.to_dict("records")
    ]
    return table, Selection(runs=runs)


def _run_dirs(selection: Selection) -> list[Path]:
    # Pointer rows of a run table may carry no run directory.
    return [record.run_dir for record in selection.runs if str(record.run_dir) not in ("", ".")]


def _run_table_request_hash(request: AnalysisRequest, table: Any) -> str:
    """request_hash for run-table mode: the table and scope hashes replace the selector."""
    payload = {
        "analyses": list(request.analyses),
        "parameters": request.parameters,
        "options": {
            "fetch_wandb": bool(request.options.fetch_wandb),
            "source_preference": request.options.source_preference,
            "milestone_policy": request.options.milestone_policy,
            "cache_dir": str(request.options.cache_dir) if request.options.cache_dir else None,
        },
        "run_table": {
            "path": str(request.run_table.path),
            "sha256": table.table_sha256,
            "scope": str(request.run_table.scope),
            "scope_sha256": table.scope.sha256,
        },
        "output_dir": str(request.output_dir),
    }
    return sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _generator_identity() -> tuple[dict[str, Any], dict[str, Any]]:
    """Generator entry (src/scaldp/reporting/run_report.py, run as
    scripts/run_report.py) plus every analysis package module, hashed."""
    from scaldp.resources import source_root

    root = source_root(require_running=True)
    modules = sorted(root.glob("src/scaldp/analysis/*.py"))
    # Since R5 the readers live in one module per saved format; hash all of them.
    modules.extend(sorted(root.glob("src/scaldp/analysis/adapters/*.py")))
    modules = [path for path in modules if path.is_file()]
    helper_hashes = generator_hashes(modules)
    entry = root / "src" / "scaldp" / "reporting" / "run_report.py"
    if entry.is_file():
        generator = {
            "name": "scripts.run_report",
            "version": __version__,
            "entry_sha256": next(iter(generator_hashes([entry]).values()))["sha256"],
        }
    else:
        init = root / "src" / "scaldp" / "analysis" / "__init__.py"
        generator = {
            "name": "analysis",
            "version": __version__,
            "entry_sha256": next(iter(generator_hashes([init]).values()))["sha256"],
        }
    return generator, helper_hashes


def _normalized_run(record: Any) -> dict[str, Any]:
    return {
        "id": record.run_id,
        "run_dir": str(record.run_dir),
        "label": record.label,
        "env_profile": record.env_profile,
        "policy_profile": record.policy_profile,
        "state": record.state,
        "task_id": record.task_id,
        "metadata_overrides": dict(record.metadata_overrides),
        "sources": [
            {
                "id": source.source_id,
                "kind": source.kind,
                "declared_path": source.declared_path,
                "resolved_path": str(source.resolved_path)
                if source.resolved_path
                else None,
                "condition": source.condition,
                "schema": source.schema,
                "axis_mapping": source.axis_mapping,
                "input_root": source.input_root,
                "remote": source.remote,
            }
            for source in record.sources
        ],
    }


def _load_prior_bundle(output_root: Path) -> dict[str, Any] | None:
    """The prior analyses.json, or a claim-nothing stub when absent or
    unreadable (an unreadable prior bundle owns nothing and removes nothing)."""
    path = output_root / "analyses.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"artifacts": []}
    return payload if isinstance(payload, dict) else {"artifacts": []}


def _is_required(spec: Any, artifact_id: str, media: str) -> bool:
    for out_spec in spec.outputs:
        if out_spec.artifact_id == artifact_id and out_spec.media == media:
            return out_spec.required
    return False


def _options_record(request: AnalysisRequest, cache_dir: Path) -> dict[str, Any]:
    return {
        "fetch_wandb": bool(request.options.fetch_wandb),
        "source_preference": request.options.source_preference,
        "milestone_policy": request.options.milestone_policy,
        "cache_dir": str(cache_dir),
    }


def build_analysis_bundle(request: AnalysisRequest) -> AnalysisResult:
    """Public entry point (also re-exported from scripts.run_report).

    1. Validate the request, selector, profiles, and paths (exit 2 on any
       RequestError/UnsafePathError/ProfileConflictError).
    2. Read every selected source once through its adapter; W&B sources
       without a frozen cache report needs_fetch (exit 1) unless
       options.fetch_wandb, and dry-run stops here without writing anything.
    3. Run every requested analysis over the prepared evidence; unavailable
       required artifacts accumulate exit 1, absent optional artifacts stay
       `unavailable` without failing.
    4. Preflight the output plan (collisions, symlinks, source/output
       overlap), write tables, figures, sidecars, metrics.jsonl/csv,
       selected-runs.json, and analyses.json (analysis-bundle/v1), removing
       stale runner-owned artifacts from the prior bundle.
    """
    request.validate()
    scoped_table = None
    if request.run_table is not None:
        scoped_table, selection = _load_run_table(request)
    else:
        selection = request.selector
        _validate_selection(selection)
    output_root = pathsafety.resolve_output_root(
        request.output_dir, _run_dirs(selection)
    )
    if request.options.cache_dir is None:
        request.options.cache_dir = output_root.parent / "analysis-cache"
    req_hash = (
        provenance.request_hash(request)
        if scoped_table is None
        else _run_table_request_hash(request, scoped_table)
    )
    generator, helper_hashes = _generator_identity()
    if scoped_table is None:
        evidence = prepare_evidence(request, selection)
    else:
        evidence = {"prepared": {RUN_TABLE_KEY: scoped_table}, "warnings": [], "needs_fetch": []}
    warnings = list(evidence["warnings"])
    needs_fetch = evidence["needs_fetch"]
    prepared = evidence["prepared"]

    if needs_fetch:
        # options.fetch_wandb would have made the adapter fetch instead.
        return AnalysisResult(
            output_dir=output_root,
            exit_code=1,
            bundle={
                "schema_version": BUNDLE_SCHEMA,
                "incomplete": True,
                "reason": "W&B sources need --fetch-wandb",
                "needs_fetch": needs_fetch,
                "warnings": warnings,
            },
            needs_fetch=needs_fetch,
        )

    # Run every analysis before writing anything: one hard failure must not
    # corrupt artifacts that were already planned.
    outputs: dict[str, AnalysisOutput] = {}
    hard_error = False
    for name in request.analyses:
        spec = registry.get_spec(name)
        params = registry.validate_parameters(name, request.parameters.get(name, {}))
        params.setdefault("milestone_policy", request.options.milestone_policy)
        context = AnalysisContext(
            spec=spec,
            parameters=params,
            runs=list(selection.runs),
            prepared=prepared,
            output_dir=output_root,
            options=request.options,
            req_hash=req_hash,
            generator=generator,
            helper_hashes=helper_hashes,
        )
        try:
            out = analyses_mod.runner_for(name)(context)
            if not isinstance(out, AnalysisOutput):
                raise ExecutionError(
                    f"analysis {name!r} returned {type(out).__name__}, not AnalysisOutput"
                )
        except (RequestError, ProfileConflictError, UnsafePathError):
            raise
        except UnavailableError as error:
            out = AnalysisOutput(analysis=name, status="unavailable", reason=str(error))
        except Exception as error:  # noqa: BLE001 - captured as a per-analysis error status
            out = AnalysisOutput(
                analysis=name, status="error", reason=f"{type(error).__name__}: {error}"
            )
            hard_error = True
        outputs[name] = out

    plan_statuses: list[dict[str, Any]] = []
    analysis_statuses: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    missing_required = False
    for name in request.analyses:
        out = outputs[name]
        spec = registry.get_spec(name)
        produced: set[tuple[str, str]] = set()
        entry: dict[str, Any] = {
            "name": name,
            "status": out.status,
            "reason": out.reason,
            "metadata": out.metadata or {},
            "artifacts": [],
        }
        if out.warnings:
            warnings.extend(f"analysis {name}: {warning}" for warning in out.warnings)
        for table in out.tables:
            produced.add((table.artifact_id, "json"))
            plan_statuses.append(
                {
                    "analysis": name,
                    "artifact_id": table.artifact_id,
                    "media": "json",
                    "required": _is_required(spec, table.artifact_id, "json"),
                    "payload": table.payload,
                    "run_id": getattr(table, "run_id", None),
                    "condition": getattr(table, "condition", None),
                }
            )
            entry["artifacts"].append(
                {
                    "artifact_id": table.artifact_id,
                    "media": "json",
                    "status": "available",
                }
            )
            if table.csv_rows is not None:
                produced.add((table.artifact_id, "csv"))
                plan_statuses.append(
                    {
                        "analysis": name,
                        "artifact_id": table.artifact_id,
                        "media": "csv",
                        "required": _is_required(spec, table.artifact_id, "csv"),
                        "csv_rows": table.csv_rows,
                        "csv_compression": table.csv_compression,
                        "run_id": getattr(table, "run_id", None),
                        "condition": getattr(table, "condition", None),
                    }
                )
                entry["artifacts"].append(
                    {
                        "artifact_id": table.artifact_id,
                        "media": "csv",
                        "status": "available",
                    }
                )
        for figure in out.figures:
            produced.add((figure.artifact_id, figure.ext))
            plan_statuses.append(
                {
                    "analysis": name,
                    "artifact_id": figure.artifact_id,
                    "media": figure.ext,
                    "required": _is_required(spec, figure.artifact_id, figure.ext),
                    "figure_render": figure.render,
                    "run_id": getattr(figure, "run_id", None),
                    "condition": getattr(figure, "condition", None),
                }
            )
            entry["artifacts"].append(
                {
                    "artifact_id": figure.artifact_id,
                    "media": figure.ext,
                    "status": "available",
                }
            )
        for out_spec in spec.outputs:
            if (
                out_spec.required
                and (out_spec.artifact_id, out_spec.media) not in produced
            ):
                entry["artifacts"].append(
                    {
                        "artifact_id": out_spec.artifact_id,
                        "media": out_spec.media,
                        "status": "unavailable",
                        "reason": "required artifact was not produced",
                    }
                )
                missing_required = True
        analysis_statuses.append(entry)
        metrics_rows.extend(frame.to_dict() for frame in out.frames)

    # Output preflight completes before any write.
    prior = _load_prior_bundle(output_root)
    plan = export_mod.plan_outputs(output_root, plan_statuses, prior)
    prior_owned: set[str] = set()
    if prior:
        prior_owned = {
            entry["relative_path"]
            for entry in prior.get("artifacts", [])
            if isinstance(entry, dict) and entry.get("relative_path")
        }
    planned = {
        item.relative_path: pathsafety.safe_output_path(output_root, item.relative_path)
        for item in plan.artifacts
    }
    pathsafety.check_replacements(output_root, planned, prior_owned=prior_owned)
    for relative in plan.bundle.get("remove", []):
        stale = pathsafety.safe_output_path(output_root, relative)
        if stale.is_symlink() or stale.is_file():
            stale.unlink()
    output_root.mkdir(parents=True, exist_ok=True)

    all_inputs: list[dict[str, Any]] = []
    all_row_refs: list[dict[str, Any]] = []
    if scoped_table is not None:
        from .results.table import table_inputs

        all_inputs.extend(table_inputs(scoped_table))
    else:
        for per_source in prepared.values():
            for result in per_source.values():
                all_inputs.extend(result.inputs)
                all_row_refs.extend(result.raw_row_refs)
    options_record = _options_record(request, request.options.cache_dir)
    overrides_record = {
        record.run_id: dict(record.metadata_overrides)
        for record in selection.runs
        if record.metadata_overrides
    }

    (output_root / "selected-runs.json").write_text(
        json.dumps(
            {
                "schema_version": SELECTED_RUNS_SCHEMA,
                "request_hash": req_hash,
                "runs": [_normalized_run(record) for record in selection.runs],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_root / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in metrics_rows),
        encoding="utf-8",
    )
    (output_root / "metrics.csv").write_text(csv_text(metrics_rows), encoding="utf-8")

    artifact_records: list[dict[str, Any]] = []
    write_errors = False
    for item in plan.artifacts:
        destination = planned[item.relative_path]
        destination.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "analysis": item.analysis,
            "artifact_id": item.artifact_id,
            "metadata_overrides": overrides_record,
        }
        try:
            if item.media in ("png", "svg"):
                if item.figure_render is None:
                    raise ExecutionError(
                        f"figure artifact {item.relative_path} has no renderer"
                    )
                item.figure_render(destination)
                sidecar = provenance.figure_provenance(
                    request=request,
                    req_hash=req_hash,
                    inputs=all_inputs,
                    raw_row_refs=all_row_refs,
                    generator=generator,
                    helper_hashes=helper_hashes,
                    figure_path=destination,
                    metadata=metadata,
                    options=options_record,
                )
                write_json(
                    destination.with_name(destination.name + ".provenance.json"),
                    sidecar,
                )
            elif item.media == "csv":
                # CSV is only an export of the JSON twin, which embeds the
                # provenance for both.
                text = csv_text(item.csv_rows or [])
                if item.csv_compression == "gzip":
                    with io.BytesIO() as compressed:
                        with gzip.GzipFile(
                            fileobj=compressed, mode="wb", filename="", mtime=0
                        ) as stream:
                            stream.write(text.encode("utf-8"))
                        destination.write_bytes(compressed.getvalue())
                else:
                    destination.write_text(text, encoding="utf-8")
            else:
                body = dict(item.payload or {})
                body.pop("provenance", None)
                write_json(destination, body)
                record = provenance.table_provenance(
                    request=request,
                    req_hash=req_hash,
                    inputs=all_inputs,
                    raw_row_refs=all_row_refs,
                    generator=generator,
                    helper_hashes=helper_hashes,
                    output_path=destination,
                    metadata=metadata,
                    options=options_record,
                )
                body["provenance"] = record
                write_json(destination, body)
            artifact_records.append(
                {
                    "relative_path": item.relative_path,
                    "analysis": item.analysis,
                    "artifact_id": item.artifact_id,
                    "media": item.media,
                    "status": "available",
                    "sha256": provenance.hash_output(destination),
                }
            )
        except Exception as error:  # noqa: BLE001 - one failed artifact must not lose the bundle
            write_errors = True
            warnings.append(
                f"artifact {item.relative_path} failed: {type(error).__name__}: {error}"
            )
            artifact_records.append(
                {
                    "relative_path": item.relative_path,
                    "analysis": item.analysis,
                    "artifact_id": item.artifact_id,
                    "media": item.media,
                    "status": "error",
                    "reason": f"{type(error).__name__}: {error}",
                }
            )

    bundle = {
        "schema_version": BUNDLE_SCHEMA,
        "request_hash": req_hash,
        "registry": registry.registry_record(),
        "options": options_record,
        "code_state": code_state(),
        "generator": generator,
        "runs": [_normalized_run(record) for record in selection.runs],
        "analyses": analysis_statuses,
        "artifacts": artifact_records,
        "warnings": warnings,
        "metadata": {"metadata_overrides": overrides_record},
    }
    write_json(output_root / "analyses.json", bundle)  # written last

    exit_code = 2 if hard_error or write_errors else (1 if missing_required else 0)
    return AnalysisResult(
        output_dir=output_root,
        exit_code=exit_code,
        bundle=bundle,
        needs_fetch=needs_fetch,
    )


def dry_run(request: AnalysisRequest) -> AnalysisResult:
    """Validate everything without rendering, fetching, caching, or writing
    output. Reports source metadata, profiles, hashes, compatibility, and
    the artifact plan; `needs_fetch` entries do not claim validation."""
    request.validate()
    if request.run_table is not None:
        _, selection = _load_run_table(request)
        evidence = {"warnings": [], "needs_fetch": []}
    else:
        selection = request.selector
        _validate_selection(selection)
    output_root = pathsafety.resolve_output_root(
        request.output_dir, _run_dirs(selection)
    )
    if request.options.cache_dir is None:
        request.options.cache_dir = output_root.parent / "analysis-cache"
    if request.run_table is None:
        evidence = prepare_evidence(request, selection)
    warnings = evidence["warnings"]
    needs_fetch = evidence["needs_fetch"]
    # The plan itself stays empty (no analyses run here); the root and
    # replacement rules are still checked without creating anything.
    prior = _load_prior_bundle(output_root)
    plan = export_mod.plan_outputs(output_root, [], prior)
    pathsafety.check_replacements(output_root, {}, prior_owned=frozenset())
    exit_code = 0 if not needs_fetch and not warnings else 1
    return AnalysisResult(
        output_dir=output_root,
        exit_code=exit_code,
        bundle={
            "dry_run": True,
            "plan": [item.relative_path for item in plan.artifacts],
            "warnings": warnings,
            "needs_fetch": needs_fetch,
            "runs": [_normalized_run(record) for record in selection.runs],
        },
        needs_fetch=needs_fetch,
    )
