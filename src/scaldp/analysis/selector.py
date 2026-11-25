"""analysis-runs/v1 selection: manifests, sidecars, and path resolution.

The runner never resolves a run from a W&B id, glob, latest timestamp, or
directory naming convention. Every record is explicit and validated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import RequestError
from .pathsafety import reject_symlink, resolve_source
from . import (
    INPUT_SIDECAR_NAME,
    REQUEST_SCHEMA,
    RUNS_MANIFEST_SCHEMA,
    RUN_RECORD_SCHEMA,
)

PLACEHOLDER_PREFIX = "<FILL:"

# Recognized source kinds (v1). Each maps to exactly one adapter.
SOURCE_KINDS = (
    "managed_attempt",  # verified managed attempt directory (P1 saved_results)
    "managed_grid",  # managed checkpoint grid: grid.json + verified attempts (EF6b)
    "eval_json",  # evaluation_<transitions>.json (flat, prefixed, monitor, stratified)
    "ppo_eval_json",  # eval_ppo_reference.py output: reference.json / --output (flat, bridged, stratified)
    "trainer_log",  # local trainer metric log: JSONL or CSV, transitions axis
    "wandb_export",  # frozen local W&B export JSON (rows form); optional remote path
    "action_probe",  # precomputed cell JSON from action_distribution_probe.py
    "disagreement_panel",  # versioned raw diagnostic panel; never task-return data
    "tfevents",  # RSL-RL TensorBoard event file (Train/*, Metrics/*, Curriculum/*)
    "clip_stills",  # posthoc-clip-manifest/v1: stills of rendered clips (H-E148)
)

RUN_FIELDS_REQUIRED = (
    "id",
    "run_dir",
    "label",
    "env_profile",
    "policy_profile",
    "state",
    "task_id",
    "sources",
)
SOURCE_FIELDS_REQUIRED = ("id", "kind", "path", "condition", "schema", "axis_mapping")

# Fields a metadata override may fill when the record leaves them missing.
OVERRIDABLE_FIELDS = ("label", "env_profile", "policy_profile", "state", "task_id")


@dataclass
class SourceRef:
    source_id: str
    kind: str
    declared_path: str
    condition: str | None
    schema: str
    axis_mapping: dict[str, Any]
    run_dir: Path
    input_root: str | None = None  # declared input_root name, if any
    remote: str | None = None  # fully qualified W&B path (wandb_export)
    resolved_path: Path | None = None  # set by resolve()
    artifact_map: dict[str, str] = field(
        default_factory=dict
    )  # relocation map for managed attempts

    def validate(self) -> None:
        """Check one source declaration's shape; resolution happens later."""
        if not isinstance(self.source_id, str) or not self.source_id:
            raise RequestError("source id must be a non-empty string")
        if self.kind not in SOURCE_KINDS:
            raise RequestError(
                f"source {self.source_id!r}: unknown kind {self.kind!r}; "
                f"known: {', '.join(SOURCE_KINDS)}"
            )
        if not isinstance(self.declared_path, str) or not self.declared_path:
            raise RequestError(
                f"source {self.source_id!r}: path must be a non-empty string"
            )
        if not isinstance(self.schema, str) or not self.schema:
            raise RequestError(
                f"source {self.source_id!r}: schema must be a non-empty string"
            )
        if not isinstance(self.axis_mapping, dict):
            raise RequestError(
                f"source {self.source_id!r}: axis_mapping must be an object"
            )
        if self.condition is not None and not isinstance(self.condition, str):
            raise RequestError(
                f"source {self.source_id!r}: condition must be a string or null"
            )
        if self.input_root is not None and (
            not isinstance(self.input_root, str) or not self.input_root
        ):
            raise RequestError(
                f"source {self.source_id!r}: input_root must be a non-empty string or null"
            )
        if self.remote is not None:
            parts = self.remote.split("/") if isinstance(self.remote, str) else []
            if len(parts) != 3 or any(not part for part in parts):
                raise RequestError(
                    f"source {self.source_id!r}: remote must be a fully qualified "
                    f"'entity/project/run_id', got {self.remote!r}"
                )
        if not isinstance(self.artifact_map, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in self.artifact_map.items()
        ):
            raise RequestError(
                f"source {self.source_id!r}: artifact_map must map strings to strings"
            )


@dataclass
class RunRecord:
    run_id: str
    run_dir: Path
    label: str
    env_profile: str
    policy_profile: str
    state: str
    task_id: str
    sources: list[SourceRef]
    manifest_path: Path | None = None
    metadata_overrides: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_placeholder(self) -> bool:
        """True when any required field still carries a visible placeholder."""

        def is_ph(value: Any) -> bool:
            return isinstance(value, str) and value.startswith(PLACEHOLDER_PREFIX)

        return any(
            is_ph(getattr(self, name))
            for name in (
                "run_id",
                "label",
                "env_profile",
                "policy_profile",
                "state",
                "task_id",
            )
        )


@dataclass
class Selection:
    runs: list[RunRecord]
    input_roots: dict[str, Path] = field(default_factory=dict)  # name -> resolved root
    manifest_path: Path | None = None


def resolve_record(record: RunRecord, input_roots: dict[str, Path]) -> RunRecord:
    """Resolve every source path (against its run dir or declared input_root),
    refusing escape, symlinks, and nonexistent paths. W&B sources resolve to
    their declared cache path when present; a missing cache stays unresolved
    so the adapter can report needs_fetch instead of an unsafe path."""
    for source in record.sources:
        source.validate()
        if source.input_root is not None:
            if source.input_root not in input_roots:
                raise RequestError(
                    f"source {source.source_id!r} of run {record.run_id!r} names "
                    f"undeclared input_root {source.input_root!r}"
                )
            root = input_roots[source.input_root]
        else:
            root = record.run_dir
        what = f"source {source.source_id!r} of run {record.run_id!r}"
        if source.kind == "wandb_export":
            resolved = resolve_source(
                Path(source.declared_path),
                root,
                what=f"{what} (cache path)",
                must_exist=False,
            )
            if resolved.exists():
                reject_symlink(root / Path(source.declared_path), what=what)
                source.resolved_path = resolved
            # A missing cache path stays unresolved; the adapter raises NeedsFetch.
        else:
            source.resolved_path = resolve_source(
                Path(source.declared_path), root, what=what
            )
    return record


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise RequestError(f"cannot read {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise RequestError(f"{path} is not valid JSON: {error}") from error


def _require_str(raw: dict[str, Any], name: str, *, where: str, path: Path) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value:
        raise RequestError(
            f"{path}: {where} {name} must be a non-empty string, got {value!r}"
        )
    return value


def _source_from(raw: Any, *, where: str, path: Path, run_dir: Path) -> SourceRef:
    if not isinstance(raw, dict):
        raise RequestError(f"{path}: {where} must be an object")
    missing = [name for name in SOURCE_FIELDS_REQUIRED if name not in raw]
    if missing:
        raise RequestError(
            f"{path}: {where} missing required fields: {', '.join(missing)}"
        )
    kind = raw["kind"]
    if kind not in SOURCE_KINDS:
        raise RequestError(
            f"{path}: {where} unknown source kind {kind!r}; known: {', '.join(SOURCE_KINDS)}"
        )
    declared = raw["path"]
    if not isinstance(declared, str) or not declared:
        raise RequestError(f"{path}: {where} path must be a non-empty string")
    # A W&B source may name its frozen cache under 'cache_path'; that local
    # file is what the reader opens, so it wins over 'path'.
    cache_path = raw.get("cache_path")
    if kind == "wandb_export" and isinstance(cache_path, str) and cache_path:
        declared = cache_path
    source = SourceRef(
        source_id=raw["id"],
        kind=kind,
        declared_path=declared,
        condition=raw.get("condition"),
        schema=raw["schema"],
        axis_mapping=raw["axis_mapping"],
        run_dir=run_dir,
        input_root=raw.get("input_root"),
        remote=raw.get("remote"),
        artifact_map=raw.get("artifact_map", {}),
    )
    source.validate()
    return source


def _record_from(raw: Any, *, base: Path, where: str, path: Path) -> RunRecord:
    if not isinstance(raw, dict):
        raise RequestError(f"{path}: {where} must be an object")
    schema = raw.get("schema_version")
    if schema is not None and schema != RUN_RECORD_SCHEMA:
        raise RequestError(
            f"{path}: {where} schema_version must be {RUN_RECORD_SCHEMA!r} or absent, got {schema!r}"
        )
    missing = [name for name in RUN_FIELDS_REQUIRED if name not in raw]
    if missing:
        raise RequestError(
            f"{path}: {where} missing required fields: {', '.join(missing)}"
        )
    run_id = _require_str(raw, "id", where=where, path=path)
    run_dir_value = _require_str(raw, "run_dir", where=where, path=path)
    run_dir = (base / run_dir_value).resolve(strict=False)
    if not run_dir.exists():
        raise RequestError(f"{path}: {where} run_dir does not exist: {run_dir_value}")
    if not run_dir.is_dir():
        raise RequestError(
            f"{path}: {where} run_dir is not a directory: {run_dir_value}"
        )
    fields = {
        name: _require_str(raw, name, where=where, path=path)
        for name in OVERRIDABLE_FIELDS
    }
    overrides = raw.get("metadata_overrides", {})
    if not isinstance(overrides, dict):
        raise RequestError(f"{path}: {where} metadata_overrides must be an object")
    sources_payload = raw["sources"]
    if not isinstance(sources_payload, list) or not sources_payload:
        raise RequestError(f"{path}: {where} sources must be a non-empty list")
    sources: list[SourceRef] = []
    seen: set[str] = set()
    for index, source_raw in enumerate(sources_payload):
        source = _source_from(
            source_raw, where=f"{where}.sources[{index}]", path=path, run_dir=run_dir
        )
        if source.source_id in seen:
            raise RequestError(
                f"{path}: {where} duplicate source id {source.source_id!r}"
            )
        seen.add(source.source_id)
        sources.append(source)
    return RunRecord(
        run_id=run_id,
        run_dir=run_dir,
        label=fields["label"],
        env_profile=fields["env_profile"],
        policy_profile=fields["policy_profile"],
        state=fields["state"],
        task_id=fields["task_id"],
        sources=sources,
        manifest_path=path,
        metadata_overrides=overrides,
        raw=raw,
    )


def _load_input_roots(value: Any, base: Path, path: Path) -> dict[str, Path]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise RequestError(
            f"{path}: 'input_roots' must be an object mapping names to path strings"
        )
    roots: dict[str, Path] = {}
    for name, declared in value.items():
        if not isinstance(name, str) or not name:
            raise RequestError(f"{path}: input_root names must be non-empty strings")
        if not isinstance(declared, str) or not declared:
            raise RequestError(f"{path}: input_root {name!r} must be a path string")
        declared_path = base / declared
        if declared_path.is_symlink():
            raise RequestError(
                f"{path}: input_root {name!r} must not be a symlink: {declared}"
            )
        resolved = declared_path.resolve(strict=False)
        if not resolved.exists():
            raise RequestError(
                f"{path}: input_root {name!r} does not exist: {declared}"
            )
        if not resolved.is_dir():
            raise RequestError(
                f"{path}: input_root {name!r} is not a directory: {declared}"
            )
        roots[name] = resolved
    return roots


def load_manifest(path: Path) -> Selection:
    """Parse one analysis-runs/v1 manifest (JSON only).

    Rejects: wrong schema_version, non-object runs, duplicate ids, missing
    fields, nonexistent run dirs, undeclared input_root references, a manifest
    that is itself an analysis-request/v1, and relative input_roots that do
    not exist. Relative paths resolve against the manifest parent.
    """
    path = Path(path)
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise RequestError(f"{path}: manifest root must be a JSON object")
    schema = payload.get("schema_version")
    if schema == REQUEST_SCHEMA:
        raise RequestError(
            f"{path}: this is an {REQUEST_SCHEMA} document; the selector takes an "
            f"{RUNS_MANIFEST_SCHEMA} manifest (selector parsing must not recurse)"
        )
    if schema != RUNS_MANIFEST_SCHEMA:
        raise RequestError(
            f"{path}: schema_version must be {RUNS_MANIFEST_SCHEMA!r}, got {schema!r}"
        )
    runs_payload = payload.get("runs")
    if not isinstance(runs_payload, list) or not runs_payload:
        raise RequestError(f"{path}: 'runs' must be a non-empty list")
    try:
        base = path.resolve(strict=True).parent
    except OSError as error:
        raise RequestError(f"cannot resolve manifest {path}: {error}") from error
    roots = _load_input_roots(payload.get("input_roots"), base, path)
    records: list[RunRecord] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(runs_payload):
        record = _record_from(raw, base=base, where=f"runs[{index}]", path=path)
        if record.run_id in seen_ids:
            raise RequestError(f"{path}: duplicate run id {record.run_id!r}")
        seen_ids.add(record.run_id)
        records.append(record)
    return Selection(runs=records, input_roots=roots, manifest_path=path)


def load_run_dir_sidecar(run_dir: Path) -> RunRecord:
    """Read exactly <run>/analysis-inputs.json with one analysis-run/v1
    record; its run_dir is the supplied directory. A missing or malformed
    sidecar raises RequestError exit-2 with a message directing the caller to
    an analysis-runs/v1 manifest. This lane never writes sidecars."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        raise RequestError(f"--run-dir does not exist: {run_dir}")
    if not run_dir.is_dir():
        raise RequestError(f"--run-dir is not a directory: {run_dir}")
    resolved = run_dir.resolve(strict=True)
    sidecar = resolved / INPUT_SIDECAR_NAME
    if not sidecar.is_file():
        raise RequestError(
            f"{sidecar} not found: direct --run-dir requires a per-run "
            f"{INPUT_SIDECAR_NAME} sidecar holding one {RUN_RECORD_SCHEMA} record; "
            f"write an {RUNS_MANIFEST_SCHEMA} manifest instead (see the manifest "
            f"helper) and pass it with --runs-json"
        )
    payload = _read_json(sidecar)
    record = _record_from(
        payload, base=resolved.parent, where=INPUT_SIDECAR_NAME, path=sidecar
    )
    record.run_dir = resolved
    record.manifest_path = None
    return record


def build_selection(run_dirs: list[Path] | None, runs_json: Path | None) -> Selection:
    """Build the selector from exactly one of --run-dir (repeatable, sidecar
    required) or --runs-json."""
    if run_dirs and runs_json is not None:
        raise RequestError("--run-dir and --runs-json are mutually exclusive")
    if runs_json is not None:
        return load_manifest(Path(runs_json))
    if run_dirs:
        return Selection(runs=[load_run_dir_sidecar(Path(item)) for item in run_dirs])
    raise RequestError("provide --run-dir (repeatable) or --runs-json")
