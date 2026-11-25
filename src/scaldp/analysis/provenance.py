"""Provenance records: per-table (embedded) and per-figure sidecar
(analysis-figure-provenance/v1), plus code state and request hashing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from . import (
    __version__,
    BUNDLE_SCHEMA,
    FIGURE_PROVENANCE_SCHEMA,
    METRICS_SCHEMA,
    REQUEST_SCHEMA,
)
from scaldp.resources import source_root

from .hashing import file_identity, sha256_bytes, sha256_file
from .request import AnalysisRequest


def _canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _selector_payload(request: AnalysisRequest) -> dict[str, Any]:
    selection = request.selector
    sources_of = lambda record: [  # noqa: E731
        {
            "id": source.source_id,
            "kind": source.kind,
            "declared_path": source.declared_path,
            "condition": source.condition,
            "schema": source.schema,
            "axis_mapping": source.axis_mapping,
            "input_root": source.input_root,
            "remote": source.remote,
        }
        for source in record.sources
    ]
    return {
        "manifest_path": str(selection.manifest_path)
        if selection.manifest_path
        else None,
        "run_dirs": [str(record.run_dir) for record in selection.runs],
        "runs": [
            {"id": record.run_id, "sources": sources_of(record)}
            for record in selection.runs
        ],
    }


def _options_payload(
    request: AnalysisRequest, *, include_dry_run: bool
) -> dict[str, Any]:
    options = {
        "fetch_wandb": bool(request.options.fetch_wandb),
        "source_preference": request.options.source_preference,
        "milestone_policy": request.options.milestone_policy,
        "cache_dir": str(request.options.cache_dir)
        if request.options.cache_dir
        else None,
    }
    if include_dry_run:
        options["dry_run"] = bool(request.options.dry_run)
    return options


def request_hash(request: AnalysisRequest) -> str:
    """Stable hash over the canonicalized request (no output-dir absolute
    path churn: the declared output path string participates, resolved paths
    of sources participate). Stable across reruns from different working
    directories given the same declared paths."""
    payload = {
        "analyses": list(request.analyses),
        "parameters": request.parameters,
        "options": _options_payload(request, include_dry_run=False),
        "selector": _selector_payload(request),
        "output_dir": str(request.output_dir),
    }
    return sha256_bytes(_canonical_json(payload))


def code_state(repo_hint: Path | None = None) -> dict[str, Any]:
    """Package version, git commit, and dirty flag of the checkout that owns
    this file. A dirty checkout records dirty=true; the code version is
    recorded in addition to git state, never instead of it. Without working
    git, git_presence is false and dirty stays true (fail-visible: the
    runner never claims a clean checkout it cannot verify). A source root
    that is not the running code raises SourceRootMismatchError."""
    repo = source_root(repo_hint, require_running=True)
    state: dict[str, Any] = {
        "version": __version__,
        "git_commit": None,
        "dirty": True,
        "git_presence": False,
    }
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=20,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return state
    if head.returncode != 0 or status.returncode != 0:
        return state
    state["git_commit"] = head.stdout.strip() or None
    state["git_presence"] = True
    state["dirty"] = bool(status.stdout.strip())
    return state


def _import_name(path: Path) -> str:
    """Dotted import-style name: climb through package directories (those
    holding an __init__.py); bare scripts keep their file stem."""
    parts: list[str] = []
    current = path.resolve()
    if current.name == "__init__.py":
        current = current.parent
    else:
        parts.append(current.stem)
        current = current.parent
    while (current / "__init__.py").exists():
        parts.append(current.name)
        current = current.parent
    return ".".join(reversed(parts)) or path.stem


def generator_hashes(modules: list[Path]) -> dict[str, Any]:
    """sha256 for the generator entry script and every helper module file,
    keyed by import name."""
    out: dict[str, Any] = {}
    for path in modules:
        path = Path(path)
        digest, size = sha256_file(path)
        out[_import_name(path)] = {
            "path": path.resolve().as_posix(),
            "sha256": digest,
            "size_bytes": size,
        }
    return out


def _base_record(
    *,
    req_hash: str,
    inputs: list[dict[str, Any]],
    raw_row_refs: list[dict[str, Any]],
    generator: dict[str, Any],
    helper_hashes: dict[str, Any],
    output: dict[str, Any],
    metadata: dict[str, Any],
    options: dict[str, Any],
) -> dict[str, Any]:
    return {
        "request_hash": req_hash,
        "inputs": inputs,
        "raw_row_refs": raw_row_refs,
        "generator": generator,
        "helper_hashes": helper_hashes,
        "output": output,
        "schema_versions": {
            "request": REQUEST_SCHEMA,
            "metrics": METRICS_SCHEMA,
            "bundle": BUNDLE_SCHEMA,
        },
        "metadata": metadata,
        "options": options,
    }


def table_provenance(
    *,
    request: AnalysisRequest,
    req_hash: str,
    inputs: list[dict[str, Any]],
    raw_row_refs: list[dict[str, Any]],
    generator: dict[str, Any],
    helper_hashes: dict[str, Any],
    output_path: Path,
    metadata: dict[str, Any],
    options: dict[str, Any],
) -> dict[str, Any]:
    """Provenance embedded in one table/structured artifact. The output hash
    covers this artifact's own bytes and excludes any sidecar hashes.

    Because the record is embedded in the artifact it describes, the hash is
    taken over the artifact body as written WITHOUT the embedded "provenance"
    member: the caller writes that body first, calls this function, then
    embeds the returned record. Consumers verify by removing the
    "provenance" member and re-hashing."""
    digest, _ = sha256_file(output_path)
    record = _base_record(
        req_hash=req_hash,
        inputs=inputs,
        raw_row_refs=raw_row_refs,
        generator=generator,
        helper_hashes=helper_hashes,
        output={"path": output_path.resolve(strict=False).as_posix(), "sha256": digest},
        metadata=metadata,
        options=options,
    )
    record["embedded"] = True
    return record


def figure_provenance(
    *,
    request: AnalysisRequest,
    req_hash: str,
    inputs: list[dict[str, Any]],
    raw_row_refs: list[dict[str, Any]],
    generator: dict[str, Any],
    helper_hashes: dict[str, Any],
    figure_path: Path,
    metadata: dict[str, Any],
    options: dict[str, Any],
) -> dict[str, Any]:
    """analysis-figure-provenance/v1 sidecar for one figure. The output hash
    excludes the sidecar's own hash; the bundle never self-hashes."""
    digest, _ = sha256_file(figure_path)
    record = _base_record(
        req_hash=req_hash,
        inputs=inputs,
        raw_row_refs=raw_row_refs,
        generator=generator,
        helper_hashes=helper_hashes,
        output={"path": figure_path.resolve(strict=False).as_posix(), "sha256": digest},
        metadata=metadata,
        options=options,
    )
    record["schema_version"] = FIGURE_PROVENANCE_SCHEMA
    return record


def hash_output(path: Path) -> str:
    return sha256_file(path)[0]


def hash_bytes(data: bytes) -> str:
    return sha256_bytes(data)


def input_identity(path: Path, declared: str | None = None) -> dict[str, Any]:
    return file_identity(path, declared_path=declared)
