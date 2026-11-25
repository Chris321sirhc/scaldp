#!/usr/bin/env python3
"""Promote immutable, checksummed run bundles from JUWELS scratch storage.

The command intentionally keeps active training I/O on scratch.  A promotion copies
only files selected by a version-controlled JSON bundle specification, verifies the
staged copy, and publishes it with one same-filesystem rename.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence


SPEC_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
BUNDLE_SPEC_NAME = "bundle-spec.json"
PROJECT_ENV = "PROJECT_hai_1075"
SCRATCH_ENV = "SCRATCH_hai_1075"
PROJECT_NAME = "hai_1075"
USERNAME = "JSC_USER_PLACEHOLDER"
EXPECTED_PROJECT_ROOT = Path("/p/project1/hai_1075")
EXPECTED_SCRATCH_ROOT = Path("/p/KIT_WORKSPACE/")
STORE_DIRNAME = "scaldp-artifacts"
ALLOWED_SOURCE_ROOTS = {"scaldp-logs", "scaldp-dp-outputs", "scaldp-datasets"}
BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
DEFAULT_EXCLUDES = (
    "**/__pycache__/**",
    "**/*.pyc",
    "**/*.tmp",
    "**/events.out.tfevents.*",
    "**/.cache/**",
    "**/wandb/latest-run/**",
)


class ArtifactError(RuntimeError):
    """An expected, user-facing bundle error."""


@dataclass(frozen=True)
class SelectedFile:
    source: Path
    relative: PurePosixPath
    size: int


@dataclass(frozen=True)
class Quota:
    data_usage: int
    data_hard_limit: int
    inode_usage: int | None
    inode_hard_limit: int | None
    raw: Any

    @property
    def data_remaining(self) -> int:
        return self.data_hard_limit - self.data_usage

    @property
    def inode_remaining(self) -> int | None:
        if self.inode_usage is None or self.inode_hard_limit is None:
            return None
        return self.inode_hard_limit - self.inode_usage


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    amount = float(value)
    for unit in units:
        if abs(amount) < 1024 or unit == units[-1]:
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024
    raise AssertionError("unreachable")


def _safe_relative_path(
    value: Any, label: str, *, allowed_roots: bool = False
) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise ArtifactError(f"{label} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ArtifactError(
            f"{label} must be a normalized relative path without traversal: {value!r}"
        )
    if allowed_roots and path.parts[0] not in ALLOWED_SOURCE_ROOTS:
        roots = ", ".join(sorted(ALLOWED_SOURCE_ROOTS))
        raise ArtifactError(f"{label} must start with one of: {roots}")
    return path


def _validate_string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise ArtifactError(f"{label} must be a list of non-empty strings")
    return value


def load_spec(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ArtifactError(f"cannot read bundle spec {path}: {exc}") from exc
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"invalid JSON in bundle spec {path}: {exc}") from exc
    validate_spec(spec)
    return spec, _canonical_json_bytes(spec)


def validate_spec(spec: Any) -> None:
    if not isinstance(spec, dict):
        raise ArtifactError("bundle spec must be a JSON object")
    allowed = {
        "schema_version",
        "bundle_id",
        "description",
        "thesis_critical",
        "run_ids",
        "job_ids",
        "wandb_run_ids",
        "config_references",
        "components",
    }
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ArtifactError(f"unknown bundle spec fields: {', '.join(unknown)}")
    if spec.get("schema_version") != SPEC_SCHEMA_VERSION:
        raise ArtifactError(
            f"unsupported bundle spec schema_version {spec.get('schema_version')!r}; "
            f"expected {SPEC_SCHEMA_VERSION}"
        )
    bundle_id = spec.get("bundle_id")
    if not isinstance(bundle_id, str) or not BUNDLE_ID_RE.fullmatch(bundle_id):
        raise ArtifactError("bundle_id must be 1-128 safe filename characters")
    if not isinstance(spec.get("description"), str) or not spec["description"].strip():
        raise ArtifactError("description must be a non-empty string")
    if not isinstance(spec.get("thesis_critical"), bool):
        raise ArtifactError("thesis_critical must be a boolean")
    for field in ("run_ids", "job_ids", "wandb_run_ids", "config_references"):
        values = _validate_string_list(spec.get(field), field)
        if len(values) != len(set(values)):
            raise ArtifactError(f"{field} contains duplicates")
    for index, value in enumerate(spec["config_references"]):
        _safe_relative_path(value, f"config_references[{index}]")

    components = spec.get("components")
    if not isinstance(components, list) or not components:
        raise ArtifactError("components must be a non-empty list")
    component_paths: set[PurePosixPath] = set()
    for index, component in enumerate(components):
        label = f"components[{index}]"
        if not isinstance(component, dict):
            raise ArtifactError(f"{label} must be an object")
        unknown_component = sorted(
            set(component) - {"path", "required", "include", "exclude"}
        )
        if unknown_component:
            raise ArtifactError(
                f"unknown {label} fields: {', '.join(unknown_component)}"
            )
        path = _safe_relative_path(
            component.get("path"), f"{label}.path", allowed_roots=True
        )
        if path in component_paths:
            raise ArtifactError(f"duplicate component destination: {path}")
        component_paths.add(path)
        if not isinstance(component.get("required"), bool):
            raise ArtifactError(f"{label}.required must be a boolean")
        for field in ("include", "exclude"):
            if field in component:
                patterns = _validate_string_list(component[field], f"{label}.{field}")
                for pattern in patterns:
                    pattern_path = PurePosixPath(pattern)
                    if pattern_path.is_absolute() or ".." in pattern_path.parts:
                        raise ArtifactError(
                            f"{label}.{field} contains unsafe pattern {pattern!r}"
                        )


def _append_username(root: Path) -> Path:
    return root if root.name == USERNAME else root / USERNAME


def resolve_roots(args: argparse.Namespace) -> tuple[Path, Path, Path, dict[str, str]]:
    sources: dict[str, str] = {}
    if getattr(args, "scratch_root", None):
        scratch_root = Path(args.scratch_root).expanduser()
        sources["scratch"] = "--scratch-root"
    else:
        raw_scratch = os.environ.get(SCRATCH_ENV)
        scratch_root = _append_username(
            Path(raw_scratch) if raw_scratch else EXPECTED_SCRATCH_ROOT
        )
        sources["scratch"] = (
            SCRATCH_ENV if raw_scratch else "expected fallback (unverified)"
        )

    if getattr(args, "store_root", None):
        store_root = Path(args.store_root).expanduser()
        project_root = store_root.parent
        sources["project"] = "--store-root"
    else:
        if getattr(args, "project_root", None):
            project_account_root = Path(args.project_root).expanduser()
            sources["project"] = "--project-root"
        else:
            raw_project = os.environ.get(PROJECT_ENV)
            project_account_root = (
                Path(raw_project) if raw_project else EXPECTED_PROJECT_ROOT
            )
            sources["project"] = (
                PROJECT_ENV if raw_project else "expected fallback (unverified)"
            )
        project_root = _append_username(project_account_root)
        store_root = project_root / STORE_DIRNAME
    return scratch_root, project_root, store_root, sources


def _match_any(path: str, patterns: Iterable[str]) -> bool:
    pure = PurePosixPath(path)
    for pattern in patterns:
        variants = (pattern, pattern[3:]) if pattern.startswith("**/") else (pattern,)
        if any(
            pure.match(item) or fnmatch.fnmatchcase(path, item) for item in variants
        ):
            return True
    return False


def select_files(spec: dict[str, Any], scratch_root: Path) -> list[SelectedFile]:
    selected: dict[PurePosixPath, SelectedFile] = {}
    for component in spec["components"]:
        rel = _safe_relative_path(
            component["path"], "component path", allowed_roots=True
        )
        source = scratch_root.joinpath(*rel.parts)
        if source.is_symlink():
            try:
                resolved = source.resolve(strict=True)
                resolved.relative_to(scratch_root.resolve(strict=True))
            except (OSError, ValueError) as exc:
                raise ArtifactError(
                    f"component symlink escapes scratch or is broken: {rel}"
                ) from exc
            source = resolved
        if not source.exists():
            if component["required"]:
                raise ArtifactError(f"required component is missing: {rel}")
            continue
        if source.is_file():
            if "include" in component or "exclude" in component:
                raise ArtifactError(f"file component cannot use include/exclude: {rel}")
            candidates = [(source, rel)]
        elif source.is_dir():
            candidates = []
            includes = component.get("include", ["**/*"])
            excludes = [*DEFAULT_EXCLUDES, *component.get("exclude", [])]
            for candidate in sorted(source.rglob("*")):
                inner = candidate.relative_to(source).as_posix()
                if not _match_any(inner, includes) or _match_any(inner, excludes):
                    continue
                if candidate.is_symlink():
                    raise ArtifactError(
                        f"selected symlinks inside components are not allowed: {candidate}"
                    )
                if candidate.is_file():
                    candidates.append((candidate, rel / PurePosixPath(inner)))
        else:
            raise ArtifactError(
                f"component is neither a regular file nor directory: {rel}"
            )
        if component["required"] and not candidates:
            raise ArtifactError(f"required component selected no files: {rel}")
        for candidate, destination in candidates:
            if destination in selected:
                raise ArtifactError(f"duplicate destination selected: {destination}")
            selected[destination] = SelectedFile(
                candidate, destination, candidate.stat().st_size
            )
    if not selected:
        raise ArtifactError("bundle selects no files")
    return [selected[key] for key in sorted(selected, key=str)]


def _walk_dicts(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_dicts(child)


def _normalized_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        re.sub(r"[^a-z0-9]", "", str(key).lower()): value
        for key, value in record.items()
    }


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*[A-Za-z]*", cleaned)
        if match:
            cleaned = match.group(1)
        try:
            return int(float(cleaned))
        except ValueError:
            return None
    return None


def parse_jutil_quota(
    data: Any, project_root: Path, *, data_unit_bytes: int = 1
) -> Quota | None:
    candidates: list[tuple[int, Quota]] = []
    for record in _walk_dicts(data):
        normalized = _normalized_record(record)
        usage = _as_int(normalized.get("datausage"))
        hard = _as_int(normalized.get("datahardlimit"))
        if usage is None or hard is None:
            continue
        location = " ".join(
            str(normalized.get(key, ""))
            for key in ("projectdir", "filesystem", "storage")
        )
        score = 1
        if str(project_root) in location:
            score = 3
        elif "project" in location.lower():
            score = 2
        quota = Quota(
            data_usage=usage * data_unit_bytes,
            data_hard_limit=hard * data_unit_bytes,
            inode_usage=_as_int(normalized.get("inodeusage")),
            inode_hard_limit=_as_int(normalized.get("inodehardlimit")),
            raw=record,
        )
        candidates.append((score, quota))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def query_jutil_quota(project_root: Path) -> tuple[Quota | None, str | None]:
    command = [
        "jutil",
        "project",
        "dataquota",
        "-p",
        PROJECT_NAME,
        "-U",
        "KB",
        "-o",
        "json",
    ]
    try:
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=30
        )
    except FileNotFoundError:
        # JUWELS non-interactive SSH shells can omit jutil from PATH even though the
        # supported tool is initialized by the login profile.
        try:
            result = subprocess.run(
                ["bash", "-lc", "jutil project dataquota -p hai_1075 -U KB -o json"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, str(exc)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)
    if result.returncode != 0:
        return None, (
            result.stderr or result.stdout
        ).strip() or f"exit {result.returncode}"
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return None, f"jutil returned invalid JSON: {exc}"
    quota = parse_jutil_quota(data, project_root, data_unit_bytes=1024)
    if quota is None:
        return None, "jutil output had no PROJECT data-hard-limit record"
    return quota, None


def _nearest_existing(path: Path) -> Path:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def inspect_storage(args: argparse.Namespace) -> int:
    scratch_root, project_root, store_root, sources = resolve_roots(args)
    project_probe = _nearest_existing(store_root)
    scratch_probe = _nearest_existing(scratch_root)
    quota, quota_error = query_jutil_quota(project_root)
    report: dict[str, Any] = {
        "scratch_root": str(scratch_root),
        "scratch_source": sources["scratch"],
        "scratch_exists": scratch_root.is_dir(),
        "scratch_readable": os.access(scratch_probe, os.R_OK),
        "project_root": str(project_root),
        "project_source": sources["project"],
        "project_exists": project_root.is_dir(),
        "artifact_store": str(store_root),
        "destination_probe": str(project_probe),
        "destination_writable": project_probe.is_dir()
        and os.access(project_probe, os.W_OK | os.X_OK),
    }
    try:
        usage = shutil.disk_usage(project_probe)
        report["filesystem_free_bytes"] = usage.free
    except OSError as exc:
        report["filesystem_free_error"] = str(exc)
    if quota:
        report["quota"] = {
            "data_usage_bytes": quota.data_usage,
            "data_hard_limit_bytes": quota.data_hard_limit,
            "data_remaining_bytes": quota.data_remaining,
            "inode_usage": quota.inode_usage,
            "inode_hard_limit": quota.inode_hard_limit,
            "inode_remaining": quota.inode_remaining,
        }
    else:
        report["quota_error"] = quota_error
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for key, value in report.items():
            print(f"{key}: {value}")
    fallback = "unverified" in sources["project"] or "unverified" in sources["scratch"]
    healthy = (
        report["scratch_exists"]
        and report["scratch_readable"]
        and report["project_exists"]
        and report["destination_writable"]
        and not fallback
        and quota is not None
    )
    return 0 if healthy else 1


def _ensure_capacity(
    store_root: Path,
    project_root: Path,
    byte_count: int,
    file_count: int,
    *,
    require_quota: bool,
) -> None:
    probe = _nearest_existing(store_root)
    if not probe.is_dir() or not os.access(probe, os.W_OK | os.X_OK):
        raise ArtifactError(f"destination is not writable: {probe}")
    try:
        free = shutil.disk_usage(probe).free
    except OSError as exc:
        raise ArtifactError(f"cannot determine destination free space: {exc}") from exc
    if free < byte_count:
        raise ArtifactError(
            f"insufficient filesystem free space: need {byte_count} bytes, have {free}"
        )
    quota, quota_error = query_jutil_quota(project_root)
    if quota is None:
        if require_quota:
            raise ArtifactError(
                f"cannot establish authoritative project quota: {quota_error}"
            )
        return
    if quota.data_remaining < byte_count:
        raise ArtifactError(
            f"insufficient project data quota: need {byte_count} bytes, have {quota.data_remaining}"
        )
    if quota.inode_remaining is not None and quota.inode_remaining < file_count:
        raise ArtifactError(
            f"insufficient project inode quota: need {file_count}, have {quota.inode_remaining}"
        )


def _copy_file_verified(
    source: Path, destination: Path, expected_hash: str | None = None
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    source_hash = expected_hash or sha256_file(source)
    copied_hash = sha256_file(destination)
    if copied_hash != source_hash:
        raise ArtifactError(f"checksum mismatch after copy: {destination}")
    return source_hash


def _cleanup_staging(store_root: Path, bundle_id: str) -> list[Path]:
    removed: list[Path] = []
    if not store_root.is_dir():
        return removed
    prefix = f".{bundle_id}.staging-"
    for candidate in store_root.iterdir():
        if (
            candidate.name.startswith(prefix)
            and candidate.is_dir()
            and not candidate.is_symlink()
        ):
            shutil.rmtree(candidate)
            removed.append(candidate)
    return removed


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(_canonical_json_bytes(value))


def promote(args: argparse.Namespace) -> int:
    spec_path = Path(args.bundle_spec)
    spec, canonical_spec = load_spec(spec_path)
    scratch_root, project_root, store_root, sources = resolve_roots(args)
    files = select_files(spec, scratch_root)
    bundle_id = spec["bundle_id"]
    destination = store_root / bundle_id
    if destination.exists():
        raise ArtifactError(
            f"destination already exists (bundles are immutable): {destination}"
        )
    total_bytes = sum(item.size for item in files)
    file_count = len(files) + 2
    require_quota = sources["project"] != "--store-root"
    _ensure_capacity(
        store_root, project_root, total_bytes, file_count, require_quota=require_quota
    )
    print(f"bundle: {bundle_id}")
    print(f"files: {len(files)}")
    print(f"bytes: {total_bytes} ({human_bytes(total_bytes)})")
    print(f"destination: {destination}")
    if getattr(args, "verbose_files", False):
        for item in files:
            print(f"  {item.relative} ({item.size} bytes)")
    else:
        print("selection listing: omitted (use --verbose-files)")
    if args.dry_run:
        print("dry-run: no files copied")
        return 0

    store_root.mkdir(parents=True, exist_ok=True)
    removed = _cleanup_staging(store_root, bundle_id)
    for path in removed:
        print(f"removed incomplete staging directory: {path}")
    staging = store_root / f".{bundle_id}.staging-{os.getpid()}-{uuid.uuid4().hex}"
    staging.mkdir(mode=0o750)
    manifest_files: list[dict[str, Any]] = []
    try:
        for item in files:
            destination_file = staging.joinpath(*item.relative.parts)
            digest = sha256_file(item.source)
            _copy_file_verified(item.source, destination_file, digest)
            manifest_files.append(
                {
                    "path": item.relative.as_posix(),
                    "source_path": item.relative.as_posix(),
                    "size": item.size,
                    "sha256": digest,
                }
            )
        (staging / BUNDLE_SPEC_NAME).write_bytes(canonical_spec)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "bundle_id": bundle_id,
            "promoted_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "scratch_root_at_promotion": str(scratch_root),
            "bundle_spec_sha256": sha256_bytes(canonical_spec),
            "run_ids": spec["run_ids"],
            "job_ids": spec["job_ids"],
            "wandb_run_ids": spec["wandb_run_ids"],
            "config_references": spec["config_references"],
            "thesis_critical": spec["thesis_critical"],
            "file_count": len(manifest_files),
            "total_bytes": total_bytes,
            "files": manifest_files,
        }
        _write_json(staging / MANIFEST_NAME, manifest)
        verify_bundle_dir(staging, expected_bundle_id=bundle_id)
        if destination.exists():
            raise ArtifactError(f"destination appeared during promotion: {destination}")
        staging.rename(destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(f"published and verified: {destination}")
    return 0


def _load_manifest(bundle_dir: Path) -> dict[str, Any]:
    manifest_path = bundle_dir / MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text())
    except OSError as exc:
        raise ArtifactError(f"cannot read manifest {manifest_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"invalid manifest JSON {manifest_path}: {exc}") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
    ):
        raise ArtifactError(
            f"unsupported or invalid manifest schema in {manifest_path}"
        )
    if not isinstance(manifest.get("files"), list):
        raise ArtifactError(f"manifest files must be a list: {manifest_path}")
    return manifest


def verify_bundle_dir(
    bundle_dir: Path, expected_bundle_id: str | None = None
) -> dict[str, Any]:
    if not bundle_dir.is_dir():
        raise ArtifactError(f"bundle does not exist: {bundle_dir}")
    manifest = _load_manifest(bundle_dir)
    bundle_id = manifest.get("bundle_id")
    if not isinstance(bundle_id, str) or not BUNDLE_ID_RE.fullmatch(bundle_id):
        raise ArtifactError("manifest has invalid bundle_id")
    if expected_bundle_id and bundle_id != expected_bundle_id:
        raise ArtifactError(
            f"manifest bundle_id {bundle_id!r} != requested {expected_bundle_id!r}"
        )
    spec_path = bundle_dir / BUNDLE_SPEC_NAME
    try:
        spec_bytes = spec_path.read_bytes()
    except OSError as exc:
        raise ArtifactError(f"missing bundle spec copy: {spec_path}") from exc
    if sha256_bytes(spec_bytes) != manifest.get("bundle_spec_sha256"):
        raise ArtifactError("bundle-spec.json checksum does not match manifest")
    try:
        copied_spec = json.loads(spec_bytes)
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"invalid bundled spec JSON: {exc}") from exc
    validate_spec(copied_spec)
    if copied_spec["bundle_id"] != bundle_id:
        raise ArtifactError("bundled spec and manifest bundle_id differ")

    declared: set[str] = set()
    total_bytes = 0
    for index, entry in enumerate(manifest["files"]):
        if not isinstance(entry, dict):
            raise ArtifactError(f"manifest files[{index}] is not an object")
        rel = _safe_relative_path(
            entry.get("path"), f"manifest files[{index}].path", allowed_roots=True
        )
        source_rel = _safe_relative_path(
            entry.get("source_path"),
            f"manifest files[{index}].source_path",
            allowed_roots=True,
        )
        if rel != source_rel:
            raise ArtifactError(
                f"manifest path/source_path differ: {rel} != {source_rel}"
            )
        rel_text = rel.as_posix()
        if rel_text in declared:
            raise ArtifactError(f"duplicate manifest path: {rel_text}")
        declared.add(rel_text)
        expected_size = entry.get("size")
        expected_hash = entry.get("sha256")
        if not isinstance(expected_size, int) or expected_size < 0:
            raise ArtifactError(f"invalid size for {rel_text}")
        if not isinstance(expected_hash, str) or not re.fullmatch(
            r"[0-9a-f]{64}", expected_hash
        ):
            raise ArtifactError(f"invalid sha256 for {rel_text}")
        file_path = bundle_dir.joinpath(*rel.parts)
        if not file_path.is_file() or file_path.is_symlink():
            raise ArtifactError(f"manifest file missing or unsafe: {rel_text}")
        actual_size = file_path.stat().st_size
        if actual_size != expected_size:
            raise ArtifactError(
                f"size mismatch for {rel_text}: {actual_size} != {expected_size}"
            )
        if sha256_file(file_path) != expected_hash:
            raise ArtifactError(f"sha256 mismatch for {rel_text}")
        total_bytes += actual_size
    if manifest.get("file_count") != len(declared):
        raise ArtifactError("manifest file_count does not match files list")
    if manifest.get("total_bytes") != total_bytes:
        raise ArtifactError("manifest total_bytes does not match files list")
    actual = {
        path.relative_to(bundle_dir).as_posix()
        for path in bundle_dir.rglob("*")
        if path.is_file()
    }
    expected = declared | {MANIFEST_NAME, BUNDLE_SPEC_NAME}
    extras = sorted(actual - expected)
    missing = sorted(expected - actual)
    if extras or missing:
        raise ArtifactError(
            f"bundle file-set mismatch; extra={extras}, missing={missing}"
        )
    return manifest


def verify(args: argparse.Namespace) -> int:
    _, _, store_root, _ = resolve_roots(args)
    bundle_dir = store_root / args.bundle_id
    manifest = verify_bundle_dir(bundle_dir, expected_bundle_id=args.bundle_id)
    print(
        f"verified {args.bundle_id}: {manifest['file_count']} files, "
        f"{manifest['total_bytes']} bytes ({human_bytes(manifest['total_bytes'])})"
    )
    return 0


def restore(args: argparse.Namespace) -> int:
    scratch_root, _, store_root, _ = resolve_roots(args)
    bundle_dir = store_root / args.bundle_id
    manifest = verify_bundle_dir(bundle_dir, expected_bundle_id=args.bundle_id)
    missing: list[tuple[Path, Path, str]] = []
    conflicts: list[str] = []
    for entry in manifest["files"]:
        rel = _safe_relative_path(
            entry["source_path"], "manifest source_path", allowed_roots=True
        )
        source = bundle_dir.joinpath(*rel.parts)
        destination = scratch_root.joinpath(*rel.parts)
        if destination.exists():
            if not destination.is_file() or destination.is_symlink():
                conflicts.append(f"{rel}: existing path is not a regular file")
            elif (
                destination.stat().st_size != entry["size"]
                or sha256_file(destination) != entry["sha256"]
            ):
                conflicts.append(f"{rel}: existing content differs")
        else:
            missing.append((source, destination, entry["sha256"]))
    if conflicts:
        raise ArtifactError(
            "restore refused due to conflicts:\n  " + "\n  ".join(conflicts)
        )
    print(f"restore target: {scratch_root}")
    print(f"already valid: {manifest['file_count'] - len(missing)}")
    print(f"missing: {len(missing)}")
    if args.dry_run:
        for _, destination, _ in missing:
            print(f"  would restore {destination.relative_to(scratch_root)}")
        print("dry-run: no files copied")
        return 0
    for source, destination, expected_hash in missing:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.restore-{uuid.uuid4().hex}"
        )
        try:
            _copy_file_verified(source, temporary, expected_hash)
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
    print(f"restored and verified: {len(missing)} files")
    return 0


def sync_local(args: argparse.Namespace) -> int:
    _, _, store_root, _ = resolve_roots(args)
    if not BUNDLE_ID_RE.fullmatch(args.bundle_id):
        raise ArtifactError("invalid bundle id")
    local_root = Path(args.local_root).expanduser()
    destination = local_root / args.bundle_id
    if destination.exists():
        raise ArtifactError(f"local bundle destination already exists: {destination}")
    local_root.mkdir(parents=True, exist_ok=True)
    staging = local_root / f".{args.bundle_id}.staging-{uuid.uuid4().hex}"
    try:
        if args.remote:
            source = f"{args.remote}:{store_root}/{args.bundle_id}/"
            result = subprocess.run(
                ["rsync", "-a", "--protect-args", source, f"{staging}/"], check=False
            )
            if result.returncode != 0:
                raise ArtifactError(f"rsync failed with exit {result.returncode}")
        else:
            source_dir = store_root / args.bundle_id
            if not source_dir.is_dir():
                raise ArtifactError(f"project bundle does not exist: {source_dir}")
            shutil.copytree(source_dir, staging)
        verify_bundle_dir(staging, expected_bundle_id=args.bundle_id)
        if destination.exists():
            raise ArtifactError(
                f"local destination appeared during sync: {destination}"
            )
        staging.rename(destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(f"local copy synced and verified: {destination}")
    return 0


def validate_specs(args: argparse.Namespace) -> int:
    paths: list[Path] = []
    for raw in args.paths:
        path = Path(raw)
        paths.extend(sorted(path.glob("*.json")) if path.is_dir() else [path])
    if not paths:
        raise ArtifactError("no JSON bundle specifications found")
    bundle_ids: set[str] = set()
    for path in paths:
        spec, _ = load_spec(path)
        if spec["bundle_id"] in bundle_ids:
            raise ArtifactError(
                f"duplicate bundle_id across specs: {spec['bundle_id']}"
            )
        bundle_ids.add(spec["bundle_id"])
        print(f"valid: {path} ({spec['bundle_id']})")
    return 0


def _add_roots(parser: argparse.ArgumentParser, *, scratch: bool = False) -> None:
    parser.add_argument(
        "--project-root", help=f"account project root (default: ${PROJECT_ENV})"
    )
    parser.add_argument(
        "--store-root",
        help="exact bundle-store root; primarily for local verification/tests",
    )
    if scratch:
        parser.add_argument(
            "--scratch-root",
            help=f"exact per-user scratch root (default: ${SCRATCH_ENV}/{USERNAME})",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect", help="resolve storage, permissions, free space, and quota"
    )
    _add_roots(inspect_parser, scratch=True)
    inspect_parser.add_argument("--json", action="store_true")
    inspect_parser.set_defaults(func=inspect_storage)

    promote_parser = subparsers.add_parser(
        "promote", help="stage, verify, and atomically publish a bundle"
    )
    promote_parser.add_argument("bundle_spec")
    _add_roots(promote_parser, scratch=True)
    promote_parser.add_argument("--dry-run", action="store_true")
    promote_parser.add_argument("--verbose-files", action="store_true")
    promote_parser.set_defaults(func=promote)

    verify_parser = subparsers.add_parser(
        "verify", help="verify a stored bundle against its manifest"
    )
    verify_parser.add_argument("bundle_id")
    _add_roots(verify_parser)
    verify_parser.set_defaults(func=verify)

    restore_parser = subparsers.add_parser(
        "restore", help="restore only missing scratch files; reject conflicts"
    )
    restore_parser.add_argument("bundle_id")
    _add_roots(restore_parser, scratch=True)
    restore_parser.add_argument("--dry-run", action="store_true")
    restore_parser.set_defaults(func=restore)

    sync_parser = subparsers.add_parser(
        "sync-local", help="copy one immutable bundle to a workstation and verify it"
    )
    sync_parser.add_argument("bundle_id")
    sync_parser.add_argument("--local-root", required=True)
    sync_parser.add_argument(
        "--remote", help="optional rsync SSH host, e.g. juwels-cluster"
    )
    _add_roots(sync_parser)
    sync_parser.set_defaults(func=sync_local)

    specs_parser = subparsers.add_parser(
        "validate-specs", help="schema-check bundle specification files"
    )
    specs_parser.add_argument("paths", nargs="+", help="JSON files or directories")
    specs_parser.set_defaults(func=validate_specs)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ArtifactError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
