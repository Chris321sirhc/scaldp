"""Scope: Teacher manifest normalization, family ordering and artifact hash verification.
Inherits: Uses stdlib file/JSON/hash operations; no policy construction.
Non-goals: No trainer orchestration, environment/reward identity definitions or logging lifecycle.
Shapes: Mapping records and ordered family tuples.
Dtype/device: Tensor math retains input dtype/device; loaders honor their requested device.
RNG: No random draws.
Gradients: Teacher targets and validity gates stay stopped; score/student loss remains differentiable.
State identity: File relocation adds no registered modules, buffers or parameter nesting.
Configuration: Existing validated options and refusal behavior remain; no RS-F1 support.

One normalized view over the teacher manifests.

Two manifests describe PPO specialist checkpoints and they do not share a schema:

- ``configs/karam_specialists/artifacts.json`` -- the CURRENT set. Keys specialists under
  ``specialists``, names the family ``random_rough``, nests the hash under
  ``checkpoint.sha256`` and records ``task_id_as_trained``.
- ``configs/trudi/artifacts.json`` -- RETIRED 2026-08-18 (D27). Keys them under
  ``teachers``, names the family ``rough``, carries ``path``/``sha256`` flat and
  ``task_id``.

Every consumer wants the same four things -- family, task id, checkpoint path, hash -- so
they are normalized here once instead of eight times. See
``docs/current/task-mode-axis.md`` for which teacher set belongs to which observation mode.

"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
from scaldp.tasks import (
    CANONICAL_FAMILIES,
    FAMILY_ALIASES as _FAMILY_ALIASES,
    canonical_family,
    ordered_families,
)

# `sha256` is duplicated from `trudi.config` rather than imported: that module pulls in
# yaml at import time, and this one is imported by host-side alias/provenance tooling that
# must stay free of third-party dependencies (see scripts/ppo_router_demo.py's docstring).


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# The live teacher source. Repointed 2026-08-18 (D27): `configs/trudi/artifacts.json` is
# retired and is only reachable via `allow_retired=True`. The G1 robot row
# (`trudi.tasks.ROBOT_SPECS`) carries this same path as its `teacher_manifest`;
# a test pins the two equal.
DEFAULT_TEACHER_MANIFEST = "configs/karam_specialists/artifacts.json"
RETIRED_TEACHER_MANIFEST = "configs/trudi/artifacts.json"
# The Go2 teacher source (H-E29): the H-E24 recipe A expert, one row per robot
# recipe. `trudi.tasks.ROBOT_SPECS["go2"]` carries this same path as its
# `teacher_manifest`; a test pins the two equal, as for G1.
GO2_TEACHER_MANIFEST = "configs/go2_teachers/artifacts.json"


class ManifestError(RuntimeError):
    """Raised when a manifest cannot be read, or is retired and not explicitly allowed."""


@dataclass(frozen=True)
class TeacherRecord:
    """One specialist checkpoint, in the shape every consumer actually wants."""

    family: str
    task_id: str
    relative_path: str
    sha256: str
    artifact_root: str
    normalizer_epsilon: float = 1e-8

    @property
    def container_checkpoint(self) -> str:
        """Repo-relative path, which is also the in-container path."""
        return f"{self.artifact_root}/{self.relative_path}"

    def resolve(self, repo_root: str | Path) -> Path:
        return Path(repo_root) / self.container_checkpoint


def teacher_manifest_for(
    robot: str, robot_specs: Mapping[str, Any] | None = None
) -> str:
    """The default teacher manifest for a robot (H-E27 Phase C).

    G1 returns :data:`DEFAULT_TEACHER_MANIFEST`. A robot whose teacher is passed
    explicitly -- Ant-Flat today -- carries ``None`` on its
    ``trudi.tasks.RobotSpec.teacher_manifest`` and raises here.
    ``robot_specs`` is a test-local copy of the robot table, as in
    ``trudi.tasks.get_robot_spec``.
    """
    from scaldp.tasks import get_robot_spec

    manifest = get_robot_spec(robot, robot_specs).teacher_manifest
    if manifest is None:
        raise ManifestError(
            f"robot {robot!r} has no default teacher manifest; its teacher is passed explicitly"
        )
    return str(manifest)


def load_teacher_records_for_robot(
    robot: str,
    repo_root: str | Path = ".",
    *,
    robot_specs: Mapping[str, Any] | None = None,
    allow_retired: bool = False,
    require_all_families: bool | None = None,
) -> dict[str, TeacherRecord]:
    """The robot's default teacher manifest, normalized to records (H-E29).

    :func:`teacher_manifest_for` names the manifest; this loads it from
    ``repo_root``. The completeness rule is the manifest's, not the robot's:
    the canonical G1 manifest is the four-family set and stays required
    complete, while a robot's own manifest (Go2's, keyed by its recipe rows) is
    required only to parse. ``require_all_families`` overrides the rule.
    """
    manifest = teacher_manifest_for(robot, robot_specs)
    if require_all_families is None:
        require_all_families = manifest == DEFAULT_TEACHER_MANIFEST
    return load_teacher_records(
        Path(repo_root) / manifest,
        allow_retired=allow_retired,
        require_all_families=require_all_families,
    )


def load_manifest(
    manifest_path: str | Path,
    *,
    allow_retired: bool = False,
) -> dict[str, Any]:
    """Read a manifest, refusing a retired one unless explicitly allowed.

    Fail-closed on purpose: a retired manifest still parses and still hash-verifies, so
    nothing else would notice that its checkpoints are the superseded set.
    """
    path = Path(manifest_path)
    try:
        with path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
    except FileNotFoundError as error:
        raise ManifestError(f"no manifest at {path}") from error
    except json.JSONDecodeError as error:
        raise ManifestError(f"manifest at {path} is not valid JSON: {error}") from error

    status = manifest.get("status") or {}
    if status.get("state") == "retired" and not allow_retired:
        superseded_by = status.get("superseded_by", "(unrecorded)")
        raise ManifestError(
            f"{path} is retired (on {status.get('retired_on', 'an unrecorded date')}); "
            f"use {superseded_by} instead, or pass allow_retired=True to read it "
            "deliberately as a historical record"
        )
    return manifest


def teacher_records(manifest: Mapping[str, Any]) -> dict[str, TeacherRecord]:
    """Normalize either manifest schema into family -> TeacherRecord."""
    if (manifest.get("status") or {}).get("state") == "pending_selection":
        raise ManifestError("teacher selection pending: Chris must ratify seeds and the bundle")
    artifact_root = str(manifest["artifact_root"])
    normalizer_epsilon = float((manifest.get("loading") or {}).get("normalizer_epsilon", 1e-8))

    if "specialists" in manifest:
        entries = manifest["specialists"]
        records = {}
        for key, entry in entries.items():
            family = canonical_family(str(entry.get("terrain_family", key)))
            records[family] = TeacherRecord(
                family=family,
                task_id=str(entry["task_id_as_trained"]),
                relative_path=str(entry["checkpoint"]["path"]),
                sha256=str(entry["checkpoint"]["sha256"]),
                artifact_root=artifact_root,
                normalizer_epsilon=normalizer_epsilon,
            )
        return records

    if "teachers" in manifest:
        records = {}
        for key, entry in manifest["teachers"].items():
            family = canonical_family(str(key))
            records[family] = TeacherRecord(
                family=family,
                task_id=str(entry["task_id"]),
                relative_path=str(entry["path"]),
                sha256=str(entry["sha256"]),
                artifact_root=artifact_root,
                normalizer_epsilon=normalizer_epsilon,
            )
        return records

    raise ManifestError("manifest has neither a `specialists` nor a `teachers` section")


def load_teacher_records(
    manifest_path: str | Path,
    *,
    allow_retired: bool = False,
    require_all_families: bool = True,
) -> dict[str, TeacherRecord]:
    records = teacher_records(load_manifest(manifest_path, allow_retired=allow_retired))
    if require_all_families:
        missing = set(CANONICAL_FAMILIES) - set(records)
        if missing:
            raise ManifestError(
                f"{manifest_path} is missing specialists for {sorted(missing)}"
            )
    return records


def student_family_records(
    records: Mapping[str, TeacherRecord],
) -> dict[str, TeacherRecord]:
    """Key teacher records by the student's terrain family (S-T-GO2-STUDENT-AM).

    The action-matching student's ``families`` axis names terrain families
    (``stairs``), and a record's family is ``TaskSpec.family`` of the task it was
    trained on. For the G1 set that is the manifest's own keys after
    :func:`canonical_family` (``Unitree-G1-RandomRough`` is ``rough``), so G1
    resolves unchanged. The Go2 manifest keys its row by the evaluator's terrain
    key, ``go2_stairs_g1cmd``; through here the same record answers to ``stairs``.
    The manifest and the evaluator keep their key. Two records that land on one
    family raise instead of one silently shadowing the other.
    """
    from dataclasses import replace

    from scaldp.tasks import get_task_spec

    keyed: dict[str, TeacherRecord] = {}
    for key, record in records.items():
        family = get_task_spec(record.task_id).family
        if family in keyed:
            raise ManifestError(
                f"teacher records {keyed[family].task_id!r} and {record.task_id!r} "
                f"(key {key!r}) both train on terrain family {family!r}"
            )
        keyed[family] = replace(record, family=family)
    return keyed


def load_family_set(
    manifest_path: str | Path,
    *,
    allow_retired: bool = False,
    require_all_families: bool = True,
) -> tuple[str, ...]:
    """The manifest's terrain families, in label order (see :func:`ordered_families`)."""
    records = load_teacher_records(
        manifest_path,
        allow_retired=allow_retired,
        require_all_families=require_all_families,
    )
    return ordered_families(records)


def verify_record(record: TeacherRecord, repo_root: str | Path) -> Path:
    """Confirm the checkpoint exists and matches its recorded hash."""
    path = record.resolve(repo_root)
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    if actual != record.sha256:
        raise ManifestError(
            f"SHA-256 mismatch for {path}: {actual} (expected {record.sha256})"
        )
    return path


__all__ = [
    "dataclass",
    "Path",
    "Any",
    "Iterable",
    "Mapping",
    "sha256",
    "CANONICAL_FAMILIES",
    "_FAMILY_ALIASES",
    "DEFAULT_TEACHER_MANIFEST",
    "RETIRED_TEACHER_MANIFEST",
    "GO2_TEACHER_MANIFEST",
    "ManifestError",
    "TeacherRecord",
    "canonical_family",
    "teacher_manifest_for",
    "load_teacher_records_for_robot",
    "load_manifest",
    "teacher_records",
    "ordered_families",
    "load_teacher_records",
    "student_family_records",
    "load_family_set",
    "verify_record",
]
