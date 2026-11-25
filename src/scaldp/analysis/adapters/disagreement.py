"""Offline reader for versioned expert-disagreement raw panels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..errors import AnalysisError
from ..hashing import file_identity
from ..metrics import AdapterResult
from ..selector import RunRecord, SourceRef

SCHEMA = "expert-disagreement/v2"
METRIC_VERSION = "pairwise-box-rms/v1"
PAIR_COUNT = 6
JOINT_COUNT = 12


def _fail(message: str) -> AnalysisError:
    return AnalysisError(f"disagreement panel: {message}")


def _manifest_path(path: str | Path) -> Path:
    result = Path(path)
    if result.is_dir():
        result = result / "manifest.json"
    if not result.is_file():
        raise _fail(f"manifest not found: {result}")
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _fail(f"cannot read manifest {path}: {error}") from error
    if not isinstance(payload, dict):
        raise _fail("manifest must be a JSON object")
    return payload


def _require_text(manifest: dict[str, Any], key: str) -> str:
    value = manifest.get(key)
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"manifest field {key!r} must be a non-empty string")
    return value


def _fingerprint(manifest: dict[str, Any], name: str) -> str | None:
    value = manifest.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise _fail(f"manifest field {name!r} must be a non-empty string")
    return value


def _facts_fingerprint(value: Any) -> str:
    try:
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise _fail(f"fingerprint facts are not canonical JSON: {error}") from error
    return hashlib.sha256(payload).hexdigest()


def _verified_facts_fingerprint(
    manifest: dict[str, Any], field: str, facts: Any
) -> str:
    actual = _facts_fingerprint(facts)
    declared = _fingerprint(manifest, field)
    if declared is not None and declared != actual:
        raise _fail(f"{field} does not match its manifest facts")
    return actual


def _load_npz(chunk_path: Path) -> dict[str, Any]:
    import numpy as np

    try:
        with np.load(chunk_path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    except (OSError, ValueError, EOFError) as error:
        raise _fail(f"cannot read chunk {chunk_path}: {error}") from error


def read_panel(
    path: str | Path,
    *,
    expected_panel_id: str | None = None,
    expected_panel_fingerprint: str | None = None,
    expected_source_fingerprint: str | None = None,
    expected_condition_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Read and recompute a v2 panel from its hashed NPZ chunks.

    The returned ``table`` is a list of family rows. Missing families are
    omitted; no zero or imputed mean is produced for them.
    """
    import numpy as np

    manifest_path = _manifest_path(path)
    manifest = _read_json(manifest_path)
    if manifest.get("schema") != SCHEMA:
        raise _fail(
            f"unsupported schema {manifest.get('schema')!r}; expected {SCHEMA!r}"
        )
    if manifest.get("metric_version") != METRIC_VERSION:
        raise _fail(
            f"unsupported metric_version {manifest.get('metric_version')!r}; expected {METRIC_VERSION!r}"
        )
    panel_id = _require_text(manifest, "panel_id")
    panel_kind = manifest.get("panel_kind")
    if panel_kind not in ("headline", "student"):
        raise _fail("panel_kind must be 'headline' or 'student'")
    if manifest.get("state") != "complete":
        raise _fail("panel state must be 'complete'")
    for field in ("sources", "condition", "suite", "controller"):
        if field not in manifest:
            raise _fail(f"manifest is missing required field {field!r}")
    suite_hash = _fingerprint(manifest, "suite_hash") or _facts_fingerprint(
        manifest["suite"]
    )
    source_fingerprint = _verified_facts_fingerprint(
        manifest, "source_fingerprint", manifest["sources"]
    )
    condition_fingerprint = _verified_facts_fingerprint(
        manifest, "condition_fingerprint", manifest["condition"]
    )
    panel_fingerprint = _require_text(manifest, "panel_fingerprint")
    fingerprint_payload = {
        k: v for k, v in manifest.items() if k not in ("summary", "panel_fingerprint")
    }
    if _facts_fingerprint(fingerprint_payload) != panel_fingerprint:
        raise _fail("panel_fingerprint does not match manifest facts")
    if expected_panel_id is not None and panel_id != expected_panel_id:
        raise _fail("panel_id does not match expected_panel_id")
    if (
        expected_panel_fingerprint is not None
        and panel_fingerprint != expected_panel_fingerprint
    ):
        raise _fail("panel_fingerprint does not match expected_panel_fingerprint")
    if (
        expected_source_fingerprint is not None
        and source_fingerprint != expected_source_fingerprint
    ):
        raise _fail("source_fingerprint does not match expected_source_fingerprint")
    if (
        expected_condition_fingerprint is not None
        and condition_fingerprint != expected_condition_fingerprint
    ):
        raise _fail(
            "condition_fingerprint does not match expected_condition_fingerprint"
        )

    families = manifest.get("families")
    if (
        not isinstance(families, list)
        or len(families) < 2
        or any(not isinstance(item, str) or not item for item in families)
        or len(set(families)) != len(families)
    ):
        raise _fail("families must be a unique ordered list of at least two names")
    for field in ("joint_order",):
        if field not in manifest:
            raise _fail(f"manifest is missing required field {field!r}")
    for field in ("sources", "condition", "suite"):
        if not isinstance(manifest[field], (dict, list)):
            raise _fail(f"{field} must be an object or list")
    try:
        center = np.asarray(manifest.get("action_center"), dtype=np.float64)
        half_range = np.asarray(manifest.get("action_half_range"), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise _fail(f"action bounds must be numeric arrays: {error}") from error
    delta = manifest.get("projection_delta")
    if center.shape != (JOINT_COUNT,) or half_range.shape != (JOINT_COUNT,):
        raise _fail("action_center and action_half_range must each have shape [12]")
    if (
        not np.isfinite(center).all()
        or not np.isfinite(half_range).all()
        or (half_range <= 0).any()
    ):
        raise _fail("action bounds must be finite and half ranges positive")
    if (
        isinstance(delta, bool)
        or not isinstance(delta, (int, float))
        or not np.isfinite(delta)
        or not 0 < delta < 1
    ):
        raise _fail("projection_delta must be finite and in (0, 1)")
    joint_order = manifest["joint_order"]
    if (
        not isinstance(joint_order, list)
        or len(joint_order) != JOINT_COUNT
        or any(not isinstance(item, str) or not item for item in joint_order)
        or len(set(joint_order)) != JOINT_COUNT
    ):
        raise _fail("joint_order must contain 12 unique entries")
    if panel_kind == "student":
        if not _require_text(manifest, "cell_id"):
            raise _fail("student panel requires cell_id")
        if isinstance(manifest.get("seed"), bool) or not isinstance(
            manifest.get("seed"), int
        ):
            raise _fail("student panel requires integer seed")
        controller = manifest["controller"]
        if not isinstance(controller, dict) or not controller:
            raise _fail("student panel requires controller checkpoint and hash")
    elif manifest.get("cell_id") is not None or manifest.get("seed") is not None:
        raise _fail("headline panel cannot carry student cell_id or seed")

    observation_dim = manifest.get("observation_dim", 234)
    if type(observation_dim) is not int or observation_dim not in (234, 388):
        raise _fail("unsupported scan observation width")
    chunks = manifest.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise _fail("chunks must be a non-empty list")
    pair_indices = [
        (left, right)
        for left in range(len(families))
        for right in range(left + 1, len(families))
    ]
    if len(pair_indices) != PAIR_COUNT:
        raise _fail("v2 metric requires exactly four ordered families")
    per_family: dict[int, list[float]] = {idx: [] for idx in range(len(families))}
    seen_state_ids: set[int] = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise _fail("each chunk record must be an object")
        relative = chunk.get("path")
        digest = chunk.get("sha256")
        states = chunk.get("states")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
        ):
            raise _fail("chunk path must be a non-empty relative path")
        if not isinstance(digest, str) or len(digest) != 64:
            raise _fail(f"chunk {relative!r} has invalid sha256")
        if isinstance(states, bool) or not isinstance(states, int) or states < 0:
            raise _fail(f"chunk {relative!r} states must be a non-negative integer")
        chunk_path = (manifest_path.parent / relative).resolve(strict=False)
        if manifest_path.parent.resolve() not in chunk_path.parents:
            raise _fail(f"chunk path escapes panel directory: {relative!r}")
        try:
            raw = chunk_path.read_bytes()
        except OSError as error:
            raise _fail(f"cannot read chunk {chunk_path}: {error}") from error
        if hashlib.sha256(raw).hexdigest() != digest:
            raise _fail(f"sha256 mismatch for chunk {relative!r}")
        arrays = _load_npz(chunk_path)
        needed = {
            "observations",
            "expert_actions",
            "state_id",
            "episode_id",
            "episode_step",
            "env_id",
            "family_index",
            "row",
            "column",
            "valid",
        }
        missing = needed - arrays.keys()
        if missing:
            raise _fail(
                f"chunk {relative!r} missing arrays: {', '.join(sorted(missing))}"
            )
        actions = arrays["expert_actions"]
        if actions.shape != (states, 4, JOINT_COUNT) or not np.issubdtype(
            actions.dtype, np.number
        ):
            raise _fail(
                f"chunk {relative!r} expert_actions must have shape [states, 4, 12]"
            )
        if not np.isfinite(actions).all():
            raise _fail(f"chunk {relative!r} contains non-finite raw actions")
        for key in ("state_id", "family_index", "valid"):
            if arrays[key].shape != (states,):
                raise _fail(f"chunk {relative!r} {key} must have shape [states]")
        state_ids = arrays["state_id"]
        family_ids = arrays["family_index"]
        valid = arrays["valid"]
        if not np.issubdtype(state_ids.dtype, np.integer) or not np.issubdtype(
            family_ids.dtype, np.integer
        ):
            raise _fail(
                f"chunk {relative!r} state_id and family_index must be integers"
            )
        if valid.dtype != np.bool_:
            raise _fail(f"chunk {relative!r} valid must be boolean")
        observations = arrays["observations"]
        if observations.shape != (states, observation_dim) or not np.issubdtype(
            observations.dtype, np.number
        ):
            raise _fail(
                f"chunk {relative!r} observations must be a numeric [states, {observation_dim}] array"
            )
        if not np.isfinite(observations).all():
            raise _fail(f"chunk {relative!r} observations contain non-finite values")
        for key in ("episode_id", "episode_step", "env_id", "row", "column"):
            if arrays[key].shape != (states,) or not np.issubdtype(
                arrays[key].dtype, np.integer
            ):
                raise _fail(
                    f"chunk {relative!r} {key} must be an integer [states] array"
                )
        if "student_actions" in arrays:
            if panel_kind == "headline":
                raise _fail(
                    f"chunk {relative!r} must not contain student_actions for a headline panel"
                )
            student_actions = arrays["student_actions"]
            if (
                student_actions.shape != (states, JOINT_COUNT)
                or not np.issubdtype(student_actions.dtype, np.number)
                or not np.isfinite(student_actions).all()
            ):
                raise _fail(
                    f"chunk {relative!r} student_actions must be finite with shape [states, 12]"
                )
        elif panel_kind == "student":
            raise _fail(
                f"chunk {relative!r} is missing student_actions for a student panel"
            )
        for key in ("state_id", "episode_id", "episode_step", "env_id"):
            if (arrays[key] < 0).any():
                raise _fail(f"chunk {relative!r} {key} values must be non-negative")
        if len(set(map(int, state_ids))) != states or seen_state_ids.intersection(
            map(int, state_ids)
        ):
            raise _fail("state_id values must be unique across the panel")
        seen_state_ids.update(map(int, state_ids))
        if ((family_ids < 0) | (family_ids >= len(families))).any():
            raise _fail(f"chunk {relative!r} family_index is out of range")
        projected = np.clip(
            (actions - center) / half_range, -1 + float(delta), 1 - float(delta)
        )
        distances = np.stack(
            [
                np.sqrt(
                    np.mean((projected[:, left] - projected[:, right]) ** 2, axis=1)
                )
                for left, right in pair_indices
            ],
            axis=1,
        )
        state_distances = distances.mean(axis=1)
        for idx in range(len(families)):
            mask = valid & (family_ids == idx)
            per_family[idx].extend(state_distances[mask].astype(float).tolist())
    if seen_state_ids != set(range(len(seen_state_ids))):
        raise _fail("state_id values must be sequential from zero across the panel")
    table = [
        {
            "family": families[idx],
            "states": len(values),
            "mean_pairwise_box_rms": float(np.mean(values)),
        }
        for idx, values in per_family.items()
        if values
    ]
    return {
        "panel_id": panel_id,
        "panel_kind": panel_kind,
        "panel_fingerprint": panel_fingerprint,
        "suite_hash": suite_hash,
        "source_fingerprint": source_fingerprint,
        "condition_fingerprint": condition_fingerprint,
        "cell_id": manifest.get("cell_id"),
        "seed": manifest.get("seed"),
        "table": table,
    }


def read_disagreement_source(source: SourceRef, run: RunRecord) -> AdapterResult:
    """Expose a panel as a typed asset with file identities and recomputed rows."""
    path = source.resolved_path
    if path is None:
        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")
    if source.schema != SCHEMA:
        raise AnalysisError(
            f"source {source.source_id!r}: schema {source.schema!r} does not match {SCHEMA!r}"
        )
    panel = read_panel(path)
    manifest_path = _manifest_path(path)
    manifest = _read_json(manifest_path)
    result = AdapterResult(source_id=source.source_id)
    result.inputs = [file_identity(manifest_path, declared_path=source.declared_path)]
    for chunk in manifest["chunks"]:
        chunk_path = manifest_path.parent / chunk["path"]
        result.inputs.append(
            file_identity(
                chunk_path, declared_path=f"{source.declared_path}/{chunk['path']}"
            )
        )
    result.producer = {
        "name": "expert_disagreement",
        "schema": SCHEMA,
        "metric_version": METRIC_VERSION,
    }
    result.raw_row_refs = [{"path": source.declared_path, "line": None}]
    result.typed_assets["panel"] = panel
    return result
