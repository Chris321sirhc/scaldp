"""Resolve hash-pinned action-box records while loading source YAML configs.

Materialized configs carry explicit coefficients and embedded record provenance. Config
validation and checkpoint reconstruction can then run without reopening this artifact.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from scaldp.actions.bounds import resolve_action_bounds
from scaldp.tasks import get_robot_spec, get_task_spec

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def action_box_config_root(
    path: str | Path | None, explicit_root: str | Path | None = None
) -> Path:
    """Select an artifact root: explicit, configured environment, owning configs tree."""
    from scaldp.resources import config_root

    if explicit_root is not None or "SCALDP_CONFIG_ROOT" in os.environ:
        return config_root(explicit_root).resolve()
    if path is not None:
        source = Path(path).resolve()
        owner = next(
            (parent for parent in source.parents if parent.name == "configs"), None
        )
        if owner is not None:
            return owner
    return config_root().resolve()


def _artifact_path(root: Path, record: str) -> Path:
    if not isinstance(record, str) or not record.startswith("configs/"):
        raise ValueError("action_bounds.record must be a configs/-rooted relative path")
    relative = Path(record.removeprefix("configs/"))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("action_bounds.record must stay inside the configs root")
    root_resolved = root.resolve()
    path = (root_resolved / relative).resolve()
    if not path.is_relative_to(root_resolved):
        raise ValueError("action_bounds.record resolves outside the configs root")
    return path


def resolve_action_box_reference(
    config: dict[str, Any], *, config_root: str | Path | None = None
) -> dict[str, Any]:
    """Materialize a pinned record in place and return the same mapping."""
    diffusion = config.get("diffusion")
    if not isinstance(diffusion, dict) or "action_bounds" not in diffusion:
        return config
    reference = diffusion["action_bounds"]
    if not isinstance(reference, dict) or not (
        "record" in reference or "sha256" in reference
    ):
        return config

    allowed = {"record", "sha256"}
    if set(reference) != allowed:
        raise ValueError(
            "action_bounds artifact reference must contain only `record` and `sha256`; "
            "do not mix it with explicit bounds or rule keys"
        )
    record_path = reference["record"]
    digest = reference["sha256"]
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ValueError(
            "action_bounds.sha256 must be 64 lowercase hexadecimal characters"
        )

    path = _artifact_path(action_box_config_root(None, config_root), record_path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"action_bounds record does not exist: {record_path}"
        ) from error
    actual_digest = hashlib.sha256(raw).hexdigest()
    if actual_digest != digest:
        raise ValueError(
            f"action_bounds record sha256 mismatch for {record_path}: "
            f"expected {digest}, got {actual_digest}"
        )
    try:
        artifact = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"action_bounds record is not valid JSON: {record_path}"
        ) from error
    if (
        not isinstance(artifact, dict)
        or type(artifact.get("schema_version")) is not int
        or artifact.get("schema_version") != 1
    ):
        raise ValueError("action_bounds record must be a schema_version 1 mapping")

    task = get_task_spec(config.get("task_id"))
    robot = get_robot_spec(task.robot)
    if artifact.get("robot") != robot.robot:
        raise ValueError(
            f"action_bounds record robot {artifact.get('robot')!r} disagrees with "
            f"task robot {robot.robot!r}"
        )
    bounds = artifact.get("action_bounds")
    if not isinstance(bounds, dict) or set(bounds) != {"b", "c", "joints"}:
        raise ValueError("action_bounds record needs exactly b, c and joints")
    joints = bounds["joints"]
    if not isinstance(joints, list) or joints != list(robot.leg_joints):
        raise ValueError(
            "action_bounds record joints do not match the task robot order"
        )
    for key in ("b", "c"):
        values = bounds[key]
        if not isinstance(values, list) or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in values
        ):
            raise ValueError(
                f"action_bounds record {key} coefficients must be finite numbers"
            )
    action_dim = int(config["contract"]["action_dim"])
    if action_dim != len(robot.leg_joints):
        raise ValueError(
            "action_bounds reference is unsupported for this action dimension"
        )
    try:
        resolve_action_bounds(bounds, action_dim)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"action_bounds record coefficients are invalid: {error}"
        ) from error
    materialized = {
        "b": [float(value) for value in bounds["b"]],
        "c": [float(value) for value in bounds["c"]],
        "joints": list(joints),
    }

    log_det = artifact.get("log_det")
    if (
        isinstance(log_det, bool)
        or not isinstance(log_det, (int, float))
        or not math.isfinite(float(log_det))
    ):
        raise ValueError("action_bounds record log_det must be finite")
    expected_log_det = math.fsum(math.log(float(value)) for value in bounds["c"])
    if not math.isclose(float(log_det), expected_log_det, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            "action_bounds record log_det disagrees with sum(log(c)): "
            f"{log_det!r} != {expected_log_det!r}"
        )

    diffusion["action_bounds"] = materialized
    config["action_bounds_source"] = {
        "record": record_path,
        "sha256": digest,
        "provenance": {
            key: copy.deepcopy(value)
            for key, value in artifact.items()
            if key != "action_bounds"
        },
    }
    return config


__all__ = ["action_box_config_root", "resolve_action_box_reference"]
