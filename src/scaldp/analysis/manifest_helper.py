"""Manifest helper: run folders in, one analysis-runs/v1 manifest out.

The helper reads only what the folder shows (resolved config, evaluation
JSONs, local metric logs) and fills the rest with visible placeholders
(prefix `<FILL:`). It never guesses, never writes per-run sidecars, and
never writes inside a run directory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .errors import RequestError, UnsafePathError
from .registry import ENVIRONMENT_PROFILES, POLICY_PROFILES
from . import RUNS_MANIFEST_SCHEMA, RUN_RECORD_SCHEMA, __version__

TASK_ID_LINE = re.compile(r"^\s*task_id\s*:\s*(?P<value>.*?)\s*(?:#.*)?$")
ALGORITHM_LINE = re.compile(r"^\s*algorithm_profile\s*:\s*(?P<value>.*?)\s*(?:#.*)?$")
DIM_LINE = re.compile(
    r"^\s*(?P<key>actor_observation_dim|critic_observation_dim|action_dim)\s*:\s*(?P<value>\d+)\s*(?:#.*)?$"
)
SCHEMA_LINE = re.compile(
    r"^\s*(?P<key>observation_schema_version|teacher_observation_dim)\s*:\s*(?P<value>\d+)\s*(?:#.*)?$"
)
CAMERA_SHAPE_LINE = re.compile(
    r"^\s*camera_shape\s*:\s*\[(?P<value>[0-9,\s]+)\]\s*(?:#.*)?$"
)
TRANSITIONS_STEM = re.compile(r"(?P<transitions>\d+)$")
TRAINER_LOG_SUFFIXES = (".out", ".jsonl")

# contract dims -> environment profile; anything else stays a placeholder. Derived
# from ENVIRONMENT_PROFILES so the two cannot drift (tests/trudi/test_task_registry.py).
_PROFILE_BY_DIMS = {
    (profile.actor_obs_dim, profile.critic_obs_dim, profile.action_dim): profile_id
    for profile_id, profile in ENVIRONMENT_PROFILES.items()
    if profile_id not in ("go2_depth_velocity", "go2_depth_velocity_v2")
}


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _parse_resolved_config(run_dir: Path) -> dict[str, Any]:
    """Top-level scalars of resolved_config.yaml (plus the contract dims).
    Prefers PyYAML, imported lazily; falls back to a line scan of exactly the
    fields this helper needs."""
    path = run_dir / "resolved_config.yaml"
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml  # lazy: the helper stays importable without PyYAML

        payload = yaml.safe_load(text)
        if isinstance(payload, dict):
            scalars = {
                key: value
                for key, value in payload.items()
                if isinstance(key, str) and isinstance(value, (str, int, float, bool))
            }
            contract = payload.get("contract")
            if isinstance(contract, dict):
                for key, value in contract.items():
                    if isinstance(value, (int, float)):
                        scalars[str(key)] = value
                    elif key == "camera_shape" and isinstance(value, list):
                        scalars["camera_shape"] = value
            return scalars
    except ImportError:
        pass
    except Exception:  # malformed YAML: fall through to the line scan
        pass
    scalars: dict[str, Any] = {}
    section: str | None = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indented = line[0] in " \t"
        body = line.strip()
        task_match = TASK_ID_LINE.match(line) if not indented else None
        if task_match is not None:
            scalars["task_id"] = task_match.group("value").strip("'\"")
            section = "task_id"
            continue
        algorithm_match = ALGORITHM_LINE.match(line) if not indented else None
        if algorithm_match is not None:
            scalars["algorithm_profile"] = algorithm_match.group("value").strip("'\"")
            section = "algorithm_profile"
            continue
        if not indented:
            top = re.match(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$", body)
            section = top.group(1) if top else None
            continue
        dim_match = DIM_LINE.match(line)
        if dim_match is not None and section == "contract":
            scalars[dim_match.group("key")] = int(dim_match.group("value"))
            continue
        schema_match = SCHEMA_LINE.match(line)
        if schema_match is not None and section == "contract":
            scalars[schema_match.group("key")] = int(schema_match.group("value"))
            continue
        shape_match = CAMERA_SHAPE_LINE.match(line)
        if shape_match is not None and section == "contract":
            scalars["camera_shape"] = [
                int(value.strip()) for value in shape_match.group("value").split(",")
            ]
    return scalars


def _env_profile_from_config(config: dict[str, Any]) -> str | None:
    """Known profile for the observed contract dims, else None (never guessed)."""
    if config.get("task_id") in ("Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"):
        schema = config.get("observation_schema_version")
        if schema == 1:
            required = {
                "actor_observation_dim": 47,
                "critic_observation_dim": 261,
                "action_dim": 12,
                "teacher_observation_dim": 234,
            }
            profile = "go2_depth_velocity"
        elif schema == 2:
            # CW-46-03: the schema-2 depth contract; the historical v1 view
            # stays for reader-side identity of old records.
            required = {
                "actor_observation_dim": 47,
                "critic_observation_dim": 1222,
                "action_dim": 12,
            }
            # The profile is the student's contract. The teacher input differs by
            # cell: 5093 packed camera transport (zero-KD), 388 forward-scan
            # experts (fwdscan_actor, final KD/AM), 234 scan experts (scan_actor).
            if config.get("teacher_observation_dim") not in (5093, 388, 234):
                return None
            profile = "go2_depth_velocity_v2"
        else:
            return None
        if any(
            type(config.get(key)) is not int or config[key] != value
            for key, value in required.items()
        ):
            return None
        shape = config.get("camera_shape")
        if not isinstance(shape, list) or any(
            type(value) is not int for value in shape
        ):
            return None
        return profile if shape == [1, 58, 87] else None
    try:
        dims = (
            int(config["actor_observation_dim"]),
            int(config["critic_observation_dim"]),
            int(config["action_dim"]),
        )
    except (KeyError, TypeError, ValueError):
        return None
    return _PROFILE_BY_DIMS.get(dims)


def _task_id_from_config(config: dict[str, Any]) -> str | None:
    value = config.get("task_id")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _read_json_if_possible(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _prefix_condition(payload: dict[str, Any]) -> str | None:
    prefixes = {
        key.split("/", 1)[0] for key in payload if isinstance(key, str) and "/" in key
    }
    if len(prefixes) != 1:
        return None
    prefix = next(iter(prefixes))
    return prefix if f"{prefix}/transitions" in payload else None


def _payload_transitions(payload: dict[str, Any], path: Path) -> int | None:
    prefix = _prefix_condition(payload)
    candidates = [payload.get("transitions")]
    if prefix:
        candidates.append(payload.get(f"{prefix}/transitions"))
    for value in candidates:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    stem_match = TRANSITIONS_STEM.search(path.stem)
    return int(stem_match.group("transitions")) if stem_match else None


def _eval_sources(run_dir: Path) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("evaluation_*.json")):
        payload = _read_json_if_possible(path)
        if payload is None:
            continue  # unreadable: the helper records nothing rather than guessing
        prefix = _prefix_condition(payload)
        condition = prefix if prefix else None
        if prefix:
            schema = "prefixed_trudi_runner"
        elif "stratified_v2" in payload or _has_stratified_rows(payload):
            schema = "stratified_v2"
        else:
            schema = "native_trudi_runner"
        transitions = _payload_transitions(payload, path)
        label = condition or "flat"
        sources.append(
            {
                "id": f"eval-{label}-{transitions if transitions is not None else 'unknown'}",
                "kind": "eval_json",
                "path": path.relative_to(run_dir).as_posix(),
                "condition": condition,
                "schema": schema,
                "axis_mapping": {"x": "transitions"},
            }
        )
    for path in sorted(run_dir.glob("stairs_slice_*.json")):
        # AZ WP-Q1: the slice is its own source under its own condition name.
        # The record is flat (no condition prefixes), but it declares its
        # protocol through condition_identity, and the adapter honours the
        # declared "slice" condition on native records.
        payload = _read_json_if_possible(path)
        if payload is None:
            continue
        transitions = _payload_transitions(payload, path)
        sources.append(
            {
                "id": f"slice-{transitions if transitions is not None else 'unknown'}",
                "kind": "eval_json",
                "path": path.relative_to(run_dir).as_posix(),
                "condition": "slice",
                "schema": "native_trudi_runner",
                "axis_mapping": {"x": "transitions"},
            }
        )
    for path in sorted(run_dir.glob("monitor_current_*.json")):
        payload = _read_json_if_possible(path)
        if payload is None:
            continue
        transitions = _payload_transitions(payload, path)
        sources.append(
            {
                "id": f"monitor-{transitions if transitions is not None else 'unknown'}",
                "kind": "eval_json",
                "path": path.relative_to(run_dir).as_posix(),
                "condition": None,
                "schema": "trudi_monitor_current",
                "axis_mapping": {"x": "transitions"},
            }
        )
    return sources


def _has_stratified_rows(payload: dict[str, Any]) -> bool:
    for value in payload.values():
        if (
            isinstance(value, list)
            and value
            and isinstance(value[0], dict)
            and ("terrain_family" in value[0] or "terrain_row" in value[0])
        ):
            return True
    return False


def _has_transitions_jsonl(path: Path) -> bool:
    """True when any line parses as a JSON object carrying a 'transitions'
    key. Trainer logs start with preflight banner text, so the scan runs the
    whole file and stops at the first hit; unparsable lines are ignored, not
    fatal."""
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped.startswith("{"):
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and "transitions" in row:
                    return True
    except OSError:
        return False
    return False


def _trainer_sources(run_dir: Path) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for pattern in TRAINER_LOG_SUFFIXES:
        for path in sorted(run_dir.glob(f"*{pattern}")):
            if not path.is_file() or path.is_symlink():
                continue
            if not _has_transitions_jsonl(path):
                continue
            sources.append(
                {
                    "id": f"trainer-{path.stem}",
                    "kind": "trainer_log",
                    "path": path.relative_to(run_dir).as_posix(),
                    "condition": None,
                    "schema": "jsonl",
                    "axis_mapping": {"x": "transitions"},
                }
            )
    return sources


def _record_for(run_dir: Path, resolved: Path) -> dict[str, Any]:
    config = _parse_resolved_config(resolved)
    env_profile = (
        _env_profile_from_config(config)
        or "<FILL: environment profile (g1_velocity|ant_flat)>"
    )
    algorithm = config.get("algorithm_profile")
    policy_profile = (
        algorithm
        if isinstance(algorithm, str) and algorithm in POLICY_PROFILES
        else "<FILL: policy profile>"
    )
    task_id = _task_id_from_config(config) or "<FILL: task_id>"
    sources = _eval_sources(resolved) + _trainer_sources(resolved)
    sources.sort(key=lambda source: (source["kind"], source["id"]))
    return {
        "schema_version": RUN_RECORD_SCHEMA,
        "id": run_dir.name,
        "run_dir": str(run_dir),
        "label": "<FILL: label>",
        "state": "<FILL: state (live|terminal)>",
        "env_profile": env_profile,
        "policy_profile": policy_profile,
        "task_id": task_id,
        "sources": sources,
    }


def build_manifest(run_dirs: list[Path], manifest_path: Path) -> dict[str, Any]:
    """Build the manifest record for explicit run folders.

    Per run it fills:
    - id: the run directory name (caller may edit),
    - run_dir: the supplied directory (as given),
    - env_profile / policy_profile / task_id: read from resolved_config.yaml
      when present (task_id, algorithm_profile, contract dims); else
      placeholders,
    - state: placeholder,
    - label: placeholder,
    - sources: eval_json entries for every evaluation_*.json condition group
      found (schema detected from the record shape; one source per observed
      condition, path of the first file of that condition) and trainer_log
      entries for recognized local metric logs (*.out JSONL with a
      transitions key, *.jsonl, *.csv) inside the folder.

    Everything it cannot read stays a visible placeholder. The output path
    must lie outside every run directory. Refuses a run directory that does
    not exist and an output path inside any run directory.
    """
    manifest_path = Path(manifest_path)
    declared_out = manifest_path
    resolved_out = manifest_path.resolve(strict=False)
    if declared_out.is_symlink():
        raise UnsafePathError(f"manifest path must not be a symlink: {manifest_path}")
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        if run_dir.is_symlink():
            raise RequestError(f"run directory must not be a symlink: {run_dir}")
        if not run_dir.is_dir():
            raise RequestError(f"run directory does not exist: {run_dir}")
        resolved = run_dir.resolve(strict=True)
        if _is_within(resolved_out, resolved):
            raise UnsafePathError(
                f"manifest path must not lie inside run directory {run_dir}"
            )
        record = _record_for(run_dir, resolved)
        if record["id"] in seen_ids:
            raise RequestError(
                f"two run directories share the name {record['id']!r}; ids would collide"
            )
        seen_ids.add(record["id"])
        records.append(record)
    return {
        "schema_version": RUNS_MANIFEST_SCHEMA,
        "generated_by": {
            "helper": "scaldp analysis manifest helper",
            "version": __version__,
            "generated_at": None,  # determinism: no timestamp in the manifest
        },
        "runs": records,
        "input_roots": {},
    }


def write_manifest(payload: dict[str, Any], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
