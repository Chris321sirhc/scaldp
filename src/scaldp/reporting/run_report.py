"""Build a deterministic, local-only report bundle for one explicit run directory.

This first slice inventories files.  It does not query W&B, parse a training service,
replay a checkpoint, generate plots, or generate prose.  The run directory is always an
explicit input; the script never resolves a run from an identifier.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

from scaldp.resources import source_root


def __getattr__(name):
    if name == "_REPO_ROOT":
        return source_root()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from scaldp.analysis.runner import (
    AnalysisRequest,
    AnalysisResult,
    build_analysis_bundle,
)  # noqa: E402,F401

__all__ = ["build_analysis_bundle", "AnalysisRequest", "AnalysisResult", "main"]


REPORT_SCHEMA = "run-report/v1"
PROVENANCE_SCHEMA = "run-report-provenance/v1"
PACKET_SCHEMA = "run-report-packet/v1"
FIGURE_MANIFEST_SCHEMA = "run-report-figures/v1"
HASH_ALGORITHM = "sha256"

EVIDENCE_KINDS = (
    "resolved_config",
    "slurm_output",
    "checkpoint",
    "evaluation_json",
    "curriculum_audit",
    "tensorboard",
    "video",
)

_EVALUATION_RE = re.compile(r"(^|[_-])evaluation([_.-]|$)", re.IGNORECASE)
_MONITOR_RE = re.compile(r"^monitor_current_(\d+)\.json$")
_COMMON_EVALUATION_METRICS = (
    "return_mean",
    "episode_length_mean",
    "terminated_fraction",
    "fall_rate",
)
_FIXED_EVALUATION_SCHEMAS = {
    "trudi-base": {"trudi_fixed", "native_trudi_runner"},
    "ppo-safe-rl": {"ppo_reference"},
}
_MONITOR_ALLOCATION_RULE = (
    "largest_remainder_floor_then_fractional_remainder_seeded_ties"
)


class ReportInputError(ValueError):
    """Raised when a request cannot be handled without unsafe filesystem access."""


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_run_dir(value: str | os.PathLike[str]) -> Path:
    path = Path(value)
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise ReportInputError(f"cannot resolve --run-dir {path}: {error}") from error
    if not resolved.is_dir():
        raise ReportInputError(f"--run-dir must be an existing directory: {path}")
    return resolved


def _resolve_output_dir(value: str | os.PathLike[str] | None, run_dir: Path) -> Path:
    if value is None:
        output = run_dir / "report"
    else:
        output = Path(value)

    # Resolve the parent without creating anything first.  A final symlink is rejected
    # so the declared output root remains the root that receives the writes.
    if output.is_symlink():
        raise ReportInputError("--output-dir must not be a symlink")
    try:
        resolved = output.resolve(strict=False)
    except OSError as error:
        raise ReportInputError(
            f"cannot resolve --output-dir {output}: {error}"
        ) from error
    if resolved == run_dir:
        raise ReportInputError(
            "--output-dir must not equal --run-dir; the bundle must not mutate the run root"
        )
    if output.exists() and not output.is_dir():
        raise ReportInputError(f"--output-dir is not a directory: {output}")
    return resolved


def _relative_path(path: Path, run_dir: Path) -> str:
    return path.relative_to(run_dir).as_posix()


def _sha256(path: Path) -> tuple[str, int]:
    """Hash one stable regular file, refusing a file changed during the scan."""
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise OSError("file changed during hashing")
    return digest.hexdigest(), after.st_size


def _kind_for(path: Path) -> str | None:
    name = path.name.lower()
    suffix = path.suffix.lower()

    if name in {"resolved_config.yaml", "resolved_config.yml", "resolved_config.json"}:
        return "resolved_config"
    if (name.startswith("slurm") or suffix in {".out", ".err"}) and suffix in {
        ".out",
        ".err",
    }:
        return "slurm_output"
    if (
        name.startswith("model_")
        or name in {"model_final.pt", "policy.onnx"}
        or suffix in {".ckpt", ".pth"}
    ):
        return "checkpoint"
    if name.startswith("curriculum_audit") and suffix in {".json", ".jsonl"}:
        return "curriculum_audit"
    if suffix == ".json":
        evaluation_context = {part.lower() for part in path.parts[:-1]} & {
            "eval",
            "evaluation",
            "evaluations",
            "benchmark",
        }
        if (
            name == "evaluation.json"
            or name.startswith(("evaluation_", "eval_"))
            or _EVALUATION_RE.search(name)
            or evaluation_context
        ):
            return "evaluation_json"
    if name.startswith("events.out.tfevents.") or name.startswith("tfevents."):
        return "tensorboard"
    if suffix in {".mp4", ".webm", ".avi", ".mov", ".mkv", ".gif"}:
        return "video"
    return None


def _walk_files(run_dir: Path, excluded_root: Path | None) -> Iterable[Path]:
    """Yield regular files below run_dir without following directory symlinks."""
    for root, directories, files in os.walk(run_dir, followlinks=False):
        root_path = Path(root)
        directories[:] = [
            name
            for name in directories
            if not (root_path / name).is_symlink()
            and (
                excluded_root is None
                or not _is_within(
                    (root_path / name).resolve(strict=False), excluded_root
                )
            )
        ]
        for name in files:
            path = root_path / name
            if excluded_root is not None and _is_within(
                path.resolve(strict=False), excluded_root
            ):
                continue
            if path.is_symlink() or not path.is_file():
                continue
            yield path


def inventory_evidence(
    run_dir: Path, excluded_root: Path | None = None
) -> dict[str, Any]:
    """Inventory recognized local evidence, recording only observed files."""
    excluded = excluded_root or (run_dir / "report").resolve(strict=False)
    # An explicitly external output root must not hide the source tree merely because
    # the output root happens to be an ancestor of run_dir.
    if not _is_within(excluded, run_dir):
        excluded = None
    files_by_kind: dict[str, list[dict[str, Any]]] = {
        kind: [] for kind in EVIDENCE_KINDS
    }
    unavailable: list[dict[str, str]] = []

    for path in sorted(
        _walk_files(run_dir, excluded), key=lambda item: _relative_path(item, run_dir)
    ):
        kind = _kind_for(path)
        if kind is None:
            continue
        relative = _relative_path(path, run_dir)
        try:
            digest, size = _sha256(path)
        except (OSError, ValueError) as error:
            unavailable.append({"kind": kind, "path": relative, "reason": str(error)})
            continue
        files_by_kind[kind].append(
            {"path": relative, "size_bytes": size, "sha256": digest}
        )

    evidence: dict[str, Any] = {}
    for kind in EVIDENCE_KINDS:
        entries = files_by_kind[kind]
        evidence[kind] = {"available": bool(entries), "files": entries}
        if not entries:
            unavailable.append({"kind": kind, "reason": "no matching local file"})
    evidence["unavailable"] = unavailable
    return evidence


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _evaluation_schema(payload: dict[str, Any]) -> str:
    """Name the observed producer shape without treating profiles as interchangeable."""
    if "terrain" in payload and "teacher" in payload:
        return "ppo_reference"
    if "profile" in payload and "checkpoint_format" in payload:
        return "trudi_fixed"
    if "episodes" in payload or "episodes_detail" in payload:
        return "native_trudi_runner"
    return "unknown_evaluation"


def _read_json_bound(path: Path, inventory_entry: dict[str, Any]) -> dict[str, Any]:
    """Hash and parse one byte buffer, refusing disagreement with inventory."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != inventory_entry["sha256"]:
        raise ValueError(
            f"input hash differs from prior inventory: {digest} != {inventory_entry['sha256']}"
        )
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("JSON root is not an object")
    return payload


def _fixed_evaluation_adapter(
    payload: dict[str, Any], requested_profile: str
) -> tuple[str, str | None]:
    schema = _evaluation_schema(payload)
    expected = _FIXED_EVALUATION_SCHEMAS[requested_profile]
    if schema == "unknown_evaluation":
        return schema, "unknown evaluation producer schema"
    if schema not in expected:
        return (
            schema,
            f"profile-incompatible fixed record: requested {requested_profile}, observed {schema}",
        )
    if payload.get("terrain_curriculum") is True:
        return schema, "current-curriculum record is not fixed-protocol evidence"
    required = {
        "sampler": "ode",
        "terrain_curriculum": False,
        "episode_sampling": {"rule": "one_episode_per_env", "length_bias": "none"},
    }
    for key, expected_value in required.items():
        if key not in payload:
            return schema, f"fixed-protocol provenance missing {key}"
        if key == "episode_sampling":
            actual = payload[key]
            if not isinstance(actual, dict) or any(
                actual.get(field) != value for field, value in expected_value.items()
            ):
                return (
                    schema,
                    "fixed-protocol episode_sampling does not prove one episode per environment",
                )
        elif payload[key] != expected_value:
            return (
                schema,
                f"fixed-protocol provenance has {key}={payload[key]!r}, expected {expected_value!r}",
            )
    if payload.get("episodes") != 100:
        return schema, "fixed-protocol episodes must equal 100"
    episode_sampling = payload["episode_sampling"]
    if episode_sampling.get("num_envs") != 100:
        return schema, "fixed-protocol episode_sampling.num_envs must equal 100"
    for seed_key in (
        "protocol_terrain_seed",
        "protocol_command_seed",
        "terrain_seed",
        "command_seed",
    ):
        if seed_key in payload and (
            not isinstance(payload[seed_key], int)
            or isinstance(payload[seed_key], bool)
        ):
            return schema, f"fixed-protocol seed {seed_key} is not an integer"
    if schema == "trudi_fixed" and (
        not isinstance(payload.get("profile"), str)
        or not isinstance(payload.get("checkpoint_format"), int)
    ):
        return schema, "TruDi fixed record lacks profile/checkpoint_format provenance"
    if schema == "trudi_fixed" and payload.get("profile") not in {
        "canonical_reverse_base",
        "forward_trajectory_kl_base",
    }:
        return schema, "TruDi fixed record has an unknown profile"
    if schema == "ppo_reference" and not all(
        isinstance(payload.get(key), str) for key in ("terrain", "teacher")
    ):
        return schema, "PPO fixed record lacks terrain/teacher provenance"
    if schema == "ppo_reference" and payload.get("policy") not in {
        "ppo_teacher",
        "ppo_baseline",
    }:
        return schema, "PPO fixed record lacks a recognized policy provenance"
    if schema == "native_trudi_runner":
        details = payload.get("episodes_detail")
        if not isinstance(details, dict) or details.get("env_id") != list(range(100)):
            return (
                schema,
                "native W0e evaluation episodes_detail.env_id must enumerate 100 environments",
            )
    if schema in {"trudi_fixed", "ppo_reference"}:
        for seed_key in ("protocol_terrain_seed", "protocol_command_seed"):
            if seed_key not in payload:
                return schema, f"{schema} fixed record missing {seed_key}"
            if not isinstance(payload[seed_key], int) or isinstance(
                payload[seed_key], bool
            ):
                return schema, f"{schema} fixed record {seed_key} must be an integer"
            if payload[seed_key] != 0:
                return schema, f"{schema} fixed record {seed_key} must equal 0"
    return schema, None


def _evaluation_inputs(
    run_dir: Path, evidence: dict[str, Any], requested_profile: str
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    points: list[dict[str, Any]] = []
    unavailable: list[dict[str, str]] = []
    for entry in evidence["evaluation_json"]["files"]:
        path = run_dir / entry["path"]
        try:
            payload = _read_json_bound(path, entry)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            unavailable.append(
                {"path": entry["path"], "reason": f"malformed evaluation JSON: {error}"}
            )
            continue
        schema, adapter_error = _fixed_evaluation_adapter(payload, requested_profile)
        if adapter_error is not None:
            unavailable.append({"path": entry["path"], "reason": adapter_error})
            continue
        transitions = payload.get("transitions")
        if not _finite_number(transitions):
            unavailable.append(
                {"path": entry["path"], "reason": "missing finite transitions"}
            )
            continue
        metrics = {
            key: payload[key]
            for key in _COMMON_EVALUATION_METRICS
            if _finite_number(payload.get(key))
        }
        missing = [key for key in _COMMON_EVALUATION_METRICS if key not in metrics]
        points.append(
            {
                "source": entry,
                "transitions": int(transitions),
                "schema": schema,
                "metrics": metrics,
                "missing_common_fields": missing,
                "protocol_seeds": {
                    key: payload[key]
                    for key in (
                        "protocol_terrain_seed",
                        "protocol_command_seed",
                        "terrain_seed",
                        "command_seed",
                    )
                    if key in payload
                },
            }
        )
    points.sort(key=lambda point: (point["transitions"], point["source"]["path"]))
    return points, unavailable


def _monitor_inputs(
    run_dir: Path, excluded_root: Path | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]]]:
    points: list[dict[str, Any]] = []
    unavailable: list[dict[str, str]] = []
    inputs: list[dict[str, Any]] = []
    for path in sorted(
        _walk_files(run_dir, excluded_root), key=lambda item: item.as_posix()
    ):
        match = _MONITOR_RE.fullmatch(path.name)
        if match is None:
            continue
        try:
            raw = path.read_bytes()
            entry = {
                "path": _relative_path(path, run_dir),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
            }
            inputs.append(entry)
            payload = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            unavailable.append(
                {
                    "path": _relative_path(path, run_dir),
                    "reason": f"malformed monitor JSON: {error}",
                }
            )
            continue
        if not isinstance(payload, dict):
            unavailable.append(
                {"path": entry["path"], "reason": "monitor JSON root is not an object"}
            )
            continue
        reasons = _monitor_contract_reasons(payload, int(match.group(1)))
        if reasons:
            unavailable.extend(
                {"path": entry["path"], "reason": reason} for reason in reasons
            )
            continue
        source = payload["source_occupancy"]
        sampled = payload["sampled_occupancy"]
        transitions = payload["transitions"]
        points.append(
            {
                "source": entry,
                "transitions": int(transitions),
                "source_occupancy": source,
                "sampled_occupancy": sampled,
            }
        )
    points.sort(key=lambda point: (point["transitions"], point["source"]["path"]))
    return points, unavailable, inputs


def _monitor_contract_reasons(
    payload: dict[str, Any], filename_transitions: int
) -> list[str]:
    reasons: list[str] = []
    source = payload.get("source_occupancy")
    sampled = payload.get("sampled_occupancy")
    source_meta = payload.get("source")
    if payload.get("schema_version") != "trudi-monitor-current/v1":
        reasons.append("schema_version is not trudi-monitor-current/v1")
    if payload.get("evidence_role") != "monitoring_only":
        reasons.append("evidence_role must be monitoring_only")
    if (
        not isinstance(source_meta, dict)
        or source_meta.get("kind") != "live_training_terrain_snapshot"
    ):
        reasons.append("source.kind is not live_training_terrain_snapshot")
    if not isinstance(source_meta, dict) or source_meta.get("grid_shape") != [10, 20]:
        reasons.append("source.grid_shape must be [10, 20]")
    if payload.get("terrain_generator_curriculum") is not True:
        reasons.append("terrain_generator_curriculum must be true")
    if payload.get("terrain_level_updates") is not False:
        reasons.append("terrain_level_updates must be false")
    if payload.get("population") != 100:
        reasons.append("population must equal 100")
    if payload.get("sampler") != "ode":
        reasons.append("sampler must be ode")
    if payload.get("allocation_rule") != _MONITOR_ALLOCATION_RULE:
        reasons.append("allocation_rule is not the approved largest-remainder rule")
    episode_sampling = payload.get("episode_sampling")
    if not isinstance(episode_sampling, dict):
        reasons.append("episode_sampling must be an object")
    else:
        for field, expected in (
            ("rule", "one_episode_per_env"),
            ("num_envs", 100),
            ("length_bias", "none"),
        ):
            if episode_sampling.get(field) != expected:
                reasons.append(f"episode_sampling.{field} must equal {expected!r}")
    matrices_valid = _valid_matrix(source, 10, 20) and _valid_matrix(sampled, 10, 20)
    if not matrices_valid:
        reasons.append(
            "source_occupancy and sampled_occupancy must be integer 10x20 matrices"
        )
    if matrices_valid and (
        not isinstance(source_meta, dict)
        or source_meta.get("num_envs") != sum(sum(row) for row in source)
    ):
        reasons.append("source occupancy total does not equal source.num_envs")
    if matrices_valid and sum(sum(row) for row in sampled) != 100:
        reasons.append("sampled_occupancy must total 100")
    pairs = payload.get("sampled_pairs")
    recomputed = [[0] * 20 for _ in range(10)]
    if not isinstance(pairs, list) or len(pairs) != 100:
        reasons.append("sampled_pairs must contain exactly 100 pairs")
    else:
        for pair in pairs:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(
                    not isinstance(value, int) or isinstance(value, bool)
                    for value in pair
                )
                or not (0 <= pair[0] < 10 and 0 <= pair[1] < 20)
            ):
                reasons.append("sampled_pairs contains an illegal terrain pair")
                break
            recomputed[pair[0]][pair[1]] += 1
        if matrices_valid and recomputed != sampled:
            reasons.append(
                "sampled_occupancy does not equal the recomputed sampled_pairs occupancy"
            )
    transitions = payload.get("transitions")
    if not isinstance(transitions, int) or isinstance(transitions, bool):
        reasons.append("transitions must be an integer")
    elif transitions != filename_transitions:
        reasons.append("filename transition does not agree with payload transitions")
    return reasons


def _valid_matrix(value: Any, rows: int, columns: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == rows
        and all(isinstance(row, list) and len(row) == columns for row in value)
        and all(
            isinstance(cell, int) and not isinstance(cell, bool) and cell >= 0
            for row in value
            for cell in row
        )
    )


def _svg_text(
    x: int, y: int, text: str, *, size: int = 14, weight: str = "normal"
) -> str:
    return f'<text x="{x}" y="{y}" font-size="{size}" font-family="sans-serif" font-weight="{weight}">{html.escape(text)}</text>'


def _axis_ticks(values: list[int], limit: int) -> list[int]:
    """Thin an ordered axis to at most `limit` labels, keeping both ends.

    A campaign writes one evaluation record every few million transitions, so a label
    per point overlaps into an unreadable band well before fifty of them. Thinning
    drops labels, never data: every point is still plotted.
    """
    if len(values) <= limit:
        return list(values)
    step = (len(values) - 1) / (limit - 1)
    picked = [values[round(index * step)] for index in range(limit)]
    return sorted(dict.fromkeys(picked))


def _write_fixed_svg(
    path: Path, points: list[dict[str, Any]], series: list[str]
) -> None:
    width, height = 900, 480
    left, top, plot_width, plot_height = 120, 70, 730, 320
    transitions = [point["transitions"] for point in points]
    values = [float(point["metrics"]["return_mean"]) for point in points]
    x_min, x_max = min(transitions), max(transitions)
    y_min, y_max = min(values), max(values)
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0

    def x(value: int) -> float:
        return left + plot_width * (
            (value - x_min) / (x_max - x_min) if x_max != x_min else 0.5
        )

    def y(value: float) -> float:
        return top + plot_height * (1.0 - (value - y_min) / (y_max - y_min))

    colors = {
        "native_trudi_runner": "#b04a2f",
        "trudi_fixed": "#245a9c",
        "ppo_reference": "#2f8f5b",
    }
    dots = "".join(
        f'<circle cx="{x(point["transitions"]):.2f}" cy="{y(float(point["metrics"]["return_mean"])):.2f}" r="5" fill="{colors.get(point["schema"], "#555")}"/>'
        for point in points
    )
    legend = "".join(
        f'<circle cx="{650 + index * 80}" cy="28" r="5" fill="{colors.get(name, "#555")}"/>'
        f"{_svg_text(660 + index * 80, 33, name, size=10)}"
        for index, name in enumerate(series)
    )
    # 5.5px per character is the observed advance width of the 11px sans digits used
    # here; it only has to be close enough to centre a label under its tick.
    labels = "".join(
        f'<line x1="{x(t):.2f}" y1="{top + plot_height}" x2="{x(t):.2f}" y2="{top + plot_height + 5}" stroke="#333"/>'
        + _svg_text(
            int(x(t) - 2.75 * len(str(t))), top + plot_height + 26, str(t), size=11
        )
        for t in _axis_ticks(transitions, 8)
    )
    y_labels = ""
    for index in range(5):
        value = y_min + (y_max - y_min) * index / 4
        text = f"{value:.4g}"
        y_labels += (
            f'<line x1="{left - 5}" y1="{y(value):.2f}" x2="{left}" y2="{y(value):.2f}" stroke="#333"/>'
            + _svg_text(
                int(left - 10 - 5.5 * len(text)), int(y(value)) + 4, text, size=11
            )
        )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        _svg_text(24, 28, "evaluation/fixed_full_spread", size=20, weight="bold"),
        _svg_text(
            24,
            50,
            f"Observed per-checkpoint return_mean; series: {', '.join(series)}; no visual guide and no gate verdict",
            size=13,
        ),
        legend,
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#333"/>',
        dots,
        labels,
        y_labels,
        _svg_text(430, 445, "transitions", size=13),
        f'<text x="0" y="0" transform="translate(26,{top + plot_height / 2 + 40}) rotate(-90)" '
        f'font-size="13" font-family="sans-serif">return_mean</text>',
        "</svg>",
    ]
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def _write_monitor_svg(path: Path, point: dict[str, Any]) -> None:
    cell = 18
    origin_x, origin_y = 40, 95
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="500" viewBox="0 0 900 500">',
        '<rect width="100%" height="100%" fill="white"/>',
        _svg_text(24, 28, "monitor_current", size=20, weight="bold"),
        _svg_text(
            24,
            50,
            "Monitoring-only: exact live source occupancy versus allocated 100-episode sample",
            size=13,
        ),
    ]
    matrices = [
        ("Exact source occupancy", point["source_occupancy"], 40),
        ("Allocated sample (N=100)", point["sampled_occupancy"], 500),
    ]
    for title, matrix, offset in matrices:
        svg.append(_svg_text(offset, 82, title, size=14, weight="bold"))
        maximum = max(max(row) for row in matrix) or 1
        for row in range(10):
            for column in range(20):
                value = float(matrix[row][column])
                shade = int(245 - 180 * value / maximum)
                svg.append(
                    f'<rect x="{offset + column * cell}" y="{origin_y + row * cell}" width="{cell - 1}" height="{cell - 1}" fill="rgb({shade},{shade},{255})"/>'
                )
        svg.append(
            _svg_text(offset, origin_y + 10 * cell + 22, "row ↓ / column →", size=11)
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def _build_figures(
    run_dir: Path, output_dir: Path, evidence: dict[str, Any], profile: str
) -> tuple[dict[str, Any], list[str]]:
    evaluation_points, evaluation_unavailable = _evaluation_inputs(
        run_dir, evidence, profile
    )
    monitor_points, monitor_unavailable, monitor_inputs = _monitor_inputs(
        run_dir, output_dir
    )
    figures: list[dict[str, Any]] = []
    generated: list[str] = []
    fixed = {
        "id": "evaluation_fixed_full_spread",
        "role": "evaluation/fixed_full_spread",
        "status": "unavailable",
        "path": None,
        "inputs": evidence["evaluation_json"]["files"],
        "extraction_formula": "plot observed per-checkpoint return_mean against transitions; common fields only",
        "series": [],
        "data_points": evaluation_points,
        "unavailable_reasons": evaluation_unavailable,
    }
    valid_fixed = [
        point for point in evaluation_points if "return_mean" in point["metrics"]
    ]
    fixed["series"] = sorted({point["schema"] for point in valid_fixed})
    if len(valid_fixed) < 2:
        fixed["unavailable_reasons"].append(
            {
                "reason": "need at least two valid fixed-evaluation records with return_mean and transitions"
            }
        )
    else:
        name = "evaluation_fixed_full_spread.svg"
        _write_fixed_svg(
            output_dir / name,
            valid_fixed,
            sorted({point["schema"] for point in valid_fixed}),
        )
        fixed["status"] = "available"
        fixed["path"] = name
        generated.append(name)
    figures.append(fixed)

    monitor = {
        "id": "monitor_current_occupancy",
        "role": "monitor_current / monitoring-only",
        "status": "unavailable",
        "path": None,
        "inputs": monitor_inputs,
        "extraction_formula": "render exact source_occupancy beside sampled_occupancy; no inference from audit JSONL",
        "data_points": monitor_points,
        "unavailable_reasons": monitor_unavailable,
        "selection_rule": "highest-transition valid monitor record",
        "selected_input": None,
    }
    if not monitor_points:
        monitor["unavailable_reasons"].append(
            {"reason": "no valid monitor_current_<transitions>.json evidence"}
        )
    else:
        name = "monitor_current_occupancy.svg"
        _write_monitor_svg(output_dir / name, monitor_points[-1])
        monitor["status"] = "available"
        monitor["path"] = name
        monitor["selected_input"] = monitor_points[-1]["source"]
        generated.append(name)
    figures.append(monitor)
    manifest = {
        "schema_version": FIGURE_MANIFEST_SCHEMA,
        "mode": "core",
        "requested_profile": profile,
        "profile_adaptation": {
            "policy": "common_fields_only; observed producer schemas remain distinct",
            "common_fields": list(_COMMON_EVALUATION_METRICS),
        },
        "figures": figures,
        "mechanisms": {
            "action_replay": {
                "status": "separate_mechanism_diagnostic",
                "path": "scripts/action_distribution_probe.py",
                "counts_as_report_result": False,
            }
        },
    }
    return manifest, generated


def _classify(state: str) -> str:
    if state == "live":
        return "PRELIMINARY"
    # v1 inventories files but does not verify scheduler state, expected budget, or
    # profile-specific terminal requirements. Presence in the inventory is not validity.
    return "terminal-incomplete"


def _build_report(
    run_dir: Path, profile: str, state: str, evidence: dict[str, Any]
) -> dict[str, Any]:
    classification = _classify(state)
    # v1 does not verify terminal conditions, so no report gets a success or gate verdict.
    # The explicit null is easier for consumers to distinguish from a missing schema field.
    return {
        "schema_version": REPORT_SCHEMA,
        "profile": profile,
        "state": state,
        "classification": classification,
        "verdict": None,
        "gate_verdict": None,
        "evidence": evidence,
        "provenance_file": "provenance.json",
    }


def _build_provenance(
    run_dir: Path,
    output_dir: Path,
    profile: str,
    state: str,
    narrative: str,
    figure_files: list[str] | None = None,
) -> dict[str, Any]:
    bundle_files = ["report.json", "provenance.json"]
    if narrative == "packet":
        bundle_files.append("briefing-input.json")
    bundle_files.extend(figure_files or [])
    return {
        "schema_version": PROVENANCE_SCHEMA,
        "source": {"run_dir": str(run_dir), "paths_relative_to": "run_dir"},
        "request": {"profile": profile, "state": state, "narrative": narrative},
        "output": {"output_dir": str(output_dir), "files": bundle_files},
        "method": {
            "mode": "local-only",
            "hash_algorithm": HASH_ALGORITHM,
            "wandb": False,
            "model_or_api_calls": False,
        },
    }


def _build_packet(report: dict[str, Any]) -> dict[str, Any]:
    """Return machine-readable briefing input; this function emits no prose."""
    return {
        "schema_version": PACKET_SCHEMA,
        "profile": report["profile"],
        "state": report["state"],
        "classification": report["classification"],
        "facts": [
            {"name": "preliminary", "value": report["classification"] == "PRELIMINARY"},
            {"name": "success_verdict", "value": report["verdict"]},
            {"name": "gate_verdict", "value": report["gate_verdict"]},
            {"name": "terminal_validation", "value": "not-performed"},
        ],
        "evidence": report["evidence"],
    }


def _safe_output_path(output_dir: Path, name: str) -> Path:
    destination = (output_dir / name).resolve(strict=False)
    if not _is_within(destination, output_dir):
        raise ReportInputError(f"refusing output path outside --output-dir: {name}")
    return destination


def _write_json(output_dir: Path, name: str, payload: dict[str, Any]) -> None:
    destination = _safe_output_path(output_dir, name)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _remove_packet(output_dir: Path) -> None:
    destination = _safe_output_path(output_dir, "briefing-input.json")
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise ReportInputError(
            "existing briefing-input.json is not a regular generated file"
        )
    if destination.exists():
        destination.unlink()


def _remove_figures(output_dir: Path) -> None:
    for name in (
        "figure-manifest.json",
        "evaluation_fixed_full_spread.svg",
        "monitor_current_occupancy.svg",
    ):
        destination = _safe_output_path(output_dir, name)
        if destination.is_symlink() or (
            destination.exists() and not destination.is_file()
        ):
            raise ReportInputError(f"existing {name} is not a regular generated file")
        if destination.exists():
            destination.unlink()


def build_bundle(
    run_dir: str | os.PathLike[str],
    profile: str,
    state: str,
    narrative: str = "none",
    output_dir: str | os.PathLike[str] | None = None,
    figures: str = "none",
) -> Path:
    """Build and return the output root for one validated request."""
    if profile not in {"trudi-base", "ppo-safe-rl"}:
        raise ReportInputError(f"unsupported --profile: {profile}")
    if state not in {"live", "terminal"}:
        raise ReportInputError(f"unsupported --state: {state}")
    if narrative not in {"none", "packet"}:
        raise ReportInputError(f"unsupported --narrative: {narrative}")
    if figures not in {"none", "core"}:
        raise ReportInputError(f"unsupported --figures: {figures}")

    source = _resolve_run_dir(run_dir)
    output = _resolve_output_dir(output_dir, source)
    output.mkdir(parents=True, exist_ok=True)
    evidence = inventory_evidence(source, output)
    report = _build_report(source, profile, state, evidence)
    figure_files: list[str] = []
    if figures == "core":
        _remove_figures(output)
        figure_manifest, figure_files = _build_figures(
            source, output, evidence, profile
        )
        figure_files = ["figure-manifest.json", *figure_files]
        report["figures"] = {
            "mode": "core",
            "manifest": "figure-manifest.json",
            "references": [
                name for name in figure_files if name != "figure-manifest.json"
            ],
        }
        _write_json(output, "figure-manifest.json", figure_manifest)
    else:
        _remove_figures(output)
    provenance = _build_provenance(
        source, output, profile, state, narrative, figure_files
    )

    if narrative == "none":
        _remove_packet(output)
    _write_json(output, "report.json", report)
    _write_json(output, "provenance.json", provenance)
    if narrative == "packet":
        _write_json(output, "briefing-input.json", _build_packet(report))
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a deterministic local-only report bundle for an explicit run directory."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="existing run directory; never inferred",
    )
    parser.add_argument(
        "--profile", required=True, choices=("trudi-base", "ppo-safe-rl")
    )
    parser.add_argument("--state", required=True, choices=("live", "terminal"))
    parser.add_argument(
        "--narrative",
        choices=("none", "packet"),
        default="none",
        help="none (default) or packet machine input; packet makes no prose/API call",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="explicit output root; defaults to <run-dir>/report and receives only the bundle files",
    )
    parser.add_argument(
        "--figures",
        choices=("none", "core"),
        default="none",
        help="none (default) or deterministic local core SVG figures; no API/model calls",
    )
    return parser


# Flags that select the new analysis-runner mode. A bare --run-dir call
# stays legacy.
_NEW_MODE_FLAGS = (
    "--analysis",
    "--runs-json",
    "--list-analyses",
    "--init-manifest",
    "--analysis-options-json",
    "--dry-run",
    "--fetch-wandb",
)


def _wants_new_mode(argv: list[str]) -> bool:
    return any(
        arg == flag or arg.startswith(flag + "=")
        for arg in argv
        for flag in _NEW_MODE_FLAGS
    )


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:]) if argv is None else list(argv)
    if _wants_new_mode(args_list):
        from scaldp.analysis._cli import run_new_mode

        return run_new_mode(args_list)
    args = _parser().parse_args(args_list)
    try:
        output = build_bundle(
            args.run_dir,
            args.profile,
            args.state,
            args.narrative,
            args.output_dir,
            args.figures,
        )
    except (ReportInputError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
