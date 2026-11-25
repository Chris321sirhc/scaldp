#!/usr/bin/env python3
"""Derive a teacher-informed per-joint action box from measured PPO teacher actions.

W-0i arm 1, ratified by Chris on 2026-09-14. Per joint, in the robot's MJCF joint order:

1. pool the teacher's signed p1 and p99 over the given measurement files (min p1, max p99);
2. widen each side by `margin * (p99 - p1)`;
3. never narrower than the identity box: `lo <= -floor` and `hi >= +floor`;
4. never past mjlab's informational ctrlrange, where more setpoint buys no torque.

The result is printed as the explicit `diffusion.action_bounds` mapping (`b`, `c`,
`joints`) plus its log-determinant, so a config pins exact vectors rather than
re-deriving them from a measurement at launch. The measurement files come from a
teacher rollout with actions unclipped; see docs/reports/2026-09-14-teacher-demand-vs-action-box/README.md.

Scope: teacher_box CLI admission and execution; delegates learning, environment and records to their existing owners.
Non-goals: No algorithm, logging payload or evaluation changes.
Shapes: Original argparse namespace and family configuration.
Dtype/device: Original defaults and explicit device overrides.
RNG: Preserve construction, seeding and execution order.
Gradients: CLI owns no training math.
State identity: Existing profile, checkpoint and run identities.
Configuration: Original arguments, defaults and cwd-relative path resolution.
"""

from __future__ import annotations

__all__ = [
    "record_subset",
    "load_record_subset",
    "cross_check_record",
    "render_overlay",
    "per_joint_statistics",
    "pooled_demand",
    "teacher_box",
    "derive",
    "parser",
    "main",
]

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]

from scaldp.actions.bounds import robot_bounds, robot_joint_order  # noqa: E402

DEFAULT_MARGIN = 0.20
DEFAULT_FLOOR = 1.0
ENTROPY_TARGET_MULT = 4.0


def _finite_vector(
    value: Any, *, label: str, length: int, positive: bool = False
) -> list[float]:
    """Validate one serialized action-bounds vector without coercing malformed data."""
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must be a list of exactly {length} values")
    result: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool):
            raise ValueError(f"{label}[{index}] must be numeric, got bool")
        try:
            number = float(item)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{label}[{index}] must be numeric, got {item!r}"
            ) from error
        if not math.isfinite(number) or (positive and number <= 0.0):
            requirement = "finite and positive" if positive else "finite"
            raise ValueError(f"{label}[{index}] must be {requirement}, got {item!r}")
        result.append(number)
    return result


def _validated_record(
    record: Mapping[str, Any], robot: str = "g1"
) -> tuple[list[str], list[float], list[float], float]:
    """Validate a complete committed derivation record against one robot's joint order."""
    names = list(robot_joint_order(robot))
    bounds = record.get("action_bounds")
    if not isinstance(bounds, Mapping):
        raise ValueError("record must contain an action_bounds mapping")
    source_names = bounds.get("joints")
    if not isinstance(source_names, list) or source_names != names:
        raise ValueError(
            f"record action_bounds.joints must equal the canonical {robot} joint order"
        )
    if len(set(source_names)) != len(source_names):
        raise ValueError("record action_bounds.joints contains duplicate names")
    offsets = _finite_vector(
        bounds.get("b"), label="record action_bounds.b", length=len(names)
    )
    half_widths = _finite_vector(
        bounds.get("c"),
        label="record action_bounds.c",
        length=len(names),
        positive=True,
    )
    try:
        source_log_det = float(record["log_det"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("record must contain a finite log_det") from error
    if not math.isfinite(source_log_det):
        raise ValueError("record log_det must be finite")
    calculated = math.fsum(math.log(value) for value in half_widths)
    if not math.isclose(source_log_det, calculated, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"record log_det {source_log_det!r} does not match b/c ({calculated!r})"
        )
    measurements = record.get("measurements")
    if not isinstance(measurements, Mapping):
        raise ValueError("record must preserve a measurements mapping")
    for path, digest in measurements.items():
        if (
            not isinstance(path, str)
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            raise ValueError(
                "record measurements must map string paths to SHA-256 strings"
            )
        try:
            int(digest, 16)
        except ValueError as error:
            raise ValueError(
                "record measurements must contain hexadecimal SHA-256 strings"
            ) from error
    return names, offsets, half_widths, source_log_det


def _validated_selection(
    selected_joints: Sequence[str], canonical: Sequence[str]
) -> list[str]:
    selected = [str(name) for name in selected_joints]
    if not selected:
        raise ValueError("record-subset mode needs at least one selected joint")
    if len(set(selected)) != len(selected):
        raise ValueError("record-subset joint selection contains duplicates")
    unknown = sorted(set(selected) - set(canonical))
    if unknown:
        raise ValueError(
            f"record-subset joint selection contains unknown names: {unknown}"
        )
    return selected


def record_subset(
    record: Mapping[str, Any],
    selected_joints: Sequence[str],
    *,
    source_record: str,
    source_record_sha256: str,
    robot: str = "g1",
) -> dict[str, Any]:
    """Select named coordinates from a committed record and identity the remainder."""
    if not isinstance(source_record_sha256, str) or len(source_record_sha256) != 64:
        raise ValueError("source_record_sha256 must be a 64-character SHA-256 string")
    try:
        int(source_record_sha256, 16)
    except ValueError as error:
        raise ValueError("source_record_sha256 must be hexadecimal") from error
    names, source_b, source_c, source_log_det = _validated_record(record, robot)
    selected = _validated_selection(selected_joints, names)
    selected_set = set(selected)
    b = [
        source_b[index] if name in selected_set else 0.0
        for index, name in enumerate(names)
    ]
    c = [
        source_c[index] if name in selected_set else 1.0
        for index, name in enumerate(names)
    ]
    log_det = math.fsum(math.log(value) for value in c)
    result: dict[str, Any] = {
        "action_bounds": {"b": b, "c": c, "joints": list(names)},
        "log_det": log_det,
        "entropy_target": len(names) * ENTROPY_TARGET_MULT - log_det,
        "demand": record.get("demand"),
        "rule": record.get("rule"),
        "measurements": dict(record["measurements"]),
        "source_record": source_record,
        "source_record_sha256": source_record_sha256,
        "selected_joints": selected,
        "selection": {"mode": "record-subset", "unselected": "identity"},
        "source_log_det": source_log_det,
    }
    return result


def load_record_subset(
    record_path: Path, selected_joints: Sequence[str], robot: str = "g1"
) -> dict[str, Any]:
    """Load and subset a committed derivation record, recording its content digest."""
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"could not load derivation record {record_path}: {error}"
        ) from error
    if not isinstance(record, Mapping):
        raise ValueError("derivation record root must be a mapping")
    digest = hashlib.sha256(record_path.read_bytes()).hexdigest()
    return record_subset(
        record,
        selected_joints,
        source_record=str(record_path),
        source_record_sha256=digest,
        robot=robot,
    )


def cross_check_record(
    record_path: Path, measurement_paths: Sequence[Path], robot: str = "g1"
) -> None:
    """Ensure optional raw-report rederivation still matches the committed record."""
    source = json.loads(record_path.read_text(encoding="utf-8"))
    reports = [
        json.loads(path.read_text(encoding="utf-8")) for path in measurement_paths
    ]
    regenerated = derive(reports, robot=robot)
    if regenerated["action_bounds"] != source.get("action_bounds") or regenerated[
        "log_det"
    ] != source.get("log_det"):
        raise ValueError(
            "raw measurement rederivation does not match the committed record"
        )


W0J_KNEE_ANKLE_JOINTS = (
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
)
W0J_OVERLAY_TITLE = "W-0j knee-and-ankle Base TruDi arm"
LEG_JOINT_COUNT = 12
_COUNT_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)


def _overlay_header(
    record: Mapping[str, Any], title: str | None
) -> tuple[str, str, str]:
    """Title, scope line and selection sentence, all read from the record's own selection.

    Without a title only the original W-0j knee-and-ankle selection renders, and it renders
    its historical header byte for byte. Any other selection must name itself.
    """
    selected = list(record["selected_joints"])
    names = list(record["action_bounds"]["joints"])
    if title is None:
        if tuple(selected) != W0J_KNEE_ANKLE_JOINTS:
            raise ValueError(
                "an overlay for a selection other than the W-0j knee-and-ankle joints needs --title"
            )
        title = W0J_OVERLAY_TITLE
    hips = [name for name in selected if "hip" in name]
    scope = (
        f"hip joints included: {', '.join(hips)}."
        if hips
        else "no hip alternatives are included."
    )
    count = len(selected)
    count_text = _COUNT_WORDS[count] if count < len(_COUNT_WORDS) else str(count)
    kind = "leg joints" if set(selected) <= set(names[:LEG_JOINT_COUNT]) else "joints"
    selection = (
        f"# Record-subset mode selects the {count_text} named {kind} and sets the other {len(names) - count} coordinates\n"
        "# to exact identity b=0, c=1. The floor contract allows equality at +/-1."
    )
    if tuple(selected) != W0J_KNEE_ANKLE_JOINTS:
        selection += "\n# SELECTED JOINTS: " + ", ".join(selected)
    return title, scope, selection


def render_overlay(
    record: Mapping[str, Any],
    *,
    plan_ref: str,
    appendix_ref: str,
    subset_record_ref: str | None = None,
    title: str | None = None,
) -> str:
    """Render the generated YAML overlay from a record-subset derivation."""
    title, scope, selection = _overlay_header(record, title)
    bounds = record["action_bounds"]
    measurements = record["measurements"]
    measurement_lines = "\n".join(
        f"#   {path} sha256 {digest}" for path, digest in measurements.items()
    )
    b = json.dumps(bounds["b"], separators=(", ", ": "))
    c = json.dumps(bounds["c"], separators=(", ", ": "))
    joints = json.dumps(bounds["joints"], separators=(", ", ": "))
    subset_record_line = (
        f"# DERIVED SUBSET RECORD: {subset_record_ref}\n" if subset_record_ref else ""
    )
    return f"""# {title}, generated from a committed record.
# Unitree-G1-Stairs at 250M transitions; {scope}
#
# PLAN: {plan_ref}
# BINDING APPENDIX: {appendix_ref}
{subset_record_line}# SOURCE RECORD: {record["source_record"]} sha256 {record["source_record_sha256"]}
# MEASUREMENTS (preserved from the source record):
{measurement_lines}
{selection}
# Pinned log-det: {record["log_det"]!r}
# Pinned entropy target: {record["entropy_target"]!r} (= 116 - log-det)
task_id: Unitree-G1-Stairs
terrain_family: stairs
teacher: stairs
training:
  total_transitions: 250000000
evaluation:
  conditions: [play_headline, training_bridge]
diffusion:
  action_bounds:
    joints: {joints}
    b: {b}
    c: {c}
rewards:
  action_rate_space: tanh
"""


def per_joint_statistics(report: Any) -> list[dict[str, Any]] | None:
    """Find the per-joint list (entries carrying `joint`, `p1`, `p99`) anywhere in a report."""
    if isinstance(report, list):
        if (
            report
            and isinstance(report[0], dict)
            and {"joint", "p1", "p99"} <= set(report[0])
        ):
            return report
        candidates = report
    elif isinstance(report, Mapping):
        candidates = list(report.values())
    else:
        return None
    for value in candidates:
        found = per_joint_statistics(value)
        if found is not None:
            return found
    return None


def pooled_demand(
    reports: Sequence[Any], joint_names: Sequence[str]
) -> dict[str, tuple[float, float]]:
    """Per joint, the lowest p1 and the highest p99 across reports, in the given joint order."""
    if not reports:
        raise ValueError("pooled_demand needs at least one measurement report")
    pooled: dict[str, tuple[float, float]] = {}
    for index, report in enumerate(reports):
        entries = per_joint_statistics(report)
        if entries is None:
            raise ValueError(f"report {index} carries no per-joint p1/p99 statistics")
        order = [str(entry["joint"]) for entry in entries]
        if order != list(joint_names):
            raise ValueError(
                f"report {index} joint order differs from the MJCF joint order"
            )
        for entry in entries:
            name = str(entry["joint"])
            low, high = float(entry["p1"]), float(entry["p99"])
            if not (math.isfinite(low) and math.isfinite(high)) or low > high:
                raise ValueError(
                    f"report {index} joint {name!r} has an invalid p1/p99 pair ({low}, {high})"
                )
            if name in pooled:
                low, high = min(low, pooled[name][0]), max(high, pooled[name][1])
            pooled[name] = (low, high)
    return pooled


def teacher_box(
    p1: float,
    p99: float,
    ctrl_low: float,
    ctrl_high: float,
    *,
    margin: float = DEFAULT_MARGIN,
    floor: float = DEFAULT_FLOOR,
) -> tuple[float, float]:
    """One joint's box: widen by the margin, floor at +-floor, cap at ctrlrange."""
    if margin < 0.0 or floor < 0.0:
        raise ValueError("margin and floor must be non-negative")
    width = p99 - p1
    low = min(p1 - margin * width, -floor)
    high = max(p99 + margin * width, floor)
    low, high = max(low, ctrl_low), min(high, ctrl_high)
    if not low < high:
        raise ValueError(f"box collapsed to [{low}, {high}]")
    return low, high


def derive(
    reports: Sequence[Any],
    *,
    robot: str = "g1",
    margin: float = DEFAULT_MARGIN,
    floor: float = DEFAULT_FLOOR,
) -> dict[str, Any]:
    names = robot_joint_order(robot)
    ctrl = robot_bounds(robot, "ctrlrange", joint_names=names)
    demand = pooled_demand(reports, names)
    b: list[float] = []
    c: list[float] = []
    for index, name in enumerate(names):
        low, high = teacher_box(
            *demand[name],
            ctrl.lower[index],
            ctrl.upper[index],
            margin=margin,
            floor=floor,
        )
        b.append(0.5 * (high + low))
        c.append(0.5 * (high - low))
    return {
        "action_bounds": {"b": b, "c": c, "joints": list(names)},
        "log_det": math.fsum(math.log(value) for value in c),
        "demand": {name: list(demand[name]) for name in names},
    }


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\nScope:", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "measurements", nargs="*", help="teacher action measurement JSON files"
    )
    parser.add_argument(
        "--robot",
        default="g1",
        help="robot whose MJCF order, scale and ctrlrange cap the rule applies",
    )
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    parser.add_argument(
        "--from-record", type=Path, help="load a committed 29-joint derivation record"
    )
    parser.add_argument(
        "--joints", nargs="+", help="exact joint names to retain in record-subset mode"
    )
    parser.add_argument(
        "--cross-check",
        nargs="+",
        type=Path,
        help="raw reports to rederive against --from-record",
    )
    parser.add_argument(
        "--output-record", type=Path, help="write a generated derived record"
    )
    parser.add_argument(
        "--overlay-output", type=Path, help="write a generated YAML overlay"
    )
    parser.add_argument(
        "--plan-ref",
        default="docs/plans/W0j-knee-ankle-arm.md",
        help="plan path recorded in a generated overlay",
    )
    parser.add_argument(
        "--appendix-ref",
        default="docs/plans/W0j-knee-ankle-arm.md:455-535",
        help="binding appendix reference recorded in a generated overlay",
    )
    parser.add_argument(
        "--title",
        help="overlay title; required unless the selection is the W-0j knee-and-ankle set",
    )
    return parser


def main() -> None:
    parser_instance = parser()
    args = parser_instance.parse_args()
    record_mode = args.from_record is not None
    record_only_options = (
        args.joints,
        args.cross_check,
        args.output_record,
        args.overlay_output,
        args.title,
    )
    if record_mode:
        if args.measurements:
            parser_instance.error(
                "positional measurements cannot be combined with --from-record"
            )
        if args.joints is None:
            parser_instance.error("--from-record requires --joints")
        if args.margin != DEFAULT_MARGIN or args.floor != DEFAULT_FLOOR:
            parser_instance.error(
                "--margin/--floor are only valid for measurement derivation"
            )
        if args.cross_check:
            cross_check_record(args.from_record, args.cross_check, robot=args.robot)
        result = load_record_subset(args.from_record, args.joints, robot=args.robot)
        overlay = None
        if args.overlay_output:
            if not args.output_record:
                parser_instance.error(
                    "--overlay-output requires --output-record so the generated subset record is cited"
                )
            # Render before writing anything, so a refused header leaves no half-generated pair.
            overlay = render_overlay(
                result,
                plan_ref=args.plan_ref,
                appendix_ref=args.appendix_ref,
                subset_record_ref=str(args.output_record),
                title=args.title,
            )
        if args.output_record:
            args.output_record.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
        if overlay is not None:
            args.overlay_output.write_text(overlay, encoding="utf-8")
    else:
        if record_only_options != (None, None, None, None, None):
            parser_instance.error("record-subset options require --from-record")
        if not args.measurements:
            parser_instance.error("at least one measurement JSON is required")
        paths = [Path(item) for item in args.measurements]
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        result = derive(reports, robot=args.robot, margin=args.margin, floor=args.floor)
        result["rule"] = {
            "margin": args.margin,
            "floor": args.floor,
            "cap": "ctrlrange",
            "pool": "min p1, max p99",
        }
        result["measurements"] = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
