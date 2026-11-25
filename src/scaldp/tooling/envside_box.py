#!/usr/bin/env python
"""Move the ratified teacherbox from the policy into the environment (arm C).

Arm B maps the policy output into the box: ``a = b + c * tanh(x)``, and the env applies
``q = q0 + scale * a``. Arm C keeps the policy on plain ``tanh(x)`` and folds the box into
the env action term instead:

    q0 + scale * (b + c * t)  ==  (q0 + scale * b) + (scale * c) * t

This script writes the per-joint env ``scale`` and ``offset`` dicts that each robot's
``-TeacherBox`` task reads, so nobody types them by hand. ``scale`` and ``q0`` come from
the live robot constants (G1: ``G1_ACTION_SCALE`` and ``HOME_KEYFRAME``; Go2: the env's
flat 0.25 rad/unit scale and ``INIT_STATE``); ``b``/``c`` come from the ratified box JSON
and, where a policy-side arm-B overlay exists, must equal it exactly.

    PYTHONPATH=.:unitree_rl_mjlab python scripts/derive_envside_box.py --robot g1
    PYTHONPATH=.:unitree_rl_mjlab python scripts/derive_envside_box.py --robot go2

Design and hazard: docs/plans/env-side-action-box.md.

Scope: envside_box CLI admission and execution; delegates learning, environment and records to their existing owners.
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
    "RobotBoxRecipe",
    "envside_box",
    "identity_error",
    "build_record",
    "parser",
    "main",
]

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
IDENTITY_TOLERANCE = 1e-12


@dataclass(frozen=True)
class RobotBoxRecipe:
    """Where one robot's teacherbox derivation lives and what it is called."""

    robot: str
    task_id: str
    source_box: Path
    arm_b_overlay: Path | None
    output: Path
    purpose: str


ROBOT_BOXES: dict[str, RobotBoxRecipe] = {
    "g1": RobotBoxRecipe(
        robot="g1",
        task_id="Unitree-G1-Stairs-TeacherBox",
        source_box=Path("configs/campaigns/derived/stairs_teacher_box_2026-09-14.json"),
        arm_b_overlay=Path(
            "configs/campaigns/2026-09-14-box-arms-250m-teacherbox-tanhrate.yaml"
        ),
        output=Path(
            "configs/campaigns/derived/stairs_teacher_box_envside_2026-09-21.json"
        ),
        purpose="Arm C: the ratified teacherbox applied in the env action term; policy stays tanh, log-det 0.",
    ),
    "go2": RobotBoxRecipe(
        robot="go2",
        task_id="Unitree-Go2-Stairs-G1Cmd-TeacherBox",
        source_box=Path(
            "configs/campaigns/derived/go2_stairs_g1cmd_teacher_box_2026-09-25.json"
        ),
        arm_b_overlay=None,
        output=Path(
            "configs/campaigns/derived/go2_stairs_g1cmd_teacher_box_envside_2026-09-25.json"
        ),
        purpose=(
            "G1 arm C's pattern on Go2 recipe A: the ratified teacherbox applied in the "
            "env action term; policy stays tanh, log-det 0."
        ),
    ),
}

# The names kept for the G1 recipe's existing callers and tests.
G1_RECIPE = ROBOT_BOXES["g1"]
SOURCE_BOX = G1_RECIPE.source_box
ARM_B_OVERLAY = G1_RECIPE.arm_b_overlay
OUTPUT = G1_RECIPE.output
TASK_ID = G1_RECIPE.task_id


def envside_box(
    joints: Sequence[str],
    b: Sequence[float],
    c: Sequence[float],
    base_scale: dict[str, float],
    q0: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Return the env ``(scale, offset)`` dicts equivalent to the policy-side box."""
    if not (len(joints) == len(b) == len(c)):
        raise ValueError("joints, b and c must have the same length")
    if len(set(joints)) != len(joints):
        raise ValueError("joint names must be unique")
    scale: dict[str, float] = {}
    offset: dict[str, float] = {}
    for name, b_j, c_j in zip(joints, b, c):
        if not (math.isfinite(b_j) and math.isfinite(c_j)) or c_j <= 0.0:
            raise ValueError(
                f"{name}: box must be finite with c > 0, got b={b_j}, c={c_j}"
            )
        scale[name] = float(base_scale[name]) * float(c_j)
        offset[name] = float(q0[name]) + float(base_scale[name]) * float(b_j)
    return scale, offset


def identity_error(
    joints: Sequence[str],
    b: Sequence[float],
    c: Sequence[float],
    base_scale: dict[str, float],
    q0: dict[str, float],
    scale: dict[str, float],
    offset: dict[str, float],
    samples: Sequence[float],
) -> float:
    """Max |policy-side target - env-side target| over ``samples`` of t = tanh(x), float64."""
    worst = 0.0
    for name, b_j, c_j in zip(joints, b, c):
        for t in samples:
            policy_side = q0[name] + base_scale[name] * (b_j + c_j * t)
            env_side = offset[name] + scale[name] * t
            worst = max(worst, abs(policy_side - env_side))
    return worst


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _live_scale_and_q0(
    robot: str, joints: Sequence[str]
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Resolve one robot's live action scale and keyframe per joint the way mjlab does.

    Returns ``(base_scale, q0, scale_facts)``; ``scale_facts`` is the record's
    scale provenance block (G1: its action torque fraction; Go2: its flat scale).
    """
    from mjlab.utils.lab_api.string import resolve_matching_names_values

    if robot == "g1":
        from src.assets.robots.unitree_g1 import g1_constants

        _, names, values = resolve_matching_names_values(
            g1_constants.G1_ACTION_SCALE, list(joints), preserve_order=True
        )
        base_scale = dict(zip(names, values))
        if set(base_scale) != set(joints):
            raise ValueError("G1_ACTION_SCALE does not cover every box joint")
        keyframe = g1_constants.HOME_KEYFRAME.joint_pos
        fraction = float(g1_constants.ACTION_TORQUE_FRACTION)
        scale_facts = {"action_torque_fraction": fraction}
    elif robot == "go2":
        from src.assets.robots.unitree_go2 import go2_constants
        from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

        live = make_velocity_env_cfg().actions["joint_pos"].scale
        if isinstance(live, (int, float)):
            base_scale = {name: float(live) for name in joints}
        else:
            _, names, values = resolve_matching_names_values(
                dict(live), list(joints), preserve_order=True
            )
            base_scale = dict(zip(names, values))
            if set(base_scale) != set(joints):
                raise ValueError("the Go2 action scale does not cover every box joint")
        keyframe = go2_constants.INIT_STATE.joint_pos
        scale_facts = {"action_scale": base_scale[joints[0]]}
    else:
        raise ValueError(f"unknown robot {robot!r}")
    # Joints the keyframe does not name start at 0.0 (mjlab's default_joint_pos).
    q0 = {name: 0.0 for name in joints}
    _, names, values = resolve_matching_names_values(
        keyframe, list(joints), preserve_order=True
    )
    q0.update(zip(names, values))
    return base_scale, q0, scale_facts


def build_record(robot: str = "g1", repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    recipe = ROBOT_BOXES[robot]
    source = json.loads((repo_root / recipe.source_box).read_text(encoding="utf-8"))
    box = source["action_bounds"]
    joints, b, c = (
        list(box["joints"]),
        [float(v) for v in box["b"]],
        [float(v) for v in box["c"]],
    )
    source_block: dict[str, Any] = {
        "box": str(recipe.source_box),
        "box_sha256": _sha256(repo_root / recipe.source_box),
    }
    if recipe.arm_b_overlay is not None:
        overlay = yaml.safe_load(
            (repo_root / recipe.arm_b_overlay).read_text(encoding="utf-8")
        )
        arm_b = overlay["diffusion"]["action_bounds"]
        if (list(arm_b["joints"]), list(arm_b["b"]), list(arm_b["c"])) != (
            joints,
            b,
            c,
        ):
            raise ValueError(
                f"{recipe.source_box} and {recipe.arm_b_overlay} disagree on the box"
            )
        source_block["arm_b_overlay"] = str(recipe.arm_b_overlay)
        source_block["arm_b_overlay_sha256"] = _sha256(repo_root / recipe.arm_b_overlay)
    source_block["policy_side_log_det"] = float(source["log_det"])
    base_scale, q0, scale_facts = _live_scale_and_q0(robot, joints)
    fraction = scale_facts.get("action_torque_fraction")
    if fraction is not None and fraction != 0.25:
        raise ValueError(f"derive at the campaign torque fraction 0.25, got {fraction}")
    scale, offset = envside_box(joints, b, c, base_scale, q0)
    samples = [-1.0 + 2.0 * i / 20000 for i in range(20001)]
    error = identity_error(joints, b, c, base_scale, q0, scale, offset, samples)
    if error > IDENTITY_TOLERANCE:
        raise ValueError(f"env-side box differs from policy-side by {error}")
    record: dict[str, Any] = {
        "task_id": recipe.task_id,
        "purpose": recipe.purpose,
        "generator": "scripts/derive_envside_box.py",
        "source": source_block,
    }
    record.update(scale_facts)
    record.update(
        {
            "joints": joints,
            "b": b,
            "c": c,
            "base_scale": [base_scale[name] for name in joints],
            "q0": [q0[name] for name in joints],
            "scale": scale,
            "offset": offset,
            "policy_log_det": 0.0,
            "identity_check": {
                "samples": len(samples),
                "max_abs_error": error,
                "tolerance": IDENTITY_TOLERANCE,
            },
        }
    )
    return record


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate the env-side teacherbox record"
    )
    parser.add_argument("--robot", default="g1", choices=sorted(ROBOT_BOXES))
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    parser_instance = parser()
    args = parser_instance.parse_args()
    recipe = ROBOT_BOXES[args.robot]
    record = build_record(args.robot)
    output = args.output or (REPO_ROOT / recipe.output)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {output} max_abs_error={record['identity_check']['max_abs_error']:.3e}"
    )


if __name__ == "__main__":
    main()
