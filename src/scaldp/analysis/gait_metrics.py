"""Gait recorder: per-step robot state during the stratified_v2 evaluation.

``record`` (now in ``scaldp.eval.diagnostics.gait``; this module delegates with the
same flags) runs ``CTrudiMjlabRunner.evaluate`` with exactly one condition,
``stratified_v2`` at the requested rows, and taps two points without changing
either: the actor's output (the env-space action, the thing the box bounds) and
the evaluation environment's ``step`` (the robot state the action produced). The
protocol therefore stays the one ``run-details.md`` records for the stratified
re-evaluation: 100 episodes, one per env, deterministic sampler, curriculum off,
terrain seed and command seed from the checkpoint config.

Policies are wrapped the way the two maintained evaluators wrap them: a PPO
teacher through ``scripts/eval_ppo_reference.py``'s ``_TeacherTrainer`` (unclipped,
identity normalizer), a C-TruDi checkpoint through its own trainer.

``summarize`` turns one or more recordings into the gait metrics and figures of
the teacherbox-vs-PPO report (spine ``S-T-TEACHERBOX-VS-PPO``). Not registered with
``analysis.runner`` yet: a simulator rollout has no adapter there, and wiring one
in belongs to ``S-T-RUNNER-IMPL``.

Usage (inside the ``unitree-rl-mjlab`` container, repo mounted at /workspace):

    python -m analysis.gait_probe record --policy teacher:stairs --tag ppo --out DIR
    python -m analysis.gait_probe record --policy ctrudi:PATH.pt --tag tbx500 --out DIR
    python -m analysis.gait_probe summarize --out DIR ppo tbx250 tbx500 ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]

# The G1 morphology, from the robot registry (H-E27 Phase C): these are views of
# `trudi.tasks.ROBOT_SPECS["g1"]`, not literals. Two-foot gait figures stay G1-only.
from scaldp.tasks import get_robot_spec  # noqa: E402

_G1_ROBOT = get_robot_spec("g1")
LEG_JOINTS = _G1_ROBOT.leg_joints
FOOT_BODIES = _G1_ROBOT.foot_bodies
STEP_DT = 0.02  # 50 Hz control, the G1 contract
STRAIGHT_VX = 0.5
# Sole ends in the ankle-roll-link frame: the foot capsules span x -0.054 .. 0.132 at
# z -0.025 (unitree_g1/xmls/g1.xml, left/right_foot4_collision).
SOLE_HEEL = np.array([-0.054, 0.0, -0.025])
SOLE_TOE = np.array([0.132, 0.0, -0.025])
SOLE_FLAT_M = 0.005  # about 1.5 degrees of foot pitch over the 0.186 m sole
STRAIGHT_WZ = 0.3


def _quat_to_rpy(q: np.ndarray) -> np.ndarray:
    """(…, 4) wxyz -> (…, 3) roll, pitch, yaw."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], axis=-1)


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v by the wxyz quaternion q (both broadcast over leading axes)."""
    w = q[..., :1]
    u = q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _valid_mask(done: np.ndarray) -> np.ndarray:
    """(T, N) -> True for the steps of each env's FIRST episode, terminal step excluded.

    The state tapped on a done step is already the reset state, so the step that
    ends the episode is dropped; everything after it belongs to a second episode
    the runner ignores (one_episode_per_env).
    """
    ended = np.cumsum(done, axis=0) > 0
    return ~ended


def load(
    out_dir: Path, tag: str, row: int = 0
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays = dict(np.load(out_dir / f"{tag}-row{row}.npz"))
    meta = json.loads((out_dir / f"{tag}-meta.json").read_text())
    return arrays, meta


def step_mask(
    arrays: dict[str, np.ndarray], warmup: int = 50, straight: bool = False
) -> np.ndarray:
    """(T, N) steps to measure: each env's first episode after a warm-up.

    ``straight`` keeps only steps commanded to walk forward (vx >= 0.5 m/s, |wz| <= 0.3
    rad/s). The protocol samples vx in [0, 1] and wz in [-1, 1], so without it cadence
    and step length average walking, turning on the spot and standing.
    """
    valid = _valid_mask(arrays["done"])
    valid[:warmup] = False
    if straight:
        cmd = arrays["command"]
        valid &= (cmd[..., 0] >= STRAIGHT_VX) & (np.abs(cmd[..., 2]) <= STRAIGHT_WZ)
    return valid


def gait_metrics(
    arrays: dict[str, np.ndarray], meta: dict[str, Any], valid: np.ndarray
) -> dict[str, Any]:
    """Per-policy gait summary over the masked steps."""
    names = meta["action_names"]
    valid = valid.copy()
    t_len, n = valid.shape

    contact = arrays["contact_found"] > 0  # (T, N, 2)
    fz = arrays["contact_force"][..., 2]
    rpy = _quat_to_rpy(arrays["root_quat"])
    foot_rpy = _quat_to_rpy(arrays["foot_quat"])  # (T, N, 2, 3)

    # Where the sole meets the ground. Every foot collision geom is a capsule running
    # heel to toe, so the geoms cannot localize contact; the sole's two ends can. The
    # end that sits lower in stance carries the load: toe above heel by more than
    # SOLE_FLAT_M is a heel stance, the reverse a toe stance, anything between flat.
    q = arrays["foot_quat"]
    heel = arrays["foot_pos"] + _quat_rotate(
        q, np.broadcast_to(SOLE_HEEL, q.shape[:-1] + (3,))
    )
    toe = arrays["foot_pos"] + _quat_rotate(
        q, np.broadcast_to(SOLE_TOE, q.shape[:-1] + (3,))
    )
    toe_minus_heel = toe[..., 2] - heel[..., 2]  # (T, N, 2), > 0 means toe up

    stance = contact & valid[..., None]
    swing = (~contact) & valid[..., None]

    # Step events: touchdown = contact begins. Step frequency per foot per env.
    touchdown = contact[1:] & ~contact[:-1] & valid[1:, :, None] & valid[:-1, :, None]
    valid_seconds = valid.sum(axis=0) * STEP_DT  # (N,)
    steps_per_env = touchdown.sum(axis=0).sum(axis=-1)  # both feet
    # Envs with under 2 s of measured steps give a cadence of 0 or 1 step over a
    # fraction of a second; they are dropped rather than averaged in.
    enough = valid_seconds >= 2.0
    cadence = steps_per_env[enough] / valid_seconds[enough]

    # Step length: forward displacement of the touching-down foot between its own
    # consecutive touchdowns, in the yaw frame of the base.
    yaw = rpy[..., 2]
    step_lengths: list[float] = []
    for foot in range(2):
        for env_id in range(n):
            idx = np.nonzero(touchdown[:, env_id, foot])[0] + 1
            if len(idx) < 2:
                continue
            p = arrays["foot_pos"][idx, env_id, foot, :2]
            d = np.diff(p, axis=0)
            h = yaw[idx[:-1], env_id]
            step_lengths.extend((d[:, 0] * np.cos(h) + d[:, 1] * np.sin(h)).tolist())

    # Stance and swing durations, from contact runs inside the valid window.
    def _runs(mask: np.ndarray) -> list[float]:
        out: list[float] = []
        for env_id in range(n):
            for foot in range(2):
                m = mask[:, env_id, foot].astype(np.int8)
                edges = np.diff(np.concatenate([[0], m, [0]]))
                starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
                out.extend(((ends - starts) * STEP_DT).tolist())
        return out

    stance_runs = _runs(stance)
    swing_runs = _runs(swing)

    both = (contact[..., 0] & contact[..., 1])[valid]
    neither = (~contact[..., 0] & ~contact[..., 1])[valid]

    foot_pitch_stance = foot_rpy[..., 1][stance]
    sole_dz_stance = toe_minus_heel[stance]

    fwd_speed = arrays["root_lin_vel_b"][..., 0][valid]
    cmd_speed = arrays["command"][..., 0][valid]

    def _q(values, qs=(5, 25, 50, 75, 95)):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return None
        return {f"p{q}": float(np.percentile(v, q)) for q in qs} | {
            "mean": float(v.mean()),
            "n": int(v.size),
        }

    joints = {}
    for side in ("left", "right"):
        for j in LEG_JOINTS:
            name = f"{side}_{j}_joint"
            k = names.index(name)
            pos = arrays["joint_pos"][..., k][valid]
            vel = arrays["joint_vel"][..., k][valid]
            joints[name] = {
                "pos": _q(pos, (1, 5, 50, 95, 99)),
                "range_p1_p99": float(np.percentile(pos, 99) - np.percentile(pos, 1)),
                "vel_abs": _q(np.abs(vel), (50, 95, 99)),
            }

    return {
        "valid_steps": int(valid.sum()),
        "base_height": _q(arrays["root_pos"][..., 2][valid]),
        "base_pitch_deg": _q(np.degrees(rpy[..., 1][valid])),
        "base_roll_deg": _q(np.degrees(rpy[..., 0][valid])),
        "forward_speed": _q(fwd_speed),
        "commanded_forward_speed": _q(cmd_speed),
        "cadence_steps_per_s": _q(cadence),
        "step_length_m": _q(step_lengths),
        "stance_s": _q(stance_runs),
        "swing_s": _q(swing_runs),
        "double_support_fraction": float(both.mean()),
        "flight_fraction": float(neither.mean()),
        "stance_fraction": float(stance.sum() / (2 * valid.sum())),
        "foot_pitch_in_stance_deg": _q(np.degrees(foot_pitch_stance)),
        "sole_toe_minus_heel_in_stance_m": _q(sole_dz_stance),
        "stance_class": {
            "heel": float((sole_dz_stance > SOLE_FLAT_M).mean()),
            "flat": float((np.abs(sole_dz_stance) <= SOLE_FLAT_M).mean()),
            "toe": float((sole_dz_stance < -SOLE_FLAT_M).mean()),
            "threshold_m": SOLE_FLAT_M,
        },
        "stance_class_by_foot": {
            side: {
                "heel": float(
                    (toe_minus_heel[..., f][stance[..., f]] > SOLE_FLAT_M).mean()
                ),
                "flat": float(
                    (
                        np.abs(toe_minus_heel[..., f][stance[..., f]]) <= SOLE_FLAT_M
                    ).mean()
                ),
                "toe": float(
                    (toe_minus_heel[..., f][stance[..., f]] < -SOLE_FLAT_M).mean()
                ),
                "sole_toe_minus_heel_m": _q(toe_minus_heel[..., f][stance[..., f]]),
            }
            for f, side in enumerate(("left", "right"))
        },
        "stance_normal_force_n": _q(np.abs(fz[stance])),
        "joints": joints,
    }


def box_metrics(
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any],
    box: dict[str, Any],
    valid: np.ndarray,
) -> dict[str, Any]:
    """Actions against the teacherbox a = b + c*tanh(x), per joint."""
    names = meta["action_names"]
    if list(box["joints"]) != list(names):
        raise ValueError("box joint order differs from the action order")
    b = np.asarray(box["b"])
    c = np.asarray(box["c"])
    a = arrays["action"][valid]  # (M, 29)
    u = (a - b) / c
    out = {}
    for k, name in enumerate(names):
        uk = u[:, k]
        out[name] = {
            "lo": float(b[k] - c[k]),
            "hi": float(b[k] + c[k]),
            "a_p1": float(np.percentile(a[:, k], 1)),
            "a_p50": float(np.percentile(a[:, k], 50)),
            "a_p99": float(np.percentile(a[:, k], 99)),
            "a_min": float(a[:, k].min()),
            "a_max": float(a[:, k].max()),
            "frac_below_box": float((uk < -1).mean()),
            "frac_above_box": float((uk > 1).mean()),
            "frac_u_below_-0.95": float((uk < -0.95).mean()),
            "frac_u_above_0.95": float((uk > 0.95).mean()),
        }
    return out


def summarize(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    box_source = json.loads((out_dir / f"{args.box_from}-meta.json").read_text())["box"]
    report: dict[str, Any] = {
        "box_from": args.box_from,
        "row": args.row,
        "warmup_steps": args.warmup,
        "straight_mask": {"vx_min": STRAIGHT_VX, "abs_wz_max": STRAIGHT_WZ},
        "policies": {},
    }
    for tag in args.tags:
        arrays, meta = load(out_dir, tag, args.row)
        report["policies"][tag] = {
            "checkpoint": meta["checkpoint"],
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "gait_straight": gait_metrics(
                arrays, meta, step_mask(arrays, args.warmup, straight=True)
            ),
            "gait_all": gait_metrics(arrays, meta, step_mask(arrays, args.warmup)),
            "box": box_metrics(
                arrays, meta, box_source, step_mask(arrays, args.warmup)
            ),
        }
    (out_dir / "gait-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[gait_probe] wrote {out_dir / 'gait-summary.json'}", flush=True)


# Keep historical function lookup paths for serialized references.
_quat_to_rpy.__module__ = "scaldp.analysis.gait_probe"
_quat_rotate.__module__ = "scaldp.analysis.gait_probe"
_valid_mask.__module__ = "scaldp.analysis.gait_probe"
load.__module__ = "scaldp.analysis.gait_probe"
step_mask.__module__ = "scaldp.analysis.gait_probe"
gait_metrics.__module__ = "scaldp.analysis.gait_probe"
box_metrics.__module__ = "scaldp.analysis.gait_probe"
summarize.__module__ = "scaldp.analysis.gait_probe"
