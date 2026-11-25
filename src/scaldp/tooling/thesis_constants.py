"""Export the code and config constants the thesis method figures draw (F15-F18).

The figures themselves live in `scaldp.reporting.thesis.method_figures`, which may not
import config, policy or supervision code (configs/architecture/concerns.json). This
module sits on the other side of that boundary: it resolves a campaign leaf config,
builds the objects the trainer builds, and writes their numbers to one JSON record
(`thesis-constants/v1`). The record names every source file with its sha256, so a
figure can say exactly which code and config it shows.

    python scripts/thesis_constants.py --out reports/thesis-figures/constants.json

Scope: read-only export of resolved constants; constructs an untrained actor only to
read its schedule.
Non-goals: No training, no run data, no evaluation results.
Shapes: one record per figure; per-step vectors have length `diffusion.steps`.
Dtype/device: CPU; float64 for every derived coefficient.
RNG: none drawn (the actor is built under a fixed seed so construction is repeatable).
Gradients: none; every tensor is read under no_grad.
State identity: no checkpoint is read or written.
Configuration: `--config`, default the final mixed TruDi KD leaf below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "thesis-constants/v1"
ROOT = Path(__file__).resolve().parents[3]
# Every final mixed TruDi leaf shares the diffusion block; this one also carries the
# guided-KD margins (eta_min, a_min, delta) the student's snapshot guard applies.
DEFAULT_CONFIG = "configs/trudi/final_go2_depth_mixed_trudi_kd1.yaml"
DIFFUSION_MODULE = "src/scaldp/policies/diffusion.py"
TARGETS_MODULE = "src/scaldp/supervision/denoising_targets.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source(root: Path, relative: str) -> dict[str, str]:
    return {"path": relative, "sha256": _sha256(root / relative)}


def _config_chain(root: Path, leaf: str) -> list[str]:
    """The leaf, its `extends` parents and the shared block, as repo-relative paths."""
    import yaml

    from scaldp.config import default_shared_path

    chain, current = [], (root / leaf).resolve()
    while True:
        chain.append(current.relative_to(root).as_posix())
        parent = (yaml.safe_load(current.read_text(encoding="utf-8")) or {}).get(
            "extends"
        )
        if not parent:
            break
        current = (current.parent / parent).resolve()
    shared = default_shared_path(root / leaf).resolve()
    chain.append(shared.relative_to(root).as_posix())
    return chain


def trudi_chain(config: dict[str, Any]) -> dict[str, Any]:
    """F15: the 8-step TruDi chain as the trainer builds it, at initialisation.

    The actor gives eta per sampler step (noise -> clean, `code step`); the KD
    snapshot (`snapshot_schedule`) reverses it into the clean -> noisy corruption
    chain r = 1..N with kappa_r = 1 - eta_r / v_rho, d_r = 2 eta_r, K_r and V_r.
    Both are the objects training uses, so the figure cannot drift from the code.
    """
    import torch

    from scaldp.policies.diffusion import CANONICAL_DT_FACTORS, DiffusionActor
    from scaldp.supervision.denoising_targets import snapshot_schedule

    diffusion = config["diffusion"]
    guided = config.get("guided_distillation") or {}
    steps = int(diffusion["steps"])
    initial_std = float(diffusion["initial_std"])
    factors = tuple(float(x) for x in diffusion["dt_factors"])
    torch.manual_seed(0)
    actor = DiffusionActor(
        observation_dim=1,
        action_dim=12,
        steps=steps,
        initial_std=initial_std,
        width=8,
        layers=1,
        dt_base=float(diffusion["dt_base"]),
        dt_factors=factors,
        friction_init=float(diffusion["friction"]),
        eta_max_fraction=diffusion.get("eta_max_fraction"),
        eta_min=diffusion.get("eta_min"),
    )
    with torch.no_grad():
        eta_code = actor.schedule_snapshot().eta.double()
        raw_code = actor.unclamped_eta().double()
    prior_variance = initial_std**2
    schedule = snapshot_schedule(
        eta_code,
        prior_variance=prior_variance,
        eta_min=float(guided.get("eta_min", 1e-4)),
        a_min=float(guided.get("a_min", 0.8)),
    )
    # Every joint carries the same friction at init, so one column is the chain.
    column = lambda t: [float(v) for v in t[:, 0].tolist()]  # noqa: E731
    bounds = actor.eta_bounds
    return {
        "steps": steps,
        "initial_std": initial_std,
        "prior_variance": prior_variance,
        "dt_base": float(diffusion["dt_base"]),
        "dt_factors": list(factors),
        "dt_factors_are_canonical": factors == tuple(CANONICAL_DT_FACTORS),
        "friction": float(diffusion["friction"]),
        "learn_friction": bool(diffusion.get("learn_friction", False)),
        "eta_bounds": list(bounds) if bounds is not None else None,
        "eta_clamp_active": bool((raw_code != eta_code).any().item()),
        "a_min": float(guided.get("a_min", 0.8)),
        "eta_by_code_step": column(eta_code),
        "r": list(range(1, steps + 1)),
        "eta": column(schedule.eta),
        "kappa": column(schedule.a),
        "d": column(schedule.variance),
        "K": column(schedule.cumulative_signal),
        "V": column(schedule.cumulative_variance),
    }


FAMILIES = ("stairs", "slopes", "rough", "waves")


def action_box(config: dict[str, Any], root: Path) -> tuple[dict[str, Any], list[str]]:
    """F16: the Go2 action box, its per-expert demand and the projection margin delta.

    Reads the box record the leaf pins by sha256 and the eight archived measurement
    reports it names, then re-derives every edge with the ratified rule (pool min p1 /
    max p99, widen by margin * width, floor at +-floor, cap at ctrlrange). The same
    arithmetic as `scripts/check_go2_action_boxes.py`; a record that does not
    rederive raises rather than draws. Returns the block and the files it read.
    """
    reference = config["diffusion"]["action_bounds"]
    record_path = reference["record"]
    if _sha256(root / record_path) != reference["sha256"]:
        raise ValueError(f"action-box record hash differs from the leaf: {record_path}")
    record = json.loads((root / record_path).read_text(encoding="utf-8"))
    joints = record["action_bounds"]["joints"]
    rule, cap = record["rule"], record["ctrlrange"]
    measurements, pooled = [], {}
    for name, digest in record["measurement_archive"].items():
        if _sha256(root / name) != digest:
            raise ValueError(f"measurement archive hash differs: {name}")
        report = json.loads((root / name).read_text(encoding="utf-8"))
        family = next(
            f
            for f, expert in record["experts"].items()
            if expert["task_id"] == report["task_id_as_trained"]
        )
        entries = report["per_joint"]
        if [entry["joint"] for entry in entries] != joints:
            raise ValueError(f"measurement joint order differs: {name}")
        measurements.append(
            {
                "family": family,
                "condition": report["condition"],
                "p1": [float(entry["p1"]) for entry in entries],
                "p99": [float(entry["p99"]) for entry in entries],
            }
        )
        for entry in entries:
            lo, hi = float(entry["p1"]), float(entry["p99"])
            previous = pooled.get(entry["joint"], (lo, hi))
            pooled[entry["joint"]] = [min(lo, previous[0]), max(hi, previous[1])]
    if pooled != record["demand"]:
        raise ValueError("pooled archived demand differs from the box record")
    lower, upper, cap_binds, floor_binds = [], [], [], []
    for i, joint in enumerate(joints):
        lo, hi = pooled[joint]
        width = hi - lo
        widened_lo, widened_hi = (
            lo - rule["margin"] * width,
            hi + rule["margin"] * width,
        )
        floored_lo = min(widened_lo, -rule["floor"])
        floored_hi = max(widened_hi, rule["floor"])
        lower.append(max(floored_lo, cap["lower"][i]))
        upper.append(min(floored_hi, cap["upper"][i]))
        cap_binds.append([floored_lo < cap["lower"][i], floored_hi > cap["upper"][i]])
        floor_binds.append([widened_lo > -rule["floor"], widened_hi < rule["floor"]])
    b = [(lo + hi) / 2 for lo, hi in zip(lower, upper)]
    c = [(hi - lo) / 2 for lo, hi in zip(lower, upper)]
    if b != record["action_bounds"]["b"] or c != record["action_bounds"]["c"]:
        raise ValueError("box does not rederive from the archived measurements")
    families = sorted({m["family"] for m in measurements}, key=FAMILIES.index)
    block = {
        "id": record["id"],
        "record": record_path,
        "joints": joints,
        "families": families,
        "conditions": record["protocol"]["conditions"],
        "measurements": measurements,
        "demand": [pooled[joint] for joint in joints],
        "rule": rule,
        "lower": lower,
        "upper": upper,
        "b": b,
        "c": c,
        "ctrlrange": {"lower": cap["lower"], "upper": cap["upper"]},
        "cap_binds": cap_binds,
        "floor_binds": floor_binds,
        "delta": float(config["guided_distillation"]["delta"]),
        "units": "policy action units (raw PPO means, unclipped)",
    }
    return block, [record_path, *record["measurement_archive"]]


# The two Go2 height-scan patterns as Ch4 §4.7 states them (base frame, metres, x
# forward, y left, yaw-aligned). The native patterns live in the unitree_rl_mjlab
# submodule; scaldp pins only their ray counts, which `check` holds them to.
TEACHER_SCAN = {"x": [-0.8, 2.2], "y": [-0.5, 0.5], "resolution": 0.1}
CRITIC_SCAN = {"x": [-0.8, 2.2], "y": [-1.5, 1.5], "resolution": 0.1}
# Ch4 §4.7: "cover ground about 0.5-2.1 m ahead". Checked against the pose below.
STATED_CAMERA_GROUND = [0.5, 2.1]
CAMERA_GROUND_TOLERANCE = 0.1
# The Go2 base height sets where the camera rays meet flat ground. scaldp does not pin
# it (the robot constants live in the unitree_rl_mjlab submodule), so the default is
# upstream's Go2 initial base position, Chris's chosen reference (2026-11-04). It is
# the spawn height of the nominal standing pose, not a measured gait average.
DEFAULT_BASE_HEIGHT = 0.32
BASE_HEIGHT_SOURCE = (
    "unitreerobotics/unitree_rl_mjlab@1425b15f73bd4095f0df53709d7c389c3eb9e790: "
    "src/assets/robots/unitree_go2/go2_constants.py:74, INIT_STATE pos z = 0.32 m"
)


def _rays(pattern: dict[str, Any]) -> int:
    count = [
        round((high - low) / pattern["resolution"]) + 1
        for low, high in (pattern["x"], pattern["y"])
    ]
    return count[0] * count[1]


def camera_ground_footprint(
    perception: dict[str, Any], camera_shape: list[int], base_height: float
) -> dict[str, Any]:
    """Where the depth camera's frustum corners meet flat ground, in the base frame.

    MuJoCo cameras look along their local -z with +y up; the quaternion is
    (w, x, y, z) in the parent body frame. The base sits `base_height` above
    flat ground with zero roll and pitch.
    """
    import numpy as np

    w, x, y, z = (float(v) for v in perception["quat"])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    forward = rotation @ np.array([0.0, 0.0, -1.0])
    up = rotation @ np.array([0.0, 1.0, 0.0])
    right = rotation @ np.array([1.0, 0.0, 0.0])
    _, height_px, width_px = camera_shape
    tan_y = math.tan(math.radians(float(perception["fovy"])) / 2)
    tan_x = tan_y * width_px / height_px
    origin = np.asarray(perception["pos"], dtype=float) + np.array(
        [0.0, 0.0, base_height]
    )
    corners, lengths = [], []
    # near-right, near-left, far-left, far-right: a closed trapezoid in that order
    for sign_y, sign_x in ((-1, 1), (-1, -1), (1, -1), (1, 1)):
        ray = forward + sign_y * tan_y * up + sign_x * tan_x * right
        if ray[2] >= 0:
            raise ValueError("a frustum corner ray never meets the ground")
        t = -origin[2] / ray[2]
        point = origin + t * ray
        corners.append([float(point[0]), float(point[1])])
        lengths.append(float(t * np.linalg.norm(ray)))
    return {
        "base_height": base_height,
        "mount": [float(v) for v in perception["pos"]],
        "pitch_down_deg": math.degrees(math.asin(-forward[2])),
        "fovy_deg": float(perception["fovy"]),
        "fovx_deg": math.degrees(2 * math.atan(tan_x)),
        "near_far_m": [float(perception["near"]), float(perception["far"])],
        "corners": corners,
        "ray_lengths": lengths,
        "ground_x": [min(c[0] for c in corners), max(c[0] for c in corners)],
    }


def observation_footprints(
    config: dict[str, Any], base_height: float
) -> dict[str, Any]:
    """F17: the teacher scan, the critic forward scan and the camera ground footprint."""
    contract = config["contract"]
    return {
        "frame": "base, yaw-aligned; x forward, y left; metres",
        "teacher_scan": {**TEACHER_SCAN, "rays": _rays(TEACHER_SCAN)},
        "critic_scan": {**CRITIC_SCAN, "rays": _rays(CRITIC_SCAN)},
        "pattern_source": "thesis Ch4 §4.7; native patterns in the unitree_rl_mjlab "
        "submodule (not read by this exporter)",
        "contract": {
            key: contract[key]
            for key in (
                "actor_observation_dim",
                "teacher_kind",
                "teacher_observation_dim",
                "forward_scan_rays",
                "camera_shape",
            )
        },
        "camera": camera_ground_footprint(
            config["perception"], contract["camera_shape"], base_height
        ),
        "base_height_source": BASE_HEIGHT_SOURCE
        if base_height == DEFAULT_BASE_HEIGHT
        else "--base-height override",
        "stated_camera_ground": STATED_CAMERA_GROUND,
    }


def build(
    root: Path = ROOT,
    config_path: str = DEFAULT_CONFIG,
    base_height: float = DEFAULT_BASE_HEIGHT,
) -> dict[str, Any]:
    from scaldp.config import load_config_mapping

    config = load_config_mapping(root / config_path)
    chain = _config_chain(root, config_path)
    box, box_files = action_box(config, root)
    return {
        "schema_version": SCHEMA,
        "config": config_path,
        "sources": [_source(root, path) for path in chain]
        + [_source(root, DIFFUSION_MODULE), _source(root, TARGETS_MODULE)]
        + [_source(root, path) for path in box_files],
        "trudi_chain": trudi_chain(config),
        "action_box": box,
        "observation_footprints": observation_footprints(config, base_height),
    }


def check(record: dict[str, Any], tolerance: float = 1e-12) -> list[str]:
    """The P1, P2 and P3 checks, recomputed independently; returns failures."""
    failures = []
    chain = record["trudi_chain"]
    v_prev, k_prev = 0.0, 1.0
    for r, eta, kappa, d, big_k, big_v in zip(
        chain["r"], chain["eta"], chain["kappa"], chain["d"], chain["K"], chain["V"]
    ):
        if not math.isclose(
            kappa, 1.0 - eta / chain["prior_variance"], abs_tol=tolerance
        ):
            failures.append(f"r={r}: kappa != 1 - eta / v_rho")
        if not math.isclose(d, 2.0 * eta, abs_tol=tolerance):
            failures.append(f"r={r}: d != 2 eta")
        v_prev = kappa**2 * v_prev + d
        k_prev = k_prev * kappa
        if abs(big_v - v_prev) > tolerance:
            failures.append(f"r={r}: V {big_v!r} != recursion {v_prev!r}")
        if abs(big_k - k_prev) > tolerance:
            failures.append(f"r={r}: K {big_k!r} != product {k_prev!r}")
        if kappa < 0.8:
            failures.append(f"r={r}: kappa {kappa} < 0.8")
    box = record.get("action_box")
    if box is not None:
        for joint, lo, hi, b, c in zip(
            box["joints"], box["lower"], box["upper"], box["b"], box["c"]
        ):
            # Exact: the edges the figure draws are the ones b and c came from.
            if (lo + hi) / 2 != b or (hi - lo) / 2 != c:
                failures.append(f"{joint}: drawn edges do not give b, c exactly")
    footprints = record.get("observation_footprints")
    if footprints is not None:
        contract, camera = footprints["contract"], footprints["camera"]
        scan_rays = (
            contract["teacher_observation_dim"] - contract["actor_observation_dim"]
        )
        if footprints["teacher_scan"]["rays"] != scan_rays:
            failures.append(
                f"teacher scan grid has {footprints['teacher_scan']['rays']} rays; "
                f"the contract leaves {scan_rays}"
            )
        if footprints["critic_scan"]["rays"] != contract["forward_scan_rays"]:
            failures.append(
                "critic scan grid does not match contract forward_scan_rays"
            )
        for edge, stated in zip(camera["ground_x"], footprints["stated_camera_ground"]):
            if abs(edge - stated) > CAMERA_GROUND_TOLERANCE:
                failures.append(
                    f"camera ground edge {edge:.3f} m is not within "
                    f"{CAMERA_GROUND_TOLERANCE} m of the stated {stated} m"
                )
        if max(camera["ray_lengths"]) > camera["near_far_m"][1]:
            failures.append("a footprint corner lies beyond the depth far clamp")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--base-height",
        type=float,
        default=DEFAULT_BASE_HEIGHT,
        help="Go2 base height above flat ground for the camera footprint (m); "
        "default: upstream unitree_rl_mjlab Go2 INIT_STATE z",
    )
    args = parser.parse_args(argv)
    record = build(args.root.resolve(), args.config, args.base_height)
    failures = check(record)
    for failure in failures:
        print(f"check failed: {failure}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out} ({'checks OK' if not failures else 'CHECKS FAILED'})")
    return 1 if failures else 0
