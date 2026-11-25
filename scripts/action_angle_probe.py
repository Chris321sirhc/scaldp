#!/usr/bin/env python3
"""Interactive and batch action-to-angle probe for the 29-DoF G1.

This is deliberately a script, rather than an env/config change.  It builds a
deep-copied play configuration, removes disturbances and pins the root state
after every simulator step.  The pin is stronger than merely zeroing velocity:
the base cannot walk away while a joint is held under gravity.

The public, simulator-free pieces (``raw_action``, ``command_delta``,
``target_angle``, and ``settled``) are useful to tests and to future action
sources.  A source only needs to implement
``__call__(joint, raw) -> Sequence[float]``; teacher,
student, and wider-box sources can therefore share the same driver.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

ACTION_DIM = 29
RAW_VALUES = tuple(round(-1.0 + 0.1 * i, 1) for i in range(21))


class RawActionSource(Protocol):
    def __call__(self, joint: int, raw: float) -> Sequence[float]: ...


def raw_action(joint: int, value: float, *, dimension: int = ACTION_DIM) -> list[float]:
    """Return one sparse raw action, validating the slider contract."""
    if not 0 <= joint < dimension:
        raise IndexError(f"joint {joint} outside 0..{dimension - 1}")
    if not -1.0 <= value <= 1.0:
        raise ValueError("the inspector slider is limited to [-1, 1]")
    action = [0.0] * dimension
    action[joint] = float(value)
    return action


def command_delta(scale: float, raw: float) -> float:
    """Return the action-induced angle change: ``scale * raw``."""
    return float(scale) * float(raw)


def target_angle(q0: float, scale: float, raw: float) -> float:
    """Return the absolute joint target: ``q0 + scale * raw``."""
    return float(q0) + command_delta(scale, raw)


def soft_limit_margins(angle: float, limits: Sequence[float]) -> tuple[float, float]:
    """Distance to lower and upper soft limits (positive means inside)."""
    lower, upper = float(limits[0]), float(limits[1])
    return angle - lower, upper - angle


def settled(
    positions: Sequence[float], velocity_history: Sequence[Sequence[float]], *,
    tolerance: float, velocity_tolerance: float, stable_samples: int = 4,
) -> bool:
    """Convergence criterion used by both inspector and sweep.

    Every one of the last ``stable_samples`` transitions must have a small
    position change and small velocity.  Requiring four consecutive samples
    avoids declaring settlement on one quiet frame.
    """
    if stable_samples < 1 or len(positions) < stable_samples + 1:
        return False
    if len(velocity_history) < stable_samples:
        return False
    return all(
        abs(float(positions[index]) - float(positions[index - 1])) <= tolerance
        and all(abs(float(v)) <= velocity_tolerance for v in velocity_history[index - 1])
        for index in range(len(positions) - stable_samples, len(positions))
    )


def limit_status(target: float, reached: float, limits: Sequence[float], *, epsilon: float = 1e-5) -> str:
    """Name a soft-limit contact explicitly for readouts and video overlays."""
    lower, upper = float(limits[0]), float(limits[1])
    if target < lower - epsilon or target > upper + epsilon or reached < lower - epsilon or reached > upper + epsilon:
        return "PAST LIMIT"
    if target <= lower + epsilon or target >= upper - epsilon or reached <= lower + epsilon or reached >= upper - epsilon:
        return "AT LIMIT"
    return "inside limits"


# Past each ctrlrange endpoint the probe pushes this many further action units, to show
# that more setpoint buys no more torque.
BEYOND_CTRLRANGE_UNITS = 2.0


def endpoint_demands(q0: float, scale: float, hard: Sequence[float], soft: Sequence[float],
                     ctrl: Sequence[float], *, beyond: float = BEYOND_CTRLRANGE_UNITS) -> list[tuple[str, float]]:
    """Raw actions that put one joint's target on each boundary of its action box.

    Per side, outward: the soft limit (the `rom` box endpoint), the hard MJCF stop, halfway
    from the stop to mjlab's informational ctrlrange, the ctrlrange endpoint itself, and
    `beyond` action units past it. Angles are absolute radians; the raw action is
    ``(angle - q0) / scale``, the inverse of ``target_angle``.
    """
    def raw(angle: float) -> float:
        return (float(angle) - float(q0)) / float(scale)

    demands: list[tuple[str, float]] = []
    for side, index, sign in (("lower", 0, -1.0), ("upper", 1, 1.0)):
        hard_raw, ctrl_raw = raw(hard[index]), raw(ctrl[index])
        demands += [
            (f"rom_{side}", raw(soft[index])),
            (f"hard_{side}", hard_raw),
            (f"mid_{side}", 0.5 * (hard_raw + ctrl_raw)),
            (f"ctrlrange_{side}", ctrl_raw),
            (f"beyond_{side}", ctrl_raw + sign * beyond),
        ]
    return demands


def hard_limit_margins(angle: float, hard: Sequence[float]) -> tuple[float, float]:
    """Distance to the lower and upper hard stops (negative means past the stop)."""
    return float(angle) - float(hard[0]), float(hard[1]) - float(angle)


def zero_velocity_force(stiffness: float, effort_limit: float, target: float, position: float) -> float:
    """What mjlab's position actuator should produce at rest: ``clamp(kp * (target - pos))``."""
    force = float(stiffness) * (float(target) - float(position))
    return max(-float(effort_limit), min(float(effort_limit), force))


@dataclass(frozen=True)
class ProbeGeometry:
    names: tuple[str, ...]
    q0: tuple[float, ...]
    scale: tuple[float, ...]
    soft_limits: tuple[tuple[float, float], ...]

    def command_delta(self, joint: int, raw: float) -> float:
        return command_delta(self.scale[joint], raw)

    def target_angle(self, joint: int, raw: float) -> float:
        return target_angle(self.q0[joint], self.scale[joint], raw)


class ConstantRawSource:
    """Generic constant source; useful for an arbitrary teacher demand."""

    def __init__(self, action: Sequence[float]):
        if len(action) != ACTION_DIM:
            raise ValueError(f"expected {ACTION_DIM} action values")
        self.action = tuple(float(value) for value in action)

    def __call__(self, joint: int, raw: float) -> Sequence[float]:
        # Deliberately do not clip or rewrite the vector.  This is the escape
        # hatch for a PPO teacher demand such as knee=3.33.
        return self.action


def action_from_source(source: RawActionSource, joint: int, raw: float) -> list[float]:
    """Materialise and validate any source without imposing a ±1 clip."""
    action = [float(value) for value in source(joint, raw)]
    if len(action) != ACTION_DIM:
        raise ValueError(f"action source returned {len(action)} values, expected {ACTION_DIM}")
    return action


def _tensor_values(value) -> tuple[float, ...]:
    if hasattr(value, "detach"):
        value = value.detach().reshape(-1).cpu().tolist()
    return tuple(float(item) for item in value)


def geometry_from_env(env) -> ProbeGeometry:
    """Read action order, offset, scale, and soft limits from the live env."""
    node = env
    manager = None
    while node is not None:
        manager = getattr(node, "action_manager", None)
        if manager is not None:
            break
        node = getattr(node, "env", None)
    if manager is None:
        raise RuntimeError("no action manager behind the env wrapper")
    term = manager.get_term("joint_pos")
    names = tuple(getattr(term, "_target_names", ()))
    scale = _tensor_values(term.scale)
    offset = _tensor_values(term.offset)
    robot = env.env.scene["robot"]
    limits = robot.data.soft_joint_pos_limits[0].detach().cpu().tolist()
    if len(names) != ACTION_DIM or len(scale) != ACTION_DIM:
        raise RuntimeError("the probe requires the 29-joint G1 action contract")
    soft_limits = tuple((float(row[0]), float(row[1])) for row in limits)
    return ProbeGeometry(names, offset, scale, soft_limits)


class FixedBasePin:
    """Restore the reset root pose and zero root velocity after each step."""

    def __init__(self, env):
        import torch

        self.robot = env.env.scene["robot"]
        self.state = torch.cat(
            (self.robot.data.root_link_pose_w, self.robot.data.root_link_vel_w), dim=-1
        ).detach().clone()

    def apply(self) -> None:
        state = self.state.clone()
        state[:, 7:] = 0.0
        self.robot.write_root_state_to_sim(state)
        self.robot.clear_state()


def copied_probe_config(task: str):
    """Load a play config and mutate only this script's private copy."""
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = copy.deepcopy(load_env_cfg(task, play=True))
    cfg.scene.num_envs = 1
    # Stationary means no random pushes, no command resampling, and no curriculum.
    cfg.events = {}
    cfg.curriculum = {}
    twist = cfg.commands.get("twist")
    if twist is not None:
        twist.resampling_time_range = (1.0e9, 1.0e9)
        twist.heading_command = False
        twist.ranges.heading = None
        twist.rel_standing_envs = 0.0
        twist.ranges.lin_vel_x = (0.0, 0.0)
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.ranges.ang_vel_z = (0.0, 0.0)
    return cfg


def settle_hold(env, action, pin: FixedBasePin, joint: int, *, tolerance: float, velocity_tolerance: float, max_steps: int) -> tuple[float, int, bool]:
    """Hold until convergence or the explicit maximum, returning angle/steps/status."""
    positions: list[float] = []
    velocity_history: list[list[float]] = []
    for step in range(1, max_steps + 1):
        env.step(action)
        pin.apply()
        robot = env.env.scene["robot"]
        pos = float(robot.data.joint_pos[0, joint].detach().cpu())
        vel = robot.data.joint_vel[0].detach().cpu().tolist()
        positions.append(pos)
        velocity_history.append(vel)
        if settled(positions, velocity_history, tolerance=tolerance, velocity_tolerance=velocity_tolerance):
            return pos, step, True
    return positions[-1], max_steps, False


def record_probe_clip(env, action, output: Path, *, steps: int, fps: int = 30,
                      pin: FixedBasePin | None = None,
                      overlay: Callable[[], tuple[str, ...]] | None = None) -> Path:
    """Record a held probe using the repository's RGB/video helper path."""
    import imageio.v2 as imageio
    import numpy as np
    from scaldp.media.video import _render_rgb

    output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(output, fps=fps, macro_block_size=1) as writer:
        for _ in range(steps):
            frame = np.asarray(_render_rgb(env, np))
            if overlay is not None:
                from scaldp.media.video import _burn_deployment_label
                frame = _burn_deployment_label(frame, overlay())
            writer.append_data(frame)
            env.step(action)
            if pin is not None:
                pin.apply()
    return output


class _InspectorEnv:
    """Small adapter that makes Viser's loop truly kinematic in kinematic mode."""

    def __init__(self, env, pin: FixedBasePin, geometry: ProbeGeometry):
        self.env, self.pin, self.geometry = env, pin, geometry
        self.kinematic = True
        self.observation = None
        self.joint = 0
        self.action = [0.0] * ACTION_DIM
        self.tolerance = 1e-4
        self.velocity_tolerance = 2e-3
        self.max_steps = 300
        self.positions: list[float] = []
        self.velocity_history: list[list[float]] = []
        self.settle_status = "KINEMATIC"
        self.hold_steps = 0
        self.refresh: Callable[[], None] | None = None

    def restart_probe(self) -> None:
        """Start a fresh settle window for the currently selected probe."""
        self.positions.clear()
        self.velocity_history.clear()
        self.hold_steps = 0
        self.settle_status = "KINEMATIC" if self.kinematic else "SETTLING"

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        self.observation = self.env.reset(*args, **kwargs)
        return self.observation

    def step(self, action):
        if not self.kinematic:
            if self.hold_steps >= self.max_steps:
                self.settle_status = "MAX HOLD"
                self.pin.apply()
                if self.refresh is not None:
                    self.refresh()
                return self.observation, 0.0, 0.0, False, False, {}
            result = self.env.step(action)
            self.pin.apply()
            self.observation = result[0]
            self.hold_steps += 1
            robot = self.env.env.scene["robot"]
            self.positions.append(float(robot.data.joint_pos[0, self.joint].detach().cpu()))
            self.velocity_history.append(robot.data.joint_vel[0].detach().cpu().tolist())
            self.positions = self.positions[-16:]
            self.velocity_history = self.velocity_history[-16:]
            self.settle_status = "SETTLED" if settled(
                self.positions, self.velocity_history,
                tolerance=self.tolerance, velocity_tolerance=self.velocity_tolerance,
            ) else ("MAX HOLD" if self.hold_steps >= self.max_steps else "SETTLING")
            if self.refresh is not None:
                self.refresh()
            return result
        robot = self.env.env.scene["robot"]
        target = [target_angle(q0, scale, float(value))
                  for q0, scale, value in zip(self.geometry.q0, self.geometry.scale, action[0])]
        # The Viser viewer still redraws, but this branch never advances physics.
        import torch
        positions = torch.tensor(
            [target], device=robot.data.joint_pos.device, dtype=robot.data.joint_pos.dtype
        )
        robot.write_joint_state_to_sim(positions, torch.zeros_like(positions))
        self.pin.apply()
        self.hold_steps = 0
        self.settle_status = "KINEMATIC"
        return self.observation, 0.0, 0.0, False, False, {}


def inspect(args: argparse.Namespace) -> None:
    """Launch the Viser inspector; callbacks own all interaction state."""
    import torch
    import viser
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.viewer import ViserPlayViewer

    cfg = copied_probe_config(args.task)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=args.device, render_mode=None), clip_actions=None)
    env.reset()
    geometry = geometry_from_env(env)
    pin = FixedBasePin(env)
    runtime = _InspectorEnv(env, pin, geometry)
    runtime.reset()
    # The probe owns its controls and keeps locomotion commands at zero.  Skip
    # mjlab's velocity joystick: its GUI requires a non-zero command range.
    env.env.command_manager.get_term("twist").create_gui = lambda *_args, **_kwargs: None
    server = viser.ViserServer(port=args.port)
    selected = server.gui.add_dropdown("Joint", options=geometry.names, initial_value=geometry.names[0])
    slider = server.gui.add_slider("Raw action", min=-1.0, max=1.0, step=0.1, initial_value=0.0)
    mode = server.gui.add_dropdown("Mode", options=("Kinematic", "Physics-settle"), initial_value="Kinematic")
    readout = server.gui.add_markdown("")
    record = server.gui.add_button("Record current probe")
    current = [0.0] * ACTION_DIM

    def refresh() -> None:
        joint = geometry.names.index(selected.value)
        current[:] = raw_action(joint, float(slider.value))
        runtime.joint = joint
        runtime.action = list(current)
        delta = geometry.command_delta(joint, float(slider.value))
        target = geometry.target_angle(joint, float(slider.value))
        reached = float(env.env.scene["robot"].data.joint_pos[0, joint].detach().cpu())
        low, high = soft_limit_margins(target, geometry.soft_limits[joint])
        status = limit_status(target, reached, geometry.soft_limits[joint])
        readout.content = (
            f"**{selected.value}** — raw `{slider.value:+.1f}` — command delta `{delta:+.4f}` rad  \n"
            f"target angle `{target:+.4f}` rad  \n"
            f"reached angle `{reached:+.4f}` rad — `{status}`  \n"
            f"soft margin: lower `{low:+.4f}` / upper `{high:+.4f}` rad  \n"
            f"mode: **{mode.value}** — settle: `{runtime.settle_status}` "
            f"after `{runtime.hold_steps}` steps — wrapper: `clip_actions=None`"
        )

    runtime.refresh = refresh

    @selected.on_update
    def _(_event):
        runtime.restart_probe()
        refresh()

    @slider.on_update
    def _(_event):
        runtime.restart_probe()
        refresh()

    @mode.on_update
    def _(_event):
        runtime.kinematic = mode.value == "Kinematic"
        runtime.restart_probe()
        refresh()

    @record.on_click
    def _(_event):
        path = inspector_record_path(
            Path(args.output), geometry.names[runtime.joint], float(slider.value), str(mode.value)
        )
        action = torch.tensor([current], device=args.device)
        def clip_overlay() -> tuple[str, ...]:
            joint = runtime.joint
            reached = float(env.env.scene["robot"].data.joint_pos[0, joint].detach().cpu())
            delta = geometry.command_delta(joint, float(slider.value))
            target = geometry.target_angle(joint, float(slider.value))
            return (
                f"joint {geometry.names[joint]}",
                f"raw {float(slider.value):+.1f}",
                f"command delta {delta:+.4f} rad",
                f"target angle {target:+.4f} rad",
                f"reached {reached:+.4f} rad",
                f"status {limit_status(target, reached, geometry.soft_limits[joint])}",
                f"settle {runtime.settle_status} steps {runtime.hold_steps}",
            )
        record_probe_clip(runtime, action, path, steps=args.record_steps, pin=pin, overlay=clip_overlay)
        readout.content += f"  \nrecorded `{path}`"

    refresh()
    print(f"Viser: http://localhost:{args.port}; checkpoint-independent raw-action inspector")
    try:
        ViserPlayViewer(runtime, lambda _obs: torch.tensor([current], device=args.device), viser_server=server).run()
    finally:
        env.close()


def _row(geometry: ProbeGeometry, joint: int, raw: float, reached: float, settled_ok: bool, steps: int,
         *, source: str, teacher_demand: bool, clip_path: str) -> dict:
    delta = geometry.command_delta(joint, raw)
    target = geometry.target_angle(joint, raw)
    lower, upper = soft_limit_margins(target, geometry.soft_limits[joint])
    return {"joint": geometry.names[joint], "joint_index": joint, "raw": raw,
            "command_delta_rad": delta, "target_angle_rad": target, "reached_rad": reached,
            "lower_soft_margin_rad": lower, "upper_soft_margin_rad": upper,
            "limit_status": limit_status(target, reached, geometry.soft_limits[joint]),
            "source": source, "teacher_demand": teacher_demand,
            "settled": settled_ok, "hold_steps": steps, "clip_path": clip_path}


def _safe_teacher_joints(geometry: ProbeGeometry) -> dict[int, float]:
    """Map the measured stairs p99 demands only onto exact knee joint names."""
    demands = {"left_knee_joint": 3.33, "right_knee_joint": 3.37}
    mapped = {geometry.names.index(name): raw for name, raw in demands.items() if name in geometry.names}
    if "left_knee_joint" not in geometry.names:
        raise RuntimeError(f"cannot safely map required teacher demand; joints={geometry.names}")
    return mapped


def _clip_name(output: Path, joint: int, name: str) -> Path:
    safe = "".join(character if character.isalnum() else "_" for character in name)
    return output / f"joint-{joint:02d}-{safe}.mp4"


def inspector_record_path(output: Path, joint: str, raw: float, mode: str) -> Path:
    """Return a non-overwriting, readable filename for one inspector recording."""
    safe_joint = "".join(character if character.isalnum() else "_" for character in joint)
    safe_mode = "".join(character if character.isalnum() else "_" for character in mode.lower())
    raw_tag = f"{abs(raw):.1f}".replace(".", "p")
    raw_sign = "plus" if raw >= 0 else "minus"
    stem = f"viser-{safe_joint}-raw-{raw_sign}{raw_tag}-{safe_mode}"
    candidate = output / f"{stem}.mp4"
    suffix = 2
    while candidate.exists():
        candidate = output / f"{stem}-{suffix:02d}.mp4"
        suffix += 1
    return candidate


def sweep(args: argparse.Namespace) -> Path:
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from scaldp.media.video import _burn_deployment_label, _render_rgb

    cfg = copied_probe_config(args.task)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=args.device, render_mode="rgb_array"), clip_actions=None)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        env.reset()
        geometry = geometry_from_env(env)
        pin = FixedBasePin(env)
        teacher_joints = _safe_teacher_joints(geometry)
        rows: list[dict] = []
        for joint in range(ACTION_DIM):
            clip_path = _clip_name(output, joint, geometry.names[joint])
            clip_path.parent.mkdir(parents=True, exist_ok=True)
            demands = [(raw, "slider", False) for raw in RAW_VALUES]
            if joint in teacher_joints:
                demands.append((teacher_joints[joint], "teacher_stairs_p99", True))
            with imageio.get_writer(clip_path, fps=args.fps, macro_block_size=1) as writer:
                for raw, source, teacher_demand in demands:
                    values = raw_action(joint, raw) if not teacher_demand else [0.0] * ACTION_DIM
                    if teacher_demand:
                        values[joint] = raw  # intentionally no ±1 projection
                    action = torch.tensor([values], device=args.device)
                    reached, steps, okay = settle_hold(
                        env, action, pin, joint, tolerance=args.position_tolerance,
                        velocity_tolerance=args.velocity_tolerance, max_steps=args.max_hold_steps,
                    )
                    rows.append(_row(
                        geometry, joint, raw, reached, okay, steps, source=source,
                        teacher_demand=teacher_demand, clip_path=str(clip_path),
                    ))
                    delta = geometry.command_delta(joint, raw)
                    target = geometry.target_angle(joint, raw)
                    for _ in range(args.clip_hold_steps):
                        reached = float(env.env.scene["robot"].data.joint_pos[0, joint].detach().cpu())
                        frame = np.asarray(_render_rgb(env, np))
                        frame = _burn_deployment_label(frame, (
                            f"joint {geometry.names[joint]}", f"raw {raw:+.2f}",
                            f"command delta {delta:+.4f} rad",
                            f"target angle {target:+.4f} rad",
                            f"reached {reached:+.4f} rad",
                            f"status {limit_status(target, reached, geometry.soft_limits[joint])}",
                            f"source {source}", f"settled {okay} hold_steps {steps}",
                        ))
                        writer.append_data(frame)
                        env.step(action)
                        pin.apply()
        csv_path = output / "action_angle_sweep.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        return csv_path
    finally:
        env.close()


@dataclass(frozen=True)
class ActuatorGeometry:
    """Per action coordinate, read from the compiled MuJoCo model the env simulates."""

    actuator_ids: tuple[int, ...]
    hard_limits: tuple[tuple[float, float], ...]
    ctrlrange: tuple[tuple[float, float], ...]
    stiffness: tuple[float, ...]
    effort_limit: tuple[float, ...]


def actuator_geometry_from_env(env, names: Sequence[str]) -> ActuatorGeometry:
    """Map each action joint to its actuator through ``actuator_trnid``, not by index.

    mjlab creates actuators group by group (elbows and shoulders first), so actuator order
    is not joint order. The name match is a suffix match because the entity prefixes names.
    """
    model = env.env.sim.mj_model
    by_joint: dict[str, int] = {}
    for actuator in range(model.nu):
        joint_name = model.joint(int(model.actuator_trnid[actuator, 0])).name
        by_joint[joint_name.split("/")[-1]] = actuator
    ids, hard, ctrl, kp, effort = [], [], [], [], []
    for name in names:
        if name not in by_joint:
            raise RuntimeError(f"no actuator drives {name!r}; actuated joints: {sorted(by_joint)}")
        actuator = by_joint[name]
        joint = int(model.actuator_trnid[actuator, 0])
        if not model.actuator_forcelimited[actuator] or model.actuator_ctrllimited[actuator]:
            raise RuntimeError(f"{name!r} is not an unclamped, force-limited position actuator")
        ids.append(actuator)
        hard.append((float(model.jnt_range[joint, 0]), float(model.jnt_range[joint, 1])))
        ctrl.append((float(model.actuator_ctrlrange[actuator, 0]), float(model.actuator_ctrlrange[actuator, 1])))
        kp.append(float(model.actuator_gainprm[actuator, 0]))
        effort.append(float(model.actuator_forcerange[actuator, 1]))
    return ActuatorGeometry(tuple(ids), tuple(hard), tuple(ctrl), tuple(kp), tuple(effort))


def endpoints(args: argparse.Namespace) -> Path:
    """Command every joint to its rom, hard-stop and ctrlrange endpoints and log torque."""
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from scaldp.actions.bounds import g1_bounds
    from scaldp.media.video import _burn_deployment_label, _render_rgb

    cfg = copied_probe_config(args.task)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=args.device, render_mode="rgb_array"), clip_actions=None)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        env.reset()
        geometry = geometry_from_env(env)
        actuators = actuator_geometry_from_env(env, geometry.names)
        pin = FixedBasePin(env)
        # The training rules must name the same endpoints the model does, or the probe
        # measures a box no run uses.
        rule_endpoints = {
            rule: (bounds.lower, bounds.upper)
            for rule, bounds in (("rom", g1_bounds("rom", joint_names=geometry.names)),
                                 ("ctrlrange", g1_bounds("ctrlrange", joint_names=geometry.names)))
        }
        rows: list[dict] = []
        for joint in range(ACTION_DIM):
            name = geometry.names[joint]
            demands = endpoint_demands(
                geometry.q0[joint], geometry.scale[joint], actuators.hard_limits[joint],
                geometry.soft_limits[joint], actuators.ctrlrange[joint],
            )
            clip_path = output / f"endpoints-{joint:02d}-{name}.mp4"
            with imageio.get_writer(clip_path, fps=args.fps, macro_block_size=1) as writer:
                for label, raw in demands:
                    kind, side = label.split("_")
                    rule_raw = None
                    if kind in rule_endpoints:
                        rule_raw = rule_endpoints[kind][0 if side == "lower" else 1][joint]
                        if abs(rule_raw - raw) > 1e-3:
                            raise RuntimeError(
                                f"{name} {label}: trudi.action_bounds gives {rule_raw}, the live model {raw}"
                            )
                    action = torch.zeros((1, ACTION_DIM), device=args.device)
                    action[0, joint] = raw  # no clip: the point is to leave the ±1 box
                    reached, steps, okay = settle_hold(
                        env, action, pin, joint, tolerance=args.position_tolerance,
                        velocity_tolerance=args.velocity_tolerance, max_steps=args.max_hold_steps,
                    )
                    force = float(env.env.sim.data.actuator_force[0, actuators.actuator_ids[joint]].detach().cpu())
                    target = geometry.target_angle(joint, raw)
                    effort = actuators.effort_limit[joint]
                    predicted = zero_velocity_force(actuators.stiffness[joint], effort, target, reached)
                    hard_lower, hard_upper = hard_limit_margins(reached, actuators.hard_limits[joint])
                    rows.append({
                        "joint": name, "joint_index": joint, "endpoint": label, "raw": raw,
                        "rule_raw": "" if rule_raw is None else rule_raw,
                        "target_angle_rad": target, "reached_rad": reached,
                        "hard_lower_margin_rad": hard_lower, "hard_upper_margin_rad": hard_upper,
                        "limit_status": limit_status(target, reached, geometry.soft_limits[joint]),
                        "actuator_force_nm": force, "effort_limit_nm": effort,
                        "force_fraction": abs(force) / effort,
                        "zero_velocity_force_nm": predicted, "stiffness": actuators.stiffness[joint],
                        "settled": okay, "hold_steps": steps, "clip_path": str(clip_path),
                    })
                    for _ in range(args.clip_hold_steps):
                        now = float(env.env.scene["robot"].data.joint_pos[0, joint].detach().cpu())
                        live = float(env.env.sim.data.actuator_force[0, actuators.actuator_ids[joint]].detach().cpu())
                        frame = _burn_deployment_label(np.asarray(_render_rgb(env, np)), (
                            f"joint {name}", f"endpoint {label}", f"raw {raw:+.3f}",
                            f"target {target:+.4f} rad", f"reached {now:+.4f} rad",
                            f"hard stop {actuators.hard_limits[joint][0]:+.4f} .. {actuators.hard_limits[joint][1]:+.4f}",
                            f"force {live:+.2f} / {effort:.1f} Nm ({abs(live) / effort:.3f})",
                            f"settled {okay} hold_steps {steps}",
                        ))
                        writer.append_data(frame)
                        env.step(action)
                        pin.apply()
        csv_path = output / "action_endpoints.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        return csv_path
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="G1 raw action to joint-angle probe")
    parser.add_argument("task", help="registered G1 task, e.g. Unitree-G1-Stairs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="logs/action-angle-probe")
    parser.add_argument("--position-tolerance", type=float, default=1e-4)
    parser.add_argument("--velocity-tolerance", type=float, default=2e-3)
    parser.add_argument("--max-hold-steps", type=int, default=300)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--record-steps", type=int, default=300)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--clip-hold-steps", type=int, default=30,
                        help="frames per raw value in each joint MP4")
    parser.add_argument("--inspect", action="store_true", help="launch the Viser action inspector")
    parser.add_argument("--sweep", action="store_true", help="run the 29 x 21 CSV sweep")
    parser.add_argument("--endpoints", action="store_true",
                        help="drive each joint to its rom, hard-stop and ctrlrange endpoints and log actuator force")
    args = parser.parse_args()
    if args.inspect:
        inspect(args)
        return
    if args.endpoints:
        print(f"wrote {endpoints(args)}")
    elif args.sweep:
        print(f"wrote {sweep(args)}")
    else:
        parser.error("the viser inspector is the next simulator lane; use --sweep for Deliverable 2")


if __name__ == "__main__":
    main()
