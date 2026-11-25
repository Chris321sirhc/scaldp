"""Scope: Simulator snapshots and temporary simulator hook bridge.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations
from typing import Any
import torch

E3_TWIST_SNAPSHOT_KEY = "_trudi_e3_twist_snapshot"
E3_TWIST_SNAPSHOT_FIELDS = ("velocity_error_xy", "velocity_error_yaw", "fell_over")
# Optional because they need a contact sensor and a free-joint root, and not every task
# through this adapter has both. They exist because `fall_rate` is a 70-degree pelvis-tilt
# test and nothing else -- no height termination, and no sensor in the G1 scene can report
# base or torso contact -- so a robot that kneels, crouches, crawls or drags both feet
# runs the full 1000 steps and is recorded as never having fallen. A walking G1 spawns at
# 0.8 m with one foot down about half the time; a pelvis near 0.4 m, or two feet down
# essentially always, is a posture `fall_rate` cannot see. Diagnostic, not a gate.
#
# KNOWN LIMIT on `pelvis_height`: it is the free-joint qpos z, i.e. WORLD height, so on
# raised terrain it carries the terrain under the robot as well as the robot's own
# posture. Measured on one Stairs checkpoint it read 0.777 m over difficulty [0.0, 0.1)
# and 0.863 m over [0.5, 0.6) -- the robot did not stand taller, the stairs did. Compare
# it within a difficulty band, never across one. Height above terrain would need the
# raycast sensor's hit points and is not wired here.
E3_POSTURE_SNAPSHOT_FIELDS = ("pelvis_height", "feet_contact")
# Travel, for the `stratified_v2` condition. Optional for the same reason the posture
# pair is: they need a free-joint root, and not every task through this adapter has one.
#
# The raw planar POSITION is what ships, not a distance. Two findings put it there, and
# both say that a distance computed anywhere else is the wrong number:
#
# 1. **Displacement is circling-blind.** A torque-probe run on the Waves 500M policy
#    (2026-09-08, rows 2/4/5/6/8, 256 episodes each) read 0.39 m of displacement at EVERY
#    row -- identical where the robot almost never falls and runs 19.9 s, and where it
#    falls in 80% of episodes. The command carries `ang_vel_z ~ U(-1, 1)` with heading
#    control on, so the robot circles, and a closed loop has zero displacement.
#    Differencing the position step by step gives the PATH it actually walked.
# 2. **`env_origins` is not this episode's spawn tile on the play grid.** The play config
#    appends `randomize_terrain` to the reset events, and dicts keep insertion order, so
#    the resolved order is `reset_base, reset_robot_joints, randomize_terrain`: the robot
#    is placed on the current tile and the origin is then moved to the NEXT one.
#    Measured on Stairs play row 9 with zero actions and a motionless robot,
#    `||root_link_pos_w[:2] - env_origins[:2]||` read 8.06 / 11.71 / 35.60 / 8.42 m --
#    tile-to-tile offsets. `terrain_levels_vel`'s quantity is correct during TRAINING,
#    where no such event exists, and meaningless here. Displacement is therefore measured
#    from the episode's own first observed position.
#
# `commanded_speed` is `||command_xy||` at the same step; integrated it gives the
# commanded path length, the denominator every efficiency divides by.
# `command_progress_rate` is the body-frame velocity projected on the commanded direction
# -- signed forward progress along what the reward actually asks for -- and is exactly
# zero on a step whose command is zero, so it and the denominator vanish together.
E3_TRAVEL_SNAPSHOT_FIELDS = (
    "planar_position_x",
    "planar_position_y",
    "commanded_speed",
    "command_progress_rate",
)


def _quat_inverse_rotate_wxyz(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vectors into body frame using a wxyz quaternion."""
    quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)
    conjugate = torch.cat((quat[..., :1], -quat[..., 1:]), dim=-1)
    q_vector = conjugate[..., 1:]
    twice_cross = 2.0 * torch.linalg.cross(q_vector, vector, dim=-1)
    return (
        vector
        + conjugate[..., :1] * twice_cross
        + torch.linalg.cross(q_vector, twice_cross, dim=-1)
    )


def _raw_body_twist(env: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Read post-physics free-joint velocity without derived root-link caches."""
    robot = env.scene["robot"]
    q_addresses = robot.indexing.free_joint_q_adr.to(env.device)
    v_addresses = robot.indexing.free_joint_v_adr.to(env.device)
    qpos = env.sim.data.qpos[:, q_addresses]
    qvel = env.sim.data.qvel[:, v_addresses]
    linear_body = _quat_inverse_rotate_wxyz(qpos[:, 3:7], qvel[:, :3])
    return linear_body, qvel[:, 3:6]


def _raw_posture(env: Any) -> dict[str, torch.Tensor]:
    """Post-physics pelvis height and feet-in-contact count, where the scene has them.

    Both are read the same way the environment's own terms read them -- the free-joint
    qpos z (`velocity_env_cfg.py` spawns the G1 at 0.8 m) and the `feet_ground_contact`
    sensor's `current_contact_time`, exactly as `feet_gait` does
    (`unitree_rl_mjlab/src/tasks/velocity/mdp/rewards.py:198-199`). A task without a
    free joint or without that sensor contributes nothing rather than a zero that
    would read as a measurement.
    """
    posture: dict[str, torch.Tensor] = {}
    try:
        robot = env.scene["robot"]
        q_addresses = robot.indexing.free_joint_q_adr.to(env.device)
        posture["pelvis_height"] = env.sim.data.qpos[:, q_addresses][:, 2].clone()
    except Exception:
        pass
    try:
        sensor = env.scene["feet_ground_contact"]
        in_contact = sensor.data.current_contact_time > 0.0
        posture["feet_contact"] = in_contact.sum(dim=1).float()
    except Exception:
        pass
    return posture


def _raw_travel(
    env: Any, command: torch.Tensor, body_lin_vel: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Post-physics planar position, commanded speed, and progress along the command.

    Position rather than any distance: the consumer differences it into a path length and
    subtracts the episode's own first sample for a displacement. Both of the alternatives
    are wrong here -- see the field-list comment above for the circling and `env_origins`
    findings that rule them out.

    A task without a root link contributes nothing, rather than a zero that would read
    as "it never moved".
    """
    try:
        position = env.scene["robot"].data.root_link_pos_w[:, :2]
    except Exception:
        return {}
    # The projection itself is owned by the fork's command_progress helper; the
    # curriculum rule and the reward call the same function, so evaluation and
    # training cannot drift apart on the formula. Dependency direction is
    # scaldp adapter -> fork, never the reverse.
    from src.tasks.velocity.mdp.command_progress import (
        commanded_speed_and_progress,
    )

    speed, progress = commanded_speed_and_progress(
        command[:, :2], body_lin_vel[:, :2]
    )
    return {
        "planar_position_x": position[:, 0].clone(),
        "planar_position_y": position[:, 1].clone(),
        "commanded_speed": speed.clone(),
        "command_progress_rate": progress.clone(),
    }


def make_e3_snapshot_env_class(base_class: type) -> type:
    """Return an opt-in ManagerBasedRlEnv subclass that publishes E3 snapshots.

    The step lifecycle mirrors mjlab 1.2.0's ManagerBasedRlEnv.step. The snapshot uses
    raw free-joint qpos/qvel after physics, before reset, and is only attached to extras
    after resets, command resampling, and observations have completed. The values are
    cloned so the returned info cannot alias mutable simulator state.
    """

    class E3SnapshotManagerBasedRlEnv(base_class):
        def step(self, action: torch.Tensor):
            command = self.command_manager.get_term("twist").command.clone()
            self.action_manager.process_action(action.to(self.device))

            for _ in range(self.cfg.decimation):
                self._sim_step_counter += 1
                self.action_manager.apply_action()
                self.scene.write_data_to_sim()
                self.sim.step()
                self.scene.update(dt=self.physics_dt)

            self.episode_length_buf += 1
            self.common_step_counter += 1

            self.reset_buf = self.termination_manager.compute()
            self.reset_terminated = self.termination_manager.terminated
            self.reset_time_outs = self.termination_manager.time_outs

            self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
            self.metrics_manager.compute()

            post_lin_vel, post_ang_vel = _raw_body_twist(self)
            posture = _raw_posture(self)
            travel = _raw_travel(self, command, post_lin_vel)
            post_lin_vel = post_lin_vel[:, :2].clone()
            post_yaw_vel = post_ang_vel[:, 2].clone()
            fell_over = self.termination_manager.get_term("fell_over").clone()
            velocity_error_xy = torch.linalg.vector_norm(
                command[:, :2] - post_lin_vel, dim=-1
            ).clone()
            velocity_error_yaw = torch.abs(command[:, 2] - post_yaw_vel).clone()

            reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
            if len(reset_env_ids) > 0:
                self._reset_idx(reset_env_ids)
                self.scene.write_data_to_sim()

            self.sim.forward()

            self.command_manager.compute(dt=self.step_dt)

            if "step" in self.event_manager.available_modes:
                self.event_manager.apply(mode="step", dt=self.step_dt)
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

            self.sim.sense()
            self.obs_buf = self.observation_manager.compute(update_history=True)

            self.extras[E3_TWIST_SNAPSHOT_KEY] = {
                "velocity_error_xy": velocity_error_xy.clone(),
                "velocity_error_yaw": velocity_error_yaw.clone(),
                "fell_over": fell_over.clone(),
                **posture,
                **travel,
            }

            return (
                self.obs_buf,
                self.reward_buf,
                self.reset_terminated,
                self.reset_time_outs,
                self.extras,
            )

    E3SnapshotManagerBasedRlEnv.__name__ = "E3SnapshotManagerBasedRlEnv"
    return E3SnapshotManagerBasedRlEnv


__all__ = ["make_e3_snapshot_env_class"]

from contextlib import contextmanager

_ABSENT = object()


@contextmanager
def simulator_override(target: Any, name: str, value: Any):
    """Temporarily intercept a simulator hook; restore exact instance ownership.

    Callers may pass simulator managers/config terms only. Actor/trainer operations
    must use their declared observer surfaces, never this bridge.
    """
    if isinstance(target, torch.nn.Module) or name not in {
        "compute",
        "_update_command",
        "func",
    }:
        raise TypeError(
            "simulator bridge accepts only simulator compute/command/reward hooks"
        )
    previous = target.__dict__.get(name, _ABSENT)
    try:
        setattr(target, name, value)
        yield
    finally:
        if previous is _ABSENT:
            target.__dict__.pop(name, None)
        else:
            target.__dict__[name] = previous


__all__.append("simulator_override")
