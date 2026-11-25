"""Plumbing every viewer shares: the teleop GUI patch and its helpers.

`view_ppo_oracle_router.py` keeps its own frozen copy of the GUI patch (it
produced the accepted PV1-PV3 media; ledger decision, 2026-09-20). Everything
else imports the patch from here, which is what keeps the viewers' keyboard
contract identical.

Module level is deliberately stdlib-only and side-effect-free so the package
stays importable on a host without torch (this is what makes
`tests/trudi/test_moe_viewer.py` runnable outside the sim container). Entry points
call `prepare_repo_paths()` before their first mjlab/trudi import.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def prepare_repo_paths() -> None:
    """Put the repo root and unitree_rl_mjlab on sys.path; default the GL backend.

    Every entry context — a host checkout, the sim container, the embedded
    launcher in `viewers/rsl.py` — needs the same two import roots before any
    mjlab or trudi import resolves. Idempotent; MUJOCO_GL is only defaulted,
    never overridden.
    """
    missing = [
        path
        for path in (
            str(REPO_ROOT / "src"),
            str(REPO_ROOT),
            str(REPO_ROOT / "unitree_rl_mjlab"),
        )
        if path not in sys.path
    ]
    sys.path[:0] = missing
    os.environ.setdefault("MUJOCO_GL", "egl")


# Slider index -> column of UniformVelocityCommand.vel_command_b.
_LIN_X, _LIN_Y, _ANG_Z = 0, 1, 2

# Viser 1.0.30 reserves WASD, Q/E, and the arrow keys for camera movement. Keep
# robot controls disjoint so one keypress cannot drive both the robot and camera.
# (label, hotkeys, slider index, sign).
_DRIVE_KEYS = (
    ("Forward (+vx)", ("I",), _LIN_X, +1.0),
    ("Back (-vx)", ("K",), _LIN_X, -1.0),
    ("Turn left (+wz)", ("J",), _ANG_Z, +1.0),
    ("Turn right (-wz)", ("L",), _ANG_Z, -1.0),
)

_HOTKEY_HELP = (
    "**Robot:** `I`/`K` forward/back, `J`/`L` turn  \n"
    "`X` stop, `M` toggle manual  \n"
    "**Camera:** `W`/`A`/`S`/`D`, `Q`/`E`, and arrow keys"
)


@dataclass(frozen=True)
class TeleopCfg:
    """Per-press command magnitudes, and how far to unlock lateral velocity."""

    lin_x: float
    ang_z: float
    lateral_max: float
    hotkeys: bool


def _patch_velocity_gui(teleop: TeleopCfg) -> None:
    """Replace UniformVelocityCommand.create_gui with sliders plus teleop hotkeys.

    mjlab builds one slider per axis straight from the task's command range. The
    terrain tasks pin lin_vel_y to (0, 0) — the benchmark contract in
    unitree_rl_mjlab/src/tasks/velocity/config/g1/env_cfgs.py — so each axis also
    gets a "Max" control that widens it at runtime.

    The hotkeys only move these sliders: UniformVelocityCommand.compute() copies
    slider values into vel_command_b every step while "Enable" is checked, so
    that stays the single override path and nothing here touches the policy.
    """
    from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
    from viser import Icon

    def create_gui(self, name, server, get_env_idx) -> None:
        sliders = []
        with server.gui.add_folder(name.capitalize()):
            enabled = server.gui.add_checkbox("Enable", initial_value=False)
            for label, bounds in (
                ("lin_vel_x", self.cfg.ranges.lin_vel_x),
                ("lin_vel_y", self.cfg.ranges.lin_vel_y),
                ("ang_vel_z", self.cfg.ranges.ang_vel_z),
            ):
                maximum = abs(float(bounds[1]))
                if label == "lin_vel_y" and teleop.lateral_max > 0.0:
                    maximum = teleop.lateral_max
                maximum_input = server.gui.add_slider(
                    f"Max {label}", initial_value=maximum, step=0.1, min=0.0, max=10.0
                )
                slider = server.gui.add_slider(
                    label, min=-maximum, max=maximum, step=0.05, initial_value=0.0
                )

                @maximum_input.on_update
                def _(_event, selected=slider, control=maximum_input) -> None:
                    selected.min = -control.value
                    selected.max = control.value
                    # Narrowing the range can strand the current value outside it.
                    selected.value = min(
                        max(selected.value, -control.value), control.value
                    )

                sliders.append(slider)
            zero = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

        self._joystick_enabled = enabled
        self._joystick_sliders = sliders
        self._joystick_get_env_idx = get_env_idx

        if not teleop.hotkeys:

            @zero.on_click
            def _(_event) -> None:
                for slider in sliders:
                    slider.value = 0.0

            return

        with server.gui.add_folder("Teleop"):
            server.gui.add_markdown(_HOTKEY_HELP)
            status = server.gui.add_markdown("")

        def refresh() -> None:
            mode = "ON" if enabled.value else "OFF (task commands)"
            note = ""
            if sliders[_LIN_Y].max <= 0.0:
                note = (
                    "  \n_Lateral is pinned to 0 by this task; raise "
                    "**Max lin_vel_y** to strafe._"
                )
            status.content = (
                f"**manual:** {mode}  \n"
                f"**vx:** {sliders[_LIN_X].value:+.2f}  "
                f"**vy:** {sliders[_LIN_Y].value:+.2f}  "
                f"**wz:** {sliders[_ANG_Z].value:+.2f}{note}"
            )

        def drive(index: int, sign: float) -> None:
            magnitude = {_LIN_X: teleop.lin_x, _ANG_Z: teleop.ang_z}[index]
            slider = sliders[index]
            slider.value = float(min(max(sign * magnitude, slider.min), slider.max))
            # A keypress is an explicit request to drive. Without this the first
            # press would do nothing while the task's own sampler stays in charge.
            if not enabled.value:
                enabled.value = True
            refresh()

        def stop() -> None:
            for slider in sliders:
                slider.value = 0.0
            refresh()

        @zero.on_click
        def _(_event) -> None:
            stop()

        @enabled.on_update
        def _(_event) -> None:
            refresh()

        for label, keys, index, sign in _DRIVE_KEYS:
            for key in keys:
                handle = server.gui.add_command(label, hotkey=key)

                @handle.on_trigger
                def _(_event=None, index=index, sign=sign) -> None:
                    drive(index, sign)

        stop_handle = server.gui.add_command("Stop (zero)", hotkey="X")

        @stop_handle.on_trigger
        def _(_event=None) -> None:
            stop()

        toggle_handle = server.gui.add_command("Toggle manual", hotkey="M")

        @toggle_handle.on_trigger
        def _(_event=None) -> None:
            enabled.value = not enabled.value
            refresh()

        refresh()

    UniformVelocityCommand.create_gui = create_gui


def teleop_banner(prefix: str, teleop: TeleopCfg) -> tuple[str, ...]:
    """The startup lines a teleop viewer prints, so they cannot drift apart.

    Every viewer that imports `_patch_velocity_gui` gets the same keys, so it
    must also print the same contract. `prefix` is the viewer's log tag.
    """
    if not teleop.hotkeys:
        return ()
    lines = [
        f"[{prefix}] robot: I/K fwd/back, J/L turn, X stop, M toggle",
        f"[{prefix}] camera: WASD, Q/E, and arrow keys",
        f"[{prefix}] first movement key enables manual override",
    ]
    if teleop.lateral_max > 0.0:
        lines.append(
            f"[{prefix}] lateral unlocked to +/-{teleop.lateral_max:.2f} — "
            "out of distribution for these specialists"
        )
    return tuple(lines)


def hold_command(env_config, lin_x: float, ang_z: float) -> None:
    """Freeze the velocity command instead of letting the env drive it.

    By default these tasks resample the command every 3-8 s (velocity_env_cfg.py:168),
    derive yaw from a heading controller chasing a randomly resampled target
    (heading_command=True, velocity_command.py:102-108), and zero the whole command
    5% of the time (rel_standing_envs). That is the training distribution and the
    numbers are measured under it, but it makes for a poor demo: the robot lurches
    between unrelated goals and the manual sliders only win while "Enable" is ticked,
    because the GUI override runs after the heading controller.

    Note this is *harder*, not easier: a constant forward command makes the robot
    traverse continuously, where the default schedule lets it dawdle. Measured on the
    stairs expert, unclipped, play mode: 12313 steps with the default schedule versus
    1649 held at 1.0 m/s.
    """
    twist = env_config.commands["twist"]
    twist.resampling_time_range = (1.0e9, 1.0e9)
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_heading_envs = 0.0
    twist.rel_standing_envs = 0.0
    twist.ranges.lin_vel_x = (lin_x, lin_x)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (ang_z, ang_z)


def add_hold_command_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hold-command",
        action="store_true",
        help="freeze the velocity command: no resampling, no heading controller, no standing envs",
    )
    parser.add_argument(
        "--hold-lin-x", type=float, default=1.0, help="held forward command, m/s"
    )
    parser.add_argument(
        "--hold-ang-z", type=float, default=0.0, help="held yaw command, rad/s"
    )


def deployment_generator(config: dict, device: str):
    """The seeded torch.Generator a diffusion checkpoint samples with.

    shared.yaml sets deployment_seed for the G1 campaign configs. Checkpoints from
    paper-repro's runner arm carry no such key; policy_adapters.py falls back to 0
    for the same reason.
    """
    import torch

    deployment_seed = int(config.get("diffusion", {}).get("deployment_seed", 0))
    return torch.Generator(device=device).manual_seed(deployment_seed)


def play_env_cfg(task: str):
    """The task's play config at one environment — the shape both families view."""
    from mjlab.tasks.registry import load_env_cfg

    env_config = load_env_cfg(task, play=True)
    env_config.scene.num_envs = 1
    return env_config


def make_play_env(task: str, device: str, env_config):
    """Build the manager env + rsl_rl wrapper pair the ViserPlayViewer drives."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg

    env = ManagerBasedRlEnv(env_config, device=device, render_mode=None)
    return RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(task).clip_actions)


def unwrap_actor_obs(observation):
    """The viewer observation as a bare actor-group tensor.

    Viser may materialize the wrapper observation on CPU even when
    the simulation and policy live on CUDA. Current mjlab wrappers
    also return a TensorDict containing the named observation groups.
    """
    import torch

    if not isinstance(observation, torch.Tensor):
        observation = observation["actor"]
    return observation
