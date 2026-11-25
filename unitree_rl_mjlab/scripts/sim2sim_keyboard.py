"""Interactive keyboard play for velocity policies in unitree_rl_mjlab.

Usage (native viewer, needs a physical display):
  MUJOCO_GL=glfw python scripts/sim2sim_keyboard.py Unitree-G1-Rough \
    --checkpoint_file=logs/rsl_rl/g1_velocity/2026-06-25_22-17-24/model_10000.pt

Usage (viser viewer, works headless in the browser):
  MUJOCO_GL=egl python scripts/sim2sim_keyboard.py Unitree-G1-Rough --viewer=viser \
    --checkpoint_file=logs/rsl_rl/g1_velocity/2026-06-25_22-17-18/model_10000.pt

Native viewer controls (NumPad, NumLock ON):
    KP_8 : +vx (forward)     KP_2 : -vx (backward)
    KP_4 : +vy (left)        KP_6 : -vy (right)
    KP_7 : +wz (turn left)   KP_9 : -wz (turn right)
    KP_5 : zero commands     KP_0 : toggle manual override

Viser viewer controls (browser hotkeys):
    W : +vx (forward)        S : -vx (backward)
    A : +vy (left)           D : -vy (right)
    Q : +wz (turn left)      E : -wz (turn right)
    X : zero commands        M : toggle manual override

Notes:
- This script patches velocity command terms at runtime so manual control
  overrides random command resampling (and heading control).
"""

import os
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import tyro

try:
    from mujoco.glfw import glfw
except Exception:  # pragma: no cover
    try:
        import glfw  # type: ignore
    except Exception:
        glfw = None  # type: ignore

import mjlab
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


@dataclass(frozen=True)
class PlayConfig:
    agent: Literal["zero", "random", "trained"] = "trained"
    checkpoint_file: str | None = None
    num_envs: int | None = None
    device: str | None = None
    viewer: Literal["auto", "native", "viser"] = "auto"
    no_terminations: bool = False

    # Teleop settings
    interactive: bool = True
    lin_x_cmd: float = 1.0
    lin_y_cmd: float = 1.0
    ang_z_cmd: float = 1.0


def _resolve_viewer(viewer: str) -> str:
    if viewer == "auto":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        return "native" if has_display else "viser"
    return viewer


def _is_velocity_term(term) -> bool:
    """Heuristic: find a command term with velocity ranges and vel_command_b."""
    cfg = getattr(term, "cfg", None)
    ranges = getattr(cfg, "ranges", None)
    has_ranges = (
        ranges is not None
        and hasattr(ranges, "lin_vel_x")
        and hasattr(ranges, "lin_vel_y")
        and hasattr(ranges, "ang_vel_z")
    )
    has_storage = hasattr(term, "vel_command_b")
    has_updater = hasattr(term, "_update_command")
    return has_ranges and has_storage and has_updater


def _patch_velocity_term(term) -> None:
    """Add manual override support to a velocity command term.

    Applies the manual override at the end of _update_command(), so it wins
    over random resampling / heading logic.
    """
    if getattr(term, "_interactive_patch_installed", False):
        return

    if hasattr(term, "set_manual_override") and hasattr(term, "clear_manual_override"):
        term._interactive_patch_installed = True
        return

    term._manual_vel = None
    term._interactive_original_update_command = term._update_command

    def set_manual_override(self, lin_x: float, lin_y: float, ang_z: float) -> None:
        self._manual_vel = torch.tensor(
            [lin_x, lin_y, ang_z],
            device=self.vel_command_b.device,
            dtype=self.vel_command_b.dtype,
        )

    def clear_manual_override(self) -> None:
        self._manual_vel = None

    def patched_update_command(self, *args, **kwargs):
        self._interactive_original_update_command(*args, **kwargs)
        if self._manual_vel is not None:
            self.vel_command_b[:] = self._manual_vel

    term.set_manual_override = types.MethodType(set_manual_override, term)
    term.clear_manual_override = types.MethodType(clear_manual_override, term)
    term._update_command = types.MethodType(patched_update_command, term)
    term._interactive_patch_installed = True


def _collect_velocity_terms(env):
    """Find and patch velocity command terms. Returns (names, terms)."""
    manager = getattr(env.unwrapped, "command_manager", None)
    terms_dict = getattr(manager, "_terms", None)
    if not isinstance(terms_dict, dict):
        print("[WARN] command_manager._terms not found; interactive control disabled.", flush=True)
        return [], []

    names, vel_terms = [], []
    for name, term in terms_dict.items():
        if _is_velocity_term(term):
            _patch_velocity_term(term)
            vel_terms.append(term)
            names.append(name)

    if not vel_terms:
        print("[WARN] No velocity command term found; interactive control disabled.", flush=True)
    else:
        print(f"[INFO] Interactive velocity terms: {names}", flush=True)
    return names, vel_terms


class _BaseVelocityController:
    def __init__(self, vel_terms: list, cfg: PlayConfig):
        self.vel_terms = vel_terms
        self.enabled = True
        self.cmd = [0.0, 0.0, 0.0]
        self.lin_x_cmd = float(cfg.lin_x_cmd)
        self.lin_y_cmd = float(cfg.lin_y_cmd)
        self.ang_z_cmd = float(cfg.ang_z_cmd)

        first_cfg = getattr(self.vel_terms[0], "cfg", None)
        ranges = getattr(first_cfg, "ranges", None)
        if ranges is not None:
            self.lin_x_range = tuple(ranges.lin_vel_x)
            self.lin_y_range = tuple(ranges.lin_vel_y)
            self.ang_z_range = tuple(ranges.ang_vel_z)
        else:
            self.lin_x_range = (-self.lin_x_cmd, self.lin_x_cmd)
            self.lin_y_range = (-self.lin_y_cmd, self.lin_y_cmd)
            self.ang_z_range = (-self.ang_z_cmd, self.ang_z_cmd)

        self.lin_x_cmd = min(max(self.lin_x_cmd, self.lin_x_range[0]), self.lin_x_range[1])
        self.lin_y_cmd = min(max(self.lin_y_cmd, self.lin_y_range[0]), self.lin_y_range[1])
        self.ang_z_cmd = min(max(self.ang_z_cmd, self.ang_z_range[0]), self.ang_z_range[1])

    def _apply(self) -> None:
        if self.enabled:
            for term in self.vel_terms:
                term.set_manual_override(*self.cmd)
            print(
                f"[TELEOP] manual=ON  vx={self.cmd[0]:+.2f}  vy={self.cmd[1]:+.2f}  wz={self.cmd[2]:+.2f}",
                flush=True,
            )
        else:
            for term in self.vel_terms:
                term.clear_manual_override()
            print("[TELEOP] manual=OFF (random task commands resumed)", flush=True)
        self._on_apply()

    def _on_apply(self) -> None:
        """Hook for subclasses (e.g. update a status label)."""

    def initialize(self) -> None:
        self.cmd = [0.0, 0.0, 0.0]
        self.enabled = True
        self._apply()


class NumpadVelocityController(_BaseVelocityController):
    """Native (GLFW) viewer numpad controller."""

    def key_callback(self, key: int) -> None:
        if glfw is None:
            return
        handled = True
        if key == glfw.KEY_KP_8:
            self.cmd[0] = +self.lin_x_cmd
        elif key == glfw.KEY_KP_2:
            self.cmd[0] = -self.lin_x_cmd
        elif key == glfw.KEY_KP_4:
            self.cmd[1] = +self.lin_y_cmd
        elif key == glfw.KEY_KP_6:
            self.cmd[1] = -self.lin_y_cmd
        elif key == glfw.KEY_KP_7:
            self.cmd[2] = +self.ang_z_cmd
        elif key == glfw.KEY_KP_9:
            self.cmd[2] = -self.ang_z_cmd
        elif key == glfw.KEY_KP_5:
            self.cmd = [0.0, 0.0, 0.0]
        elif key == glfw.KEY_KP_0:
            self.enabled = not self.enabled
        else:
            handled = False
        if handled:
            self._apply()


class ViserVelocityController(_BaseVelocityController):
    """Viser (browser) viewer controller using GUI command hotkeys."""

    def __init__(self, vel_terms: list, cfg: PlayConfig, server) -> None:
        super().__init__(vel_terms, cfg)
        self._server = server
        self._status = None
        self._register()

    def _register(self) -> None:
        g = self._server.gui

        bindings = [
            ("Forward (+vx)", "W", lambda: self._set(0, +self.lin_x_cmd)),
            ("Back (-vx)", "S", lambda: self._set(0, -self.lin_x_cmd)),
            ("Left (+vy)", "A", lambda: self._set(1, +self.lin_y_cmd)),
            ("Right (-vy)", "D", lambda: self._set(1, -self.lin_y_cmd)),
            ("Turn left (+wz)", "Q", lambda: self._set(2, +self.ang_z_cmd)),
            ("Turn right (-wz)", "E", lambda: self._set(2, -self.ang_z_cmd)),
            ("Stop (zero)", "X", self._zero),
            ("Toggle manual", "M", self._toggle),
        ]
        for label, hotkey, fn in bindings:
            handle = g.add_command(label, hotkey=hotkey)

            @handle.on_trigger
            def _(_event=None, fn=fn) -> None:
                fn()
                self._apply()

        with g.add_folder("Keyboard Teleop"):
            g.add_markdown(
                "**Hotkeys:** `W/S` fwd/back, `A/D` left/right, "
                "`Q/E` turn, `X` stop, `M` toggle manual."
            )
            self._status = g.add_markdown("")
        self._update_status()

    def _set(self, i: int, v: float) -> None:
        self.cmd[i] = v

    def _zero(self) -> None:
        self.cmd = [0.0, 0.0, 0.0]

    def _toggle(self) -> None:
        self.enabled = not self.enabled

    def _on_apply(self) -> None:
        self._update_status()

    def _update_status(self) -> None:
        if self._status is not None:
            mode = "ON" if self.enabled else "OFF (random)"
            self._status.content = (
                f"**manual:** {mode}  \n"
                f"**vx:** {self.cmd[0]:+.2f}  **vy:** {self.cmd[1]:+.2f}  "
                f"**wz:** {self.cmd[2]:+.2f}"
            )


def run_play(task_id: str, cfg: PlayConfig):
    configure_torch_backends()

    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    resolved_viewer = _resolve_viewer(cfg.viewer)

    env_cfg = load_env_cfg(task_id, play=True)
    agent_cfg = load_rl_cfg(task_id)

    if cfg.no_terminations:
        env_cfg.terminations = {}
        print("[INFO] Terminations disabled", flush=True)

    if cfg.num_envs is not None:
        env_cfg.scene.num_envs = cfg.num_envs

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if cfg.agent in {"zero", "random"}:
        action_shape = env.unwrapped.action_space.shape

        class PolicyZero:
            def __call__(self, obs):
                del obs
                return torch.zeros(action_shape, device=env.unwrapped.device)

        class PolicyRandom:
            def __call__(self, obs):
                del obs
                return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

        policy = PolicyZero() if cfg.agent == "zero" else PolicyRandom()
    else:
        if cfg.checkpoint_file is None:
            raise ValueError("`--checkpoint_file` is required when agent='trained'.")

        resume_path = Path(cfg.checkpoint_file)
        if not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")

        print(f"[INFO] Loading checkpoint: {resume_path}", flush=True)

        runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
        runner = runner_cls(env, asdict(agent_cfg), device=device)
        runner.load(
            str(resume_path),
            load_cfg={"actor": True},
            strict=True,
            map_location=device,
        )
        policy = runner.get_inference_policy(device=device)

    if resolved_viewer == "native":
        controller = None
        if cfg.interactive:
            _, vel_terms = _collect_velocity_terms(env)
            if vel_terms:
                controller = NumpadVelocityController(vel_terms, cfg)
                controller.initialize()
        print("\n=== Native viewer shortcuts (NumLock ON) ===", flush=True)
        print("KP_8 forward   KP_2 backward", flush=True)
        print("KP_4 left      KP_6 right", flush=True)
        print("KP_7 turn left KP_9 turn right", flush=True)
        print("KP_5 zero      KP_0 toggle manual/random", flush=True)
        print("============================================\n", flush=True)
        viewer = NativeMujocoViewer(
            env,
            policy,
            key_callback=(controller.key_callback if controller is not None else None),
        )
        viewer.run()
    elif resolved_viewer == "viser":
        import viser

        server = viser.ViserServer(label="mjlab")
        if cfg.interactive:
            _, vel_terms = _collect_velocity_terms(env)
            if vel_terms:
                controller = ViserVelocityController(vel_terms, cfg, server)
                controller.initialize()
                print("\n=== Viser viewer hotkeys ===", flush=True)
                print("W forward  S backward  A left  D right", flush=True)
                print("Q turn-left  E turn-right  X zero  M toggle", flush=True)
                print("============================\n", flush=True)
        ViserPlayViewer(env, policy, viser_server=server).run()
    else:
        raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

    env.close()


def main():
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401

    all_tasks = list_tasks()

    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )

    args = tyro.cli(
        PlayConfig,
        args=remaining_args,
        default=PlayConfig(),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )

    run_play(chosen_task, args)


if __name__ == "__main__":
    main()
