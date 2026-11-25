"""Interactive oracle hard-switching PPO demonstrator.

This is intentionally an oracle: the selected family comes from the simulator's
deterministic curriculum tile and the robot's current world position.  It is a
control/debug baseline, not a learned terrain classifier.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]

from ppo_router_demo import (  # noqa: E402
    CONTRACT,
    DEFAULT_TEACHER_MANIFEST,
    FAMILY_ALIASES,
    OraclePpoDispatcher,
    build_column_map,
    git_commit,
    load_manifest,
    terrain_fingerprint,
)


GRID_ROWS = 5
GRID_COLS = 10
TASK = "Unitree-G1-Rough"
COMMAND = {"vx": 0.6, "vy": 0.0, "yaw": 0.0}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-steps", type=int, default=0)
    return parser


def _patch_large_renderer() -> None:
    import mujoco

    base_renderer = mujoco.Renderer

    class BigRenderer(base_renderer):
        def __init__(self, model, height=240, width=320, max_geom=300_000, **kwargs):
            super().__init__(model, height, width, max_geom, **kwargs)

    mujoco.Renderer = BigRenderer


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_fixed_command(cfg: Any, *, seconds: float = 3600.0) -> None:
    command = cfg.commands["twist"]
    # Keep the play GUI useful for manual boundary traversal.  The initial
    # command is pinned after reset; this long resampling interval prevents a
    # random command from replacing it during normal viewing.
    command.ranges.lin_vel_x = (-1.0, 2.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (-1.0, 1.0)
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.init_velocity_prob = 0.0
    command.resampling_time_range = (seconds, seconds)


def build_oracle_runtime(args: Any, *, render_mode: str | None = None) -> dict[str, Any]:
    """Construct the deterministic mixed grid and the frozen PPO dispatcher."""
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from mjlab.utils.torch import configure_torch_backends
    from scaldp.supervision.ppo import load_teacher_manifest

    configure_torch_backends()
    _seed_everything(args.seed)
    manifest_path = REPO_ROOT / DEFAULT_TEACHER_MANIFEST
    manifest = load_manifest(manifest_path)
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 1.0e9
    if hasattr(args, "width"):
        cfg.viewer.width = int(args.width)
    if hasattr(args, "height"):
        cfg.viewer.height = int(args.height)
    actor_cfg = cfg.observations["actor"]
    if actor_cfg.enable_corruption:
        raise AssertionError("oracle play configuration unexpectedly enables actor corruption")
    if "push_robot" in cfg.events:
        raise AssertionError("oracle play configuration unexpectedly retains push_robot")
    _configure_fixed_command(cfg)

    terrain_cfg = getattr(getattr(cfg.scene, "terrain", None), "terrain_generator", None)
    if terrain_cfg is None:
        raise AssertionError("Unitree-G1-Rough has no procedural terrain generator")
    terrain_cfg.curriculum = True
    terrain_cfg.num_rows = GRID_ROWS
    terrain_cfg.num_cols = GRID_COLS
    terrain_cfg.seed = args.seed
    column_map = build_column_map(terrain_cfg.sub_terrains, terrain_cfg.num_cols)
    routed_families = {column.family for column in column_map}
    if routed_families != set(FAMILY_ALIASES):
        raise AssertionError(
            f"deterministic grid does not expose all routed families: {routed_families}"
        )
    terrain_hash, terrain_payload = terrain_fingerprint(
        size=terrain_cfg.size,
        border_width=terrain_cfg.border_width,
        num_rows=terrain_cfg.num_rows,
        num_cols=terrain_cfg.num_cols,
        curriculum=terrain_cfg.curriculum,
        seed=terrain_cfg.seed,
        sub_terrains=terrain_cfg.sub_terrains,
    )
    size_x, size_y = (float(terrain_cfg.size[0]), float(terrain_cfg.size[1]))

    base_env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=render_mode)
    env = RslRlVecEnvWrapper(
        base_env,
        clip_actions=load_rl_cfg(TASK).clip_actions,
    )
    teacher_router = load_teacher_manifest(
        manifest_path,
        REPO_ROOT,
        device=args.device,
    )
    dispatcher = OraclePpoDispatcher(
        teacher_router,
        column_map,
        num_rows=terrain_cfg.num_rows,
        num_cols=terrain_cfg.num_cols,
        size_x=size_x,
        size_y=size_y,
    )
    env.seed(args.seed)
    observation, _ = env.reset()
    command_term = base_env.command_manager.get_term("twist")
    command_term.vel_command_b[0] = torch.tensor(
        [COMMAND["vx"], COMMAND["vy"], COMMAND["yaw"]],
        device=command_term.vel_command_b.device,
        dtype=command_term.vel_command_b.dtype,
    )
    # Refresh the actor observation so the command seen by the policy matches
    # the command that the simulator will execute on the first step.
    observation = env.get_observations()
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "cfg": cfg,
        "terrain_cfg": terrain_cfg,
        "terrain_hash": terrain_hash,
        "terrain_payload": terrain_payload,
        "column_map": column_map,
        "base_env": base_env,
        "env": env,
        "observation": observation,
        "dispatcher": dispatcher,
        "device": args.device,
        "torch": torch,
    }


def _root_xy(base_env: Any) -> Any:
    return base_env.scene["robot"].data.root_link_pos_w[:, :2]


def _actual_vx(base_env: Any) -> float:
    return float(base_env.scene["robot"].data.root_link_lin_vel_b[0, 0].item())


def _command(base_env: Any) -> tuple[float, float, float]:
    values = base_env.command_manager.get_term("twist").vel_command_b[0]
    return tuple(float(value.item()) for value in values[:3])


def _status_text(runtime: dict[str, Any]) -> str:
    dispatcher: OraclePpoDispatcher = runtime["dispatcher"]
    terrain_cfg = runtime["terrain_cfg"]
    if dispatcher.stop_requested:
        return (
            "**route: STOPPED**  \n"
            "source: **ORACLE simulator tile, not learned prediction**  \n"
            f"reason: {dispatcher.stop_reason}  \n"
            "action: zero (out-of-grid)"
        )
    family = dispatcher.route[0] if dispatcher.route else "pending"
    alias = dispatcher.route_alias[0] if dispatcher.route_alias else "pending"
    tile = dispatcher.tile[0] if dispatcher.tile else None
    if tile is None:
        tile_text = "unknown"
        subterrain = "unknown"
    else:
        tile_text = f"row {tile.row} / col {tile.col}"
        subterrain = runtime["column_map"][tile.col].sub_terrain
    one_hot = " ".join(
        f"{name} {int(name == family)}"
        for name in ("rough", "slopes", "stairs", "waves")
    )
    return (
        f"**route:** {family} ({alias})  \n"
        "**source:** ORACLE simulator tile, not learned prediction  \n"
        f"**tile:** {tile_text} / `{subterrain}`  \n"
        f"**one-hot route:** {one_hot}  \n"
        f"**cmd vx:** {_command(runtime['base_env'])[0]:+.2f}    **actual vx:** {_actual_vx(runtime['base_env']):+.2f}  \n"
        f"**switches:** {dispatcher.switch_count}  \n"
        f"grid: {terrain_cfg.num_rows} rows x {terrain_cfg.num_cols} cols; "
        "flat/random_rough -> rough"
    )


def _run_smoke(runtime: dict[str, Any], steps: int) -> None:
    import torch

    env = runtime["env"]
    base_env = runtime["base_env"]
    dispatcher: OraclePpoDispatcher = runtime["dispatcher"]
    observation = runtime["observation"]
    for _ in range(steps):
        action = dispatcher(observation, _root_xy(base_env))
        if action.shape != (1, CONTRACT["action_dim"]):
            raise AssertionError(f"oracle action shape is {tuple(action.shape)}")
        if not torch.isfinite(action).all():
            raise FloatingPointError("oracle smoke produced a non-finite action")
        observation = env.step(action)[0]
        runtime["observation"] = observation
        if dispatcher.stop_requested:
            break
    print(
        json.dumps(
            {
                "smoke_steps": dispatcher.step_count,
                "switches": dispatcher.switch_count,
                "route": dispatcher.route,
                "policy_alias": dispatcher.route_alias,
                "terrain_config_fingerprint": runtime["terrain_hash"],
                "column_map": [column.__dict__ for column in runtime["column_map"]],
                "parent_commit": git_commit(REPO_ROOT),
                "unitree_rl_mjlab_commit": git_commit(REPO_ROOT / "unitree_rl_mjlab"),
            },
            indent=2,
        )
    )


def _run_viser(runtime: dict[str, Any], port: int) -> None:
    import viser
    from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
    from mjlab.viewer import ViserPlayViewer

    # The benchmark disables lateral commands, and the default GUI rejects a
    # zero-width slider.  Keep the standard velocity controls usable.
    def create_gui(self, name, server, get_env_idx) -> None:
        from viser import Icon

        ranges = self.cfg.ranges
        sliders = []
        with server.gui.add_folder(name.capitalize()):
            enabled = server.gui.add_checkbox("Enable", initial_value=False)
            for label, max_value in (
                ("lin_vel_x", ranges.lin_vel_x[1]),
                ("lin_vel_y", ranges.lin_vel_y[1]),
                ("ang_vel_z", ranges.ang_vel_z[1]),
            ):
                max_value = abs(float(max_value))
                maximum = server.gui.add_slider(
                    f"Max {label}", initial_value=max_value, step=0.1, min=0.0, max=10.0
                )
                slider = server.gui.add_slider(
                    label,
                    min=-max_value,
                    max=max_value,
                    step=0.05,
                    initial_value=0.0,
                )

                @maximum.on_update
                def _(_event, selected=slider, control=maximum) -> None:
                    selected.min = -control.value
                    selected.max = control.value

                sliders.append(slider)
            zero = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

            @zero.on_click
            def _(_) -> None:
                for slider in sliders:
                    slider.value = 0.0
        self._joystick_enabled = enabled
        self._joystick_sliders = sliders
        self._joystick_get_env_idx = get_env_idx

    UniformVelocityCommand.create_gui = create_gui
    server = viser.ViserServer(port=port)
    status = server.gui.add_markdown(_status_text(runtime))
    dispatcher: OraclePpoDispatcher = runtime["dispatcher"]
    env = runtime["env"]
    base_env = runtime["base_env"]

    class Policy:
        def __call__(self, observation: Any) -> Any:
            if dispatcher.stop_requested:
                status.content = _status_text(runtime)
                raise RuntimeError(dispatcher.stop_reason or "oracle router stopped")
            action = dispatcher(observation, _root_xy(base_env))
            status.content = _status_text(runtime)
            return action

    print(f"[oracle] Viser: http://localhost:{port}", flush=True)
    print(
        "[oracle] route source is simulator ground truth; no learned prediction or accuracy is shown",
        flush=True,
    )
    ViserPlayViewer(env, Policy(), viser_server=server).run()


def main() -> None:
    args = _parser().parse_args()
    _patch_large_renderer()
    runtime = build_oracle_runtime(args, render_mode=None)
    try:
        if args.smoke_steps > 0:
            _run_smoke(runtime, args.smoke_steps)
        else:
            _run_viser(runtime, args.port)
    finally:
        runtime["base_env"].close()


if __name__ == "__main__":
    main()
