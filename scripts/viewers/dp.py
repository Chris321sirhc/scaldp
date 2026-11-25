"""The dp family: view the G11 locomotion DiffusionPolicy in Viser.

Two processes in two containers, bridged over localhost because the torch pins
conflict (P0.3): the DP runs in the lerobot-dp container (torch <= 2.10) behind
``scripts/dp_policy_server.py``, and this viewer runs in the sim container
(torch 2.12, mjlab), serving an interactive 3D view of the DP acting in the G1
perception collection env. ``DPClient`` is the bridge.

Host side (default): ``scripts/view.py --family dp`` orchestrates both
containers through ``viewers/two_container.py`` — this replaces the deleted
``scripts/view_dp_viser.sh``, health poll and teardown included. Inside the sim
container (what the orchestrator's second step runs, or a manual podman
invocation): pass ``--viewer`` to run only the env + DPClient + ViserPlayViewer
half.

Mirrors ``unitree_rl_mjlab/scripts/play.py --viewer=viser`` but swaps the RSL-RL
policy for the DP; the velocity-GUI patch is the repository's shared one
(``viewers/shared.py``) with teleop off, which keeps the sliders the DP viewer
always had.

Moved from ``scripts/view_dp_viser.py`` + ``scripts/view_dp_viser.sh``
(Batch F2, plan `.agent/plans/readability/06-code.md`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .shared import REPO_ROOT, TeleopCfg, _patch_velocity_gui
from .two_container import BridgePlan, run_bridge

REPO = Path(REPO_ROOT)

# The sim-container env per collection terrain; the DP itself merges all of
# them, the choice only decides where the robot is dropped.
TERRAIN_TASKS = {
    "flat": "Unitree-G1-Flat",
    "rough": "Unitree-G1-Rough",
    "pyramid": "Unitree-G1-Pyramid",
    "inverted": "Unitree-G1-Inverted-Pyramid",
}

DEFAULT_CHECKPOINT = (
    "logs/dp/dp_merged_locomotion/train/checkpoints/last/pretrained_model"
)
DEFAULT_SERVER_PORT = 8790
DEFAULT_EPISODE_LENGTH_S = 20.0
DEFAULT_NUM_ENVS = 1


def _server_container_args(
    checkpoint: str, server_port: int, inference_steps: int, args: Any
) -> list[str]:
    quant_flag = ["--quantize-depth"] if args.quantize_depth else []
    nas_flag = (
        ["--n-action-steps-override", str(args.n_action_steps)]
        if args.n_action_steps is not None
        else []
    )
    # CHECKPOINT is repo-relative; logs is mounted under /workspace so the
    # server sees it at /workspace/<checkpoint>.
    return [
        "--network", "host",
        "--device", "nvidia.com/gpu=all",
        "--ipc=host",
        "-v", f"{REPO}/scripts:/workspace/scripts",
        "-v", f"{REPO}/logs:/workspace/logs",
        "-v", f"{REPO}/datasets:/workspace/datasets",
        "-w", "/workspace",
        os.environ.get("LEROBOT_IMAGE", "lerobot-dp:latest"),
        "python", "-u", "/workspace/scripts/dp_policy_server.py",
        "--checkpoint", f"/workspace/{checkpoint}",
        "--num-inference-steps", str(inference_steps),
        "--port", str(server_port),
        *quant_flag,
        *nas_flag,
    ]


def _viewer_container_args(
    server_port: int, host_port: int, args: Any
) -> list[str]:
    # --network host lets the viewer reach the server at 127.0.0.1 AND bind
    # Viser directly to the host port (a -p mapping is ignored under host
    # networking, so the viewer is told its port explicitly).
    return [
        "--network", "host",
        "--device", "nvidia.com/gpu=all",
        "--ipc=host",
        "-e", "MUJOCO_GL=egl",
        "-e", "PYTHONPATH=/workspace/unitree_rl_mjlab",
        "-v", f"{REPO}:/workspace",
        "-w", "/workspace/unitree_rl_mjlab",
        os.environ.get("SIM_IMAGE", "unitree-rl-mjlab:latest"),
        "python", "-u", "/workspace/scripts/view.py",
        "--family", "dp", "--viewer",
        "--server-url", f"http://127.0.0.1:{server_port}",
        "--terrain", str(args.terrain),
        "--num-envs", str(args.num_envs if args.num_envs is not None else DEFAULT_NUM_ENVS),
        "--port", str(host_port),
    ]


def build_bridge_plan(args: Any) -> BridgePlan:
    """The host-side payload: server container, health poll, viewer container."""
    checkpoint = args.ckpt or os.environ.get("CHECKPOINT") or DEFAULT_CHECKPOINT
    server_port = args.server_port if args.server_port is not None else DEFAULT_SERVER_PORT
    return BridgePlan(
        server_name=os.environ.get("SERVER_NAME", "dp-server"),
        viewer_name=os.environ.get("VIEWER_NAME", "dp-viewer"),
        server_args=tuple(
            _server_container_args(checkpoint, server_port, args.inference_steps, args)
        ),
        viewer_args=tuple(
            _viewer_container_args(server_port, args.host_port, args)
        ),
        health_url=f"http://127.0.0.1:{server_port}/health",
        prechecks=(
            (
                REPO / checkpoint,
                "sync first: scripts/sync_dp.sh",
            ),
        ),
    )


def main_viewer(args: Any) -> None:
    """The in-container half: env + DPClient + ViserPlayViewer (sliders only)."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg
    from mjlab.utils.torch import configure_torch_backends
    from mjlab.viewer import ViserPlayViewer

    from scripts.dp_client import DPClient
    from src.tasks.velocity.config.g1_perception.collect_env_cfg import collect_env_cfg

    configure_torch_backends()
    device = args.device
    num_envs = args.num_envs if args.num_envs is not None else DEFAULT_NUM_ENVS
    episode_length_s = (
        args.episode_length_s
        if args.episode_length_s is not None
        else DEFAULT_EPISODE_LENGTH_S
    )

    client = DPClient(server_url=args.server_url, device=device)
    if not client.health():
        raise SystemExit(
            f"[view] DP server not reachable at {args.server_url} "
            "(start scripts/dp_policy_server.py first)"
        )
    print(f"[view] server healthy at {args.server_url}", flush=True)

    env_cfg = collect_env_cfg(
        args.terrain, mode="blind", play=True, episode_length_s=episode_length_s
    )
    env_cfg.scene.num_envs = num_envs
    agent_cfg = load_rl_cfg(TERRAIN_TASKS[args.terrain])

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    _patch_velocity_gui(
        TeleopCfg(lin_x=1.0, ang_z=1.0, lateral_max=0.0, hotkeys=False)
    )
    import viser

    server = viser.ViserServer(port=args.port)
    print(
        f"[view] launching Viser on terrain={args.terrain} num_envs={num_envs}; "
        f"open http://localhost:{args.port}",
        flush=True,
    )
    ViserPlayViewer(env, client, viser_server=server).run()
    env.close()


def main(args: Any) -> None:
    if args.viewer:
        main_viewer(args)
    else:
        run_bridge(build_bridge_plan(args))
