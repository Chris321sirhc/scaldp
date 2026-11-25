"""The nav family: the hierarchical navigation viewers.

Two payloads share this family because both carry nav's second checkpoint axis
— the FROZEN low-level walker a nav policy drives — and neither collapses into
the plain velocity viewers:

* **DP bridge** (default): the G11 Navigation Stage-1 DiffusionPolicy, live in
  Viser. Same two-container shape as the ``dp`` family — DP in the lerobot-dp
  container (torch <= 2.10) behind ``scripts/dp_policy_server.py
  --expected-contract nav_stage1``, viewer here in the sim container — with a
  different wire contract: depth (1, 58, 87) + 9-D ``state`` -> 3-D velocity
  command at 5 Hz, and a hierarchical env that loads the walker at build time.
  Host side replaces the deleted ``scripts/view_nav_dp_viser.sh``; pass
  ``--viewer`` inside the sim container for the viewer half alone.

* **Replay** (``--replay``): a trained hierarchical nav PPO policy (plain
  rsl_rl checkpoint) through mjlab's own ``scripts/play.py``, paired with its
  matching walker run dir. This replaces the deleted
  ``scripts/view_nav_viser.sh``: profiles auto-pair nav run + walker, newest of
  each kind, and export ``G1_VELOCITY_POLICY_PATH`` into the container, which
  the general rsl launcher does not do. The nav env has no velocity-command GUI
  (``Pose2dCommand.create_gui`` is a no-op) and no safe_rl cost critic, so
  ``play.py``'s ViserPlayViewer path works unmodified.

Multiple robots share ONE DP server session in bridge mode:
``DiffusionPolicy.select_action`` is already batch-aware, so ``--num-envs N`` +
server ``--max-batch N`` drive N envs in lockstep (the shared chunk queue may
emit stale chunk actions after a per-env auto-reset; "Reset Environment"
clears the whole batch).

Moved from ``scripts/view_nav_dp_viser.py``, ``scripts/view_nav_dp_viser.sh``
and ``scripts/view_nav_viser.sh`` (Batch F2, plan
`.agent/plans/readability/06-code.md`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .shared import REPO_ROOT
from .two_container import BridgePlan, run_bridge

REPO = Path(REPO_ROOT)

TASKS = {"flat": "Unitree-G1-Nav-Flat", "obstacles": "Unitree-G1-Nav-Obstacles"}

DEFAULT_CHECKPOINT = (
    "logs/dp/nav_stage1_offline/train/checkpoints/last/pretrained_model"
)
DEFAULT_SERVER_PORT = 8791
DEFAULT_EPISODE_LENGTH_S = 12.0
DEFAULT_NUM_ENVS = 4

# The canonical frozen low-level walker (nav_stage1.WALKER_PATH). Kept as a
# literal so the host-side bridge plan needs no numpy — scripts/nav_stage1.py
# imports numpy, and only the in-container viewer half may.
DEFAULT_WALKER = "logs/rsl_rl/g1_velocity/2026-07-02_23-07-22_flat-ppo-lateral0"

# --- replay profiles (view_nav_viser.sh) -------------------------------------
# Each pairs a nav run with its walker; the newest run of each kind wins.
REPLAY_PROFILES = ("flat", "obstacles", "flat-control", "blindrough", "blind-rough")


def _newest_run_dir(root: Path, pattern: str) -> Path | None:
    """Newest immediate subdirectory of `root` matching `pattern` (by mtime)."""
    if not root.is_dir():
        return None
    candidates = [p for p in root.iterdir() if p.is_dir() and p.match(pattern)]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _latest_checkpoint(run_dir: Path) -> Path | None:
    """Highest-numbered model_<N>.pt in a run dir."""
    candidates = []
    for p in run_dir.glob("model_*.pt"):
        if p.stem[len("model_"):].isdigit():
            candidates.append(p)
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(p.stem[len("model_"):]))


def _resolve_replay_profile(profile: str) -> tuple[str, Path, Path]:
    """Profile -> (task, nav run dir, walker run dir); None run dir means no local run."""
    rsl = REPO / "logs" / "rsl_rl"
    nav_dir: Path | None = None
    if profile == "flat":
        task = "Unitree-G1-Nav-Flat"
        nav_dir = _newest_run_dir(rsl / "g1_navigation", "*_nav-flat-ppo-postsync")
        nav_dir = nav_dir or _newest_run_dir(rsl / "g1_navigation", "*_nav-flat-ppo")
        walker_dir = _newest_run_dir(rsl / "g1_velocity", "*_flat-ppo-lateral0")
    elif profile in ("obstacles", "flat-control"):
        task = "Unitree-G1-Nav-Obstacles"
        nav_dir = _newest_run_dir(rsl / "g1_navigation_obstacles", "*_nav-obstacles-ppo-postsync")
        walker_dir = _newest_run_dir(rsl / "g1_velocity", "*_flat-ppo-lateral0")
    elif profile in ("blindrough", "blind-rough"):
        task = "Unitree-G1-Nav-Obstacles"
        nav_dir = _newest_run_dir(rsl / "g1_navigation_obstacles", "*_nav-obstacles-blindrough")
        walker_dir = _newest_run_dir(rsl / "g1_velocity", "*_rough-blind-ppo")
    else:
        raise SystemExit(
            f"Unknown profile: {profile}\n"
            "Profiles: flat, obstacles, blindrough\n"
            "Explicit: --task <Unitree-G1-Nav-Task> --ckpt <nav checkpoint> "
            "--walker <walker run dir>"
        )
    if nav_dir is None:
        raise SystemExit(
            f"No local nav run found for profile '{profile}'.\n"
            "Sync first with: scripts/sync_runs.sh rsl_rl"
        )
    if walker_dir is None:
        raise SystemExit(
            f"No local low-level walker found for profile '{profile}'.\n"
            "Sync first with: scripts/sync_runs.sh rsl_rl"
        )
    return task, nav_dir, walker_dir


def _repo_relative(path: Path) -> str:
    text = str(path)
    prefix = str(REPO) + "/"
    return text[len(prefix):] if text.startswith(prefix) else text


def _replay_podman_args(task: str, checkpoint: Path, walker: Path, args: Any) -> list[str]:
    num_envs = args.num_envs if args.num_envs is not None else DEFAULT_NUM_ENVS
    warp_cache = os.environ.get("WARP_CACHE", str(REPO / ".cache" / "warp"))
    # Workdir = /workspace/unitree_rl_mjlab and logs mounted there, so the
    # repo-relative walker path resolves the same way as in eval_nav_stage1.
    return [
        "--rm", "-it",
        "--device", "nvidia.com/gpu=all",
        "--ipc=host",
        "-p", f"{args.host_port}:8080",
        "-v", f"{REPO}/unitree_rl_mjlab:/workspace/unitree_rl_mjlab",
        "-v", f"{REPO}/scripts:/workspace/scripts",
        "-v", f"{REPO}/configs:/workspace/configs",
        "-v", f"{REPO}/logs:/workspace/unitree_rl_mjlab/logs",
        "-v", f"{warp_cache}:/root/.cache/warp",
        "-e", "MUJOCO_GL=egl",
        "-e", "PYTHONPATH=/workspace/unitree_rl_mjlab",
        "-e", "UNITREE_RL_MJLAB_PATH=/workspace/unitree_rl_mjlab",
        "-e", f"G1_VELOCITY_POLICY_PATH={_repo_relative(walker)}",
        "-w", "/workspace/unitree_rl_mjlab",
        os.environ.get("IMAGE", "unitree-rl-mjlab:latest"),
        "python", "scripts/play.py", task,
        f"--checkpoint_file={_repo_relative(checkpoint)}",
        "--viewer=viser",
        f"--num_envs={num_envs}",
        *args.play_args,
    ]


def main_replay(args: Any) -> None:
    """The view_nav_viser.sh payload: pair a nav checkpoint with its walker, run play.py."""
    alias = args.alias or "blindrough"
    if args.task:
        if not args.ckpt or not args.walker:
            raise SystemExit(
                "explicit replay needs --task, --ckpt (nav checkpoint) and "
                "--walker (walker run dir)"
            )
        task, checkpoint, walker = args.task, Path(args.ckpt), Path(args.walker)
    else:
        task, nav_dir, walker_dir = _resolve_replay_profile(alias)
        checkpoint = _latest_checkpoint(nav_dir)
        if checkpoint is None:
            raise SystemExit(f"No model_*.pt checkpoint in the nav run dir: {nav_dir}")
        walker = walker_dir

    if not checkpoint.is_file():
        raise SystemExit(f"Nav checkpoint not found: {checkpoint}")
    if not walker.is_dir():
        raise SystemExit(f"Walker run dir not found: {walker}")

    num_envs = args.num_envs if args.num_envs is not None else DEFAULT_NUM_ENVS
    print(f"Task:       {task}")
    print(f"Nav ckpt:   {_repo_relative(checkpoint)}")
    print(f"Walker:     {_repo_relative(walker)}  (G1_VELOCITY_POLICY_PATH)")
    print(f"Num envs:   {num_envs}")
    print(f"URL:        http://localhost:{args.host_port}")

    podman_args = _replay_podman_args(task, checkpoint, walker, args)
    if args.dry_run:
        print("Image:      " + os.environ.get("IMAGE", "unitree-rl-mjlab:latest"))
        print("DRY_RUN:    podman launch skipped")
        return
    # exec: this process's job ends here, like the shell's `exec podman run`.
    os.execvp("podman", ["podman", "run", *podman_args])


# --- DP bridge ---------------------------------------------------------------


def _server_container_args(
    checkpoint: str, server_port: int, num_envs: int, args: Any
) -> list[str]:
    return [
        "--network", "host",
        "--device", "nvidia.com/gpu=all",
        "--ipc=host",
        "-v", f"{REPO}:/workspace",
        "-w", "/workspace",
        os.environ.get("LEROBOT_IMAGE", "lerobot-dp:latest"),
        "python", "-u", "/workspace/scripts/dp_policy_server.py",
        "--checkpoint", f"/workspace/{checkpoint}",
        "--expected-contract", "nav_stage1",
        "--num-inference-steps", str(args.inference_steps),
        "--max-batch", str(num_envs),
        "--port", str(server_port),
    ]


def _viewer_container_args(
    server_port: int, host_port: int, walker: str, args: Any
) -> list[str]:
    return [
        "--network", "host",
        "--device", "nvidia.com/gpu=all",
        "--ipc=host",
        "-e", "MUJOCO_GL=egl",
        "-e", "PYTHONPATH=/workspace/unitree_rl_mjlab",
        "-e", f"G1_VELOCITY_POLICY_PATH={walker}",
        "-v", f"{REPO}:/workspace",
        "-v", f"{REPO}/logs:/workspace/unitree_rl_mjlab/logs",
        "-w", "/workspace/unitree_rl_mjlab",
        os.environ.get("SIM_IMAGE", "unitree-rl-mjlab:latest"),
        "python", "-u", "/workspace/scripts/view.py",
        "--family", "nav", "--viewer",
        "--server-url", f"http://127.0.0.1:{server_port}",
        "--terrain", str(args.terrain),
        "--low-level-policy-path", walker,
        "--num-envs", str(args.num_envs if args.num_envs is not None else DEFAULT_NUM_ENVS),
        "--port", str(host_port),
    ]


def build_bridge_plan(args: Any) -> BridgePlan:
    """The host-side payload: nav DP server container, health poll, viewer container."""
    checkpoint = args.ckpt or os.environ.get("DP_CHECKPOINT") or DEFAULT_CHECKPOINT
    walker = args.low_level_policy_path or os.environ.get("WALKER_DIR") or DEFAULT_WALKER
    server_port = args.server_port if args.server_port is not None else DEFAULT_SERVER_PORT
    num_envs = args.num_envs if args.num_envs is not None else DEFAULT_NUM_ENVS
    return BridgePlan(
        server_name=os.environ.get("SERVER_NAME", "nav-dp-server"),
        viewer_name=os.environ.get("VIEWER_NAME", "nav-dp-viewer"),
        server_args=tuple(
            _server_container_args(checkpoint, server_port, num_envs, args)
        ),
        viewer_args=tuple(
            _viewer_container_args(server_port, args.host_port, walker, args)
        ),
        health_url=f"http://127.0.0.1:{server_port}/health",
        prechecks=(
            (REPO / checkpoint, "sync first: scripts/sync_dp.sh"),
            (REPO / walker, "sync first: scripts/sync_runs.sh rsl_rl"),
        ),
    )


def main_viewer(args: Any) -> None:
    """The in-container half: nav env + DPClient + ViserPlayViewer (no velocity GUI)."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg
    from mjlab.utils.torch import configure_torch_backends
    from mjlab.viewer import ViserPlayViewer

    from scripts.dp_client import DPClient
    from scripts.nav_stage1 import ACTION_DIM, STATE_DIM
    from src.tasks.velocity.config.g1_perception.nav_collect_env_cfg import (
        nav_collect_env_cfg,
    )

    configure_torch_backends()
    device = args.device
    num_envs = args.num_envs if args.num_envs is not None else DEFAULT_NUM_ENVS
    episode_length_s = (
        args.episode_length_s
        if args.episode_length_s is not None
        else DEFAULT_EPISODE_LENGTH_S
    )
    walker = args.low_level_policy_path
    if walker is None:
        from scripts.nav_stage1 import WALKER_PATH

        walker = WALKER_PATH

    if args.terrain == "obstacles" and num_envs > 4:
        raise SystemExit(
            "[view] obstacles play terrain is a 2x2 tile grid; --num-envs must be <= 4."
        )

    client = DPClient(
        server_url=args.server_url,
        device=device,
        depth_key="camera",
        state_key="state",
        expected_state_dim=STATE_DIM,
        expected_action_dim=ACTION_DIM,
    )
    if not client.health():
        raise SystemExit(
            f"[view] DP server not reachable at {args.server_url} "
            "(start scripts/dp_policy_server.py first)"
        )
    print(
        f"[view] server healthy at {args.server_url} | contract={client.contract}",
        flush=True,
    )

    env_cfg = nav_collect_env_cfg(
        args.terrain,
        low_level_policy_path=walker,
        play=True,
        episode_length_s=episode_length_s,
    )
    env_cfg.scene.num_envs = num_envs
    agent_cfg = load_rl_cfg(TASKS[args.terrain])

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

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
    if args.replay:
        main_replay(args)
    elif args.viewer:
        main_viewer(args)
    else:
        run_bridge(build_bridge_plan(args))
