"""Closed-loop eval for the G11 DiffusionPolicy (Phase 3.2).

Runs in the **sim container** (torch 2.12, mjlab) and rolls the DP out in the real
G1 perception collection env (``collect_env_cfg``), driving it through the
lerobot-dp inference server via ``DPClient`` (``scripts/dp_policy_server.py``).
The two-process bridge is required because lerobot needs torch ≤ 2.10 while mjlab
pins torch 2.12 (decision P0.3 ISOLATE) — the env and the policy cannot share a
process, so the DP serves actions over localhost while the env + viewer live here.

Per terrain it measures velocity-tracking error (from the ``twist`` command term),
episode length, termination tallies (fell_over / base_contact / time_out), and
records an MP4 rollout. Aggregates to ``logs/dp/closedloop_metrics.json``. For an
interactive 3D view use ``scripts/view.py --family dp`` instead.

Start the server first (lerobot-dp container, GPU), then run this in the sim
container. The host-network (``--network host``) lets both containers reach
``127.0.0.1:8790``. Example:

    podman run --rm --device nvidia.com/gpu=all --ipc=host --network host \\
      -e MUJOCO_GL=egl \\
      -v "$PWD:/workspace" -w /workspace/unitree_rl_mjlab \\
      -e PYTHONPATH=/workspace/unitree_rl_mjlab \\
      unitree-rl-mjlab:latest \\
      python /workspace/scripts/eval_dp.py --num-envs 1 --steps 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

# Make the repo + submodule importable when running inside the sim container.
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "unitree_rl_mjlab"))

import mjlab.tasks  # noqa: F401  (populate registry)
import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder

from dp_client import DPClient  # noqa: E402  (sibling module)
from src.tasks.velocity.config.g1_perception.collect_env_cfg import (  # noqa: E402
  TERRAINS,
  collect_env_cfg,
)

# collect_env_cfg terrain key -> the registered velocity task whose agent_cfg
# carries the matching ``clip_actions`` for the joint-position action term.
_TERRAIN_TASK = {
  "flat": "Unitree-G1-Flat",
  "rough": "Unitree-G1-Rough",
  "pyramid": "Unitree-G1-Pyramid",
  "inverted": "Unitree-G1-Inverted-Pyramid",
}


def _argparser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--server-url", default="http://127.0.0.1:8790")
  p.add_argument("--terrains", nargs="+", default=list(TERRAINS),
                 help=f"Subset of {TERRAINS} (default all).")
  p.add_argument("--num-envs", type=int, choices=(1,), default=1,
                 help="One environment per policy session; scale with independent sessions.")
  p.add_argument("--steps", type=int, default=1000,
                 help="Control steps per terrain (~1000 = one 20s episode per env).")
  p.add_argument("--episode-length-s", type=float, default=20.0)
  p.add_argument("--video-length", type=int, default=400)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--out-dir", default="logs/dp")
  return p


def _eval_terrain(
  terrain: str, args, client: DPClient, device: str,
) -> dict:
  env_cfg = collect_env_cfg(terrain, mode="blind", play=True,
                            episode_length_s=args.episode_length_s)
  env_cfg.scene.num_envs = args.num_envs
  agent_cfg = load_rl_cfg(_TERRAIN_TASK[terrain])

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  out = Path(args.out_dir) / "videos" / terrain
  out.mkdir(parents=True, exist_ok=True)
  env = VideoRecorder(
    env, video_folder=str(out), step_trigger=lambda s: s == 0,
    video_length=args.video_length, name_prefix=f"dp_eval_{terrain}", disable_logger=True,
  )
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  client.reset()
  obs, _ = env.reset()

  # Per-env accumulators.
  n = args.num_envs
  ep_len = torch.zeros(n, device=device)
  episode_lengths: list[int] = []      # every completed/censored episode's length
  episode_outcomes: list[str] = []     # "fell_over" / "time_out" / "survived" per episode
  err_xy_sum = 0.0
  err_yaw_sum = 0.0
  metric_steps = 0
  upright_frac_sum = 0.0  # fraction of envs NOT terminated, each step
  action_absmax = 0.0
  total_resets = 0

  print(f"[eval] {terrain}: rolling {n} envs x {args.steps} steps...", flush=True)
  t0 = time.time()
  for step in range(args.steps):
    actions = client(obs)
    action_absmax = max(action_absmax, float(actions.abs().max()))
    obs, rewards, dones, extras = env.step(actions)

    ep_len += 1
    upright = 1.0 - dones.float()
    upright_frac_sum += float(upright.mean())

    cmd = env.unwrapped.command_manager
    try:
      twist = cmd.get_term("twist")
      m = twist.metrics
      err_xy_sum += float(m["error_vel_xy"].mean())
      err_yaw_sum += float(m["error_vel_yaw"].mean())
      metric_steps += 1
    except Exception:
      pass

    done_idx = dones.nonzero(as_tuple=False).flatten().tolist()
    if done_idx:
      # Attribute each reset to a termination reason: read the per-step terminate
      # buffer from extras["log"]["Episode Termination/<name>"] and pick the term(s)
      # that fired on the done envs this step.
      log = extras.get("log", {}) if isinstance(extras, dict) else {}
      term_keys = [k for k in log if "Termination" in k]
      for i in done_idx:
        reason = "time_out" if int(ep_len[i]) >= args.steps else "fell_over"
        for k in term_keys:
          v = log[k]
          try:
            if isinstance(v, torch.Tensor) and int(v[i]) > 0:
              reason = k.split("/", 1)[-1].replace("Episode_Termination/", "")
              break
          except Exception:
            pass
        episode_lengths.append(int(ep_len[i]))
        episode_outcomes.append(reason)
      ep_len[done_idx] = 0
      total_resets += len(done_idx)

  # Env(s) still running at loop end survived the full horizon (censored).
  for i in range(n):
    if int(ep_len[i]) > 0:
      episode_lengths.append(int(ep_len[i]))
      episode_outcomes.append("survived")

  dt = time.time() - t0
  env.close()

  n_eps = len(episode_lengths)
  n_survived = episode_outcomes.count("survived")
  n_fell = episode_outcomes.count("fell_over")
  mean_ep_len = (sum(episode_lengths) / n_eps) if n_eps else 0.0
  outcome_counts = {o: episode_outcomes.count(o) for o in set(episode_outcomes)}
  metrics = {
    "terrain": terrain,
    "num_envs": n,
    "steps": args.steps,
    "elapsed_s": round(dt, 1),
    "n_episodes": n_eps,
    "mean_episode_length": round(mean_ep_len, 1),
    "n_survived_full_horizon": n_survived,
    "n_fell_over": n_fell,
    "survival_rate": round(n_survived / n_eps, 4) if n_eps else None,
    "upright_frac_mean": round(upright_frac_sum / args.steps, 4) if args.steps else None,
    "vel_err_xy_mean": round(err_xy_sum / metric_steps, 4) if metric_steps else None,
    "vel_err_yaw_mean": round(err_yaw_sum / metric_steps, 4) if metric_steps else None,
    "action_absmax": round(action_absmax, 4),
    "outcome_counts": outcome_counts,
    "video": str(out / f"dp_eval_{terrain}-step-0.mp4"),
  }
  print(
    f"[eval] {terrain}: survival={metrics['survival_rate']:.2f} "
    f"({n_survived}/{n_eps}) mean_ep_len={mean_ep_len:.0f} "
    f"upright={metrics['upright_frac_mean']:.3f} "
    f"vel_err_xy={metrics['vel_err_xy_mean']} yaw={metrics['vel_err_yaw_mean']} "
    f"outcomes={outcome_counts} ({dt:.0f}s)", flush=True,
  )
  return metrics


def main() -> None:
  args = _argparser().parse_args()
  configure_torch_backends()
  device = args.device
  client = DPClient(server_url=args.server_url, device=device)
  if not client.health():
    raise SystemExit(f"[eval] DP server not reachable at {args.server_url} "
                     f"(start scripts/dp_policy_server.py first)")
  print(f"[eval] server healthy at {args.server_url}", flush=True)

  Path(args.out_dir).mkdir(parents=True, exist_ok=True)
  results = []
  for terrain in args.terrains:
    if terrain not in _TERRAIN_TASK:
      print(f"[eval] skipping unknown terrain {terrain!r}", flush=True)
      continue
    results.append(_eval_terrain(terrain, args, client, device))

  out = Path(args.out_dir) / "closedloop_metrics.json"
  out.write_text(json.dumps({"config": vars(args), "client_stats": client.stats,
                             "terrains": results}, indent=2))
  print(f"\n[eval] wrote {out}", flush=True)
  print(f"[eval] client stats: {client.stats}", flush=True)


if __name__ == "__main__":
  main()
