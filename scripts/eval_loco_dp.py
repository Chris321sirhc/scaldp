"""Paired locomotion evaluator for expert/offline/corrected DP policies (P3.2, O5).

Runs in the **sim container** and evaluates one policy on one expert cell
(``terrain`` × ``expert-mode``) under the ratified O5 contract
(``configs/eval_o5.yaml``): 100 paired seeds from 30000, one 20 s episode per
seed, saved-processor DP inference over the localhost policy server with a
policy-history reset at every episode boundary, `final` checkpoint only.

Modes:
  * ``expert`` — the cell's canonical expert (rsl_rl inference policy; privileged
    experts consume the collector's ``teacher`` group via obs-group remap).
  * ``dp`` — a DiffusionPolicy artifact served by ``dp_policy_server.py``
    (lerobot container, ``--network host``); label it ``offline_dp`` or
    ``corrected_dp`` via ``--policy-label``.

Per episode it records survival/fall termination, velocity-tracking error from
the ``twist`` command term, action magnitude, latency, and provenance hashes;
per cell it writes ``<out-dir>/<cell>/<label>.json|.csv`` plus one rollout video
of the first episode. ``--trace-seeds`` mirrors the Stage-1 diagnostic mode:
per-step traces + per-seed videos under ``<out-dir>/traces/``, canonical outputs
untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "unitree_rl_mjlab"))

import mjlab.tasks  # noqa: F401,E402
import src.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.utils.wrappers import VideoRecorder  # noqa: E402

from dp_client import DPClient  # noqa: E402
from nav_stage1 import resolve_model_checkpoint, sha256_file  # noqa: E402
from src.tasks.velocity.config.g1_perception.collect_env_cfg import (  # noqa: E402
  EXPERT_GROUP,
  TERRAINS,
  collect_env_cfg,
)

STATE_DIM = 98
ACTION_DIM = 29
MODES = ("blind", "privileged")


def _argparser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--mode", required=True, choices=("expert", "dp"))
  parser.add_argument("--policy-label", required=True,
                      choices=("expert", "offline_dp", "corrected_dp"),
                      help="Output naming; must be 'expert' iff --mode expert.")
  parser.add_argument("--terrain", required=True, choices=tuple(TERRAINS))
  parser.add_argument("--expert-mode", required=True, choices=MODES,
                      help="Cell identity: selects the expert-facing obs group.")
  parser.add_argument("--expert-task", required=True,
                      help="Registered task id of the cell's expert (clip_actions "
                      "+ runner cls come from its agent cfg).")
  parser.add_argument("--expert-checkpoint", required=True,
                      help="The cell's canonical expert model_*.pt (always needed "
                      "for provenance; the policy itself only in --mode expert).")
  parser.add_argument("--artifact", default=None,
                      help="DP pretrained_model directory (required for --mode dp).")
  parser.add_argument("--server-url", default="http://127.0.0.1:8790")
  parser.add_argument("--num-seeds", type=int, default=100)
  parser.add_argument("--seed-start", type=int, default=30000)
  parser.add_argument("--episode-length-s", type=float, default=20.0)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--out-dir", default="logs/loco_dp_eval")
  parser.add_argument("--video-length", type=int, default=400)
  parser.add_argument("--trace-seeds", default=None,
                      help="Comma-separated seeds: per-step npz + per-seed video "
                      "under <out-dir>/traces/, canonical outputs untouched. "
                      "--seed-start still pins the terrain layout.")
  return parser


def _term(base, name: str) -> bool:
  try:
    return bool(base.termination_manager.get_term(name)[0])
  except Exception:
    return False


def _tree_sha256(root: Path) -> str:
  import hashlib
  digest = hashlib.sha256()
  for path in sorted(item for item in root.rglob("*") if item.is_file()):
    digest.update(path.relative_to(root).as_posix().encode())
    digest.update(bytes.fromhex(sha256_file(path)))
  return digest.hexdigest()


def main() -> None:
  args = _argparser().parse_args()
  configure_torch_backends()
  if (args.mode == "expert") != (args.policy_label == "expert"):
    raise ValueError("--policy-label must be 'expert' exactly when --mode expert")
  expert_ckpt = Path(args.expert_checkpoint)
  if not expert_ckpt.is_file():
    raise FileNotFoundError(expert_ckpt)
  if args.mode == "dp" and (not args.artifact or not Path(args.artifact).is_dir()):
    raise ValueError("--mode dp requires --artifact pointing to a pretrained_model dir")

  cell = f"{args.terrain}_{args.expert_mode}"
  env_cfg = collect_env_cfg(
    args.terrain, mode=args.expert_mode, play=True,
    episode_length_s=args.episode_length_s,
  )
  env_cfg.scene.num_envs = 1
  # Procedural terrain is generated at construction, before env.seed(); pin its
  # generator so separately launched policies see the identical course.
  terrain_cfg = getattr(env_cfg.scene.terrain, "terrain_generator", None)
  if terrain_cfg is not None and hasattr(terrain_cfg, "seed"):
    terrain_cfg.seed = args.seed_start
  agent_cfg = load_rl_cfg(args.expert_task)
  base = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")

  trace_seeds = (
    sorted({int(item) for item in args.trace_seeds.split(",")}) if args.trace_seeds else None
  )
  trace_dir = None
  if trace_seeds is not None:
    trace_dir = Path(args.out_dir) / "traces" / cell / args.policy_label
    trace_dir.mkdir(parents=True, exist_ok=True)
    env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  else:
    video_dir = Path(args.out_dir) / "videos" / cell / args.policy_label
    video_dir.mkdir(parents=True, exist_ok=True)
    env = VideoRecorder(
      base,
      video_folder=str(video_dir),
      step_trigger=lambda step: step == 0,
      video_length=args.video_length,
      name_prefix=f"{args.policy_label}_{cell}",
      disable_logger=True,
    )
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  client = None
  if args.mode == "expert":
    # Mirror collect_expert.py: the expert consumes its training-matched group
    # (blind -> actor 98-D, privileged -> teacher 285-D) via obs-group remap.
    train_cfg = asdict(agent_cfg)
    train_cfg["obs_groups"] = dict(train_cfg["obs_groups"])
    train_cfg["obs_groups"]["actor"] = (EXPERT_GROUP[args.expert_mode],)
    runner_cls = load_runner_cls(args.expert_task) or MjlabOnPolicyRunner
    runner = runner_cls(env, train_cfg, device=args.device)
    runner.load(str(expert_ckpt), load_cfg={"actor": True}, strict=True,
                map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
  else:
    client = DPClient(
      args.server_url,
      device=args.device,
      depth_key="camera",
      state_key="actor",
      expected_state_dim=STATE_DIM,
      expected_action_dim=ACTION_DIM,
    )
    policy = client

  artifact_hash = (
    sha256_file(expert_ckpt) if args.mode == "expert" else _tree_sha256(Path(args.artifact))
  )
  expert_hash = sha256_file(expert_ckpt)
  max_steps = int(round(args.episode_length_s / float(base.step_dt)))
  records = []
  seed_list = (
    trace_seeds if trace_seeds is not None
    else list(range(args.seed_start, args.seed_start + args.num_seeds))
  )
  for episode_index, seed in enumerate(seed_list):
    env.seed(seed)
    obs, _ = env.reset()
    if client is not None:
      client.reset()
    fell = False
    err_xy = []
    err_yaw = []
    action_magnitudes = []
    latencies = []
    trace = (
      {"actor": [], "action": [], "err_xy": [], "err_yaw": [], "fell_over": [],
       "frames": []}
      if trace_seeds is not None else None
    )
    termination_reason = "time_out"
    steps = 0
    for step in range(max_steps):
      t0 = time.perf_counter()
      with torch.inference_mode():
        action = policy(obs)
      latencies.append((time.perf_counter() - t0) * 1000.0)
      action_magnitudes.append(float(torch.linalg.vector_norm(action[0])))
      if trace is not None:
        trace["actor"].append(obs["actor"][0].detach().cpu().numpy().copy())
        trace["action"].append(action[0].detach().cpu().numpy().copy())
        trace["frames"].append(base.render())
      obs, _, dones, _ = env.step(action)
      steps = step + 1
      # Velocity-tracking error straight from the twist command term's metrics
      # (same source eval_dp.py used); recorded post-step, every step.
      step_xy = step_yaw = float("nan")
      try:
        metrics = base.command_manager.get_term("twist").metrics
        step_xy = float(metrics["error_vel_xy"][0])
        step_yaw = float(metrics["error_vel_yaw"][0])
        err_xy.append(step_xy)
        err_yaw.append(step_yaw)
      except Exception:
        pass
      fell |= _term(base, "fell_over")
      if trace is not None:
        trace["err_xy"].append(step_xy)
        trace["err_yaw"].append(step_yaw)
        trace["fell_over"].append(_term(base, "fell_over"))
      if bool(dones[0]):
        termination_reason = next(
          (name for name in ("fell_over", "time_out") if _term(base, name)),
          "unknown",
        )
        break

    records.append({
      "policy": args.policy_label,
      "cell": cell,
      "terrain": args.terrain,
      "expert_mode": args.expert_mode,
      "episode_index": episode_index,
      "seed": seed,
      "survival": termination_reason == "time_out",
      "fall": fell,
      "base_contact": False,  # locomotion env has no base-contact termination
      "termination_reason": termination_reason,
      "steps": steps,
      "survival_time_s": steps * float(base.step_dt),
      "vel_err_xy_mean": float(np.mean(err_xy)) if err_xy else None,
      "vel_err_yaw_mean": float(np.mean(err_yaw)) if err_yaw else None,
      "action_magnitude_mean": float(np.mean(action_magnitudes)),
      "inference_latency_ms_mean": float(np.mean(latencies)),
      "artifact_hash": artifact_hash,
      "expert_task": args.expert_task,
      "expert_checkpoint": str(expert_ckpt),
      "expert_hash": expert_hash,
    })
    print(f"[eval-loco] {args.policy_label}/{cell} seed={seed} "
          f"survival={records[-1]['survival']} fall={fell} steps={steps} "
          f"err_xy={records[-1]['vel_err_xy_mean']}", flush=True)

    if trace is not None:
      frames = trace.pop("frames")
      np.savez_compressed(
        trace_dir / f"seed_{seed}.npz",
        seed=seed,
        policy=args.policy_label,
        cell=cell,
        step_dt=float(base.step_dt),
        termination_reason=termination_reason,
        actor=np.asarray(trace["actor"], dtype=np.float32),
        action=np.asarray(trace["action"], dtype=np.float32),
        err_xy=np.asarray(trace["err_xy"], dtype=np.float32),
        err_yaw=np.asarray(trace["err_yaw"], dtype=np.float32),
        fell_over=np.asarray(trace["fell_over"], dtype=bool),
      )
      try:
        import imageio.v2 as imageio
        imageio.mimwrite(
          trace_dir / f"seed_{seed}.mp4", [np.asarray(f) for f in frames], fps=50
        )
      except Exception as error:  # video is best-effort; the npz is the record
        print(f"[eval-loco] trace video skipped for seed {seed}: {error}", flush=True)

  env.close()
  if trace_seeds is not None:
    (trace_dir / "records.json").write_text(
      json.dumps({"config": vars(args), "episodes": records}, indent=2)
    )
    print(f"[eval-loco] trace mode: {len(records)} episodes -> {trace_dir}")
    return
  out_dir = Path(args.out_dir) / cell
  out_dir.mkdir(parents=True, exist_ok=True)
  stem = out_dir / args.policy_label
  finite_xy = [row["vel_err_xy_mean"] for row in records if row["vel_err_xy_mean"] is not None]
  summary = {
    "policy": args.policy_label,
    "cell": cell,
    "num_episodes": len(records),
    "survival_rate": float(np.mean([row["survival"] for row in records])),
    "fall_rate": float(np.mean([row["fall"] for row in records])),
    "base_contact_rate": 0.0,
    "vel_err_xy_mean": float(np.mean(finite_xy)) if finite_xy else None,
    "client_stats": client.stats if client else None,
    "server_contract": client.contract if client else None,
  }
  stem.with_suffix(".json").write_text(json.dumps({"config": vars(args), "summary": summary,
                                                   "episodes": records}, indent=2))
  with stem.with_suffix(".csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
