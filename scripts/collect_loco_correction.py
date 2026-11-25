"""Collect one privileged-correction round for the P3.2 locomotion DP (O3/D6, A1).

The offline locomotion DP controls the robot through the saved-processor policy
server (under O5 amendment A1 the server runs with ``n_action_steps=1``, so the
DP is queried every 50 Hz tick).  At each visited state the terrain's frozen
teacher expert (O5 ``correction.teachers``: flat -> blind, others -> privileged)
is queried on its training-matched obs group and its clean 29-D action becomes
the training label.  The executed DP action is retained separately for auditing;
DP/processor history is reset at every episode boundary.

Episodes are recorded whole, with ``done`` flags and ``termination_reason`` —
any failure-episode filtering or pre-fall trimming is an assembly-time,
pre-declared decision, not a collection-time one.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro

import mjlab.tasks  # noqa: F401
import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from dp_client import DPClient
from nav_stage1 import sha256_file
from src.tasks.velocity.config.g1_perception.collect_env_cfg import (
  EXPERT_GROUP,
  TERRAINS,
  collect_env_cfg,
)

STATE_DIM = 98
ACTION_DIM = 29
FPS = 50


@dataclass(frozen=True)
class Config:
  terrain: Literal["flat", "rough", "pyramid", "inverted"]
  teacher_mode: Literal["blind", "privileged"]
  expert_task: str
  teacher_checkpoint: str
  dp_checkpoint: str
  # Correction-only seed: required, with no default, so a launch surface can never
  # silently substitute an evaluation seed range (the recorded P3.3 caveat).
  seed: int
  server_url: str = "http://127.0.0.1:8792"
  num_episodes: int = 20
  episode_length_s: float = 20.0
  min_episode_len: int = 8
  out_root: str = "logs/loco_correction"
  device: str | None = None


def _tree_sha256(root: Path) -> str:
  digest = hashlib.sha256()
  for path in sorted(item for item in root.rglob("*") if item.is_file()):
    digest.update(path.relative_to(root).as_posix().encode())
    digest.update(bytes.fromhex(sha256_file(path)))
  return digest.hexdigest()


def _termination_reason(env: ManagerBasedRlEnv) -> str:
  for name in ("fell_over", "time_out"):
    try:
      if bool(env.termination_manager.get_term(name)[0]):
        return name
    except Exception:
      continue
  return "unknown"


def run(cfg: Config) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  if cfg.terrain not in TERRAINS:
    raise ValueError(f"terrain must be one of {TERRAINS}")
  teacher_path = Path(cfg.teacher_checkpoint)
  dp_path = Path(cfg.dp_checkpoint)
  if not teacher_path.is_file():
    raise FileNotFoundError(teacher_path)
  if not dp_path.is_dir():
    raise FileNotFoundError(dp_path)

  env_cfg = collect_env_cfg(
    cfg.terrain, mode=cfg.teacher_mode, play=True,
    episode_length_s=cfg.episode_length_s,
  )
  env_cfg.scene.num_envs = 1
  terrain_cfg = getattr(env_cfg.scene.terrain, "terrain_generator", None)
  if terrain_cfg is not None and hasattr(terrain_cfg, "seed"):
    terrain_cfg.seed = cfg.seed
  agent_cfg = load_rl_cfg(cfg.expert_task)
  base_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  env = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)

  # Feed the teacher its training-matched group (blind -> actor 98-D,
  # privileged -> teacher 285-D) via the same obs-group remap the evaluator uses.
  train_cfg = asdict(agent_cfg)
  train_cfg["obs_groups"] = dict(train_cfg["obs_groups"])
  train_cfg["obs_groups"]["actor"] = (EXPERT_GROUP[cfg.teacher_mode],)
  runner_cls = load_runner_cls(cfg.expert_task) or MjlabOnPolicyRunner
  runner = runner_cls(env, train_cfg, device=device)
  runner.load(str(teacher_path), load_cfg={"actor": True}, strict=True,
              map_location=device)
  teacher = runner.get_inference_policy(device=device)

  client = DPClient(
    cfg.server_url,
    device=device,
    depth_key="camera",
    state_key="actor",
    expected_state_dim=STATE_DIM,
    expected_action_dim=ACTION_DIM,
  )

  tag = f"correction_{cfg.terrain}"
  out_dir = Path(cfg.out_root) / tag
  out_dir.mkdir(parents=True, exist_ok=True)
  manifest = {
    "schema_version": 1,
    "source_kind": "correction",
    "expert_tag": tag,
    "task_family": "locomotion",
    "terrain": cfg.terrain,
    "teacher_mode": cfg.teacher_mode,
    "state_group": "actor",
    "fps": FPS,
    "state_dim": STATE_DIM,
    "action_dim": ACTION_DIM,
    "clip_actions": agent_cfg.clip_actions,
    "teacher_task": cfg.expert_task,
    "teacher_checkpoint": str(teacher_path),
    "teacher_checkpoint_sha256": sha256_file(teacher_path),
    "dp_checkpoint": str(dp_path),
    "dp_checkpoint_sha256": _tree_sha256(dp_path),
    "server_contract": client.contract,
    "seed": cfg.seed,
    "num_episodes_requested": cfg.num_episodes,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "config": asdict(cfg),
  }
  (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

  attempt_index = 0
  episode_seed = cfg.seed
  env.seed(episode_seed)
  obs, _ = env.reset()
  client.reset()
  buffers = {key: [] for key in ("depth", "state", "action", "executed_action")}
  episodes = 0
  frames = 0
  survivals = 0
  t0 = time.time()
  while episodes < cfg.num_episodes:
    with torch.inference_mode():
      teacher_action = teacher(obs)
    dp_action = client(obs)
    executed_action = dp_action
    if agent_cfg.clip_actions is not None:
      executed_action = torch.clamp(
        dp_action, -float(agent_cfg.clip_actions), float(agent_cfg.clip_actions)
      )
    buffers["depth"].append(obs["camera"][0].detach().float().cpu().numpy())
    buffers["state"].append(obs["actor"][0].detach().float().cpu().numpy())
    buffers["action"].append(teacher_action[0].detach().float().cpu().numpy())
    buffers["executed_action"].append(executed_action[0].detach().float().cpu().numpy())
    obs, _, dones, _ = env.step(dp_action)
    if bool(dones[0]):
      reason = _termination_reason(base_env)
      length = len(buffers["depth"])
      if length >= cfg.min_episode_len:
        done = np.zeros(length, dtype=np.bool_)
        done[-1] = True
        np.savez(
          out_dir / f"ep_{episodes:06d}.npz",
          **{key: np.stack(value).astype(np.float32) for key, value in buffers.items()},
          done=done,
          termination_reason=np.asarray(reason),
          terrain=np.asarray(cfg.terrain),
          mode=np.asarray(cfg.teacher_mode),
          expert_tag=np.asarray(tag),
          seed=np.int64(episode_seed),
          episode_index=np.int64(episodes),
          fps=np.int64(FPS),
        )
        frames += length
        survivals += int(reason == "time_out")
        episodes += 1
        print(f"[loco-correction] ep={episodes}/{cfg.num_episodes} seed={episode_seed} "
              f"steps={length} reason={reason}", flush=True)
      for value in buffers.values():
        value.clear()
      attempt_index += 1
      episode_seed = cfg.seed + attempt_index
      # Re-seed and explicitly reset so every retained episode has a correction-only
      # seed that can be reproduced independently. Clear all student state before
      # the first prediction in that episode.
      env.seed(episode_seed)
      obs, _ = env.reset()
      client.reset()

  env.close()
  manifest.update({
    "num_episodes": episodes,
    "num_frames": frames,
    "survival_rate": survivals / episodes if episodes else None,
    "client_stats": client.stats,
  })
  (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
  print(f"[loco-correction] {tag}: episodes={episodes} frames={frames} "
        f"survival={survivals}/{episodes} elapsed={time.time()-t0:.1f}s")
  print("[loco-correction] RESULT: PASS")


if __name__ == "__main__":
  run(tyro.cli(Config))
