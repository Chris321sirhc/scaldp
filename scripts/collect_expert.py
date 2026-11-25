"""Expert-half depth recorder (G11 Phase 1, P1.3) — sim side.

Loads a *frozen* blind/privileged locomotion expert, rolls it in the matching
depth-collection env (``collect_env_cfg``), and dumps per-episode ``.npz`` frames
of ``(depth, proprio state, expert action)``. A separate lerobot venv assembles
these into a LeRobotDataset (``scripts/assemble_lerobot.py``) — lerobot is kept
out of the sim image (torch-pin conflict), hence the neutral ``.npz`` seam.

This replaces the P0.3 spike's placeholder ``torch.zeros`` actions with the
expert's real actions, loaded exactly like ``unitree_rl_mjlab/scripts/play.py``
(``runner.load(..., load_cfg={"actor": True})`` -> ``get_inference_policy``). The
expert is fed the obs group matching its training (``blind -> actor`` 98-D,
``privileged -> teacher`` 285-D); the recorded ``state`` is always the 98-D
proprio (the DP is blind+depth), and the recorded ``action`` is always the
expert's *clean* action even when a DART-style perturbation is executed.

Run in the sim container, e.g.:

    podman run --rm --device nvidia.com/gpu=all --ipc=host \
      -v "$PWD/unitree_rl_mjlab:/workspace/unitree_rl_mjlab" \
      -v "$PWD/scripts:/workspace/scripts" \
      -v "$PWD/logs:/workspace/unitree_rl_mjlab/logs" \
      -v "$PWD/.cache/warp:/root/.cache/warp" \
      -e MUJOCO_GL=egl -e PYTHONPATH=/workspace/unitree_rl_mjlab \
      -e UNITREE_RL_MJLAB_PATH=/workspace/unitree_rl_mjlab \
      -w /workspace/unitree_rl_mjlab unitree-rl-mjlab:latest \
      python /workspace/scripts/collect_expert.py \
        --expert-task Unitree-G1-Rough --terrain rough --mode privileged \
        --checkpoint logs/rsl_rl/g1_velocity/<run>/model_10000.pt \
        --num-episodes 20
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

import src.tasks  # noqa: F401  (registers Unitree-G1-* tasks)
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from src.tasks.velocity.config.g1_perception.collect_env_cfg import (
  EXPERT_GROUP,
  MODES,
  TERRAINS,
  collect_env_cfg,
)
from src.tasks.velocity.config.g1_perception.nav_collect_env_cfg import (
  TERRAINS as NAV_TERRAINS,
  nav_collect_env_cfg,
)

TASK_FAMILIES = ("locomotion", "navigation")
ACTION_TARGETS = ("high_level", "end_to_end")


@dataclass(frozen=True)
class CollectConfig:
  expert_task: str
  """Task id whose RL config the expert was trained with (e.g. ``Unitree-G1-Rough``)."""
  checkpoint: str
  """Path to the frozen expert checkpoint (``model_*.pt``)."""
  task_family: Literal["locomotion", "navigation"] = "locomotion"
  """``locomotion`` (velocity experts, 50 Hz) or ``navigation`` (high-level nav
  policies over a frozen walker, ~5 Hz)."""
  terrain: str = "rough"
  """Terrain key. locomotion: flat|rough|pyramid|inverted. navigation: flat|obstacles."""
  mode: Literal["blind", "privileged"] = "privileged"
  """locomotion only: which obs group the expert consumes (blind->actor, privileged
  ->teacher). Ignored for navigation (the nav policy always consumes ``actor``)."""
  action_target: Literal["high_level", "end_to_end"] = "high_level"
  """navigation only. ``high_level``: record the 3-D velocity command the policy
  emits. ``end_to_end`` belongs to the separate synchronized 50 Hz
  ``collect_nav_stage2.py`` path and is rejected here."""
  state_group: str | None = None
  """Obs group recorded as ``state``. Defaults per family: locomotion->``actor``
  (98-D proprio), navigation->``state`` (9-D goal+proprio, scan stripped)."""
  low_level_policy_path: str | None = None
  """navigation only: the frozen low-level walker (run dir), set via
  ``G1_VELOCITY_POLICY_PATH`` before the nav env is built. MUST match the walker the
  high-level policy was trained with, or it acts out-of-distribution."""
  expert_tag: str | None = None
  """Dataset/subdir label. Defaults to ``<terrain>_<mode>`` (loco) / ``<terrain>`` (nav)."""
  num_envs: int = 4
  num_episodes: int = 20
  episode_length_s: float = 20.0
  min_episode_len: int = 8
  """Drop episodes shorter than this many frames (e.g. instant falls)."""
  action_noise: float = 0.0
  """Std of Gaussian noise added to the *executed* action (DART knob). The
  recorded action label stays the expert's clean action. 0 disables (BC-only)."""
  seed: int = 0
  out_root: str = "logs/collect"
  device: str | None = None
  max_steps: int | None = None
  """Safety cap on total control steps. Defaults to ``num_episodes * ep_steps * 4``."""


def _sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def run(cfg: CollectConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(cfg.seed)

  is_nav = cfg.task_family == "navigation"
  tag = cfg.expert_tag or (f"nav_{cfg.terrain}" if is_nav else f"{cfg.terrain}_{cfg.mode}")
  ckpt = Path(cfg.checkpoint)
  if not ckpt.exists():
    raise FileNotFoundError(f"checkpoint not found: {ckpt}")
  out_dir = Path(cfg.out_root) / tag
  out_dir.mkdir(parents=True, exist_ok=True)

  # Build the collection env. The high-level nav policy consumes ``actor``; the
  # recorded student ``state`` differs per family (see below).
  if is_nav:
    if cfg.action_target == "end_to_end":
      raise NotImplementedError(
        "end_to_end nav data must use scripts/collect_nav_stage2.py after the "
        "Stage-1 acceptance gate; this 5 Hz collector cannot produce valid 50 Hz "
        "joint labels (docs/current/perception-diffusion-roadmap.md P3.4)."
      )
    if not cfg.low_level_policy_path:
      raise ValueError("navigation requires --low-level-policy-path (the frozen walker)")
    # Pass the low-level walker EXPLICITLY: the nav factory freezes its
    # G1_VELOCITY_POLICY_PATH env-var default at import time, so setting the env var
    # here (after src.tasks is imported) would be ignored.
    env_cfg = nav_collect_env_cfg(
      cfg.terrain, low_level_policy_path=cfg.low_level_policy_path,
      play=False, episode_length_s=None,
    )
    expert_group = "actor"
    state_group = cfg.state_group or "state"
  else:
    env_cfg = collect_env_cfg(
      cfg.terrain, mode=cfg.mode, play=True, episode_length_s=cfg.episode_length_s
    )
    expert_group = EXPERT_GROUP[cfg.mode]
    state_group = cfg.state_group or "actor"
  env_cfg.scene.num_envs = cfg.num_envs

  agent_cfg = load_rl_cfg(cfg.expert_task)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  # Feed the expert the obs group matching its training. For a privileged locomotion
  # expert the 285-D obs lives in the collector's ``teacher`` group, so remap
  # actor -> teacher. Nav policies consume ``actor`` directly (remap is a no-op).
  train_cfg = asdict(agent_cfg)
  train_cfg["obs_groups"] = dict(train_cfg["obs_groups"])
  train_cfg["obs_groups"]["actor"] = (expert_group,)

  runner_cls = load_runner_cls(cfg.expert_task) or MjlabOnPolicyRunner
  runner = runner_cls(env, train_cfg, device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)
  # ``load_cfg={"actor": True}`` doesn't restore the iteration counter, so read it
  # straight from the checkpoint for provenance.
  expert_iters = int(torch.load(str(ckpt), map_location="cpu", weights_only=False)
                     .get("iter", -1))

  step_dt = float(getattr(env.unwrapped, "step_dt", 0.02))
  fps = int(round(1.0 / step_dt))
  # Use the built env's episode length (nav keeps its base 12 s to stay aligned with
  # its one-goal-per-episode resampling; loco uses the requested override).
  episode_length_s = float(getattr(env_cfg, "episode_length_s", cfg.episode_length_s))
  ep_steps = int(round(episode_length_s / step_dt))
  max_steps = cfg.max_steps or max(1, cfg.num_episodes * ep_steps * 4)

  # Provenance manifest (written up front so a crashed run is still traceable).
  manifest = {
    "expert_tag": tag,
    "expert_task": cfg.expert_task,
    "task_family": cfg.task_family,
    "terrain": cfg.terrain,
    "mode": cfg.mode,
    "action_target": cfg.action_target,
    "expert_group": expert_group,
    "state_group": state_group,
    "low_level_policy_path": cfg.low_level_policy_path,
    "checkpoint": str(ckpt),
    "checkpoint_sha256": _sha256(ckpt),
    "expert_iters": expert_iters,
    "seed": cfg.seed,
    "fps": fps,
    "num_envs": cfg.num_envs,
    "episode_length_s": episode_length_s,
    "action_noise": cfg.action_noise,
    "num_episodes_requested": cfg.num_episodes,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "config": asdict(cfg),
  }
  (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
  print(f"[collect] family={cfg.task_family} tag={tag} fps={fps} ep_steps={ep_steps} "
        f"expert_iters={expert_iters}")
  print(f"[collect] expert obs group -> {expert_group!r}; state group -> "
        f"{state_group!r}; action_target={cfg.action_target}; writing to {out_dir}")

  n = cfg.num_envs
  buf_depth: list[list[np.ndarray]] = [[] for _ in range(n)]
  buf_state: list[list[np.ndarray]] = [[] for _ in range(n)]
  buf_action: list[list[np.ndarray]] = [[] for _ in range(n)]

  episodes_done = 0
  frames_kept = 0

  def flush(i: int) -> None:
    nonlocal episodes_done, frames_kept
    T = len(buf_depth[i])
    if T >= cfg.min_episode_len:
      depth = np.stack(buf_depth[i]).astype(np.float32)   # (T,1,58,87)
      state = np.stack(buf_state[i]).astype(np.float32)   # (T,98)
      action = np.stack(buf_action[i]).astype(np.float32)  # (T,29)
      path = out_dir / f"ep_{episodes_done:06d}.npz"
      np.savez(
        path, depth=depth, state=state, action=action,
        fps=np.int64(fps), terrain=cfg.terrain, mode=cfg.mode, expert_tag=tag,
      )
      episodes_done += 1
      frames_kept += T
    buf_depth[i].clear()
    buf_state[i].clear()
    buf_action[i].clear()

  env.seed(cfg.seed)
  obs, _ = env.reset()
  t0 = time.time()
  for step in range(max_steps):
    if episodes_done >= cfg.num_episodes:
      break
    with torch.no_grad():
      act = policy(obs)  # clean expert action (deterministic mean in eval)

    depth = obs["camera"].detach().float().cpu().numpy()      # (n,1,58,87)
    state = obs[state_group].detach().float().cpu().numpy()   # (n,98) loco / (n,9) nav
    act_np = act.detach().float().cpu().numpy()               # (n,29) loco / (n,3) nav hi-level
    for i in range(n):
      buf_depth[i].append(depth[i])
      buf_state[i].append(state[i])
      buf_action[i].append(act_np[i])

    step_act = act
    if cfg.action_noise > 0.0:
      step_act = act + cfg.action_noise * torch.randn_like(act)

    obs, _, dones, _ = env.step(step_act)
    done_idx = torch.nonzero(dones, as_tuple=False).flatten().tolist()
    for i in done_idx:
      if episodes_done < cfg.num_episodes:
        flush(i)

  env.close()
  dt = time.time() - t0
  action_absmax = 0.0  # sanity: confirm we did not record all-zero actions.
  for f in sorted(out_dir.glob("ep_*.npz")):
    action_absmax = max(action_absmax, float(np.abs(np.load(f)["action"]).max()))
  print(
    f"[collect] DONE episodes={episodes_done} frames={frames_kept} "
    f"steps={step + 1} elapsed={dt:.1f}s action_absmax={action_absmax:.4f}"
  )
  if episodes_done == 0:
    print("[collect] RESULT: FAIL (no episodes reached min_episode_len)")
  elif action_absmax == 0.0:
    print("[collect] RESULT: FAIL (recorded actions are all zero)")
  else:
    print("[collect] RESULT: PASS")


def main() -> None:
  cfg = tyro.cli(CollectConfig)
  if cfg.task_family not in TASK_FAMILIES:
    raise ValueError(f"task_family must be one of {TASK_FAMILIES}")
  if cfg.action_target not in ACTION_TARGETS:
    raise ValueError(f"action_target must be one of {ACTION_TARGETS}")
  if cfg.task_family == "navigation":
    if cfg.terrain not in NAV_TERRAINS:
      raise ValueError(f"navigation terrain must be one of {NAV_TERRAINS}")
  else:
    if cfg.terrain not in TERRAINS:
      raise ValueError(f"locomotion terrain must be one of {TERRAINS}")
    if cfg.mode not in MODES:
      raise ValueError(f"mode must be one of {MODES}")
  run(cfg)


if __name__ == "__main__":
  main()
