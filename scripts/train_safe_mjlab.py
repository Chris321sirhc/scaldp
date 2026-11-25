#!/usr/bin/env python
"""Train our G1 mjlab tasks with safe_rl's constrained algorithms (P3O, PPOL_PID, CUP…).

This is our thin, repo-owned driver. It keeps ``safe_rl`` pristine (used *only* for
its algorithms/runner + VecEnv adapter) and fixes the one integration gap in
``safe_rl/scripts/train/unitree_mjlab.py``: that script builds a plain
``ManagerBasedRlEnv``, which never emits costs. For ``-Safe`` tasks we must build our
cost-emitting ``ManagerBasedSafeRlEnv`` so ``env.cost_limits`` and ``info["costs"]``
exist for the safe algorithm. We do that via ``src.envs.build_env`` (dispatches on the
cfg type), then hand the env to safe_rl's ``make_env`` + ``OnPolicyRunner``.

An equivalent one-line fix to safe_rl's own script is kept (unapplied) at
``patches/safe-rl-build-env.patch`` as an alternative.

Usage (inside the container; the JUWELS wrapper containers/juwels-safe-run.sh is
retired into containers/retired/juwels/):
    python scripts/train_safe_mjlab.py Unitree-G1-Flat-Safe \
        --config configs/safe_rl/p3o.yaml --num_envs 4096

For plain (unconstrained) PPO on non-Safe tasks, use the mjlab path
(containers/kit-run.sh on KIT, `make` locally) instead.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# FastSAC/FastTD3 decorate their loss fns with ``@torch.compile``, which JIT-builds
# Triton/Inductor kernels needing a C compiler at runtime — absent in the apptainer image
# (and we don't rebuild it). Disable Dynamo so those algos run eagerly (functionally
# identical, just slower). Set before torch is imported. Override with TORCHDYNAMO_DISABLE=0
# if a future image ships a compiler. Harmless for on-policy algos (they don't compile).
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")


def _add_unitree_repo_to_path() -> None:
  """Make the unitree_rl_mjlab ``src`` package importable (mirrors safe_rl)."""
  explicit = os.environ.get("UNITREE_RL_MJLAB_PATH")
  candidates = [explicit] if explicit else []
  candidates += [
    "/workspace/unitree_rl_mjlab",
    str(Path(__file__).resolve().parents[1] / "unitree_rl_mjlab"),
  ]
  for candidate in candidates:
    if candidate and Path(candidate).exists() and candidate not in sys.path:
      sys.path.insert(0, candidate)
      return


_add_unitree_repo_to_path()

# Import mjlab before torch: mjlab transitively loads a newer libstdc++/ICU; if torch
# imports first it can pin the host's older libstdc++ and break later mjlab imports.
import mjlab  # noqa: E402,F401
import mjlab.tasks  # noqa: E402,F401
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg  # noqa: E402
from mjlab.utils.gpu import select_gpus  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.utils.wrappers import VideoRecorder  # noqa: E402

import src.tasks  # noqa: E402,F401  (registers Unitree-* tasks, incl. -Safe)
from src.envs import build_env  # noqa: E402  (our cfg->env dispatch: Safe cfg -> cost env)

import yaml  # noqa: E402

from safe_rl.envs import make_env  # noqa: E402
from safe_rl.runners import OffPolicyRunner, OnPolicyRunner  # noqa: E402

# safe_rl algorithms selectable via --config's algorithm.class_name. On-policy runs
# through OnPolicyRunner (runner fields flattened into train_cfg); off-policy through
# OffPolicyRunner (runner fields kept nested under train_cfg["runner"]).
ON_POLICY_ALGORITHMS = {"PPO", "P3O", "PPOL_PID", "CUP", "REPPO", "Distillation"}
OFF_POLICY_ALGORITHMS = {"FastSAC", "FastTD3", "SAC", "TD3", "SafeSAC"}


def load_train_cfg(config_path: str) -> tuple[dict[str, Any], int, str, str, bool]:
  """Parse a safe_rl YAML into (train_cfg, max_iterations, experiment_name, alg, off_policy).

  Mirrors safe_rl/scripts/train/unitree_mjlab.py::load_safe_rl_yaml. The ``runner``
  block carries runner fields plus ``experiment_name``/``max_iterations``. For the
  on-policy ``OnPolicyRunner`` those fields are spread into ``train_cfg``; for the
  off-policy ``OffPolicyRunner`` they must stay nested under ``train_cfg["runner"]``.
  """
  with open(config_path, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
  alg_name = cfg["algorithm"].get("class_name", "PPO")
  off_policy = alg_name in OFF_POLICY_ALGORITHMS
  runner_cfg = dict(cfg.get("runner", {}))
  experiment_name = runner_cfg.pop("experiment_name", "")
  max_iterations = int(runner_cfg.pop("max_iterations", 1000))
  runner_cfg.setdefault("save_interval", 50)
  if off_policy:
    runner_cfg.setdefault("num_steps_per_env", 1)
    train_cfg: dict[str, Any] = {
      "algorithm": cfg["algorithm"],
      "policy": cfg["policy"],
      "runner": runner_cfg,
    }
  else:
    runner_cfg.setdefault("num_steps_per_env", 24)
    runner_cfg.setdefault("empirical_normalization", False)
    train_cfg = {
      "algorithm": cfg["algorithm"],
      "policy": cfg["policy"],
      **runner_cfg,
    }
  return train_cfg, max_iterations, experiment_name, alg_name, off_policy


def _num_obs(vec_env: Any) -> int:
  """Actor observation dimension (matches what the runner feeds the policy)."""
  obs, _ = vec_env.get_observations()
  return int(obs.shape[-1])


def export_onnx_on_policy(runner: OnPolicyRunner, vec_env: Any, base_env: Any,
                          out_dir: Path, run_name: str) -> Path:
  """Export an on-policy safe_rl actor to deploy-compatible ``exported/policy.onnx``.

  safe_rl's on-policy ``GaussianActor``/``ActorCritic``/``OnPolicyRunner`` never grew an
  ``as_onnx``/``export_policy_to_onnx`` (only its off-policy side did), so we fill that
  gap repo-side rather than patch the submodule. The exported graph mirrors training-time
  inference — ``policy.act_inference(obs_normalizer(obs))``, deterministic mean — with the
  same I/O contract as the PPO path (input ``obs`` -> output ``actions``, opset 18) and the
  same mjlab deploy metadata.
  """
  import torch
  from torch import nn

  num_obs = _num_obs(vec_env)
  policy = runner.alg.policy
  obs_normalizer = runner.obs_normalizer
  try:
    orig_device = next(policy.parameters()).device
  except StopIteration:
    orig_device = torch.device("cpu")
  was_training = policy.training

  class OnnxPolicy(nn.Module):
    def __init__(self) -> None:
      super().__init__()
      # Reference the live modules (no deepcopy: policies may hold hooks/compiled
      # submodules). Export on CPU, then restore the original device/mode below.
      self.obs_normalizer = obs_normalizer
      self.policy = policy

    def forward(self, obs: "torch.Tensor") -> "torch.Tensor":
      return self.policy.act_inference(self.obs_normalizer(obs))

  model = OnnxPolicy().to("cpu").eval()
  out_dir.mkdir(parents=True, exist_ok=True)
  onnx_path = out_dir / "policy.onnx"
  dummy = torch.zeros(1, num_obs)
  try:
    torch.onnx.export(
      model,
      (dummy,),
      str(onnx_path),
      export_params=True,
      opset_version=18,
      input_names=["obs"],
      output_names=["actions"],
    )
  finally:
    policy.to(orig_device)
    obs_normalizer.to(orig_device)
    if was_training:
      policy.train()
  # Best-effort deploy metadata (joint names, default pose, action scale…): the same
  # mjlab utilities the PPO path uses. Skip with a warning if the API/env differs.
  try:
    from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata

    attach_metadata_to_onnx(str(onnx_path), get_base_metadata(base_env, run_name))
  except Exception as exc:  # noqa: BLE001
    print(f"[WARN] ONNX metadata not attached ({exc}); policy.onnx still written.")
  print(f"[ONNX] exported -> {onnx_path}")
  return onnx_path


def log_videos_to_wandb(video_dir: Path, base_step: int, key: str = "Videos/train") -> None:
  """Surface the mp4s written by ``VideoRecorder`` into the active wandb run.

  The safe_rl runners write rollout videos to disk but never log them to wandb (unlike
  mjlab's own runner), so safe-algo runs otherwise show *no video* in the wandb UI where
  runs are compared. Neither runner calls ``wandb.finish()``, so the run is still open
  here; we log each clip at a step above the last training step (monotonic) so they land
  as a single media panel with a slider, then finalize the run.
  """
  try:
    import wandb
  except ImportError:
    return
  if wandb.run is None:
    return

  def _step(path: Path) -> int:
    digits = "".join(c for c in path.stem if c.isdigit())
    return int(digits) if digits else 0

  mp4s = sorted(video_dir.glob("*.mp4"), key=_step)
  for i, path in enumerate(mp4s):
    wandb.log({key: wandb.Video(str(path), format="mp4")}, step=base_step + 1 + i)
  print(f"[wandb] logged {len(mp4s)} rollout video(s) from {video_dir}")
  wandb.finish()


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description="Train Unitree mjlab -Safe tasks with safe_rl.")
  p.add_argument("task_id", help="Registered mjlab task id, e.g. Unitree-G1-Flat-Safe.")
  p.add_argument("--config", required=True, help="safe_rl YAML config (selects the algorithm).")
  p.add_argument("--num_envs", type=int, default=None)
  p.add_argument("--max_iterations", type=int, default=None)
  p.add_argument("--seed", type=int, default=None)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--gpu_ids", nargs="*", default=["0"], help="GPU ids, or 'all'.")
  p.add_argument("--video", action="store_true")
  p.add_argument("--video_length", type=int, default=200)
  p.add_argument("--video_interval", type=int, default=2000)
  p.add_argument("--logger", default=None, choices=[None, "tensorboard", "wandb", "neptune"])
  p.add_argument("--experiment_name", default=None)
  p.add_argument("--run_name", default=None)
  p.add_argument("--log_dir", default="logs/safe_rl")
  p.add_argument(
    "--export_only",
    default=None,
    metavar="CKPT",
    help="Skip training: load this model_*.pt and export exported/policy.onnx next to it "
    "(backfills ONNX for finished on-policy runs). No wandb run is created.",
  )
  return p


def main() -> None:
  args = build_parser().parse_args()

  if args.task_id not in list_tasks():
    raise SystemExit(f"Unknown task_id '{args.task_id}'.")

  train_cfg, max_iterations, cfg_experiment, alg_name, off_policy = load_train_cfg(args.config)
  if alg_name not in ON_POLICY_ALGORITHMS | OFF_POLICY_ALGORITHMS:
    raise SystemExit(
      f"Algorithm '{alg_name}' is not supported by this driver "
      f"(on-policy {sorted(ON_POLICY_ALGORITHMS)}, off-policy {sorted(OFF_POLICY_ALGORITHMS)})."
    )
  if args.max_iterations is not None:
    max_iterations = args.max_iterations
  # logger / run_name live at top level for OnPolicyRunner, nested for OffPolicyRunner.
  cfg_scope = train_cfg["runner"] if off_policy else train_cfg
  if args.export_only:
    cfg_scope["logger"] = "tensorboard"  # backfill: never spin up a wandb run
  elif args.logger is not None:
    cfg_scope["logger"] = args.logger
  if args.run_name is not None:
    cfg_scope["run_name"] = args.run_name

  # GPU selection (single-GPU; multi-GPU/torchrunx is out of scope here).
  gpu_ids: list[int] | str | None
  if args.device == "cpu":
    gpu_ids = None
  elif len(args.gpu_ids) == 1 and args.gpu_ids[0] == "all":
    gpu_ids = "all"
  else:
    gpu_ids = [int(g) for g in args.gpu_ids]
  selected_gpus, _ = select_gpus(gpu_ids)
  os.environ["CUDA_VISIBLE_DEVICES"] = "" if selected_gpus is None else ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"
  device = "cpu" if os.environ["CUDA_VISIBLE_DEVICES"] == "" else "cuda:0"

  configure_torch_backends()

  env_cfg = load_env_cfg(args.task_id)
  agent_cfg = load_rl_cfg(args.task_id)
  if args.num_envs is not None:
    env_cfg.scene.num_envs = args.num_envs
  if args.seed is not None:
    env_cfg.seed = args.seed
    agent_cfg.seed = args.seed

  experiment_name = args.experiment_name or cfg_experiment or agent_cfg.experiment_name
  run_name = args.run_name if args.run_name is not None else ""
  if args.export_only:
    # Backfill: reuse the checkpoint's own run dir so exported/ lands beside it.
    log_dir = Path(args.export_only).resolve().parent
  else:
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if run_name:
      log_dir_name += f"_{run_name}"
    log_dir = Path(args.log_dir) / experiment_name / log_dir_name
  log_dir.mkdir(parents=True, exist_ok=True)

  # Persist the reconstructable training config so eval/replay can rebuild the exact
  # policy (incl. the safe-RL cost_critic) via its params/agent.yaml lookup. safe_rl's
  # runners never write this, and they mutate train_cfg in place (pop class_name, inject
  # num_costs), so snapshot a deep copy here BEFORE constructing the runner below.
  if not args.export_only:
    import copy

    params_dir = log_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    with (params_dir / "agent.yaml").open("w", encoding="utf-8") as params_file:
      yaml.safe_dump(copy.deepcopy(train_cfg), params_file, sort_keys=False)

  print(f"[INFO] safe_rl {alg_name} on {args.task_id} | device={device} | logdir={log_dir}")

  # Build our env: a -Safe cfg (ManagerBasedSafeRlEnvCfg) yields the cost-emitting
  # ManagerBasedSafeRlEnv; any other cfg yields the plain env. THIS is the fix.
  env = build_env(env_cfg, device=device, render_mode="rgb_array" if args.video else None)
  if args.video:
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "train",
      step_trigger=lambda step: step % args.video_interval == 0,
      video_length=args.video_length,
      disable_logger=True,
    )

  vec_env = make_env(
    env_id=args.task_id, env=env, clip_actions=getattr(agent_cfg, "clip_actions", None)
  )
  base_env = getattr(env, "unwrapped", env)  # underlying mjlab env, for deploy metadata
  exported_dir = log_dir / "exported"

  runner_cls = OffPolicyRunner if off_policy else OnPolicyRunner
  runner = runner_cls(vec_env, train_cfg, log_dir=str(log_dir), device=device)
  runner.add_git_repo_to_log(src.tasks.__file__)

  # Backfill mode: load a finished checkpoint and export ONNX only (no training, no wandb).
  if args.export_only:
    runner.load(args.export_only)
    if off_policy:
      runner.export_policy_to_onnx(str(exported_dir))  # safe_rl's own off-policy exporter
    else:
      export_onnx_on_policy(runner, vec_env, base_env, exported_dir, run_name or "local")
    env.close()
    return

  runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)

  # Deploy-compatible ONNX (safe_rl's on-policy path has no exporter; off-policy does).
  wandb_run_name = run_name or (experiment_name if experiment_name else "local")
  if off_policy:
    runner.export_policy_to_onnx(str(exported_dir))
  else:
    export_onnx_on_policy(runner, vec_env, base_env, exported_dir, wandb_run_name)

  # Close the env FIRST so VideoRecorder flushes its final (in-progress) clip to disk,
  # then surface every rollout mp4 into the still-open wandb run (the runners never do),
  # so all algorithms show the same metrics + videos in wandb for side-by-side comparison.
  env.close()
  if args.video:
    log_videos_to_wandb(log_dir / "videos" / "train", base_step=max_iterations)


if __name__ == "__main__":
  main()
