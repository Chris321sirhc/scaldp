#!/usr/bin/env python
"""Train (or resume) an mjlab G1 task with **unconstrained** PPO on safe_rl's runner.

W-1 item I12; trainer configuration 2 (`.agent/decisions.md` 2026-08-17, trainer-path
ADR). This is the entry point the supervisor's four terrain specialists were produced
with, reimplemented here so we can *resume* them (D23) rather than only read them.

Not the same thing as `scripts/train_safe_mjlab.py`. That driver exists to run safe_rl's
*constrained* algorithms (P3O, PPOL_PID, ...) against our cost-emitting `-Safe` envs, and
it sends plain PPO through only as a side effect of its algorithm table. This one is
unconstrained PPO by construction: it hardcodes `class_name: "PPO"`, takes no algorithm
config, and never builds a cost manager. Two entry points, two intents; neither is a
superset of the other.

Provenance. The template is the supervisor's own `scripts/train_safe_rl.py` at
`karam_mjlab` commit `0f09c6f` (branch `g1-terrain-noisy-scan-cleanup`) -- the exact
commit `configs/karam_specialists/artifacts.json` records as the source of the four
provided checkpoints. It is snapshotted read-only at
`docs/reference/karam-train_safe_rl-0f09c6f.py.txt`; the branch is fetched as a
remote-tracking ref only and `karam_mjlab` HEAD stays at `f5bc444`. The same mapping
also exists generically in the vendored
`safe_rl/scripts/train/unitree_mjlab.py::convert_mjlab_ppo_cfg`, and the two agree.

`_to_safe_rl_cfg` below is a field-for-field reproduction of their `_to_safe_rl_cfg`:
**34 leaf fields, 34 matched, zero value differences**, verified by AST diff of the two
returned dict literals on 2026-08-18 rather than by reading them side by side. That
exactness is the point -- a silent divergence would resume training under different
hyperparameters than the checkpoint was produced with, and nothing would error.

Everything else -- CLI, `sys.path` handling, mjlab-before-torch import order, log root,
run-name derivation -- follows this repo's own conventions per the own-code convention
(`.agent/decisions.md` 2026-08-17). The reference is a template, not a file we ship.

Usage (inside `unitree-rl-mjlab:latest`, from /workspace):

    # fresh, from our own rl_cfg
    python scripts/train_ppo_safe_rl_mjlab.py Unitree-G1-Stairs --num_envs 4096

    # resume a provided specialist: restores weights, optimizer AND iteration counter
    python scripts/train_ppo_safe_rl_mjlab.py Unitree-G1-Stairs \
        --resume artifacts/karam_specialists/stairs/model_1999.pt \
        --num_envs 512 --max_iterations 2

Training anything beyond a smoke needs the 2026-08-14 hold lifted. The script does not
know about the hold; you do.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]


def _add_repo_paths() -> None:
  """Put `unitree_rl_mjlab` (for `src.*`) and `safe_rl` on the path.

  Mirrors `scripts/train_safe_mjlab.py`. `safe_rl` is **vendored, not pip-installed**:
  the distribution root is `safe_rl/` and the package is `safe_rl/safe_rl/`, so the repo
  root alone resolves `import safe_rl` to a namespace package with no submodules. The
  distribution root has to be on the path in its own right.
  """
  candidates = [
    os.environ.get("UNITREE_RL_MJLAB_PATH"),
    "/workspace/unitree_rl_mjlab",
    str(REPO_ROOT / "unitree_rl_mjlab"),
  ]
  for candidate in candidates:
    if candidate and Path(candidate).exists():
      if candidate not in sys.path:
        sys.path.insert(0, candidate)
      break
  for candidate in ("/workspace/safe_rl", str(REPO_ROOT / "safe_rl")):
    if Path(candidate).exists():
      if candidate not in sys.path:
        sys.path.insert(0, candidate)
      break
  if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "src"))


_add_repo_paths()

# Both must precede the mujoco import: MUJOCO_GL picks the GL backend at load time, and
# setting it afterwards leaves GLFW selected and offscreen rendering dead.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

# Import mjlab before torch: mjlab transitively loads a newer libstdc++/ICU, and if torch
# imports first it can pin the host's older one and break later mjlab imports.
import mjlab  # noqa: E402,F401
import mjlab.tasks  # noqa: E402,F401
import yaml  # noqa: E402
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg  # noqa: E402
from mjlab.utils.gpu import select_gpus  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.utils.wrappers import VideoRecorder  # noqa: E402

import src.tasks  # noqa: E402,F401  (registers the Unitree-G1-* ids)
from src.envs import build_env  # noqa: E402

from safe_rl.envs import make_env  # noqa: E402
from safe_rl.runners import OnPolicyRunner  # noqa: E402

DEFAULT_LOG_ROOT = "logs/safe_rl"


class _YamlDumper(yaml.Dumper):
  """Dumps the unrepresentable (None-typed leaves, tuples) as strings instead of failing."""


_YamlDumper.add_representer(
  None, lambda dumper, data: dumper.represent_scalar("tag:yaml.org,2002:str", repr(data))
)


def _dump_yaml(path: Path, data: Any) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w", encoding="utf-8") as stream:
    yaml.dump(data, stream, Dumper=_YamlDumper, sort_keys=False)


_RECORDER_STEP_RE = re.compile(r"(?:^|[-_])step[-_]?(\d+)(?:[-_.]|$)", re.IGNORECASE)


def video_capture_steps(
  total_iterations: int,
  steps_per_iteration: int,
  clip_count: int,
  video_length: int = 200,
) -> tuple[int, ...]:
  """Return distinct triggers spanning [0, total_steps - video_length] inclusively."""
  if total_iterations < 0 or steps_per_iteration <= 0 or clip_count < 0 or video_length <= 0:
    raise ValueError("iterations cannot be negative; steps, clips, and video_length must be positive")
  if clip_count == 0:
    return ()
  total_steps = total_iterations * steps_per_iteration
  if total_steps < video_length:
    raise ValueError("the rollout is shorter than one requested video clip")
  last_start = total_steps - video_length
  if clip_count > last_start + 1:
    raise ValueError("cannot schedule distinct clip triggers in the available rollout steps")
  if clip_count == 1:
    return (0,)
  return tuple((last_start * index) // (clip_count - 1) for index in range(clip_count))


def _sha256_file(path: Path) -> tuple[str, int]:
  digest = hashlib.sha256()
  size = 0
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
      size += len(block)
  return digest.hexdigest(), size


def _recorder_step(path: Path) -> int | None:
  match = _RECORDER_STEP_RE.search(path.name)
  return int(match.group(1)) if match else None


def create_media_manifest(
  run_dir: Path,
  video_dir: Path,
  capture_steps: Iterable[int],
  *,
  video_length: int,
  enabled: bool,
  policy_mode: str = "ppo_training",
  capture_error: str | None = None,
  publication: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Describe local rollout clips without making any logger or network call."""
  scheduled = tuple(int(step) for step in capture_steps)
  clips: list[dict[str, Any]] = []
  errors = [capture_error] if capture_error else []
  paths = list(video_dir.glob("*.mp4")) if enabled and video_dir.is_dir() else []
  paths.sort(
    key=lambda path: (
      _recorder_step(path) is None,
      _recorder_step(path) if _recorder_step(path) is not None else 0,
      path.name,
    )
  )
  expected = set(scheduled)
  parsed_steps = [_recorder_step(path) for path in paths]
  step_counts = {step: parsed_steps.count(step) for step in set(parsed_steps) if step is not None}
  missing_triggers = [step for step in scheduled if step not in step_counts]
  unexpected_triggers: list[dict[str, Any]] = []
  for path, recorder_step in zip(paths, parsed_steps):
    if recorder_step is None:
      unexpected_triggers.append({"clip_path": path.name, "recorder_step": None, "reason": "unparseable-filename"})
    elif recorder_step not in expected:
      unexpected_triggers.append({"clip_path": path.name, "recorder_step": recorder_step, "reason": "not-scheduled"})
    elif step_counts[recorder_step] > 1:
      unexpected_triggers.append({"clip_path": path.name, "recorder_step": recorder_step, "reason": "duplicate-trigger"})
  if missing_triggers:
    errors.append(f"missing capture triggers: {missing_triggers}")
  if unexpected_triggers:
    errors.append(f"unexpected capture triggers: {unexpected_triggers}")
  for path, recorder_step in zip(paths, parsed_steps):
    try:
      relative = path.relative_to(run_dir).as_posix()
    except ValueError:
      relative = str(path)
    record: dict[str, Any] = {
      "capture_step": recorder_step if recorder_step in expected else None,
      "recorder_step": recorder_step,
      "clip_path": relative,
    }
    try:
      record["sha256"], record["byte_size"] = _sha256_file(path)
    except OSError as error:
      record["sha256"] = None
      record["byte_size"] = None
      record["error"] = str(error)
      errors.append(f"{path}: {error}")
    clips.append(record)
  return {
    "schema_version": "ppo-training-media/v1",
    "enabled": enabled,
    "policy_mode": policy_mode,
    "video_length_frames": video_length,
    "requested_clip_count": len(scheduled),
    "capture_steps": list(scheduled),
    "clips": clips,
    "missing_triggers": missing_triggers,
    "unexpected_triggers": unexpected_triggers,
    "capture_error": "; ".join(errors) if errors else None,
    "publication": publication or {"status": "not-requested"},
  }


def write_media_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
  destination = run_dir / "media_manifest.json"
  destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  return destination


def publish_training_videos(
  run_dir: Path,
  clips: list[dict[str, Any]],
  *,
  logger_type: str,
  terminal_scalar_step: int,
) -> dict[str, Any]:
  """Publish one W&B Table at the terminal scalar step without advancing history."""
  if logger_type != "wandb" or not clips:
    return {"status": "not-requested"}
  try:
    import wandb

    if wandb.run is None:
      raise RuntimeError("W&B logger has no active run")
    table = wandb.Table(columns=["capture_step", "clip_path", "video"])
    for clip in clips:
      table.add_data(
        clip["capture_step"],
        clip["clip_path"],
        wandb.Video(str(run_dir / clip["clip_path"]), format="mp4"),
      )
    media_step = terminal_scalar_step
    wandb.log({"media/train_rollout": table}, step=media_step)
    return {
      "status": "published",
      "backend": "wandb_table",
      "key": "media/train_rollout",
      "step": media_step,
      "terminal_scalar_step": terminal_scalar_step,
      "same_step": True,
    }
  except Exception as error:  # noqa: BLE001 - media must not mask training/checkpoints
    return {"status": "error", "error": str(error), "key": "media/train_rollout"}


def _finish_runner_logger(runner: OnPolicyRunner, logger_type: str) -> str | None:
  """Flush the existing writer after media capture and finish it best-effort."""
  writer = getattr(runner, "writer", None)
  if writer is None:
    return None
  try:
    writer.flush()
    if logger_type == "wandb":
      import wandb

      wandb.finish()
    else:
      writer.close()
  except Exception as error:  # noqa: BLE001 - never replace a training failure
    return str(error)
  return None


def _to_safe_rl_cfg(agent_cfg: Any, logger: str, project: str, entity: str | None) -> dict[str, Any]:
  """mjlab's `RslRlOnPolicyRunnerCfg` -> the flat dict safe_rl's `OnPolicyRunner` expects.

  Field-for-field reproduction of `_to_safe_rl_cfg` in
  `docs/reference/karam-train_safe_rl-0f09c6f.py.txt` (34/34 leaf fields, no value
  differences, AST-verified 2026-08-18), which is the same mapping as the vendored
  `safe_rl/scripts/train/unitree_mjlab.py::convert_mjlab_ppo_cfg`. Applied to our
  `Unitree-G1-Stairs` rl_cfg it reproduces the provided specialists' own
  `params/agent.yaml`, which is the check that matters: the hyperparameters a resume
  continues under are then the ones the checkpoint was produced under.

  Two things about the shape are load bearing and easy to get wrong:

  - The runner fields (`num_steps_per_env`, `save_interval`, `logger`, ...) live at the
    **top level** for `OnPolicyRunner`, not nested under a `runner` key. Nesting them
    silently gives the runner its defaults instead of ours.
  - `empirical_normalization` stays False while `policy.actor_obs_normalization` is True:
    the normalizer belongs to safe_rl's `ActorCritic`, which is why the provided
    checkpoints carry `actor_obs_normalizer.*` inside `model_state_dict` rather than a
    separate `obs_norm_state_dict`. Flipping this moves the normalizer out of the policy
    and the provided checkpoints stop matching.
  """
  cfg = asdict(agent_cfg)
  actor, critic, algorithm = cfg["actor"], cfg["critic"], cfg["algorithm"]
  distribution = actor.get("distribution_cfg", {})
  return {
    "algorithm": {
      # Unconstrained. This driver has no algorithm table on purpose -- constrained
      # algorithms belong to scripts/train_safe_mjlab.py, which builds a cost env.
      "class_name": "PPO",
      "normalize_advantage_per_mini_batch": algorithm.get(
        "normalize_advantage_per_mini_batch", False
      ),
      "value_loss_coef": algorithm["value_loss_coef"],
      "clip_param": algorithm["clip_param"],
      "use_clipped_value_loss": algorithm["use_clipped_value_loss"],
      "desired_kl": algorithm["desired_kl"],
      "entropy_coef": algorithm["entropy_coef"],
      "gamma": algorithm["gamma"],
      "lam": algorithm["lam"],
      "max_grad_norm": algorithm["max_grad_norm"],
      "learning_rate": algorithm["learning_rate"],
      "num_learning_epochs": algorithm["num_learning_epochs"],
      "num_mini_batches": algorithm["num_mini_batches"],
      "schedule": algorithm["schedule"],
      "rnd_cfg": None,
      "symmetry_cfg": None,
    },
    "policy": {
      "class_name": "ActorCritic",
      "actor_type": "gaussian",
      "critic_type": "standard",
      "actor_obs_normalization": actor.get("obs_normalization", False),
      "critic_obs_normalization": critic.get("obs_normalization", False),
      "actor_kwargs": {
        "hidden_dims": list(actor["hidden_dims"]),
        "activation": actor["activation"],
        "init_noise_std": distribution.get("init_std", 1.0),
        "noise_std_type": distribution.get("std_type", "scalar"),
      },
      "critic_kwargs": {
        "hidden_dims": list(critic["hidden_dims"]),
        "activation": critic["activation"],
      },
    },
    "num_steps_per_env": cfg["num_steps_per_env"],
    "save_interval": cfg["save_interval"],
    "empirical_normalization": False,
    "logger": logger,
    "wandb_project": project,
    "wandb_entity": entity,
    "run_name": getattr(agent_cfg, "run_name", ""),
  }


def derive_run_name(task: str, seed: int, run_tag: str | None) -> str:
  """`[<purpose>.]<algo>-<terrain>-<mode>-s<seed>-<uid>`, via the twin.

  The twin (trudi.runs.naming) is the one Python implementation of the §4.1
  grammar (H-E31); this script no longer keeps its own dialect. Two deltas from
  the pre-twin name, both convention-aligned: the `-<contract>-` infix is gone
  (RUN_CONTRACT=cmdv1 is the arm's only value today, and §4.1 has no contract
  slot -- it rides config metadata), and the mode tokens are the §4.1 legend
  tokens (`uniformnoise`, not `unoise`), so a safe-rl name reads like every
  other run in the project. No live series used the old shape.

  RUN_TAG keeps working and lands in the purpose slot, so an existing
  submission line still produces a distinguishable name.
  """
  repo_root = Path(__file__).resolve().parents[1]
  if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))
  from scaldp.runs import naming as kit_naming  # noqa: PLC0415

  return kit_naming.run_name(
    task,
    algo=os.environ.get("RUN_ALGO", "p3o"),
    seed=seed,
    tag=run_tag,
  )


def _terrain_family(task_id: str) -> str:
  """Label for the audit summary, derived mechanically from the task id.

  `Unitree-G1-Slopes` -> `slopes`, `Unitree-G1-RandomRough` -> `random_rough`. This is a
  label written into `curriculum_audit_summary.json`, not a lookup key, so it is derived
  rather than mapped -- no second copy of the family table to drift.
  """
  tail = task_id.split("-")[-1]
  return re.sub(r"(?<!^)(?=[A-Z])", "_", tail).lower()


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description="Unconstrained PPO on safe_rl's OnPolicyRunner for an mjlab G1 task."
  )
  parser.add_argument("task_id", help="Registered mjlab task id, e.g. Unitree-G1-Stairs.")
  parser.add_argument("--num_envs", type=int, default=None)
  parser.add_argument(
    "--max_iterations",
    type=int,
    default=None,
    help="A COUNT of iterations to run this invocation, not an absolute target. safe_rl's "
    "learn() runs range(current_learning_iteration, current + count), so on a resume "
    "these are added on top of the restored counter. Same meaning as upstream's.",
  )
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--gpu", type=int, default=0, help="nvidia-smi GPU index (PCI order).")
  parser.add_argument(
    "--resume",
    metavar="CKPT",
    default=None,
    help="safe_rl checkpoint to resume from (model_*.pt). Restores policy weights, the "
    "Adam optimizer state and the learning-iteration counter.",
  )
  parser.add_argument(
    "--resume_at",
    type=int,
    default=None,
    help="Override the iteration index training resumes at. Default is safe_rl's own "
    "restored counter, which is the checkpoint's `iter` -- the supervisor's semantics "
    "exactly. Pass 2000 to skip the one-index overlap; see _resume().",
  )
  parser.add_argument(
    "--no_load_optimizer",
    action="store_true",
    help="Restore weights only. Turns a resume into a warm start; the LR schedule and "
    "Adam moments are lost, so do not use it for D23's resume path.",
  )
  parser.add_argument(
    "--clip_actions",
    type=float,
    default=None,
    help="bound actions to [-CLIP, CLIP] in the vec-env wrapper. Unset uses the agent "
    "config's own value, which is None for these tasks -- every PPO run to date trained "
    "UNCLIPPED. W-0d C2 sets 1.0 to train in the same bounded regime as the diffusion actor.",
  )
  parser.add_argument(
    "--curriculum_audit",
    action="store_true",
    help="record terrain reset transitions to curriculum_audit.jsonl and write "
    "curriculum_audit_summary.json at the end. W-0d C1 uses this; it is the same "
    "recorder trudi/runner.py attaches, so the two runs are directly comparable.",
  )
  parser.add_argument(
    "--video",
    action="store_true",
    help="capture rollout clips under media/train_rollout; disabled by default",
  )
  parser.add_argument("--video_length", type=int, default=200, help="frames per training clip")
  parser.add_argument(
    "--video_clips",
    type=int,
    default=5,
    help="number of evenly spaced clips when --video is enabled",
  )
  parser.add_argument("--experiment_name", default=None)
  parser.add_argument("--run_name", default=None, help="Overrides the derived <slug>-s<seed>.")
  parser.add_argument("--run_tag", default=None, help="Middle segment of the derived run name.")
  parser.add_argument("--log_dir", default=DEFAULT_LOG_ROOT)
  parser.add_argument("--logger", default="tensorboard", choices=["tensorboard", "wandb", "neptune"])
  parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "unitree_rl_mjlab"))
  parser.add_argument("--wandb_entity", default=None)
  parser.add_argument(
    "--dry_run",
    action="store_true",
    help="Build env, runner and (if given) the resume, print the restored state, then "
    "exit without calling learn(). The resume proof that costs no training.",
  )
  return parser


def _resume(runner: OnPolicyRunner, checkpoint: Path, *, load_optimizer: bool, resume_at: int | None) -> dict[str, Any]:
  """Load a safe_rl checkpoint and report exactly what came back.

  **Semantics are the supervisor's, unchanged.** Their `scripts/train_safe_rl.py` calls
  `runner.load(str(path))` -- taking safe_rl's default `load_optimizer=True` -- and then
  `runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)`. This
  function does the same thing, and by default moves the counter nowhere.

  What safe_rl does on load (`safe_rl/safe_rl/runners/on_policy_runner.py:619`):
  `ActorCritic.load_state_dict` returns True **unconditionally**, so `resumed_training`
  is always truthy, so the Adam state is restored and `current_learning_iteration` is
  set to the checkpoint's `iter` (1999 for the provided set). `learn()` then runs
  `range(current_learning_iteration, current_learning_iteration + count)`.

  Two consequences worth stating rather than discovering:

  - Because `save()` writes the index of the iteration that just *completed*, a resume
    replays index 1999 for its first iteration. That is upstream's behaviour and we keep
    it, so our runs and theirs are directly comparable. `--resume_at 2000` opts out.
  - Because the load path never checks anything, a *mismatched* checkpoint is accepted
    in silence. Nothing here can prevent that, so everything restored is printed.
  """
  import torch

  before = runner.current_learning_iteration
  optimizer_before = copy.deepcopy(runner.alg.optimizer.state_dict())
  runner.load(str(checkpoint), load_optimizer=load_optimizer)
  restored = runner.current_learning_iteration

  raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
  optimizer_state = raw.get("optimizer_state_dict", {}).get("state", {})
  moments = sum(
    1 for slot in optimizer_state.values() if isinstance(slot, dict) and "exp_avg" in slot
  )
  changed = (
    load_optimizer
    and repr(runner.alg.optimizer.state_dict()) != repr(optimizer_before)
  )
  print(f"[resume] checkpoint            : {checkpoint}")
  print(f"[resume] checkpoint keys       : {sorted(raw)}")
  print(f"[resume] checkpoint iter       : {raw.get('iter')}")
  print(f"[resume] counter before/after  : {before} -> {restored}")
  print(f"[resume] optimizer param groups: {len(raw.get('optimizer_state_dict', {}).get('param_groups', []))}")
  print(f"[resume] optimizer Adam moments: {moments} tensors carrying exp_avg")
  print(f"[resume] optimizer state changed by load: {changed}")

  start_at = restored if resume_at is None else resume_at
  runner.current_learning_iteration = start_at
  note = "safe_rl default (upstream semantics)" if resume_at is None else "--resume_at override"
  print(f"[resume] training resumes at iteration {start_at}  [{note}]")
  return {
    "checkpoint": str(checkpoint),
    "checkpoint_iter": raw.get("iter"),
    "restored_counter": restored,
    "resumes_at": start_at,
    "resume_semantics": "upstream" if resume_at is None else "resume_at-override",
    "optimizer_loaded": bool(load_optimizer),
    "optimizer_state_changed": bool(changed),
    "adam_moment_tensors": moments,
  }


def main() -> None:
  args = build_parser().parse_args()

  if args.task_id not in list_tasks():
    raise SystemExit(f"Unknown task_id {args.task_id!r}; try scripts/list_envs.py")

  env_cfg = load_env_cfg(args.task_id)
  agent_cfg = load_rl_cfg(args.task_id)
  if args.experiment_name is not None:
    agent_cfg.experiment_name = args.experiment_name
  if args.num_envs is not None:
    env_cfg.scene.num_envs = args.num_envs
  agent_cfg.seed = args.seed
  env_cfg.seed = args.seed

  run_name = args.run_name or derive_run_name(args.task_id, args.seed, args.run_tag)
  agent_cfg.run_name = run_name
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  run_dir = Path(args.log_dir) / agent_cfg.experiment_name / f"{stamp}_{run_name}"

  gpu_ids = None if args.device == "cpu" else [args.gpu]
  selected, _ = select_gpus(gpu_ids)
  os.environ["CUDA_VISIBLE_DEVICES"] = "" if selected is None else ",".join(map(str, selected))
  device = "cpu" if os.environ["CUDA_VISIBLE_DEVICES"] == "" else "cuda:0"
  configure_torch_backends()

  train_cfg = _to_safe_rl_cfg(agent_cfg, args.logger, args.wandb_project, args.wandb_entity)
  iterations = agent_cfg.max_iterations if args.max_iterations is None else args.max_iterations
  if args.video and args.video_length <= 0:
    raise SystemExit("--video_length must be positive when --video is enabled")
  if args.video and args.video_clips < 0:
    raise SystemExit("--video_clips cannot be negative")
  steps_per_iteration = int(train_cfg["num_steps_per_env"])
  capture_steps = (
    video_capture_steps(iterations, steps_per_iteration, args.video_clips, args.video_length)
    if args.video else ()
  )
  video_dir = run_dir / "media" / "train_rollout"

  print(f"[INFO] safe_rl PPO (unconstrained) on {args.task_id}")
  print(f"[INFO] device={device} seed={args.seed} num_envs={env_cfg.scene.num_envs}")
  print(f"[INFO] run_dir={run_dir}")

  env = build_env(env_cfg, device, render_mode="rgb_array" if args.video else None)
  base_env = env
  if args.video:
    scheduled_steps = set(capture_steps)
    env = VideoRecorder(
      env,
      video_folder=video_dir,
      step_trigger=lambda step: step in scheduled_steps,
      video_length=args.video_length,
      disable_logger=True,
    )
    print(f"[INFO] training video capture -> {video_dir} at steps {list(capture_steps)}")

  # The recorder is attached to the ENV, not to the trainer -- curriculums.py reads
  # `env._curriculum_audit`. trudi/runner.py:279 attaches the identical object the same
  # way, which is what makes a PPO run comparable to a Base TruDi one.
  curriculum_audit = None
  if args.curriculum_audit:
    from src.tasks.velocity.mdp.curriculums import TerrainCurriculumAudit

    curriculum_audit = TerrainCurriculumAudit(
      run_dir / "curriculum_audit.jsonl", args.task_id, _terrain_family(args.task_id)
    )
    setattr(base_env, "_curriculum_audit", curriculum_audit)
    print(f"[INFO] curriculum audit -> {curriculum_audit.path}")

  clip_actions = (
    args.clip_actions if args.clip_actions is not None
    else getattr(agent_cfg, "clip_actions", None)
  )
  print(f"[INFO] clip_actions={clip_actions}")
  vec_env = make_env(env_id=args.task_id, env=env, clip_actions=clip_actions)

  # Snapshot the config BEFORE the runner sees it: safe_rl mutates train_cfg in place
  # (it pops class_name), so a snapshot taken afterwards no longer describes the run.
  # This is also what makes the run reconstructable, and it is the same file layout the
  # provided specialists ship as params/agent.yaml.
  _dump_yaml(run_dir / "params" / "agent.yaml", copy.deepcopy(train_cfg))
  _dump_yaml(run_dir / "params" / "env.yaml", asdict(env_cfg))

  runner = OnPolicyRunner(vec_env, train_cfg, log_dir=str(run_dir), device=device)
  # Both trees, as the reference does: this driver's repo and the task registry's.
  runner.add_git_repo_to_log(__file__)
  runner.add_git_repo_to_log(src.tasks.__file__)

  resume_report: dict[str, Any] | None = None
  if args.resume is not None:
    checkpoint = Path(args.resume).expanduser()
    if not checkpoint.is_absolute():
      checkpoint = (Path.cwd() / checkpoint).resolve()
    if not checkpoint.is_file():
      raise SystemExit(f"resume checkpoint not found: {checkpoint}")
    resume_report = _resume(
      runner,
      checkpoint,
      load_optimizer=not args.no_load_optimizer,
      resume_at=args.resume_at,
    )
    _dump_yaml(run_dir / "params" / "resume.yaml", resume_report)

  if args.dry_run:
    print("[INFO] --dry_run: runner built, nothing trained")
    close_error = None
    try:
      env.close()
    except Exception as error:  # noqa: BLE001 - preserve the dry-run result
      close_error = str(error)
    if curriculum_audit is not None:
      if getattr(base_env, "_curriculum_audit", None) is curriculum_audit:
        delattr(base_env, "_curriculum_audit")
      try:
        curriculum_audit.close()
      except Exception as error:  # noqa: BLE001 - preserve the dry-run result
        close_error = "; ".join(filter(None, [close_error, f"audit close failed: {error}"]))
    manifest = create_media_manifest(
      run_dir,
      video_dir,
      capture_steps,
      video_length=args.video_length,
      enabled=args.video,
      capture_error=close_error or "dry_run: no training rollout captured" if args.video else None,
    )
    try:
      write_media_manifest(run_dir, manifest)
    except OSError as error:
      print(f"[WARN] media manifest write failed: {error}")
    return

  start = runner.current_learning_iteration
  try:
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)
    print(f"[INFO] iterations {start} -> {runner.current_learning_iteration}")
  finally:
    capture_errors: list[str] = []
    try:
      env.close()
    except Exception as error:  # noqa: BLE001 - capture failures cannot destroy checkpoints
      capture_errors.append(f"recorder close failed: {error}")
    if curriculum_audit is not None:
      # close() writes curriculum_audit_summary.json. Do it in `finally` so a crash
      # mid-run still leaves the reset census that was collected up to that point.
      if getattr(base_env, "_curriculum_audit", None) is curriculum_audit:
        delattr(base_env, "_curriculum_audit")
      try:
        curriculum_audit.close()
        print(f"[INFO] curriculum audit summary -> {curriculum_audit.summary_path}")
      except Exception as error:  # noqa: BLE001 - do not mask a training failure
        capture_errors.append(f"audit close failed: {error}")
    manifest = create_media_manifest(
      run_dir,
      video_dir,
      capture_steps,
      video_length=args.video_length,
      enabled=args.video,
      capture_error="; ".join(capture_errors) if capture_errors else None,
    )
    publication = publish_training_videos(
      run_dir,
      manifest["clips"],
      logger_type=args.logger,
      terminal_scalar_step=int(getattr(runner, "current_learning_iteration", start)),
    )
    manifest["publication"] = publication
    if publication.get("status") == "error":
      prior = manifest.get("capture_error")
      upload_error = f"video upload failed: {publication['error']}"
      manifest["capture_error"] = "; ".join(filter(None, [prior, upload_error]))
    logger_error = _finish_runner_logger(runner, args.logger)
    if logger_error:
      manifest["logger_shutdown_error"] = logger_error
    try:
      write_media_manifest(run_dir, manifest)
    except OSError as error:
      print(f"[WARN] media manifest write failed: {error}")


if __name__ == "__main__":
  main()
