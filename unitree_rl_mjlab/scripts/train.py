"""Script to train RL agent with RSL-RL."""

import fcntl
import json
import logging
import math
import os
import re
import signal
import sys
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import tyro

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from src.envs.logging_config import load_logging, ppo_defaults, resolve_save_interval, resolved_logging
from src.envs.training_video import align_recorder, make_training_recorder


_NUMBERED_CHECKPOINT = re.compile(r"^model_(\d+)\.pt$")
_RUN_IDENTITY = "ppo_run_identity.json"
_PENDING_LEG = "leg_pending.json"
_LEGS = "legs.jsonl"
_COMPLETE = "run_complete.json"
_ONLINE = "online.json"
_ONLINE_CONFIG_FIELDS = ("experiment_name", "run_name", "seed", "max_iterations")
_LEG_SCHEMA_VERSION = 1
_DEPTH_TASK_IDS = {"Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"}
# PF2b (privfb): KD-only privileged teacher route. Deliberately NOT in
# _DEPTH_TASK_IDS: the schema-2 obs_groups guard and depth stamp below keep
# applying to the old ids only.
_PRIVILEGED_TASK_IDS = {
  "Unitree-Go2-Rough-G1Cmd-Depth-Privileged",
  "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
}
_PRIVILEGED_OBS_GROUPS = {"actor": ("critic",), "critic": ("critic",)}


class _StopRequested(Exception):
  """SIGTERM interrupts the leg; only already-published checkpoints count."""


def latest_numbered_checkpoint(run_dir: Path) -> Path | None:
  """Return the highest numbered PPO checkpoint, ignoring final/backup files."""
  checkpoints = []
  for path in run_dir.glob("model_*.pt"):
    match = _NUMBERED_CHECKPOINT.fullmatch(path.name)
    if match and path.is_file():
      checkpoints.append((int(match.group(1)), path))
  return max(checkpoints, key=lambda item: item[0])[1] if checkpoints else None


def _progress(path: Path | None, num_envs: int, steps_per_env: int) -> tuple[int, int]:
  """Return (transitions, completed iterations) from model_k.pt or an empty run."""
  if path is None:
    return 0, 0
  if num_envs <= 0 or steps_per_env <= 0:
    raise ValueError("num_envs and steps_per_env must be positive")
  match = _NUMBERED_CHECKPOINT.fullmatch(path.name)
  if match is None:
    raise ValueError(f"Not a numbered PPO checkpoint: {path}")
  checkpoint_iteration = int(match.group(1))
  completed_iterations = checkpoint_iteration + 1
  transitions = completed_iterations * int(num_envs) * int(steps_per_env)
  return transitions, completed_iterations


def _target_progress(target_iterations: int, num_envs: int, steps_per_env: int) -> tuple[int, int]:
  if target_iterations <= 0 or num_envs <= 0 or steps_per_env <= 0:
    raise ValueError("target_iterations, num_envs, and steps_per_env must be positive")
  return target_iterations * num_envs * steps_per_env, target_iterations


def _compare_progress(completed_transitions: int, target_transitions: int) -> str:
  """Refuse repeat/decrease targets; allow only a strictly larger transition budget."""
  if target_transitions <= completed_transitions:
    return "reached"
  return "extend"


def _scrub_object_addresses(value: object) -> object:
  """Drop process-local object addresses from a resolved-config tree.

  mjlab config objects stringify callables as '<function name at 0x...>' (and
  classes likewise). The address changes in every process, so an unchanged
  resubmission would always fail the drift check against a baseline captured
  by another process. Both sides are scrubbed before comparison; the stored
  baseline keeps its original form.
  """
  if isinstance(value, str):
    return re.sub(r" at 0x[0-9a-fA-F]+>", ">", value)
  if isinstance(value, list):
    return [_scrub_object_addresses(item) for item in value]
  if isinstance(value, dict):
    return {key: _scrub_object_addresses(item) for key, item in value.items()}
  return value


def _verify_config(baseline: dict | None, requested: dict) -> None:
  if baseline is not None:
    if _scrub_object_addresses(baseline) != _scrub_object_addresses(requested):
      raise RuntimeError("PPO config differs from the original run (only max_iterations may increase); use a new name")


def _validate_budget(previous_target: int, completed: int, requested_target: int) -> str:
  if requested_target < previous_target:
    raise RuntimeError(f"PPO target cannot decrease from {previous_target} to {requested_target} transitions")
  return _compare_progress(completed, requested_target)


def _validate_wandb_resume(identity: dict, enabled: bool, has_checkpoint: bool) -> None:
  if enabled and not identity.get("wandb_run_id") and (
    identity.get("wandb_init_started") or has_checkpoint
  ):
    raise RuntimeError("Cannot reopen a PPO W&B run without its saved id; refusing to create a new W&B run")


def _restore_first_leg_selectors(agent_cfg: dict) -> None:
  """Keep the logged train_cfg at the first leg's resume selectors, in place.

  The resumed leg loads its checkpoint explicitly (runner.load), so the
  resume-only selectors in the config are inert bookkeeping. wandb rejects
  a resumed run whose config values changed (KIT 7248073: ConfigError on
  train_cfg at WANDB_RESUME=must), and the run's identity is one config
  across every leg, so the selectors never reach the W&B config. The
  actual per-leg load path lives in legs.jsonl and the pending record.
  """
  agent_cfg["resume"] = False
  agent_cfg["load_run"] = ".*"
  agent_cfg["load_checkpoint"] = "model_.*.pt"


def _depth_checkpoint_stamp(task_id, env_cfg, agent_cfg):
  if task_id not in _DEPTH_TASK_IDS:
    return None
  from trudi.depth_policy_adapters import native_depth_checkpoint_stamp
  stamp = native_depth_checkpoint_stamp(task_id)
  if agent_cfg.get("obs_groups") != {"actor": ("actor", "camera"), "critic": ("critic",)}:
    raise ValueError("depth PPO actor/critic groups differ from schema 2")
  p = stamp["observation"]["perception"]
  camera = next((s for s in env_cfg.scene.sensors if s.name == p["sensor"]), None)
  term = env_cfg.observations["camera"].terms[p["sensor"]]
  scan = next((s for s in env_cfg.scene.sensors if s.name == "forward_terrain_scan"), None)
  noise = term.noise
  rays = (round(scan.pattern.size[0] / scan.pattern.resolution) + 1) * (round(scan.pattern.size[1] / scan.pattern.resolution) + 1) if scan else 0
  if (camera is None or (camera.width, camera.height, camera.fovy, camera.parent_body, tuple(camera.pos), tuple(camera.quat)) !=
      (87, 58, p["fovy"], p["parent_body"], tuple(p["pos"]), tuple(p["quat"])) or
      (term.params.get("near"), term.params.get("far"), term.delay_min_lag, term.delay_max_lag,
       term.clip, getattr(noise, "mean", None), getattr(noise, "std", None), rays, getattr(scan, "max_distance", None)) !=
      (p["near"], p["far"], p["latency_steps"], p["latency_steps"], tuple(p["camera_clip"]),
       p["camera_noise"]["mean"], p["camera_noise"]["std"], stamp["observation"]["forward_scan_rays"], 5.0) or
      type(noise).__name__ != "GaussianNoiseCfg" or not str(noise.operation).lower().endswith("add")):
    raise ValueError("live depth PPO environment differs from schema-2 stamp")
  return stamp


def _validate_depth_resume_checkpoint(path, stamp):
  if stamp is None:
    return
  import torch
  payload = torch.load(path, map_location="cpu", weights_only=False)
  if (not isinstance(payload, dict) or not isinstance(payload.get("infos"), dict)
      or payload["infos"].get("depth_schema") != stamp):
    raise RuntimeError("depth PPO resume checkpoint schema stamp differs from live task")
  width = stamp["observation"]["critic"][0]
  critic = payload.get("critic_state_dict")
  if not isinstance(critic, dict) or not any(torch.is_tensor(v) and v.ndim == 2 and v.shape[-1] == width for v in critic.values()):
    raise RuntimeError(f"depth PPO resume critic does not have schema-2 width {width}")


def _privileged_teacher_stamp(task_id, env, agent_cfg):
  """The infos["privileged_teacher"] stamp for the KD-only route (PF2b).

  Key-for-key the stamp `trudi.supervision.privileged_teacher._contract_from_stamp`
  reads: kind, widths, the env's action-term identity and a memoryless history.
  The joint order, scale and offset come from the live action manager (the
  constructed env, as the depth stamp's own facts do), because with
  `use_default_offset=True` the per-joint offset only exists after build.
  """
  if task_id not in _PRIVILEGED_TASK_IDS:
    return None
  if agent_cfg.get("obs_groups") != _PRIVILEGED_OBS_GROUPS:
    raise ValueError("privileged PPO actor/critic groups differ from the privileged route")
  import torch
  term = env.action_manager.get_term("joint_pos")
  names = list(getattr(term, "_target_names", []) or getattr(term, "joint_names", []))
  if len(names) != 12 or len(set(names)) != 12 or any(not isinstance(name, str) or not name for name in names):
    raise ValueError("privileged PPO action term does not expose 12 distinct joints")

  def per_joint(value, name):
    # Upcast to float64: exact for the live term's float32 tensors, and exact for
    # python-float config values. A scalar (python or 0-dim tensor) and a
    # (num_envs, 12) block of identical rows both broadcast to the 12-wide vector,
    # matching how trudi's resolve_action_contract reads the same term.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
      return [float(value)] * 12
    tensor = torch.as_tensor(value, dtype=torch.float64)
    if tensor.ndim == 0:
      tensor = tensor.reshape(1)
    tensor = tensor.reshape(-1) if tensor.ndim == 1 else tensor.reshape(tensor.shape[0], -1)
    if tensor.ndim == 2:
      if tensor.shape[1] != 12 or tensor.shape[0] < 1:
        raise ValueError(f"privileged PPO action {name} must resolve to 12 values")
      if tensor.shape[0] > 1 and not bool(torch.equal(tensor, tensor[0:1].expand_as(tensor))):
        raise ValueError(f"privileged PPO action {name} broadcast rows are inconsistent")
      tensor = tensor[0]
    if tuple(tensor.shape) == (1,):
      values = [float(tensor[0])] * 12
    elif tuple(tensor.shape) == (12,):
      values = [float(item) for item in tensor.tolist()]
    else:
      raise ValueError(f"privileged PPO action {name} is not a 12-wide finite vector")
    if not all(math.isfinite(item) for item in values):
      raise ValueError(f"privileged PPO action {name} is not a 12-wide finite vector")
    return values

  scale = per_joint(getattr(term, "scale", None), "scale")
  offset = per_joint(getattr(term, "offset", None), "offset")
  if any(value == 0.0 for value in scale):
    raise ValueError("privileged PPO action scale cannot contain zero")
  return {
    "kind": "privileged_critic",
    "observation_dim": 1222,
    "action_dim": 12,
    "joint_order": names,
    "action_scale": scale,
    "action_offset": offset,
    "history_steps": 1,
  }


def _validate_privileged_resume_checkpoint(path, stamp):
  if stamp is None:
    return
  import torch
  payload = torch.load(path, map_location="cpu", weights_only=False)
  if (not isinstance(payload, dict) or not isinstance(payload.get("infos"), dict)
      or payload["infos"].get("privileged_teacher") != stamp):
    raise RuntimeError("privileged PPO resume checkpoint teacher stamp differs from live task")
  actor = payload.get("actor_state_dict")
  if not isinstance(actor, dict) or not any(
      torch.is_tensor(v) and v.ndim == 2 and v.shape[-1] == stamp["observation_dim"] for v in actor.values()):
    raise RuntimeError(f"privileged PPO resume actor does not have width {stamp['observation_dim']}")


def _immutable_runner_class(runner_cls, depth_stamp=None, preflight_record=None, *, privileged_stamp=None):
  """Wrap the selected runner's save hook with atomic, no-replace publication."""
  class ImmutableCheckpointRunner(runner_cls):
    def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)
      self._identity_last_saved = {}

    def save(self, path: str, infos=None):
      destination = Path(path)
      match = _NUMBERED_CHECKPOINT.fullmatch(destination.name)
      if match is None:
        return super().save(path, infos)
      iteration = int(match.group(1))
      previous = self._identity_last_saved.get(destination)
      if previous is not None:
        previous_iteration, previous_runner_iteration = previous
        current_runner_iteration = getattr(self, "current_learning_iteration", None)
        if previous_iteration != iteration or previous_runner_iteration != current_runner_iteration:
          raise FileExistsError(f"refusing to overwrite numbered checkpoint {destination}")
        # RSL-RL's periodic and final save may repeat one checkpoint without an update.
        return None
      if destination.exists():
        raise FileExistsError(f"refusing to overwrite numbered checkpoint {destination}")
      temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
      if depth_stamp is not None:
        infos = dict(infos or {})
        if infos.get("depth_schema", depth_stamp) != depth_stamp:
          raise ValueError("refusing to save a conflicting depth PPO schema stamp")
        infos["depth_schema"] = depth_stamp
      if privileged_stamp is not None:
        infos = dict(infos or {})
        if infos.get("privileged_teacher", privileged_stamp) != privileged_stamp:
          raise ValueError("refusing to save a conflicting privileged PPO teacher stamp")
        infos["privileged_teacher"] = privileged_stamp
      if preflight_record is not None:
        infos = dict(infos or {})
        if infos.get("eval_preflight", preflight_record) != preflight_record:
          raise ValueError("refusing conflicting training preflight metadata")
        infos["eval_preflight"] = preflight_record
      save_model = self.logger.save_model
      deferred = []
      self.logger.save_model = lambda *args, **kwargs: deferred.append((args, kwargs))
      try:
        super().save(str(temporary), infos)
        os.link(temporary, destination)
      finally:
        self.logger.save_model = save_model
        temporary.unlink(missing_ok=True)
      for args, kwargs in deferred:
        save_model(str(destination), *args[1:], **kwargs)
      self._identity_last_saved[destination] = (
        iteration, getattr(self, "current_learning_iteration", None)
      )
  ImmutableCheckpointRunner.__name__ = f"RunIdentity{runner_cls.__name__}"
  return ImmutableCheckpointRunner


def _capture_wandb_id(identity_path: Path, identity: dict, enabled: bool) -> None:
  if not enabled:
    return
  try:
    import wandb
  except ImportError as exc:
    raise RuntimeError("W&B logging is enabled but wandb is unavailable") from exc
  run = wandb.run
  if run is None or not run.id:
    raise RuntimeError("W&B logging is enabled but the runner has not initialized a W&B run")
  if identity.get("wandb_run_id") and identity["wandb_run_id"] != run.id:
    raise RuntimeError("W&B initialized with a different run id; refusing to continue")
  identity["wandb_run_id"] = run.id
  identity["wandb_opened"] = True
  _write_run_identity(identity_path, identity)


def _capture_online_run(run_dir: Path, identity: dict) -> dict | None:
  """Snapshot online evidence from the live adopted W&B run at leg finalization.

  Mode and identity facts come from the live object, never WANDB_MODE or intended
  env values; offline/disabled/absent runs write nothing; refusals raise first.
  """
  try:
    import wandb
  except ImportError:
    return None
  run = wandb.run
  if run is None or getattr(getattr(run, "settings", None), "mode", None) != "online":
    return None
  adopted = identity.get("wandb_run_id")
  if not adopted or run.id != adopted:
    raise RuntimeError("live W&B run id differs from the adopted identity id; refusing online evidence")
  record = {
    "online_mode": run.settings.mode,
    "wandb_run_id": run.id,
    "run_name": run.name,
    "url": run.url,
    "entity": run.entity,
    "project": run.project,
    "group": run.group,
    "tags": [str(tag) for tag in run.tags],
    "train_config": {
      field: (dict(run.config).get("train_cfg") or {}).get(field)
      for field in _ONLINE_CONFIG_FIELDS
    },
  }
  for key in ("wandb_run_id", "run_name", "url", "entity", "project"):
    if not isinstance(record[key], str) or not record[key]:
      raise RuntimeError(f"live W&B run lacks online evidence field {key}")
  _write_run_identity(run_dir / _ONLINE, record)
  return record


@contextmanager
def _resumed_run_keeps_stored_config():
  """Keep a resumed W&B run's stored config authoritative for one init.

  rsl_rl's writer re-uploads train_cfg and env_cfg on every init
  (WandbSummaryWriter.store_config, no allow_val_change). The values can
  never compare equal across processes: wandb's stored view stringifies
  int keys and drops empty dicts, and float config fields jitter in the
  last digits per process (KIT 7248264: ConfigError on env_cfg). One run
  keeps one config — leg 1's — so a resumed leg suppresses the redundant
  re-store; leg data goes to the additive `legs` config key instead.
  Scoped to the wrapped init call and resumed runs only; nothing in
  rsl_rl is modified.
  """
  import rsl_rl.utils.wandb_utils as wandb_utils
  original = wandb_utils.WandbSummaryWriter.store_config
  wandb_utils.WandbSummaryWriter.store_config = lambda self, env_cfg, train_cfg: None
  try:
    yield
  finally:
    wandb_utils.WandbSummaryWriter.store_config = original


def _install_wandb_capture(runner, identity_path: Path, agent_cfg: dict) -> None:
  init_writer = runner.logger.init_logging_writer

  def init_writer_with_identity():
    enabled = str(agent_cfg.get("logger", "")).lower() == "wandb"
    identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else {}
    resuming = enabled and bool(identity.get("wandb_run_id"))
    if enabled:
      identity["wandb_init_started"] = True
      _write_run_identity(identity_path, identity)
    with _resumed_run_keeps_stored_config() if resuming else nullcontext():
      init_writer()
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    _capture_wandb_id(identity_path, identity, enabled)
    if enabled:
      _sync_wandb_legs(identity_path.parent)

  runner.logger.init_logging_writer = init_writer_with_identity


def _read_legs(run_dir: Path) -> list[dict]:
  path = run_dir / _LEGS
  if not path.exists():
    return []
  return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sync_wandb_legs(run_dir: Path) -> None:
  try:
    import wandb
  except ImportError:
    return
  if wandb.run is not None:
    wandb.config.update({"legs": _read_legs(run_dir)}, allow_val_change=True)


def _leg_metadata() -> dict:
  return {
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    "site": os.environ.get("RUN_SITE"),
    "source_commit": os.environ.get("SCALDP_WORKING_COMMIT") or os.environ.get("SCALDP_COMMIT"),
    "mjlab_commit": os.environ.get("SCALDP_MJLAB_COMMIT"),
    "input_sha256": os.environ.get("SCALDP_INPUT_SHA256"),
    "slurm_log_path": os.environ.get("SLURM_JOB_OUTPUT"),
  }


def _stairs_producer_provenance(task_id: str, identity: dict | None) -> dict | None:
  if task_id != "Unitree-Go2-Stairs-G1Cmd-Depth":
    return None
  working, committed = os.environ.get("SCALDP_WORKING_COMMIT"), os.environ.get("SCALDP_COMMIT")
  if working is not None and committed is not None and working != committed:
    raise RuntimeError("stairs PPO source commit aliases disagree")
  metadata = _leg_metadata()
  provenance = {key: metadata[key] for key in ("source_commit", "mjlab_commit", "input_sha256")}
  for key, pattern in (("source_commit", r"[0-9a-f]{40}"), ("mjlab_commit", r"[0-9a-f]{40}"),
                       ("input_sha256", r"[0-9a-f]{64}")):
    if not isinstance(provenance[key], str) or re.fullmatch(pattern, provenance[key]) is None:
      raise RuntimeError(f"stairs PPO {key} must be a lowercase hexadecimal pin")
  if identity is not None:
    stored = identity.get("producer_provenance")
    if not isinstance(stored, dict) or set(stored) != set(provenance):
      raise RuntimeError("existing stairs PPO identity has no valid producer provenance block")
    for key, pattern in (("source_commit", r"[0-9a-f]{40}"), ("mjlab_commit", r"[0-9a-f]{40}"),
                         ("input_sha256", r"[0-9a-f]{64}")):
      if not isinstance(stored[key], str) or re.fullmatch(pattern, stored[key]) is None:
        raise RuntimeError(f"stored stairs PPO {key} is malformed")
    if stored != provenance:
      raise RuntimeError("stairs PPO producer provenance differs from the immutable run identity")
  return provenance


def _pending_leg_record(current: dict, num_envs: int, steps_per_env: int, metadata: dict) -> dict:
  return {
    "schema_version": _LEG_SCHEMA_VERSION,
    "leg": current["leg"],
    "start_transitions": current["start_transitions"],
    "start_iterations": current["start_iterations"],
    "target_transitions": current["target_transitions"],
    "target_iterations": current["target_iterations"],
    "num_envs": int(num_envs),
    "steps_per_env": int(steps_per_env),
    **metadata,
  }


def _terminal_leg_record(
  current: dict, ended: str, end_transitions: int | None,
  end_iterations: int | None, metadata: dict,
) -> dict:
  return {
    "schema_version": _LEG_SCHEMA_VERSION,
    "leg": current["leg"],
    "ended": ended,
    "start_transitions": current["start_transitions"],
    "start_iterations": current["start_iterations"],
    "end_transitions": end_transitions,
    "end_iterations": end_iterations,
    "target_transitions": current["target_transitions"],
    "target_iterations": current["target_iterations"],
    **metadata,
  }


def _resolved_config(cfg: "TrainConfig") -> dict:
  """Capture resolved training inputs except budget and resume-only selectors."""
  config = json.loads(json.dumps({"env": asdict(cfg.env), "agent": asdict(cfg.agent)}, default=str))
  config["agent"].pop("max_iterations", None)
  for key in ("resume", "load_run", "load_checkpoint"):
    config["agent"].pop(key, None)
  config.update({
    "motion_file": cfg.motion_file,
    "video": cfg.video,
    "video_length": cfg.video_length,
    "video_interval": cfg.video_interval,
    "enable_nan_guard": cfg.enable_nan_guard,
    "curriculum_audit": cfg.curriculum_audit,
  })
  if cfg.eval_preflight:
    from hashlib import sha256
    from eval.preflight import resolve_declaration
    config["eval_preflight"] = {"sha256": sha256(resolve_declaration(cfg.eval_preflight).read_bytes()).hexdigest()}
  return config


def _write_run_identity(path: Path, identity: dict) -> None:
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  temporary.replace(path)


def _write_jsonl(path: Path, row: dict) -> None:
  if path.exists():
    with path.open(encoding="utf-8") as stream:
      for line in stream:
        existing = json.loads(line)
        if existing["leg"] == row["leg"]:
          if existing != row:
            raise RuntimeError(f"conflicting terminal record for PPO leg {row['leg']}")
          return
  with path.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(row, sort_keys=True) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _recover_pending_leg(run_dir: Path) -> None:
  pending_path = run_dir / _PENDING_LEG
  if not pending_path.exists():
    return
  pending = json.loads(pending_path.read_text(encoding="utf-8"))
  # The exclusive run lock proves the earlier invocation exited, including when
  # Slurm resubmits this run to a different node.
  identity_path = run_dir / _RUN_IDENTITY
  identity = json.loads(identity_path.read_text(encoding="utf-8"))
  current = next(
    (history for history in identity.get("target_history", []) if history.get("leg") == pending["leg"]),
    None,
  )
  if current is None:
    raise RuntimeError(f"pending PPO leg {pending['leg']} has no identity history")
  metadata = {key: pending.get(key) for key in (
    "job_id", "array_task_id", "site", "source_commit", "mjlab_commit", "input_sha256", "slurm_log_path"
  )}
  row = _terminal_leg_record(current, "failed", None, None, metadata)
  legs_path = run_dir / _LEGS
  if legs_path.exists():
    for line in legs_path.read_text(encoding="utf-8").splitlines():
      existing = json.loads(line)
      if existing.get("leg") == pending["leg"]:
        row = existing
        break
  current.update({
    "ended": row["ended"],
    "end_transitions": row["end_transitions"],
    "end_iterations": row["end_iterations"],
  })
  _write_jsonl(legs_path, row)
  _write_run_identity(identity_path, identity)
  pending_path.unlink()


@contextmanager
def _run_lock(run_dir: Path):
  run_dir.mkdir(parents=True, exist_ok=True)
  with (run_dir / ".ppo_run.lock").open("a+b") as stream:
    try:
      fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise RuntimeError(f"PPO run is already active in {run_dir}") from exc
    try:
      yield
    finally:
      fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  motion_file: str | None = None
  eval_preflight: str | None = None
  legacy_eval_resume: bool = False
  video: bool = True
  video_length: int = 200
  video_interval: int = 50_000_000
  logging_config: str | None = None
  checkpoint_interval_transitions: int | None = None
  return_window_episodes: int = 100
  enable_nan_guard: bool = False
  curriculum_audit: bool = False
  torchrunx_log_dir: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  def from_task(task_id: str, logging_config: str | None = None) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    defaults = ppo_defaults(load_logging(logging_config), agent_cfg, env_cfg.scene.num_envs)
    return TrainConfig(env=env_cfg, agent=agent_cfg, logging_config=logging_config, **defaults)


def _terrain_family(task_id: str) -> str:
  """Audit label derived from the task id: the segment after the robot.

  `Unitree-Go2-Slopes-G1Cmd-FwdScan` -> `slopes`, `Unitree-G1-RandomRough` ->
  `random_rough`. A label written into `curriculum_audit_summary.json`, not a
  lookup key, so it is derived rather than mapped -- no second copy of the
  family table to drift.
  """
  family = task_id.split("-")[2]
  return re.sub(r"(?<!^)(?=[A-Z])", "_", family).lower()


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  from eval.preflight import prepare_ppo, check_ppo_live, write_record
  resume_path = latest_numbered_checkpoint(log_dir) if cfg.agent.resume else None
  preflight_record = prepare_ppo(task_id, cfg, resume=resume_path)
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    # Set EGL device to match the CUDA device.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    # Set seed to have diversity in different processes.
    seed = cfg.agent.seed + local_rank

  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  if cfg.checkpoint_interval_transitions is not None:
    cfg.agent.save_interval = resolve_save_interval(
      cfg.agent, cfg.checkpoint_interval_transitions, cfg.env.scene.num_envs, world_size
    )
  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in cfg.env.commands and isinstance(
    cfg.env.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task:
    if not cfg.motion_file:
      raise ValueError("For tracking tasks, --motion-file must be set ...")
    motion_path = Path(cfg.motion_file).expanduser().resolve()
    if not motion_path.exists():
      raise FileNotFoundError(f"Motion file not found: {motion_path}")
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = str(motion_path)
    print(f"[INFO] Using motion file: {motion_cmd.motion_file}")

    # Check if motion_file is already set (e.g., via CLI --env.commands.motion.motion-file).
    if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
      print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")

  # Enable NaN guard if requested.
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  # Resolve wrapper support before MetricsManager deep-copies term configs.
  if cfg.agent.clip_actions is not None:
    from src.envs.action_metrics import configure_action_metrics

    configure_action_metrics(
      cfg.env, lower=-cfg.agent.clip_actions, upper=cfg.agent.clip_actions
    )
  env = ManagerBasedRlEnv(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )

  # Opt-in terrain-curriculum audit, same recorder and attach point as the
  # Base runner (`src.tasks.velocity.mdp.curriculums` reads `env.
  # _curriculum_audit`). Rank 0 only: on the single-process campaign shape the
  # whole simulation lives here, and extra ranks would clobber the stream.
  base_env = env.unwrapped if hasattr(env, "unwrapped") else env
  curriculum_audit = None
  if cfg.curriculum_audit and rank == 0:
    from src.tasks.velocity.mdp.curriculums import TerrainCurriculumAudit

    curriculum_audit = TerrainCurriculumAudit(
      Path(log_dir) / "curriculum_audit.jsonl", task_id, _terrain_family(task_id)
    )
    setattr(base_env, "_curriculum_audit", curriculum_audit)

  resume_path = latest_numbered_checkpoint(log_dir) if cfg.agent.resume else None
  depth_stamp = _depth_checkpoint_stamp(task_id, cfg.env, asdict(cfg.agent))
  privileged_stamp = _privileged_teacher_stamp(task_id, env, asdict(cfg.agent))
  if resume_path is not None:
    _validate_depth_resume_checkpoint(resume_path, depth_stamp)
    _validate_privileged_resume_checkpoint(resume_path, privileged_stamp)

  # Only record videos on rank 0 to avoid multiple workers writing to the same files.
  if cfg.video and rank == 0:
    env = make_training_recorder(
      VideoRecorder, env, video_folder=Path(log_dir) / "videos" / "train",
      interval=cfg.video_interval, length=cfg.video_length,
      num_envs=cfg.env.scene.num_envs, world_size=world_size,
    )
    training_recorder = env
    print("[INFO] Recording videos during training.")

  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)
  _restore_first_leg_selectors(agent_cfg)

  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner
  # Only privileged legs pass the kwarg: every other task keeps the exact
  # positional call shape the tests and wrappers have always used.
  stamp_kwargs = {"privileged_stamp": privileged_stamp} if privileged_stamp is not None else {}
  runner_cls = _immutable_runner_class(runner_cls, depth_stamp, preflight_record, **stamp_kwargs)

  runner_kwargs = {}
  runner = runner_cls(env, agent_cfg, str(log_dir), device, **runner_kwargs)

  try:
    preflight_record.update(check_ppo_live(preflight_record, env, runner))
    if rank == 0:
      write_record(log_dir, preflight_record)
  except BaseException:
    env.close()
    raise

  identity_path = log_dir / _RUN_IDENTITY
  if rank == 0:
    _install_wandb_capture(runner, identity_path, agent_cfg)

  runner.add_git_repo_to_log(__file__)
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(str(resume_path))
  if resume_path is not None:
    _, completed_iterations = _progress(
      resume_path, cfg.env.scene.num_envs, cfg.agent.num_steps_per_env
    )
    runner.current_learning_iteration = completed_iterations

  # Only write config files from rank 0 to avoid race conditions.
  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  if rank == 0:
    logging_block = resolved_logging(cfg, int(os.environ.get("WORLD_SIZE", "1")))
    _write_run_identity(log_dir / "logging.json", logging_block)
    runner.logging_block = logging_block
    from collections import deque
    if cfg.return_window_episodes <= 0:
      raise ValueError("return_window_episodes must be positive")
    runner.logger.rewbuffer = deque(runner.logger.rewbuffer, maxlen=cfg.return_window_episodes)
    runner.logger.lenbuffer = deque(runner.logger.lenbuffer, maxlen=cfg.return_window_episodes)

  leg_finalized = False

  def finalize_leg(ended: str) -> None:
    nonlocal leg_finalized
    if rank != 0 or leg_finalized:
      return
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    pending_path = log_dir / _PENDING_LEG
    pending = json.loads(pending_path.read_text(encoding="utf-8")) if pending_path.exists() else {}
    checkpoint = latest_numbered_checkpoint(log_dir)
    end_transitions, end_iterations = _progress(
      checkpoint, cfg.env.scene.num_envs, cfg.agent.num_steps_per_env
    )
    current = identity["target_history"][-1]
    current.update({
      "ended": ended,
      "end_transitions": end_transitions,
      "end_iterations": end_iterations,
    })
    _write_run_identity(identity_path, identity)
    metadata = {key: pending.get(key) for key in (
      "job_id", "array_task_id", "site", "source_commit", "mjlab_commit", "input_sha256", "slurm_log_path"
    )}
    row = _terminal_leg_record(current, ended, end_transitions, end_iterations, metadata)
    _write_jsonl(log_dir / _LEGS, row)
    _sync_wandb_legs(log_dir)
    pending_path.unlink(missing_ok=True)
    if ended == "complete" and _compare_progress(end_transitions, current["target_transitions"]) == "reached":
      _write_run_identity(log_dir / _COMPLETE, {
        "target_transitions": current["target_transitions"],
        "target_iterations": current["target_iterations"],
        "end_transitions": end_transitions,
        "end_iterations": end_iterations,
      })
    # Latch before the fallible capture: a refusal must not trigger a duplicate terminal record.
    leg_finalized = True
    _capture_online_run(log_dir, identity)

  if cfg.video and rank == 0:
    steps_per_iteration = cfg.agent.num_steps_per_env
    training_recorder.iteration_for_step = lambda step: step // steps_per_iteration
    completed = runner.current_learning_iteration
    align_recorder(
      training_recorder, completed * steps_per_iteration * cfg.env.scene.num_envs * world_size,
      num_envs=cfg.env.scene.num_envs, world_size=world_size,
    )

    def publish_ready(video):
      runner._wrap_logging_writer()
      writer = runner.logger.writer
      if writer is not None:
        writer.save_video(video, training_recorder.iteration_for_step(training_recorder.step_count))

    training_recorder.on_ready = publish_ready

    def flush_training_video():
      # Before writer shutdown: a capture still open here is short, so drop it.
      training_recorder.drop_unfinished()

  else:
    def flush_training_video():
      pass

  stop_logging_writer = runner.logger.stop_logging_writer

  def stop_writer_after_recording_leg():
    finalize_leg("complete")
    flush_training_video()
    stop_logging_writer()
    runner.logger._identity_writer_stopped = True

  runner.logger.stop_logging_writer = stop_writer_after_recording_leg
  learning_iterations = cfg.agent.max_iterations
  if resume_path is not None:
    _, completed_iterations = _progress(resume_path, cfg.env.scene.num_envs, cfg.agent.num_steps_per_env)
    learning_iterations = max(0, cfg.agent.max_iterations - completed_iterations)
  outcome = "failed"
  previous_term_handler = None
  if threading.current_thread() is threading.main_thread():
    previous_term_handler = signal.getsignal(signal.SIGTERM)

    def stop_at_last_checkpoint(signum, frame):
      raise _StopRequested("SIGTERM: stopped at last periodic checkpoint")

    signal.signal(signal.SIGTERM, stop_at_last_checkpoint)
  try:
    runner.learn(num_learning_iterations=learning_iterations, init_at_random_ep_len=True)
    outcome = "complete"
  except _StopRequested:
    outcome = "stopped"
    print("[INFO] SIGTERM: no new checkpoint written; progress is the last numbered save", flush=True)
  finally:
    if previous_term_handler is not None:
      signal.signal(signal.SIGTERM, previous_term_handler)
    finalize_leg(outcome)
    try:
      flush_training_video()
    finally:
      try:
        if rank == 0 and getattr(runner.logger, "writer", None) is not None and not getattr(runner.logger, "_identity_writer_stopped", False):
          stop_logging_writer()
      finally:
        # The audit's close() writes curriculum_audit_summary.json even after a
        # crash, and detach precedes close so a late reset cannot append to a
        # closed stream.
        if curriculum_audit is not None:
          if getattr(base_env, "_curriculum_audit", None) is curriculum_audit:
            delattr(base_env, "_curriculum_audit")
          curriculum_audit.close()
        env.close()



def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)

  # Create log directory once before launching workers.
  # The W&B display name is basename(log_dir) (rsl_rl's WandbSummaryWriter passes
  # it to wandb.init explicitly, so WANDB_NAME cannot override it). Use the run
  # name itself as the directory name when one is set: the run name carries the
  # scheduler uid (job<id>-<task> / pid), which keeps the directory unique
  # without the clock, and the display name then equals the §4.1 name instead of
  # carrying a 19-character timestamp prefix (scaldp docs/reference/
  # run-naming-convention.md §4.1, H-E31). With no run name, the timestamp stays.
  log_root_path = Path("logs") / "rsl_rl" / args.agent.experiment_name
  log_root_path.resolve()
  if args.agent.run_name:
    log_dir_name = args.agent.run_name
  else:
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_dir = log_root_path / log_dir_name
  with _run_lock(log_dir):
    return _launch_training_locked(task_id, args, log_dir, log_dir_name)


def _launch_training_locked(task_id: str, args: TrainConfig, log_dir: Path, log_dir_name: str):

  # A §4.1 run name is also the stable PPO directory and W&B identity. Existing
  # numbered checkpoints turn this into an in-place resume; no user resume flags
  # are needed (or consulted) for that exact name.
  identity_path = log_dir / _RUN_IDENTITY
  from eval.preflight import prepare_ppo
  before_recovery = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else None
  producer_provenance = _stairs_producer_provenance(task_id, before_recovery)
  _recover_pending_leg(log_dir)
  checkpoint = latest_numbered_checkpoint(log_dir) if log_dir.is_dir() else None
  preflight_record = prepare_ppo(task_id, args, resume=checkpoint)
  resolved_config = _resolved_config(args)
  identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else None
  baseline = identity.get("baseline_config") if identity else None
  _verify_config(baseline, resolved_config)
  wandb_enabled = str(getattr(args.agent, "logger", "")).lower() == "wandb"
  if checkpoint is not None and identity is None:
    raise RuntimeError("Existing PPO checkpoint has no run identity; cannot safely resume")
  if identity is None:
    identity = {
      "run_name": log_dir_name,
      "baseline_config": resolved_config,
      "wandb_run_id": None,
      "target_history": [],
    }
    if producer_provenance is not None:
      identity["producer_provenance"] = producer_provenance
  if identity.get("run_name") != log_dir_name:
    raise RuntimeError("PPO run identity does not match its directory name")
  _validate_wandb_resume(identity, wandb_enabled, checkpoint is not None)
  if wandb_enabled and identity.get("wandb_run_id"):
    os.environ["WANDB_RUN_ID"] = identity["wandb_run_id"]
    os.environ["WANDB_RESUME"] = "must"
  if checkpoint is not None:
    transitions, iterations = _progress(
      checkpoint, args.env.scene.num_envs, args.agent.num_steps_per_env
    )
    target_transitions, target_iterations = _target_progress(
      int(args.agent.max_iterations), int(args.env.scene.num_envs), int(args.agent.num_steps_per_env)
    )
    previous_targets = [int(row["target_transitions"]) for row in identity.get("target_history", [])]
    completed = json.loads((log_dir / _COMPLETE).read_text(encoding="utf-8")) if (log_dir / _COMPLETE).exists() else None
    previous_target = max(previous_targets + ([int(completed["target_transitions"])] if completed else []), default=0)
    if completed and target_transitions <= int(completed["target_transitions"]):
      raise RuntimeError("PPO target is already complete; increase --agent.max-iterations to extend")
    if _validate_budget(previous_target, transitions, target_transitions) == "reached":
      raise RuntimeError(
        f"PPO run {log_dir_name} already reached requested target "
        f"({transitions} transitions / {iterations} iterations >= "
        f"{target_transitions} transitions / {target_iterations} iterations); "
        "increase --agent.max-iterations to extend the same run"
      )
    args.agent.resume = True
    args.agent.load_run = log_dir_name
    args.agent.load_checkpoint = checkpoint.name
    identity.setdefault("target_history", []).append({
      "leg": len(identity.get("target_history", [])) + 1,
      "target_transitions": target_transitions,
      "target_iterations": target_iterations,
      "start_transitions": transitions,
      "start_iterations": iterations,
    })
  else:
    marker = log_dir / _COMPLETE
    if marker.exists():
      raise RuntimeError("PPO completion marker exists but numbered checkpoint is missing; cannot extend")
    target_transitions, target_iterations = _target_progress(
      int(args.agent.max_iterations), int(args.env.scene.num_envs), int(args.agent.num_steps_per_env)
    )
    prior_targets = [int(row["target_transitions"]) for row in identity.get("target_history", [])]
    if prior_targets:
      _validate_budget(max(prior_targets), 0, target_transitions)
    identity.setdefault("target_history", []).append({
      "leg": len(identity.get("target_history", [])) + 1,
      "target_transitions": target_transitions,
      "target_iterations": target_iterations,
      "start_transitions": 0,
      "start_iterations": 0,
    })
  identity["target_history"][-1]["leg"] = len(identity["target_history"])
  log_dir.mkdir(parents=True, exist_ok=True)
  _write_run_identity(identity_path, identity)
  _write_run_identity(log_dir / _PENDING_LEG, _pending_leg_record(
    identity["target_history"][-1], int(args.env.scene.num_envs),
    int(args.agent.num_steps_per_env), _leg_metadata(),
  ))

  # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # Set environment variables for all modes.
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    # CPU or single GPU: run directly without torchrunx.
    run_train(task_id, args, log_dir)
  else:
    # Multi-GPU: use torchrunx.
    import torchrunx

    # torchrunx redirects stdout to logging.
    logging.basicConfig(level=logging.INFO)

    # Configure torchrunx logging directory.
    # Priority: 1) existing env var, 2) user flag, 3) default to {log_dir}/torchrunx.
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if args.torchrunx_log_dir is not None:
        # User specified a value via flag (could be "" to disable).
        os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
      else:
        # Default: put logs in training directory.
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # Let rsl_rl handle process group initialization.
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(run_train, task_id, args, log_dir)


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  import argparse
  logging_parser = argparse.ArgumentParser(add_help=False)
  logging_parser.add_argument("--logging-config")
  logging_options, _ = logging_parser.parse_known_args(remaining_args)
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task, logging_options.logging_config),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  if any(flag.split("=", 1)[0] == "--agent.save-interval" for flag in remaining_args):
    args = replace(args, checkpoint_interval_transitions=None)
  elif args.checkpoint_interval_transitions is not None:
    args.agent.save_interval = resolve_save_interval(
      args.agent, args.checkpoint_interval_transitions, args.env.scene.num_envs,
      int(os.environ.get("WORLD_SIZE", "1"))
    )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
