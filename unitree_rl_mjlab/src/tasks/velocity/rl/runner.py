import json
import os
from pathlib import Path
from contextlib import contextmanager
from src.envs.logging_config import mirror_row

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner
from rsl_rl.utils.wandb_utils import WandbSummaryWriter
from torch.utils.tensorboard import SummaryWriter


class _PpoAxesWriter:
  """Add PPO clocks to W&B rows without duplicating TensorBoard writes."""

  def __init__(self, writer, mirror_path=None):
    self.writer = writer
    self.mirror_path = mirror_path
    self.axes = None
    self.event_axes = None
    self.is_wandb = isinstance(writer, WandbSummaryWriter)
    if self.is_wandb:
      wandb.define_metric("*", step_metric="transitions")

  def __getattr__(self, name):
    return getattr(self.writer, name)

  def _payload(self):
    axes = self.event_axes if self.event_axes is not None else self.axes
    if axes is None:
      raise RuntimeError("PPO logging axes have not been set")
    return dict(axes)

  def add_scalar(self, tag, scalar_value, *args, **kwargs):
    if not self.is_wandb:
      if self.mirror_path is not None:
        mirror_row(self.mirror_path, {**self._payload(), tag: scalar_value})
      return self.writer.add_scalar(tag, scalar_value, *args, **kwargs)
    # Calling the W&B override would also emit an axis-free row.
    SummaryWriter.add_scalar(self.writer, tag, scalar_value, *args, **kwargs)
    payload = self._payload()
    payload[tag] = scalar_value
    if self.mirror_path is not None:
      mirror_row(self.mirror_path, payload)
    wandb.log(payload)

  def save_video(self, video, it):
    if not self.is_wandb:
      return self.writer.save_video(video, it)
    video = Path(video)
    ledger = video.parent / ".published-clips.json"
    published = set(json.loads(ledger.read_text())) if ledger.exists() else set()
    if video.name not in self.writer.logged_videos and video.name not in published:
      sidecar = video.with_suffix(".capture.json")
      if video.name.startswith("rl-video-step-") and not sidecar.exists():
        return  # Unfinished encoding or legacy recording without capture clocks.
      payload = json.loads(sidecar.read_text()) if sidecar.exists() else self._payload()
      payload["video"] = wandb.Video(str(video), format="mp4")
      if self.mirror_path is not None:
        mirror_row(self.mirror_path, payload)
      wandb.log(payload)
      self.writer.logged_videos.add(video.name)
      published.add(video.name)
      temporary = ledger.with_suffix(".tmp")
      temporary.write_text(json.dumps(sorted(published)) + "\n")
      os.replace(temporary, ledger)


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    super().__init__(env, train_cfg, log_dir, device)
    self._metrics_mirror_path = Path(log_dir) / "metrics.jsonl" if log_dir else None
    initialize = self.logger.init_logging_writer
    log = self.logger.log

    def initialize_with_axes():
      initialize()
      self._wrap_logging_writer()
      if (isinstance(self.logger.writer, _PpoAxesWriter) and self.logger.writer.is_wandb
          and hasattr(self, "logging_block")):
        wandb.config.update({"logging": self.logging_block}, allow_val_change=True)
        wandb.define_metric("*", step_metric=self.logging_block.get("axis", "transitions"))

    def log_with_axes(*args, **kwargs):
      self._wrap_logging_writer()
      writer = self.logger.writer
      if writer is not None:
        it = kwargs["it"] if "it" in kwargs else args[0]
        transitions = (
          (it + 1) * self.cfg["num_steps_per_env"]
          * self.env.num_envs * self.gpu_world_size
        )
        writer.axes = {"iteration": it, "transitions": transitions}
        writer.add_scalar("iteration", it, it)
        writer.add_scalar("transitions", transitions, it)
      return log(*args, **kwargs)

    self.logger.init_logging_writer = initialize_with_axes
    self.logger.log = log_with_axes

  def _wrap_logging_writer(self):
    writer = getattr(self.logger, "writer", None)
    if self.logger.disable_logs:
      self.logger.writer = None
    elif writer is not None and not isinstance(writer, _PpoAxesWriter):
      self.logger.writer = _PpoAxesWriter(writer, getattr(self, "_metrics_mirror_path", None))

  def learn(self, *args, **kwargs):
    from trudi.depth_smoke_witness import TASK, write_initial_encoder

    groups = self.cfg.get("obs_groups", {})
    task_id = TASK if (
      list(groups.get("actor", ())) == ["actor", "camera"]
      and list(groups.get("critic", ())) == ["critic"]
    ) else None
    run_dir = self._metrics_mirror_path.parent.resolve() if self._metrics_mirror_path is not None else None
    if run_dir is not None:
      run_dir.mkdir(parents=True, exist_ok=True)
    def camera_encoder():
      cnns = self.alg.get_policy().cnns
      if "camera" not in cnns:
        raise KeyError("Go2 depth PPO policy is missing the 'camera' CNN encoder")
      return cnns["camera"]
    write_initial_encoder(
      task_id=task_id,
      encoder=camera_encoder,
      run_dir=run_dir,
    )
    return super().learn(*args, **kwargs)

  @contextmanager
  def logging_event_axes(self, *, iteration, transitions):
    """Temporarily stamp an event with its own clocks; scheduling is external."""
    self._wrap_logging_writer()
    writer = self.logger.writer
    if writer is None:
      yield
      return
    previous = writer.event_axes
    writer.event_axes = {"iteration": iteration, "transitions": transitions}
    try:
      yield
    finally:
      writer.event_axes = previous

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    # Policies are exported to disk only; do not upload them to W&B.
