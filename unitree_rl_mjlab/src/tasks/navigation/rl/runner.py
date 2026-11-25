"""Runner for navigation tasks."""

import os

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner


class NavigationOnPolicyRunner(MjlabOnPolicyRunner):
  """Navigation task runner.

  Mirrors ``VelocityOnPolicyRunner``: on every checkpoint save, also export the
  policy to ONNX (with metadata) and upload it to wandb, so nav runs carry the
  same deployable-artifact + wandb parity as the velocity comparison set. The
  exported actor is the trained high-level policy; the frozen low-level walker
  lives in the ``nav_policy`` action term and is not part of this export.
  """

  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    # The high-level nav policy emits velocity commands, not joint targets, so
    # mjlab's joint-space deploy metadata (which reads a "joint_pos" action term)
    # does not apply: the only action term here is "nav_policy"
    # (PreTrainedPolicyAction). Attach metadata only when a joint_pos term exists;
    # otherwise export the ONNX without it rather than crashing the save.
    try:
      metadata = get_base_metadata(self.env.unwrapped, run_name)
    except KeyError:
      pass
    else:
      attach_metadata_to_onnx(onnx_path, metadata)
    if self.logger.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
