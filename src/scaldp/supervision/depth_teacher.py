"""Scope: Frozen native Go2 PPO targets from packed depth observations.
Inherits: depth_policy_adapters supplies grouped native CNN loading and schema checks; native normalization remains model-owned.
Non-goals: No trainer orchestration, environment/reward identity definitions or logging lifecycle.
Shapes: Packed (B,5093) to raw teacher action means (B,12).
Dtype/device: Tensor math retains input dtype/device; loaders honor their requested device.
RNG: Native model construction retains existing initialization draws; target queries draw nothing.
Gradients: Teacher targets and validity gates stay stopped; score/student loss remains differentiable.
State identity: File relocation adds no registered modules, buffers or parameter nesting.
Configuration: Existing validated options and refusal behavior remain; no RS-F1 support.

Native grouped Go2 depth PPO teacher (H-E83; evaluator fix 47ec9eb).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from scaldp.inference.inputs import _groups
from scaldp.checkpoints.depth import depth_policy_schema
from scaldp.inference.adapters.depth import load_depth_model


class DepthPpoTeacher(nn.Module):
    def __init__(self, model: nn.Module, digest: str):
        super().__init__()
        self.model, self.digest = model, digest
        self.normalization = {
            "kind": "rsl_rl.EmpiricalNormalization",
            "eps": model.obs_normalizer.eps,
            "formula": "(x-mean)/(std+eps)",
            "groups": ["actor"],
            "camera": "identity",
            "updates_enabled": False,
        }
        self.eval().requires_grad_(False)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_tensor(packed)
            or packed.ndim != 2
            or packed.shape[1] != 47 + 58 * 87
        ):
            raise ValueError("depth PPO teacher requires packed observations (B,5093)")
        groups = _groups(
            {"actor": packed[:, :47], "camera": packed[:, 47:].reshape(-1, 1, 58, 87)}
        )
        with torch.no_grad():
            return self.model(groups)


def load_depth_ppo_teacher(
    path, sha256: str, *, task_id: str, device="cpu"
) -> DepthPpoTeacher:
    schema = depth_policy_schema(task_id=task_id)
    _, digest, _, model = load_depth_model(
        path, sha256, schema, "go2_depth_ppo", device, return_model=True
    )
    import logging

    logging.getLogger("scaldp.training_eval.depth_adapters").info(
        "loaded %s observation groups actor=(N,47) camera=(N,1,58,87)", "go2_depth_ppo"
    )
    return DepthPpoTeacher(model, digest)


__all__ = [
    "Path",
    "nn",
    "_groups",
    "depth_policy_schema",
    "load_depth_model",
    "DepthPpoTeacher",
    "load_depth_ppo_teacher",
]
