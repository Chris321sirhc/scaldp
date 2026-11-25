"""Scope: SHA-pinned privileged PPO loading and critic-input/action contract validation.
Non-goals: No logging or evaluation protocol changes.
Shapes: Explicit schema dimensions; batched depth rows and per-env windows.
Dtype/device: Preserve caller dtype/device.
RNG: Preserve privfb construction and sampling order.
Gradients: Preserve collection detach and training graphs.
State identity: Preserve privfb parameter names and checkpoint fields.
Configuration: Optional observation history and explicit encoder schemas.

Typed contract and loader for the privileged-critic PPO teacher (PF2).

The teacher is a plain rsl_rl ``MLPModel`` actor that reads the env's clean
critic observation group (1222 = 261 critic terms + 961 forward scan rays,
``velocity_env_cfg.py:93-134`` with ``depth_env_cfg.py:89-95``) and outputs its
mean action in raw PPO space. Checkpoints are rsl_rl ``model_*.pt`` payloads:
``actor_state_dict`` (MLP weights plus the actor's ``EmpiricalNormalization``
statistics), an iteration, and an ``infos`` dict stamped by the producing
training route. The file is pinned by sha256 before any weight is read.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

GO2_DEPTH_TASK_IDS = ("Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth")
PRIVILEGED_CRITIC_OBSERVATION_DIM = 1222
PRIVILEGED_ACTION_DIM = 12
# The actor architecture this loader restores, matching the depth task's
# critic MLP (depth_rl_cfg.py:32-36). The producing training route must build
# exactly this MLP or the strict state load refuses the checkpoint.
from scaldp.inference.adapters.privileged import (
    PRIVILEGED_ACTOR_HIDDEN_DIMS,
    PRIVILEGED_ACTOR_ACTIVATION,
)
from scaldp.inference.contracts import STAMP_KEY


class PrivilegedPpoTeacher(nn.Module):
    """Frozen MLP actor over the critic group; forward returns the mean action."""

    def __init__(
        self, model: nn.Module, digest: str, contract: PrivilegedTeacherContract
    ):
        super().__init__()
        self.model, self.digest, self.contract = model, digest, contract
        self.normalization = {
            "kind": "rsl_rl.EmpiricalNormalization",
            "eps": model.obs_normalizer.eps,
            "formula": "(x-mean)/(std+eps)",
            "groups": ["critic"],
            "camera": None,
            "updates_enabled": False,
        }
        self.eval().requires_grad_(False)

    def forward(self, critic_observation: torch.Tensor) -> torch.Tensor:
        width = self.contract.observation_dim
        if (
            not torch.is_tensor(critic_observation)
            or critic_observation.ndim != 2
            or critic_observation.shape[1] != width
        ):
            raise ValueError(
                f"privileged critic teacher requires critic observations (B,{width})"
            )
        from tensordict import TensorDict

        groups = TensorDict(
            {"critic": critic_observation},
            batch_size=[critic_observation.shape[0]],
            device=critic_observation.device,
        )
        with torch.no_grad():
            return self.model(groups)


def load_privileged_ppo_teacher(
    path, sha256_digest, *, task_id: str, device="cpu"
) -> PrivilegedPpoTeacher:
    from scaldp.inference.adapters.privileged import load_privileged_ppo_actor

    if task_id not in GO2_DEPTH_TASK_IDS:
        raise ValueError(
            f"privileged PPO teacher requires a Go2 depth task, got {task_id!r}"
        )
    model, digest, contract = load_privileged_ppo_actor(
        path, sha256_digest, device=device
    )
    return PrivilegedPpoTeacher(model, digest, contract)


__all__ = [
    "PrivilegedTeacherContract",
    "PrivilegedPpoTeacher",
    "load_privileged_ppo_teacher",
    "GO2_DEPTH_TASK_IDS",
    "PRIVILEGED_CRITIC_OBSERVATION_DIM",
    "PRIVILEGED_ACTION_DIM",
    "PRIVILEGED_ACTOR_HIDDEN_DIMS",
    "PRIVILEGED_ACTOR_ACTIVATION",
    "STAMP_KEY",
]

from scaldp.inference.contracts import PrivilegedTeacherContract, _contract_from_stamp
