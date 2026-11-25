"""Scope: Perception transport and temporal buffering.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass(frozen=True)
class PerceptualObservation:
    depth: torch.Tensor
    proprioception: torch.Tensor
    height_scan: torch.Tensor
    uncertainty: torch.Tensor


class StereoReconstructor(Protocol):
    def reconstruct(
        self, depth_history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class MissingStereoReconstructor:
    def reconstruct(
        self, depth_history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del depth_history
        raise RuntimeError(
            "stereo reconstruction is unavailable: provide repository+commit, DAgger-2 checkpoint+hash, "
            "calibration/preprocessing, tensor contract, ray ordering/units/clipping, and uncertainty definition"
        )


class TemporalObservationBuffer:
    """Oldest-to-newest episode-local depth/proprioception histories."""

    def __init__(
        self, num_envs: int, proprio_history: int, device: str = "cpu"
    ) -> None:
        if proprio_history not in (20, 50):
            raise ValueError(
                "proprio_history must select the named 20-frame or 50-frame ablation"
            )
        self.num_envs = num_envs
        self.proprio_history = proprio_history
        self.device = torch.device(device)
        self.depth = torch.zeros(num_envs, 5, 1, 58, 87, device=device)
        self.proprioception = torch.zeros(num_envs, proprio_history, 98, device=device)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        env_ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else env_ids
        )
        self.depth[env_ids] = 0
        self.proprioception[env_ids] = 0
        self.initialized[env_ids] = False

    def append(self, depth: torch.Tensor, proprioception: torch.Tensor) -> None:
        if depth.shape != (self.num_envs, 1, 58, 87):
            raise ValueError(
                f"depth must be {(self.num_envs, 1, 58, 87)}, got {tuple(depth.shape)}"
            )
        if proprioception.shape != (self.num_envs, 98):
            raise ValueError(
                f"proprioception must be {(self.num_envs, 98)}, got {tuple(proprioception.shape)}"
            )
        first = ~self.initialized
        if first.any():
            self.depth[first] = depth[first, None].expand(-1, 5, -1, -1, -1)
            self.proprioception[first] = proprioception[first, None].expand(
                -1, self.proprio_history, -1
            )
            self.initialized[first] = True
        existing = ~first
        if existing.any():
            self.depth[existing, :-1] = self.depth[existing, 1:].clone()
            self.depth[existing, -1] = depth[existing]
            self.proprioception[existing, :-1] = self.proprioception[
                existing, 1:
            ].clone()
            self.proprioception[existing, -1] = proprioception[existing]


class PerceptionAdapter:
    def __init__(
        self, buffer: TemporalObservationBuffer, reconstructor: StereoReconstructor
    ) -> None:
        self.buffer = buffer
        self.reconstructor = reconstructor

    def observation(self) -> PerceptualObservation:
        if not self.buffer.initialized.all():
            raise RuntimeError("every environment needs one valid frame after reset")
        scan, uncertainty = self.reconstructor.reconstruct(self.buffer.depth)
        expected = (self.buffer.num_envs, 187)
        if scan.shape != expected or uncertainty.shape != expected:
            raise ValueError(f"reconstructor must return two {expected} tensors")
        return PerceptualObservation(
            self.buffer.depth, self.buffer.proprioception, scan, uncertainty
        )


__all__ = [
    "PerceptualObservation",
    "StereoReconstructor",
    "MissingStereoReconstructor",
    "TemporalObservationBuffer",
    "PerceptionAdapter",
]
