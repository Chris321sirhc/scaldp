"""Scope: Public structural actor operations and detached records.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: Actor batches (B,O), latent/actions (B,A); schedule (steps,A).
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: Protocols draw nothing.
Gradients: Schedule/witness records hold detached clones; score and trajectory calls remain differentiable.
State identity: Records register no modules; implementations retain original state keys.
Configuration: Optional denoising capabilities belong to DenoisingActor; Gaussian refuses them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Any, runtime_checkable
import torch


@dataclass(frozen=True)
class ScheduleSnapshot:
    """Detached sampler order; row n is sampler step n, never KD r-indexing."""

    eta: torch.Tensor
    std: torch.Tensor
    prior_variance: float
    ordering: str = "sampler_step"


@dataclass(frozen=True)
class EncoderWitness:
    """Cloned CPU weights; no handle to the live registered CNN."""

    tensors: tuple[tuple[str, torch.Tensor], ...]

    def state_dict(self):
        return {name: value.clone() for name, value in self.tensors}


@dataclass(frozen=True)
class TrajectoryTerms:
    """Attached losses and detached diagnostics, with no caller-mutable extras."""

    loss: torch.Tensor
    terms: tuple[tuple[str, torch.Tensor], ...]
    diagnostics: tuple[tuple[str, torch.Tensor], ...]
    violated: torch.Tensor | None = None


@runtime_checkable
class Actor(Protocol):
    """Common actor surface; diffusion-only operations advertise absence on Gaussian."""

    def sample(self, observation, sampler="sde", generator=None): ...
    def sample_with_log_prob(self, observation, sampler="sde", generator=None): ...
    def trajectory_terms(self, *args, **kwargs): ...
    def action_contract(self): ...
    def architecture_manifest(self): ...
    def encoder_witness(self) -> EncoderWitness | None: ...
    def prepare_condition(self, observation): ...
    def begin_collection(self) -> None: ...
    def end_update(self) -> None: ...


@runtime_checkable
class DenoisingActor(Actor, Protocol):
    def schedule_snapshot(self) -> ScheduleSnapshot: ...
    def denoising_score(self, latent, observation, step): ...
    def transition_coefficients(self, step): ...


__all__ = [
    "Actor",
    "DenoisingActor",
    "ScheduleSnapshot",
    "EncoderWitness",
    "TrajectoryTerms",
]
