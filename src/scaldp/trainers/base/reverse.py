"""Scope: ReverseBaseTrainer adds identity/recipe constants; inherits all lifecycle methods from BaseTrainer and composes assembly.
Non-goals: No environment identity, policy math or checkpoint format changes.
Shapes: Rollout (T,N,O), actions (T,N,A), scalar returns (T,N).
Dtype/device: Preserve incoming tensor dtype/device; modules follow .to().
RNG: Preserve allocation and sampling order; use supplied or existing generators.
Gradients: Collection columns detach; diagnostic metrics detach; update terms stay attached.
State identity: Existing tensor keys, column order and optimizer membership are unchanged.
Configuration: Existing validated profile, rollout and diagnostics settings only.
"""

from scaldp.trainers.base.engine import BaseTrainer
from scaldp.checkpoints.contracts import (
    CANONICAL_PROFILE,
)


class ReverseBaseTrainer(BaseTrainer):
    """Identity adapter; no concrete lifecycle or policy method overrides."""

    PROFILE_NAME = CANONICAL_PROFILE
    FORMAT_VERSION = 3
    KL_METRIC = "reverse_kl"
    KL_MAX_METRIC = "reverse_kl_max"
    ACTOR_KIND = "diffusion"
    OBJECTIVE_PROFILE = "reverse"


__all__ = ["ReverseBaseTrainer"]
