"""Scope: GaussianReverseTrainer adds identity/recipe constants; inherits all lifecycle methods from BaseTrainer and composes assembly.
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
    GAUSSIAN_PROFILE,
)


class GaussianReverseTrainer(BaseTrainer):
    """Identity adapter; no concrete lifecycle or policy method overrides."""

    PROFILE_NAME = GAUSSIAN_PROFILE
    FORMAT_VERSION = 5
    KL_METRIC = "reverse_kl"
    KL_MAX_METRIC = "reverse_kl_max"
    ACTOR_KIND = "gaussian"
    OBJECTIVE_PROFILE = "reverse"


__all__ = ["GaussianReverseTrainer"]
