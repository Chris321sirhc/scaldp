"""Scope: Lazy trainer registry exports; importing this package constructs no trainer.
Non-goals: No environment identity, policy math or checkpoint format changes.
Shapes: Rollout (T,N,O), actions (T,N,A), scalar returns (T,N).
Dtype/device: Preserve incoming tensor dtype/device; modules follow .to().
RNG: Preserve allocation and sampling order; use supplied or existing generators.
Gradients: Collection columns detach; diagnostic metrics detach; update terms stay attached.
State identity: Existing tensor keys, column order and optimizer membership are unchanged.
Configuration: Existing validated profile, rollout and diagnostics settings only.
"""

from scaldp.trainers.base.registry import (
    create_base_trainer,
    create_base_trainer_from_checkpoint,
    get_base_profile,
)
from scaldp.checkpoints.contracts import (
    validate_base_checkpoint_payload,
)

__all__ = [
    "create_base_trainer",
    "create_base_trainer_from_checkpoint",
    "get_base_profile",
    "validate_base_checkpoint_payload",
]
