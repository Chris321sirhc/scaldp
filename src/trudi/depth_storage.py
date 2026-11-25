"""Compatibility forwarder. Logic lives in trudi.trainers.storage.depth.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.trainers.storage.depth import (
    DepthRolloutBatch,
    DepthGuidedRolloutBatch,
    DepthRoutedGuidedRolloutBatch,
    DepthRolloutStorage,
    DepthGuidedRolloutStorage,
    DepthRoutedGuidedRolloutStorage,
)

__all__ = [
    "DepthRolloutBatch",
    "DepthGuidedRolloutBatch",
    "DepthRoutedGuidedRolloutBatch",
    "DepthRolloutStorage",
    "DepthGuidedRolloutStorage",
    "DepthRoutedGuidedRolloutStorage",
]
