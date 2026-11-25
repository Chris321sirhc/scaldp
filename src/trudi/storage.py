"""Compatibility forwarder. Logic lives in trudi.trainers.storage.rollout.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.trainers.storage.rollout import (
    RolloutBatch,
    RolloutStorage,
    StudentRolloutBatch,
    StudentRolloutStorage,
    DiagnosticRolloutBatch,
    DiagnosticRolloutStorage,
    GuidedKdRolloutBatch,
    GuidedKdRolloutStorage,
    RoutedGuidedKdRolloutBatch,
    RoutedGuidedKdRolloutStorage,
)

__all__ = [
    "RolloutBatch",
    "RolloutStorage",
    "StudentRolloutBatch",
    "StudentRolloutStorage",
    "DiagnosticRolloutBatch",
    "DiagnosticRolloutStorage",
    "GuidedKdRolloutBatch",
    "GuidedKdRolloutStorage",
    "RoutedGuidedKdRolloutBatch",
    "RoutedGuidedKdRolloutStorage",
]
