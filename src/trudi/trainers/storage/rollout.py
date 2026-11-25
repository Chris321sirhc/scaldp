"""Compatibility forwarder. Logic lives in scaldp.trainers.storage.rollout.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.storage.rollout import (
    DiagnosticRolloutBatch,
    DiagnosticRolloutStorage,
    GuidedKdRolloutBatch,
    GuidedKdRolloutStorage,
    RolloutBatch,
    RolloutStorage,
    RoutedGuidedKdRolloutBatch,
    RoutedGuidedKdRolloutStorage,
    StudentRolloutBatch,
    StudentRolloutStorage,
    allocate_guided_columns,
)

__all__ = [
    "DiagnosticRolloutBatch",
    "DiagnosticRolloutStorage",
    "GuidedKdRolloutBatch",
    "GuidedKdRolloutStorage",
    "RolloutBatch",
    "RolloutStorage",
    "RoutedGuidedKdRolloutBatch",
    "RoutedGuidedKdRolloutStorage",
    "StudentRolloutBatch",
    "StudentRolloutStorage",
    "allocate_guided_columns",
]
