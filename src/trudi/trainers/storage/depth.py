"""Compatibility forwarder. Logic lives in scaldp.trainers.storage.depth.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.storage.depth import (
    DepthGuidedRolloutBatch,
    DepthGuidedRolloutStorage,
    DepthRolloutBatch,
    DepthRolloutStorage,
    DepthRoutedGuidedRolloutBatch,
    DepthRoutedGuidedRolloutStorage,
    DepthTransport,
    WindowDepthGuidedRolloutStorage,
    WindowDepthRolloutStorage,
    WindowDepthRoutedGuidedRolloutStorage,
)

__all__ = [
    "DepthGuidedRolloutBatch",
    "DepthGuidedRolloutStorage",
    "DepthRolloutBatch",
    "DepthRolloutStorage",
    "DepthRoutedGuidedRolloutBatch",
    "DepthRoutedGuidedRolloutStorage",
    "DepthTransport",
    "WindowDepthGuidedRolloutStorage",
    "WindowDepthRolloutStorage",
    "WindowDepthRoutedGuidedRolloutStorage",
]
