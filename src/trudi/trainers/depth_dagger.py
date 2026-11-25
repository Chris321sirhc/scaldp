"""Compatibility forwarder. Logic lives in scaldp.trainers.depth_dagger.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.depth_dagger import (
    DEPTH_TASK_ID,
    DepthDaggerRunner,
    RoutedDepthTargets,
    _CNN_CONFIG,
    _model_schema,
)

__all__ = [
    "DEPTH_TASK_ID",
    "DepthDaggerRunner",
    "RoutedDepthTargets",
    "_CNN_CONFIG",
    "_model_schema",
]
