"""Compatibility forwarder. Logic lives in scaldp.runs.launch_depth_dagger.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.launch_depth_dagger import (
    DepthDaggerEvalFacade,
    DepthDaggerVideoClock,
    _requests_training_eval,
    create_depth_logger,
    depth_dagger_training_row,
    main,
    next_checkpoint_transition,
    parser,
    record_final_smoke,
    resolve_depth_run,
    save_initial_depth_encoder,
    smoke_budget,
    stamp_resolved_budget,
)

__all__ = [
    "DepthDaggerEvalFacade",
    "DepthDaggerVideoClock",
    "_requests_training_eval",
    "create_depth_logger",
    "depth_dagger_training_row",
    "main",
    "next_checkpoint_transition",
    "parser",
    "record_final_smoke",
    "resolve_depth_run",
    "save_initial_depth_encoder",
    "smoke_budget",
    "stamp_resolved_budget",
]
