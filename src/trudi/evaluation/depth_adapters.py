"""Compatibility forwarder. Logic lives in scaldp.training_eval.depth_adapters.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.training_eval.depth_adapters import (
    Mapping,
    Path,
    ROOT,
    _groups,
    _registered_schema_matches,
    depth_policy_schema,
    depth_policy_schema_version,
    load_depth_model,
    load_historical_depth_eval_config,
    logging,
    make_depth_eval_runner,
    native_depth_checkpoint_stamp,
    sha256,
    torch,
    validate_depth_eval_config,
    yaml,
)

__all__ = [
    "Mapping",
    "Path",
    "ROOT",
    "_groups",
    "_registered_schema_matches",
    "depth_policy_schema",
    "depth_policy_schema_version",
    "load_depth_model",
    "load_historical_depth_eval_config",
    "logging",
    "make_depth_eval_runner",
    "native_depth_checkpoint_stamp",
    "sha256",
    "torch",
    "validate_depth_eval_config",
    "yaml",
]
