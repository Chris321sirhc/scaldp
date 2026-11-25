"""Compatibility forwarder. Logic lives in trudi.evaluation.depth_adapters.
Kept because: Pinned nested native training CLI imports native_depth_checkpoint_stamp; nested source is untouched in P6b.
Do not edit or patch this module."""

from scaldp.training_eval.depth_adapters import (
    Mapping,
    Path,
    ROOT,
    _groups,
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
