"""Compatibility forwarder. Logic lives in scaldp.runs.launch_multihead.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.launch_multihead import (
    build_env,
    load_teachers,
    main,
    parser,
    preflight,
    target_minibatches,
)

__all__ = [
    "build_env",
    "load_teachers",
    "main",
    "parser",
    "preflight",
    "target_minibatches",
]
