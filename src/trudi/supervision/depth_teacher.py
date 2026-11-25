"""Compatibility forwarder. Logic lives in scaldp.supervision.depth_teacher.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.supervision.depth_teacher import (
    DepthPpoTeacher,
    Path,
    _groups,
    depth_policy_schema,
    load_depth_model,
    load_depth_ppo_teacher,
    nn,
)

__all__ = [
    "DepthPpoTeacher",
    "Path",
    "_groups",
    "depth_policy_schema",
    "load_depth_model",
    "load_depth_ppo_teacher",
    "nn",
]
