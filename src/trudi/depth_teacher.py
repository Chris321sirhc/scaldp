"""Compatibility forwarder. Logic lives in trudi.supervision.depth_teacher.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.supervision.depth_teacher import (
    Path,
    nn,
    _groups,
    depth_policy_schema,
    load_depth_model,
    DepthPpoTeacher,
    load_depth_ppo_teacher,
)

__all__ = [
    "Path",
    "nn",
    "_groups",
    "depth_policy_schema",
    "load_depth_model",
    "DepthPpoTeacher",
    "load_depth_ppo_teacher",
]
