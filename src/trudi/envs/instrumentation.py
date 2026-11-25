"""Compatibility forwarder. Logic lives in scaldp.envs.instrumentation.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.envs.instrumentation import (
    E3_POSTURE_SNAPSHOT_FIELDS,
    E3_TRAVEL_SNAPSHOT_FIELDS,
    E3_TWIST_SNAPSHOT_FIELDS,
    E3_TWIST_SNAPSHOT_KEY,
    _quat_inverse_rotate_wxyz,
    _raw_body_twist,
    _raw_posture,
    _raw_travel,
    make_e3_snapshot_env_class,
    simulator_override,
)

__all__ = [
    "E3_POSTURE_SNAPSHOT_FIELDS",
    "E3_TRAVEL_SNAPSHOT_FIELDS",
    "E3_TWIST_SNAPSHOT_FIELDS",
    "E3_TWIST_SNAPSHOT_KEY",
    "_quat_inverse_rotate_wxyz",
    "_raw_body_twist",
    "_raw_posture",
    "_raw_travel",
    "make_e3_snapshot_env_class",
    "simulator_override",
]
