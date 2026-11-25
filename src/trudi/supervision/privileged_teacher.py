"""Compatibility forwarder. Logic lives in scaldp.supervision.privileged_teacher.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.supervision.privileged_teacher import (
    GO2_DEPTH_TASK_IDS,
    PRIVILEGED_ACTION_DIM,
    PRIVILEGED_ACTOR_ACTIVATION,
    PRIVILEGED_ACTOR_HIDDEN_DIMS,
    PRIVILEGED_CRITIC_OBSERVATION_DIM,
    PrivilegedPpoTeacher,
    PrivilegedTeacherContract,
    STAMP_KEY,
    _contract_from_stamp,
    load_privileged_ppo_teacher,
)

__all__ = [
    "GO2_DEPTH_TASK_IDS",
    "PRIVILEGED_ACTION_DIM",
    "PRIVILEGED_ACTOR_ACTIVATION",
    "PRIVILEGED_ACTOR_HIDDEN_DIMS",
    "PRIVILEGED_CRITIC_OBSERVATION_DIM",
    "PrivilegedPpoTeacher",
    "PrivilegedTeacherContract",
    "STAMP_KEY",
    "_contract_from_stamp",
    "load_privileged_ppo_teacher",
]
