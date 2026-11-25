"""Compatibility forwarder. Logic lives in scaldp.actions.projection.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.actions.projection import (
    ACTION_DIM,
    ACTION_SUPPORT_TOLERANCE,
    DEFAULT_ACTION_SUPPORT,
    DEFAULT_DT,
    DEFAULT_HUBER_DELTA,
    DEFAULT_LAMBDA,
    ENVSIDE_BOX_RECORDS,
    action_contract_digest,
    config_action_support,
    envside_box_coefficients,
    project_teacher_mean,
    resolve_action_contract,
    resolve_action_support,
    support_limits,
    teacher_box_coordinates,
)

__all__ = [
    "ACTION_DIM",
    "ACTION_SUPPORT_TOLERANCE",
    "DEFAULT_ACTION_SUPPORT",
    "DEFAULT_DT",
    "DEFAULT_HUBER_DELTA",
    "DEFAULT_LAMBDA",
    "ENVSIDE_BOX_RECORDS",
    "action_contract_digest",
    "config_action_support",
    "envside_box_coefficients",
    "project_teacher_mean",
    "resolve_action_contract",
    "resolve_action_support",
    "support_limits",
    "teacher_box_coordinates",
]
