"""Compatibility forwarder. Logic lives in scaldp.training_eval.publish.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.training_eval.publish import (
    Any,
    EVALUATION_CONDITION_NAMESPACES,
    EVALUATION_PROFILES,
    EVAL_EMIT_DROPPED_CONFIG_CONSTANTS,
    Mapping,
    Path,
    STRATIFIED_EVALUATION_PROFILE,
    bump_evaluation_status,
    evaluation_gate_view,
    json,
    note_evaluation_status,
    promote_condition_metadata,
    publish_evaluation_condition,
    publish_evaluation_report,
    publish_stratified_condition,
    record_failed_evaluation,
    record_media_status,
)

__all__ = [
    "Any",
    "EVALUATION_CONDITION_NAMESPACES",
    "EVALUATION_PROFILES",
    "EVAL_EMIT_DROPPED_CONFIG_CONSTANTS",
    "Mapping",
    "Path",
    "STRATIFIED_EVALUATION_PROFILE",
    "bump_evaluation_status",
    "evaluation_gate_view",
    "json",
    "note_evaluation_status",
    "promote_condition_metadata",
    "publish_evaluation_condition",
    "publish_evaluation_report",
    "publish_stratified_condition",
    "record_failed_evaluation",
    "record_media_status",
]
