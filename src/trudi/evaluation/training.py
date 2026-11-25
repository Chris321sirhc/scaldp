"""Compatibility forwarder. Logic lives in scaldp.training_eval.training.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.training_eval.training import (
    action_matching_attach_condition_identity,
    action_matching_evaluate,
    action_matching_evaluate_stairs_slice,
    action_matching_evaluate_stairs_slice_impl,
    action_matching_log_evaluation_report,
    base_attach_condition_identity,
    base_evaluate,
    base_evaluate_single,
    base_evaluate_stratified,
    base_log_evaluation_report,
    base_log_stratified_condition,
    base_pin_routed_row,
    base_promote_condition_metadata,
    base_stratified_rows,
    base_stratified_rows_from,
    base_write_evaluation_report,
    multihead_evaluate,
)

__all__ = [
    "action_matching_attach_condition_identity",
    "action_matching_evaluate",
    "action_matching_evaluate_stairs_slice",
    "action_matching_evaluate_stairs_slice_impl",
    "action_matching_log_evaluation_report",
    "base_attach_condition_identity",
    "base_evaluate",
    "base_evaluate_single",
    "base_evaluate_stratified",
    "base_log_evaluation_report",
    "base_log_stratified_condition",
    "base_pin_routed_row",
    "base_promote_condition_metadata",
    "base_stratified_rows",
    "base_stratified_rows_from",
    "base_write_evaluation_report",
    "multihead_evaluate",
]
