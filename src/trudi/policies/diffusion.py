"""Compatibility forwarder. Logic lives in scaldp.policies.diffusion.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.diffusion import (
    ActionBounds,
    CANONICAL_DT_FACTORS,
    CANONICAL_DT_SCHEDULE,
    DEFAULT_ACTION_BOUNDS,
    DIME_ENTROPY_START,
    DIME_ENTROPY_TARGET_MULT,
    DIME_KL_START,
    DUAL_PARAMETER_KEYS,
    DiffusionActor,
    DiffusionTrace,
    TERM_GRAD_METRICS,
    TERM_VALUE_METRICS,
    is_pre_repair_actor_state,
    masked_term_grad_diagnostics,
    masked_term_metrics,
    merge_pre_repair_actor_state,
    resolve_eta_bounds,
)

__all__ = [
    "ActionBounds",
    "CANONICAL_DT_FACTORS",
    "CANONICAL_DT_SCHEDULE",
    "DEFAULT_ACTION_BOUNDS",
    "DIME_ENTROPY_START",
    "DIME_ENTROPY_TARGET_MULT",
    "DIME_KL_START",
    "DUAL_PARAMETER_KEYS",
    "DiffusionActor",
    "DiffusionTrace",
    "TERM_GRAD_METRICS",
    "TERM_VALUE_METRICS",
    "is_pre_repair_actor_state",
    "masked_term_grad_diagnostics",
    "masked_term_metrics",
    "merge_pre_repair_actor_state",
    "resolve_eta_bounds",
]
