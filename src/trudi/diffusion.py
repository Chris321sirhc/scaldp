"""Compatibility forwarder. Logic lives in trudi.policies.diffusion.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.policies.diffusion import (
    DEFAULT_ACTION_BOUNDS,
    ActionBounds,
    resolve_eta_bounds,
    is_pre_repair_actor_state,
    merge_pre_repair_actor_state,
    DiffusionTrace,
    masked_term_metrics,
    masked_term_grad_diagnostics,
    DiffusionActor,
    DIME_ENTROPY_START,
    DIME_KL_START,
    DIME_ENTROPY_TARGET_MULT,
    DUAL_PARAMETER_KEYS,
    CANONICAL_DT_SCHEDULE,
    CANONICAL_DT_FACTORS,
    TERM_VALUE_METRICS,
    TERM_GRAD_METRICS,
)

__all__ = [
    "DEFAULT_ACTION_BOUNDS",
    "ActionBounds",
    "resolve_eta_bounds",
    "is_pre_repair_actor_state",
    "merge_pre_repair_actor_state",
    "DiffusionTrace",
    "masked_term_metrics",
    "masked_term_grad_diagnostics",
    "DiffusionActor",
    "DIME_ENTROPY_START",
    "DIME_KL_START",
    "DIME_ENTROPY_TARGET_MULT",
    "DUAL_PARAMETER_KEYS",
    "CANONICAL_DT_SCHEDULE",
    "CANONICAL_DT_FACTORS",
    "TERM_VALUE_METRICS",
    "TERM_GRAD_METRICS",
]
