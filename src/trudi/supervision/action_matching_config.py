"""Compatibility forwarder. Logic lives in scaldp.supervision.action_matching_config.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.supervision.action_matching_config import (
    ACTION_MATCHING_MODE,
    ACTION_MATCHING_OBJECTIVE,
    ACTION_MATCHING_TASK_CONTRACTS,
    ActionMatchingTaskContract,
    _finite_number,
    _task_contract_from_spec,
    action_contract_digest,
    load_action_matching_config,
    shaping_contract,
    shaping_contract_digest,
    validate_shaping_contract,
)

__all__ = [
    "ACTION_MATCHING_MODE",
    "ACTION_MATCHING_OBJECTIVE",
    "ACTION_MATCHING_TASK_CONTRACTS",
    "ActionMatchingTaskContract",
    "_finite_number",
    "_task_contract_from_spec",
    "action_contract_digest",
    "load_action_matching_config",
    "shaping_contract",
    "shaping_contract_digest",
    "validate_shaping_contract",
]
