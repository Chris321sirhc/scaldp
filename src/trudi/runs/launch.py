"""Compatibility forwarder. Logic lives in scaldp.runs.launch.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.launch import (
    TRAINING_FAMILIES,
    family_main,
    family_module,
    family_parser,
    main,
)

__all__ = ["TRAINING_FAMILIES", "family_main", "family_module", "family_parser", "main"]
