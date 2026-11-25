"""Compatibility forwarder. Logic lives in scaldp.actions.transforms.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.actions.transforms import (
    affine_action,
    tanh_log_det,
)

__all__ = ["affine_action", "tanh_log_det"]
