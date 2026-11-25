"""Compatibility forwarder. Logic lives in scaldp.policies.multihead.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.multihead import (
    MultiTeacherStudent,
    kd_weight,
)

__all__ = ["MultiTeacherStudent", "kd_weight"]
