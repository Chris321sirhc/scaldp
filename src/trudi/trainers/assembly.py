"""Compatibility forwarder. Logic lives in scaldp.trainers.assembly.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.assembly import (
    assemble_components,
    check_eta_bounds_against_guard,
)

__all__ = ["assemble_components", "check_eta_bounds_against_guard"]
