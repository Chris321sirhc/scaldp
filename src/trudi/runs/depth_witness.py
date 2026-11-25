"""Compatibility forwarder. Logic lives in scaldp.runs.depth_witness.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.depth_witness import (
    FLAG,
    Path,
    TASK,
    TASKS,
    os,
    torch,
    write_initial_encoder,
)

__all__ = ["FLAG", "Path", "TASK", "TASKS", "os", "torch", "write_initial_encoder"]
