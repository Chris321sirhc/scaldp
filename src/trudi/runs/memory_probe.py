"""Compatibility forwarder. Logic lives in scaldp.runs.memory_probe.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.memory_probe import (
    ENV_FLAG,
    enabled,
    log_gpu_memory,
    log_update_memory,
)

__all__ = ["ENV_FLAG", "enabled", "log_gpu_memory", "log_update_memory"]
