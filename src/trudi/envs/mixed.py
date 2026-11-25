"""Compatibility forwarder. Logic lives in scaldp.envs.mixed.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.envs.mixed import (
    MIXED_FAMILY_TASK_ID,
    MixedFamilyEnv,
    build_mixed_env,
)

__all__ = ["MIXED_FAMILY_TASK_ID", "MixedFamilyEnv", "build_mixed_env"]
