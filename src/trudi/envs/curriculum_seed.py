"""Compatibility forwarder. Logic lives in scaldp.envs.curriculum_seed.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.envs.curriculum_seed import (
    KNOB,
    SEED_SCHEMA_VERSION,
    SeedWithoutResumeError,
    apply_curriculum_seed,
    load_curriculum_seed,
    maybe_apply_from_environment,
    occupancy_assignments,
    refuse_seed_without_resume,
    validate_occupancy,
)

__all__ = [
    "KNOB",
    "SEED_SCHEMA_VERSION",
    "SeedWithoutResumeError",
    "apply_curriculum_seed",
    "load_curriculum_seed",
    "maybe_apply_from_environment",
    "occupancy_assignments",
    "refuse_seed_without_resume",
    "validate_occupancy",
]
