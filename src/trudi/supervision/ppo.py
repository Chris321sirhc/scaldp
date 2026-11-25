"""Compatibility forwarder. Logic lives in scaldp.supervision.ppo.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.supervision.ppo import (
    Any,
    CANONICAL_FAMILIES,
    FrozenPpoTeacher,
    Path,
    Sequence,
    TeacherRouter,
    _ObservationNormalizer,
    _actor_state,
    load_ppo_teacher,
    load_teacher_manifest,
    load_teacher_records,
    nn,
    ordered_families,
    student_family_records,
    teacher_contract_for_task,
    verify_record,
)

__all__ = [
    "Any",
    "CANONICAL_FAMILIES",
    "FrozenPpoTeacher",
    "Path",
    "Sequence",
    "TeacherRouter",
    "_ObservationNormalizer",
    "_actor_state",
    "load_ppo_teacher",
    "load_teacher_manifest",
    "load_teacher_records",
    "nn",
    "ordered_families",
    "student_family_records",
    "teacher_contract_for_task",
    "verify_record",
]
