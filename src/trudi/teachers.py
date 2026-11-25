"""Compatibility forwarder. Logic lives in trudi.supervision.ppo.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.supervision.ppo import (
    Path,
    Any,
    Sequence,
    nn,
    CANONICAL_FAMILIES,
    load_teacher_records,
    ordered_families,
    student_family_records,
    verify_record,
    teacher_contract_for_task,
    _ObservationNormalizer,
    FrozenPpoTeacher,
    _actor_state,
    load_ppo_teacher,
    TeacherRouter,
    load_teacher_manifest,
)

__all__ = [
    "Path",
    "Any",
    "Sequence",
    "nn",
    "CANONICAL_FAMILIES",
    "load_teacher_records",
    "ordered_families",
    "student_family_records",
    "verify_record",
    "teacher_contract_for_task",
    "_ObservationNormalizer",
    "FrozenPpoTeacher",
    "_actor_state",
    "load_ppo_teacher",
    "TeacherRouter",
    "load_teacher_manifest",
]
