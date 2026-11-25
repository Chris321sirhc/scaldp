"""Compatibility forwarder. Logic lives in scaldp.trainers.multihead.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.multihead import (
    MultiTeacherStudentTrainer,
    STUDENT_TRAINER_CHECKPOINT_FORMAT_VERSION,
    _finite,
)

__all__ = [
    "MultiTeacherStudentTrainer",
    "STUDENT_TRAINER_CHECKPOINT_FORMAT_VERSION",
    "_finite",
]
