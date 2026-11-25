"""Compatibility forwarder. Logic lives in scaldp.tasks.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.tasks import (
    ACTION_VARIANT_TASKS,
    GO2_G1CMD_FAMILIES,
    LEGACY_FAMILIES,
    MODE_SUFFIXES,
    ROBOT_SPECS,
    RobotSpec,
    TASK_SPECS,
    TERRAIN_FAMILIES,
    TaskSpec,
    get_robot_spec,
    get_task_spec,
    overlay_directory,
    teacher_contract_for_task,
)

__all__ = [
    "ACTION_VARIANT_TASKS",
    "GO2_G1CMD_FAMILIES",
    "LEGACY_FAMILIES",
    "MODE_SUFFIXES",
    "ROBOT_SPECS",
    "RobotSpec",
    "TASK_SPECS",
    "TERRAIN_FAMILIES",
    "TaskSpec",
    "get_robot_spec",
    "get_task_spec",
    "overlay_directory",
    "teacher_contract_for_task",
]
