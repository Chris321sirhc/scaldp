"""Scope: Pure actor/critic and depth extraction; adapter delegates here.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations
from typing import Any
import torch


def _groups(
    observation: Any, info: dict[str, Any] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    groups: dict[str, Any] = {}
    if isinstance(observation, dict):
        groups.update(observation)
    if info and isinstance(info.get("observations"), dict):
        for key, value in info["observations"].items():
            groups.setdefault(key, value)
    actor = groups.get("actor", groups.get("policy", observation))
    critic = groups.get("critic", actor)
    if not isinstance(actor, torch.Tensor) or not isinstance(critic, torch.Tensor):
        raise TypeError("mjlab observations must resolve to actor and critic tensors")
    return actor.float(), critic.float()


def extract_observation_groups(
    observation: Any,
    info: dict[str, Any] | None = None,
    *,
    task_id: str | None = None,
    observation_schema_version: int | None = None,
    actor_reads_camera: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure (actor, critic) extraction from one mjlab observation return.

    The startup relocation needs the adapter's exact group logic without going
    through ``MjlabAdapter.reset`` (which would reset the environment a second
    time). This is that logic, unchanged, under a stable name; the adapter keeps
    calling ``_groups``.
    """
    if task_id is None or not actor_reads_camera:
        return _groups(observation, info)
    from scaldp.tasks import get_task_spec

    if get_task_spec(task_id).camera_shape is None:
        return _groups(observation, info)
    proprio, camera, critic, _teacher = extract_depth_observation_groups(
        observation,
        info,
        task_id=task_id,
        observation_schema_version=observation_schema_version,
    )
    spec = get_task_spec(task_id)
    packed = (
        _teacher
        if observation_schema_version in (None, spec.observation_schema_version)
        else torch.cat((proprio, camera.flatten(1)), dim=1)
    )
    return packed, critic


def extract_depth_observation_groups(
    observation: Any,
    info: dict[str, Any] | None = None,
    *,
    task_id: str,
    observation_schema_version: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract schema-2 groups and pack its teacher input, or explicitly read schema 1."""
    from scaldp.tasks import get_task_spec

    spec = get_task_spec(task_id)
    if spec.camera_shape is None or spec.teacher_obs_dim is None:
        raise ValueError(f"{task_id} has no registered depth observation contract")
    version = (
        spec.observation_schema_version
        if observation_schema_version is None
        else observation_schema_version
    )
    if type(version) is not int or version not in (1, spec.observation_schema_version):
        raise ValueError(f"{task_id} does not support observation schema {version}")
    groups = dict(observation) if isinstance(observation, dict) else {}
    if info and isinstance(info.get("observations"), dict):
        for key, value in info["observations"].items():
            groups.setdefault(key, value)
    expected = {
        "actor": (2, (spec.actor_obs_dim,)),
        "camera": (4, spec.camera_shape),
        "critic": (2, (261 if version == 1 else spec.critic_obs_dim,)),
    }
    if version == 1:
        expected["teacher"] = (2, (234,))
    elif "teacher" in groups:
        raise ValueError(
            f"{task_id} schema 2 forbids a separate teacher observation group"
        )
    values = []
    for name, (rank, expected_tail) in expected.items():
        value = groups.get(name)
        if (
            not isinstance(value, torch.Tensor)
            or value.ndim != rank
            or tuple(value.shape[1:]) != tuple(expected_tail)
        ):
            raise ValueError(
                f"{task_id} requires {name} shape (B,{','.join(map(str, expected_tail))})"
            )
        values.append(value.float())
    proprio, camera, critic = values[:3]
    if any(
        value.shape[0] != proprio.shape[0] or value.device != proprio.device
        for value in values[1:]
    ):
        raise ValueError(
            f"{task_id} observation groups must share batch size and device"
        )
    if any(not torch.isfinite(value).all() for value in values):
        raise ValueError(f"{task_id} observation groups must be finite")
    if torch.any(camera < -0.5) or torch.any(camera > 0.5):
        raise ValueError(f"{task_id} camera values must be in [-0.5, 0.5]")
    teacher = (
        values[3] if version == 1 else torch.cat((proprio, camera.flatten(1)), dim=1)
    )
    return proprio, camera, critic, teacher


def extract_scan_teacher_observation(
    observation: Any, info: dict[str, Any] | None = None, *, observation_dim: int = 234
) -> torch.Tensor:
    """Read the separate native scan actor group; never reconstruct it from critic data."""
    groups = dict(observation) if isinstance(observation, dict) else {}
    if info and isinstance(info.get("observations"), dict):
        for name, value in info["observations"].items():
            groups.setdefault(name, value)
    value = groups.get("teacher_scan")
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] != observation_dim:
        raise ValueError(f"scan PPO teacher requires teacher_scan shape (B,{observation_dim})")
    if not torch.isfinite(value).all():
        raise ValueError("scan PPO teacher observations must be finite")
    return value.float()


__all__ = [
    "extract_observation_groups",
    "extract_depth_observation_groups",
    "extract_scan_teacher_observation",
]
