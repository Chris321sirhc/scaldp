"""Source descriptions and immutable JSON facts; no target admission."""

from __future__ import annotations
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping
from scaldp.observations.contracts import FrozenFacts, freeze, facts

Facts = Mapping[str, Any]


class FactRecord:
    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (Mapping, list, tuple)):
                object.__setattr__(self, field.name, freeze(value))


@dataclass(frozen=True)
class FileRef(FactRecord):
    path: Path
    sha256: str


@dataclass(frozen=True)
class PolicyDescription(FactRecord):
    policy_id: str
    robot: str
    training_task_id: str
    observation_profile: str
    observation: Facts
    action: Facts
    control_hz: int
    required_capabilities: tuple[str, ...]
    architecture: Facts
    normalizer: Facts
    sampler: str
    provenance: Facts


class UnsupportedActor(ValueError):
    """A named source/artifact dependency prevents honest inference admission."""


def description(
    ref,
    spec,
    observation,
    action,
    architecture,
    normalizer,
    *,
    capabilities=(),
    extra=None,
):
    provenance = dict(ref.provenance)
    provenance.update(
        checkpoint_sha256=ref.checkpoint.sha256, source_validated=True, **(extra or {})
    )
    if "inference_export" in provenance:
        import json
        from scaldp.checkpoints.verification import verify_file
        manifest = verify_file(provenance["inference_export"])
        receipt = json.loads(manifest.path.read_text())
        provenance["inference_artifact"] = receipt["artifact"]
        provenance["inference_manifest_sha256"] = manifest.sha256
    return PolicyDescription(
        ref.id,
        spec.robot,
        ref.provenance["training_task_id"],
        ref.observation_profile,
        observation,
        action,
        spec.control_frequency_hz,
        tuple(capabilities),
        facts(architecture),
        facts(normalizer),
        ref.sampling,
        provenance,
    )


from collections.abc import Mapping
from dataclasses import dataclass

PRIVILEGED_CRITIC_OBSERVATION_DIM = 1222
PRIVILEGED_ACTION_DIM = 12
STAMP_KEY = "privileged_teacher"


@dataclass(frozen=True)
class PrivilegedTeacherContract:
    """The typed identity a privileged checkpoint must carry and serve under."""

    kind: str
    observation_dim: int
    action_dim: int
    joint_order: tuple[str, ...]
    action_scale: tuple[float, ...]
    action_offset: tuple[float, ...]
    history_steps: int = 1


def _contract_from_stamp(stamp) -> PrivilegedTeacherContract:
    """Validate the producing route's stamp; fail closed on every mismatch."""
    if not isinstance(stamp, Mapping):
        raise ValueError(
            f"privileged PPO checkpoint lacks a valid infos.{STAMP_KEY} stamp"
        )
    if stamp.get("kind") != "privileged_critic":
        raise ValueError(
            "privileged PPO checkpoint stamp must declare kind privileged_critic"
        )
    observation_dim = stamp.get("observation_dim")
    if (
        type(observation_dim) is not int
        or observation_dim != PRIVILEGED_CRITIC_OBSERVATION_DIM
    ):
        raise ValueError(
            f"privileged PPO teacher input width must be {PRIVILEGED_CRITIC_OBSERVATION_DIM}"
        )
    action_dim = stamp.get("action_dim")
    if type(action_dim) is not int or action_dim != PRIVILEGED_ACTION_DIM:
        raise ValueError(
            f"privileged PPO teacher action_dim must be {PRIVILEGED_ACTION_DIM}"
        )

    def per_joint(value, name: str) -> tuple:
        if not isinstance(value, (list, tuple)) or len(value) != action_dim:
            raise ValueError(
                f"privileged PPO checkpoint stamp.{name} must list {action_dim} values"
            )
        return tuple(value)

    joint_order = per_joint(stamp.get("joint_order"), "joint_order")
    scale = per_joint(stamp.get("action_scale"), "action_scale")
    offset = per_joint(stamp.get("action_offset"), "action_offset")
    if (
        any(not isinstance(name, str) or not name for name in joint_order)
        or len(set(joint_order)) != action_dim
    ):
        raise ValueError(
            "privileged PPO checkpoint stamp.joint_order must list distinct joint names"
        )
    history = stamp.get("history_steps", 1)
    if type(history) is not int or history < 1:
        raise ValueError(
            "privileged PPO checkpoint stamp.history_steps must be a positive integer"
        )
    if history > 1:
        raise ValueError(
            "privileged PPO teacher must be memoryless (D5): history_steps > 1 refused"
        )
    return PrivilegedTeacherContract(
        kind="privileged_critic",
        observation_dim=observation_dim,
        action_dim=action_dim,
        joint_order=tuple(joint_order),
        action_scale=tuple(float(value) for value in scale),
        action_offset=tuple(float(value) for value in offset),
        history_steps=history,
    )
