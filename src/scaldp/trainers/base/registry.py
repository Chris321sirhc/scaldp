"""Scope: Lazy Base trainer factories; composes frozen checkpoint contracts without implementing schemas.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Existing family observation/action and checkpoint shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
from collections.abc import Mapping
from dataclasses import replace
from typing import Any
from scaldp.checkpoints.contracts import (
    BaseProfile,
    _validate_canonical_config,
    _validate_forward_config,
    _validate_gaussian_config,
    depth_checkpoint_schemas,
    checkpoint_format_for_config,
    _checkpoint_version,
    validate_base_checkpoint_payload,
    checkpoint_action_bounds,
    _max_supported_format_version,
    get_base_profile,
    validate_student_checkpoint_metadata,
    CANONICAL_PROFILE,
    FORWARD_PROFILE,
    GAUSSIAN_PROFILE,
    LEGACY_FORMAT_VERSIONS,
    DEPTH_TASK_ID,
    DEPTH_TASK_IDS,
    _DEPTH_CAMERA_SHAPE,
    _DEPTH_CONTRACT_V1,
    _DEPTH_CONTRACT,
    _DEPTH_PERCEPTION,
    _DEPTH_PERCEPTION_V1,
    _DEPTH_ENCODER,
    _IDENTITIES,
    STUDENT_ROUTING_MODES,
    STUDENT_CHECKPOINT_FORMAT_VERSION,
    _STUDENT_METADATA_FIELDS,
)
from scaldp.checkpoints.contracts import _PROFILES as _CONTRACT_PROFILES


def _create_canonical_trainer(
    config: Mapping[str, Any], num_envs: int, device: str | Any
) -> Any:
    # The trainer import remains lazy even though the factory itself is registered.
    from scaldp.trainers.base.reverse import ReverseBaseTrainer

    return ReverseBaseTrainer(dict(config), num_envs, device)


def _create_forward_trainer(
    config: Mapping[str, Any], num_envs: int, device: str | Any
) -> Any:
    # The trainer import remains lazy even though the factory itself is registered.
    from scaldp.trainers.base.forward import ForwardBaseTrainer

    return ForwardBaseTrainer(dict(config), num_envs, device)


def _create_gaussian_trainer(
    config: Mapping[str, Any], num_envs: int, device: str | Any
) -> Any:
    # The trainer import remains lazy even though the factory itself is registered.
    from scaldp.trainers.base.gaussian import GaussianReverseTrainer

    return GaussianReverseTrainer(dict(config), num_envs, device)


_FACTORIES = {
    CANONICAL_PROFILE: _create_canonical_trainer,
    FORWARD_PROFILE: _create_forward_trainer,
    GAUSSIAN_PROFILE: _create_gaussian_trainer,
}
_PROFILES = {
    name: replace(profile, trainer_factory=_FACTORIES[name])
    for name, profile in _CONTRACT_PROFILES.items()
}


def get_base_profile(name: str) -> BaseProfile:
    """Return the registered Base profile or fail closed."""
    try:
        return _PROFILES[name]
    except KeyError as error:
        raise ValueError(f"unknown Base TruDi profile {name!r}") from error


def create_base_trainer(
    config: Mapping[str, Any], num_envs: int, device: str | Any
) -> Any:
    """Construct the registered Base trainer after profile validation."""
    profile_name = config.get("algorithm_profile")
    if not isinstance(profile_name, str):
        raise ValueError(
            "Base trainer config requires algorithm_profile 'canonical_reverse_base'"
        )
    profile = get_base_profile(profile_name)
    assert profile.config_validator is not None and profile.trainer_factory is not None
    profile.config_validator(config)
    return profile.trainer_factory(config, num_envs, device)


def create_base_trainer_from_checkpoint(
    payload: Mapping[str, Any],
    num_envs: int,
    device: str | Any,
    *,
    restore_rng: bool = False,
    load_training_state: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Dispatch and construct an evaluation-ready trainer from a payload."""
    if "inference_only" in payload:
        raise ValueError("inference-only checkpoint is non-resumable; use the original full checkpoint")
    profile = validate_base_checkpoint_payload(payload)
    if profile.evaluator_only_legacy and load_training_state:
        raise RuntimeError("legacy v1/v2 Base TruDi checkpoints are evaluation-only")
    config = payload.get("resolved_config")
    if not isinstance(config, Mapping):
        raise ValueError("C-TruDi checkpoint requires resolved_config")
    trainer = (
        create_base_trainer(config, num_envs, device)
        if not profile.evaluator_only_legacy
        else _create_legacy_trainer(config, num_envs, device, payload)
    )
    trainer.load_checkpoint_payload(
        dict(payload), restore_rng=restore_rng, load_training_state=load_training_state
    )
    return trainer, dict(payload)


def _create_legacy_trainer(
    config: Mapping[str, Any],
    num_envs: int,
    device: str | Any,
    payload: Mapping[str, Any],
) -> Any:
    """Legacy construction is selected only after v1/v2 identity validation."""
    from scaldp.trainers.base.reverse import ReverseBaseTrainer

    return ReverseBaseTrainer(dict(config), num_envs, device)


__all__ = [
    "BaseProfile",
    "_validate_canonical_config",
    "_create_canonical_trainer",
    "_create_forward_trainer",
    "_validate_gaussian_config",
    "_create_gaussian_trainer",
    "_validate_forward_config",
    "_max_supported_format_version",
    "get_base_profile",
    "depth_checkpoint_schemas",
    "checkpoint_format_for_config",
    "_checkpoint_version",
    "validate_base_checkpoint_payload",
    "checkpoint_action_bounds",
    "create_base_trainer",
    "create_base_trainer_from_checkpoint",
    "_create_legacy_trainer",
    "CANONICAL_PROFILE",
    "FORWARD_PROFILE",
    "GAUSSIAN_PROFILE",
    "LEGACY_FORMAT_VERSIONS",
    "DEPTH_TASK_ID",
    "DEPTH_TASK_IDS",
    "_DEPTH_CAMERA_SHAPE",
    "_DEPTH_CONTRACT_V1",
    "_DEPTH_CONTRACT",
    "_DEPTH_PERCEPTION",
    "_DEPTH_PERCEPTION_V1",
    "_DEPTH_ENCODER",
    "_PROFILES",
    "_IDENTITIES",
]
