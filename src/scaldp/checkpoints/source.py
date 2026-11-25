"""Scope: SHA-pinned source bytes, payload decode and source dimension/statistic checks.
Non-goals: No target admission or actor construction.
Shapes: Recorded contract dimensions and exact learned normalizer buffer shapes.
Dtype/device: Payload decode stays on CPU; statistic checks preserve tensors.
RNG: Hashing, decoding and validation add no draws.
Gradients: Validation neither detaches nor updates learned buffers.
State identity: Preserve payload mappings, state keys and refusal messages.
Configuration: Read only the source declaration and its pinned file references.
"""

from __future__ import annotations
import json
import re
from collections.abc import Mapping
from dataclasses import is_dataclass, fields
from enum import Enum
import torch

# R9 retained: scaldp.inference.contracts.FileRef only. This exact frozen source record/receipt or
# actor-factory interface preserves source admission. Keep lazy construction scope. Never import
# managed eval.runner, lifecycle runners or construct a trainer/teacher/optimizer here.
from scaldp.inference.contracts import FileRef
from scaldp.checkpoints.verification import verify_file as _verify_file, validate_normalizer_state, sha256


def verify_file(ref):
    checked = _verify_file(ref)
    return ref if isinstance(ref, FileRef) else FileRef(checked.path, checked.sha256)


def read_payload(ref, *, accept_stripped=False):
    if "inference_export" in ref.provenance:
        if not accept_stripped:
            raise ValueError("inference-only checkpoint requires --accept-stripped")
        if ref.loader not in {"go2_depth_gaussian", "go2_depth_trudi"}:
            raise ValueError("inference exports support only Go2 depth Gaussian/TruDi")
        from scaldp.checkpoints.strip import read_export

        payload, _ = read_export(ref.provenance["inference_export"], ref.checkpoint.sha256)
        source = read_source(ref)
        if (source.get("checkpoint_sha256") != ref.checkpoint.sha256
            or plain_recipe(source.get("resolved_config")) != plain_recipe(payload["resolved_config"])):
            raise ValueError("inference export producer source/config mismatch")
        if (payload["global_transitions"] != ref.provenance["transitions"]
            or payload["resolved_config"]["seed"] != ref.provenance["training_seed"]
            or payload["resolved_config"]["task_id"] != ref.provenance["training_task_id"]):
            raise ValueError("inference export producer transitions/seed/task mismatch")
        return payload

    verify_file(ref.checkpoint)  # before pickle deserialization
    payload = torch.load(ref.checkpoint.path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping")
    if "inference_only" in payload:
        raise ValueError("inference-only checkpoint requires --accept-stripped and a pinned export manifest")
    return payload


def read_source(ref):
    source = verify_file(ref.provenance.get("source"))
    with source.path.open() as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("source evidence must be a JSON mapping")
    return value


def plain_recipe(value):
    """Compare saved PPO recipe values without Python addresses/type wrappers."""
    if is_dataclass(value):
        return {f.name: plain_recipe(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, slice):
        return str(value)
    if callable(value):
        return value.__name__
    if isinstance(value, Mapping):
        return {str(k): plain_recipe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain_recipe(v) for v in value]
    if isinstance(value, str):
        match = re.fullmatch(r"<(?:function|class) (.*?) at 0x[0-9a-f]+>", value)
        if match:
            return match[1]
    return value


def validate_dimensions(config, spec):
    k = config.get("contract", {})
    for key, expected in (
        ("actor_observation_dim", spec.actor_obs_dim),
        ("action_dim", spec.action_dim),
        ("control_frequency_hz", spec.control_frequency_hz),
    ):
        if type(k.get(key)) is not int or k[key] != expected:
            raise ValueError(f"checkpoint source {key} mismatch")


__all__ = [
    "verify_file",
    "read_payload",
    "read_source",
    "plain_recipe",
    "validate_dimensions",
    "validate_normalizer_state",
    "sha256",
    "validate_historical_base_state",
]


def validate_historical_base_state(payload, actor, normalizer, config, *, legacy):
    """Retain the historical evaluator's strict non-actor state refusals.

    Reuse the actor for reference validation, then restore its original weights.
    Critic and critic-normalizer schemas use meta tensors: no learned critic
    storage, initialization draws, optimizer or trainer is allocated.
    """
    import warnings
    from scaldp.policies.critic import DistributionalCritic
    from scaldp.observations.normalizer import EmpiricalNormalizer

    actor.load_state_dict(payload["reference_actor"], strict=True)
    actor.load_state_dict(payload["actor"], strict=True)
    contract, network = config["contract"], config["network"]
    with torch.device("meta"):
        critic = DistributionalCritic(
            contract["critic_observation_dim"],
            contract["action_dim"],
            network["critic_width"],
            network["critic_atoms"],
            tuple(network["critic_support"]),
            network["auxiliary_feature_dim"],
            legacy=legacy,
            target_mode="pdf_centres"
            if legacy
            else str(network.get("critic_target_mode", "pdf_centres")),
            zero_dist_prior=False
            if legacy
            else bool(network.get("critic_zero_dist", False)),
        )
        critic_normalizer = EmpiricalNormalizer(
            contract["critic_observation_dim"],
            chan_delta=str(config["training"].get("normalizer_chan_delta", "pre")),
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*copying from a non-meta parameter.*"
        )
        critic.load_state_dict(payload["critic"])
        critic.auxiliary_predictor.load_state_dict(payload["auxiliary_predictor"])
        normalizer.load_state_dict(payload["actor_normalizer"])
        critic_normalizer.load_state_dict(payload["critic_normalizer"])
