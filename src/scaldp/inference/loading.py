"""Actor/normalizer reconstruction; never assembles a trainer or run."""

from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, field
import torch
from scaldp.checkpoints.depth import _CNN_CONFIG, validate_dagger_payload
from scaldp.checkpoints.contracts import config_depth_encoder_kind
from scaldp.observations.depth_encoder_ids import ENCODER_V1
from scaldp.policies.depth import build_depth_cnn
from scaldp.checkpoints.source import validate_normalizer_state
from scaldp.inference.adapters.common import freeze_module


def build_checkpoint_actor(payload):
    from scaldp.policies.factory import build_actor
    from scaldp.policies.specs import actor_spec_from_checkpoint

    return build_actor(actor_spec_from_checkpoint(payload))


def make_actor_normalizer(width, camera_shape=None, *, chan_delta="pre"):
    from scaldp.observations.normalizer import DepthNormalizer, EmpiricalNormalizer

    return (
        DepthNormalizer(chan_delta=chan_delta)
        if camera_shape is not None
        else EmpiricalNormalizer(width, chan_delta=chan_delta)
    )


def base_model(payload, device):
    """Reuse existing pure actor hooks, without constructing any trainer."""
    from scaldp.checkpoints.contracts import (
        validate_base_checkpoint_payload,
        GAUSSIAN_PROFILE,
    )
    from scaldp.checkpoints.contracts import base_score_architecture

    profile = validate_base_checkpoint_payload(payload)
    config = payload.get("resolved_config")
    if not isinstance(config, dict):
        raise ValueError("Base checkpoint requires resolved_config")
    if profile.config_validator is not None:
        profile.config_validator(config)
    k, n, d = config["contract"], config["network"], config["diffusion"]
    from scaldp.observations.inputs import actor_camera_shape

    camera_shape = actor_camera_shape(config)
    model = build_checkpoint_actor(payload)
    # The current checkpoint loader uses this exact architecture check. Its
    # function accepts an explicit config and needs no trainer instance.
    architecture = base_score_architecture(config)
    if (
        not profile.evaluator_only_legacy
        and payload.get("score_architecture", architecture) != architecture
    ):
        raise ValueError("checkpoint score architecture mismatch")
    model.load_state_dict(payload["actor"], strict=True)
    chan_delta = config.get("training", {}).get("normalizer_chan_delta", "pre")
    normalizer = make_actor_normalizer(
        k["actor_observation_dim"],
        camera_shape if camera_shape else None,
        chan_delta=chan_delta,
    )
    if not isinstance(payload.get("actor_normalizer"), Mapping):
        raise ValueError("Base learned normalizer is required")
    validate_normalizer_state(
        payload["actor_normalizer"], 47 if camera_shape else k["actor_observation_dim"]
    )
    normalizer.load_state_dict(payload["actor_normalizer"], strict=True)
    if torch.any(normalizer.var < 0) or normalizer.count < 0:
        raise ValueError("invalid Base normalizer statistics")
    freeze_module(model.to(device))
    freeze_module(normalizer.to(device))
    return model, normalizer, profile, architecture


@dataclass
class BaseActor:
    actor: object
    actor_normalizer: object
    config: dict
    profile: object
    device: object = None
    num_envs: int = 1
    global_transitions: int = 0
    iteration: int = 0
    support_restarts: int = 0
    window_layout: object = None
    guided_settings: object = None

    @property
    def PROFILE_NAME(self):
        return (
            "canonical_reverse_base"
            if self.profile.evaluator_only_legacy
            else self.profile.name
        )


def load_base_checkpoint(
    checkpoint_path, device="cpu", *, historical=False, num_envs=1
):
    """Decode the existing Base source without constructing its training session."""
    from scaldp.checkpoints.io import load_checkpoint

    payload = load_checkpoint(checkpoint_path, map_location=device)
    if historical:
        return load_base_actor_payload(payload, device, num_envs=num_envs), payload
    model, normalizer, profile, _ = base_model(payload, device)
    return BaseActor(model, normalizer, payload["resolved_config"], profile), payload


def load_base_actor_payload(payload, device="cpu", *, num_envs=1):
    """Historical evaluator reconstruction, preserving its source gates and flags.

    The old evaluator's actor/normalizer remain trainable modules queried under
    no_grad. Managed eval instead uses base_model's existing frozen contract.
    No reference, critic, teacher, optimizer or rollout state is constructed.
    """
    import copy
    from scaldp.checkpoints.contracts import (
        validate_base_checkpoint_payload,
        validate_base_restore,
        check_eta_bounds_against_guard,
    )
    from scaldp.config_guided import parse_guided_settings
    from scaldp.tasks import get_task_spec
    from scaldp.policies.specs import actor_spec_from_checkpoint

    profile = validate_base_checkpoint_payload(payload)
    config = payload.get("resolved_config")
    if not isinstance(config, Mapping):
        raise ValueError("C-TruDi checkpoint requires resolved_config")
    config = copy.deepcopy(dict(config))
    if not profile.evaluator_only_legacy:
        profile.config_validator(config)
    task_id = config.get("task_id")
    from scaldp.observations.inputs import actor_camera_shape

    camera_shape = actor_camera_shape(config)
    contract, training = config["contract"], config["training"]
    if camera_shape is not None:
        if tuple(contract.get("camera_shape", ())) != camera_shape:
            raise ValueError("depth trainer requires the task's declared camera_shape")
        if training.get("diagnostic_value_heads", False):
            raise ValueError("depth trainer does not support diagnostic_value_heads")
    if (
        isinstance(config.get("teacher"), dict)
        and "action_matching" not in config
        and "observations" not in config
    ):
        from scaldp.observations.specs import parse_observation_block

        parse_observation_block(
            config, control_hz=int(contract["control_frequency_hz"])
        )
    spec = actor_spec_from_checkpoint(payload)
    if spec.window is not None and camera_shape is None:
        raise ValueError("observations windows require a depth task")
    model = build_checkpoint_actor(payload).to(device)
    settings = parse_guided_settings(config)
    check_eta_bounds_against_guard(
        model.eta_bounds, settings, float(config["diffusion"]["initial_std"])
    )
    normalizer = make_actor_normalizer(
        contract["actor_observation_dim"],
        camera_shape,
        chan_delta=str(training.get("normalizer_chan_delta", "pre")),
    ).to(device)
    source_profile = (
        "canonical_reverse_base" if profile.evaluator_only_legacy else profile.name
    )
    validate_base_restore(payload, config, source_profile, load_training_state=False)
    model.load_state_dict(payload["actor"], strict=True)
    from scaldp.checkpoints.source import validate_historical_base_state

    validate_historical_base_state(
        payload, model, normalizer, config, legacy=profile.evaluator_only_legacy
    )
    return BaseActor(
        model,
        normalizer,
        config,
        profile,
        torch.device(device),
        num_envs,
        int(payload["global_transitions"]),
        int(payload["iteration"]),
        int(payload.get("support_restarts", 0)),
        spec.window,
        settings,
    )


def load_action_matching_actor_checkpoint(path, device="cpu"):
    from scaldp.checkpoints.io import load_checkpoint
    from scaldp.config_action_matching import (
        ACTION_MATCHING_MODE,
        ACTION_MATCHING_OBJECTIVE,
        validate_shaping_contract,
        validate_action_matching_actor_config,
    )

    payload = load_checkpoint(path, map_location=device)
    if (
        payload.get("training_mode") != ACTION_MATCHING_MODE
        or payload.get("objective") != ACTION_MATCHING_OBJECTIVE
    ):
        raise ValueError(
            "checkpoint is not a marked reward-shaped action-matching student"
        )
    config = payload.get("resolved_config")
    if not isinstance(config, dict):
        raise ValueError("action-matching checkpoint requires resolved_config")
    validate_shaping_contract(payload.get("metadata") or {}, config)
    support = validate_action_matching_actor_config(config)
    loaded = load_base_actor_payload(payload, device)
    bounds = loaded.actor.action_bounds
    if bounds.lower != support.lower or bounds.upper != support.upper:
        raise ValueError(
            "action-matching support disagrees with the Base actor's action bounds"
        )
    return loaded, payload


def make_dagger_student(obs, device, encoder_kind=ENCODER_V1):
    from rsl_rl.models import CNNModel

    if encoder_kind == ENCODER_V1:
        return CNNModel(
            obs,
            {"student": ["actor", "camera"]},
            "student",
            12,
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg=None,
            cnn_cfg=_CNN_CONFIG,
        ).to(device)
    # PF6: the shared encoder enters as a prebuilt CNN (rsl_rl's CNN class has no
    # projection layer and derives its own padding), so the MLP sees 47 + 32.
    return CNNModel(
        obs,
        {"student": ["actor", "camera"]},
        "student",
        12,
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg=None,
        cnns={"camera": build_depth_cnn(encoder_kind)},
    ).to(device)


@dataclass
class DepthDaggerActor:
    student: object
    device: object
    obs: object
    resolved_config: dict
    completed_cycles: int = 0
    optimizer_steps: int = 0
    transitions: int = 0
    groups: dict = field(default_factory=lambda: {"student": ["actor", "camera"]})

    @torch.no_grad()
    def act(self, groups):
        from tensordict import TensorDict

        obs = TensorDict(
            groups, batch_size=[groups["actor"].shape[0]], device=self.device
        )
        action = self.student(obs)
        if not torch.isfinite(action).all():
            raise ValueError("depth DAgger student produced nonfinite actions")
        return action


def load_dagger_actor(payload, *, device="cpu"):
    from tensordict import TensorDict

    config, _ = validate_dagger_payload(payload)
    actor = config["contract"]["actor_observation_dim"]
    camera = config["contract"]["camera_shape"]
    device = torch.device(device)
    obs = TensorDict(
        {"actor": torch.zeros(1, actor), "camera": torch.zeros(1, *camera)},
        batch_size=[1],
        device=device,
    )
    student = make_dagger_student(obs, device, config_depth_encoder_kind(config))
    try:
        student.load_state_dict(payload["student"], strict=True)
    except RuntimeError as error:
        raise ValueError(
            "depth DAgger student state does not match CNNModel schema"
        ) from error
    student.eval()
    [p.requires_grad_(False) for p in student.parameters()]
    return DepthDaggerActor(student, device, obs, config)
