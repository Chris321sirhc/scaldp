"""Scope: Ordered trainer construction composes policies.factory, supervision, storage and diagnostics.
Non-goals: No rollout/update coordination, policy estimator changes or checkpoint decoding.
Shapes: Config declares actor/critic/action widths; storage allocates (T,N,*) columns.
Dtype/device: Constructed modules and optimizer tensors follow the requested torch device.
RNG: Preserve actor, reference, critic, optional diagnostics and KD construction order.
Gradients: Actor duals stay in actor Adam; critic Adam and diagnostic optimizers stay separate.
State identity: Return existing-shaped modules directly, with historical parameter order and keys.
Configuration: Profile kind, objective direction, depth task contract, active KD and diagnostics select components.
"""

from __future__ import annotations
from typing import Any
import torch
from scaldp.policies.factory import build_actor
from scaldp.policies.specs import decode_actor_spec
from scaldp.policies.critic import DistributionalCritic
from scaldp.observations.normalizer import EmpiricalNormalizer
from scaldp.inference.loading import make_actor_normalizer
from scaldp.config_guided import parse_guided_settings
from scaldp.supervision.guided_kd import GuidedKdLoss
from scaldp.supervision.gaussian_kd import GaussianKdLoss
from scaldp.tasks import get_task_spec
from scaldp.trainers.diagnostics import DiagnosticValueHeads
from scaldp.trainers.storage.rollout import (
    RolloutStorage,
    DiagnosticRolloutStorage,
    GuidedKdRolloutStorage,
    RoutedGuidedKdRolloutStorage,
)
from scaldp.trainers.storage.depth import (
    DepthRolloutStorage,
    DepthGuidedRolloutStorage,
    DepthRoutedGuidedRolloutStorage,
)
from scaldp.trainers.interfaces import Components
from scaldp.trainers.objectives.diffusion import DiffusionObjective
from scaldp.trainers.objectives.gaussian import GaussianObjective

from scaldp.checkpoints.contracts import check_eta_bounds_against_guard


def assemble_components(
    config,
    num_envs,
    device,
    *,
    format_version,
    actor_kind,
    objective_profile,
    resolved_config,
):
    """Build components in the historical order, including validation and RNG draws."""
    from scaldp.checkpoints.contracts import refuse_forward_active_kd

    refuse_forward_active_kd(config)
    kd_type = GaussianKdLoss if actor_kind == "gaussian" else GuidedKdLoss
    contract = config["contract"]
    network = config["network"]
    diffusion = config["diffusion"]
    training = config["training"]
    task_id = config.get("task_id")
    from scaldp.observations.inputs import actor_camera_shape

    camera_shape = actor_camera_shape(config)
    if camera_shape is not None:
        if tuple(contract.get("camera_shape", ())) != camera_shape:
            raise ValueError("depth trainer requires the task's declared camera_shape")
        if training.get("diagnostic_value_heads", False):
            raise ValueError("depth trainer does not support diagnostic_value_heads")
    from scaldp.observations.depth_encoder_ids import ENCODER_V1
    from scaldp.observations.window_buffer import WindowCarry, resolve_window_layout
    from scaldp.checkpoints.contracts import config_depth_encoder_kind
    from scaldp.trainers.storage.depth import (
        WindowDepthRolloutStorage,
        WindowDepthGuidedRolloutStorage,
        WindowDepthRoutedGuidedRolloutStorage,
    )

    observations_spec = None
    # Action matching already used a teacher mapping before observation specs.
    # Its family selector belongs to action_matching_config, not the depth parser.
    if "observations" in config or (
        isinstance(config.get("teacher"), dict) and "action_matching" not in config
    ):
        from scaldp.observations.specs import parse_observation_block

        observations_spec = parse_observation_block(
            config, control_hz=int(contract["control_frequency_hz"])
        )
    encoder_kind = (
        config_depth_encoder_kind(config) if camera_shape is not None else ENCODER_V1
    )
    window_layout, _, _ = resolve_window_layout(observations_spec, encoder=encoder_kind)
    if window_layout is not None and camera_shape is None:
        raise ValueError("observations windows require a depth task")
    actor = build_actor(
        decode_actor_spec(
            contract,
            network,
            diffusion,
            kind=actor_kind,
            camera_shape=camera_shape,
            window=window_layout,
            encoder=encoder_kind,
            version=5 if camera_shape is not None else format_version,
        )
    ).to(device)
    # Materialise the resolved bounds back into the config the checkpoint carries.
    # A `rule` selector is an instruction, not a description: leaving it in
    # `resolved_config` would make the payload's top-level `action_bounds`
    # disagree with it, and would make every later reconstruction re-derive from
    # the MJCF instead of reading what this run actually trained under. Only when
    # the key is already present -- writing one in would break the W-0f invariant
    # that an overlay without the key resolves byte-identically to before.
    if "action_bounds" in diffusion:
        resolved_config["diffusion"]["action_bounds"] = actor.action_bounds.to_config()
    reference_actor = actor.reference_copy().to(device)
    critic = DistributionalCritic(
        contract["critic_observation_dim"],
        contract["action_dim"],
        network["critic_width"],
        network["critic_atoms"],
        tuple(network["critic_support"]),
        network["auxiliary_feature_dim"],
        target_mode=str(network.get("critic_target_mode", "pdf_centres")),
        zero_dist_prior=bool(network.get("critic_zero_dist", False)),
    ).to(device)
    chan_delta = str(training.get("normalizer_chan_delta", "pre"))
    actor_normalizer = make_actor_normalizer(
        contract["actor_observation_dim"], camera_shape, chan_delta=chan_delta
    ).to(device)
    critic_normalizer = EmpiricalNormalizer(
        contract["critic_observation_dim"], chan_delta=chan_delta
    ).to(device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=training["learning_rate"])
    critic_optimizer = torch.optim.Adam(
        critic.parameters(), lr=training["learning_rate"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    # S-T-TERM-LOGGING step 4: diagnostic value heads, off by default. When on,
    # the storage carries the two reward component columns and the heads fit them
    # after each update's policy work; the policy path is untouched either way.
    diagnostic_value_heads_enabled = bool(training.get("diagnostic_value_heads", False))
    diagnostic_heads: DiagnosticValueHeads | None = None
    storage_cls = DepthRolloutStorage if camera_shape is not None else RolloutStorage
    if window_layout is not None:
        storage_cls = WindowDepthRolloutStorage
    if diagnostic_value_heads_enabled:
        storage_cls = DiagnosticRolloutStorage
        diagnostic_heads = DiagnosticValueHeads(
            observation_dim=contract["critic_observation_dim"],
            action_dim=contract["action_dim"],
            learning_rate=float(training["learning_rate"]),
            seed=int(config["seed"]),
            device=device,
        )
    # Candidate A (H-E21). The settings exist whenever the config carries a
    # `guided_distillation` block; the KD loss, its generator and the teacher
    # columns exist only at lambda > 0. lambda = 0 is Base TruDi: same storage,
    # same objective, same RNG stream (the zero-KD control of ADR 2026-09-23).
    guided_settings = parse_guided_settings(config)
    check_eta_bounds_against_guard(
        actor.eta_bounds, guided_settings, float(diffusion["initial_std"])
    )
    guided_kd = None
    if guided_settings is not None and guided_settings.active:
        guided_kd = kd_type(
            guided_settings,
            steps=int(diffusion["steps"]),
            action_dim=int(contract["action_dim"]),
            initial_std=float(diffusion["initial_std"]),
            seed=int(resolved_config["seed"]),
            device=device,
        )
        # Routed (H-E41): one more column, the label that chose each row's expert.
        if camera_shape is not None:
            storage_cls = (
                DepthRoutedGuidedRolloutStorage
                if guided_settings.routing is not None
                else DepthGuidedRolloutStorage
            )
            if window_layout is not None:
                storage_cls = (
                    WindowDepthRoutedGuidedRolloutStorage
                    if guided_settings.routing is not None
                    else WindowDepthGuidedRolloutStorage
                )
        else:
            storage_cls = (
                RoutedGuidedKdRolloutStorage
                if guided_settings.routing is not None
                else GuidedKdRolloutStorage
            )
    storage = storage_cls(
        training["rollout_steps"],
        num_envs,
        contract["actor_observation_dim"],
        contract["critic_observation_dim"],
        contract["action_dim"],
        device,
        feature_dim=network["auxiliary_feature_dim"],
        **({"layout": window_layout} if window_layout is not None else {}),
    )
    if window_layout is not None:
        storage.carry = WindowCarry(window_layout, num_envs, device)
    objective = (
        GaussianObjective()
        if actor_kind == "gaussian"
        else DiffusionObjective(objective_profile)
    )
    return Components(
        actor,
        reference_actor,
        critic,
        actor_normalizer,
        critic_normalizer,
        storage,
        objective,
        guided_kd,
        guided_settings,
        diagnostic_heads,
        actor_optimizer,
        critic_optimizer,
        scaler,
    )


__all__ = ["assemble_components", "check_eta_bounds_against_guard"]
