"""Stateful actor inference for unbounded interactive sessions, without learners."""

from __future__ import annotations

import torch
from scaldp.tasks import get_task_spec
from scaldp.inference.loading import base_model, load_action_matching_actor_checkpoint
from scaldp.inference.adapters.common import freeze_module
from scaldp.inference.inputs import _groups
from scaldp.policies.specs import actor_spec_from_checkpoint


class InteractiveActor:
    def __init__(self, predict, reset=None, *, camera_shape=None):
        self.predict = predict
        self.reset_callback = reset
        self.camera_shape = camera_shape

    def __call__(self, groups):
        with torch.inference_mode():
            return self.predict(groups)

    @torch.inference_mode()
    def reset(self, env_ids=(0,)):
        if self.reset_callback is not None:
            self.reset_callback(env_ids)


def validate_coordinates(source, joint_order, scale, offset):
    """Check recorded action coordinates against the source task factory."""
    from types import SimpleNamespace
    from scaldp.inference.adapters.native import source_recipe

    spec = get_task_spec(source.task_id)
    profile = (
        "depth" if spec.camera_shape else "scan" if spec.has_twist_command else "state"
    )
    _, _, _, action = source_recipe(
        SimpleNamespace(
            provenance={"training_task_id": source.task_id}, observation_profile=profile
        )
    )
    if (
        tuple(action["joint_order"]) != tuple(joint_order)
        or not torch.allclose(
            torch.tensor(action["resolved_scale"]),
            torch.tensor(scale),
            atol=1e-6,
            rtol=0,
        )
        or not torch.allclose(
            torch.tensor(action["resolved_offset"]),
            torch.tensor(offset),
            atol=1e-6,
            rtol=0,
        )
    ):
        raise ValueError("source joint order/scale/offset differs from registered task")


def load_interactive_actor(source, *, device="cpu", sampler="ode"):
    """Reuse the existing family constructors, preserving normalizers and history."""
    from scaldp.checkpoints.source import sha256

    if sha256(source.checkpoint) != source.sha256:
        raise ValueError("checkpoint changed since source resolution")
    spec = get_task_spec(source.task_id)
    payload, loader = source.payload, source.loader
    if sampler not in ("ode", "sde"):
        raise ValueError("sampler must be ode or sde")
    if loader == "ppo_rsl_rl":
        from scaldp.inference.adapters.ppo import load_ppo_actor

        normalization = source.describe()["normalization"]
        epsilon = (
            0.0 if normalization.get("kind") == "Identity" else normalization["eps"]
        )
        model = freeze_module(
            load_ppo_actor(
                source.checkpoint,
                device,
                expected_contract=(spec.actor_obs_dim, spec.action_dim),
                normalizer_epsilon=epsilon,
            )
        )
        return InteractiveActor(lambda g: model(g["actor"].to(device)))
    if loader == "go2_depth_privileged_ppo":
        from scaldp.inference.adapters.privileged import load_privileged_ppo_actor

        model, _, contract = load_privileged_ppo_actor(
            source.checkpoint, source.sha256, device=device
        )
        validate_coordinates(
            source, contract.joint_order, contract.action_scale, contract.action_offset
        )
        if contract.action_dim != spec.action_dim:
            raise ValueError("privileged source action dimension mismatch")
        freeze_module(model)
        from tensordict import TensorDict

        return InteractiveActor(
            lambda g: model(
                TensorDict(
                    {"critic": g["critic"].to(device)},
                    batch_size=[g["critic"].shape[0]],
                )
            )
        )
    if loader in ("go2_depth_ppo", "go2_depth_dagger"):
        from scaldp.inference.adapters.depth import ppo_model, dagger_model

        model = (
            ppo_model(payload, source.task_id, device)[0]
            if loader == "go2_depth_ppo"
            else dagger_model(payload, device)[0]
        )
        return InteractiveActor(
            lambda g: model(_groups({k: g[k].to(device) for k in ("actor", "camera")})),
            camera_shape=spec.camera_shape,
        )
    if loader not in (
        "ctrudi",
        "trudi_student",
        "trudi_gaussian",
        "go2_depth_trudi",
        "go2_depth_gaussian",
    ):
        raise ValueError(f"unsupported interactive loader: {loader}")
    if loader == "trudi_student":
        loaded, _ = load_action_matching_actor_checkpoint(source.checkpoint, device)
        scaling = source.payload["metadata"]["shaping_contract"]["action_scaling"]
        validate_coordinates(
            source, scaling["joint_order"], scaling["scale"], scaling["offset"]
        )
        model, normalizer = loaded.actor, loaded.actor_normalizer
        freeze_module(model)
        freeze_module(normalizer)
    else:
        model, normalizer, _, _ = base_model(payload, device)
    config = payload["resolved_config"]
    k = config["contract"]
    for name, expected in (
        ("action_dim", spec.action_dim),
        ("control_frequency_hz", spec.control_frequency_hz),
    ):
        if k[name] != expected:
            raise ValueError(f"source {name} differs from task registry")
    generator = torch.Generator(device=device).manual_seed(
        int(config.get("diffusion", {}).get("deployment_seed", 0))
    )
    if "gaussian" in loader and sampler != "ode":
        raise ValueError("Gaussian playback requires deterministic ode mean")
    actor_spec = actor_spec_from_checkpoint(payload)
    window = actor_spec.window
    if actor_spec.camera_shape:
        from scaldp.checkpoints.depth import (
            depth_policy_schema,
            depth_policy_schema_version,
        )

        schema = depth_policy_schema(config)
        if depth_policy_schema_version(schema, source.task_id) not in (2, 3):
            raise ValueError(
                "depth source requires registered schema-2 camera/action contract or stamped history"
            )
        if window is not None:
            from scaldp.inference.window import WindowEvalPredictor

            predictor = WindowEvalPredictor(
                model, normalizer, window, sampler=sampler, generator=generator
            )
            return InteractiveActor(
                lambda g: predictor({k: g[k].to(device) for k in ("actor", "camera")}),
                predictor.reset,
                camera_shape=actor_spec.camera_shape,
            )

        def predict(g):
            packed = torch.cat(
                (g["actor"].to(device), g["camera"].to(device).flatten(1)), dim=1
            )
            return model.sample(
                normalizer(packed), sampler=sampler, generator=generator
            )
    else:
        if k["actor_observation_dim"] != spec.actor_obs_dim:
            raise ValueError("source actor observation dimension mismatch")

        def predict(g):
            return model.sample(
                normalizer(g["actor"].to(device)), sampler=sampler, generator=generator
            )

    return InteractiveActor(predict, camera_shape=actor_spec.camera_shape)
