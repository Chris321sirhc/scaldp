"""Scope: Base payload/restore codec and historical score architecture; composes contracts and shared io, inherits no engine.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Existing family observation/action and checkpoint shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
import copy
import warnings
from collections.abc import Mapping
from typing import Any
import torch
from scaldp.checkpoints.io import capture_rng_state, restore_rng_state
from scaldp.checkpoints.contracts import (
    DEPTH_TASK_IDS,
    checkpoint_format_for_config,
    depth_checkpoint_schemas,
    get_base_profile,
    validate_base_checkpoint_payload,
)
from scaldp.actions.bounds import resume_bounds_note
from scaldp.policies.critic import DistributionalCritic


def checkpoint_payload(self, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    profile = get_base_profile(self.PROFILE_NAME)
    format_version = checkpoint_format_for_config(self.config)
    # CW-46 (version, profile) identity: format 5 has two producers — the
    # depth canonical profile (contract-gated) and the Gaussian student arm
    # on non-depth tasks (no depth contract to check).
    schemas = (
        depth_checkpoint_schemas(self.config)
        if format_version == 5 and self.config.get("task_id") in DEPTH_TASK_IDS
        else {}
    )
    return {
        # Registered Base profiles own their format/profile identity. Versions 1
        # and 2 remain legacy evaluation-only payloads and are never written here.
        "format_version": format_version,
        "profile": profile.name,
        # W-0f: the bound this checkpoint trains under, beside the identity keys.
        # Registry validation requires it to agree with
        # resolved_config.diffusion.action_bounds when present. W-0g: a uniform
        # bound still serialises as the bare float it always was, so every
        # existing payload and every existing reader is unaffected; a per-joint
        # bound writes its explicit b/c vectors and the joint order they were
        # built in.
        "action_bounds": self.actor.action_bounds.to_config(),
        "score_architecture": score_architecture(self),
        **(
            {
                key: schemas[key]
                for key in ("observation_schema", "actor_normalizer_schema")
            }
            if format_version == 5 and self.config.get("task_id") in DEPTH_TASK_IDS
            else {}
        ),
        "actor": self.actor.state_dict(),
        "reference_actor": self.reference_actor.state_dict(),
        "critic": self.critic.state_dict(),
        "auxiliary_predictor": self.critic.auxiliary_predictor.state_dict(),
        "actor_normalizer": self.actor_normalizer.state_dict(),
        "critic_normalizer": self.critic_normalizer.state_dict(),
        "actor_optimizer": self.actor_optimizer.state_dict(),
        "critic_optimizer": self.critic_optimizer.state_dict(),
        "scaler": self.scaler.state_dict(),
        "storage": self.storage.checkpoint_state_dict(),
        "global_transitions": self.global_transitions,
        "iteration": self.iteration,
        "support_restarts": self.support_restarts,
        "rng": capture_rng_state(self.per_environment_generators),
        "resolved_config": copy.deepcopy(self.config),
        "metadata": copy.deepcopy(metadata or {}),
        **(
            {"diagnostic_value_heads": self.diagnostic_heads.state_dict()}
            if self.diagnostic_heads is not None
            else {}
        ),
        # Candidate A at lambda > 0: the KD generator, so a resume continues the
        # same KD stream. Absent at lambda = 0 (Base payload, key for key).
        **(
            {"guided_kd": self.guided_kd.state_dict()}
            if getattr(self, "guided_kd", None) is not None
            else {}
        ),
    }


def load_checkpoint_payload(
    self,
    payload: dict[str, Any],
    restore_rng: bool = True,
    load_training_state: bool = True,
) -> None:
    from scaldp.checkpoints.contracts import validate_base_restore

    profile = validate_base_restore(
        payload, self.config, self.PROFILE_NAME, load_training_state=load_training_state
    )
    legacy = profile.evaluator_only_legacy
    # T32 (2026-08-29): the action-bounds box is deliberately registered on the
    # actor with persistent=False, so a resume always runs under the box the
    # current config resolves, never one restored from the checkpoint. Compare
    # the payload's box against the one now in force and warn loudly on a
    # difference -- unlike the architecture, the bounds are something we
    # deliberately vary, so this is warn, not refuse. Kept on the trainer so
    # callers can carry it into the run log and metadata.
    self.action_bounds_note = resume_bounds_note(
        payload, self.actor.action_bounds.to_config()
    )
    if self.action_bounds_note is not None:
        warnings.warn(self.action_bounds_note["message"])
    if legacy:
        # Reconstruct the pre-split graph rather than converting its state into
        # the canonical graph. This preserves v1/v2 sample() actions bit-for-bit.
        # R9 retained: scaldp.inference.loading.build_checkpoint_actor only. This exact frozen
        # source record/receipt or actor-factory interface preserves source admission. Keep lazy
        # construction scope. Never import managed eval.runner, lifecycle runners or construct a
        # trainer/teacher/optimizer here.
        from scaldp.inference.loading import build_checkpoint_actor

        contract = self.config["contract"]
        network = self.config["network"]
        self.actor = build_checkpoint_actor(payload).to(self.device)
        self.reference_actor = self.actor.reference_copy().to(self.device)
        self.actor.load_state_dict(payload["actor"], strict=True)
        self.reference_actor.load_state_dict(payload["reference_actor"], strict=True)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.config["training"]["learning_rate"]
        )
        # Evaluation does not need the old critic graph. Loading it into the
        # legacy construction nevertheless keeps the payload contract complete.
        self.critic = DistributionalCritic(
            contract["critic_observation_dim"],
            contract["action_dim"],
            network["critic_width"],
            network["critic_atoms"],
            tuple(network["critic_support"]),
            network["auxiliary_feature_dim"],
            legacy=True,
        ).to(self.device)
    else:
        self.actor.load_state_dict(payload["actor"])
        self.reference_actor.load_state_dict(payload["reference_actor"])
    self.critic.load_state_dict(payload["critic"])
    self.critic.auxiliary_predictor.load_state_dict(payload["auxiliary_predictor"])
    self.actor_normalizer.load_state_dict(payload["actor_normalizer"])
    self.critic_normalizer.load_state_dict(payload["critic_normalizer"])
    if load_training_state:
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.scaler.load_state_dict(payload["scaler"])
        self.storage.load_checkpoint_state_dict(payload["storage"])
        # S-T-TERM-LOGGING step 4: restore the heads only when this trainer runs
        # with them. A heads-off trainer loading a heads-on payload ignores the
        # block (the diagnostics are not part of the policy contract); a heads-on
        # trainer loading a heads-off payload keeps its fresh heads.
        heads_state = payload.get("diagnostic_value_heads")
        if heads_state is not None and self.diagnostic_heads is not None:
            self.diagnostic_heads.load_state_dict(heads_state)
        guided_state = payload.get("guided_kd")
        if (
            restore_rng
            and guided_state is not None
            and getattr(self, "guided_kd", None) is not None
        ):
            self.guided_kd.load_state_dict(guided_state)
    self.global_transitions = int(payload["global_transitions"])
    self.iteration = int(payload["iteration"])
    self.support_restarts = int(payload.get("support_restarts", 0))
    if restore_rng and load_training_state:
        restore_rng_state(payload["rng"], self.per_environment_generators)


__all__ = ["checkpoint_payload", "load_checkpoint_payload", "score_architecture"]


def score_architecture(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
    from scaldp.checkpoints.contracts import base_score_architecture

    return base_score_architecture(self.config if config is None else config)
