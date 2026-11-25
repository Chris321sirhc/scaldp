"""Scope: Retained multihead candidate policy; inherits nn.Module and composes diffusion heads. NOT congruent with canonical_reverse_base; not a Base control or action-matching evidence.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Existing family observation/action and checkpoint shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from scaldp.checkpoints.contracts import (
    STUDENT_CHECKPOINT_FORMAT_VERSION,
    validate_student_checkpoint_metadata,
)
from scaldp.checkpoints.io import (
    load_checkpoint,
)
from scaldp.policies.diffusion import (
    DiffusionActor,
    is_pre_repair_actor_state,
    merge_pre_repair_actor_state,
)
from scaldp.tasks import CANONICAL_FAMILIES, ordered_families


def kd_weight(progress: float) -> float:
    progress = min(max(float(progress), 0.0), 1.0)
    if progress >= 0.6:
        return 0.1
    return 1.0 - 0.9 * progress / 0.6


class MultiTeacherStudent(nn.Module):
    """Retained multi-head KD candidate: shared encoder and one head per family.

    **Non-congruence warning.** This stack is NOT congruent with the current
    ``canonical_reverse_base`` Base TruDi implementation. It shares low-level
    primitives with Base TruDi, but retains the legacy pre-canonical actor graph and
    its paired legacy trainer, with four oracle-routed heads. It is exploratory
    infrastructure only. Its checkpoints and results must not be used as a Base
    control or as evidence of action matching.

    This is **not** the current action-matching student path. The future student is one
    canonical-reverse TruDi policy with an oracle-routed PPO teacher action-distance
    reward, with no per-teacher heads or KD. This class remains for candidate comparison
    and compatibility only.

    The family set is data-driven (I4): ``families`` is an instance attribute resolved
    through :func:`trudi.supervision.manifests.ordered_families`, the head names are the family
    names, and the router's output width is ``len(families)``. A fifth family is a
    config edit -- pass the manifest's family set -- rather than a schema change and a
    re-init. The tuple IS the label mapping and matches ``TeacherRouter.families``, so
    student head i and teacher i are the same terrain.

    The oracle route is the settled teacher-routing boundary. ``router`` and
    ``route_logits`` remain unused diagnostics in this retained candidate; they do not
    make this a learned MoE and do not define the current student design.
    """

    families = CANONICAL_FAMILIES

    def __init__(
        self,
        observation_dim: int = 285,
        action_dim: int = 29,
        encoded_dim: int = 285,
        families: Sequence[str] | None = None,
        candidate_friction_init: float = 0.6931471805599453,
        candidate_entropy_start: float = 1.0,
        candidate_kl_start: float = 0.01,
    ) -> None:
        super().__init__()
        self.families = ordered_families(
            families if families is not None else self.families
        )
        if not self.families:
            raise ValueError("a student needs at least one terrain family")
        if type(observation_dim) is not int or observation_dim <= 0:
            raise ValueError("observation_dim must be a positive integer")
        if type(action_dim) is not int or action_dim <= 0:
            raise ValueError("action_dim must be a positive integer")
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.encoder = nn.Sequential(
            nn.Linear(self.observation_dim, 512),
            nn.SiLU(),
            nn.Linear(512, encoded_dim),
            nn.SiLU(),
        )
        # This retained candidate intentionally keeps the pre-canonical graph. The
        # Base profile's norms, fixed dt factors, and analytic backward kernel must
        # never leak into candidate checkpoints.
        self.heads = nn.ModuleDict(
            {
                family: DiffusionActor(
                    encoded_dim,
                    self.action_dim,
                    steps=8,
                    legacy=True,
                    friction_init=candidate_friction_init,
                    entropy_start=candidate_entropy_start,
                    kl_start=candidate_kl_start,
                )
                for family in self.families
            }
        )
        self.router = nn.Linear(encoded_dim, len(self.families))

    @torch.no_grad()
    def blend_from(self, current, polyak: float) -> None:
        """Copy the current candidate into this reference in historical parameter order."""
        for destination_parameter, parameter in zip(
            self.parameters(), current.parameters(), strict=True
        ):
            destination_parameter.mul_(1.0 - polyak).add_(parameter, alpha=polyak)

    def label_of(self, family: str) -> int:
        return self.families.index(family)

    def _check_labels(self, terrain_labels: torch.Tensor, batch_size: int) -> None:
        """Fail closed on a label this student has no head for.

        Same reason as TeacherRouter: an out-of-range label selects no head, so without
        this the row keeps whatever `torch.empty` returned.
        """
        if terrain_labels.shape != (batch_size,):
            raise ValueError("terrain_labels must contain one label per environment")
        if ((terrain_labels < 0) | (terrain_labels >= len(self.families))).any():
            raise ValueError(
                f"terrain label outside 0..{len(self.families) - 1} for families {list(self.families)}"
            )

    def initialize_head(self, family: str, checkpoint: str | Path) -> None:
        payload = load_checkpoint(checkpoint)
        state = payload["actor"]
        if is_pre_repair_actor_state(state):
            # A specialist trained before the 2026-08-23 trust-region repair has no
            # dual variables. Warm-starting the score networks from it is still fine --
            # the head's own `log_temperature`/`log_lagrangian` should start from the
            # student's configured values, not inherit a specialist's.
            state = merge_pre_repair_actor_state(self.heads[family], state)
        self.heads[family].load_state_dict(state)

    def checkpoint_metadata(self, routing_mode: str) -> dict[str, Any]:
        metadata = {
            "families": list(self.families),
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "routing_mode": routing_mode,
        }
        self.validate_checkpoint_metadata(metadata)
        return metadata

    def checkpoint_payload(self, routing_mode: str) -> dict[str, Any]:
        """Model-state payload on the metadata contract -- not a trainer or resume contract.

        Exactly ``format_version`` / ``student`` / ``metadata``. A consumer must
        run :meth:`validate_checkpoint_metadata` against its own student before
        ``load_state_dict``; nothing in this payload carries optimizer, scheduler,
        RNG, or counter state (none has semantics until the student trainer exists).
        """
        return {
            "format_version": STUDENT_CHECKPOINT_FORMAT_VERSION,
            "student": self.state_dict(),
            "metadata": self.checkpoint_metadata(routing_mode),
        }

    def validate_checkpoint_metadata(self, metadata: Mapping[str, Any]) -> None:
        validate_student_checkpoint_metadata(
            metadata,
            expected_families=self.families,
            expected_observation_dim=self.observation_dim,
            expected_action_dim=self.action_dim,
        )

    def route_logits(self, observation: torch.Tensor) -> torch.Tensor:
        return self.router(self.encoder(observation))

    def sample(
        self,
        observation: torch.Tensor,
        terrain_labels: torch.Tensor,
        sampler: str = "sde",
    ) -> torch.Tensor:
        self._check_labels(terrain_labels, observation.shape[0])
        encoded = self.encoder(observation)
        action = torch.empty(
            observation.shape[0], self.action_dim, device=observation.device
        )
        for label, family in enumerate(self.families):
            selected = terrain_labels == label
            if selected.any():
                action[selected] = self.heads[family].sample(
                    encoded[selected], sampler=sampler
                )
        return action

    def kd_loss(
        self,
        observation: torch.Tensor,
        terrain_labels: torch.Tensor,
        teacher_actions: torch.Tensor,
    ) -> torch.Tensor:
        self._check_labels(terrain_labels, observation.shape[0])
        encoded = self.encoder(observation)
        losses = []
        for label, family in enumerate(self.families):
            selected = terrain_labels == label
            if selected.any():
                losses.append(
                    self.heads[family].denoising_loss(
                        encoded[selected], teacher_actions[selected]
                    )
                )
        if not losses:
            raise ValueError("batch contains no recognized terrain labels")
        return torch.stack(losses).mean()

    @staticmethod
    def total_loss(
        reward_loss: torch.Tensor, distillation_loss: torch.Tensor, progress: float
    ) -> torch.Tensor:
        return reward_loss + kd_weight(progress) * distillation_loss

    @staticmethod
    def router_ready(
        logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.95
    ) -> bool:
        accuracy = (logits.argmax(dim=-1) == labels).float().mean()
        return bool(accuracy >= threshold)


__all__ = ["kd_weight", "MultiTeacherStudent"]
