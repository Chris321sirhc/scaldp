"""Scope: Retained multihead learner; composes candidate policy, rollout storage and shared checkpoint io. NOT congruent with canonical_reverse_base; not a Base control or action-matching evidence.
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
from typing import Any

import torch

from scaldp.checkpoints.io import (
    capture_rng_state,
    restore_rng_state,
)
from scaldp.policies.critic import DistributionalCritic
from scaldp.observations.normalizer import EmpiricalNormalizer
from scaldp.trainers.storage.rollout import StudentRolloutStorage
from scaldp.policies.multihead import (
    MultiTeacherStudent,
    kd_weight,
)
from scaldp.supervision.ppo import TeacherRouter

# Version of the STUDENT TRAINER payload. Distinct from
# ``STUDENT_CHECKPOINT_FORMAT_VERSION``, which versions the three-key model contract this
# payload nests unchanged under ``student_checkpoint``.
STUDENT_TRAINER_CHECKPOINT_FORMAT_VERSION = 1


def _finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"non-finite {name}")


class MultiTeacherStudentTrainer:
    """Candidate reward learning plus oracle-routed KD, over a multi-head candidate.

    The candidate shares primitives with Base TruDi but its graph and trainer remain
    legacy pre-canonical infrastructure. It is not congruent with the current
    ``canonical_reverse_base`` Base implementation, and its four routed heads do not
    make it a Base control or action-matching evidence.

    The future action-matching student uses one policy and a teacher action-distance
    reward; this trainer is retained for candidate comparison and compatibility only.
    """

    def __init__(
        self,
        config: dict[str, Any],
        num_envs: int,
        device: str | torch.device,
        teachers: TeacherRouter | None = None,
    ) -> None:
        self.config = copy.deepcopy(config)
        self.device = torch.device(device)
        contract = config["contract"]
        network = config["network"]
        training = config["training"]
        student_cfg = config.get("student") or {}
        diffusion_cfg = config["diffusion"]
        candidate_profile = (
            config.get("algorithm_profile") == "retained_multiteacher_candidate"
        )

        families = tuple(student_cfg.get("families") or MultiTeacherStudent.families)
        self.student = MultiTeacherStudent(
            observation_dim=contract["actor_observation_dim"],
            action_dim=contract["action_dim"],
            encoded_dim=int(
                student_cfg.get("encoded_dim", contract["actor_observation_dim"])
            ),
            families=families,
            candidate_friction_init=(
                float(diffusion_cfg["friction"])
                if candidate_profile
                else 0.6931471805599453
            ),
            candidate_entropy_start=(
                float(diffusion_cfg["entropy_start"]) if candidate_profile else 1.0
            ),
            candidate_kl_start=(
                float(diffusion_cfg["kl_start"]) if candidate_profile else 0.01
            ),
        ).to(self.device)
        self.families = self.student.families
        if teachers is not None and tuple(teachers.families) != self.families:
            # The tuple IS the label mapping. A disagreement here would distil terrain i
            # into head j silently, and nothing downstream could detect it.
            raise ValueError(
                f"teacher families {list(teachers.families)} do not match the student's "
                f"{list(self.families)}; the label mapping must be one tuple"
            )
        self.teachers = teachers
        self.reference_student = (
            copy.deepcopy(self.student).requires_grad_(False).eval()
        )

        self.critic = DistributionalCritic(
            contract["critic_observation_dim"],
            contract["action_dim"],
            network["critic_width"],
            network["critic_atoms"],
            tuple(network["critic_support"]),
            network["auxiliary_feature_dim"],
            legacy=True,
        ).to(self.device)
        self.actor_normalizer = EmpiricalNormalizer(
            contract["actor_observation_dim"]
        ).to(self.device)
        self.critic_normalizer = EmpiricalNormalizer(
            contract["critic_observation_dim"]
        ).to(self.device)
        self.student_optimizer = torch.optim.Adam(
            self.student.parameters(), lr=training["learning_rate"]
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=training["learning_rate"]
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
        self.storage = StudentRolloutStorage(
            training["rollout_steps"],
            num_envs,
            contract["actor_observation_dim"],
            contract["critic_observation_dim"],
            contract["action_dim"],
            self.device,
        )
        self.diffusion = diffusion_cfg
        self.num_envs = num_envs
        self.global_transitions = 0
        self.iteration = 0
        self.support_restarts = 0
        self.per_environment_generators = [
            torch.Generator(device="cpu").manual_seed(config["seed"] + index)
            for index in range(num_envs)
        ]

    # ---- collection -------------------------------------------------------------

    @torch.no_grad()
    def normalize_collection(
        self, actor_observation: torch.Tensor, critic_observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.actor_normalizer.update(actor_observation)
        self.critic_normalizer.update(critic_observation)
        return self.actor_normalizer(actor_observation), self.critic_normalizer(
            critic_observation
        )

    @torch.no_grad()
    def action_and_value(
        self,
        actor_observation: torch.Tensor,
        critic_observation: torch.Tensor,
        terrain_labels: torch.Tensor,
        sampler: str = "sde",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample from the STUDENT, not from a teacher.

        Student-visited state collection is the point: distilling on teacher-visited
        states leaves the student with no data about the states its own mistakes lead to.
        """
        action = self.reference_student.sample(
            actor_observation, terrain_labels, sampler=sampler
        )
        value = self.critic(critic_observation, action)
        _finite("actions", action)
        _finite("values", value)
        return action, value

    @torch.no_grad()
    def teacher_targets(
        self, raw_actor_observation: torch.Tensor, terrain_labels: torch.Tensor
    ) -> torch.Tensor:
        """The frozen specialists' deterministic action for each environment's own terrain.

        Takes the RAW observation: the teachers carry their own observation normalizer
        from training and must not see the student's statistics.
        """
        if self.teachers is None:
            raise RuntimeError(
                "no teacher router was supplied; distillation has no target"
            )
        return self.teachers.deterministic_targets(
            raw_actor_observation, terrain_labels
        )

    def add_transition(self, **transition: torch.Tensor) -> None:
        self.storage.add(**{key: value.detach() for key, value in transition.items()})

    # ---- update -----------------------------------------------------------------

    def _reward_loss(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-family DIME over the shared encoding; returns (loss, reverse_kl)."""
        encoded = self.student.encoder(batch.actor_observations)
        with torch.no_grad():
            reference_encoded = self.reference_student.encoder(batch.actor_observations)
        losses: list[torch.Tensor] = []
        kls: list[torch.Tensor] = []
        for label, family in enumerate(self.families):
            selected = batch.terrain_labels == label
            if not bool(selected.any()):
                continue
            loss, metrics = self.student.heads[family].trajectory_dime_loss(
                encoded[selected],
                batch.critic_observations[selected],
                self.critic,
                self.reference_student.heads[family],
                self.diffusion["kl_bound"],
                reference_observation=reference_encoded[selected],
            )
            losses.append(loss)
            kls.append(metrics["reverse_kl"].detach())
        if not losses:
            raise ValueError("minibatch contains no recognized terrain labels")
        return torch.stack(losses).mean(), torch.stack(kls).mean()

    def _distillation_loss(self, batch: Any) -> torch.Tensor | None:
        """KD over the environments whose oracle label the simulator vouches for."""
        valid = batch.label_valid
        if not bool(valid.any()):
            # Every environment in this minibatch was off the grid. Skipping the KD leg
            # is right; raising would end a multi-hour run over a transient.
            return None
        return self.student.kd_loss(
            batch.actor_observations[valid],
            batch.terrain_labels[valid],
            batch.teacher_actions[valid],
        )

    def update(self, progress: float) -> dict[str, float]:
        training = self.config["training"]
        self.storage.compute_returns(training["gamma"], training["gae_lambda"])
        boundary_fraction = self.critic.boundary_fraction(self.storage.returns)
        metrics: dict[str, float] = {"critic_boundary_fraction": boundary_fraction}
        totals = {
            "student_loss": 0.0,
            "reward_loss": 0.0,
            "kd_loss": 0.0,
            "critic_loss": 0.0,
            "auxiliary_loss": 0.0,
            "reverse_kl": 0.0,
        }
        kd_batches = 0
        updates = 0
        actor_state = copy.deepcopy(self.actor_normalizer.state_dict())
        critic_state = copy.deepcopy(self.critic_normalizer.state_dict())
        with self.actor_normalizer.frozen(), self.critic_normalizer.frozen():
            for batch in self.storage.batches(
                training["minibatches"], training["epochs"]
            ):
                with torch.no_grad():
                    next_action = self.reference_student.sample(
                        batch.next_actor_observations,
                        batch.terrain_labels,
                        sampler="sde",
                    )
                critic_loss = self.critic.loss(
                    batch.critic_observations, batch.actions, batch.returns
                )
                auxiliary_loss = self.critic.auxiliary_loss(
                    batch.critic_observations,
                    batch.actions,
                    batch.next_critic_observations,
                    next_action,
                )
                combined_critic = (
                    critic_loss
                    + float(self.config.get("aux_loss_mult", 0.1)) * auxiliary_loss
                )
                _finite("critic loss", combined_critic)
                self.critic_optimizer.zero_grad(set_to_none=True)
                combined_critic.backward()
                critic_grad = torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), training["max_grad_norm"]
                )
                _finite("critic gradients", critic_grad)
                self.critic_optimizer.step()

                for parameter in self.critic.parameters():
                    parameter.requires_grad_(False)
                reward_loss, reverse_kl = self._reward_loss(batch)
                distillation = self._distillation_loss(batch)
                if distillation is None:
                    student_loss = reward_loss
                else:
                    student_loss = MultiTeacherStudent.total_loss(
                        reward_loss, distillation, progress
                    )
                    kd_batches += 1
                _finite("student loss", student_loss)
                self.student_optimizer.zero_grad(set_to_none=True)
                student_loss.backward()
                student_grad = torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(), training["max_grad_norm"]
                )
                _finite("student gradients", student_grad)
                self.student_optimizer.step()
                for parameter in self.critic.parameters():
                    parameter.requires_grad_(True)

                totals["student_loss"] += float(student_loss.detach())
                totals["reward_loss"] += float(reward_loss.detach())
                totals["kd_loss"] += (
                    0.0 if distillation is None else float(distillation.detach())
                )
                totals["critic_loss"] += float(critic_loss.detach())
                totals["auxiliary_loss"] += float(auxiliary_loss.detach())
                totals["reverse_kl"] += float(reverse_kl)
                updates += 1
        if actor_state.keys() != self.actor_normalizer.state_dict().keys() or any(
            not torch.equal(value, self.actor_normalizer.state_dict()[key])
            for key, value in actor_state.items()
        ):
            raise RuntimeError("actor normalizer changed during update")
        if any(
            not torch.equal(value, self.critic_normalizer.state_dict()[key])
            for key, value in critic_state.items()
        ):
            raise RuntimeError("critic normalizer changed during update")
        polyak = float(training["polyak"])
        self.reference_student.blend_from(self.student, polyak)
        self.global_transitions += self.storage.rollout_steps * self.storage.num_envs
        self.iteration += 1
        self.storage.clear()
        divisor = max(updates, 1)
        metrics.update({name: value / divisor for name, value in totals.items()})
        # Reported rather than assumed: kd_weight is the anneal's current value and
        # kd_minibatch_fraction says how often the KD leg had any valid label at all.
        metrics["kd_weight"] = kd_weight(progress)
        metrics["kd_minibatch_fraction"] = kd_batches / divisor
        return metrics

    # ---- checkpoint --------------------------------------------------------------

    def checkpoint_payload(
        self, routing_mode: str = "oracle", metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Trainer state, with the ratified three-key student contract nested unchanged.

        ``student_checkpoint`` is exactly what ``MultiTeacherStudent.checkpoint_payload``
        returns, so an evaluator reads one already-tested contract and never has to know
        this payload's shape.
        """
        return {
            "format_version": STUDENT_TRAINER_CHECKPOINT_FORMAT_VERSION,
            "student_checkpoint": self.student.checkpoint_payload(routing_mode),
            "reference_student": self.reference_student.state_dict(),
            "critic": self.critic.state_dict(),
            "auxiliary_predictor": self.critic.auxiliary_predictor.state_dict(),
            "actor_normalizer": self.actor_normalizer.state_dict(),
            "critic_normalizer": self.critic_normalizer.state_dict(),
            "student_optimizer": self.student_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "storage": self.storage.state_dict(),
            "global_transitions": self.global_transitions,
            "iteration": self.iteration,
            "support_restarts": self.support_restarts,
            "rng": capture_rng_state(self.per_environment_generators),
            "resolved_config": copy.deepcopy(self.config),
            "metadata": copy.deepcopy(metadata or {}),
        }

    def load_checkpoint_payload(
        self,
        payload: dict[str, Any],
        restore_rng: bool = True,
        load_training_state: bool = True,
    ) -> None:
        student_payload = payload["student_checkpoint"]
        # Validated against THIS student before a single tensor is loaded: a family or
        # dimension mismatch is caught deterministically by the contract, not by a
        # load_state_dict traceback.
        self.student.validate_checkpoint_metadata(student_payload["metadata"])
        self.student.load_state_dict(student_payload["student"])
        self.reference_student.load_state_dict(payload["reference_student"])
        self.critic.load_state_dict(payload["critic"])
        self.critic.auxiliary_predictor.load_state_dict(payload["auxiliary_predictor"])
        self.actor_normalizer.load_state_dict(payload["actor_normalizer"])
        self.critic_normalizer.load_state_dict(payload["critic_normalizer"])
        if load_training_state:
            self.student_optimizer.load_state_dict(payload["student_optimizer"])
            self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
            self.scaler.load_state_dict(payload["scaler"])
            self.storage.load_state_dict(payload["storage"])
        self.global_transitions = int(payload["global_transitions"])
        self.iteration = int(payload["iteration"])
        self.support_restarts = int(payload.get("support_restarts", 0))
        if restore_rng and load_training_state:
            restore_rng_state(payload["rng"], self.per_environment_generators)


__all__ = [
    "_finite",
    "MultiTeacherStudentTrainer",
    "STUDENT_TRAINER_CHECKPOINT_FORMAT_VERSION",
]
