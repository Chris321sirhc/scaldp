"""Scope: Rollout columns, batching and returns; variants inherit RolloutStorage and compose transport.
Non-goals: No environment identity, policy math or checkpoint format changes.
Shapes: Rollout (T,N,O), actions (T,N,A), scalar returns (T,N).
Dtype/device: Preserve incoming tensor dtype/device; modules follow .to().
RNG: Preserve allocation and sampling order; use supplied or existing generators.
Gradients: Engine supplies detached collection columns; storage copies them without changing historical copy semantics.
State identity: Existing tensor keys, column order and optimizer membership are unchanged.
Configuration: Existing validated profile, rollout and diagnostics settings only.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import torch


def allocate_guided_columns(storage, action_dim, device, *, routed=False):
    """Allocate teacher columns after base/transport columns in historical order."""
    storage.teacher_actions = torch.empty(
        storage.rollout_steps, storage.num_envs, action_dim, device=device
    )
    storage.teacher_valid = torch.empty(
        (storage.rollout_steps, storage.num_envs), dtype=torch.bool, device=device
    )
    if routed:
        storage.teacher_labels = torch.empty(
            (storage.rollout_steps, storage.num_envs), dtype=torch.long, device=device
        )


@dataclass
class RolloutBatch:
    actor_observations: torch.Tensor
    critic_observations: torch.Tensor
    next_actor_observations: torch.Tensor
    next_critic_observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    values: torch.Tensor
    bootstrap_values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    episode_lengths: torch.Tensor
    next_features: torch.Tensor | None = field(default=None, kw_only=True)
    loss_mask: torch.Tensor | None = field(default=None, kw_only=True)


class RolloutStorage:
    """On-policy storage whose observations and bootstraps are frozen at collection time.

    The field set is driven by ``batch_class`` rather than hard-coded, so a subclass adds
    per-transition columns by declaring a batch dataclass. :class:`StudentRolloutStorage`
    is the one subclass; the C-TruDi path is unchanged by the indirection.
    """

    # Transport composes camera validation/splitting/packing; storage owns
    # return computation and minibatch ordering for every column variant.
    window_transport = None
    transport = None  # Optional composed column transport; no method overrides needed.

    batch_class: type = RolloutBatch
    # returns/advantages are computed by compute_returns, never supplied to add().
    DERIVED_FIELDS = ("returns", "advantages", "next_features", "loss_mask")

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        device: torch.device | str,
        feature_dim: int | None = None,
    ) -> None:
        if self.transport is not None:
            self.transport.validate_actor_dim(actor_dim)
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.cursor = 0
        self.next_features: torch.Tensor | None = None
        self.loss_mask: torch.Tensor | None = None
        if feature_dim is not None:
            self.next_features = torch.empty(
                rollout_steps, num_envs, feature_dim, device=device
            )
        self.actor_observations = torch.empty(
            rollout_steps, num_envs, actor_dim, device=device
        )
        self.critic_observations = torch.empty(
            rollout_steps, num_envs, critic_dim, device=device
        )
        self.next_actor_observations = torch.empty_like(self.actor_observations)
        self.next_critic_observations = torch.empty_like(self.critic_observations)
        self.actions = torch.empty(rollout_steps, num_envs, action_dim, device=device)
        scalar_shape = (rollout_steps, num_envs)
        self.rewards = torch.empty(scalar_shape, device=device)
        self.terminated = torch.empty(scalar_shape, dtype=torch.bool, device=device)
        self.truncated = torch.empty(scalar_shape, dtype=torch.bool, device=device)
        self.values = torch.empty(scalar_shape, device=device)
        self.bootstrap_values = torch.empty(scalar_shape, device=device)
        self.returns = torch.empty(scalar_shape, device=device)
        self.advantages = torch.empty(scalar_shape, device=device)
        self.episode_lengths = torch.empty(
            scalar_shape, dtype=torch.long, device=device
        )
        if self.transport is not None:
            self.transport.allocate(self)

    @property
    def full(self) -> bool:
        return self.cursor == self.rollout_steps

    def expected_transition_fields(self) -> set[str]:
        expected = {
            field.name
            for field in fields(self.batch_class)
            if field.name not in self.DERIVED_FIELDS
        }

        if self.window_transport is not None:
            return self.window_transport.expected_fields(expected)
        return (
            self.transport.expected_fields(expected)
            if self.transport is not None
            else expected
        )

    def add(self, **transition: torch.Tensor) -> None:
        if self.window_transport is not None:
            self.window_transport.add(self, **transition)
            return
        if self.transport is not None:
            self.transport.add(self, transition)
            return
        if self.full:
            raise RuntimeError("rollout storage is full")
        expected = self.expected_transition_fields()
        if set(transition) != expected:
            raise ValueError(
                f"transition keys differ: expected {sorted(expected)}, got {sorted(transition)}"
            )
        for key, value in transition.items():
            getattr(self, key)[self.cursor].copy_(value)
        self.cursor += 1

    def compute_returns(self, gamma: float, gae_lambda: float) -> None:
        if not self.full:
            raise RuntimeError("cannot compute returns for a partial rollout")
        gae = torch.zeros(self.num_envs, device=self.device)
        for step in reversed(range(self.rollout_steps)):
            bootstrap_mask = (~self.terminated[step]).float()
            trace_mask = (~(self.terminated[step] | self.truncated[step])).float()
            delta = (
                self.rewards[step]
                + gamma * self.bootstrap_values[step] * bootstrap_mask
                - self.values[step]
            )
            gae = delta + gamma * gae_lambda * trace_mask * gae
            self.advantages[step] = gae
            self.returns[step] = gae + self.values[step]
        if not torch.isfinite(self.returns).all():
            raise FloatingPointError("non-finite critic targets")

    def compute_soft_returns(
        self,
        shaped_rewards: torch.Tensor,
        next_q_values: torch.Tensor,
        gamma: float,
        td_lambda: float,
    ) -> None:
        """Compute the archive reverse soft TD(lambda) target directly.

        ``shaped_rewards`` already contains ``r - gamma * alpha * log_pi_hat``.
        A real termination has no bootstrap, while truncations and the final
        rollout boundary use the direct next-state Q. Ordinary transitions use
        the TD(lambda) mixture of the next Q and the following soft return.
        """
        if not self.full:
            raise RuntimeError("cannot compute returns for a partial rollout")
        if (
            shaped_rewards.shape != self.rewards.shape
            or next_q_values.shape != self.rewards.shape
        ):
            raise ValueError("soft return inputs must have rollout shape")
        following = torch.zeros(
            self.num_envs, device=self.device, dtype=self.rewards.dtype
        )
        # The archive marks the final row as a truncation before recursion. This
        # boundary rule has priority over both terminal and ordinary trace masks.
        boundary_truncated = self.truncated.clone()
        boundary_truncated[-1] = True
        for step in reversed(range(self.rollout_steps)):
            terminated = self.terminated[step]
            direct = boundary_truncated[step]
            mixed = td_lambda * following + (1.0 - td_lambda) * next_q_values[step]
            continuation = torch.where(direct, next_q_values[step], mixed)
            continuation = torch.where(
                terminated & ~direct, torch.zeros_like(continuation), continuation
            )
            self.returns[step] = shaped_rewards[step] + gamma * continuation
            following = self.returns[step]
        self.advantages.copy_(self.returns - self.values)
        if not torch.isfinite(self.returns).all():
            raise FloatingPointError("non-finite soft critic targets")

    def batches(
        self,
        minibatches: int,
        epochs: int,
        generator: torch.Generator | None = None,
        loss_mask: torch.Tensor | None = None,
    ):
        if self.window_transport is not None:
            yield from self.window_transport.batches(
                self, minibatches, epochs, generator=generator, loss_mask=loss_mask
            )
            return
        if not self.full:
            raise RuntimeError("rollout is incomplete")
        total = self.rollout_steps * self.num_envs
        if minibatches > total or total % minibatches:
            raise ValueError(
                f"{total} samples cannot be split into {minibatches} equal minibatches"
            )
        flattened = {
            field.name: getattr(self, field.name).flatten(0, 1)
            for field in fields(self.batch_class)
            if getattr(self, field.name) is not None
        }
        flat_loss_mask = loss_mask.flatten(0, 1) if loss_mask is not None else None
        size = total // minibatches
        for _ in range(epochs):
            indices = torch.randperm(total, device=self.device, generator=generator)
            for start in range(0, total, size):
                chosen = indices[start : start + size]
                batch = self.batch_class(
                    **{name: value[chosen] for name, value in flattened.items()}
                )
                if flat_loss_mask is not None:
                    batch.loss_mask = flat_loss_mask[chosen]
                if self.transport is not None:
                    batch = self.transport.pack_batch(batch)
                yield batch

    def clear(self) -> None:
        self.cursor = 0

    def state_dict(self) -> dict:
        state = {"cursor": self.cursor}
        for field in fields(self.batch_class):
            value = getattr(self, field.name)
            if value is not None:
                state[field.name] = value.clone()
        if self.window_transport is not None:
            state.update(self.window_transport.state_fields(self))
        return state

    def checkpoint_state_dict(self) -> dict[str, int]:
        """Return the compact checkpoint representation for an empty rollout.

        Rollout rows are transient training data, not resumable state. A checkpoint
        taken mid-rollout would lose those rows, so fail rather than serialize a
        cursor-only representation that cannot resume faithfully. ``state_dict``
        remains the full-copy API for non-checkpoint callers.
        """
        if self.cursor != 0:
            raise RuntimeError(
                "cannot save slim rollout checkpoint with non-empty storage "
                f"(cursor={self.cursor}); clear storage before checkpointing"
            )
        return {"cursor": 0}

    def load_checkpoint_state_dict(self, state: dict) -> None:
        """Load a slim or legacy full rollout checkpoint without restoring rows.

        Legacy checkpoints may contain every allocated rollout tensor even though
        storage is empty at checkpoint time. Those row tensors are deliberately
        ignored: copying them would spend time and memory on transient data.
        """
        if "cursor" not in state:
            raise ValueError("rollout checkpoint is missing cursor")
        cursor = int(state["cursor"])
        if cursor != 0:
            raise ValueError(
                "cannot load rollout checkpoint with non-empty storage "
                f"(cursor={cursor}); only cursor=0 checkpoints are supported"
            )
        self.cursor = 0

    def load_state_dict(self, state: dict) -> None:
        self.cursor = int(state["cursor"])
        for field in fields(self.batch_class):
            value = getattr(self, field.name)
            if value is not None and field.name in state:
                value.copy_(state[field.name])
        if self.window_transport is not None:
            self.window_transport.restore_fields(self, state)


@dataclass
class StudentRolloutBatch(RolloutBatch):
    """The C-TruDi transition plus the three columns oracle distillation needs."""

    terrain_labels: torch.Tensor  # (N,) long -- OracleLabelBatch.labels
    label_valid: torch.Tensor  # (N,) bool -- OracleLabelBatch.valid
    teacher_actions: torch.Tensor  # (N, action_dim) -- frozen-teacher target


class StudentRolloutStorage(RolloutStorage):
    """Rollout storage for the unified student under oracle routing.

    ``teacher_actions`` is stored rather than recomputed during the update because the
    frozen teachers consume the RAW 285-D observation through their own normalizer while
    the student consumes its own normalized one. Computing the target once at collection
    avoids carrying a second copy of every observation and avoids four MLP passes per
    epoch; the teachers are frozen, so the target is a function of the state alone.
    """

    batch_class = StudentRolloutBatch

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        device: torch.device | str,
    ) -> None:
        super().__init__(
            rollout_steps, num_envs, actor_dim, critic_dim, action_dim, device
        )
        scalar_shape = (rollout_steps, num_envs)
        self.terrain_labels = torch.empty(scalar_shape, dtype=torch.long, device=device)
        self.label_valid = torch.empty(scalar_shape, dtype=torch.bool, device=device)
        self.teacher_actions = torch.empty(
            rollout_steps, num_envs, action_dim, device=device
        )


@dataclass
class DiagnosticRolloutBatch(RolloutBatch):
    """The C-TruDi transition plus the two reward components the diagnostic value
    heads fit (S-T-TERM-LOGGING step 4). Only carried when the heads are enabled."""

    reward_task: torch.Tensor  # (N,) -- task reward component r_task
    reward_penalty: torch.Tensor  # (N,) -- teacher-penalty component -lambda*dt*d


class DiagnosticRolloutStorage(RolloutStorage):
    """Rollout storage variant that carries the reward component columns.

    Used only when ``training.diagnostic_value_heads`` is on; a run without the heads
    uses the plain :class:`RolloutStorage` and its checkpoints stay byte-identical.
    The component columns ride the ordinary ``state_dict`` round trip.
    """

    batch_class = DiagnosticRolloutBatch

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        device: torch.device | str,
        feature_dim: int | None = None,
    ) -> None:
        super().__init__(
            rollout_steps,
            num_envs,
            actor_dim,
            critic_dim,
            action_dim,
            device,
            feature_dim=feature_dim,
        )
        scalar_shape = (rollout_steps, num_envs)
        self.reward_task = torch.empty(scalar_shape, device=device)
        self.reward_penalty = torch.empty(scalar_shape, device=device)


@dataclass
class GuidedKdRolloutBatch(RolloutBatch):
    """The Base transition plus the Candidate-A teacher target (H-E21).

    Carried only when ``guided_distillation.lambda > 0``. The teacher is frozen and
    deterministic, so its mean action is a function of the state and is recorded once
    at collection, after gate G, like `StudentRolloutBatch.teacher_actions`.
    """

    teacher_actions: torch.Tensor  # (N, action_dim) -- gated teacher mean, policy units
    teacher_valid: torch.Tensor  # (N,) bool -- the validity indicator v of I1


class GuidedKdRolloutStorage(RolloutStorage):
    """Rollout storage for a Candidate-A run with KD on.

    A zero-KD run keeps the plain :class:`RolloutStorage`, so its storage state and
    checkpoints stay byte-identical to Base TruDi. The columns do not change the
    minibatch permutation: `batches` draws one ``randperm`` per epoch regardless of
    the field set.
    """

    batch_class = GuidedKdRolloutBatch

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        device: torch.device | str,
        feature_dim: int | None = None,
    ) -> None:
        super().__init__(
            rollout_steps,
            num_envs,
            actor_dim,
            critic_dim,
            action_dim,
            device,
            feature_dim=feature_dim,
        )
        allocate_guided_columns(self, action_dim, device, routed=False)


@dataclass
class RoutedGuidedKdRolloutBatch(RolloutBatch):
    """A Candidate-A transition whose target came from one of several experts (H-E41)."""

    teacher_actions: torch.Tensor
    teacher_valid: torch.Tensor
    teacher_labels: (
        torch.Tensor
    )  # (N,) long -- the oracle family label that chose the expert


class RoutedGuidedKdRolloutStorage(RolloutStorage):
    """Candidate-A storage for a routed run: the teacher columns plus each row's label.

    The label selects the row's sigma_E in the KD term and splits its telemetry. A
    single-expert run keeps `GuidedKdRolloutStorage`, field for field.
    """

    batch_class = RoutedGuidedKdRolloutBatch

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        device: torch.device | str,
        feature_dim: int | None = None,
    ) -> None:
        super().__init__(
            rollout_steps,
            num_envs,
            actor_dim,
            critic_dim,
            action_dim,
            device,
            feature_dim=feature_dim,
        )
        allocate_guided_columns(self, action_dim, device, routed=True)


__all__ = [
    "allocate_guided_columns",
    "RolloutBatch",
    "RolloutStorage",
    "StudentRolloutBatch",
    "StudentRolloutStorage",
    "DiagnosticRolloutBatch",
    "DiagnosticRolloutStorage",
    "GuidedKdRolloutBatch",
    "GuidedKdRolloutStorage",
    "RoutedGuidedKdRolloutBatch",
    "RoutedGuidedKdRolloutStorage",
]
