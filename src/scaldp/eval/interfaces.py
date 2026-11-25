"""EF1 contracts. Facts are JSON values; tensors/configs live only in opaque handles."""

from __future__ import annotations
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from scaldp.inference.contracts import (
    FrozenFacts,
    freeze,
    FactRecord,
    FileRef,
    PolicyDescription,
)

Facts = Mapping[str, Any]


@dataclass(frozen=True)
class RuntimePins(FactRecord):
    parent_commit: str
    env_commit: str
    image_digest: str


@dataclass(frozen=True)
class RuntimeOptions(FactRecord):
    device: str = "cpu"  # execution placement, never inferred from training config


@dataclass(frozen=True)
class TrialBatch(FactRecord):
    batch_index: int
    start_trial_id: int
    num_envs: int
    env_seed: int
    actor_seed: int


@dataclass(frozen=True)
class Condition(FactRecord):
    id: str
    robot: str
    factory_profile: str
    observation_profiles: Facts
    protocol: str
    rows: tuple[int, ...]
    episodes: int
    batch_envs: int
    control_hz: int
    horizon_steps: int
    scoring_reward: str
    seeds: Facts
    row_weights: tuple[float, ...]
    metrics: tuple[str, ...]
    terrain: Facts | None = (
        None  # EF6a mixed/subset recipe; None for native/plain protocols
    )


@dataclass(frozen=True)
class Suite(FactRecord):
    id: str
    conditions: Mapping[str, Condition]
    comparison_rules: Facts
    source: FileRef


@dataclass(frozen=True)
class PolicyRef(FactRecord):
    id: str
    loader: str
    observation_profile: str
    checkpoint: FileRef
    sampling: str
    provenance: Facts


@dataclass(frozen=True)
class Spec(FactRecord):
    id: str
    suite: FileRef
    policies: Mapping[str, PolicyRef]
    selections: tuple[Facts, ...]
    comparisons: tuple[Facts, ...]
    runtime: RuntimePins
    source: FileRef


@dataclass(frozen=True)
class EvalCell(FactRecord):
    id: str
    spec_id: str
    suite_id: str
    policy: PolicyRef
    condition: Condition
    row: int | None
    episodes: int
    weight: float


@dataclass(frozen=True)
class ObservationBatch(FactRecord):
    groups: Mapping[str, Any]  # opaque tensors; never written into manifests
    env_ids: tuple[int, ...]


@dataclass(frozen=True)
class ActorContext(FactRecord):
    cell_id: str
    active_env_ids: tuple[int, ...]
    actor_seed: int
    capabilities: Mapping[str, Any]  # opaque runtime inputs (e.g. oracle labels)


@dataclass(frozen=True)
class StepSnapshot(FactRecord):
    values: Mapping[str, Any]  # cloned opaque vectors, AFTER physics / BEFORE reset
    phase: str = "post_physics_pre_reset"


@dataclass(frozen=True)
class StepResult(FactRecord):
    observations: ObservationBatch  # AFTER auto-reset
    rewards: Sequence[float]
    terminated: Sequence[bool]
    truncated: Sequence[bool]
    reset_env_ids: tuple[int, ...]
    snapshot: StepSnapshot


@dataclass(frozen=True)
class EpisodeRecord(FactRecord):
    cell_id: str
    trial_id: int
    batch_index: int
    env_id: int
    env_seed: int
    actor_seed: int
    task_return: float
    steps: int
    terminated: bool
    truncated: bool
    horizon_censored: bool
    terminal: Facts  # JSON scalars; no frames
    metrics: Facts  # supplied by EF3 sink; empty for no metrics


@dataclass(frozen=True)
class RunOutcome(FactRecord):
    cell_id: str
    state: str  # complete | failed
    requested: int
    records: tuple[EpisodeRecord, ...]
    batches: tuple[TrialBatch, ...]
    error: str | None


class Runtime(Protocol):
    num_envs: int

    def reset(self, seed: int) -> ObservationBatch: ...
    def step(self, actions: Any) -> StepResult: ...
    def snapshot(
        self,
    ) -> StepSnapshot: ...  # initial physical state, before first action
    def actor_inputs(
        self, required_capabilities: tuple[str, ...]
    ) -> Mapping[str, Any]: ...
    def close(self) -> None: ...


class Actor(Protocol):
    def reset(self, env_ids: tuple[int, ...]) -> None: ...
    def act(
        self, observation_batch: ObservationBatch, context: ActorContext
    ) -> Any: ...
    def close(self) -> None: ...


class MetricSink(Protocol):
    def begin(
        self, cell: EvalCell, batch_index: int, initial: StepSnapshot
    ) -> None: ...
    def observe(
        self, snapshot: StepSnapshot, active_env_ids: tuple[int, ...], step_dt: float
    ) -> None: ...
    def finish(self, env_id: int, record: EpisodeRecord) -> Facts: ...
    def episode(self, record: EpisodeRecord) -> None: ...
    def outcome(self, outcome: RunOutcome) -> None: ...


class RuntimeFactory(Protocol):
    def __call__(self, num_envs: int, seed: int) -> Runtime: ...


@dataclass(frozen=True)
class ResolvedTrial(FactRecord):
    cell: EvalCell
    policy: PolicyDescription
    pins: RuntimePins
    world: Facts
    observation: Facts
    action: Facts
    capabilities: tuple[str, ...]
    provenance: Facts
    runtime_options: RuntimeOptions
    batches: tuple[TrialBatch, ...]
    runtime_factory: RuntimeFactory  # opaque; builds fresh env for each trial batch


def plan_batches(cell: EvalCell) -> tuple[TrialBatch, ...]:
    """V1: (declared role seed + batch_index) mod 2**32; one env RNG.

    Partition and env IDs are part of reproducibility. Actor gets its own role
    seed through ActorContext on every act; initialize it once per batch.
    """
    c = cell.condition
    return tuple(
        TrialBatch(
            i,
            offset,
            min(c.batch_envs, cell.episodes - offset),
            (c.seeds["terrain"] + i) % 2**32,
            (c.seeds["actor"] + i) % 2**32,
        )
        for i, offset in enumerate(range(0, cell.episodes, c.batch_envs))
    )
