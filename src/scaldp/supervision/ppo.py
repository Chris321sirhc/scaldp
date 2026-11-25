"""Scope: Frozen flat PPO checkpoint loading and oracle teacher routing.
Inherits: manifests verifies artifacts; tasks supplies contracts; each teacher retains its own frozen normalizer.
Non-goals: No trainer orchestration, environment/reward identity definitions or logging lifecycle.
Shapes: Raw observations (B,O) to raw PPO means (B,A).
Dtype/device: Tensor math retains input dtype/device; loaders honor their requested device.
RNG: Teacher construction retains existing global initialization draws; deterministic queries draw nothing.
Gradients: Teacher targets and validity gates stay stopped; score/student loss remains differentiable.
State identity: File relocation adds no registered modules, buffers or parameter nesting.
Configuration: Existing validated options and refusal behavior remain; no RS-F1 support.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from scaldp.supervision.manifests import (
    CANONICAL_FAMILIES,
    load_teacher_records,
    ordered_families,
    student_family_records,
    verify_record,
)
from scaldp.tasks import teacher_contract_for_task


def load_ppo_teacher(
    path: str | Path,
    device: str = "cpu",
    *,
    expected_contract: tuple[int, int] | None = None,
    normalizer_epsilon: float = 1e-8,
) -> FrozenPpoTeacher:
    """Load a frozen PPO actor and gate its contract.

    `expected_contract` is the ``(observation_dim, action_dim)`` pair the
    checkpoint must declare through its own weight shapes. An explicit pair
    wins, as it always did. With nothing named, the gate keeps today's G1
    default -- the robot registry's ``g1`` pair 285->29 (H-E27 Phase C made the
    literal a lookup; the value is unchanged). A caller that knows the task id
    resolves its robot's pair instead: `trudi.tasks.teacher_contract_for_task`.
    """
    if expected_contract is None:
        from scaldp.tasks import get_robot_spec

        contract = get_robot_spec("g1").teacher_contract
        if (
            contract is None
        ):  # pragma: no cover - g1's row carries the pair, pinned by test
            raise ValueError("robot 'g1' declares no teacher contract")
        expected_contract = contract
    from scaldp.inference.adapters.ppo import load_ppo_actor

    return load_ppo_actor(
        path,
        device,
        expected_contract=expected_contract,
        normalizer_epsilon=normalizer_epsilon,
    )


class TeacherRouter(nn.Module):
    """Oracle routing over the frozen PPO specialists, one per terrain family.

    The family set is data-driven (I4): it comes from whichever teachers were loaded,
    ordered by :func:`trudi.supervision.manifests.ordered_families` so the integer labels stay
    locked. The class attribute is the default only -- an instance carries its own
    ``self.families``, and that tuple IS the label mapping.

    This is the ORACLE surface: ``deterministic_targets`` is handed ``terrain_labels``
    rather than inferring them, and under T21 (D10 answered: oracle routing) that is the
    path. The learned router on ``MultiTeacherStudent`` consumes the same label order and
    is retained as an unused diagnostic. The act-time signature the choice used to bite --
    the evaluator's ``LoadedPolicy.act(observation)`` carried no family context -- was
    closed by D28 (2026-08-22): a routed arm declares ``act_with_context`` and
    ``routed_families`` (``trudi/policy_adapters.py``), and ``terrain_labels`` there is
    this same tensor in that same order.
    """

    families = CANONICAL_FAMILIES

    def __init__(
        self,
        teachers: dict[str, FrozenPpoTeacher],
        families: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        resolved = ordered_families(families if families is not None else teachers)
        if set(teachers) != set(resolved):
            raise ValueError(
                f"teachers {sorted(teachers)} do not match the family set {list(resolved)}"
            )
        action_dims = {teacher.action_dim for teacher in teachers.values()}
        if len(action_dims) != 1:
            raise ValueError(
                f"routed teachers disagree on action_dim: {sorted(action_dims)}"
            )
        self.families = resolved
        self.action_dim = action_dims.pop()
        self.teachers = nn.ModuleDict(teachers)

    def label_of(self, family: str) -> int:
        return self.families.index(family)

    @torch.no_grad()
    def deterministic_targets(
        self, observation: torch.Tensor, terrain_labels: torch.Tensor
    ) -> torch.Tensor:
        if terrain_labels.shape != (observation.shape[0],):
            raise ValueError("terrain_labels must contain one label per environment")
        # Checked BEFORE the fill: an out-of-range label selects no family, so it would
        # otherwise leave that row at whatever `torch.empty` returned.
        if ((terrain_labels < 0) | (terrain_labels >= len(self.families))).any():
            raise ValueError(
                f"terrain label outside 0..{len(self.families) - 1} for families {list(self.families)}"
            )
        targets = torch.empty(
            observation.shape[0], self.action_dim, device=observation.device
        )
        for label, family in enumerate(self.families):
            selected = terrain_labels == label
            if selected.any():
                targets[selected] = self.teachers[family](observation[selected])
        return targets


def load_teacher_manifest(
    manifest_path: str | Path,
    repo_root: str | Path,
    device: str = "cpu",
    *,
    allow_retired: bool = False,
    families: Sequence[str] | None = None,
) -> TeacherRouter:
    """Load the routed teachers from either manifest schema.

    Schema differences are normalized in `trudi.supervision.manifests`; the retired
    `configs/trudi/artifacts.json` is refused there unless `allow_retired` is set. The
    family set is whatever the manifest declares, in locked label order, so adding a
    specialist there is the only edit a fifth family needs.
    """
    # Keyed by the terrain family each teacher trained on, not the manifest's own
    # key, so a Go2 row keyed `go2_stairs_g1cmd` answers to `stairs`.
    records = student_family_records(
        load_teacher_records(
            manifest_path,
            allow_retired=allow_retired,
            require_all_families=families is None,
        )
    )
    if families is not None:
        requested = ordered_families(families)
        missing = tuple(family for family in requested if family not in records)
        if missing:
            raise ValueError(
                f"requested teacher families missing from manifest: {list(missing)}"
            )
        records = {family: records[family] for family in requested}
    resolved_families = ordered_families(records)
    teachers: dict[str, FrozenPpoTeacher] = {}
    for family in resolved_families:
        record = records[family]
        path = verify_record(record, repo_root)
        # The teacher gate gains the robot (H-E27 Phase C): each record's own
        # task id resolves its robot's (obs, action) pair, so a second robot's
        # manifest gates against its contract instead of G1's.
        teachers[family] = load_ppo_teacher(
            path,
            device=device,
            expected_contract=teacher_contract_for_task(record.task_id),
            normalizer_epsilon=record.normalizer_epsilon,
        )
    return TeacherRouter(teachers, resolved_families)


__all__ = [
    "Path",
    "Any",
    "Sequence",
    "nn",
    "CANONICAL_FAMILIES",
    "load_teacher_records",
    "ordered_families",
    "student_family_records",
    "verify_record",
    "teacher_contract_for_task",
    "_ObservationNormalizer",
    "FrozenPpoTeacher",
    "_actor_state",
    "load_ppo_teacher",
    "TeacherRouter",
    "load_teacher_manifest",
]

from scaldp.inference.adapters.ppo import (
    _ObservationNormalizer,
    FrozenPpoTeacher,
    _actor_state,
)
