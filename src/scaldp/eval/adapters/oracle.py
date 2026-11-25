"""Declared oracle-routed PPO ensemble; runtime labels carry their family names."""

from __future__ import annotations
import json
from pathlib import Path
import torch

from scaldp.eval.interfaces import FileRef, PolicyRef
from scaldp.eval.resolve import verify_facts
from .common import description, verify_file, read_source


def construct(ref, _payload, device):
    """The checkpoint ref pins an eval-oracle/v1 ensemble declaration.

    Each expert is an ordinary pinned PPO reference. This additive declaration
    wraps existing teacher routing; it is not a learned MoE checkpoint format.
    """
    from scaldp.inference.adapters.flat import construct as flat_construct
    from scaldp.checkpoints.source import read_payload
    from scaldp.supervision.ppo import TeacherRouter

    if ref.sampling != "deterministic_mean":
        raise ValueError("oracle PPO requires deterministic_mean")
    read_source(ref)
    pinned = verify_file(ref.checkpoint)
    bundle = json.loads(pinned.path.read_text())
    if (
        set(bundle) != {"schema", "experts", "action_mode"}
        or bundle["schema"] != "eval-oracle/v1"
    ):
        raise ValueError("oracle requires an eval-oracle/v1 declaration")
    if bundle["action_mode"] != "unclipped":
        raise ValueError("oracle v1 requires raw unclipped PPO means")
    experts = bundle["experts"]
    if not isinstance(experts, list) or not experts:
        raise ValueError("oracle requires named experts")
    teachers, descriptions = {}, []
    for entry in experts:
        if set(entry) != {
            "family",
            "checkpoint",
            "source",
            "training_task_id",
            "training_seed",
            "transitions",
        }:
            raise ValueError("oracle expert fields mismatch")
        family = entry["family"]
        if not isinstance(family, str) or not family or family in teachers:
            raise ValueError("oracle family names must be unique")

        def file_ref(value):
            if set(value) != {"path", "sha256"}:
                raise ValueError("oracle expert file ref mismatch")
            p = Path(value["path"])
            return FileRef((pinned.path.parent / p).resolve(), value["sha256"])

        expert = PolicyRef(
            ref.id + "-" + family,
            "ppo_rsl_rl",
            ref.observation_profile,
            file_ref(entry["checkpoint"]),
            "deterministic_mean",
            {
                "source": file_ref(entry["source"]),
                "training_task_id": entry["training_task_id"],
                "training_seed": entry["training_seed"],
                "transitions": entry["transitions"],
            },
        )
        described, model, _, _ = flat_construct(expert, read_payload(expert), device)
        if descriptions:
            verify_facts(
                described.observation,
                descriptions[0].observation,
                "oracle expert observation",
            )
            verify_facts(
                described.action, descriptions[0].action, "oracle expert action"
            )
            if (described.robot, described.control_hz) != (
                descriptions[0].robot,
                descriptions[0].control_hz,
            ):
                raise ValueError("oracle expert robot/rate mismatch")
        teachers[family] = model
        descriptions.append(described)
    router = TeacherRouter(teachers)
    # The ensemble has several source tasks. Its declared source identifies the
    # reference interface; each expert's actual source remains in provenance.
    if ref.provenance["training_task_id"] not in {
        d.training_task_id for d in descriptions
    }:
        raise ValueError("oracle declared reference source is not an expert source")
    reference_source = next(
        d
        for d in descriptions
        if d.training_task_id == ref.provenance["training_task_id"]
    )
    if any(
        ref.provenance[k] != reference_source.provenance[k]
        for k in ("training_seed", "transitions")
    ):
        raise ValueError("oracle reference source seed/clock mismatch")
    from scaldp.tasks import get_task_spec

    spec = get_task_spec(ref.provenance["training_task_id"])
    described = description(
        ref,
        spec,
        descriptions[0].observation,
        descriptions[0].action,
        {
            "class": "TeacherRouter",
            "families": router.families,
            "action_mode": "unclipped",
        },
        {
            "kind": "per_expert_learned",
            "experts": {d.policy_id: d.normalizer for d in descriptions},
        },
        capabilities=("oracle_labels",),
        extra={"expert_provenance": [d.provenance for d in descriptions]},
    )

    def predict(groups, context, generator):
        del generator
        batch = context.capabilities["oracle_labels"]
        if not isinstance(batch, dict) and not hasattr(batch, "get"):
            raise ValueError("oracle_labels must contain labels and families")
        if set(batch) != {"labels", "families"}:
            raise ValueError("oracle_labels requires exactly labels and families")
        names, labels = tuple(batch["families"]), batch["labels"]
        if (
            not names
            or len(set(names)) != len(names)
            or any(name not in router.families for name in names)
        ):
            raise ValueError("runtime oracle family set mismatch")
        n = groups["actor"].shape[0]
        if (
            not torch.is_tensor(labels)
            or labels.dtype != torch.long
            or labels.shape != (n,)
            or labels.device != groups["actor"].device
            or torch.any(labels < 0)
            or torch.any(labels >= len(names))
        ):
            raise ValueError("invalid runtime oracle labels")
        mapping = torch.tensor(
            [router.label_of(name) for name in names], device=labels.device
        )
        return router.deterministic_targets(groups["actor"], mapping[labels])

    return described, router, None, predict
