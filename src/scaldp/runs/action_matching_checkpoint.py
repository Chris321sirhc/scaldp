"""Scope: Action-matching payload markers, shaping admission, provenance and actor-only clip snapshots; composes the Base codec.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Tensor/config/metadata dictionaries; clip snapshots contain actor and normalizer state only.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING
import torch
from scaldp.checkpoints.io import load_checkpoint
from scaldp.checkpoints.action_matching_codec import (
    checkpoint_payload,
    load_checkpoint_payload,
)
from scaldp.supervision.manifests import (
    DEFAULT_TEACHER_MANIFEST,
    load_teacher_records,
    ordered_families,
    sha256,
    student_family_records,
)
from scaldp.runs.metadata import checkpoint_metadata
from scaldp.config_action_matching import (
    ACTION_MATCHING_MODE,
    ACTION_MATCHING_OBJECTIVE,
    shaping_contract,
    shaping_contract_digest,
    validate_shaping_contract,
)

if TYPE_CHECKING:
    from scaldp.trainers.action_matching import ActionMatchingTrainer


def action_matching_metadata(
    config: Mapping[str, Any],
    repo_root: str | Path,
    *,
    action_contract: Mapping[str, Any],
    families: Sequence[str],
) -> dict[str, Any]:
    """Build provenance for an action-matching checkpoint."""
    root = Path(repo_root)
    metadata = checkpoint_metadata(dict(config), root, "sde")
    teacher_path = config.get("teacher_path")
    ordered = ordered_families(families)
    if teacher_path:
        # A gridless task's teacher is a bare PPO checkpoint named at launch
        # (--teacher), outside any manifest. The hash is computed from the file
        # itself, so the checkpoint records exactly the bytes it distilled from.
        resolved_teacher_hashes = {
            family: sha256(Path(str(teacher_path))) for family in ordered
        }
    else:
        manifest = str(config.get("teacher_manifest") or DEFAULT_TEACHER_MANIFEST)
        # The canonical G1 set stays required complete; a robot's own manifest (Go2's
        # one recipe row) only has to carry the families this run distils from, the
        # rule `load_teacher_records_for_robot` applies.
        records = student_family_records(
            load_teacher_records(
                root / manifest,
                require_all_families=manifest == DEFAULT_TEACHER_MANIFEST,
            )
        )
        resolved_teacher_hashes = {family: records[family].sha256 for family in ordered}
    contract = shaping_contract(
        config,
        action_contract=action_contract,
        families=ordered,
        teacher_hashes=resolved_teacher_hashes,
    )
    metadata.update(
        {
            "training_mode": ACTION_MATCHING_MODE,
            "objective": ACTION_MATCHING_OBJECTIVE,
            "representation": contract["representation"],
            "projection": contract["projection"],
            "distance_formula": contract["distance"],
            "lambda_schedule": contract["lambda"],
            "dt": contract["dt"],
            "action_scaling": copy.deepcopy(dict(action_contract)),
            "teacher_families": list(ordered),
            "teacher_hashes": resolved_teacher_hashes,
            "teacher_manifest": (
                None
                if teacher_path
                else str(config.get("teacher_manifest") or DEFAULT_TEACHER_MANIFEST)
            ),
            "teacher_path": str(teacher_path) if teacher_path else None,
            "shaping_contract": contract,
            "shaping_contract_sha256": shaping_contract_digest(contract),
            "config_sha256": hashlib.sha256(
                json.dumps(
                    dict(config), sort_keys=True, separators=(",", ":"), default=str
                ).encode()
            ).hexdigest(),
            "code_hash": metadata.get("parent_commit", "unavailable"),
        }
    )
    return metadata


def load_action_matching_checkpoint(
    path: str | Path,
    device: str | torch.device,
    *,
    num_envs: int = 1,
    load_training_state: bool = False,
) -> tuple[ActionMatchingTrainer, dict[str, Any]]:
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
    from scaldp.trainers.action_matching import ActionMatchingTrainer

    trainer = ActionMatchingTrainer(config, num_envs, device)
    trainer.load_checkpoint_payload(
        payload, restore_rng=False, load_training_state=load_training_state
    )
    return trainer, payload


def action_matching_clip_snapshot(
    trainer: ActionMatchingTrainer,
    config: Mapping[str, Any],
    metadata: Mapping[str, Any],
    global_transitions: int,
) -> dict[str, Any]:
    """Build the actor-only payload consumed by the isolated clip worker."""
    if type(global_transitions) is not int or global_transitions < 0:
        raise ValueError("clip snapshot transitions must be a non-negative integer")
    copied_config = copy.deepcopy(dict(config))
    copied_metadata = copy.deepcopy(dict(metadata))
    copied_metadata.update(
        training_mode=ACTION_MATCHING_MODE,
        objective=ACTION_MATCHING_OBJECTIVE,
    )
    validate_shaping_contract(copied_metadata, copied_config)
    return {
        "format": "trudi-action-matching-clip-snapshot/v1",
        "training_mode": ACTION_MATCHING_MODE,
        "objective": ACTION_MATCHING_OBJECTIVE,
        "global_transitions": global_transitions,
        "resolved_config": copied_config,
        "metadata": copied_metadata,
        "actor": {
            key: value.detach().cpu().clone()
            for key, value in trainer.base.actor.state_dict().items()
        },
        "actor_normalizer": {
            key: value.detach().cpu().clone()
            for key, value in trainer.base.actor_normalizer.state_dict().items()
        },
    }


def load_action_matching_clip_snapshot(
    path: str | Path, device: str | torch.device
) -> tuple[ActionMatchingTrainer, dict[str, Any]]:
    """Load and validate an actor-only snapshot without restoring training state."""
    payload = load_checkpoint(path, map_location=device)
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "trudi-action-matching-clip-snapshot/v1"
    ):
        raise ValueError("clip input is not an actor-only action-matching snapshot")
    if (
        payload.get("training_mode") != ACTION_MATCHING_MODE
        or payload.get("objective") != ACTION_MATCHING_OBJECTIVE
    ):
        raise ValueError("clip snapshot objective marker is invalid")
    config = payload.get("resolved_config")
    metadata = payload.get("metadata")
    if not isinstance(config, dict) or not isinstance(metadata, Mapping):
        raise ValueError("clip snapshot is missing its config or shaping contract")
    transitions = payload.get("global_transitions")
    if type(transitions) is not int or transitions < 0:
        raise ValueError("clip snapshot transitions are invalid")
    validate_shaping_contract(metadata, config)
    from scaldp.trainers.action_matching import ActionMatchingTrainer

    trainer = ActionMatchingTrainer(config, num_envs=1, device=device)
    actor = payload.get("actor")
    normalizer = payload.get("actor_normalizer")
    if not isinstance(actor, Mapping) or not isinstance(normalizer, Mapping):
        raise ValueError("clip snapshot is missing actor weights or normalizer")
    trainer.base.actor.load_state_dict(actor, strict=True)
    trainer.base.actor_normalizer.load_state_dict(normalizer, strict=True)
    return trainer, payload


__all__ = [
    "action_matching_metadata",
    "load_action_matching_checkpoint",
    "action_matching_clip_snapshot",
    "load_action_matching_clip_snapshot",
    "checkpoint_payload",
    "load_checkpoint_payload",
]

# Preserve historical function lookup identities for pickle and external callers.
action_matching_metadata.__module__ = "scaldp.checkpoints.action_matching"
load_action_matching_checkpoint.__module__ = "scaldp.checkpoints.action_matching"
action_matching_clip_snapshot.__module__ = "scaldp.checkpoints.action_matching"
load_action_matching_clip_snapshot.__module__ = "scaldp.checkpoints.action_matching"
