"""Scope: reconstruct policies and action coordinates for evaluation diagnostics.
Non-goals: CLI setup, rollout collection, statistics and inference-only loading.
Shapes: Existing policy inputs and per-joint scale/offset vectors.
Dtype/device: Preserve explicit loader devices and CPU float32 action coordinates.
RNG: Preserve loader and policy construction order; no new draws.
Gradients: Preserve existing policy callables and detached scale tensors.
State identity: Historical diagnostic policy pickle lookup and provenance fields.
Configuration: Manifest task identity and explicit PPO task/family admission.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from scaldp.config import load_config, sha256
from scaldp.supervision.manifests import (
    DEFAULT_TEACHER_MANIFEST,
    canonical_family,
    load_teacher_records,
)

__all__ = [
    "PolicyUnderTest",
    "_parse_spec",
    "build_policy",
    "_family_from_task",
    "_action_term_scale",
    "CONFIGS",
]

REPO_ROOT = Path(__file__).resolve().parents[3]

CONFIGS = {
    "stairs": "configs/trudi/stairs.yaml",
    "slopes": "configs/trudi/slopes.yaml",
    "rough": "configs/trudi/rough.yaml",
    "random_rough": "configs/trudi/rough.yaml",
    "waves": "configs/trudi/waves.yaml",
}


@dataclass
class PolicyUnderTest:
    tag: str
    kind: str  # "ppo" | "ctrudi"
    family: str
    task_id: str
    checkpoint: Path
    checkpoint_sha256: str
    forward: Callable[..., torch.Tensor]
    normalizer: Callable[[torch.Tensor], torch.Tensor]
    config: dict[str, Any]
    trainer: Any = None  # the real CTrudiTrainer, for the diffusion diagnostics

    @property
    def is_diffusion(self) -> bool:
        return self.kind == "ctrudi"

    def provenance(self) -> dict[str, Any]:
        return {
            "policy_tag": self.tag,
            "policy_kind": self.kind,
            "family": self.family,
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": self.checkpoint_sha256,
        }


def _parse_spec(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise SystemExit(
            f"policy spec {spec!r} must be 'teacher:<family>', 'ppo:<path>' or 'ctrudi:<path>'"
        )
    kind, _, rest = spec.partition(":")
    if kind not in {"teacher", "ppo", "ctrudi"}:
        raise SystemExit(f"unknown policy kind {kind!r} in {spec!r}")
    return kind, rest


def build_policy(
    spec: str, device: str, family: str | None, task: str | None
) -> PolicyUnderTest:
    """Resolve a policy spec into everything the probe and the replay need."""
    kind, rest = _parse_spec(spec)

    if kind == "teacher":
        records = load_teacher_records(REPO_ROOT / DEFAULT_TEACHER_MANIFEST)
        record = records[canonical_family(rest)]
        checkpoint = record.resolve(REPO_ROOT)
        if not checkpoint.exists():
            raise SystemExit(f"teacher artifact missing: {checkpoint}")
        digest = sha256(checkpoint)
        if digest != record.sha256:
            raise SystemExit(
                f"teacher hash mismatch for {rest}: {digest} != {record.sha256}"
            )
        # The manifest is authoritative for WHERE an inherited teacher belongs.
        # Both observation modes are 285-D, so no shape check would catch a
        # mis-set task; taking it from the manifest is what stops that.
        resolved_task = task or record.task_id
        resolved_family = canonical_family(rest)
        config = load_config(REPO_ROOT / CONFIGS[resolved_family])
        config["task_id"] = resolved_task
        from scaldp.supervision.ppo import load_ppo_teacher

        teacher = load_ppo_teacher(checkpoint, device=device)
        return PolicyUnderTest(
            tag=f"teacher-{resolved_family}",
            kind="ppo",
            family=resolved_family,
            task_id=resolved_task,
            checkpoint=checkpoint,
            checkpoint_sha256=digest,
            forward=teacher,
            normalizer=lambda raw: raw,  # FrozenPpoTeacher normalizes internally
            config=config,
        )

    path = Path(rest).expanduser()
    if not path.exists():
        raise SystemExit(f"checkpoint missing: {path}")

    if kind == "ppo":
        # Our own baselines record neither their task nor their family anywhere
        # readable -- params/env.yaml is a plain asdict() with no task id, and the
        # T5 run directories are bare timestamps plus a run-name suffix. Refusing
        # is the only honest option; a silent default would measure a -Noisy
        # policy on the clean scan and report the pair as matched.
        if not family or not task:
            raise SystemExit(
                "ppo:<path> needs both --family and --task: an RSL-RL checkpoint records "
                "neither, so both would otherwise be guessed"
            )
        resolved_family = canonical_family(family)
        config = load_config(REPO_ROOT / CONFIGS[resolved_family])
        config["task_id"] = task
        from scaldp.supervision.ppo import load_ppo_teacher

        teacher = load_ppo_teacher(path, device=device)
        return PolicyUnderTest(
            tag=f"ppo-{path.parent.name}-{path.stem}",
            kind="ppo",
            family=resolved_family,
            task_id=task,
            checkpoint=path,
            checkpoint_sha256=sha256(path),
            forward=teacher,
            normalizer=lambda raw: raw,
            config=config,
        )

    from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint

    trainer, payload = load_ctrudi_checkpoint(str(path), device)
    config = payload["resolved_config"]
    if task and task != config["task_id"]:
        raise SystemExit(
            f"C-TruDi checkpoint task {config['task_id']!r} != requested {task!r}; this probe "
            "does not do transfer cells"
        )
    resolved_family = (
        canonical_family(family) if family else _family_from_task(config["task_id"])
    )
    return PolicyUnderTest(
        tag=f"ctrudi-{path.parent.name}",
        kind="ctrudi",
        family=resolved_family,
        task_id=config["task_id"],
        checkpoint=path,
        checkpoint_sha256=sha256(path),
        forward=trainer.actor.sample,
        normalizer=trainer.actor_normalizer,
        config=config,
        trainer=trainer,
    )


def _family_from_task(task_id: str) -> str:
    """Canonical family from a task id. `rough` is the canonical name, not
    `random_rough` -- `canonical_family` maps the latter onto the former, and
    `CONFIGS` is keyed by both, so returning the canonical one keeps every
    downstream lookup consistent."""
    lowered = task_id.lower()
    for family in ("stairs", "slopes", "waves"):
        if family in lowered:
            return family
    return "rough"


def _action_term_scale(
    env, action_dim: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Resolved per-joint scale/offset and the joint order of the action vector."""
    manager = None
    node = env
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        if hasattr(node, "action_manager"):
            manager = node.action_manager
            break
        seen.add(id(node))
        node = getattr(node, "env", None) or getattr(node, "unwrapped", None)
    if manager is None:
        raise RuntimeError("no action manager behind the env wrapper chain")
    term = manager.get_term("joint_pos")

    def _expand(value) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return (
                value.reshape(-1, value.shape[-1])[0].detach().to("cpu", torch.float32)
            )
        return torch.full((action_dim,), float(value), dtype=torch.float32)

    names = list(getattr(term, "_target_names", []))
    return _expand(term.scale), _expand(term.offset), names


# Saved diagnostic objects retain their historical split-module lookup.
PolicyUnderTest.__module__ = "scripts.tools.action_distribution"
