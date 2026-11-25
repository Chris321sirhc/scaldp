"""Saving and reloading our arm's policy, so a run can be rendered after it ends.

The 6726574 campaign wrote no checkpoints at all, which is why its 40 our-arm cells
can never be given video: there is no policy left to roll out. This module is the
fix, and it is deliberately a paper-repro file rather than a `trudi/` change --
`BaseTrainer.checkpoint_payload` and `create_base_trainer_from_checkpoint` already
do the work, and decision 2 keeps `trudi/` untouched for P4 through P8.

What we drop, and why. `checkpoint_payload` is built for resuming training, so it
carries both optimizers, the grad scaler and the whole rollout storage. Storage at
1024 envs x 128 steps is the largest single tensor in the payload by a wide margin,
and none of the four is read when `load_training_state=False`. Dropping them turns a
run's artifact from hundreds of megabytes into a few, times 40 cells, for a payload
that still reloads into an evaluation-ready trainer.

The consequence is stated rather than hidden: these checkpoints EVALUATE, they do
not RESUME. `save_policy` records that in the payload itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

# Present in a training payload, never read when load_training_state=False.
TRAINING_ONLY_KEYS = ("actor_optimizer", "critic_optimizer", "scaler", "storage")

EVAL_ONLY_MARKER = "eval_only"


def policy_payload(trainer: Any, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """`trainer.checkpoint_payload()` minus the four training-only entries."""
    payload = trainer.checkpoint_payload(metadata)
    for key in TRAINING_ONLY_KEYS:
        payload.pop(key, None)
    payload[EVAL_ONLY_MARKER] = True
    return payload


def save_policy(trainer: Any, path: Path, metadata: dict[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy_payload(trainer, metadata), path)
    return path


def load_policy(path: Path, num_envs: int, device: str | torch.device):
    """Rebuild an evaluation-ready trainer from a saved policy.

    `weights_only=False` because the payload holds the resolved config dict and the
    RNG state, not just tensors. The file is one we wrote ourselves on our own
    workspace; this is not a path that ever loads a third-party checkpoint.
    """
    from trudi.trainers.base.registry import create_base_trainer_from_checkpoint

    payload = torch.load(path, map_location=device, weights_only=False)
    if not payload.get(EVAL_ONLY_MARKER):
        # A full training payload loads fine too; say so rather than refusing.
        print(f"{path.name} is a full training payload, loading it for evaluation only")
    trainer, _ = create_base_trainer_from_checkpoint(
        payload, num_envs, device, restore_rng=False, load_training_state=False
    )
    return trainer, payload
