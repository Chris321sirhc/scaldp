"""Scope: Shared atomic checkpoint file publication and RNG snapshots; families compose these helpers.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Existing family observation/action and checkpoint shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations

import os
import random
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state(
    per_environment: list[torch.Generator] | None = None,
) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "per_environment": [
            generator.get_state() for generator in (per_environment or [])
        ],
    }


def restore_rng_state(
    state: dict[str, Any], per_environment: list[torch.Generator] | None = None
) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(
            [generator_state.cpu() for generator_state in state["cuda"]]
        )
    if per_environment is not None:
        stored = state.get("per_environment", [])
        if len(stored) != len(per_environment):
            raise ValueError("per-environment RNG state count differs")
        for generator, generator_state in zip(per_environment, stored, strict=True):
            generator.set_state(generator_state.cpu())


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if isinstance(payload, Mapping) and "inference_only" in payload:
        raise ValueError("inference-only checkpoint is non-resumable; use the original full checkpoint for training and --accept-stripped with its manifest for evaluation")
    return payload


def save_numbered_checkpoint(path: str | Path, payload: dict[str, Any]) -> Path:
    """Publish a complete numbered checkpoint without replacing an earlier leg's T."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    try:
        torch.save(payload, temporary)
        # link is atomic and refuses even a same-T checkpoint from a critic restart.
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
    return path


def publish_final_checkpoint(numbered: str | Path) -> Path:
    """Replace only the final alias with a copy of the immutable numbered file."""
    numbered = Path(numbered)
    final = numbered.with_name("model_final.pt")
    fd, temporary = tempfile.mkstemp(
        prefix=".model_final.", suffix=".tmp", dir=final.parent
    )
    try:
        with os.fdopen(fd, "wb") as target, numbered.open("rb") as source:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, final)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return final


__all__ = [
    "capture_rng_state",
    "restore_rng_state",
    "save_checkpoint",
    "load_checkpoint",
    "save_numbered_checkpoint",
    "publish_final_checkpoint",
]
