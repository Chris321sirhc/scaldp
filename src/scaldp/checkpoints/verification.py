"""Scope: Pinned bytes and learned normalizer validation shared by source/export codecs.
Non-goals: No payload decoding, actor construction or target admission.
Shapes: Exact recorded normalizer buffers.
Dtype/device: Preserve tensor dtype and device.
RNG: No draws.
Gradients: No updates.
State identity: Preserve validation errors and hash semantics.
Configuration: Only explicit file pins and normalizer width.
"""

from __future__ import annotations
import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
import torch
from types import SimpleNamespace


def verify_file(ref):
    if isinstance(ref, Mapping):
        ref = SimpleNamespace(path=Path(ref["path"]), sha256=ref["sha256"])
    if not hasattr(ref, "path") or not hasattr(ref, "sha256"):
        raise ValueError("a pinned file reference is required")
    if not isinstance(ref.sha256, str) or not re.fullmatch("[0-9a-f]{64}", ref.sha256):
        raise ValueError("required SHA-256 is missing or malformed")
    digest = hashlib.sha256()
    with ref.path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != ref.sha256:
        raise ValueError(f"SHA-256 mismatch: {ref.path}")
    return ref


def validate_normalizer_state(state, width, *, rsl=False):
    shapes = (
        {"_mean": (1, width), "_var": (1, width), "_std": (1, width), "count": ()}
        if rsl
        else {"mean": (width,), "var": (width,), "count": ()}
    )
    if not isinstance(state, Mapping) or set(state) != set(shapes):
        raise ValueError("learned normalizer buffer schema mismatch")
    for key, shape in shapes.items():
        value = state[key]
        if (
            not torch.is_tensor(value)
            or tuple(value.shape) != shape
            or (key != "count" and not value.is_floating_point())
            or not torch.isfinite(value).all()
        ):
            raise ValueError("malformed learned normalizer buffer: " + key)
        if key in {"_var", "_std", "var", "count"} and torch.any(value < 0):
            raise ValueError("negative learned normalizer statistic: " + key)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = ["verify_file", "validate_normalizer_state", "sha256"]
