"""Scope: logging_config records and operations; composes the declared run owners.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.

Resolve logging units once and project them onto retained trainer fields.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import yaml

from scaldp.config_logging import (
    ALIASES,
    _get,
    _put,
    _merge,
    resolve_logging,
    validate_logging,
    apply_logging_cli,
)


def depth_dagger_metadata(config):
    if config.get("algorithm_profile") != "canonical_reverse_base":
        raise ValueError(
            "depth DAgger requires canonical_reverse_base as its profile carrier"
        )
    return {
        "run_algorithm": "dagger",
        "learner_identity": "routed_depth_dagger",
        "algorithm_profile_carrier": config["algorithm_profile"],
    }


def stamp_logging(run_dir, block):
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "logging.json").write_text(
        json.dumps(block, indent=2, sort_keys=True) + "\n"
    )


def mirror_row(path, row):
    """Append one emitted payload; encode media as references rather than binary data."""

    def encode(value):
        if isinstance(value, float):
            # Empty-mask means are undefined, not zero. JSON has no NaN/Inf.
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        if value is None or isinstance(value, (str, int, bool)):
            return value
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "item"):
            return encode(value.item())
        return {"type": type(value).__name__, "path": str(getattr(value, "_path", ""))}

    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(encode(row), allow_nan=False) + "\n")


__all__ = [
    "ALIASES",
    "Path",
    "_get",
    "_merge",
    "_put",
    "apply_logging_cli",
    "copy",
    "depth_dagger_metadata",
    "json",
    "math",
    "mirror_row",
    "resolve_logging",
    "stamp_logging",
    "sys",
    "validate_logging",
    "yaml",
]
