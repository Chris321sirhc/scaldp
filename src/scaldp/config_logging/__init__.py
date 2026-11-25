"""Scope: Logging policy normalization for config loaders and run entrypoints.
Non-goals: No run lifecycle or writer ownership.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws.
Gradients: Reporting adds no graph.
State identity: Preserve historical serialized lookup paths.
Configuration: Existing settings and validation contracts.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

from scaldp.config_logging.resources import config_root as resolve_config_root

ALIASES = {
    ("training", "checkpoint_interval_transitions"): (
        "checkpoint",
        "interval_transitions",
    ),
    ("training", "evaluation_interval_transitions"): ("eval", "interval_transitions"),
    ("training", "video_every_n_evaluations"): ("clip", "every_n_evaluations"),
    ("training", "term_grad_norm_every"): ("diagnostics", "term_grad_norm_every"),
    ("training", "diagnostic_value_heads"): ("diagnostics", "diagnostic_value_heads"),
    ("evaluation", "episodes"): ("eval", "episodes"),
    ("evaluation", "conditions"): ("eval", "conditions"),
    ("monitor_current", "enabled"): ("diagnostics", "monitor_current", "enabled"),
    ("monitor_current", "interval_transitions"): (
        "diagnostics",
        "monitor_current",
        "interval_transitions",
    ),
    ("monitor_current", "population"): ("diagnostics", "monitor_current", "population"),
}


def _get(block, path):
    for key in path:
        block = block[key]
    return block


def _put(block, path, value):
    for key in path[:-1]:
        block = block.setdefault(key, {})
    block[path[-1]] = copy.deepcopy(value)


def _merge(base, overlay):
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def resolve_logging(config, *, overlay=None, legacy_overrides=False, config_root=None):
    defaults = yaml.safe_load(
        (resolve_config_root(config_root) / "trudi/shared.yaml").read_text()
    )["logging"]
    block = _merge(copy.deepcopy(defaults), config.get("logging", {}))
    source = config if legacy_overrides else (overlay or {})
    for old, new in ALIASES.items():
        try:
            value = _get(source, old)
        except KeyError:
            continue
        # The new block wins when an overlay explicitly supplies both spellings.
        try:
            _get(source.get("logging", {}), new)
        except KeyError:
            _put(block, new, value)
    validate_logging(block)
    config["logging"] = block
    for old, new in ALIASES.items():
        _put(config, old, _get(block, new))
    return block


def validate_logging(block):
    if block["axis"] not in ("transitions", "iteration"):
        raise ValueError("logging.axis must be transitions or iteration")
    for path in (
        ("eval", "enabled"),
        ("checkpoint", "keep_final"),
        ("checkpoint", "slim"),
        ("video", "enabled"),
        ("clip", "perturbed"),
        ("diagnostics", "curriculum_audit"),
        ("diagnostics", "diagnostic_value_heads"),
        ("diagnostics", "monitor_current", "enabled"),
    ):
        if type(_get(block, path)) is not bool:
            raise ValueError(f"logging.{'.'.join(path)} must be boolean")
    for path, minimum in (
        (("train", "return_window_episodes"), 1),
        (("eval", "interval_transitions"), 1),
        (("eval", "episodes"), 0),
        (("checkpoint", "interval_transitions"), 1),
        (("video", "interval_transitions"), 1),
        (("video", "length_frames"), 1),
        (("clip", "every_n_evaluations"), 0),
        (("clip", "fps"), 1),
        (("diagnostics", "term_grad_norm_every"), 0),
        (("diagnostics", "monitor_current", "interval_transitions"), 1),
        (("diagnostics", "monitor_current", "population"), 1),
    ):
        value = _get(block, path)
        if type(value) is not int or value < minimum:
            raise ValueError(
                f"logging.{'.'.join(path)} must be an integer >= {minimum}"
            )
    if (
        not isinstance(block["clip"]["seconds"], (int, float))
        or block["clip"]["seconds"] <= 0
    ):
        raise ValueError("logging.clip.seconds must be positive")
    if not isinstance(block["eval"]["conditions"], list):
        raise ValueError("logging.eval.conditions must be a list")


def apply_logging_cli(config, args, argv=None):
    """Parsed defaults defer to YAML; explicit flags update the resolved block."""
    argv = sys.argv[1:] if argv is None else argv
    flags = {item.split("=", 1)[0] for item in argv}
    block = config["logging"]
    fields = {
        "training_video": ("video", "enabled"),
        "training_video_interval": ("video", "interval_transitions"),
        "training_video_length": ("video", "length_frames"),
        "video_seconds": ("clip", "seconds"),
        "curriculum_audit": ("diagnostics", "curriculum_audit"),
    }
    # Legacy cadence and smoke overrides have already run at this boundary.
    for old, new in ALIASES.items():
        _put(block, new, _get(config, old))
    for attr, path in fields.items():
        if (
            "--" + attr.replace("_", "-") in flags
            or "--no-" + attr.replace("_", "-") in flags
        ):
            _put(block, path, getattr(args, attr))
        setattr(args, attr, _get(block, path))
    validate_logging(block)
    return block


# Preserve historical function lookup paths for serialized references.
_get.__module__ = "scaldp.runs.logging"
_put.__module__ = "scaldp.runs.logging"
_merge.__module__ = "scaldp.runs.logging"
resolve_logging.__module__ = "scaldp.runs.logging"
validate_logging.__module__ = "scaldp.runs.logging"
apply_logging_cli.__module__ = "scaldp.runs.logging"

__all__ = [
    "ALIASES",
    "Path",
    "_get",
    "_merge",
    "_put",
    "apply_logging_cli",
    "copy",
    "resolve_logging",
    "sys",
    "validate_logging",
    "yaml",
]
