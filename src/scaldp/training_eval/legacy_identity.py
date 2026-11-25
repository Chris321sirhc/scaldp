"""Scope: evaluation.legacy_identity; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

Condition identity: the additive block that proves two evaluation records comparable.

The AZ overview (planning/research/2026-09-26-wandb-tracking-overview.md, G2) found that
no record or W&B field says whether two evaluation conditions are the same protocol: the
student's ``evaluation_*.json`` carries no condition name, task or difficulty; the stairs
slice omits the observation mode; the Base condition block omits its command and terrain
seeds and its terrain hash. Every native evaluation record therefore carries one
``condition_identity`` block and, beside it, a ``condition_fingerprint``.

The fingerprint is sha256 over the canonical JSON of the block WITHOUT the episode count
and WITHOUT the condition name. Both exclusions are the point, not an oversight:

- The episode count is a property of one measurement, not of the protocol.
- The condition name is the label a family publishes a protocol under --
  ``training_bridge`` on Base, ``stairs_slice`` on the student. WP-Q1's rule is
  "two series are comparable only when their condition_fingerprint matches,
  whatever their condition names", so the label must not enter the hash.

A field the evaluator cannot know is ``null`` with a sibling
``<field>_unavailable_reason``, never guessed. Reason strings are constants in this
module so both runners emit byte-identical blocks, which is what the fingerprint
requires of them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from scaldp.envs.terrain import _proportion, family_for_subterrain


# The fixed field set. Order is documentation only; the canonical JSON sorts keys.
CONDITION_IDENTITY_FIELDS = (
    "task_id",
    "condition",
    "sampler",
    "episodes",
    "episode_rule",
    "max_episode_steps",
    "difficulty_range",
    "grid_shape",
    "observation_mode",
    "lateral_command",
    "command_seed",
    "terrain_seed",
    "terrain_curriculum",
    "terrain_levels_curriculum",
    "terrain_sha256",
    "control_frequency_hz",
)

# Fields that describe one measurement or its publication label, not the protocol.
FINGERPRINT_EXCLUDED_FIELDS = ("episodes", "condition")

EPISODE_RULE = "one_episode_per_env"

# Shared unavailability reasons. Both runners must emit the same string for the
# same absence, or two otherwise-identical protocols would fingerprint apart.
REASON_NO_RESOLVED_CONFIG = (
    "the evaluator cannot read the built environment's resolved config"
)
REASON_NO_TERRAIN_GENERATOR = (
    "the built environment resolves no procedural terrain generator"
)
REASON_NO_OBSERVATION_MODE = (
    "the built environment resolves no actor height_scan Unoise corruption"
)
REASON_NO_LATERAL_COMMAND = "the built environment resolves no twist command range"
REASON_NO_HORIZON = "the built environment exposes no episode length and step to divide"
REASON_ZERO_EPISODE = "no environment is built for a zero-episode evaluation"
REASON_UNRESOLVED = "the evaluator could not resolve this field for this report"


def canonical_json(payload: dict[str, Any]) -> str:
    """The one canonical serialization: sorted keys, no whitespace.

    The terrain hash below and ``stairs_terrain_identity`` must agree to the byte,
    so both go through this function.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def condition_identity(
    fields: dict[str, Any], reasons: dict[str, str] | None = None
) -> dict[str, Any]:
    """Assemble the block: every fixed field, null-with-reason where unknowable."""
    reasons = reasons or {}
    block: dict[str, Any] = {}
    for name in CONDITION_IDENTITY_FIELDS:
        value = fields.get(name)
        block[name] = value
        if value is None:
            block[f"{name}_unavailable_reason"] = reasons.get(name, REASON_UNRESOLVED)
    return block


def condition_fingerprint(block: dict[str, Any]) -> str:
    """sha256 over the canonical block without the excluded fields."""
    payload = {
        key: value
        for key, value in block.items()
        if key not in FINGERPRINT_EXCLUDED_FIELDS
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def terrain_identity(env: Any, task_id: str) -> dict[str, Any] | None:
    """The resolved terrain generator's identity, digest included.

    Generalizes the stairs slice's identity record to any built environment: a
    stairs env gets exactly the dict ``stairs_terrain_identity`` has always
    written (same keys, same values, same sha256). ``None`` when the environment
    resolves no generator -- the caller turns that into a null field with its
    reason.
    """
    inner = getattr(env, "env", env)
    resolved = getattr(inner, "cfg", None)
    terrain = getattr(getattr(resolved, "scene", None), "terrain", None)
    generator = (
        getattr(terrain, "terrain_generator", None) if terrain is not None else None
    )
    if generator is None:
        return None
    sub_terrains = dict(getattr(generator, "sub_terrains", None) or {})
    curriculum = getattr(resolved, "curriculum", None)
    identity: dict[str, Any] = {
        "task_id": task_id,
        "num_rows": int(generator.num_rows),
        "num_cols": int(generator.num_cols),
        "seed": None if generator.seed is None else int(generator.seed),
        "size": [float(value) for value in generator.size],
        "border_width": float(generator.border_width),
        "difficulty_range": [float(value) for value in generator.difficulty_range],
        "generator_curriculum": bool(getattr(generator, "curriculum", False)),
        "terrain_levels_curriculum": bool(
            isinstance(curriculum, Mapping) and "terrain_levels" in curriculum
        ),
        "families": sorted({family_for_subterrain(name) for name in sub_terrains}),
        "sub_terrains": [
            {"name": name, "proportion": _proportion(value)}
            for name, value in sorted(sub_terrains.items())
        ],
    }
    identity["sha256"] = hashlib.sha256(
        canonical_json(identity).encode("utf-8")
    ).hexdigest()
    return identity


def _terrain_grid_shape(env: Any, resolved: Any) -> list[int] | None:
    """Live grid shape from the origins tensor, else from the generator."""
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    origins = getattr(terrain, "terrain_origins", None)
    shape = getattr(origins, "shape", None)
    if shape is not None and len(shape) == 2 and shape[0] and shape[1]:
        return [int(shape[0]), int(shape[1])]
    generator = getattr(
        getattr(getattr(resolved, "scene", None), "terrain", None),
        "terrain_generator",
        None,
    )
    rows = getattr(generator, "num_rows", None)
    columns = getattr(generator, "num_cols", None)
    if rows is not None and columns is not None:
        return [int(rows), int(columns)]
    return None


def _observation_mode(resolved: Any) -> str | None:
    """``bare_unoise`` when the actor group corrupts height_scan with Unoise.

    A read, not an assertion: the bridge validates the range against the task
    spec elsewhere. Here the field only records what the environment resolves.
    """
    try:
        group = resolved.observations["actor"]
        term = group.terms["height_scan"]
        noise = getattr(term, "noise", None)
        if noise is None or not bool(getattr(group, "enable_corruption", False)):
            return None
        float(noise.n_min)
        float(noise.n_max)
    except (AttributeError, TypeError, KeyError, ValueError):
        return None
    return "bare_unoise"


def _lateral_command(resolved: Any) -> list[float] | None:
    """The resolved twist command's lin_vel_y range, or None."""
    try:
        lateral = resolved.commands["twist"].ranges.lin_vel_y
        return [float(lateral[0]), float(lateral[1])]
    except (AttributeError, TypeError, KeyError, IndexError):
        return None


def resolved_env_facts(env: Any, task_id: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Read what one built evaluation environment actually resolves.

    Returns ``(facts, reasons)``. ``facts`` carries the values keyed by the
    identity field they fill (plus the full ``terrain_identity`` dict);
    ``reasons`` carries, for every field the environment cannot supply, the
    shared reason string that the block will publish beside its null.
    """
    facts: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    inner = getattr(env, "env", env)
    resolved = getattr(inner, "cfg", None)
    if resolved is None:
        for field in (
            "terrain_sha256",
            "grid_shape",
            "difficulty_range",
            "observation_mode",
            "lateral_command",
            "max_episode_steps",
            "control_frequency_hz",
            "terrain_curriculum",
            "terrain_levels_curriculum",
        ):
            reasons[field] = REASON_NO_RESOLVED_CONFIG
        return facts, reasons

    identity = terrain_identity(env, task_id)
    if identity is not None:
        facts["terrain_identity"] = identity
        facts["terrain_sha256"] = identity["sha256"]
        facts["grid_shape"] = _terrain_grid_shape(env, resolved)
        facts["difficulty_range"] = list(identity["difficulty_range"])
        facts["terrain_curriculum"] = identity["generator_curriculum"]
        facts["terrain_levels_curriculum"] = identity["terrain_levels_curriculum"]
        if facts["grid_shape"] is None:
            reasons["grid_shape"] = REASON_NO_TERRAIN_GENERATOR
    else:
        for field in ("terrain_sha256", "difficulty_range", "terrain_curriculum"):
            reasons[field] = REASON_NO_TERRAIN_GENERATOR
        grid_shape = _terrain_grid_shape(env, resolved)
        if grid_shape is not None:
            facts["grid_shape"] = grid_shape
        else:
            reasons["grid_shape"] = REASON_NO_TERRAIN_GENERATOR
        facts["terrain_levels_curriculum"] = bool(
            isinstance(getattr(resolved, "curriculum", None), Mapping)
            and "terrain_levels" in resolved.curriculum
        )

    observation_mode = _observation_mode(resolved)
    if observation_mode is not None:
        facts["observation_mode"] = observation_mode
    else:
        reasons["observation_mode"] = REASON_NO_OBSERVATION_MODE

    lateral_command = _lateral_command(resolved)
    if lateral_command is not None:
        facts["lateral_command"] = lateral_command
    else:
        reasons["lateral_command"] = REASON_NO_LATERAL_COMMAND

    step_dt = getattr(env, "step_dt", None)
    episode_length_s = getattr(resolved, "episode_length_s", None)
    if isinstance(step_dt, (int, float)) and isinstance(episode_length_s, (int, float)):
        facts["control_frequency_hz"] = 1.0 / float(step_dt)
        facts["max_episode_steps"] = int(
            round(float(episode_length_s) / float(step_dt))
        )
    else:
        reasons["max_episode_steps"] = REASON_NO_HORIZON
        reasons["control_frequency_hz"] = REASON_NO_HORIZON
    return facts, reasons


def base_condition_identity(
    *,
    task_id: str,
    condition: str,
    sampler: str,
    episodes: int,
    max_episode_steps: int,
    metadata: dict[str, Any] | None,
    facts: dict[str, Any],
    reasons: dict[str, str],
    command_seed: int,
    terrain_seed: int,
) -> dict[str, Any]:
    """The block for a Base TruDi evaluation (bridged condition or flat single).

    Bridged conditions carry validated metadata from the environment build, and
    it wins over the raw resolved read (they agree; the build asserts it). Flat
    single-condition reports have no metadata, so the resolved read is all
    there is, and whatever it cannot supply stays null with its reason.
    """
    metadata = metadata or {}
    fields = {
        "task_id": task_id,
        "condition": condition,
        "sampler": sampler,
        "episodes": episodes,
        "episode_rule": EPISODE_RULE,
        "max_episode_steps": max_episode_steps,
        "difficulty_range": metadata.get(
            "difficulty_range", facts.get("difficulty_range")
        ),
        "grid_shape": metadata.get("grid_shape", facts.get("grid_shape")),
        "observation_mode": metadata.get(
            "observation_mode", facts.get("observation_mode")
        ),
        "lateral_command": metadata.get(
            "lateral_command", facts.get("lateral_command")
        ),
        "command_seed": int(command_seed),
        "terrain_seed": int(terrain_seed),
        "terrain_curriculum": metadata.get(
            "terrain_curriculum", facts.get("terrain_curriculum")
        ),
        "terrain_levels_curriculum": facts.get("terrain_levels_curriculum"),
        "terrain_sha256": (facts.get("terrain_identity") or {}).get("sha256"),
        "control_frequency_hz": metadata.get(
            "control_frequency_hz", facts.get("control_frequency_hz")
        ),
    }
    return condition_identity(fields, reasons)


def student_condition_identity(
    *,
    task_id: str,
    condition: str,
    sampler: str,
    episodes: int,
    facts: dict[str, Any],
    reasons: dict[str, str],
    command_seed: int | None,
    terrain_seed: int | None,
) -> dict[str, Any]:
    """The block for an action-matching evaluation (``own_env`` or ``stairs_slice``).

    The student has no condition-metadata surface, so every resolved field comes
    from the environment read alone. The slice passes the built slice
    environment, which is what makes its block able to match a Base bridge.
    """
    fields = {
        "task_id": task_id,
        "condition": condition,
        "sampler": sampler,
        "episodes": episodes,
        "episode_rule": EPISODE_RULE,
        "max_episode_steps": facts.get("max_episode_steps"),
        "difficulty_range": facts.get("difficulty_range"),
        "grid_shape": facts.get("grid_shape"),
        "observation_mode": facts.get("observation_mode"),
        "lateral_command": facts.get("lateral_command"),
        "command_seed": None if command_seed is None else int(command_seed),
        "terrain_seed": None if terrain_seed is None else int(terrain_seed),
        "terrain_curriculum": facts.get("terrain_curriculum"),
        "terrain_levels_curriculum": facts.get("terrain_levels_curriculum"),
        "terrain_sha256": (facts.get("terrain_identity") or {}).get("sha256"),
        "control_frequency_hz": facts.get("control_frequency_hz"),
    }
    return condition_identity(fields, reasons)


__all__ = [
    "Any",
    "CONDITION_IDENTITY_FIELDS",
    "EPISODE_RULE",
    "FINGERPRINT_EXCLUDED_FIELDS",
    "Mapping",
    "REASON_NO_HORIZON",
    "REASON_NO_LATERAL_COMMAND",
    "REASON_NO_OBSERVATION_MODE",
    "REASON_NO_RESOLVED_CONFIG",
    "REASON_NO_TERRAIN_GENERATOR",
    "REASON_UNRESOLVED",
    "REASON_ZERO_EPISODE",
    "_lateral_command",
    "_observation_mode",
    "_proportion",
    "_terrain_grid_shape",
    "base_condition_identity",
    "canonical_json",
    "condition_fingerprint",
    "condition_identity",
    "family_for_subterrain",
    "hashlib",
    "json",
    "resolved_env_facts",
    "student_condition_identity",
    "terrain_identity",
]
