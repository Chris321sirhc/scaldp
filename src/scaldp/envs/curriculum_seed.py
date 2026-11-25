"""Scope: Validated curriculum occupancy seeding.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

SEED_SCHEMA_VERSION = "trudi-curriculum-seed/v1"
KNOB = "TRUDI_CURRICULUM_SEED"


class SeedWithoutResumeError(RuntimeError):
    """A terrain seed file was set on a run that does not resume from a checkpoint."""


def refuse_seed_without_resume(
    resume: str | None, environ: dict[str, str] | None = None
) -> None:
    """Decision 7 (docs/stale/resume-seed-fix.md): the trainer refuses a terrain
    seed file unless the run also resumes from a checkpoint (``--resume``).

    A curriculum warm-start would need its own explicit flag and decision, so
    there is deliberately no way to seed a fresh run. The trainer calls this
    before any environment is built or mutated; the knob itself is still read
    only here inside ``trudi/``. An unset or empty knob is unchanged behaviour.
    """
    environ = os.environ if environ is None else environ
    if not environ.get(KNOB):
        return
    if not resume:
        raise SeedWithoutResumeError(
            f"{KNOB} is set but the run does not resume from a checkpoint "
            "(--resume): a terrain seed file is only defined against the "
            "occupancy a previous leg actually had, so a fresh run refuses it "
            "instead of applying it to a just-drawn curriculum (Decision 7)."
        )


def _validate_occupancy_entry(value: Any, path: str) -> int:
    """One strict nonnegative-integer occupancy cell. Nothing is coerced.

    Fractions, negative fractions, booleans and numeric strings are rejected
    rather than narrowed by ``int()`` -- ``int(4.9) == 4`` and ``int("2") == 2``
    would otherwise silently rewrite the population the seed file recorded.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{path} occupancy values must be integers, got {value!r} "
            f"({type(value).__name__}); fractions, numeric strings and booleans are rejected"
        )
    if value < 0:
        raise ValueError(f"{path} occupancy values cannot be negative, got {value}")
    return value


def validate_occupancy(occupancy: Any, *, label: str = "curriculum seed") -> None:
    """Strictly validate one occupancy matrix's shape and entries (no coercion)."""
    if (
        not isinstance(occupancy, list)
        or not occupancy
        or any(not isinstance(row, list) or not row for row in occupancy)
    ):
        raise ValueError(f"{label} needs a non-empty occupancy matrix")
    width = len(occupancy[0])
    if any(len(row) != width for row in occupancy):
        raise ValueError(f"{label} occupancy must be rectangular")
    for row_index, row in enumerate(occupancy):
        for column_index, value in enumerate(row):
            _validate_occupancy_entry(
                value, f"{label} occupancy[{row_index}][{column_index}]"
            )
    if sum(sum(row) for row in occupancy) <= 0:
        raise ValueError(f"{label} occupancy has no population")


def load_curriculum_seed(path: str | Path) -> dict[str, Any]:
    """Parse one seed file and refuse anything malformed or unversioned."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"curriculum seed {path} must be a JSON object")
    if raw.get("schema_version") != SEED_SCHEMA_VERSION:
        raise ValueError(
            f"curriculum seed {path} has schema_version {raw.get('schema_version')!r}, "
            f"expected {SEED_SCHEMA_VERSION!r}"
        )
    validate_occupancy(raw.get("occupancy"), label=f"curriculum seed {path}")
    source = raw.get("source")
    if not isinstance(source, dict) or not source.get("kind"):
        raise ValueError(
            f"curriculum seed {path} must record which source produced it "
            "(sidecar or fallback)"
        )
    raw["path"] = str(path)
    return raw


def occupancy_assignments(
    occupancy: list[list[int]], num_envs: int
) -> tuple[list[int], list[int]]:
    """Expand one occupancy matrix into per-env ``(level, type)`` lists.

    Environments fill the grid row-major, cell by cell, so the same occupancy
    always yields the same assignment. Entries pass the same strict
    nonnegative-integer validation the loader uses -- direct callers of this
    function (the startup relocation validates here before mutating anything)
    get the identical fail-closed behavior. A total that does not equal the
    live env count raises instead of resampling.
    """
    validate_occupancy(occupancy)
    levels: list[int] = []
    types: list[int] = []
    for row_index, row in enumerate(occupancy):
        for column_index, count in enumerate(row):
            levels.extend([row_index] * count)
            types.extend([column_index] * count)
    if len(levels) != num_envs:
        raise RuntimeError(
            f"curriculum seed occupancy totals {len(levels)} envs but this run has "
            f"{num_envs}; refusing to resample silently"
        )
    return levels, types


def _terrain_manager(env: Any) -> Any:
    """The mjlab terrain behind whatever wrapper the caller handed over."""
    underlying = env
    seen: set[int] = set()
    while underlying is not None and id(underlying) not in seen:
        if hasattr(underlying, "scene") and hasattr(underlying.scene, "terrain"):
            return underlying.scene.terrain
        seen.add(id(underlying))
        underlying = getattr(underlying, "env", None) or getattr(
            underlying, "unwrapped", None
        )
    raise RuntimeError("curriculum seeding found no terrain manager on the environment")


def apply_curriculum_seed(env: Any, seed: dict[str, Any]) -> str:
    """Write the recorded distribution into a built env; return one log line.

    This rewrites terrain levels, types and ``env_origins`` only -- it never
    moves the robots. On a seeded resume, pair it with
    ``trudi.runs.startup.apply_seeded_startup``, which applies the seed and
    then runs a curriculum-suppressed reset so the robots are placed on the
    seeded tiles before the first rollout. Why the suppression is load-bearing:
    mjlab's ``_reset_idx`` computes the curriculum term *before* placement
    (``manager_based_rl_env.py:489–492``), so an unsuppressed administrative
    reset after seeding evaluates the robots' stale root positions against the
    freshly seeded origins. Displacement is then a tile offset, not zero, so
    the term can promote or demote erroneously. (The label-only W-0i resume
    showed the same stale-root evaluation at its first real episode ends: mean
    distances of 13.1/58.1 m.) A terrain without
    ``terrain_origins`` has no per-cell origins to derive (non-curriculum
    setups) and is a no-op.
    """
    terrain = _terrain_manager(env)
    levels_t = getattr(terrain, "terrain_levels", None)
    types_t = getattr(terrain, "terrain_types", None)
    env_origins = getattr(terrain, "env_origins", None)
    if (
        not isinstance(levels_t, torch.Tensor)
        or not isinstance(types_t, torch.Tensor)
        or not isinstance(env_origins, torch.Tensor)
    ):
        raise RuntimeError(
            "curriculum seeding requires tensor terrain_levels, terrain_types, and env_origins"
        )
    num_envs = int(levels_t.numel())
    levels, types = occupancy_assignments(seed["occupancy"], num_envs)
    origins = getattr(terrain, "terrain_origins", None)
    if origins is None:
        return (
            "curriculum seed not applied: the terrain carries no terrain_origins, "
            "so there is no per-cell origin to derive"
        )
    num_rows, num_columns = int(origins.shape[0]), int(origins.shape[1])
    if max(levels) >= num_rows or min(levels) < 0:
        raise RuntimeError(
            f"curriculum seed levels exceed the terrain grid of {num_rows} rows"
        )
    if max(types) >= num_columns or min(types) < 0:
        raise RuntimeError(
            f"curriculum seed types exceed the terrain grid of {num_columns} columns"
        )
    level_tensor = torch.as_tensor(levels, device=levels_t.device, dtype=torch.long)
    type_tensor = torch.as_tensor(types, device=types_t.device, dtype=torch.long)
    levels_t.copy_(level_tensor.to(levels_t.dtype))
    types_t.copy_(type_tensor.to(types_t.dtype))
    env_origins[:] = origins[level_tensor, type_tensor]
    source = seed["source"]
    row_counts = [sum(int(value) for value in row) for row in seed["occupancy"]]
    return (
        f"curriculum seed applied: {num_envs} envs, occupancy total {num_envs}, "
        f"row counts {row_counts}, grid {num_rows}x{num_columns}, "
        f"source kind {source.get('kind')!r}, schema {seed['schema_version']}, "
        f"seed file {seed.get('path', 'unrecorded')}"
    )


def maybe_apply_from_environment(
    env: Any, environ: dict[str, str] | None = None
) -> str | None:
    """Apply the knob-selected seed file, or return None when the knob is unset."""
    environ = os.environ if environ is None else environ
    path = environ.get(KNOB)
    if not path:
        return None
    return apply_curriculum_seed(env, load_curriculum_seed(path))


__all__ = [
    "SeedWithoutResumeError",
    "refuse_seed_without_resume",
    "validate_occupancy",
    "load_curriculum_seed",
    "occupancy_assignments",
    "apply_curriculum_seed",
    "maybe_apply_from_environment",
]
