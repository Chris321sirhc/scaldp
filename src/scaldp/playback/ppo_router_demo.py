"""Shared contracts for the bounded PPO visualization demonstrations.

The module deliberately keeps its manifest and terrain-mapping helpers free of
the simulator and torch imports.  That makes alias, provenance, and oracle-grid
tests runnable on the host while the rollout-facing helpers remain usable from
inside the sim container.

The terrain-mapping half now LIVES in :mod:`trudi.envs.terrain` and is re-exported
below.  It moved because ``trudi/`` cannot import from ``scripts/`` and the oracle
student trainer needs the same position -> family mapping this demo uses; there is
still exactly one implementation, which is what
``unitree_rl_mjlab/src/tasks/velocity/mdp/routing.py``'s docstring requires.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# R9 retained: scaldp.supervision.manifests.DEFAULT_TEACHER_MANIFEST,
# scaldp.supervision.manifests.RETIRED_TEACHER_MANIFEST, scaldp.supervision.manifests.ManifestError,
# scaldp.supervision.manifests.canonical_family, scaldp.supervision.manifests.load_manifest,
# scaldp.supervision.manifests.teacher_records only. Playback may read and verify this manifest
# only. Never load a teacher, trainer or managed evaluator through this reader edge, or import runs
# lifecycle.
from scaldp.supervision.manifests import (  # noqa: E402
    DEFAULT_TEACHER_MANIFEST,
    RETIRED_TEACHER_MANIFEST,
    ManifestError as _ManifestError,
    canonical_family,
    load_manifest as _load_manifest,
    teacher_records,
)

# The grid geometry and the position -> family mapping moved into the library so the
# student trainer can reuse them (trudi/ cannot import from scripts/). They are
# re-exported here unchanged -- these are the same objects, not a second copy. See
# trudi/terrain_grid.py, which is stdlib-only for exactly this import to stay safe.
from scaldp.envs.terrain import (  # noqa: E402,F401
    OutOfGridError,
    Tile,
    TerrainColumn,
    _proportion,
    build_column_map,
    family_for_subterrain,
    tile_from_world_position,
)


CONTRACT = {
    "actor_observation_dim": 285,
    "critic_observation_dim": 300,
    "action_dim": 29,
    "control_frequency_hz": 50,
}
FAMILIES = ("stairs", "slopes", "rough", "waves")
# The live aliases, repointed 2026-08-18 (D27) at configs/karam_specialists/artifacts.json.
# The "-spec" suffix parallels the retired "-ft": it says WHICH set the alias names, and it
# keeps the bare family names free for the local run aliases of scripts/view.py --family
# rsl, where `rough` already means "the local rough training run" and must keep meaning that.
SPECIALIST_ALIASES = tuple(f"{family}-spec" for family in FAMILIES)
# The retired wave_transfer aliases. They still resolve, but only against the retired
# manifest and only when it is opened deliberately (allow_retired=True), so the historical
# PV1-PV3 recordings stay reproducible without the demo defaulting to superseded weights.
LEGACY_SPECIALIST_ALIASES = ("stairs-ft", "slopes-ft", "roughonly-ft", "waves-ft")
LEGACY_ALIASES = LEGACY_SPECIALIST_ALIASES + ("teacher-v2",)
ALL_ALIASES = SPECIALIST_ALIASES + LEGACY_ALIASES
FAMILY_ALIASES = {family: f"{family}-spec" for family in FAMILIES}


@dataclass(frozen=True)
class PpoAlias:
    alias: str
    role: str
    family: str | None
    task_id: str
    checkpoint: str
    sha256: str
    container_checkpoint: str

    @property
    def relative_checkpoint(self) -> str:
        """The path below the artifact root, whichever root this manifest uses."""
        return self.checkpoint


class ManifestError(ValueError):
    """Raised when a supplied artifact cannot be trusted or reconstructed."""


class OraclePpoDispatcher:
    """Batched, hard-switching dispatcher for frozen PPO specialist actors.

    The class does not inspect terrain labels stored by the simulator.  It
    resolves every route from the robot's current world position, which is the
    distinction that makes the oracle useful after the robot walks away from
    its spawn column.
    """

    def __init__(
        self,
        teacher_router: Any,
        column_map: Sequence[TerrainColumn],
        *,
        num_rows: int,
        num_cols: int,
        size_x: float,
        size_y: float,
        action_dim: int = CONTRACT["action_dim"],
    ) -> None:
        if len(column_map) != num_cols:
            raise ValueError("column map length must equal num_cols")
        if tuple(item.column for item in column_map) != tuple(range(num_cols)):
            raise ValueError("column map must contain every column in order")
        if set(getattr(teacher_router, "teachers", {})) != set(FAMILIES):
            raise ValueError(
                "teacher router must contain exactly the four PPO families"
            )
        self.teacher_router = teacher_router
        self.column_map = tuple(column_map)
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.size_x = size_x
        self.size_y = size_y
        self.action_dim = action_dim
        self.route: list[str | None] = []
        self.tile: list[Tile | None] = []
        self.route_alias: list[str | None] = []
        self.switch_count = 0
        self.step_count = 0
        self.route_log: list[dict[str, Any]] = []
        self.stop_requested = False
        self.stop_reason: str | None = None

    @staticmethod
    def _actor_observation(observation: Any) -> Any:
        import torch

        if isinstance(observation, torch.Tensor):
            return observation
        try:
            return observation["actor"]
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError(
                "policy observation must be a tensor or contain an 'actor' group"
            ) from error

    def __call__(self, observation: Any, root_positions: Any) -> Any:
        import torch

        actor_observation = self._actor_observation(observation)
        if (
            actor_observation.ndim != 2
            or actor_observation.shape[1] != CONTRACT["actor_observation_dim"]
        ):
            raise ValueError(
                f"actor observation must be (num_envs, 285), got {tuple(actor_observation.shape)}"
            )
        if root_positions.ndim != 2 or root_positions.shape != (
            actor_observation.shape[0],
            2,
        ):
            raise ValueError(
                f"root_positions must be (num_envs, 2), got {tuple(root_positions.shape)}"
            )
        if not torch.isfinite(actor_observation).all():
            raise FloatingPointError("non-finite actor observation")

        count = actor_observation.shape[0]
        actions = torch.zeros(
            (count, self.action_dim),
            dtype=actor_observation.dtype,
            device=actor_observation.device,
        )
        families: list[str] = []
        tiles: list[Tile] = []
        try:
            for index in range(count):
                tile = tile_from_world_position(
                    float(root_positions[index, 0].item()),
                    float(root_positions[index, 1].item()),
                    num_rows=self.num_rows,
                    num_cols=self.num_cols,
                    size_x=self.size_x,
                    size_y=self.size_y,
                )
                tiles.append(tile)
                families.append(self.column_map[tile.col].family)
        except OutOfGridError as error:
            self.stop_requested = True
            self.stop_reason = str(error)
            self.step_count += 1
            return actions

        for family in FAMILIES:
            selected_indices = [
                index for index, item in enumerate(families) if item == family
            ]
            if not selected_indices:
                continue
            selected = actor_observation[selected_indices]
            actor = self.teacher_router.teachers[family]
            with torch.inference_mode():
                result = actor(selected)
            if not isinstance(result, torch.Tensor):
                result = torch.as_tensor(
                    result, device=actions.device, dtype=actions.dtype
                )
            if result.shape != (len(selected_indices), self.action_dim):
                raise ValueError(
                    f"{family} PPO actor returned {tuple(result.shape)}, "
                    f"expected {(len(selected_indices), self.action_dim)}"
                )
            if not torch.isfinite(result).all():
                raise FloatingPointError(f"non-finite action from {family} PPO actor")
            actions[selected_indices] = result

        if len(self.route) != count:
            self.route = [None] * count
            self.tile = [None] * count
            self.route_alias = [None] * count
        for index, (family, tile) in enumerate(zip(families, tiles)):
            previous = self.route[index]
            switched = previous is not None and previous != family
            if switched:
                self.switch_count += 1
            self.route[index] = family
            self.tile[index] = tile
            self.route_alias[index] = FAMILY_ALIASES[family]
            self.route_log.append(
                {
                    "step": self.step_count,
                    "env_index": index,
                    "family": family,
                    "policy_alias": FAMILY_ALIASES[family],
                    "row": tile.row,
                    "col": tile.col,
                    "switched": switched,
                }
            )
        self.step_count += 1
        return actions


KNOWN_ARTIFACT_ROOTS = ("artifacts/karam_specialists", "artifacts/trudi")


def load_manifest(
    path: str | Path, *, allow_retired: bool | None = None
) -> dict[str, Any]:
    """Load either teacher manifest, checking the locked observation contract.

    `allow_retired` defaults to whether `path` names the retired manifest, so an explicit
    request for the historical set is honoured while `configs/trudi/artifacts.json` never
    becomes a silent default. Contract keys are checked as a SUBSET: the live manifest
    carries provenance fields (`verified_on`, `verified_how`) alongside the three dims.
    """
    if allow_retired is None:
        allow_retired = Path(path).as_posix().endswith(RETIRED_TEACHER_MANIFEST)
    try:
        manifest = _load_manifest(path, allow_retired=allow_retired)
    except _ManifestError as error:
        raise ManifestError(str(error)) from error
    contract = manifest.get("contract") or {}
    actual = {key: contract.get(key) for key in CONTRACT}
    if actual != CONTRACT:
        raise ManifestError(f"manifest contract is {actual!r}, expected {CONTRACT!r}")
    root = manifest.get("artifact_root")
    if root not in KNOWN_ARTIFACT_ROOTS:
        raise ManifestError(f"unexpected PPO artifact root in manifest: {root!r}")
    return manifest


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def alias_family(alias: str) -> str | None:
    """The terrain family an alias names, or None for the generalist reference."""
    if alias == "teacher-v2":
        return None
    bare = alias
    for suffix in ("-spec", "-ft"):
        if bare.endswith(suffix):
            bare = bare[: -len(suffix)]
            break
    family = canonical_family(bare)
    if family not in FAMILIES:
        raise ManifestError(
            f"unknown PPO alias: {alias}; expected one of {ALL_ALIASES}"
        )
    return family


def resolve_ppo_alias(
    alias: str,
    manifest: Mapping[str, Any],
    *,
    artifact_root: str | None = None,
) -> PpoAlias:
    root = artifact_root or str(manifest["artifact_root"])
    family = alias_family(alias)

    if family is None:
        # `teacher-v2` is the retired manifest's un-routed reference baseline. It has no
        # counterpart in the live specialist set, and carries no task_id of its own.
        references = manifest.get("references") or {}
        if "teacher_v2" not in references:
            raise ManifestError(
                f"alias {alias!r} exists only in {RETIRED_TEACHER_MANIFEST}; "
                "the live specialist set has no generalist reference"
            )
        entry = references["teacher_v2"]
        return PpoAlias(
            alias=alias,
            role="generalist_reference",
            family=None,
            task_id="Unitree-G1-Rough",
            checkpoint=str(entry["path"]),
            sha256=str(entry["sha256"]),
            container_checkpoint=f"{root}/{entry['path']}",
        )

    records = teacher_records(manifest)
    if family not in records:
        raise ManifestError(f"manifest has no specialist for family {family!r}")
    record = records[family]
    return PpoAlias(
        alias=alias,
        role="specialist",
        family=family,
        task_id=record.task_id,
        checkpoint=record.relative_path,
        sha256=record.sha256,
        container_checkpoint=record.container_checkpoint,
    )


def verify_alias_checkpoint(
    manifest_path: str | Path,
    repo_root: str | Path,
    alias: str,
    *,
    allow_retired: bool | None = None,
) -> PpoAlias:
    manifest = load_manifest(manifest_path, allow_retired=allow_retired)
    resolved = resolve_ppo_alias(alias, manifest)
    path = Path(repo_root) / resolved.container_checkpoint
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != resolved.sha256:
        raise ManifestError(
            f"SHA-256 mismatch for {path}: {actual} (expected {resolved.sha256})"
        )
    return resolved


def iter_aliases() -> Iterable[str]:
    return ALL_ALIASES


def terrain_fingerprint(
    *,
    size: Sequence[float],
    border_width: float,
    num_rows: int,
    num_cols: int,
    curriculum: bool,
    seed: int | None,
    sub_terrains: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Return a stable fingerprint of the terrain choices relevant to playback."""
    payload = {
        "size": [float(value) for value in size],
        "border_width": float(border_width),
        "num_rows": int(num_rows),
        "num_cols": int(num_cols),
        "curriculum": bool(curriculum),
        "seed": seed,
        "sub_terrains": [
            {"name": name, "proportion": _proportion(value)}
            for name, value in sub_terrains.items()
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), payload


def git_commit(path: str | Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _resolve_command(args: argparse.Namespace) -> int:
    manifest_path = Path(args.repo_root) / args.manifest
    resolved = verify_alias_checkpoint(manifest_path, args.repo_root, args.alias)
    print(
        "\t".join(
            (
                resolved.task_id,
                resolved.relative_checkpoint,
                resolved.sha256,
                resolved.container_checkpoint,
            )
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    resolve = subparsers.add_parser("resolve-alias")
    resolve.add_argument("alias", choices=ALL_ALIASES)
    resolve.add_argument("--repo-root", required=True, type=Path)
    resolve.add_argument(
        "--manifest",
        default=DEFAULT_TEACHER_MANIFEST,
        help=(
            "teacher manifest, repo-root relative. Defaults to the live specialist set; "
            f"pass {RETIRED_TEACHER_MANIFEST} to resolve the retired wave_transfer aliases"
        ),
    )
    resolve.set_defaults(handler=_resolve_command)
    args = parser.parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
