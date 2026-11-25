"""Evaluator application of the waves spawn rule (H-E157, H-E158).

mjlab's wave generator (`mjlab/terrains/heightfield_terrains.py:628`) puts the
tile origin at z = 0 whatever the surface does. The Go2 spawns 0.32 m above it,
so on waves rows 6 and 9 the crest under some spawn points sits up to 0.2 m
higher, the legs start inside the heightfield, and `illegal_contact` ends the
episode at step 1 (69-112 of 200 episodes per cell in the final campaign).

The rule `waves_surface_lift_v1` is owned with its geometry by
`scaldp/envs/spawn_lift.py`; this module re-exports it unchanged and applies it
at the evaluator's two hooks. The scored hook runs inside the evaluator's scored
reset only: it never lowers a spawn, never touches other families, auto-resets,
training terrain or mjlab. The one exception is the PPO reference evaluator,
which scores from native resets on a grid that changes tile at each reset; it
applies the same lift at every reset (`EveryResetWavesSpawnLift`, H-E158). Every
resolved mixed cell records `SPAWN_RULE` in its terrain exposure, so a cell
scored under it never shares a condition fingerprint with one scored without it.

The training-side application (every training reset, opt-in
`terrain.spawn_lift`) lives beside the geometry in
`scaldp/envs/spawn_lift.py` (H-E155).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

# Shared rule record and geometry: imported, never forked (H-E155).
from scaldp.envs.spawn_lift import (
    SPAWN_RULE,
    HeightfieldSurface,
    _lift_roots,
    footprint_offsets,
    spawn_lifts,
)


class WavesSpawnLift:
    """Applies `SPAWN_RULE` to one MixedRuntime batch at its scored reset."""

    def __init__(self, env: Any, families: Sequence[str]):
        self.env = env
        self.env_ids = [
            i for i, family in enumerate(families) if family in SPAWN_RULE["families"]
        ]
        self.surface = HeightfieldSurface(env.sim.mj_model) if self.env_ids else None
        self.lifts = [0.0] * len(families)

    def apply(self) -> None:
        """Lift the reset's root poses; call after the reset events, before forward."""
        if not self.env_ids:
            return
        import torch

        ids = torch.as_tensor(self.env_ids, device=self.env.device, dtype=torch.long)
        origins = self.env.scene.terrain.env_origins[ids]
        lifts = _lift_roots(self.env, self.surface, ids, origins[:, 2].tolist())
        for env_id, lift in zip(self.env_ids, lifts):
            self.lifts[env_id] = lift


# The PPO reference evaluator (scripts/eval_ppo_reference.py) scores one episode
# per env from a native reset, and its play grid draws a new tile at every reset,
# so the scored-reset hook above never reaches it (H-E158). Same lift, own scope.
EVERY_RESET_SCOPE = (
    "every reset of a waves-only task, auto-resets included "
    "(scripts/eval_ppo_reference.py, H-E158); training terrain and mjlab untouched"
)


class EveryResetWavesSpawnLift:
    """Applies `SPAWN_RULE`'s lift at every reset of a waves-only mjlab env.

    `reset_base` places the root over `env_origins` as they stand when the reset
    starts; the play grid's `randomize_terrain` then moves `env_origins` to the
    next tile. The origins are therefore read before the native reset runs.
    """

    def __init__(self, env: Any):
        self.env = env
        self.surface = HeightfieldSurface(env.sim.mj_model)
        self.resets = 0
        self.lifted = 0
        self.max_lift_m = 0.0

    def install(self) -> None:
        """Wrap the env's `_reset_idx` for the rest of its life."""
        import torch

        native_reset_idx = self.env._reset_idx

        def reset_idx(env_ids=None):
            if env_ids is None:
                env_ids = torch.arange(self.env.num_envs, device=self.env.device)
            ids = torch.as_tensor(env_ids, device=self.env.device, dtype=torch.long)
            origins_z = self.env.scene.terrain.env_origins[ids, 2].tolist()
            native_reset_idx(env_ids)
            # After the reset events, before mjlab's forward and observation pass.
            lifts = _lift_roots(self.env, self.surface, ids, origins_z)
            self.resets += len(lifts)
            self.lifted += sum(lift > 0.0 for lift in lifts)
            self.max_lift_m = max([self.max_lift_m, *lifts])

        self.env._reset_idx = reset_idx

    def record(self) -> dict[str, Any]:
        return {
            "rule": dict(SPAWN_RULE, scope=EVERY_RESET_SCOPE),
            "resets": self.resets,
            "lifted_resets": self.lifted,
            "max_lift_m": self.max_lift_m,
        }
