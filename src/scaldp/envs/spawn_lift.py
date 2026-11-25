"""Waves spawn rule ``waves_surface_lift_v1``: geometry and its applications.
Scope: The rule record, heightfield surface lookup, footprint lift, and the
training-reset application (H-E155); the evaluator's scored and every-reset
hooks live in eval.protocols.spawn.
Non-goals: No terrain generation, no mjlab or submodule changes, no reward,
observation, trainer, logging or checkpoint work.
Shapes: Footprint offsets are (x, y) metres; lifts are per-environment metres;
record() returns a JSON-serialisable rule/counter dict.
Dtype/device: Heights are Python floats; the lift writes through the robot's
root-pose writer in simulator dtype on the environment's device.
RNG: No random draws; the lift reads the reset's written pose and the terrain's
env_origins and never resamples.
Gradients: Surface lookup and the lift add no learner graph.
State identity: env._reset_idx is wrapped once, in place; the native reset body
is called unchanged and the module never closes or rebuilds an environment.
Configuration: The training application is opt-in through ``terrain.spawn_lift:
true`` on the run config; absent or false installs nothing and every existing
run stays reproducible. Scope strings distinguish a lifted record from a
scored-reset or every-reset record.

mjlab's wave generator puts the tile origin at z = 0 whatever the surface does
(``mjlab/terrains/heightfield_terrains.py:628``), so the Go2's native reset --
root 0.32 m above that origin after a xy jitter -- can start with legs inside
the heightfield on upper waves rows, and ``illegal_contact`` ends the episode
at step 1 (H-E153, H-E155, H-E157). The rule reads the tile's heightfield under
a disc around each waves env's own spawn xy and, where the highest point there
sits above the tile origin, lifts the root by the difference: the robot keeps
the clearance it would have on flat ground. It never lowers a spawn and never
touches a non-waves environment.

The geometry below is the single owner; nothing forks it. Two applications
wrap it with their own scope: the evaluator's scored and every-reset hooks
(``scaldp/eval/protocols/spawn.py``, H-E157/H-E158) and the training reset lift
(``TrainingWavesSpawnLift`` here, H-E155), which applies the same lift at every
training reset -- initial and auto-resets -- of the waves environments of a run
built with ``terrain.spawn_lift: true``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

SPAWN_RULE = {
    "id": "waves_surface_lift_v1",
    "families": ["waves"],
    "reference": "highest heightfield surface within footprint_radius_m of the spawn root xy",
    "footprint_radius_m": 0.25,
    "clearance": "native reset height above the tile origin (Go2 init_state z 0.32 m)",
    "direction": "lift only; a spawn is never lowered",
    "scope": "scored reset only; auto-resets, training terrain and mjlab untouched",
}

# Footprint sample offsets: centre plus rings at half and full radius. The Go2's
# feet sit about 0.19 m fore/aft and 0.14 m sideways of the root, inside 0.25 m.
_RINGS = ((0.5, 8), (1.0, 16))

TRAINING_SPAWN_LIFT_SCOPE = (
    "every training reset (initial and auto-resets) of the waves environments "
    "of a run built through build_run_env with terrain.spawn_lift; in-training "
    "evaluation, scored evaluation, qualitative media, playback and diagnostic "
    "environments keep native resets"
)


def footprint_offsets(radius: float) -> list[tuple[float, float]]:
    offsets = [(0.0, 0.0)]
    for fraction, count in _RINGS:
        offsets += [
            (
                fraction * radius * math.cos(2 * math.pi * k / count),
                fraction * radius * math.sin(2 * math.pi * k / count),
            )
            for k in range(count)
        ]
    return offsets


class HeightfieldSurface:
    """World-frame surface height of the compiled model's heightfield geoms.

    Terrain geoms are static, so one CPU kinematics pass places them. Heights
    interpolate bilinearly between the hfield's grid nodes; on the final suite
    this matches `mj_ray` within 1.2 mm under 195 spawn roots.
    """

    def __init__(self, model: Any):
        import mujoco
        import numpy as np

        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        self._fields = []
        for geom in range(model.ngeom):
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_HFIELD:
                continue
            if not np.allclose(data.geom_xmat[geom], np.eye(3).reshape(-1)):
                raise ValueError("spawn rule expects axis-aligned heightfield geoms")
            field = model.geom_dataid[geom]
            size_x, size_y, top, _ = (float(v) for v in model.hfield_size[field])
            rows, cols = int(model.hfield_nrow[field]), int(model.hfield_ncol[field])
            start = int(model.hfield_adr[field])
            elevation = np.asarray(
                model.hfield_data[start : start + rows * cols], dtype=float
            ).reshape(rows, cols)
            x, y, z = (float(v) for v in data.geom_xpos[geom])
            self._fields.append((x, y, z, size_x, size_y, top, elevation))

    def height(self, x: float, y: float) -> float | None:
        """Surface z at (x, y), or None off every heightfield."""
        import numpy as np

        for cx, cy, cz, size_x, size_y, top, elevation in self._fields:
            u, v = x - cx, y - cy
            if abs(u) > size_x or abs(v) > size_y:
                continue
            rows, cols = elevation.shape
            # MuJoCo: columns run along x, rows along y, both from the negative edge.
            c = (u + size_x) / (2 * size_x) * (cols - 1)
            r = (v + size_y) / (2 * size_y) * (rows - 1)
            c0, r0 = min(int(np.floor(c)), cols - 1), min(int(np.floor(r)), rows - 1)
            c1, r1 = min(c0 + 1, cols - 1), min(r0 + 1, rows - 1)
            fc, fr = c - c0, r - r0
            value = (
                elevation[r0, c0] * (1 - fc) * (1 - fr)
                + elevation[r0, c1] * fc * (1 - fr)
                + elevation[r1, c0] * (1 - fc) * fr
                + elevation[r1, c1] * fc * fr
            )
            return cz + float(value) * top
        return None


def spawn_lifts(
    surface: HeightfieldSurface,
    roots_xy: Sequence[tuple[float, float]],
    origins_z: Sequence[float],
    radius: float = SPAWN_RULE["footprint_radius_m"],
) -> list[float]:
    """Per-env lift in metres: highest footprint surface above the tile origin, or 0."""
    offsets = footprint_offsets(radius)
    lifts = []
    for (x, y), origin_z in zip(roots_xy, origins_z):
        heights = [surface.height(x + dx, y + dy) for dx, dy in offsets]
        heights = [h for h in heights if h is not None]
        if not heights:
            raise ValueError(f"waves spawn ({x:.3f}, {y:.3f}) lies off every heightfield")
        lifts.append(max(0.0, max(heights) - float(origin_z)))
    return lifts


def _lift_roots(env: Any, surface: HeightfieldSurface, ids: Any, origins_z) -> list[float]:
    """Write the rule's lift into the reset root poses of `ids`; return the lifts."""
    import torch

    robot = env.scene["robot"]
    # qpos holds the reset's written pose; xpos is stale until sim.forward().
    pose = robot.data.data.qpos[ids][:, robot.indexing.free_joint_q_adr].clone()
    lifts = spawn_lifts(surface, pose[:, :2].tolist(), origins_z)
    pose[:, 2] += torch.as_tensor(lifts, device=pose.device, dtype=pose.dtype)
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    return lifts


def spawn_lift_requested(config: Any) -> bool:
    """Read the opt-in field: true only for an explicit ``terrain.spawn_lift: true``."""
    terrain = (config or {}).get("terrain") or {}
    value = terrain.get("spawn_lift", False)
    if type(value) is not bool:
        raise ValueError(f"terrain.spawn_lift must be a boolean, got {value!r}")
    return value


def spawn_lift_rule() -> dict[str, Any]:
    """The rule record with the training scope substituted."""
    return dict(SPAWN_RULE, scope=TRAINING_SPAWN_LIFT_SCOPE)


def waves_columns(column_map: Any) -> list[int]:
    """Grid columns whose family is waves, from a recipe's column map."""
    columns = sorted(
        {int(entry.column) for entry in column_map if entry.family == "waves"}
    )
    if not columns:
        raise ValueError(
            "the mixed grid has no waves column; terrain.spawn_lift is a waves option"
        )
    return columns


class TrainingWavesSpawnLift:
    """Applies ``waves_surface_lift_v1`` at every reset of the waves environments.

    Same hook and ordering as the evaluator's ``EveryResetWavesSpawnLift``
    (H-E158): ``env_origins`` are read before the native reset runs (mjlab's
    reset writes the root over the origins as they stand when the reset starts),
    and the lift is written after the reset events, before mjlab's forward and
    observation pass.

    The waves subset of a reset is read the way the evaluator reads a batch's
    families (per reset, never frozen): from the terrain assignment the reset
    covers, against the fixed waves ``columns`` of the grid. Training keeps
    every environment's column, so this equals the construction-time split,
    but it follows the tile a reset actually names. ``columns=None`` is the
    waves-only grid, where every environment is a waves environment.
    """

    def __init__(self, env: Any, columns: Sequence[int] | None):
        import torch

        self.env = env
        self.columns = None if columns is None else sorted({int(c) for c in columns})
        if self.columns is not None and not self.columns:
            raise ValueError(
                "the training waves spawn lift needs at least one waves column"
            )
        self.surface = HeightfieldSurface(env.sim.mj_model)
        self.resets = 0
        self.lifted = 0
        self.max_lift_m = 0.0
        self._wave_columns = (
            None
            if self.columns is None
            else torch.as_tensor(self.columns, device=env.device, dtype=torch.long)
        )

    def install(self) -> None:
        """Wrap the env's ``_reset_idx`` for the rest of its life."""
        import torch

        env = self.env
        native_reset_idx = env._reset_idx
        wave_columns = self._wave_columns
        surface = self.surface

        def reset_idx(env_ids=None):
            if env_ids is None:
                env_ids = torch.arange(env.num_envs, device=env.device)
            requested = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
            # Auto-resets name the ended environments only; the lift owns the
            # waves subset of whatever this reset covers, by its terrain column.
            if wave_columns is None:
                selected = requested
            else:
                types = env.scene.terrain.terrain_types[requested]
                selected = requested[torch.isin(types, wave_columns)]
            origins_z = (
                env.scene.terrain.env_origins[selected, 2].tolist()
                if len(selected)
                else []
            )
            native_reset_idx(env_ids)
            if len(selected):
                lifts = _lift_roots(env, surface, selected, origins_z)
                self.resets += len(lifts)
                self.lifted += sum(lift > 0.0 for lift in lifts)
                self.max_lift_m = max([self.max_lift_m, *lifts])

        env._reset_idx = reset_idx

    def record(self) -> dict[str, Any]:
        return {
            "rule": spawn_lift_rule(),
            "waves_columns": self.columns,
            "resets": self.resets,
            "lifted_resets": self.lifted,
            "max_lift_m": self.max_lift_m,
        }


__all__ = [
    "SPAWN_RULE",
    "TRAINING_SPAWN_LIFT_SCOPE",
    "HeightfieldSurface",
    "TrainingWavesSpawnLift",
    "footprint_offsets",
    "spawn_lift_requested",
    "spawn_lift_rule",
    "spawn_lifts",
    "waves_columns",
]
