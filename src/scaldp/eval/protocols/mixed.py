"""Suite-owned terrain recipes and starts, independent of actor/trainer classes.

A rebuilt subset removes geometry. A start-family slice keeps the entire mixed
world and selects starts only. Reporting filters do neither and are not protocols.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import replace

from .native import NativeRuntime, build_native_config, facts
from .spawn import SPAWN_RULE, WavesSpawnLift
from ..interfaces import StepSnapshot, plan_batches

PROTOCOLS = ("mixed_grid_v1", "terrain_subset_v1")


def apply_terrain_recipe(cfg, cell):
    """Configure the existing generator; no env, checkpoint or KD settings."""
    from scaldp.supervision.manifests import CANONICAL_FAMILIES
    from scaldp.envs.mixed_recipe import (
        configure_mixed_family_terrain,
        restrict_sub_terrains,
    )
    from scaldp.envs.mixed_recipe import MIXED_FAMILY_MIN_NCONMAX
    from scaldp.envs.stratified import stratified_difficulty_band
    from scaldp.envs.terrain import family_for_subterrain
    from ..spec import TERRAIN_FAMILIES

    if tuple(CANONICAL_FAMILIES) != TERRAIN_FAMILIES:
        raise ValueError("terrain family registry drift")
    c = cell.condition
    if c.protocol not in PROTOCOLS or c.terrain is None or cell.row is None:
        raise ValueError("mixed/subset recipe and row required")
    generator = cfg.scene.terrain.terrain_generator
    if c.factory_profile == "go2-g1cmd-fwdscan-mixed-v1" and cell.policy.observation_profile == "scan":
        from mjlab.tasks.registry import load_env_cfg

        # FwdScan Rough is a specialist registration. The suite owns a mixed
        # world, so select terrain definitions from the native mixed base.
        mixed = load_env_cfg("Unitree-Go2-Rough-G1Cmd", play=True)
        generator.sub_terrains = copy.deepcopy(mixed.scene.terrain.terrain_generator.sub_terrains)
    recipe = c.terrain
    families = tuple(recipe["families"])
    # Always select the declared families, even when the teacher-domain
    # restriction is false (that switch retains e.g. flat rough geometry).
    generator.sub_terrains = {
        name: value
        for name, value in generator.sub_terrains.items()
        if family_for_subterrain(name) in families
    }
    if c.protocol == "terrain_subset_v1":
        generator.sub_terrains = restrict_sub_terrains(generator.sub_terrains, families)
        band = stratified_difficulty_band(cell.row, generator.difficulty_range)
        # One physical row samples the selected training stratum. It is not the
        # source task's native single-family play distribution.
        num_rows, num_cols, axis = 1, generator.num_cols, band
        allocation, restricted = "proportional", True
    else:
        num_rows, num_cols = recipe["num_rows"], recipe["num_cols"]
        axis = recipe["difficulty_range"]
        allocation, restricted = (
            recipe["family_allocation"],
            recipe["restrict_to_teacher_subterrains"],
        )
    columns = configure_mixed_family_terrain(
        generator,
        families=families,
        num_rows=num_rows,
        num_cols=num_cols,
        seed=c.seeds["terrain"],
        difficulty_range=axis,
        family_allocation=allocation,
        restrict_to_teacher_subterrains=restricted,
    )
    if {entry.family for entry in columns} != set(families):
        raise ValueError("column allocation differs from declared families")
    cfg.sim.nconmax = (
        MIXED_FAMILY_MIN_NCONMAX
        if c.factory_profile == "go2-g1cmd-fwdscan-mixed-v1"
        else max(cfg.sim.nconmax or 0, MIXED_FAMILY_MIN_NCONMAX)
    )
    # The play event changes env_origins after reset_base. Fixed evaluation
    # starts must survive reset and remain the starts reported by the protocol.
    cfg.events.pop("randomize_terrain", None)
    cfg.curriculum = {}
    profile = c.observation_profiles[cell.policy.observation_profile]
    if profile.get("diagnostic_teacher") in {"scan_actor", "fwdscan_actor"}:
        from scaldp.envs.recipe import configure_scan_teacher_input

        configure_scan_teacher_input(
            cfg,
            "Unitree-Go2-Rough-G1Cmd-FwdScan"
            if profile["diagnostic_teacher"] == "fwdscan_actor"
            else "Unitree-Go2-Rough-G1Cmd",
        )
    return columns


def build_mixed_config(cell):
    base = replace(
        cell,
        condition=replace(cell.condition, protocol="plain_episode_v1", terrain=None),
        row=None,
    )
    cfg = build_native_config(base)
    apply_terrain_recipe(cfg, cell)
    return cfg


def exposure_facts(cfg, cell):
    """Deterministic global starts, including final partial batches and weights."""
    from scaldp.envs.terrain import build_column_map
    from scaldp.training_eval.routed_stratified import (
        row_tile_assignment,
        episode_stamps,
    )

    generator = cfg.scene.terrain.terrain_generator
    columns = build_column_map(generator.sub_terrains, generator.num_cols)
    start_family = cell.condition.terrain.get("start_family")
    eligible = [
        entry.column
        for entry in columns
        if start_family is None or entry.family == start_family
    ]
    row = cell.row if cell.condition.protocol == "mixed_grid_v1" else 0
    # Reuse the existing round-robin coverage/refusal rule on the eligible grid.
    rows, selected = row_tile_assignment(
        row, cell.episodes, generator.num_rows, len(eligible)
    )
    selected = [eligible[index] for index in selected]
    stamps = episode_stamps(columns, rows, selected)
    counts = Counter(stamps["family"])
    column_counts = Counter(selected)
    family_columns = Counter(entry.family for entry in columns)
    families = tuple(cell.condition.terrain["families"])
    return {
        "semantics": "mixed_grid_start_subset"
        if start_family
        else (
            "rebuilt_terrain_subset"
            if cell.condition.protocol == "terrain_subset_v1"
            else "mixed_grid"
        ),
        "reporting_filter": None,
        "declared_recipe": facts(cell.condition.terrain),
        "stratum": cell.row,
        "generator": facts(generator),
        "column_map": facts(columns),
        "oracle_families": families,
        "column_family_counts": dict(family_columns),
        "column_family_weights": {
            family: family_columns[family] / len(columns) for family in families
        },
        "column_trial_counts": {
            str(entry.column): column_counts[entry.column] for entry in columns
        },
        "column_trial_weights": {
            str(entry.column): column_counts[entry.column] / cell.episodes
            for entry in columns
        },
        "family_trial_counts": {family: counts[family] for family in families},
        "family_trial_weights": {
            family: counts[family] / cell.episodes for family in families
        },
        "starts": stamps,
        "batches": [
            {
                "batch_index": batch.batch_index,
                "start_trial_id": batch.start_trial_id,
                "env_seed": batch.env_seed,
                "starts": {
                    key: value[
                        batch.start_trial_id : batch.start_trial_id + batch.num_envs
                    ]
                    for key, value in stamps.items()
                },
            }
            for batch in plan_batches(cell)
        ],
        "held_out_status": "unknown; requires recorded training terrain coverage",
        "start_stamp_status": "planned; runtime verifies assigned tiles after reset and records initial root position",
        # Part of the condition identity: cells scored before and after the
        # waves spawn fix (H-E157) never share a fingerprint.
        "spawn_rule": copy.deepcopy(SPAWN_RULE),
    }


class MixedRuntime:
    """Native E3 snapshots plus pinned starts and position-based oracle inputs."""

    def __init__(self, *args, exposure, batch_starts, **kwargs):
        # Preserve NativeRuntime's exact pre-construction recipe check.
        self.native = NativeRuntime(*args, **kwargs)
        self.env = self.native.env
        self.num_envs = self.native.num_envs
        self.task_id = self.native.task_id
        self.task_spec = self.native.task_spec
        try:
            from scaldp.envs.oracle_labels import OracleTerrainLabels
            from scaldp.envs.terrain import TerrainColumn

            generator = self.env.cfg.scene.terrain.terrain_generator
            expected_generator = exposure["generator"]["fields"]
            if (
                generator.num_rows != expected_generator["num_rows"]
                or generator.num_cols != expected_generator["num_cols"]
                or tuple(generator.size) != tuple(expected_generator["size"])
                or tuple(self.env.scene.terrain.terrain_origins.shape[:2])
                != (expected_generator["num_rows"], expected_generator["num_cols"])
            ):
                raise ValueError("actual terrain grid differs from planned geometry")
            columns = tuple(
                TerrainColumn(**entry["fields"]) for entry in exposure["column_map"]
            )
            self.oracle = OracleTerrainLabels(
                columns,
                families=exposure["oracle_families"],
                num_rows=generator.num_rows,
                num_cols=generator.num_cols,
                size_x=generator.size[0],
                size_y=generator.size[1],
            )
            self.starts = copy.deepcopy(batch_starts)
            self._start_snapshot = {}
            # Records resolved before the rule existed carry no spawn_rule and
            # replay the old reset unchanged.
            self._spawn_rule = exposure.get("spawn_rule")
            if self._spawn_rule not in (None, SPAWN_RULE):
                raise ValueError("unknown evaluator spawn rule")
        except BaseException:
            self.env.close()
            raise

    def reset(self, seed):
        from scaldp.envs.mjlab import _pin_terrain_tiles

        _pin_terrain_tiles(
            self.env, self.starts["terrain_row"], self.starts["terrain_column"]
        )
        lift = None
        if self._spawn_rule is not None:
            lift = WavesSpawnLift(self.env, self.starts["family"])
        if lift is not None and lift.env_ids:
            native_reset_idx = self.env._reset_idx

            def reset_idx(env_ids=None):
                # The lift lands after the reset events and before mjlab's
                # forward, sense and observation pass, so the first observation
                # (depth included) already sees the lifted robot.
                native_reset_idx(env_ids)
                lift.apply()

            self.env._reset_idx = reset_idx
        try:
            observation = self.native.reset(seed)
        finally:
            if lift is not None and lift.env_ids:
                del self.env._reset_idx  # auto-resets keep mjlab's own reset
        terrain = self.env.scene.terrain
        if terrain.terrain_levels.tolist() != list(
            self.starts["terrain_row"]
        ) or terrain.terrain_types.tolist() != list(self.starts["terrain_column"]):
            raise ValueError("actual start tiles differ from planned assignment")
        root = self.env.scene["robot"].data.root_link_pos_w
        self._start_snapshot = {
            "start_" + key: tuple(value) for key, value in self.starts.items()
        }
        self._start_snapshot.update(
            {
                f"start_root_{axis}": root[:, i].detach().clone()
                for i, axis in enumerate(("x", "y", "z"))
            }
        )
        if lift is not None:
            self._start_snapshot["start_spawn_lift_m"] = tuple(lift.lifts)
        return observation

    def snapshot(self):
        snap = self.native.snapshot()
        return StepSnapshot({**snap.values, **self._start_snapshot})

    def step(self, actions):
        result = self.native.step(actions)
        return replace(
            result,
            snapshot=StepSnapshot({**result.snapshot.values, **self._start_snapshot}),
        )

    def close(self):
        self.native.close()

    def diagnostic_teacher_observation(self):
        return self.native.diagnostic_teacher_observation()

    def actor_inputs(self, required_capabilities):
        if set(required_capabilities) - {"oracle_labels"}:
            raise ValueError("unavailable actor capability")
        if not required_capabilities:
            return {}
        labels = self.oracle.labels(self.env.scene["robot"].data.root_link_pos_w[:, :2])
        # Clamped labels remain usable off-grid. Validity is a learning mask;
        # frozen inference must still produce an action on every step.
        return {
            "oracle_labels": {"labels": labels.labels, "families": self.oracle.families}
        }
