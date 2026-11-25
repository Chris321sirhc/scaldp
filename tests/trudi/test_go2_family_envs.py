"""H-E42: Go2 recipe A on slopes, random rough and waves.

The Go2 experts for the three families the Go2 lacked reuse the recipe of the
ratified stairs expert: the upstream Go2 rough recipe restricted to one family,
plus recipe A's four command/curriculum settings. Three things are pinned here.
Each new cfg carries exactly its family's sub-terrains (the G1 family env's set),
difficulty (0, 1) and the four recipe A settings, with Go2's own rewards and
termination kept. The registry rows carry the measured contract. And the four
Go2 Stairs ids are byte-identical to `main` before the recipe A factor-out.

The stairs pin is the sha256 of the `_walk` serialization of all four stairs
ids, train and play, captured in the image from scaldp `main` 53186dc with
submodule dd4a492 (before this change), and reproduced after it. A mismatch
means the stairs path moved. Recapture it only from a pre-change tree, never in
place.

Cfg-level tests only: env builds run as the lane's gate smokes, not in the
suite. mjlab is required for the cfg reads (the registry tests run anywhere).
"""

from __future__ import annotations

import hashlib
import json
import unittest

try:
    import mjlab  # noqa: F401  -- availability probe only

    HAS_MJLAB = True
except ImportError:  # pragma: no cover - exercised by the host-side run
    HAS_MJLAB = False

if HAS_MJLAB:
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401

from tests.trudi.test_go2_stairs_envs import (
    GO2_STAIRS_IDS,
    _command_ranges,
    _walk,
    _without_logging_v2_metrics,
)
from scaldp.config import TASKS
from scaldp.tasks import get_task_spec


# Go2 family -> the G1 family id whose grid it must share.
FAMILIES = {
    "Unitree-Go2-Slopes-G1Cmd": "Unitree-G1-Slopes",
    "Unitree-Go2-RandomRough-G1Cmd": "Unitree-G1-RandomRough",
    "Unitree-Go2-Waves-G1Cmd": "Unitree-G1-Waves",
}
NEW_IDS = tuple(f"{base}{mode}" for base in FAMILIES for mode in ("", "-Clean"))
# Frozen literals, read off the measured cfgs on 2026-09-28. Never derive.
FROZEN_SUB_TERRAINS = {
    "Unitree-Go2-Slopes-G1Cmd": {"hf_pyramid_slope", "hf_pyramid_slope_inv"},
    "Unitree-Go2-RandomRough-G1Cmd": {"random_rough"},
    "Unitree-Go2-Waves-G1Cmd": {"wave_terrain"},
}
FROZEN_FAMILY = {
    "Unitree-Go2-Slopes-G1Cmd": "slopes",
    "Unitree-Go2-RandomRough-G1Cmd": "rough",
    "Unitree-Go2-Waves-G1Cmd": "waves",
}
# The slopes progress curriculum (plan 2026-10-27) reaches all three slopes
# observation modes and no other Go2 family.
SLOPES_IDS = (
    "Unitree-Go2-Slopes-G1Cmd",
    "Unitree-Go2-Slopes-G1Cmd-Clean",
    "Unitree-Go2-Slopes-G1Cmd-FwdScan",
)
OTHER_G1CMD_IDS = (
    "Unitree-Go2-RandomRough-G1Cmd",
    "Unitree-Go2-RandomRough-G1Cmd-Clean",
    "Unitree-Go2-Waves-G1Cmd",
    "Unitree-Go2-Waves-G1Cmd-Clean",
    "Unitree-Go2-Waves-G1Cmd-FwdScan",
    "Unitree-Go2-Stairs-G1Cmd",
    "Unitree-Go2-Stairs-G1Cmd-FwdScan",
    "Unitree-Go2-Rough-G1Cmd-FwdScan",
)
STAIRS_SHA256 ="69af451d08299215aff6bfb2d64d04a81c912f0eee8271f6295d1d3cb1c82a72"


def _base(task_id: str) -> str:
    return task_id.removesuffix("-Clean")


@unittest.skipUnless(HAS_MJLAB, "reading the registered go2 tasks needs mjlab")
class Go2StairsUnchangedTests(unittest.TestCase):
    def test_the_four_stairs_ids_are_byte_identical_to_main(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        dump = {
            f"{task_id}|{play}": _without_logging_v2_metrics(
                _walk(load_env_cfg(task_id, play=play))
            )
            for task_id in GO2_STAIRS_IDS
            for play in (False, True)
        }
        text = json.dumps(dump, indent=1)
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), STAIRS_SHA256)


@unittest.skipUnless(HAS_MJLAB, "reading the registered go2 tasks needs mjlab")
class Go2FamilyCfgTests(unittest.TestCase):
    def test_the_six_ids_are_registered(self) -> None:
        from mjlab.tasks.registry import list_tasks

        for task_id in NEW_IDS:
            with self.subTest(task_id=task_id):
                self.assertIn(task_id, list_tasks())

    def test_each_grid_is_its_family_only_at_difficulty_0_to_1(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        for task_id in NEW_IDS:
            for play in (False, True):
                with self.subTest(task_id=task_id, play=play):
                    go2 = load_env_cfg(
                        task_id, play=play
                    ).scene.terrain.terrain_generator
                    g1 = load_env_cfg(
                        FAMILIES[_base(task_id)], play=play
                    ).scene.terrain.terrain_generator
                    self.assertEqual(
                        set(go2.sub_terrains), FROZEN_SUB_TERRAINS[_base(task_id)]
                    )
                    self.assertEqual(set(go2.sub_terrains), set(g1.sub_terrains))
                    self.assertEqual(tuple(go2.difficulty_range), (0.0, 1.0))

    def test_the_four_recipe_a_settings_hold(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        for task_id in NEW_IDS:
            cfg = load_env_cfg(task_id, play=False)
            with self.subTest(task_id=task_id):
                self.assertEqual(
                    _command_ranges(cfg), ((0.0, 1.0), (0.0, 0.0), (-1.0, 1.0))
                )
                self.assertNotIn("command_vel", cfg.curriculum)
                self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 2)
                self.assertEqual(cfg.sim.nconmax, 140)
                # Go2 keeps its own gait and contact handling.
                self.assertEqual(
                    cfg.rewards["foot_gait"].params["offset"], [0.0, 0.5, 0.5, 0.0]
                )
                self.assertEqual(
                    cfg.terminations["illegal_contact"].params["sensor_name"],
                    "nonfoot_ground_touch",
                )

    def test_only_the_terrain_mix_differs_from_stairs_recipe_a(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        stairs = _walk(load_env_cfg("Unitree-Go2-Stairs-G1Cmd", play=False))
        stairs_tg = stairs["scene"]["terrain"].pop("terrain_generator")
        stairs_curriculum = stairs["curriculum"].pop("terrain_levels")
        for base in FAMILIES:
            family = _walk(load_env_cfg(base, play=False))
            family_tg = family["scene"]["terrain"].pop("terrain_generator")
            family_curriculum = family["curriculum"].pop("terrain_levels")
            with self.subTest(task_id=base):
                # Slopes alone swaps the rule and adds its two terms (plan
                # 2026-10-27 §2.5); SlopesProgressCfgTests pins their values.
                if base in SLOPES_IDS:
                    self.assertIn("terrain_levels_progress", family_curriculum["func"])
                    family["metrics"].pop("command_progress_rate")
                    family["rewards"].pop("command_progress_deficit")
                else:
                    self.assertEqual(family_curriculum, stairs_curriculum)
                self.assertEqual(family, stairs)
                self.assertNotEqual(
                    family_tg["sub_terrains"], stairs_tg["sub_terrains"]
                )
                for key in set(stairs_tg) - {"sub_terrains"}:
                    self.assertEqual(family_tg[key], stairs_tg[key], key)

    def test_scan_noise_follows_the_mode(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        for task_id in NEW_IDS:
            noise = (
                load_env_cfg(task_id, play=False)
                .observations["actor"]
                .terms["height_scan"]
                .noise
            )
            with self.subTest(task_id=task_id):
                if task_id.endswith("-Clean"):
                    self.assertIsNone(noise)
                else:
                    self.assertEqual((noise.n_min, noise.n_max), (-0.1, 0.1))

    def test_the_play_cfgs_follow_the_family_shape(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        for task_id in NEW_IDS:
            cfg = load_env_cfg(task_id, play=True)
            generator = cfg.scene.terrain.terrain_generator
            with self.subTest(task_id=task_id):
                self.assertEqual(cfg.curriculum, {})
                self.assertEqual((generator.num_rows, generator.num_cols), (5, 5))
                self.assertFalse(generator.curriculum)
                self.assertEqual(_command_ranges(cfg)[1], (0.0, 0.0))


@unittest.skipUnless(HAS_MJLAB, "reading the registered go2 tasks needs mjlab")
class SlopesProgressCfgTests(unittest.TestCase):
    """Plan 2026-10-27 §6.3: the progress curriculum is slopes-only."""

    def test_all_three_slopes_modes_train_on_the_progress_rule(self) -> None:
        from mjlab.tasks.registry import load_env_cfg
        from src.tasks.velocity import mdp as velocity_mdp

        for task_id in SLOPES_IDS:
            cfg = load_env_cfg(task_id, play=False)
            with self.subTest(task_id=task_id):
                term = cfg.curriculum["terrain_levels"]
                self.assertIs(term.func, velocity_mdp.terrain_levels_progress)
                self.assertEqual(
                    term.params,
                    {
                        "command_name": "twist",
                        "promote_efficiency": 0.83,
                        "demote_efficiency": 0.30,
                    },
                )
                self.assertIs(
                    cfg.metrics["command_progress_rate"].func,
                    velocity_mdp.command_progress_rate,
                )
                reward = cfg.rewards["command_progress_deficit"]
                self.assertIs(reward.func, velocity_mdp.command_progress_deficit)
                self.assertEqual(reward.weight, -0.5)
                self.assertEqual(cfg.rewards["track_linear_velocity"].weight, 1.0)

    def test_other_go2_families_keep_the_displacement_rule(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        for task_id in OTHER_G1CMD_IDS:
            cfg = load_env_cfg(task_id, play=False)
            with self.subTest(task_id=task_id):
                self.assertEqual(
                    cfg.curriculum["terrain_levels"].func.__name__,
                    "terrain_levels_vel",
                )
                self.assertNotIn("command_progress_rate", cfg.metrics)
                self.assertNotIn("command_progress_deficit", cfg.rewards)

    def test_play_builds_no_accumulator_and_no_progress_reward(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        for task_id in SLOPES_IDS:
            cfg = load_env_cfg(task_id, play=True)
            with self.subTest(task_id=task_id):
                self.assertEqual(cfg.curriculum, {})
                self.assertNotIn("command_progress_rate", cfg.metrics)
                self.assertNotIn("command_progress_deficit", cfg.rewards)

    def test_fwdscan_observations_match_the_waves_fwdscan_contract(self) -> None:
        # Waves FwdScan is the measured 388/415 contract and did not change;
        # equal observation cfgs mean equal actor and critic widths. The
        # launcher start measures the built shapes.
        from mjlab.tasks.registry import load_env_cfg

        slopes = _walk(load_env_cfg("Unitree-Go2-Slopes-G1Cmd-FwdScan", play=False))
        waves = _walk(load_env_cfg("Unitree-Go2-Waves-G1Cmd-FwdScan", play=False))
        self.assertEqual(slopes["observations"], waves["observations"])
        spec = get_task_spec("Unitree-Go2-Slopes-G1Cmd-FwdScan")
        self.assertEqual(spec.contract, (388, 415, 12))


class Go2FamilyRegistryTests(unittest.TestCase):
    def test_the_six_rows_carry_the_measured_contract(self) -> None:
        for task_id in NEW_IDS:
            spec = get_task_spec(task_id)
            with self.subTest(task_id=task_id):
                self.assertEqual(
                    (spec.robot, spec.family, spec.mode),
                    (
                        "go2",
                        FROZEN_FAMILY[_base(task_id)],
                        "-Clean" if task_id.endswith("-Clean") else "",
                    ),
                )
                self.assertEqual(
                    (spec.contract, spec.control_frequency_hz), ((234, 261, 12), 50)
                )
                self.assertEqual((spec.play_grid, spec.train_grid), ((5, 5), (10, 20)))
                self.assertTrue(spec.campaign_task)
                self.assertFalse(spec.action_matching)
                self.assertTrue(spec.supports_bridged_eval)
                self.assertEqual(spec.eval_lateral_command, (0.0, 0.0))
                self.assertEqual(
                    spec.eval_actor_scan_unoise,
                    None if task_id.endswith("-Clean") else (-0.1, 0.1),
                )
                self.assertEqual(TASKS[task_id], FROZEN_FAMILY[_base(task_id)])


if __name__ == "__main__":
    unittest.main()
