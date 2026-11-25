from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from scripts.viewers.shared import _ANG_Z, _DRIVE_KEYS, _LIN_X
from scripts.viewers.trudi import (
    curriculum_markdown,
    find_monitor_json,
    load_curriculum_occupancy,
    narrow_play_terrain,
    resolve_terrain_level,
)


class TrudiViewerControlTests(unittest.TestCase):
    def test_robot_hotkeys_match_forward_yaw_contract(self) -> None:
        bindings = {
            (key, index, sign)
            for _label, keys, index, sign in _DRIVE_KEYS
            for key in keys
        }
        self.assertEqual(
            bindings,
            {
                ("I", _LIN_X, +1.0),
                ("K", _LIN_X, -1.0),
                ("J", _ANG_Z, +1.0),
                ("L", _ANG_Z, -1.0),
            },
        )

    def test_robot_hotkeys_do_not_overlap_viser_camera(self) -> None:
        camera_keys = {
            "W",
            "A",
            "S",
            "D",
            "Q",
            "E",
            "arrowup",
            "arrowdown",
            "arrowleft",
            "arrowright",
        }
        robot_keys = {
            key.casefold()
            for _label, keys, _index, _sign in _DRIVE_KEYS
            for key in keys
        }
        self.assertTrue(robot_keys.isdisjoint(key.casefold() for key in camera_keys))


class TrudiViewerTerrainTests(unittest.TestCase):
    """The --terrain-level dial and the terminal-curriculum panel."""

    def _install_stub_env_cfgs(self) -> dict:
        calls = {}

        def _set_play_levels(cfg, first, last):
            calls["levels"] = (first, last)
            tg = cfg.scene.terrain.terrain_generator
            lo, hi = tg.difficulty_range
            span = (hi - lo) / 10
            tg.difficulty_range = (lo + span * first, lo + span * (last + 1))

        # The robot-generic factory (H-E29): the helper must not import G1's
        # module, or a Go2 play env narrows through the wrong robot's table.
        name = "src.tasks.velocity.config.terrain_subset"
        module = types.ModuleType(name)
        module.__dict__["_set_play_levels"] = _set_play_levels
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name, None)
        return calls

    def _stub_env_config(self):
        generator = types.SimpleNamespace(difficulty_range=(0.0, 1.0))
        return types.SimpleNamespace(
            scene=types.SimpleNamespace(
                terrain=types.SimpleNamespace(terrain_generator=generator)
            )
        )

    def test_narrow_play_terrain_delegates_to_production_helper(self) -> None:
        calls = self._install_stub_env_cfgs()
        # A fresh stub per call: the helper narrows the range it is given, and a
        # real launch always starts from the play config's full (0, 1) range.
        for level, expected in ((0, (0.0, 0.1)), (3, (0.3, 0.4))):
            with self.subTest(level=level):
                band = narrow_play_terrain(self._stub_env_config(), level)
                self.assertEqual(calls["levels"], (level, level))
                for value, want in zip(band, expected):
                    self.assertAlmostEqual(value, want)

    def test_g1_reexports_the_same_play_level_helper(self) -> None:
        # G1 behaviour is unchanged by the switch to the generic module exactly
        # because G1's `_set_play_levels` IS the generic one (re-exported since
        # the terrain-subset factor-out). This pins the identity; if G1 ever
        # grows its own band math again, the viewer must grow a robot-keyed
        # lookup instead of silently applying G1's to every robot.
        try:
            from src.tasks.velocity.config import terrain_subset
            from src.tasks.velocity.config.g1 import env_cfgs as g1_env_cfgs
        except ImportError:  # pragma: no cover - exercised in the image
            self.skipTest("the unitree_rl_mjlab submodule is not importable here")
        self.assertIs(g1_env_cfgs._set_play_levels, terrain_subset._set_play_levels)

    def test_resolve_terrain_level_prefers_cli_and_validates(self) -> None:
        self.assertEqual(resolve_terrain_level(7, [0.02, 0.9, 0.08]), 7)
        self.assertEqual(resolve_terrain_level(None, [0.02, 0.9, 0.08]), 1)
        self.assertIsNone(resolve_terrain_level(None, None))
        for bad in (10, -1):
            with self.subTest(level=bad):
                with self.assertRaises(SystemExit):
                    resolve_terrain_level(bad, None)

    def test_load_curriculum_occupancy_prefers_live_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "monitor_current_100139008.json"
            path.write_text(json.dumps({"source_occupancy": [4096] + [0] * 9}))
            self.assertEqual(load_curriculum_occupancy(path), [1.0] + [0.0] * 9)

    def test_load_curriculum_occupancy_falls_back_to_sampled_fractions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "monitor.json"
            payload = {
                f"sampled_row_fraction_{row}": value
                for row, value in enumerate([0.5, 0.5] + [0.0] * 8)
            }
            path.write_text(json.dumps(payload))
            self.assertEqual(load_curriculum_occupancy(path), [0.5, 0.5] + [0.0] * 8)

    def test_load_curriculum_occupancy_rejects_empty_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "monitor.json"
            path.write_text(json.dumps({"population": 0}))
            with self.assertRaises(SystemExit):
                load_curriculum_occupancy(path)

    def test_find_monitor_json_picks_numerically_newest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.assertIsNone(find_monitor_json(run / "model_final.pt"))
            (run / "monitor_current_10485760.json").write_text("{}")
            terminal = run / "monitor_current_100139008.json"
            terminal.write_text("{}")
            (run / "model_final.pt").write_text("")
            # Lexicographic order would pick 10485760 here; the dial must not.
            self.assertEqual(find_monitor_json(run / "model_final.pt"), terminal)

    def test_curriculum_markdown_highlights_viewing_band(self) -> None:
        text = curriculum_markdown([0.91, 0.09] + [0.0] * 8, 0, (0.0, 0.1))
        self.assertIn("row 0: 91.0% **← viewing**", text)
        self.assertIn("row 1: 9.0%", text)
        self.assertNotIn("row 9:", text)
        self.assertIn("viewing band: row 0 = difficulty [0.00, 0.10)", text)

    def test_curriculum_markdown_reports_full_range_without_monitor(self) -> None:
        self.assertIn("full difficulty range", curriculum_markdown(None, None, None))


if __name__ == "__main__":
    unittest.main()
