"""M7 module identity, historical lookup, and patch compatibility checks."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


PAIRS = (
    ("scaldp.runs.environments", "scaldp.envs.builders"),
    ("scaldp.trainers.depth_dagger", "scaldp.runs.depth_dagger"),
)


class M7CompatibilityTests(unittest.TestCase):
    def test_fresh_import_orders(self):
        for old, new in PAIRS:
            for first, second in ((old, new), (new, old)):
                with self.subTest(first=first):
                    code = (
                        "import importlib, sys\n"
                        f"a = importlib.import_module({first!r})\n"
                        f"b = importlib.import_module({second!r})\n"
                        "assert a is b\n"
                        f"assert sys.modules[{old!r}] is sys.modules[{new!r}]\n"
                    )
                    result = subprocess.run(
                        [sys.executable, "-B", "-c", code],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_file_location_exports(self):
        for old, new in PAIRS:
            owner = importlib.import_module(new)
            path = (
                Path(__file__).resolve().parents[2]
                / "src"
                / (old.replace(".", "/") + ".py")
            )
            name = "_m7_file_" + old.rsplit(".", 1)[1]
            spec = importlib.util.spec_from_file_location(name, path)
            facade = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(facade)
                for exported in owner.__all__:
                    self.assertIs(getattr(facade, exported), getattr(owner, exported))
                self.assertIs(sys.modules[name], owner)
            finally:
                sys.modules.pop(name, None)

    def test_old_builder_patch_reaches_actual_globals(self):
        old = importlib.import_module(PAIRS[0][0])
        owner = importlib.import_module(PAIRS[0][1])
        self.assertIs(old, owner)
        config = {
            "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
            "terrain": {"families": ["flat"]},
            "seed": 17,
        }
        sentinel = object()
        with (
            patch.object(old, "parse_guided_settings", return_value=None),
            patch(
                "scaldp.runs.environments.build_mixed_run_env", return_value=sentinel
            ) as build,
        ):
            self.assertIs(owner.build_run_env(config, 2, "cpu"), sentinel)
            build.assert_called_once_with(config, 2, "cpu", 17, waves_spawn_lift=False)
        with (
            patch.object(
                old,
                "parse_guided_settings",
                return_value=SimpleNamespace(routing=object()),
            ),
            patch(
                "scaldp.runs.environments.build_routed_mixed_env", return_value=sentinel
            ) as build,
        ):
            routed = {"task_id": "routed", "seed": 17}
            self.assertIs(owner.build_run_env(routed, 2, "cpu"), sentinel)
            build.assert_called_once_with(routed, 2, "cpu", 17, waves_spawn_lift=False)

    def test_dagger_builder_uses_old_patch_path(self):
        owner = importlib.import_module(PAIRS[1][1])
        sentinel = object()
        config = {"perception": {}, "terrain": {"difficulty_range": [0.0, 1.0]}}
        with patch(
            "scaldp.runs.environments.build_mixed_family_env", return_value=sentinel
        ) as build:
            self.assertIs(
                owner.DepthDaggerRunner.build_env(config, 2, "cpu", 7), sentinel
            )
            self.assertEqual(build.call_args.args, (2, "cpu", 7))

    def test_old_runner_method_patch(self):
        owner = importlib.import_module(PAIRS[1][1])
        with patch(
            "scaldp.trainers.depth_dagger.DepthDaggerRunner.build_env",
            return_value=object(),
        ) as build:
            owner.DepthDaggerRunner.build_env({}, 2, "cpu", 7)
            build.assert_called_once_with({}, 2, "cpu", 7)

    def test_historical_pickle_lookups(self):
        for old, new in PAIRS:
            owner = importlib.import_module(new)
            names = (
                owner.__all__
                if new.endswith("builders")
                else ("RoutedDepthTargets", "DepthDaggerRunner")
            )
            for name in names:
                value = getattr(owner, name)
                self.assertEqual(value.__module__, old)
                self.assertIs(pickle.loads(pickle.dumps(value)), value)
        owner = importlib.import_module(PAIRS[1][1])
        runner = owner.DepthDaggerRunner.__new__(owner.DepthDaggerRunner)
        runner.completed_cycles = 3
        restored = pickle.loads(pickle.dumps(runner))
        self.assertIs(type(restored), owner.DepthDaggerRunner)
        self.assertEqual(restored.completed_cycles, 3)
        self.assertIs(
            owner._model_schema, importlib.import_module(PAIRS[1][0])._model_schema
        )

    def test_builders_do_not_import_teacher_or_runner(self):
        code = (
            "import sys\nimport scaldp.envs.builders\n"
            "assert not any(n.startswith(('scaldp.supervision', 'scaldp.trainers', 'scaldp.media', 'scaldp.runs')) for n in sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
