"""R10 config roots in checkouts and externally mounted wheel layouts."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scaldp.config_logging import resolve_logging
from scaldp.config_logging import resources
from scaldp.runs import logging_contract

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


class ConfigRootsTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        os.environ.pop("SCALDP_CONFIG_ROOT", None)

    def test_explicit_wins_over_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            os.environ["SCALDP_CONFIG_ROOT"] = "/missing/environment"
            self.assertEqual(resources.config_root(Path(directory)), Path(directory))

    def test_environment_wins_over_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            os.environ["SCALDP_CONFIG_ROOT"] = directory
            self.assertEqual(resources.config_root(), Path(directory))
            self.assertEqual(logging_contract.DIRECTORY, Path(directory) / "logging")

    def test_checkout_default(self):
        self.assertEqual(resources.config_root(), CONFIGS)
        from scaldp.runs.logging_contract import DIRECTORY

        self.assertIsInstance(DIRECTORY, Path)
        self.assertEqual(DIRECTORY, CONFIGS / "logging")

    def test_invalid_selected_roots_refuse_without_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            os.environ["SCALDP_CONFIG_ROOT"] = str(CONFIGS)
            with self.assertRaises(FileNotFoundError) as error:
                resources.config_root(missing)
            for candidate in (
                str(missing),
                str(CONFIGS),
                "explicit",
                "SCALDP_CONFIG_ROOT",
            ):
                self.assertIn(candidate, str(error.exception))
            os.environ["SCALDP_CONFIG_ROOT"] = str(missing)
            with self.assertRaisesRegex(FileNotFoundError, "do not fall back"):
                resources.config_root()
            os.environ["SCALDP_CONFIG_ROOT"] = ""
            with self.assertRaises(FileNotFoundError):
                resources.config_root()

    def test_installed_layout_refuses_without_mount_and_does_not_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # A configs ancestor exists but is not the fixed checkout candidate.
            (root / "configs").mkdir()
            module = root / "installed/site/scaldp/resources.py"
            with patch.object(resources, "__file__", str(module)):
                with self.assertRaises(FileNotFoundError) as error:
                    resources.config_root()
                self.assertIn(str(root / "installed/configs"), str(error.exception))

    def test_all_three_loaders_thread_keyword_root(self):
        from scaldp.config import load_config
        from scaldp.config_action_matching import load_action_matching_config
        from scaldp.training_eval.depth_adapters import (
            load_historical_depth_eval_config,
        )

        for loader, filename in (
            (load_config, "stairs.yaml"),
            (load_action_matching_config, "action_matching_student.yaml"),
            (load_historical_depth_eval_config, "candidate_a_go2_depth_smoke.yaml"),
        ):
            with self.subTest(loader=loader.__name__):
                baseline = loader(CONFIGS / "trudi" / filename)
                with patch(
                    "scaldp.config_logging.resolve_config_root",
                    wraps=resources.config_root,
                ) as resolver:
                    actual = loader(CONFIGS / "trudi" / filename, config_root=CONFIGS)
                    resolver.assert_called_once_with(CONFIGS)
                self.assertEqual(actual, baseline)
                with self.assertRaises(FileNotFoundError):
                    loader(
                        CONFIGS / "trudi" / filename, config_root="/missing/explicit"
                    )

    def test_historical_depth_explicit_root_wins_through_schema_validation(self):
        from scaldp.training_eval.depth_adapters import (
            load_historical_depth_eval_config,
            validate_depth_eval_config,
        )

        path = CONFIGS / "trudi/candidate_a_go2_depth_smoke.yaml"
        baseline = load_historical_depth_eval_config(path)
        with tempfile.TemporaryDirectory() as directory:
            # A mount need not be named configs or sit beneath a checkout.
            mount = Path(directory) / "external-recipes"
            (mount / "trudi").mkdir(parents=True)
            for name in ("shared.yaml", "candidate_a_go2_depth_smoke_schema2.yaml"):
                shutil.copyfile(CONFIGS / "trudi" / name, mount / "trudi" / name)
            os.environ["SCALDP_CONFIG_ROOT"] = str(Path(directory) / "absent")
            self.assertEqual(
                load_historical_depth_eval_config(path, config_root=mount), baseline
            )
            validate_depth_eval_config(baseline, config_root=mount)
            with self.assertRaises(FileNotFoundError):
                load_historical_depth_eval_config(path)
            os.environ["SCALDP_CONFIG_ROOT"] = str(CONFIGS)
            with self.assertRaises(FileNotFoundError):
                validate_depth_eval_config(baseline, config_root=mount / "missing")

    def test_logging_defaults_match_scientific_yaml(self):
        import yaml

        expected = yaml.safe_load((CONFIGS / "trudi/shared.yaml").read_bytes())[
            "logging"
        ]
        actual = {}
        resolve_logging(actual, config_root=CONFIGS)
        self.assertEqual(actual["logging"], expected)

    def test_both_anchors_match_old_paths_and_bytes_from_another_cwd(self):
        script = """
import json
from pathlib import Path
import scaldp.config_logging as policy
from scaldp.config_logging.resources import config_root
from scaldp.runs import logging_contract as contract
old_shared = Path(policy.__file__).parents[3] / "configs/trudi/shared.yaml"
old_directory = Path(contract.__file__).resolve().parents[3] / "configs/logging"
new_shared = config_root() / "trudi/shared.yaml"
new_directory = contract.DIRECTORY
assert old_shared == new_shared
assert old_directory == new_directory
assert old_shared.read_bytes() == new_shared.read_bytes()
for path in old_directory.glob("*.yaml"):
    assert path.read_bytes() == (new_directory / path.name).read_bytes()
print(json.dumps({"old_shared": str(old_shared), "new_shared": str(new_shared),
                  "old_directory": str(old_directory), "new_directory": str(new_directory)}, sort_keys=True))
"""
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        with tempfile.TemporaryDirectory() as directory:
            outputs = [
                subprocess.check_output(
                    [sys.executable, "-c", script],
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                )
                for cwd in (ROOT, directory)
            ]
        self.assertEqual(*outputs)
        self.assertEqual(
            json.loads(outputs[0])["new_shared"], str(CONFIGS / "trudi/shared.yaml")
        )

    def test_offline_wheel_outside_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            subprocess.run(
                [
                    "uv",
                    "build",
                    "--offline",
                    "--wheel",
                    "--cache-dir",
                    str(scratch / "cache"),
                    "--out-dir",
                    str(scratch / "build"),
                ],
                cwd=ROOT,
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
            wheel = next((scratch / "build").glob("*.whl"))
            with zipfile.ZipFile(wheel) as archive:
                self.assertFalse(
                    any(name.endswith((".yaml", ".yml")) for name in archive.namelist())
                )
            env = dict(
                os.environ, PYTHONPATH=str(wheel), SCALDP_CONFIG_ROOT=str(CONFIGS)
            )
            script = """
import os
from pathlib import Path
root = Path(os.environ.pop("SCALDP_CONFIG_ROOT"))
import scaldp.config as config
from scaldp.config_action_matching import load_action_matching_config
from scaldp.config_logging import resolve_logging
from scaldp.config_logging.resources import config_root
from scaldp.runs import logging_contract
from scaldp.training_eval.depth_adapters import load_historical_depth_eval_config
assert ".whl/" in config.__file__, config.__file__
# Imports stay available with no mount; resolution refuses when used.
try:
    logging_contract.DIRECTORY
except FileNotFoundError:
    pass
else:
    raise AssertionError("unmounted wheel found a config root")
os.environ["SCALDP_CONFIG_ROOT"] = str(root)
assert config_root() == root
assert logging_contract.DIRECTORY == root / "logging"
assert logging_contract.load("l0-common")["version"] == 2
for loader, filename in (
    (config.load_config, "stairs.yaml"),
    (load_action_matching_config, "action_matching_student.yaml"),
    ):
    assert loader(root / "trudi" / filename)["logging"]["axis"] == "transitions"
print("wheel external config root: Base/action-matching loaders, depth import and manifest OK")
"""
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=scratch,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
