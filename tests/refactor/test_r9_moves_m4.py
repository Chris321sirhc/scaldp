"""Logging and teacher-stat owner moves retain the historical interfaces."""

import json
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scaldp import config_logging
from scaldp.runs import logging, telemetry
from scaldp.supervision import teacher_stats

ROOT = Path(__file__).resolve().parents[2]
LOGGING_NAMES = (
    "ALIASES",
    "_get",
    "_put",
    "_merge",
    "resolve_logging",
    "validate_logging",
    "apply_logging_cli",
)


class LoggingOwnerTests(unittest.TestCase):
    def test_split_exports_are_exact_objects_in_both_import_orders(self):
        for order in (
            ("scaldp.config_logging", "scaldp.runs.logging"),
            ("scaldp.runs.logging", "scaldp.config_logging"),
        ):
            code = f"""
import importlib
first, second = [importlib.import_module(name) for name in {order!r}]
old = importlib.import_module('scaldp.runs.logging')
new = importlib.import_module('scaldp.config_logging')
assert old is not new
for name in {LOGGING_NAMES!r}:
    assert getattr(old, name) is getattr(new, name), name
stats_order = ('scaldp.runs.telemetry', 'scaldp.supervision.teacher_stats') if {order!r}[0] == 'scaldp.runs.logging' else ('scaldp.supervision.teacher_stats', 'scaldp.runs.telemetry')
for name in stats_order:
    importlib.import_module(name)
old = importlib.import_module('scaldp.runs.telemetry')
new = importlib.import_module('scaldp.supervision.teacher_stats')
assert old.TeacherActionStats is new.TeacherActionStats
"""
            subprocess.run(
                [sys.executable, "-B", "-c", code],
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
        for name in LOGGING_NAMES:
            self.assertIn(name, logging.__all__)
        self.assertIs(telemetry.TeacherActionStats, teacher_stats.TeacherActionStats)
        self.assertEqual(
            telemetry.finished_episode_metrics.__module__, "scaldp.runs.telemetry"
        )

    def test_new_owners_import_without_torch_or_wandb(self):
        for name in ("scaldp.config_logging", "scaldp.supervision.teacher_stats"):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    f"import sys; import {name}; assert 'torch' not in sys.modules; assert 'wandb' not in sys.modules",
                ],
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )

    def test_default_yaml_anchor_and_old_path_binding_patch(self):
        expected = ROOT / "configs/trudi/shared.yaml"
        original = Path.read_text
        seen = []

        def read(path, *args, **kwargs):
            seen.append(path)
            return original(path, *args, **kwargs)

        with patch("scaldp.runs.logging.Path.read_text", read):
            block = config_logging.resolve_logging({})
        self.assertEqual(seen, [expected])
        self.assertEqual(block["checkpoint"]["interval_transitions"], 50000000)

    def test_overlay_precedence_and_implicit_argv_use_old_sys_binding(self):
        config = {"logging": {"clip": {"every_n_evaluations": 2}}}
        overlay = {
            "training": {"video_every_n_evaluations": 7},
            "logging": {"clip": {"every_n_evaluations": 2}},
        }
        config_logging.resolve_logging(config, overlay=overlay)
        self.assertEqual(config["training"]["video_every_n_evaluations"], 2)
        args = SimpleNamespace(
            training_video=True,
            training_video_interval=8,
            training_video_length=16,
            video_seconds=1,
            curriculum_audit=True,
        )
        with patch(
            "scaldp.runs.logging.sys.argv",
            ["same-entrypoint", "--training-video-length=16"],
        ):
            config_logging.apply_logging_cli(config, args)
        self.assertEqual(config["logging"]["video"]["length_frames"], 16)
        self.assertEqual(args.training_video, config["logging"]["video"]["enabled"])
        self.assertEqual(config["logging"]["clip"]["seconds"], 10)

    def test_retained_writers_exact_bytes_and_input_not_mutated(self):
        block = config_logging.resolve_logging({})
        row = {
            "iteration": 2,
            "transitions": 32,
            "unknown": float("nan"),
            "clip": Path("clip.mp4"),
            "nested": [float("inf"), 1.5],
        }
        with tempfile.TemporaryDirectory() as directory:
            logging.stamp_logging(directory, block)
            path = Path(directory) / "metrics.jsonl"
            logging.mirror_row(path, row)
            logging.mirror_row(path, row)
            self.assertEqual(
                (Path(directory) / "logging.json").read_bytes(),
                (json.dumps(block, indent=2, sort_keys=True) + "\n").encode(),
            )
            expected = b'{"iteration": 2, "transitions": 32, "unknown": null, "clip": "clip.mp4", "nested": [null, 1.5]}\n'
            self.assertEqual(path.read_bytes(), expected * 2)
        self.assertEqual(row["clip"], Path("clip.mp4"))

    def test_historical_pickle_lookups_and_old_class_patch(self):
        stats = teacher_stats.TeacherActionStats(("stairs", "slopes"))
        stats.counts = [2, 1]
        stats.absolute = [3.0, 0.5]
        stats.exceedances = [1, 0]
        restored = pickle.loads(pickle.dumps(stats))
        self.assertIs(type(restored), telemetry.TeacherActionStats)
        self.assertEqual(restored.__dict__, stats.__dict__)
        with patch("scaldp.runs.telemetry.TeacherActionStats.observe") as observe:
            teacher_stats.TeacherActionStats(("stairs",)).observe("stub")
        observe.assert_called_once_with("stub")
        self.assertEqual(
            restored.drain(),
            {
                "teacher/stairs/action_abs_mean": 1.5,
                "teacher/stairs/action_nominal_exceedance": 0.5,
                "teacher/slopes/action_abs_mean": 0.5,
                "teacher/slopes/action_nominal_exceedance": 0.0,
            },
        )
        self.assertEqual(restored.drain(), {})
        for name in LOGGING_NAMES[1:]:
            function = getattr(config_logging, name)
            self.assertIs(pickle.loads(pickle.dumps(function)), function)
        for name in ("__init__", "reset", "observe", "drain"):
            function = getattr(teacher_stats.TeacherActionStats, name)
            self.assertIs(pickle.loads(pickle.dumps(function)), function)


if __name__ == "__main__":
    unittest.main()
