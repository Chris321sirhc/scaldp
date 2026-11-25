from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "train_ppo_safe_rl_mjlab.py"


def _load_trainer():
    """Load the host-light helpers with simulator and safe_rl imports stubbed."""
    mjlab = types.ModuleType("mjlab")
    mjlab_tasks = types.ModuleType("mjlab.tasks")
    registry = types.ModuleType("mjlab.tasks.registry")
    registry.list_tasks = lambda: []
    registry.load_env_cfg = lambda task: None
    registry.load_rl_cfg = lambda task: None
    gpu = types.ModuleType("mjlab.utils.gpu")
    gpu.select_gpus = lambda ids: (ids, None)
    torch_utils = types.ModuleType("mjlab.utils.torch")
    torch_utils.configure_torch_backends = lambda: None
    wrappers = types.ModuleType("mjlab.utils.wrappers")
    wrappers.VideoRecorder = object
    src = types.ModuleType("src")
    src_tasks = types.ModuleType("src.tasks")
    src_tasks.__file__ = "src/tasks/__init__.py"
    src_envs = types.ModuleType("src.envs")
    src_envs.build_env = lambda *args, **kwargs: None
    safe_rl = types.ModuleType("safe_rl")
    safe_rl.__file__ = "safe_rl/__init__.py"
    safe_envs = types.ModuleType("safe_rl.envs")
    safe_envs.make_env = lambda *args, **kwargs: None
    safe_runners = types.ModuleType("safe_rl.runners")

    class OnPolicyRunner:
        pass

    safe_runners.OnPolicyRunner = OnPolicyRunner
    yaml = types.ModuleType("yaml")

    class Dumper:
        @classmethod
        def add_representer(cls, data_type, representer):
            del data_type, representer

    yaml.Dumper = Dumper
    yaml.dump = lambda *args, **kwargs: None
    modules = {
        "mjlab": mjlab,
        "mjlab.tasks": mjlab_tasks,
        "mjlab.tasks.registry": registry,
        "mjlab.utils.gpu": gpu,
        "mjlab.utils.torch": torch_utils,
        "mjlab.utils.wrappers": wrappers,
        "src": src,
        "src.tasks": src_tasks,
        "src.envs": src_envs,
        "safe_rl": safe_rl,
        "safe_rl.envs": safe_envs,
        "safe_rl.runners": safe_runners,
        "yaml": yaml,
    }
    name = "_ppo_training_media_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec and spec.loader
    with patch.dict(sys.modules, modules):
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class PpoTrainingMediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trainer = _load_trainer()

    def test_video_arguments_are_explicit_and_disabled_by_default(self):
        parser = self.trainer.build_parser()
        default = parser.parse_args(["Unitree-G1-Slopes"])
        enabled = parser.parse_args(
            [
                "Unitree-G1-Slopes",
                "--video",
                "--video_length",
                "200",
                "--video_clips",
                "5",
            ]
        )
        self.assertFalse(default.video)
        self.assertEqual(default.video_clips, 5)
        self.assertTrue(enabled.video)
        self.assertEqual(enabled.video_length, 200)

    def test_five_clip_schedule_for_p1_budget(self):
        self.assertEqual(
            self.trainer.video_capture_steps(2000, 24, 5, 200),
            (0, 11950, 23900, 35850, 47800),
        )

    def test_manifest_sorts_recorder_steps_and_preserves_missing_associations(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            video_dir = run / "media" / "train_rollout"
            video_dir.mkdir(parents=True)
            for name in (
                "rl-video-step-10.mp4",
                "rl-video-step-2.mp4",
                "rl-video-step-99.mp4",
                "clip.mp4",
            ):
                (video_dir / name).write_bytes(name.encode())
            manifest = self.trainer.create_media_manifest(
                run,
                video_dir,
                (2, 10, 20),
                video_length=200,
                enabled=True,
            )
            self.assertEqual(
                [clip["recorder_step"] for clip in manifest["clips"]],
                [2, 10, 99, None],
            )
            self.assertEqual(
                [clip["capture_step"] for clip in manifest["clips"]],
                [2, 10, None, None],
            )
            self.assertEqual(manifest["missing_triggers"], [20])
            self.assertEqual(
                [
                    (item["recorder_step"], item["reason"])
                    for item in manifest["unexpected_triggers"]
                ],
                [(99, "not-scheduled"), (None, "unparseable-filename")],
            )
            self.assertIn("missing capture triggers", manifest["capture_error"])
            self.assertIn("unexpected capture triggers", manifest["capture_error"])

    def test_manifest_records_relative_path_hash_and_size(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            video_dir = run / "media" / "train_rollout"
            video_dir.mkdir(parents=True)
            clip = video_dir / "rl-video-step-0.mp4"
            clip.write_bytes(b"local clip")
            manifest = self.trainer.create_media_manifest(
                run,
                video_dir,
                (0,),
                video_length=200,
                enabled=True,
            )
            record = manifest["clips"][0]
            self.assertEqual(
                record["clip_path"], "media/train_rollout/rl-video-step-0.mp4"
            )
            self.assertEqual(
                record["sha256"], hashlib.sha256(b"local clip").hexdigest()
            )
            self.assertEqual(record["byte_size"], len(b"local clip"))
            self.assertIsNone(manifest["capture_error"])

    def test_zero_video_mode_has_no_clips_or_error(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            manifest = self.trainer.create_media_manifest(
                run,
                run / "media" / "train_rollout",
                (),
                video_length=200,
                enabled=False,
            )
            self.assertEqual(manifest["clips"], [])
            self.assertIsNone(manifest["capture_error"])
            self.assertEqual(manifest["publication"], {"status": "not-requested"})

    def test_capture_error_is_preserved_in_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            manifest = self.trainer.create_media_manifest(
                run,
                run / "media" / "train_rollout",
                (0, 9600),
                video_length=200,
                enabled=True,
                capture_error="recorder close failed",
            )
            self.assertIn("recorder close failed", manifest["capture_error"])
            self.assertIn(
                "missing capture triggers: [0, 9600]", manifest["capture_error"]
            )

    def test_wandb_media_uses_reserved_table_step(self):
        logged = []

        class Table:
            def __init__(self, columns):
                self.columns = columns
                self.rows = []

            def add_data(self, *row):
                self.rows.append(row)

        fake_wandb = types.SimpleNamespace(
            run=object(),
            Table=Table,
            Video=lambda path, format: (path, format),
            log=lambda payload, step: logged.append((payload, step)),
        )
        with patch.dict(sys.modules, {"wandb": fake_wandb}):
            result = self.trainer.publish_training_videos(
                Path("/run"),
                [{"capture_step": 0, "clip_path": "media/train_rollout/clip.mp4"}],
                logger_type="wandb",
                terminal_scalar_step=1999,
            )
        self.assertEqual(result["status"], "published")
        self.assertEqual(result["key"], "media/train_rollout")
        self.assertEqual(result["step"], 1999)
        self.assertTrue(result["same_step"])
        self.assertTrue(all(step <= 1999 for _, step in logged))
        self.assertEqual(logged[0][1], 1999)

    def test_media_upload_error_is_reported_without_raising(self):
        class Table:
            def __init__(self, columns):
                del columns

            def add_data(self, *row):
                del row

        fake_wandb = types.SimpleNamespace(
            run=object(),
            Table=Table,
            Video=lambda path, format: (path, format),
            log=lambda payload, step: (_ for _ in ()).throw(
                RuntimeError("upload failed")
            ),
        )
        with patch.dict(sys.modules, {"wandb": fake_wandb}):
            result = self.trainer.publish_training_videos(
                Path("/run"),
                [{"capture_step": 0, "clip_path": "media/train_rollout/clip.mp4"}],
                logger_type="wandb",
                terminal_scalar_step=1999,
            )
        self.assertEqual(result["status"], "error")
        self.assertIn("upload failed", result["error"])


if __name__ == "__main__":
    unittest.main()
