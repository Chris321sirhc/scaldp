"""Student smoke acceptance requires both independent video products."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.eval_go2_final_smoke import check_training_videos


class SmokeVideoAcceptanceTests(unittest.TestCase):
    def test_requires_nonempty_evaluation_and_training_videos(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation = root / "videos/clip_524288.mp4"
            training = root / "videos/train/rl-video-step-24.mp4"
            for path in (evaluation, training):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"clip fixture")
            check_training_videos(root)
            for path in (evaluation, training):
                with self.subTest(path=path):
                    path.write_bytes(b"")
                    with self.assertRaisesRegex(
                        ValueError, "missing nonempty smoke video"
                    ):
                        check_training_videos(root)
                    path.unlink()
                    with self.assertRaises(ValueError):
                        check_training_videos(root)
                    path.write_bytes(b"clip fixture")

    def test_native_ppo_requires_its_training_recorder_clip(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                check_training_videos(root, evaluation_clips=False)
            clip = root / "videos/train/rl-video-step-24.mp4"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"clip fixture")
            check_training_videos(root, evaluation_clips=False)
