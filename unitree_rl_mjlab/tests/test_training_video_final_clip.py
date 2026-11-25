"""CR: the final training clip is either full length or skipped, never flushed short."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from mjlab.utils.wrappers.video_recorder import VideoRecorder
    from src.envs.training_video import make_training_recorder
    HAS_MJLAB = True
except ImportError:
    HAS_MJLAB = False


class StubEnv:
    """Just the surface the recorder touches: no mjlab env, no sim."""

    render_mode = "rgb_array"
    metadata = {"render_fps": 30}

    def __init__(self):
        self.closed = False

    @property
    def unwrapped(self):
        return self

    def reset(self, **kwargs):
        return None

    def step(self, action):
        return None, None, [False], [False], {}

    def render(self):
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


@unittest.skipUnless(HAS_MJLAB, "recorder requires mjlab")
class FinalClipTests(unittest.TestCase):
    def make_recorder(self, directory, on_ready):
        recorder = make_training_recorder(
            VideoRecorder, StubEnv(), video_folder=directory,
            interval=10, length=4, num_envs=1,
        )
        recorder.iteration_for_step = lambda step: step // 10
        recorder.on_ready = on_ready
        return recorder

    def test_full_clip_writes_and_publishes_at_configured_length(self):
        with tempfile.TemporaryDirectory() as directory:
            published = []
            recorder = self.make_recorder(directory, published.append)
            recorder.reset()
            for _ in range(14):  # trigger at step 10, four frames finish it at 13
                recorder.step(None)
            clips = list(Path(directory).glob("*.mp4"))
            self.assertEqual(len(clips), 1)
            self.assertEqual(published, [clips[0]])
            self.assertTrue(clips[0].with_suffix(".capture.json").is_file())
            self.assertFalse(recorder.is_recording)

    def test_partial_final_clip_is_skipped_at_close(self):
        with tempfile.TemporaryDirectory() as directory:
            published = []
            recorder = self.make_recorder(directory, published.append)
            recorder.reset()
            for _ in range(12):  # trigger at step 10, only two frames recorded
                recorder.step(None)
            self.assertTrue(recorder.is_recording)
            recorder.close()
            self.assertEqual(list(Path(directory).glob("*.mp4")), [])
            self.assertEqual(list(Path(directory).glob("*.capture.json")), [])
            self.assertEqual(published, [])
            self.assertFalse(recorder.is_recording)
            self.assertTrue(recorder._wrapped_env.closed)

    def test_partial_clip_is_dropped_by_the_training_flush(self):
        with tempfile.TemporaryDirectory() as directory:
            published = []
            recorder = self.make_recorder(directory, published.append)
            recorder.reset()
            for _ in range(12):  # trigger at step 10, only two frames recorded
                recorder.step(None)
            recorder.drop_unfinished()  # what train.py's flush_training_video calls
            self.assertEqual(list(Path(directory).glob("*.mp4")), [])
            self.assertEqual(list(Path(directory).glob("*.capture.json")), [])
            self.assertEqual(published, [])
            self.assertFalse(recorder.is_recording)
            self.assertFalse(recorder._wrapped_env.closed)

    def test_drop_unfinished_keeps_a_completed_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            published = []
            recorder = self.make_recorder(directory, published.append)
            recorder.reset()
            for _ in range(14):  # full four-frame clip from step 10
                recorder.step(None)
            recorder.drop_unfinished()
            clips = list(Path(directory).glob("*.mp4"))
            self.assertEqual(len(clips), 1)
            self.assertEqual(published, [clips[0]])


class TrainFlushSourceTests(unittest.TestCase):
    def test_train_flush_drops_instead_of_finishing(self):
        source = (Path(__file__).resolve().parents[1] / "scripts" / "train.py").read_text(encoding="utf-8")
        self.assertIn("training_recorder.drop_unfinished()", source)
        self.assertNotIn("._finish_recording()", source)


if __name__ == "__main__":
    unittest.main()
