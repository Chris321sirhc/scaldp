from __future__ import annotations

from argparse import ArgumentTypeError
from collections.abc import Callable
from pathlib import Path
import json
import tempfile
import unittest
from types import SimpleNamespace
from typing import cast

from scaldp.media.training import (
    DEFAULT_TRAINING_VIDEO_INTERVAL,
    DEFAULT_TRAINING_VIDEO_LENGTH,
    align_training_video_step,
    build_training_env,
    positive_int,
    publish_training_videos,
)


class FakeRecorder:
    calls: list[tuple[object, dict[str, object]]]

    def __init__(self, env: object, **kwargs: object) -> None:
        self.env = env
        self.kwargs = kwargs
        self.calls.append((env, kwargs))


class TrainingVideoTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeRecorder.calls = []

    def test_default_cli_values_are_upstream_kit_values_and_positive(self):
        self.assertEqual(DEFAULT_TRAINING_VIDEO_INTERVAL, 50_000_000)
        self.assertEqual(DEFAULT_TRAINING_VIDEO_LENGTH, 200)
        self.assertEqual(positive_int("17"), 17)
        for invalid in ("0", "-1", "1.5", "01"):
            with self.subTest(invalid=invalid), self.assertRaises(ArgumentTypeError):
                positive_int(invalid)

    def test_flag_off_keeps_builder_kwargs_and_raw_env_untouched(self):
        for family in ("base", "student-mixed", "student-flat"):
            with self.subTest(family=family):
                calls: list[dict[str, object]] = []
                raw = object()
                adapter = SimpleNamespace(env=raw, num_envs=1)

                def fake_builder(**kwargs: object) -> object:
                    calls.append(kwargs)
                    return adapter

                returned = build_training_env(
                    fake_builder,
                    env=raw,
                    training_video=False,
                    run_dir=Path("/run"),
                    interval=31,
                    length=9,
                )
                self.assertEqual(calls, [{"env": raw}])
                self.assertIs(returned, adapter)
                self.assertIs(returned.env, raw)
                self.assertEqual(FakeRecorder.calls, [])

    def test_base_and_student_builder_call_sites_render_then_wrap_raw_env(self):
        for family in ("base", "student-mixed", "student-flat"):
            with self.subTest(family=family):
                raw = object()
                calls: list[dict[str, object]] = []

                def fake_builder(**kwargs: object) -> SimpleNamespace:
                    calls.append(kwargs)
                    return SimpleNamespace(env=raw, num_envs=1)

                returned = build_training_env(
                    fake_builder,
                    task_id=family,
                    training_video=True,
                    run_dir=Path("/run-a"),
                    interval=31,
                    length=9,
                    recorder_cls=FakeRecorder,
                )
                self.assertEqual(
                    calls, [{"task_id": family, "render_mode": "rgb_array"}]
                )
                self.assertEqual(len(FakeRecorder.calls), 1)
                wrapped_raw, kwargs = FakeRecorder.calls.pop()
                self.assertIs(wrapped_raw, raw)
                self.assertIs(returned.env.env, raw)
                self.assertEqual(kwargs["video_folder"], Path("/run-a/videos/train"))
                self.assertEqual(kwargs["video_length"], 9)
                self.assertTrue(kwargs["disable_logger"])
                trigger = cast(Callable[[int], bool], kwargs["step_trigger"])
                self.assertTrue(callable(trigger))
                self.assertFalse(trigger(0))
                self.assertTrue(trigger(31))
                self.assertFalse(trigger(30))

    def test_resume_aligns_absolute_step_clock_and_skips_boundary_trigger(self):
        adapter = SimpleNamespace(env=SimpleNamespace(step_count=0))
        adapter.env.step_trigger = lambda step: step % 10 == 0
        align_training_video_step(adapter, global_transitions=400, num_envs=4)
        self.assertEqual(adapter.env.step_count, 100)
        self.assertFalse(adapter.env.step_trigger(100))
        self.assertTrue(adapter.env.step_trigger(110))

    def test_completed_clips_publish_under_upstream_key_at_training_step(self):
        with tempfile.TemporaryDirectory() as directory:
            video_dir = Path(directory)
            first = video_dir / "rl-video-step-100.mp4"
            second = video_dir / "rl-video-step-200.mp4"
            first.touch()
            second.touch()
            for clip, iteration, transitions in ((first, 8, 400), (second, 16, 800)):
                clip.with_suffix(".capture.json").write_text(
                    json.dumps({"iteration": iteration, "transitions": transitions})
                )
            logged: list[tuple[Path, int, str]] = []

            class Logger:
                enabled = True
                run = SimpleNamespace(step=1_200)

                def log_video(
                    self,
                    path: Path,
                    *,
                    step: int,
                    key: str,
                    iteration: int,
                    transitions: int,
                ) -> None:
                    logged.append((path, step, key))

            published = publish_training_videos(
                video_dir,
                Logger(),
                num_envs=4,
                final_transition_step=1_000,
            )
            self.assertEqual(published, [first, second])
            self.assertEqual(
                logged,
                [(first, 400, "video"), (second, 800, "video")],
            )
            self.assertEqual(
                publish_training_videos(
                    video_dir,
                    Logger(),
                    num_envs=4,
                    final_transition_step=1_000,
                ),
                [],
            )
            self.assertEqual(len(logged), 2)
            self.assertEqual(
                publish_training_videos(
                    video_dir,
                    SimpleNamespace(enabled=False),
                    num_envs=4,
                    final_transition_step=1_000,
                ),
                [],
            )


if __name__ == "__main__":
    unittest.main()
