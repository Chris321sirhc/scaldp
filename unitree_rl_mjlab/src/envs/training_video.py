"""Recorder completion hooks and capture clocks shared by PPO and TruDi."""

import json
from pathlib import Path


DEFAULT_INTERVAL_TRANSITIONS = 50_000_000


def capture_path(video):
  return Path(video).with_suffix(".capture.json")


def make_training_recorder(recorder_cls, env, *, video_folder, interval, length,
                           num_envs, world_size=1):
  """Encode synchronously, then notify the publisher with the capture's clocks."""
  stride = int(num_envs) * int(world_size)
  if interval <= 0 or length <= 0 or stride <= 0:
    raise ValueError("video interval, length and transition stride must be positive")

  class CompletionRecorder(recorder_cls):
    def _start_recording(self):
      # The trigger is checked before env.step; this is the policy's capture clock.
      self.capture_axes = {
        "iteration": int(self.iteration_for_step(self.step_count)),
        "transitions": int(self.step_count) * stride,
      }
      super()._start_recording()

    def _finish_recording(self):
      video = self.current_video_path
      axes = dict(self.capture_axes)
      super()._finish_recording()
      if video is not None and Path(video).is_file():
        capture_path(video).write_text(json.dumps(axes) + "\n", encoding="utf-8")
        if self.on_ready is not None:
          try:
            self.on_ready(Path(video))
          except Exception as error:
            # A failed publication stays unmarked and can be retried on shutdown/resume.
            print(f"[training-video] publication failed: {error}", flush=True)

    def drop_unfinished(self):
      # Training ending with a recording still open means the configured length
      # was not reached; flushing the buffer would publish a near-still clip
      # (2 frames on the 2026-10-02 G1 campaign, 24 of 64 on the 2026-10-03 Go2
      # smoke, 17 of 200 on the 2026-10-08 KISSKI depth run). The final clip is
      # either full length or skipped, so an unfinished one is dropped instead
      # of written. An empty buffer writes no MP4, sidecar or publication.
      if self.is_recording and self.video_length is not None:
        self.current_video_frames = []
        self._finish_recording()

    def close(self):
      self.drop_unfinished()
      super().close()

  def threshold(step):
    # First env step at/after each global threshold; no capture at step zero.
    return step > 0 and (step * stride) // interval > ((step - 1) * stride) // interval

  recorder = CompletionRecorder(
    env, video_folder=Path(video_folder), step_trigger=threshold,
    video_length=length, disable_logger=True,
  )
  recorder.on_ready = None
  recorder.iteration_for_step = lambda step: 0
  recorder.capture_axes = {}
  return recorder


def align_recorder(recorder, transitions, *, num_envs, world_size=1):
  """Resume the absolute schedule without re-recording the checkpoint boundary."""
  stride = int(num_envs) * int(world_size)
  if stride <= 0:
    raise ValueError("transition stride must be positive")
  start = int(transitions) // stride
  recorder.step_count = start
  trigger = recorder.step_trigger
  recorder.step_trigger = lambda step: step > start and trigger(step)
