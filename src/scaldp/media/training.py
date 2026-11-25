"""Scope: media.training; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

In-training video capture shared by the TruDi training entry points.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any


DEFAULT_TRAINING_VIDEO_INTERVAL = 50_000_000
DEFAULT_TRAINING_VIDEO_LENGTH = 200


def training_video_env_options(enabled: bool) -> dict[str, Any]:
    """Return no builder kwargs when disabled, preserving existing call arguments."""
    return {"render_mode": "rgb_array"} if enabled else {}


def build_training_env(
    builder: Any,
    *args: Any,
    training_video: bool,
    run_dir: Path,
    interval: int,
    length: int,
    recorder_cls: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Build as before when off; otherwise render and wrap the returned adapter."""
    kwargs.update(training_video_env_options(training_video))
    adapter = builder(*args, **kwargs)
    if training_video:
        attach_training_video(
            adapter,
            run_dir,
            interval=interval,
            length=length,
            recorder_cls=recorder_cls,
        )
    return adapter


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"must be a positive integer, got {value!r}"
        ) from error
    if number <= 0 or str(number) != value:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return number


def attach_training_video(
    adapter: Any,
    run_dir: Path,
    *,
    interval: int,
    length: int,
    recorder_cls: Any | None = None,
) -> Any:
    """Wrap the raw mjlab env under the TruDi adapter so policy calls stay unchanged."""
    if interval <= 0 or length <= 0:
        raise ValueError("training-video interval and length must be positive")
    if recorder_cls is None:
        from mjlab.utils.wrappers import VideoRecorder  # type: ignore[import-not-found]

        wrapper_type = VideoRecorder
    else:
        wrapper_type = recorder_cls
    from src.envs.training_video import make_training_recorder
    from scaldp.envs.oracle import OracleLabelEnv

    wrapper = adapter
    # A label wrapper forwards reads only: install the recorder on the adapter
    # that steps the env, or no frame is recorded (KIT 7783281/7783282).
    while isinstance(adapter, OracleLabelEnv):
        adapter = adapter.adapter
    # R9 retained: adapter.env only in attach_training_video. Wrap only the existing
    # environment/video hook and existing iteration callback. Never mutate learner math or clocks,
    # import supervision/optimizers, or turn media setup into task construction.
    adapter.env = make_training_recorder(
        wrapper_type,
        adapter.env,
        video_folder=Path(run_dir) / "videos" / "train",
        interval=interval,
        length=length,
        num_envs=adapter.num_envs,
    )
    return wrapper


def align_training_video_step(
    adapter: Any, global_transitions: int, num_envs: int
) -> None:
    from src.envs.training_video import align_recorder

    align_recorder(adapter.env, global_transitions, num_envs=num_envs)


def bind_training_video(adapter: Any, logger: Any, trainer: Any, run_dir: Path) -> None:
    """Publish completed clips during rollout; bind only after loading resume clocks."""
    recorder = adapter.env
    # R9 retained: adapter.env.iteration_for_step only in bind_training_video. Wrap only the
    # existing environment/video hook and existing iteration callback. Never mutate learner math or
    # clocks, import supervision/optimizers, or turn media setup into task construction.
    recorder.iteration_for_step = lambda step: int(trainer.iteration)
    # R9 retained: adapter.env.on_ready only in bind_training_video. Wrap only the existing
    # environment/video hook and existing iteration callback. Never mutate learner math or clocks,
    # import supervision/optimizers, or turn media setup into task construction.
    recorder.on_ready = lambda clip: publish_training_videos(
        Path(run_dir) / "videos" / "train",
        logger,
        num_envs=adapter.num_envs,
        final_transition_step=trainer.global_transitions,
        clips=[clip],
    )
    # Recover encoded files whose publication was interrupted before the ledger write.
    publish_training_videos(
        Path(run_dir) / "videos" / "train",
        logger,
        num_envs=adapter.num_envs,
        final_transition_step=trainer.global_transitions,
    )


_RECORDER_FILENAME = re.compile(r"^rl-video-step-(\d+)\.mp4$")
_PUBLICATION_LEDGER = ".published-clips.json"


def _read_publication_ledger(path: Path) -> set[str]:
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or any(
        not isinstance(item, str) for item in payload
    ):
        raise ValueError(f"invalid training-video publication ledger: {path}")
    return set(payload)


def _write_publication_ledger(path: Path, names: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(sorted(names), indent=2) + "\n")
    os.replace(temporary, path)


def publish_training_videos(
    video_dir: Path,
    logger: Any,
    *,
    num_envs: int,
    final_transition_step: int,
    clips: list[Path] | None = None,
) -> list[Path]:
    """Publish ready files with capture axes, deduplicating across process resumes.

    SDK steps are automatic emission counters. A capture sidecar marks successful
    encoding and records exact clocks; an unmarked file is never published.
    """
    if not getattr(logger, "enabled", False):
        return []
    if num_envs <= 0:
        raise ValueError("num_envs must be positive")
    video_dir = Path(video_dir)
    ledger_path = video_dir / _PUBLICATION_LEDGER
    published_names = _read_publication_ledger(ledger_path)
    clips_with_steps: list[tuple[int, Path]] = []
    for clip in clips if clips is not None else video_dir.glob("*.mp4"):
        match = _RECORDER_FILENAME.fullmatch(clip.name)
        if match is not None:
            clips_with_steps.append((int(match.group(1)), clip))
    clips_with_steps.sort()
    newly_published: list[Path] = []
    for capture_env_step, clip in clips_with_steps:
        if clip.name in published_names:
            continue
        sidecar = clip.with_suffix(".capture.json")
        if not sidecar.exists():
            continue
        axes = json.loads(sidecar.read_text())
        logger.log_video(
            clip,
            step=axes["transitions"],
            key="video",
            iteration=axes["iteration"],
            transitions=axes["transitions"],
        )
        published_names.add(clip.name)
        _write_publication_ledger(ledger_path, published_names)
        newly_published.append(clip)
    return newly_published


__all__ = [
    "Any",
    "DEFAULT_TRAINING_VIDEO_INTERVAL",
    "DEFAULT_TRAINING_VIDEO_LENGTH",
    "Path",
    "_PUBLICATION_LEDGER",
    "_RECORDER_FILENAME",
    "_read_publication_ledger",
    "_write_publication_ledger",
    "align_training_video_step",
    "argparse",
    "attach_training_video",
    "bind_training_video",
    "build_training_env",
    "json",
    "os",
    "positive_int",
    "publish_training_videos",
    "re",
    "tempfile",
    "training_video_env_options",
]
