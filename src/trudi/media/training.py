"""Compatibility forwarder. Logic lives in scaldp.media.training.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.media.training import (
    Any,
    DEFAULT_TRAINING_VIDEO_INTERVAL,
    DEFAULT_TRAINING_VIDEO_LENGTH,
    Path,
    _PUBLICATION_LEDGER,
    _RECORDER_FILENAME,
    _read_publication_ledger,
    _write_publication_ledger,
    align_training_video_step,
    argparse,
    attach_training_video,
    bind_training_video,
    build_training_env,
    json,
    os,
    positive_int,
    publish_training_videos,
    re,
    tempfile,
    training_video_env_options,
)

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
