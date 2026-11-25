"""Scope: Shared run lifecycle; composes logger, checkpoint I/O and declared callbacks.
Non-goals: No family metrics, learner logic, admission or resume-policy changes.
Shapes: Existing logger payloads and checkpoint dictionaries.
Dtype/device: No tensor conversion.
RNG: No draws or generator state changes.
Gradients: No graph construction.
State identity: No checkpoint keys added; failures append to a separate local log.
Configuration: RunLogger options pass through unchanged, including strict init/resume.
"""

from __future__ import annotations

import json
import signal
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable


class RunSession:
    """Compose shared duties without a runner superclass.

    Declared callbacks: emit_update's payload factory; report's reporting action;
    close's cleanup and flush_media; install_stop_handler's stop callback.
    Cleanup errors propagate after media flush and logger finish; an active
    training exception wins and chains the cleanup error as its cause.
    Checkpoint/learner errors and initialization errors are never reporting errors.
    """

    def __init__(self, logger: Any, run_dir: Path | None = None) -> None:
        self._logger = logger
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.failures: Counter[str] = Counter()
        self._closed = False
        self._signals: list[tuple[int, Any]] = []

    @classmethod
    def open(cls, enabled: bool, **options: Any) -> RunSession:
        from scaldp.runs.telemetry import RunLogger

        # Deliberately outside report(): init and resume-id refusals stay fatal.
        return cls(RunLogger(enabled, **options), options.get("run_dir"))

    @classmethod
    def attach(cls, logger: Any, run_dir: Path | None = None) -> RunSession:
        if isinstance(logger, cls):
            if logger.run_dir is None and run_dir is not None:
                logger.run_dir = Path(run_dir)
            return logger
        return cls(logger, run_dir)

    @property
    def run_id(self) -> str | None:
        return self._logger.run_id

    @property
    def enabled(self) -> bool:
        return self._logger.enabled

    def _record_failure(self, operation: str, error: Exception) -> None:
        kind = "missing_key" if isinstance(error, KeyError) else operation
        self.failures[kind] += 1
        if self.failures[kind] == 1:
            print(f"[trudi] reporting failure ({kind}): {error}", flush=True)
        if self.run_dir is not None:
            row = dict(
                kind=kind,
                count=self.failures[kind],
                error_type=type(error).__name__,
                message=str(error),
            )
            try:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                with (self.run_dir / "logging_failures.jsonl").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
            except OSError:
                # No recursive reporting through the broken sink.
                if self.failures[kind] == 1:
                    print(
                        "[trudi] could not append the local reporting-failure record",
                        flush=True,
                    )

    def report(self, operation: str, callback: Callable[[], Any]) -> Any:
        """Bound only reporting work; never pass learning or validation here."""
        try:
            return callback()
        except Exception as error:
            self._record_failure(operation, error)
            return None

    def emit_update(
        self, factory: Callable[[], dict[str, Any]], **options: Any
    ) -> None:
        self.report("log", lambda: self._logger.log(factory(), **options))

    def log(self, metrics: dict[str, Any], **options: Any) -> None:
        self.report("log", lambda: self._logger.log(metrics, **options))

    def set_axes(self, **axes: int) -> None:
        # Small historical fixtures omit axes; keep that supported behavior.
        setter = getattr(self._logger, "set_axes", None)
        if callable(setter):
            self.report("axes", lambda: setter(**axes))

    def note(self, name: str, payload: Any) -> None:
        self.report("note", lambda: self._logger.note(name, payload))

    def log_monitor_current(self, metrics: dict[str, Any], **options: Any) -> None:
        self.report("log", lambda: self._logger.log_monitor_current(metrics, **options))

    def log_video(self, path: Path, **options: Any) -> None:
        self.report("media", lambda: self._logger.log_video(path, **options))

    def log_qualitative_video(self, path: Path, **options: Any) -> None:
        self.report(
            "media", lambda: self._logger.log_qualitative_video(path, **options)
        )

    def log_qualitative_videos(self, records: Any, **options: Any) -> None:
        self.report(
            "media", lambda: self._logger.log_qualitative_videos(records, **options)
        )

    @staticmethod
    def write_checkpoint(
        path: Path, payload: dict[str, Any], *, numbered: bool = True
    ) -> None:
        from scaldp.checkpoints.io import save_checkpoint, save_numbered_checkpoint

        (save_numbered_checkpoint if numbered else save_checkpoint)(path, payload)

    @staticmethod
    def publish_final(path: Path) -> Path:
        from scaldp.checkpoints.io import publish_final_checkpoint

        return publish_final_checkpoint(path)

    @staticmethod
    def install_stop_handler(
        callback: Callable[[int], None], *, message: str | None = None
    ) -> Any:
        def handle_stop(signum: int, _frame: Any) -> None:
            if message is not None:
                print(message.format(signum=signum), flush=True)
            callback(signum)

        return signal.signal(signal.SIGTERM, handle_stop)

    def bind_stop(
        self, callback: Callable[[int], None], *, message: str | None = None
    ) -> None:
        previous = self.install_stop_handler(callback, message=message)
        self._signals.append((signal.SIGTERM, previous))

    def training_media_flush(
        self,
        directory: Path,
        *,
        enabled: bool,
        num_envs: int,
        final_transition_step: int,
    ) -> Callable[[], None]:
        """Declare the training-video flush hook shared by the two producers."""

        def flush() -> None:
            if enabled:
                from scaldp.media.training import publish_training_videos

                publish_training_videos(
                    directory,
                    self,
                    num_envs=num_envs,
                    final_transition_step=final_transition_step,
                )

        return flush

    def close(
        self,
        *,
        cleanup: Callable[[], Any] | None = None,
        flush_media: Callable[[], Any] | None = None,
    ) -> None:
        if self._closed:
            return
        self._closed = True
        training_error = sys.exc_info()[1]
        try:
            if cleanup is not None:
                cleanup()
        except BaseException as cleanup_error:
            if training_error is not None:
                raise training_error from cleanup_error
            raise
        finally:
            if flush_media is not None:
                self.report("media_flush", flush_media)
            self.report("finish", self._logger.finish)
            for signum, previous in reversed(self._signals):
                signal.signal(signum, previous)
            self._signals.clear()

    def finish(self) -> None:
        self.close()

    def __enter__(self) -> RunSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = ["RunSession"]
