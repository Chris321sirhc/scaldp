"""Atomic disk-only EF3 output writer with append-only episode streaming."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .interfaces import EpisodeRecord, RunOutcome
from .metrics import REGISTRY, summarize_records


def _safe(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if dataclasses.is_dataclass(value):
        return {
            field.name: _safe(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if field.name != "runtime_factory"
        }
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"result facts cannot serialize {type(value).__name__}")


def _canonical(value: Any) -> bytes:
    return json.dumps(
        _safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256_facts(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: str | Path, value: Any) -> str:
    payload = _canonical(value) + b"\n"
    _atomic_bytes(Path(path), payload)
    return hashlib.sha256(payload).hexdigest()


class ResultWriter:
    """One attempt directory. Constructor persists declarations before rollout."""

    def __init__(
        self,
        directory: str | Path,
        *,
        requested: Any,
        resolved: Any,
        policy: Any,
        metric_ids: Sequence[str] | None = None,
        requested_count: int | None = None,
        analysis_seed: int | None = None,
        bootstrap_replicates: int = 4000,
    ):
        self.directory = Path(directory)
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError(
                "attempt directory is not empty; use a new attempt directory"
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.status_path = self.directory / "status.json"
        if self.status_path.exists():
            try:
                status = json.loads(self.status_path.read_text())
            except Exception as exc:
                raise FileExistsError(
                    "attempt directory has an unreadable status; refusing overwrite"
                ) from exc
            if status.get("state") == "complete":
                raise FileExistsError("completed attempt cannot be overwritten")
            raise FileExistsError(
                "attempt directory already has a status; use a new attempt directory"
            )
        self.metric_ids = tuple(metric_ids or REGISTRY)
        if set(self.metric_ids) - set(REGISTRY):
            raise ValueError("unsupported metric ID")
        self.analysis_seed = analysis_seed
        self.requested_count = requested_count
        self.bootstrap_replicates = bootstrap_replicates
        self.requested_sha256 = self._yaml_json("requested-spec.yaml", requested)
        self.resolved_sha256 = atomic_write_json(
            self.directory / "resolved.json", resolved
        )
        self.policy_sha256 = atomic_write_json(self.directory / "policy.json", policy)
        self._episode_count = 0
        self._records: list[EpisodeRecord] = []
        self._trial_ids: set[int] = set()
        self._outcome_written = False
        self._write_status(
            {
                "schema": "eval-status/v1",
                "state": "running",
                "requested_count": requested_count,
                "actual_count": 0,
                "valid_counts": {},
                "failure_reason": None,
                "input_hashes": self.input_hashes,
            }
        )

    @property
    def input_hashes(self) -> dict[str, str]:
        return {
            "requested_spec_sha256": self.requested_sha256,
            "resolved_sha256": self.resolved_sha256,
            "policy_sha256": self.policy_sha256,
        }

    def _yaml_json(self, filename: str, value: Any) -> str:
        # JSON is valid YAML 1.2 and keeps the same safe, canonical fact encoding.
        payload = _canonical(value) + b"\n"
        _atomic_bytes(self.directory / filename, payload)
        return hashlib.sha256(payload).hexdigest()

    def _write_status(self, status: Mapping[str, Any]) -> None:
        atomic_write_json(self.status_path, status)

    def begin(self, cell: Any, batch_index: int, initial: Any) -> None:
        return None

    def observe(
        self, snapshot: Any, active_env_ids: tuple[int, ...], step_dt: float
    ) -> None:
        return None

    def finish(self, env_id: int, record: EpisodeRecord) -> Mapping[str, Any]:
        return {}

    def episode(self, record: EpisodeRecord) -> None:
        if self._outcome_written:
            raise RuntimeError("cannot append an episode after final outcome")
        if record.trial_id in self._trial_ids:
            raise ValueError(f"duplicate episode trial_id: {record.trial_id}")
        facts = _safe(record)
        # The terminal contract is scalar-only; enforce it at the persistence boundary too.
        if not isinstance(facts.get("terminal"), dict) or not all(
            value is None or type(value) in (str, bool, int, float)
            for value in facts["terminal"].values()
        ):
            raise TypeError(
                "episode terminal facts must be JSON scalars; frames are forbidden"
            )
        payload = _canonical(facts) + b"\n"
        path = self.directory / "episodes.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(fd, "ab", closefd=False) as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            os.close(fd)
        self._episode_count += 1
        self._trial_ids.add(record.trial_id)
        self._records.append(record)

    def outcome(self, outcome: RunOutcome) -> None:
        if self._outcome_written:
            raise RuntimeError("attempt outcome already written")
        self._outcome_written = True
        requested = int(outcome.requested)
        if self.requested_count is not None and requested != self.requested_count:
            outcome_error = f"requested count changed: initialized {self.requested_count}, outcome {requested}"
        else:
            outcome_error = outcome.error
        actual = self._episode_count
        outcome_ids = [record.trial_id for record in outcome.records]
        complete = (
            outcome.state == "complete"
            and outcome_error is None
            and actual == requested
            and len(outcome.records) == actual
            and len(set(outcome_ids)) == actual
            and set(outcome_ids) == self._trial_ids
        )
        if complete:
            state = "complete"
        elif outcome_error:
            state = "failed"
        else:
            state = "incomplete"
        summary = summarize_records(
            self._records,
            self.metric_ids,
            requested_count=requested,
            failure_reason=outcome_error,
            analysis_seed=self.analysis_seed,
            bootstrap_replicates=self.bootstrap_replicates,
        )
        summary["episodes_actual"] = actual
        valid_counts = {
            mid: summary["metrics"][mid]["valid_count"] for mid in self.metric_ids
        }
        summary.update(
            {
                "requested_count": requested,
                "actual_count": actual,
                "state": state,
                "failure_reason": outcome_error,
                "input_hashes": self.input_hashes,
            }
        )
        try:
            summary_hash = atomic_write_json(self.directory / "summary.json", summary)
            self._write_status(
                {
                    "schema": "eval-status/v1",
                    "state": state,
                    "requested_count": requested,
                    "actual_count": actual,
                    "valid_counts": valid_counts,
                    "failure_reason": outcome_error,
                    "summary_sha256": summary_hash,
                    "input_hashes": self.input_hashes,
                }
            )
        except BaseException:
            # A write failure cannot leave an earlier running file looking complete.
            try:
                self._write_status(
                    {
                        "schema": "eval-status/v1",
                        "state": "failed",
                        "requested_count": requested,
                        "actual_count": actual,
                        "valid_counts": valid_counts,
                        "failure_reason": "final_result_write_failed",
                        "input_hashes": self.input_hashes,
                    }
                )
            finally:
                raise


def write_comparison(
    path: str | Path, comparison: Mapping[str, Any], input_files: Sequence[str | Path]
) -> str:
    """Persist comparison verdicts with immutable hashes of every input document."""
    refs = []
    for item in input_files:
        source = Path(item)
        run_dir = source if source.is_dir() else source.parent
        status_path = run_dir / "status.json"
        if not status_path.is_file():
            raise ValueError(f"comparison input has no run status: {source}")
        try:
            status = json.loads(status_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"comparison input status is unreadable: {status_path}"
            ) from exc
        if status.get("state") != "complete":
            raise ValueError(
                f"comparison input is not complete: {source} ({status.get('state')!r})"
            )
        files = sorted(run_dir.iterdir()) if source.is_dir() else [source]
        if source.is_dir():
            files = [
                f
                for f in files
                if f.is_file()
                and f.name
                in {
                    "requested-spec.yaml",
                    "resolved.json",
                    "policy.json",
                    "episodes.jsonl",
                    "summary.json",
                    "status.json",
                }
            ]
        for file_path in files:
            if file_path.is_file():
                data = file_path.read_bytes()
                refs.append(
                    {"path": str(file_path), "sha256": hashlib.sha256(data).hexdigest()}
                )
    payload = {"schema": "eval-comparison/v1", "inputs": refs, "comparison": comparison}
    return atomic_write_json(path, payload)
