"""Scope: run_legs records and operations; composes the declared run owners.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.

Concurrency-safe records for successive legs of one logical run.

Each leg starts in ``leg_pending.json`` and reaches ``legs.jsonl`` exactly once
when it ends. A later invocation closes an abandoned pending leg as failed;
it never guesses where that leg stopped.
"""

from __future__ import annotations

import fcntl
import json
import os
import socket
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal

LEGS_FILE = "legs.jsonl"
PENDING_FILE = "leg_pending.json"
LOCK_FILE = ".run_legs.lock"
TERMINAL_STATES = ("complete", "stopped", "failed")
SCHEMA_VERSION = 1


class ActiveLegError(RuntimeError):
    """A different invocation already owns the pending leg."""


class NoPendingLegError(RuntimeError):
    """An end was requested when this run has no pending leg."""


class InconsistentLegError(RuntimeError):
    """A terminal leg number already exists with different contents."""


@contextmanager
def _locked(run_dir: Path) -> Iterator[None]:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / LOCK_FILE).open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _read_legs(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / LEGS_FILE
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def list_legs(run_dir: str | Path) -> list[dict[str, Any]]:
    """Return terminal leg records in append order, suitable for W&B config."""
    directory = Path(run_dir)
    with _locked(directory):
        return _read_legs(directory)


def _append_once(run_dir: Path, row: dict[str, Any]) -> None:
    rows = _read_legs(run_dir)
    for existing in rows:
        if existing["leg"] == row["leg"]:
            if existing != row:
                raise InconsistentLegError(
                    f"leg {row['leg']} already exists with different contents"
                )
            return
    path = run_dir / LEGS_FILE
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _owner_is_proven_dead(pending: dict[str, Any]) -> bool:
    """Prove local process death; host/job differences are not proof."""
    if pending.get("owner_host") != socket.gethostname():
        return False
    try:
        os.kill(int(pending["owner_pid"]), 0)
    except ProcessLookupError:
        return True
    except (PermissionError, OSError, TypeError, ValueError):
        return False
    return False


def _record(
    pending: dict[str, Any],
    *,
    ended: str,
    end_transitions: int | None,
    end_iterations: int | None,
    slurm_log_path: str | None,
) -> dict[str, Any]:
    pending_log_path = pending.get("slurm_log_path")
    if slurm_log_path is not None and pending_log_path not in (None, slurm_log_path):
        raise InconsistentLegError(
            f"leg {pending['leg']} has Slurm log path {pending_log_path!r}, "
            f"cannot replace it with {slurm_log_path!r}"
        )
    row = {
        key: value
        for key, value in pending.items()
        if key not in ("owner_pid", "owner_host", "owner_job_id")
    }
    row.update(
        ended=ended,
        end_transitions=end_transitions,
        end_iterations=end_iterations,
        slurm_log_path=(
            slurm_log_path if slurm_log_path is not None else pending_log_path
        ),
    )
    return row


def _close_pending(
    run_dir: Path,
    pending: dict[str, Any],
    *,
    ended: str,
    end_transitions: int | None,
    end_iterations: int | None,
    slurm_log_path: str | None,
) -> dict[str, Any]:
    row = _record(
        pending,
        ended=ended,
        end_transitions=end_transitions,
        end_iterations=end_iterations,
        slurm_log_path=slurm_log_path,
    )
    _append_once(run_dir, row)
    (run_dir / PENDING_FILE).unlink(missing_ok=True)
    return row


def recover_pending_leg(
    run_dir: str | Path,
    *,
    confirm_owner_terminated: bool = False,
) -> dict[str, Any] | None:
    """Close a pending leg after proving its owner is dead.

    Same-host process absence is sufficient proof. For another host, an
    inaccessible PID, or any ambiguous state, recovery requires explicit
    human confirmation that the owning job/process has terminated.
    """
    directory = Path(run_dir)
    with _locked(directory):
        path = directory / PENDING_FILE
        if not path.exists():
            return None
        pending = json.loads(path.read_text(encoding="utf-8"))
        if not confirm_owner_terminated and not _owner_is_proven_dead(pending):
            raise ActiveLegError(
                f"cannot prove owner of leg {pending['leg']} is terminated; "
                "verify its job/process has ended, then call "
                "recover_pending_leg(..., confirm_owner_terminated=True)"
            )
        return _close_pending(
            directory,
            pending,
            ended="failed",
            end_transitions=None,
            end_iterations=None,
            slurm_log_path=None,
        )


def start_leg(
    run_dir: str | Path,
    *,
    start_transitions: int | None,
    start_iterations: int | None,
    target_transitions: int | None = None,
    target_iterations: int | None = None,
    job_id: str | None = None,
    array_task_id: str | None = None,
    site: str | None = None,
    source_commit: str | None = None,
    slurm_log_path: str | None = None,
) -> dict[str, Any]:
    """Recover an abandoned leg, then atomically begin the next numbered leg."""
    directory = Path(run_dir)
    recover_pending_leg(directory)
    with _locked(directory):
        pending_path = directory / PENDING_FILE
        if pending_path.exists():
            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            raise ActiveLegError(f"leg {pending['leg']} is already active")
        record = {
            "schema_version": SCHEMA_VERSION,
            "leg": len(_read_legs(directory)) + 1,
            "job_id": job_id if job_id is not None else os.environ.get("SLURM_JOB_ID"),
            "array_task_id": array_task_id
            if array_task_id is not None
            else os.environ.get("SLURM_ARRAY_TASK_ID"),
            "site": site if site is not None else os.environ.get("RUN_SITE"),
            "source_commit": source_commit
            if source_commit is not None
            else (
                os.environ.get("SCALDP_WORKING_COMMIT")
                or os.environ.get("SCALDP_COMMIT")
            ),
            "start_transitions": start_transitions,
            "end_transitions": None,
            "start_iterations": start_iterations,
            "end_iterations": None,
            "target_transitions": target_transitions,
            "target_iterations": target_iterations,
            "slurm_log_path": slurm_log_path,
            "owner_pid": os.getpid(),
            "owner_host": socket.gethostname(),
            "owner_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        _atomic_json(pending_path, record)
        return {
            key: value
            for key, value in record.items()
            if key not in ("owner_pid", "owner_host", "owner_job_id")
        }


def finish_leg(
    run_dir: str | Path,
    *,
    ended: Literal["complete", "stopped", "failed"],
    end_transitions: int | None,
    end_iterations: int | None,
    slurm_log: str | None = None,
) -> dict[str, Any]:
    """Append the active leg's terminal record once and remove its sidecar."""
    if ended not in TERMINAL_STATES:
        raise ValueError(f"ended must be one of {TERMINAL_STATES}, got {ended!r}")
    directory = Path(run_dir)
    with _locked(directory):
        pending_path = directory / PENDING_FILE
        if not pending_path.exists():
            raise NoPendingLegError(f"no pending leg in {directory}")
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
        return _close_pending(
            directory,
            pending,
            ended=ended,
            end_transitions=end_transitions,
            end_iterations=end_iterations,
            slurm_log_path=slurm_log,
        )


__all__ = [
    "ActiveLegError",
    "Any",
    "InconsistentLegError",
    "Iterator",
    "LEGS_FILE",
    "LOCK_FILE",
    "Literal",
    "NoPendingLegError",
    "PENDING_FILE",
    "Path",
    "SCHEMA_VERSION",
    "TERMINAL_STATES",
    "_append_once",
    "_atomic_json",
    "_close_pending",
    "_locked",
    "_owner_is_proven_dead",
    "_read_legs",
    "_record",
    "contextmanager",
    "fcntl",
    "finish_leg",
    "json",
    "list_legs",
    "os",
    "recover_pending_leg",
    "socket",
    "start_leg",
]
