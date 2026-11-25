#!/usr/bin/env python3
"""Read-only W&B history evidence for one run's step axis.

Two complete scans must agree. ``history`` is sampled and only corroborates
the scans; it cannot prove that an intermediate step is present. No W&B writes.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import time
from datetime import datetime, timezone
from numbers import Real
from typing import Any

try:  # The CPU image has wandb; offline tests can inject a mock.
    import wandb
except ImportError:  # pragma: no cover
    wandb = None


class HistoryError(ValueError):
    """The fetched history cannot establish a single, contiguous run axis."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _rows(rows: Any, key: str, label: str) -> tuple[dict[str, Any], set[tuple[int, Real]]]:
    values: dict[int, Real] = {}
    raw_count = 0
    for row in rows:
        if key not in row:  # W&B history includes rows for unrelated metrics.
            continue
        step, value = row.get("_step"), row[key]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise HistoryError(f"{label}: invalid _step {step!r} for {key}")
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise HistoryError(f"{label}: invalid scalar at step {step}: {value!r}")
        raw_count += 1
        if step in values and values[step] != value:
            raise HistoryError(f"{label}: conflicting values at step {step}: {values[step]!r} != {value!r}")
        values[step] = value
    steps = sorted(values)
    return (
        {"raw_count": raw_count, "unique_count": len(steps),
         "duplicate_count": raw_count - len(steps),
         "first_step": steps[0] if steps else None,
         "last_step": steps[-1] if steps else None},
        set(values.items()),
    )


def _scan(run: Any, page_size: int, key: str) -> Any:
    # Older clients have no use_cache parameter. Never turn a TypeError from
    # inside a supported scan into a second request.
    params = inspect.signature(run.scan_history).parameters
    kwargs: dict[str, Any] = {"keys": [key], "page_size": page_size}
    if "use_cache" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
        kwargs["use_cache"] = False
    return run.scan_history(**kwargs)


def check_run(
    run_path: str,
    key: str = "train/actor_loss",
    step_delta: int = 32,
    boundary: int | None = None,
    *,
    api: Any = None,
    clock: Any = None,
    sleep: Any = None,
    retry_wait: float = 5.0,
) -> dict[str, Any]:
    """Read at most twice; reject conflicting duplicates before any retry."""
    if len(run_path.split("/")) != 3 or not all(run_path.split("/")):
        raise HistoryError("run path must be entity/project/run_id")
    if not key:
        raise HistoryError("scalar key must not be empty")
    if step_delta <= 0 or (boundary is not None and boundary < 0):
        raise HistoryError("step delta must be positive and boundary nonnegative")
    clock = clock or utc_now
    sleep = sleep or time.sleep
    if api is None:
        if wandb is None:
            raise RuntimeError("wandb is required for a live read (run inside the CPU image)")
        api = wandb.Api()
    run = api.run(run_path)
    attempts: list[dict[str, dict[str, Any]]] = []
    series: dict[str, set[tuple[int, Real]]] = {}
    for attempt in range(2):
        reads: dict[str, dict[str, Any]] = {}
        series = {}
        for label, fetch in (
            ("scan_1000", lambda: _scan(run, 1000, key)),
            ("scan_50", lambda: _scan(run, 50, key)),
            ("history_sample", lambda: run.history(samples=10000, keys=[key], pandas=False)),
        ):
            read_at = clock()
            stats, pairs = _rows(fetch(), key, label)
            reads[label] = {"read_at_utc": read_at, **stats}
            series[label] = pairs
        attempts.append(reads)
        if attempt == 0 and any(item["duplicate_count"] for item in reads.values()):
            sleep(retry_wait)
            continue
        break

    if series["scan_1000"] != series["scan_50"]:
        raise HistoryError("scan_1000 and scan_50 disagree on steps or scalar values")
    if not series["scan_1000"]:
        raise HistoryError(f"no {key} scalars in the complete scans")
    if not series["history_sample"] or not series["history_sample"] <= series["scan_1000"]:
        raise HistoryError("sampled history is empty or disagrees with the complete scans")

    steps = sorted(step for step, _ in series["scan_1000"])
    for before, after in zip(steps, steps[1:]):
        if after - before != step_delta:
            raise HistoryError(f"step gap: {before} -> {after}; expected delta {step_delta}")
    if boundary is not None and (boundary not in steps or boundary + step_delta not in steps):
        raise HistoryError(f"boundary {boundary} and next step {boundary + step_delta} must both occur")

    return {
        "run_path": run_path, "scalar_key": key, "expected_step_delta": step_delta,
        "boundary": boundary, "boundary_next_step": boundary + step_delta if boundary is not None else None,
        "first_step": steps[0], "last_step": steps[-1], "unique_count": len(steps),
        "retried": len(attempts) == 2, "retry_wait_seconds": retry_wait if len(attempts) == 2 else 0,
        "reads": attempts, "sampled_history_role": "corroboration_only",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", help="entity/project/run_id")
    parser.add_argument("--key", default="train/actor_loss", help="scalar key (default: train/actor_loss)")
    parser.add_argument("--step-delta", type=int, required=True, help="expected _step difference (e.g. 32 or 1)")
    parser.add_argument("--boundary", type=int, help="last step before continuation; require boundary + delta")
    args = parser.parse_args(argv)
    try:
        evidence = check_run(args.run_path, args.key, args.step_delta, args.boundary)
    except (HistoryError, RuntimeError) as exc:
        print(f"run identity history failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(evidence, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
