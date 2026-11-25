#!/usr/bin/env bash
# Resolve (or allocate) one stable run identity in a campaign's locked runs.tsv.
# Usage: run-lookup.sh LOGS_ROOT CAMPAIGN CELL SEED FIRST_JOB RUN_NAME
set -euo pipefail

if (($# != 6)); then
  echo "usage: $0 LOGS_ROOT CAMPAIGN CELL SEED FIRST_JOB RUN_NAME" >&2
  exit 2
fi

python3 - "$@" <<'PY'
import csv
import fcntl
import os
import re
import sys
import tempfile
from pathlib import Path

root, campaign, cell, seed, first_job, proposed_name = sys.argv[1:7]
base = Path(root) / campaign
base.mkdir(parents=True, exist_ok=True)
table = base / "runs.tsv"
lock_path = base / "runs.tsv.lock"
if not re.fullmatch(r"[0-9]+", seed):
    raise SystemExit(f"run-lookup: invalid seed {seed!r}")
if not cell or any(c in cell for c in "\t\r\n"):
    raise SystemExit("run-lookup: cell must be non-empty and contain no tabs/newlines")

with lock_path.open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    rows = []
    if table.exists():
        try:
            with table.open(newline="") as stream:
                reader = csv.reader(stream, delimiter="\t", strict=True)
                header = next(reader, None)
                if header != ["cell", "seed", "run name", "first job"]:
                    raise ValueError("invalid or missing runs.tsv header")
                for line_no, row in enumerate(reader, 2):
                    if len(row) != 4 or any(not value for value in row):
                        raise ValueError(f"corrupt row at line {line_no}")
                    if not re.fullmatch(r"[0-9]+", row[1]):
                        raise ValueError(f"invalid seed at line {line_no}")
                    if any(c in value for value in row for c in "\r\n"):
                        raise ValueError(f"invalid field at line {line_no}")
                    rows.append(row)
        except (OSError, csv.Error, ValueError, UnicodeError) as exc:
            raise SystemExit(f"run-lookup: refusing stale/corrupt {table}: {exc}")
    cells = [row[0] for row in rows]
    if len(cells) != len(set(cells)):
        raise SystemExit(f"run-lookup: duplicated cells in {table}")
    names = [row[2] for row in rows]
    if len(names) != len(set(names)):
        raise SystemExit(f"run-lookup: duplicated run names in {table}")

    matches = [row for row in rows if row[0] == cell]
    if matches:
        row = matches[0]
        if row[1] != seed:
            raise SystemExit(f"run-lookup: cell {cell!r} is locked to seed {row[1]}, not {seed}")
        run_name = row[2]
        state = "existing"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_name) or run_name in {".", ".."}:
            raise SystemExit(f"run-lookup: invalid run name in {table}")
        run_dir = base / run_name
        if run_dir.is_symlink() or not run_dir.is_dir():
            raise SystemExit(f"run-lookup: stale entry for cell {cell!r}; run directory is missing: {run_dir}")
    else:
        state = "new"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", proposed_name) or proposed_name in {".", ".."}:
            raise SystemExit(f"run-lookup: invalid proposed run name {proposed_name!r}")
        run_name = proposed_name
        run_dir = base / run_name
        if run_dir.exists():
            raise SystemExit(f"run-lookup: refusing to claim existing unindexed directory: {run_dir}")
        run_dir.mkdir(parents=True)
        rows.append([cell, seed, run_name, first_job])
        fd, temp_name = tempfile.mkstemp(prefix="runs.tsv.", dir=base, text=True)
        try:
            with os.fdopen(fd, "w", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(["cell", "seed", "run name", "first job"])
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, table)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
    print(f"{run_name}\t{run_dir}\t{state}")
PY
