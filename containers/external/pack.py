#!/usr/bin/env python3
"""List and hash the evidence a finished campaign returns to KIT.

  pack.py --logs LOGS --campaign SLUG --slurm-logs DIR --manifest OUT [--allow-incomplete]

Writes OUT (sha256sum format, paths relative to LOGS) and prints, on stdout,
the file list for rsync --files-from / tar -T, the manifest last. Per run: the
grid (grid.json and every managed cell), the checkpoints grid.json names
(hash-checked), run_complete/identity/legs/provenance/config/metrics, the
training videos and, for offline W&B, the run's offline directory. Campaign:
runs.tsv, deploy records, Slurm output and the runtime receipts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

RUN_FILES = (
    "run_complete.json", "run_identity.json", "legs.jsonl", "provenance.json",
    "resolved_config.yaml", "metrics.jsonl", "eval_preflight.json", "logging.json",
    "logging_failures.jsonl",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files_under(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else []


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--campaign", required=True)
    p.add_argument("--slurm-logs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args()
    logs = a.logs.resolve()
    home = logs / a.campaign
    table = home / "runs.tsv"
    if not table.is_file():
        sys.exit(f"pack: no {table}; nothing was deployed for {a.campaign} under this LOGS")
    with table.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))

    chosen: list[Path] = [table]
    chosen += sorted(home.glob("deploy-*.log"))
    problems: list[str] = []
    for row in rows:
        run = home / row["run name"]
        marker = run / "run_complete.json"
        grid_json = run / "managed-grid" / "grid.json"
        if not marker.is_file():
            problems.append(f"{row['run name']}: training incomplete (no run_complete.json)")
        grid = json.loads(grid_json.read_text()) if grid_json.is_file() else {}
        if grid.get("state") != "complete":
            problems.append(f"{row['run name']}: checkpoint grid not complete")
        chosen += [run / name for name in RUN_FILES if (run / name).is_file()]
        chosen += files_under(run / "managed-grid")
        chosen += files_under(run / "videos")
        for record in grid.get("checkpoints", []):
            checkpoint = run / f"model_{record['transitions']}.pt"
            if not checkpoint.is_file() or sha256(checkpoint) != record["checkpoint_sha256"]:
                problems.append(f"{row['run name']}: {checkpoint.name} missing or not the scored bytes")
                continue
            chosen.append(checkpoint)
        run_id = json.loads(marker.read_text()).get("wandb_run_id") if marker.is_file() else None
        if run_id:
            chosen += [f for d in sorted((logs / "wandb").glob(f"offline-run-*-{run_id}")) for f in files_under(d)]

    slurm_copy = home / "slurm-logs"
    for out in sorted(a.slurm_logs.glob(f"train-{a.campaign}-*.out")):
        slurm_copy.mkdir(exist_ok=True)
        target = slurm_copy / out.name
        shutil.copy2(out, target)
        chosen.append(target)
    chosen += files_under(logs / "receipts")

    if problems:
        print("\n".join("pack: " + line for line in problems), file=sys.stderr)
        if not a.allow_incomplete:
            sys.exit("pack: campaign not finished; wait for the remaining legs or pass --allow-incomplete")

    unique = sorted(dict.fromkeys(path.resolve() for path in chosen))
    lines = [f"{sha256(path)}  {path.relative_to(logs).as_posix()}" for path in unique]
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text("\n".join(lines) + "\n")
    size = sum(path.stat().st_size for path in unique) + a.manifest.stat().st_size
    print(f"pack: {len(rows)} runs, {len(unique)} files, {size / 1e9:.2f} GB", file=sys.stderr)
    for path in unique:
        print(path.relative_to(logs).as_posix())
    print(a.manifest.resolve().relative_to(logs).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
