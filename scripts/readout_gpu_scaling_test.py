"""Readout for the GPU scaling test (kit-trudi-gpu-scaling-test.sbatch).

Reads the three cells' slurm logs, the host nvidia-smi sampler files, and the
trainer JSON lines, then prints one markdown table per terrain and writes the
same content as JSON.

Cell inputs (repeatable flags):
  --cell NAME=SLURM_LOG       once per cell; solo cells' trainer JSON lines are
                              read from this log.
  --sampler NAME=FILE         the cell's [gpu]/[app] sampler file.
  --replica-log NAME:K=FILE   packed cells only: replica K's own trainer log
                              (trainer-r<K>.log next to its run dir).

Per-iteration rules, stated once and applied everywhere:
  - A trainer line is a JSON dict carrying "iteration", "transitions" and
    "seconds"; evaluation reports print as JSON without "seconds".
  - An evaluation runs AFTER its iteration's line is printed, so an evaluation
    line is attributed to the most recent training line ("iteration N ran an
    evaluation"). N is excluded from the seconds median. That excludes one clean
    iteration rather than risk keeping an eval-adjacent one.
  - Iterations 1 and 2 are excluded from the median (iteration 1 carries warp's
    JIT compile); the median only covers iterations >= 3.
  - transitions are cumulative, so a per-iteration throughput is the transition
    delta to the previous line divided by that line's "seconds".
  - The sampler may see several GPUs per node: per timestamp the cell's value is
    the maximum across the [gpu] lines, which is conservative for peaks and
    medians alike. The unambiguous per-PID view is kept separately as the [app]
    peak (sum over the compute processes at one sample).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

MIB_TO_GIB = 1.0 / 1024.0

# Fixed reference values with their sources. Copied verbatim from the W3d-era
# brief; these are W&B/probe measurements, never outputs of this script.
BASELINES = [
    "stairs solo 4096 H100 long runs: W&B peak 19.3-19.4 GiB (72e7b9p3, kbo9llrd, 8ov1kqql), util median 60-67%; "
    "26.8 s/iteration in job 6945319 (iterations 373-376); probe 29.55 s/iteration (job 6622230), probe peak 15.1 GB",
    "slopes solo 4096 H100: W&B peak 49.19 GiB (s0xwwdgk, 250M), util median 59%; "
    "probe 30.41 s/iteration (job 6622231), probe peak 48.2 GB",
]

TRAINING_KEYS = {"iteration", "transitions", "seconds"}


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile on an ascending list (stdlib only)."""
    if not sorted_values:
        return float("nan")
    index = min(len(sorted_values) - 1, max(0, round(fraction * (len(sorted_values) - 1))))
    return sorted_values[index]


def _iter_json_objects(lines: list[str]):
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            yield record


def parse_trainer_stream(lines: list[str]) -> dict:
    """Split a trainer stream into per-iteration rows and evaluation flags."""
    rows: dict[int, dict] = {}
    flagged: set[int] = set()
    last_iteration: int | None = None
    for record in _iter_json_objects(lines):
        if TRAINING_KEYS.issubset(record):
            iteration = int(record["iteration"])
            rows[iteration] = record
            last_iteration = iteration
        elif last_iteration is not None:
            # An evaluation (or any non-training JSON report) belongs to the
            # iteration whose line preceded it; see the module docstring.
            flagged.add(last_iteration)
    return {
        "rows": rows,
        "eval_flagged": flagged,
        "iterations_reached": max(rows) if rows else 0,
    }


def parse_replica_exits(slurm_text: str) -> dict[int, int]:
    exits: dict[int, int] = {}
    for match in re.finditer(r"replica r(\d+) exit=(\d+)", slurm_text):
        exits[int(match.group(1))] = int(match.group(2))
    return exits


def parse_cell_exit(slurm_text: str) -> int | None:
    codes = re.findall(r"===== TruDi GPU scaling test \| terrain=\S+ cell=\S+ exit=(\d+)", slurm_text)
    return int(codes[-1]) if codes else None


def parse_terrain(slurm_text: str) -> str | None:
    match = re.search(r"===== TruDi GPU scaling test \| terrain=(\S+)", slurm_text)
    return match.group(1) if match else None


def parse_sampler(text: str) -> dict:
    """Reduce [gpu]/[app] lines to the per-cell device statistics."""
    per_timestamp: dict[str, dict[str, list[float]]] = {}
    app_sums: dict[str, float] = {}
    for line in text.splitlines():
        tag, _, rest = line.strip().partition(" ")
        if tag == "[gpu]":
            parts = [part.strip() for part in rest.split(",")]
            if len(parts) != 6:
                continue
            timestamp = parts[0]
            bucket = per_timestamp.setdefault(timestamp, {"used": [], "util": [], "power": []})
            bucket["used"].append(float(parts[2]))
            bucket["util"].append(float(parts[3]))
            bucket["power"].append(float(parts[4]))
        elif tag == "[app]":
            host_stamp, _, csv_rest = rest.partition(" ")
            parts = [part.strip() for part in csv_rest.split(",")]
            if len(parts) != 2:
                continue
            timestamp = host_stamp
            app_sums[timestamp] = app_sums.get(timestamp, 0.0) + float(parts[1])
    used_gib: list[float] = []
    utils: list[float] = []
    powers: list[float] = []
    # KIT shows a job only its own GPU. More than one [gpu] line per sample means the
    # max below may be another job's device, so the result says so.
    max_gpus = max((len(bucket["used"]) for bucket in per_timestamp.values()), default=0)
    for bucket in per_timestamp.values():
        # Max across the node's GPUs at one sample; conservative and documented.
        used_gib.append(max(bucket["used"]) * MIB_TO_GIB)
        utils.append(max(bucket["util"]))
        powers.append(max(bucket["power"]))
    used_sorted = sorted(used_gib)
    return {
        "samples": len(used_gib),
        "max_gpus_per_sample": max_gpus,
        "gpu_ambiguous": max_gpus > 1,
        "memory_peak_gib": max(used_gib) if used_gib else None,
        "memory_median_gib": statistics.median(used_gib) if used_gib else None,
        "util_median": statistics.median(utils) if utils else None,
        "util_p90": _percentile(sorted(utils), 0.9) if utils else None,
        "power_median_w": statistics.median(powers) if powers else None,
        "app_peak_gib": (max(app_sums.values()) * MIB_TO_GIB) if app_sums else None,
    }


def replica_stats(stream: dict) -> dict:
    """Median seconds and transitions/s for one replica's parsed trainer stream."""
    rows = stream["rows"]
    flagged = stream["eval_flagged"]
    included = [it for it in sorted(rows) if it >= 3 and it not in flagged]
    seconds = [float(rows[it]["seconds"]) for it in included]
    tps_values: list[float] = []
    for it in included:
        previous = rows.get(it - 1)
        if previous is None:
            continue
        delta = int(rows[it]["transitions"]) - int(previous["transitions"])
        row_seconds = float(rows[it]["seconds"])
        if row_seconds > 0:
            tps_values.append(delta / row_seconds)
    return {
        "iterations_reached": stream["iterations_reached"],
        "iterations_included": len(included),
        "eval_flagged": sorted(flagged),
        "median_seconds": statistics.median(seconds) if seconds else None,
        "median_tps": statistics.median(tps_values) if tps_values else None,
    }


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def collect_cell(name: str, args, replicas_seen: int | None) -> dict:
    cell_paths = dict(spec.split("=", 1) for spec in args.cell)
    sampler_paths = dict(spec.split("=", 1) for spec in args.sampler)
    slurm_path = Path(cell_paths[name])
    slurm_text = read_text(slurm_path)
    sampler_text = read_text(Path(sampler_paths[name]))
    cell: dict = {
        "slurm_log": str(slurm_path),
        "sampler_file": sampler_paths[name],
        "exit": parse_cell_exit(slurm_text),
        "terrain": parse_terrain(slurm_text),
        "sampler": parse_sampler(sampler_text),
    }
    replica_logs: dict[int, Path] = {}
    for spec in args.replica_log:
        key, _, value = spec.partition("=")
        cell_name, _, replica = key.partition(":")
        if cell_name == name:
            replica_logs[int(replica)] = Path(value)
    if replica_logs:
        replicas = {}
        for key, path in sorted(replica_logs.items()):
            stream = parse_trainer_stream(read_text(path).splitlines())
            stats = replica_stats(stream)
            stats["exit"] = parse_replica_exits(slurm_text).get(key)
            stats["log"] = str(path)
            stats["failed"] = bool(stats["exit"]) or stats["iterations_reached"] < 3
            replicas[f"r{key}"] = stats
    else:
        stream = parse_trainer_stream(slurm_text.splitlines())
        stats = replica_stats(stream)
        stats["exit"] = cell["exit"]
        stats["log"] = str(slurm_path)
        stats["failed"] = bool(stats["exit"]) or stats["iterations_reached"] < 3
        replicas = {"r0": stats}
    cell["replicas"] = replicas
    medians = [r["median_seconds"] for r in replicas.values() if r["median_seconds"] is not None]
    cell["median_seconds"] = statistics.median(medians) if medians else None
    tps_values = [r["median_tps"] for r in replicas.values() if r["median_tps"] is not None]
    # Combined throughput is the sum of the replicas' median throughputs.
    cell["combined_tps"] = sum(tps_values) if tps_values else None
    cell["any_failed"] = any(r["failed"] for r in replicas.values())
    return cell


def ratio(numerator, denominator) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def markdown_table(cells: dict, order: list[str], terrain: str) -> str:
    lines: list[str] = [f"## GPU scaling test — {terrain}", ""]
    header = (
        "| cell | replica | exit | iters | median s/iter | tps | mem peak GiB | mem med GiB | "
        "util med % | util p90 % | power med W | app peak GiB |"
    )
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in order:
        cell = cells[name]
        for replica, stats in cell["replicas"].items():
            flag = " FAILED" if stats["failed"] else ""
            lines.append(
                f"| {name}{flag} | {replica} | {stats['exit']} | {stats['iterations_reached']} "
                f"(incl. {stats['iterations_included']}) | {stats['median_seconds']} | {stats['median_tps']} "
                f"| {cell['sampler']['memory_peak_gib']} | {cell['sampler']['memory_median_gib']} "
                f"| {cell['sampler']['util_median']} | {cell['sampler']['util_p90']} "
                f"| {cell['sampler']['power_median_w']} | {cell['sampler']['app_peak_gib']} |"
            )
        lines.append(
            f"| {name} combined | — | {cell['exit']} | — | {cell['median_seconds']} | {cell['combined_tps']} "
            f"| ratios vs solo4096: mem x{ratio(cells[name]['sampler']['memory_peak_gib'], cells['solo4096']['sampler']['memory_peak_gib']) if 'solo4096' in cells else None} "
            f"tps x{ratio(cells[name]['combined_tps'], cells['solo4096']['combined_tps']) if 'solo4096' in cells else None} "
            f"s/iter x{ratio(cells[name]['median_seconds'], cells['solo4096']['median_seconds']) if 'solo4096' in cells else None} | | | | | |"
        )
    lines += ["", "## Baselines (fixed references, sources as stated)", ""]
    lines += [f"- {item}" for item in BASELINES]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Readout for the GPU scaling test: per-cell statistics, ratios vs solo4096, fixed baselines."
    )
    parser.add_argument("--cell", action="append", required=True, metavar="NAME=SLURM_LOG")
    parser.add_argument("--sampler", action="append", required=True, metavar="NAME=FILE")
    parser.add_argument("--replica-log", action="append", default=[], metavar="NAME:K=FILE")
    parser.add_argument("--terrain", help="override; otherwise inferred from the solo4096 log")
    parser.add_argument("--out", type=Path, help="write the JSON result here")
    args = parser.parse_args(argv)

    order = [spec.split("=", 1)[0] for spec in args.cell]
    if set(order) != {"solo4096", "packed2x4096", "solo8192"}:
        parser.error("the three cells solo4096, packed2x4096 and solo8192 are all required")
    cells = {name: collect_cell(name, args, None) for name in order}
    terrain = args.terrain or cells["solo4096"]["terrain"] or "unknown"
    for cell in cells.values():
        cell["ratios_vs_solo4096"] = {
            "memory_peak": ratio(cell["sampler"]["memory_peak_gib"], cells["solo4096"]["sampler"]["memory_peak_gib"]),
            "combined_tps": ratio(cell["combined_tps"], cells["solo4096"]["combined_tps"]),
            "median_seconds": ratio(cell["median_seconds"], cells["solo4096"]["median_seconds"]),
        }
    result = {
        "terrain": terrain,
        "cells": cells,
        "baselines": BASELINES,
        "rules": {
            "median_window": "iterations >= 3",
            "eval_exclusion": "an evaluation report line flags the iteration whose line preceded it",
            "gpu_reduction": "max across the node's GPUs per timestamp; per-PID view kept as app_peak_gib",
            "combined_tps": "sum of the replicas' median throughputs",
        },
    }
    table = markdown_table(cells, order, terrain)
    print(table, end="")
    ambiguous = [name for name, cell in cells.items() if cell["sampler"]["gpu_ambiguous"]]
    if ambiguous:
        print(
            f"warning: cells {ambiguous} saw more than one GPU per sample; "
            "their device statistics may include another job's GPU",
            file=sys.stderr,
        )
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if any(cell["any_failed"] for cell in cells.values()):
        print("at least one replica failed; its sampler statistics are kept", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
