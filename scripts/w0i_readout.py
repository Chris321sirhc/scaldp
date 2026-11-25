#!/usr/bin/env python3
"""W-0i exploratory readout: pull the pre-registered comparable metric set from W&B.

Reads the identity comparator and the two box arms, aligns them on the shared transition
grid (all three run 4096 envs x 128 rollout steps, so evaluation steps coincide exactly),
and writes:

* ``<out>/w0i_readout_long.csv`` -- every (run, key, step, value) point;
* ``<out>/w0i_readout_table.md`` -- each key at the pre-registered milestones.

The comparable set and the milestones come from docs/stale/W0i-box-arms-preregistration.md
("the comparable W&B metric set" appendix and "Readouts"). ``return_mean`` is reported in a
separate caveat block, because the tanh-rate route changes its meaning on the box arms.
Nothing here is a verdict: the pre-registration forbids pass/fail thresholds.

Usage (W&B credentials from the environment or ~/.netrc):
    python scripts/w0i_readout.py --out logs/w0i-readout [--teacherbox ID] [--rom ID]
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

PROJECT = "chrismitschmiss/mjlab"
DEFAULT_RUNS = {"identity": "72e7b9p3", "teacherbox": "kbo9llrd", "rom": "8ov1kqql"}
# 500M covers the resume leg (array 6931466); the identity comparator already reaches it.
MILESTONES = (25_000_000, 50_000_000, 100_000_000, 250_000_000, 500_000_000)

COMPARABLE_KEYS = (
    "play_headline/episode_length_mean",
    "play_headline/fall_rate",
    "play_headline/terminated_fraction",
    "play_headline/velocity_tracking_error_mean",
    "play_headline/velocity_tracking_error_yaw_mean",
    "training_bridge/episode_length_mean",
    "training_bridge/fall_rate",
    "training_bridge/terminated_fraction",
    "training_bridge/velocity_tracking_error_mean",
    "training_bridge/velocity_tracking_error_yaw_mean",
    "monitor_current/fall_rate",
    "monitor_current/episode_length_mean",
    "diag/curriculum_audit/distance_mean",
    "train/policy_entropy_unscaled",
    "train/episode_length_mean",
    "diag/env/Episode_Reward/joint_acc_l2",
    "diag/env/Episode_Reward/joint_pos_limits",
    "diag/env/Episode_Reward/is_terminated",
    "diag/env/Episode_Reward/track_linear_velocity",
)
# Reported with the route caveat, never in the comparable table.
CAVEAT_KEYS = (
    "play_headline/return_mean",
    "training_bridge/return_mean",
    "diag/env/Episode_Reward/action_rate_l2",
    "train/critic_boundary_fraction",
    "train/entropy_temperature",
)


def value_at_or_after(points: list[tuple[int, float]], step: int) -> tuple[int, float] | None:
    """First recorded point at or after ``step``: evaluations land on the rollout grid
    multiple at or after each 5M boundary, identically on every run."""
    for point_step, value in points:
        if point_step >= step:
            return point_step, value
    return None


def pull(run_id: str, keys: tuple[str, ...]) -> dict[str, list[tuple[int, float]]]:
    import wandb

    run = wandb.Api(timeout=180).run(f"{PROJECT}/{run_id}")
    series: dict[str, list[tuple[int, float]]] = {}
    for key in keys:
        points = []
        for row in run.history(keys=[key], samples=100_000, pandas=False):
            value = row.get(key)
            step = row.get("_step")
            if isinstance(value, (int, float)) and step is not None and math.isfinite(float(value)):
                points.append((int(step), float(value)))
        series[key] = sorted(points)
    return series


def fmt(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}" if abs(value) < 1000 else f"{value:.0f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    for arm, run_id in DEFAULT_RUNS.items():
        parser.add_argument(f"--{arm}", default=run_id)
    args = parser.parse_args()
    runs = {arm: getattr(args, arm) for arm in DEFAULT_RUNS}
    args.out.mkdir(parents=True, exist_ok=True)

    data = {arm: pull(run_id, COMPARABLE_KEYS + CAVEAT_KEYS) for arm, run_id in runs.items()}

    with (args.out / "w0i_readout_long.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "run_id", "key", "step", "value"])
        for arm, series in data.items():
            for key, points in series.items():
                for step, value in points:
                    writer.writerow([arm, runs[arm], key, step, value])

    lines = [
        "# W-0i readout (exploratory, no verdict)",
        "",
        "Runs: " + ", ".join(f"{arm} `{run_id}`" for arm, run_id in runs.items()) + ".",
        "Each cell is the first recorded point at or after the milestone (step in parentheses).",
        "",
    ]
    for title, keys in (("Comparable across all three", COMPARABLE_KEYS),
                        ("Within-arm or with the route caveat", CAVEAT_KEYS)):
        lines += [f"## {title}", "", "| key | milestone | " + " | ".join(runs) + " |",
                  "|---|---|" + "---|" * len(runs)]
        for key in keys:
            for milestone in MILESTONES:
                cells = []
                for arm in runs:
                    hit = value_at_or_after(data[arm].get(key, []), milestone)
                    cells.append("—" if hit is None else f"{fmt(hit[1])} ({hit[0] / 1e6:.1f}M)")
                lines.append(f"| `{key}` | {milestone / 1e6:.0f}M | " + " | ".join(cells) + " |")
        lines.append("")
    missing = [f"{arm}:{key}" for arm, series in data.items() for key in COMPARABLE_KEYS if not series.get(key)]
    lines += ["## Coverage", "", "Keys with no points: " + (", ".join(missing) if missing else "none") + "."]
    (args.out / "w0i_readout_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'w0i_readout_long.csv'} and {args.out / 'w0i_readout_table.md'}")
    print("keys with no points:", missing or "none")


if __name__ == "__main__":
    main()
