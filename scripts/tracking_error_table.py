#!/usr/bin/env python
"""Tabulate `velocity_tracking_error_mean` against the error a motionless robot scores.

`return_mean`, `episode_length_mean` and `fall_rate` all saturate on a policy that
survives without going anywhere, so none of them can say whether the G1 is walking.
`velocity_tracking_error_mean` can, but only if you know what to compare it against.
It has a hard floor (0.0, perfect tracking) and a hard null: a robot whose body
velocity is zero scores exactly the mean magnitude of the commanded twist. This
script computes that null from the command contract and prints the gap the policy
actually closes.

    scripts/tracking_error_table.py logs/kit/w0e-trudi/stairs [more runs ...]
    scripts/tracking_error_table.py logs/kit/base100m-identity-*  --condition play_headline

Reads only the run's own `evaluation_*.json` and `monitor_current_*.json`, so a table
cannot drift from the evidence. No dependencies beyond the standard library.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

# The G1 velocity command contract, from
# unitree_rl_mjlab/src/tasks/velocity/config/g1/env_cfgs.py:103-105 and
# unitree_rl_mjlab/src/tasks/velocity/velocity_env_cfg.py:168-169.
LIN_VEL_X = (0.0, 1.0)
ANG_VEL_Z = (-1.0, 1.0)
REL_STANDING_ENVS = 0.05
# UniformVelocityCommand zeroes the whole 3-vector when its norm falls at or below
# this (mdp/velocity_command.py:79), which nudges the null down very slightly.
ZERO_COMMAND_NORM = 0.1

# `play=True` widens lateral for interactive steering (env_cfgs.py:198) and the
# re-pin at env_cfgs.py:276-282 only fires when `play_levels` is passed, which no
# registration does. Runs whose evaluation carries named conditions patch it back
# to zero (trudi/mjlab.py:160); runs without conditions were measured with it open.
LATERAL_BARE_PLAY = (-0.5, 0.5)
LATERAL_PINNED = (0.0, 0.0)

METRICS = (
    "return_mean",
    "episode_length_mean",
    "fall_rate",
    "velocity_tracking_error_mean",
    "velocity_tracking_error_yaw_mean",
)


def motionless_null(lateral: tuple[float, float], samples: int = 400_000) -> tuple[float, float]:
    """Linear and yaw tracking error of a robot whose body twist is identically zero.

    Monte Carlo rather than closed form because the command's own zeroing rule and
    the standing-env fraction both bite, and a 400k draw is exact to three decimals
    at a cost of well under a second.
    """
    rng = random.Random(0)
    lin = yaw = 0.0
    for _ in range(samples):
        if rng.random() < REL_STANDING_ENVS:
            continue  # standing env: the command is zero, so a still robot is perfect
        vx = rng.uniform(*LIN_VEL_X)
        vy = rng.uniform(*lateral)
        wz = rng.uniform(*ANG_VEL_Z)
        if math.sqrt(vx * vx + vy * vy + wz * wz) <= ZERO_COMMAND_NORM:
            continue
        lin += math.hypot(vx, vy)
        yaw += abs(wz)
    return lin / samples, yaw / samples


def read_records(run: Path, condition: str | None) -> list[dict]:
    """Every evaluation record in a run directory, oldest first.

    Two writers are in play. The W0e-era runner emitted flat keys; the campaigns
    that carry named evaluation conditions emit `<condition>/<key>`. Accept both,
    and say so rather than silently reading the wrong half.
    """
    rows: list[dict] = []
    for path in sorted(run.glob("evaluation_*.json")) + sorted(run.glob("monitor_current_*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        # monitor_current nests its numbers one level down.
        flat = raw.get("metrics", raw)
        prefixes = sorted({k.rsplit("/", 1)[0] for k in flat if "/" in k})
        if prefixes:
            chosen = condition or prefixes[0]
            if chosen not in prefixes:
                raise SystemExit(f"{path}: condition {chosen!r} not among {prefixes}")
            picked = {k.split("/", 1)[1]: v for k, v in flat.items() if k.startswith(chosen + "/")}
            lateral = LATERAL_PINNED
        else:
            chosen = "monitor_current" if path.name.startswith("monitor") else "bare_play"
            picked = flat
            lateral = LATERAL_PINNED if chosen == "monitor_current" else LATERAL_BARE_PLAY
        picked["transitions"] = int(path.stem.rsplit("_", 1)[-1])
        picked["condition"] = chosen
        picked["lateral"] = lateral
        rows.append(picked)
    if not rows:
        raise SystemExit(f"no evaluation_*.json or monitor_current_*.json under {run}")
    rows.sort(key=lambda row: (row["condition"], row["transitions"]))
    return rows


def gap_closed(error: float, null: float) -> float:
    """Fraction of the distance from motionless to perfect that the policy covers."""
    return (null - error) / null


def format_run(run: Path, rows: list[dict]) -> list[str]:
    out = [f"### {run.name}", ""]
    for condition in dict.fromkeys(row["condition"] for row in rows):
        series = [row for row in rows if row["condition"] == condition]
        lin_null, yaw_null = motionless_null(series[0]["lateral"])
        out += [
            f"Condition `{condition}`. Motionless robot scores "
            f"`err_xy` {lin_null:.3f} m/s and `err_yaw` {yaw_null:.3f} rad/s "
            f"(lateral {series[0]['lateral']}).",
            "",
            "| transitions | return | ep. length | fall | err_xy | gap closed | err_yaw | gap closed |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in series:
            err = row.get("velocity_tracking_error_mean")
            yaw = row.get("velocity_tracking_error_yaw_mean")
            if err is None or yaw is None:
                # A task with no `fell_over` term publishes None rather than a zero
                # that would read as a measurement; the same applies here.
                out.append(f"| {row['transitions']:,} | — | — | — | absent | — | absent | — |")
                continue
            out.append(
                f"| {row['transitions']:,} | {row['return_mean']:.2f} "
                f"| {row['episode_length_mean']:.1f} | {row['fall_rate']:.2f} "
                f"| {err:.3f} | {gap_closed(err, lin_null):+.1%} "
                f"| {yaw:.3f} | {gap_closed(yaw, yaw_null):+.1%} |"
            )
        out.append("")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--condition",
        help="named evaluation condition to read (default: the first present, alphabetically)",
    )
    parser.add_argument("--terminal-only", action="store_true", help="only the last record per condition")
    args = parser.parse_args()

    lines: list[str] = []
    for run in args.runs:
        rows = read_records(run, args.condition)
        if args.terminal_only:
            last = {row["condition"]: row for row in rows}
            rows = list(last.values())
        lines += format_run(run, rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
