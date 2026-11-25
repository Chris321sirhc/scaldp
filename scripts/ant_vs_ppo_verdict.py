#!/usr/bin/env python
"""Verdict for the preregistered TruDi-vs-PPO Ant-Flat campaign.

Reads the shared evaluator's JSON reports (scripts/eval_ppo_reference.py), places
each on the preregistered transition grid (every 13,107,200 transitions, 10
points), and reports per arm per point the IQM over seeds with a 95% bootstrap
CI. At the final grid point it prints the ADR's verdict:

- TruDi *outperforms* if its IQM is higher than PPO's and the two CIs do not
  overlap.
- TruDi *matches* if its IQM is within 5% of PPO's or above it.
- Otherwise TruDi *falls short*.

The rules are fixed in docs/reports/2026-09-19-ant-vs-ppo/prereg.md (hub ADR
2026-09-19); this script implements them and changes none.

`analysis/` holds adapters and figures for the G1 campaign contracts, not an
IQM/bootstrap helper, so the two statistics live here. IQM is the 25%-trimmed
mean (the rliable convention); the bootstrap resamples the per-seed scores with
replacement. With five seeds both are coarse -- that is what the preregistration
chose, before any result existed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

GRID_POINT_TRANSITIONS = 13_107_200
GRID_POINTS = 10
FINAL_POINT = GRID_POINTS
DEFAULT_SEEDS_PER_ARM = 5
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_MATCH_TOLERANCE = 0.05


def interquartile_mean(values: np.ndarray) -> float:
    """The 25%-trimmed mean: drop the bottom quarter and top quarter, mean the rest.

    For five scores that is the mean of the middle three.
    """
    ordered = np.sort(np.asarray(values, dtype=float))
    count = ordered.size
    if count == 0:
        raise ValueError("no values to average")
    trim = int(math.floor(count * 0.25))
    if count - 2 * trim < 1:
        raise ValueError(f"cannot trim {count} values by 25% on both sides")
    return float(ordered[trim : count - trim].mean())


def bootstrap_iqm_ci(
    values: np.ndarray, samples: int, seed: int
) -> tuple[float, float]:
    """Percentile bootstrap CI of the IQM, resampling the seed scores."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    draws = rng.choice(values, size=(samples, values.size), replace=True)
    estimates = np.array([interquartile_mean(row) for row in draws])
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def _collect_reports(paths: list[Path]) -> list[dict[str, Any]]:
    """Every *.json under the given files/directories, sorted for stable output."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"no such file or directory: {path}")
    reports: list[dict[str, Any]] = []
    for path in files:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path} is not valid JSON: {error}") from error
        report["_source"] = str(path)
        reports.append(report)
    return reports


def group_by_grid(
    reports: list[dict[str, Any]],
    point_transitions: int,
    points: int,
) -> dict[tuple[str, int], dict[int, float]]:
    """(arm, grid point) -> {training seed: mean undiscounted return}.

    The score is the report's ``return_mean``: the mean undiscounted episode
    return over the evaluation's episodes, under the fixed protocol seeds.
    """
    grouped: dict[tuple[str, int], dict[int, float]] = {}
    for report in reports:
        for key in ("arm", "transitions", "training_seed", "return_mean"):
            if report.get(key) is None:
                raise SystemExit(
                    f"{report.get('_source', '<report>')}: missing required key {key!r}"
                )
        arm = str(report["arm"])
        transitions = int(report["transitions"])
        if transitions % point_transitions != 0:
            raise SystemExit(
                f"{report['_source']}: transitions {transitions} is not a multiple of "
                f"the grid interval {point_transitions}"
            )
        point = transitions // point_transitions
        if not 1 <= point <= points:
            raise SystemExit(
                f"{report['_source']}: transitions {transitions} places the checkpoint "
                f"at grid point {point}, outside 1..{points}"
            )
        seed = int(report["training_seed"])
        cell = grouped.setdefault((arm, point), {})
        if seed in cell:
            raise SystemExit(
                f"{report['_source']}: duplicate report for arm {arm} point {point} "
                f"seed {seed} (first seen with return {cell[seed]})"
            )
        cell[seed] = float(report["return_mean"])
    return grouped


def _cell_statistics(
    grouped: dict[tuple[str, int], dict[int, float]],
    arm: str,
    point: int,
    samples: int,
    seed: int,
) -> tuple[float, float, float] | None:
    """IQM and bootstrap CI for one (arm, point) cell; None when it has no data."""
    cell = grouped.get((arm, point))
    if not cell:
        return None
    values = np.array([cell[seed] for seed in sorted(cell)])
    iqm = interquartile_mean(values)
    low, high = bootstrap_iqm_ci(values, samples, seed)
    return iqm, low, high


def decide_verdict(
    ppo: tuple[float, float, float], trudi: tuple[float, float, float], tolerance: float
) -> str:
    """The ADR's verdict rule at the final point, from (IQM, CI low, CI high) pairs."""
    ppo_iqm, _, ppo_high = ppo
    trudi_iqm, trudi_low, trudi_high = trudi
    if trudi_iqm > ppo_iqm and trudi_low > ppo_high:
        return "outperforms"
    if trudi_iqm >= ppo_iqm or abs(trudi_iqm - ppo_iqm) <= tolerance * abs(ppo_iqm):
        return "matches"
    return "falls short"


def build_table(
    grouped: dict[tuple[str, int], dict[int, float]],
    arms: list[str],
    points: int,
    point_transitions: int,
    seeds_expected: int,
    samples: int,
    seed: int,
) -> tuple[list[str], bool]:
    """The grid table lines plus whether every final-point cell is complete."""
    lines: list[str] = []
    complete = True
    header = "| point | transitions | " + " | ".join(f"{arm} IQM [95% CI] (n seeds)" for arm in arms) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (2 + len(arms)))
    for point in range(1, points + 1):
        row = [str(point), f"{point * point_transitions:,}"]
        for arm in arms:
            stats = _cell_statistics(grouped, arm, point, samples, seed)
            if stats is None:
                row.append("--")
                if point == points:
                    complete = False
                continue
            iqm, low, high = stats
            n = len(grouped.get((arm, point), {}))
            if point == points and n < seeds_expected:
                complete = False
            row.append(f"{iqm:.2f} [{low:.2f}, {high:.2f}] (n={n})")
        lines.append("| " + " | ".join(row) + " |")
    return lines, complete


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verdict for the preregistered TruDi-vs-PPO Ant-Flat campaign."
    )
    parser.add_argument("paths", nargs="+", type=Path, help="evaluator JSON files or directories of them")
    parser.add_argument("--point-transitions", type=int, default=GRID_POINT_TRANSITIONS)
    parser.add_argument("--points", type=int, default=GRID_POINTS)
    parser.add_argument("--seeds-expected", type=int, default=DEFAULT_SEEDS_PER_ARM)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--match-tolerance", type=float, default=DEFAULT_MATCH_TOLERANCE)
    parser.add_argument(
        "--arm",
        action="append",
        default=None,
        help="arm name(s) in table order; default: every arm seen, sorted",
    )
    parser.add_argument("--output", type=Path, help="also write the table and verdict to this markdown file")
    args = parser.parse_args()

    reports = _collect_reports(args.paths)
    if not reports:
        raise SystemExit("no evaluator JSON found in the given paths")
    grouped = group_by_grid(reports, args.point_transitions, args.points)
    arms = args.arm or sorted({arm for arm, _ in grouped})
    lines, complete = build_table(
        grouped,
        arms,
        args.points,
        args.point_transitions,
        args.seeds_expected,
        args.bootstrap_samples,
        args.bootstrap_seed,
    )

    verdict_lines: list[str] = []
    ppo_stats = _cell_statistics(grouped, "ppo", args.points, args.bootstrap_samples, args.bootstrap_seed)
    trudi_stats = _cell_statistics(grouped, "trudi", args.points, args.bootstrap_samples, args.bootstrap_seed)
    if ppo_stats is None or trudi_stats is None or not complete:
        verdict_lines.append(
            "VERDICT: unavailable -- the final grid point needs all "
            f"{args.seeds_expected} seeds of both arms; the table above shows what exists."
        )
    else:
        outcome = decide_verdict(ppo_stats, trudi_stats, args.match_tolerance)
        ppo_iqm = ppo_stats[0]
        trudi_iqm = trudi_stats[0]
        gap = (trudi_iqm - ppo_iqm) / abs(ppo_iqm) if ppo_iqm != 0 else float("inf")
        verdict_lines.append(
            f"VERDICT: TruDi {outcome} PPO at the final point "
            f"({args.points * args.point_transitions:,} transitions): "
            f"IQM {trudi_iqm:.2f} vs {ppo_iqm:.2f} ({gap:+.1%})."
        )
        verdict_lines.append(
            "Verdict rule (docs/reports/2026-09-19-ant-vs-ppo/prereg.md): outperforms = higher "
            "IQM with non-overlapping 95% bootstrap CIs; matches = within "
            f"{args.match_tolerance:.0%} of PPO's IQM or above; otherwise falls short."
        )

    text = "\n".join(lines + [""] + verdict_lines) + "\n"
    print(text, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"[ant-vs-ppo-verdict] wrote {args.output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:  # noqa: BLE001 - piping into head is not a failure
        sys.exit(0)
