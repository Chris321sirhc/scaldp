#!/usr/bin/env python
"""A3 comparisons: the action-matching student against both preregistered arms.

Reads the shared evaluator's JSON reports for all three Ant-Flat arms (ppo,
trudi, am), reuses the preregistered verdict statistics (IQM over the five
seeds, 95% percentile bootstrap CI -- scripts/ant_vs_ppo_verdict.py, unchanged)
and emits:

- the three-arm grid table,
- per grid point, A3 against Base TruDi and A3 against PPO, labelled with the
  ADR's words only (within 5%, above with disjoint CIs, below -- anything else
  states the raw gap),
- per seed at the final grid point, A3's return minus its own teacher's return
  (the PPO campaign seed's final model_999.pt is that seed's teacher).

A3 is exploratory: it has no win rule, and this script computes none.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ant_vs_ppo_verdict import (  # noqa: E402
    GRID_POINT_TRANSITIONS,
    GRID_POINTS,
    _cell_statistics,
    group_by_grid,
)

MATCH_TOLERANCE = 0.05


def _label(arm: tuple[float, float, float], base: tuple[float, float, float]) -> str:
    """The ADR's words for one grid-point comparison, nothing more."""
    arm_iqm, arm_low, arm_high = arm
    base_iqm, _, base_high = base
    if abs(arm_iqm - base_iqm) <= MATCH_TOLERANCE * abs(base_iqm):
        return "within 5%"
    if arm_iqm > base_iqm:
        return "above with disjoint CIs" if arm_low > base_high else f"above {100 * (arm_iqm / base_iqm - 1):.1f}% (CIs overlap)"
    return "below"


def per_seed_final_gap(
    grouped: dict[tuple[str, int], dict[int, float]], teacher_arm: str = "ppo"
) -> list[tuple[int, float, float, float]]:
    """(seed, teacher return, A3 return, A3 - teacher) at the final grid point."""
    final = GRID_POINTS
    rows = []
    for seed in sorted(grouped[("am", final)]):
        teacher_return = grouped[(teacher_arm, final)][seed]
        am_return = grouped[("am", final)][seed]
        rows.append((seed, teacher_return, am_return, am_return - teacher_return))
    return rows


def curve_figure(
    grouped: dict[tuple[str, int], dict[int, float]],
    arms: list[str],
    samples: int,
    seed: int,
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    colors = {"ppo": "#888888", "trudi": "#1f77b4", "am": "#d62728"}
    labels = {"ppo": "PPO", "trudi": "Base TruDi", "am": "A3 action-matching student"}
    x = np.arange(1, GRID_POINTS + 1) * GRID_POINT_TRANSITIONS / 1e6
    for arm in arms:
        iqms, lows, highs = [], [], []
        for point in range(1, GRID_POINTS + 1):
            stats = _cell_statistics(grouped, arm, point, samples, seed)
            if stats is None:
                iqms.append(np.nan)
                lows.append(np.nan)
                highs.append(np.nan)
                continue
            iqm, low, high = stats
            iqms.append(iqm)
            lows.append(low)
            highs.append(high)
        iqms = np.array(iqms)
        ax.plot(x, iqms, "-o", ms=3.5, lw=1.6, color=colors.get(arm), label=labels.get(arm, arm))
        ax.fill_between(x, lows, highs, alpha=0.15, color=colors.get(arm))
    ax.set_xlabel("training transitions (millions)")
    ax.set_ylabel("mean episode return (IQM over 5 seeds, 95% bootstrap CI)")
    ax.set_title("Ant-Flat: PPO teacher, Base TruDi, and the A3 action-matching student")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"), dpi=150)
    print(f"[ant-a3-comparison] wrote {output} and {output.with_suffix('.png')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="A3 comparisons against both preregistered arms.")
    parser.add_argument("paths", nargs="+", type=Path, help="evaluator JSON files or directories (all three arms)")
    parser.add_argument("--figure", type=Path, help="write the three-arm curve figure here (svg; png beside it)")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="also write the markdown block to this file")
    args = parser.parse_args()

    from ant_vs_ppo_verdict import _collect_reports

    reports = _collect_reports(args.paths)
    grouped = group_by_grid(reports, GRID_POINT_TRANSITIONS, GRID_POINTS)
    arms = ["ppo", "trudi", "am"]
    missing = [(arm, point) for arm in arms for point in range(1, GRID_POINTS + 1) if (arm, point) not in grouped]
    if missing:
        names = sorted({arm for arm, _ in missing})
        print(f"note: incomplete grid for: {names} (table shows what exists)", flush=True)

    lines = ["| point | transitions | PPO IQM [95% CI] | Base TruDi IQM [95% CI] | A3 IQM [95% CI] | A3 vs TruDi | A3 vs PPO |",
             "|" + "---|" * 7]
    for point in range(1, GRID_POINTS + 1):
        stats = {arm: _cell_statistics(grouped, arm, point, args.bootstrap_samples, args.bootstrap_seed) for arm in arms}
        cells = []
        for arm in arms:
            if stats[arm] is None:
                cells.append("--")
            else:
                iqm, low, high = stats[arm]
                cells.append(f"{iqm:.2f} [{low:.2f}, {high:.2f}]")
        if all(value is not None for value in stats.values()):
            vs_trudi = _label(stats["am"], stats["trudi"])
            vs_ppo = _label(stats["am"], stats["ppo"])
        else:
            vs_trudi = vs_ppo = "--"
        row = [str(point), f"{point * GRID_POINT_TRANSITIONS:,}"] + cells + [vs_trudi, vs_ppo]
        lines.append("| " + " | ".join(row) + " |")

    if ("am", GRID_POINTS) in grouped and ("ppo", GRID_POINTS) in grouped:
        lines.append("")
        lines.append("Per seed at the final grid point: A3 return minus its own teacher's return (teacher = PPO campaign seed s, model_999.pt).")
        lines.append("")
        lines.append("| seed | teacher return | A3 return | A3 - teacher |")
        lines.append("|---|---|---|---|")
        for seed, teacher_return, am_return, gap in per_seed_final_gap(grouped):
            lines.append(f"| {seed} | {teacher_return:.2f} | {am_return:.2f} | {gap:+.2f} |")

    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"[ant-a3-comparison] wrote {args.output}", flush=True)
    if args.figure:
        curve_figure(grouped, arms, args.bootstrap_samples, args.bootstrap_seed, args.figure)


if __name__ == "__main__":
    main()
