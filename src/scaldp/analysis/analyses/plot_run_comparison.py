#!/usr/bin/env python
"""Overlay evaluation curves from one to eight TruDi run directories.

This output is only a reading aid, not a matched thesis comparison:
action-matching is preliminary privileged-observation projected-PPO control and
eval tasks differ. It must not be used to establish a thesis claim.

    uv run --with matplotlib scripts/plot_run_comparison.py logs/kit/run-a logs/kit/run-b --out logs/comparison

Each run supplies its own ``evaluation_<transitions>.json`` files.  The figure
keeps the same x-axis range for every panel, but each line retains its recorded
cadence and length.  ``--label`` may be repeated once per run, in the same
order as the positional runs; supplying it for only some runs is an error.
Without overrides, labels come from ``task_id`` in ``resolved_config.yaml`` and
fall back to the run-directory name.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

# The palette is categorical, fixed, and assigned in positional input order.
PALETTE = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)
SURFACE = "#fcfcfb"
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8880"
TASK_ID_LINE = re.compile(r"^\s*task_id\s*:\s*(?P<value>.*?)\s*(?:#.*)?$")


def validate_color_count(run_count: int) -> tuple[str, ...]:
    """Return input-order colours, rejecting more runs than the fixed palette."""
    if run_count < 1:
        raise ValueError("need at least one run")
    if run_count > len(PALETTE):
        raise ValueError(
            f"received {run_count} runs, but the fixed palette supports at most {len(PALETTE)}"
        )
    return PALETTE[:run_count]


def resolve_label(run_dir: Path) -> str:
    """Read a top-level YAML ``task_id`` or return the directory name.

    This deliberately parses only the scalar we need, so importing this module
    does not require PyYAML.  Trainer-written resolved configs put ``task_id``
    at the top level.
    """
    config = run_dir / "resolved_config.yaml"
    try:
        lines = config.read_text(encoding="utf-8").splitlines()
    except OSError:
        return run_dir.name

    for line in lines:
        match = TASK_ID_LINE.match(line)
        if not match:
            continue
        value = match.group("value").strip()
        if not value or value in {"null", "Null", "NULL", "~"}:
            break
        if value[:1] in {"'", '"'}:
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                value = value.strip("'\"")
        if isinstance(value, str) and value:
            return value
        break
    return run_dir.name


def load_series(run_dir: Path) -> list[dict[str, Any]]:
    """Load valid evaluation records, ordered by their recorded transitions."""
    files = sorted(run_dir.glob("evaluation_*.json"))
    if not files:
        raise ValueError(f"no evaluation_*.json files under {run_dir}")

    rows: list[dict[str, Any]] = []
    for path in files:
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            float(row["transitions"])
        except (
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            print(f"warning: ignoring {path}: {error}", file=sys.stderr)
            continue
        rows.append(row)
    if not rows:
        raise ValueError(f"no readable evaluation records under {run_dir}")
    return sorted(rows, key=lambda row: float(row["transitions"]))


def metric_points(
    rows: Iterable[dict[str, Any]], field: str
) -> tuple[list[float], list[float]]:
    """Return finite transition/value pairs, skipping absent or malformed fields."""
    points: list[tuple[float, float]] = []
    for row in rows:
        try:
            transition = float(row["transitions"]) / 1e6
            value = float(row[field])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(transition) and math.isfinite(value):
            points.append((transition, value))
    return [point[0] for point in points], [point[1] for point in points]


def style_axes(ax: Any, ylabel: str, *, xlabel: bool = False) -> None:
    """Apply the light-surface treatment shared with plot_eval_curves.py."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=INK_3, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_3)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    if xlabel:
        ax.set_xlabel("transitions (millions)", color=INK_2, fontsize=9)


def plot_metric(
    ax: Any,
    series: Sequence[list[dict[str, Any]]],
    labels: Sequence[str],
    colors: Sequence[str],
    field: str,
) -> None:
    """Draw one metric without inventing points for runs that did not log it."""
    any_points = False
    for rows, label, color in zip(series, labels, colors):
        x, y = metric_points(rows, field)
        if not x:
            print(f"warning: {label} has no finite {field} values", file=sys.stderr)
            continue
        ax.plot(x, y, color=color, linewidth=2, label=label)
        any_points = True
    if not any_points:
        ax.text(
            0.5,
            0.5,
            "no recorded values",
            transform=ax.transAxes,
            color=INK_2,
            fontsize=9,
            ha="center",
            va="center",
        )


def comparison_figure(
    series: Sequence[list[dict[str, Any]]],
    labels: Sequence[str],
    colors: Sequence[str],
    out: Path,
) -> None:
    """Write the four-panel shared-x-axis comparison figure.

    Matplotlib stays local to this function so label and palette helpers remain
    importable by host-light tests without the optional plotting dependency.
    """
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), dpi=200, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    panels = (
        (axes[0, 0], "return_mean", "Episode return", "Return"),
        (axes[0, 1], "fall_rate", "Fall rate", "Fall rate"),
        (
            axes[1, 0],
            "velocity_tracking_error_mean",
            "Tracking error",
            "Linear velocity tracking error",
        ),
        (axes[1, 1], "episode_length_mean", "Steps", "Mean episode length"),
    )
    for index, (ax, field, ylabel, title) in enumerate(panels):
        plot_metric(ax, series, labels, colors, field)
        if field == "fall_rate":
            ax.set_ylim(-0.03, 1.03)
        style_axes(ax, ylabel, xlabel=index >= 2)
        ax.set_title(title, color=INK, fontsize=10, loc="left")

    if len(labels) >= 2:
        handles = [
            plt.Line2D([], [], color=color, linewidth=2, label=label)
            for label, color in zip(labels, colors)
        ]
        legend = fig.legend(
            handles=handles,
            frameon=False,
            fontsize=8,
            labelspacing=0.6,
            handlelength=2.2,
            ncol=1,
            loc="center left",
            bbox_to_anchor=(0.79, 0.5),
        )
        for text in legend.get_texts():
            text.set_color(INK_2)

    fig.suptitle("Run comparison", color=INK, fontsize=12, x=0.007, ha="left", y=0.988)
    fig.text(
        0.007,
        0.948,
        "Reading aid only — evaluation tasks and training conditions are not matched.",
        color=INK_2,
        fontsize=8,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.008, 0.77, 0.91), h_pad=2.6)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="+",
        type=Path,
        metavar="RUN",
        help="run directories to compare, in colour order",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/comparison"),
        help="output directory; writes run-comparison.png inside it (default: logs/comparison)",
    )
    parser.add_argument(
        "--label",
        action="append",
        default=None,
        metavar="TEXT",
        help="override one label; repeat once for every RUN, in RUN order",
    )
    return parser


def main() -> None:
    args = parser().parse_args()
    try:
        colors = validate_color_count(len(args.runs))
        if args.label is not None and len(args.label) != len(args.runs):
            raise ValueError(
                "--label must be supplied once for every RUN, in RUN order"
            )
        series = [load_series(run) for run in args.runs]
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error

    labels = args.label or [resolve_label(run) for run in args.runs]
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "run-comparison.png"
    comparison_figure(series, labels, colors, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
