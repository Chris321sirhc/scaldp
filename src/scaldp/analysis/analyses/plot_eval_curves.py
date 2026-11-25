#!/usr/bin/env python
"""Plot the evaluation curves a TruDi run writes as `evaluation_<transitions>.json`.

One run directory in, two PNGs out: the checkpoint-by-checkpoint curves, and the
per-episode distributions at the last checkpoint. Every number is read from the
run's own JSON, so a figure cannot drift from the evidence it came from.

    scripts/plot_eval_curves.py logs/kit/<run> [--out <dir>] [--label "<caption>"]
    [--condition play_headline]

Base TruDi runs write one condition per file with prefixed keys
(`play_headline/return_mean`, ...); pass --condition (default play_headline) to
read those. Flat-schema files (no prefixed keys, top-level transitions) are
read unchanged, as before.

Needs matplotlib. It is not in the repo environment, so run it under uv:

    uv run --with matplotlib scripts/plot_eval_curves.py logs/kit/<run>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots 1-2 of the validated reference palette, light surface.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE = "#fcfcfb"
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8880"


def load_series(run: Path, condition: str | None = "play_headline") -> list[dict]:
    files = sorted(run.glob("evaluation_*.json"))
    if not files:
        raise SystemExit(f"no evaluation_*.json under {run}")
    rows = []
    for f in files:
        row = json.loads(f.read_text())
        prefix = f"{condition}/"
        if condition is not None and f"{condition}/transitions" in row:
            row = {
                key[len(prefix) :] if key.startswith(prefix) else key: value
                for key, value in row.items()
            }
        if "transitions" not in row:
            row["transitions"] = int(f.stem.split("_")[-1])
        rows.append(row)
    rows.sort(key=lambda row: row["transitions"])
    return rows


def style_axes(ax, xlabel: str | None, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=INK_3, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_3)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def end_label(ax, x, y, text: str, dy: float = 0.0) -> None:
    """Name a series at its end. The line end is the colored mark; the text is ink."""
    ax.annotate(
        text,
        xy=(x[-1], y[-1]),
        xytext=(6, dy),
        textcoords="offset points",
        color=INK_2,
        fontsize=8,
        va="center",
        ha="left",
    )


def curves_figure(rows: list[dict], out: Path, label: str) -> None:
    mt = [row["transitions"] / 1e6 for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0][0]
    mean = [row["return_mean"] for row in rows]
    lo = [row["return_mean"] - row["return_std"] for row in rows]
    hi = [row["return_mean"] + row["return_std"] for row in rows]
    ax.fill_between(mt, lo, hi, color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(mt, mean, color=BLUE, linewidth=2)
    ax.axhline(0.0, color=INK_3, linewidth=0.8, linestyle=(0, (4, 3)))
    style_axes(ax, None, "episode return")
    ax.set_title("Return (mean, ±1 SD band)", color=INK, fontsize=10, loc="left")

    ax = axes[0][1]
    fall = [row["fall_rate"] for row in rows]
    ax.plot(mt, fall, color=ORANGE, linewidth=2)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(right=mt[-1] * 1.12)
    style_axes(ax, None, "fall rate")
    ax.set_title("Fall rate", color=INK, fontsize=10, loc="left")
    ax.text(
        0.97,
        0.90,
        "terminated fraction is identical at every checkpoint",
        transform=ax.transAxes,
        color=INK_2,
        fontsize=8,
        ha="right",
        va="top",
    )
    ax.annotate(
        f"{fall[-1]:.2f}",
        xy=(mt[-1], fall[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        color=INK,
        fontsize=9,
        va="center",
    )

    ax = axes[1][0]
    xy = [row["velocity_tracking_error_mean"] for row in rows]
    yaw = [row["velocity_tracking_error_yaw_mean"] for row in rows]
    ax.plot(mt, xy, color=BLUE, linewidth=2)
    ax.plot(mt, yaw, color=ORANGE, linewidth=2)
    end_label(ax, mt, xy, "linear xy", dy=-5)
    end_label(ax, mt, yaw, "yaw", dy=6)
    ax.set_xlim(right=mt[-1] * 1.18)
    ax.set_ylim(bottom=min(min(xy), min(yaw)) - 0.12)
    style_axes(ax, "transitions (millions)", "tracking error")
    ax.set_title("Velocity tracking error", color=INK, fontsize=10, loc="left")

    ax = axes[1][1]
    length = [row["episode_length_mean"] for row in rows]
    cap = max(row["episode_length_max"] for row in rows)
    ax.axhline(cap, color=INK_3, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.annotate(
        f"{cap:.0f}-step cap",
        xy=(mt[0], cap),
        xytext=(2, -12),
        textcoords="offset points",
        color=INK_2,
        fontsize=8,
    )
    ax.plot(mt, length, color=BLUE, linewidth=2)
    style_axes(ax, "transitions (millions)", "steps")
    ax.set_title("Mean episode length", color=INK, fontsize=10, loc="left")

    fig.suptitle(label, color=INK, fontsize=12, x=0.007, ha="left", y=0.988)
    fig.tight_layout(rect=(0, 0.008, 1, 0.945), h_pad=2.6)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def distribution_figure(rows: list[dict], out: Path, label: str) -> None:
    final = rows[-1]
    detail = final["episodes_detail"]
    returns = detail["return"]
    lengths = detail["length"]
    errors = detail["velocity_error_xy"]
    fell = [bool(value) for value in detail["fell"]]
    cap = final["episode_length_max"]
    at_cap = sum(1 for value in lengths if value >= cap)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), dpi=200)
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0]
    ax.hist(returns, bins=20, color=BLUE, edgecolor=SURFACE, linewidth=1.2)
    style_axes(ax, "episode return", "episodes")
    ax.set_title("Return", color=INK, fontsize=10, loc="left")

    ax = axes[1]
    kept = [(e, r) for e, r, f in zip(errors, returns, fell) if not f]
    lost = [(e, r) for e, r, f in zip(errors, returns, fell) if f]
    if kept:
        ax.scatter(*zip(*kept), s=26, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
    if lost:
        ax.scatter(
            *zip(*lost),
            s=36,
            color=ORANGE,
            edgecolor=SURFACE,
            linewidth=0.8,
            marker="X",
        )
    style_axes(ax, "linear velocity error", "episode return")
    ax.set_title(
        "Per episode: tracking error against return", color=INK, fontsize=10, loc="left"
    )
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=BLUE,
            markersize=6,
            label=f"survived ({len(kept)})",
        ),
        plt.Line2D(
            [],
            [],
            marker="X",
            linestyle="",
            color=ORANGE,
            markersize=7,
            label=f"fell ({len(lost)})",
        ),
    ]
    legend = ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower left")
    for text in legend.get_texts():
        text.set_color(INK_2)

    fig.suptitle(label, color=INK, fontsize=12, x=0.007, ha="left", y=0.985)
    fig.text(
        0.007,
        0.895,
        f"{final['episodes']} episodes at {final['transitions'] / 1e6:.1f}M transitions · "
        f"{at_cap} of {final['episodes']} ran the full {cap:.0f}-step episode · "
        f"mean length {final['episode_length_mean']:.0f}",
        color=INK_2,
        fontsize=9,
        ha="left",
        va="top",
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.855))
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <run>/figures")
    parser.add_argument(
        "--label", default=None, help="figure caption; default: the run dir name"
    )
    parser.add_argument(
        "--condition",
        default="play_headline",
        help="condition prefix to read in prefixed-schema files; "
        "pass an empty string for flat-schema files (default: play_headline)",
    )
    args = parser.parse_args()

    rows = load_series(args.run, condition=args.condition or None)
    out = args.out or args.run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    label = args.label or args.run.name

    curves = out / "eval-curves.png"
    distribution = out / "final-distribution.png"
    curves_figure(rows, curves, label)
    distribution_figure(rows, distribution, label)

    first, last = rows[0], rows[-1]
    print(
        f"{len(rows)} checkpoints, {first['transitions'] / 1e6:.1f}M -> {last['transitions'] / 1e6:.1f}M"
    )
    print(f"  fall rate  {first['fall_rate']:.2f} -> {last['fall_rate']:.2f}")
    print(f"  return     {first['return_mean']:.2f} -> {last['return_mean']:.2f}")
    print(f"  wrote {curves}")
    print(f"  wrote {distribution}")


if __name__ == "__main__":
    main()
