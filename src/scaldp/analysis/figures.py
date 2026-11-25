"""Figure rendering helpers (matplotlib, imported lazily and only here).

The migrated figures preserve the appearance of the existing scripts:
scripts/plot_eval_curves.py, scripts/plot_run_comparison.py, and
docs/current/term-size-readout-2026-09-16/plots.py. Copy their drawing code
verbatim where possible; do not redesign layout, palette, or captions.

Determinism: Agg backend, fixed rcParams, no timestamps in output metadata.
PNG bytes must be stable across reruns on the same library versions.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

SURFACE = "#fcfcfb"
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8880"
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
READOUT_COLORS = PALETTE
READOUT_INK, READOUT_MUTED, READOUT_GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"

# Fixed salt so generated SVG element ids never depend on process randomness.
_SVG_HASH_SALT = "scaldp-analysis-runner-v1"


def mpl():
    """Import and configure matplotlib lazily; returns matplotlib.pyplot.

    Agg only, no display, and a fixed rcParams digest so bytes are stable.
    Every figure function in the analyses goes through this accessor; nothing
    imports matplotlib at module import time.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": _SVG_HASH_SALT})
    return plt


def readout_style(plt: Any):
    """Apply the term-size readout style only while rendering."""
    return plt.rc_context(
        {
            "font.size": 9,
            "axes.edgecolor": READOUT_MUTED,
            "axes.labelcolor": READOUT_INK,
            "xtick.color": READOUT_MUTED,
            "ytick.color": READOUT_MUTED,
            "axes.grid": True,
            "grid.color": READOUT_GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
        }
    )


def smooth(values: Any, k: int = 9) -> Any:
    """Edge-padded moving mean over numpy arrays (term-size readout parity:
    np.pad edge + np.convolve ones/k, mode='valid'). NaN propagates exactly
    as in plots.py: any NaN inside a window makes that output NaN."""
    import numpy as np

    y = np.asarray(values, float)
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def style_axes(ax: Any, ylabel: str, *, xlabel: bool = False) -> None:
    """The light-surface treatment shared with plot_run_comparison.py."""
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


def style_axes_eval(ax: Any, xlabel: str | None, ylabel: str) -> None:
    """The plot_eval_curves.py variant: optional xlabel string, ylabel second."""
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


def end_label(ax: Any, x, y, text: str, dy: float = 0.0) -> None:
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


def curves_figure(rows: list[dict], out: Any, label: str) -> None:
    """The 2x2 checkpoint-curve figure, migrated verbatim from
    scripts/plot_eval_curves.py (same palette, titles, bands, captions)."""
    plt = mpl()
    BLUE, ORANGE = PALETTE[0], PALETTE[1]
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
    style_axes_eval(ax, None, "episode return")
    ax.set_title("Return (mean, ±1 SD band)", color=INK, fontsize=10, loc="left")

    ax = axes[0][1]
    fall = [row["fall_rate"] for row in rows]
    ax.plot(mt, fall, color=ORANGE, linewidth=2)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(right=mt[-1] * 1.12)
    style_axes_eval(ax, None, "fall rate")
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
    style_axes_eval(ax, "transitions (millions)", "tracking error")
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
    style_axes_eval(ax, "transitions (millions)", "steps")
    ax.set_title("Mean episode length", color=INK, fontsize=10, loc="left")

    fig.suptitle(label, color=INK, fontsize=12, x=0.007, ha="left", y=0.988)
    fig.tight_layout(rect=(0, 0.008, 1, 0.945), h_pad=2.6)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def distribution_figure(rows: list[dict], out: Any, label: str) -> None:
    """The per-episode final-checkpoint distributions, migrated verbatim from
    scripts/plot_eval_curves.py."""
    plt = mpl()
    BLUE, ORANGE = PALETTE[0], PALETTE[1]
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
    style_axes_eval(ax, "episode return", "episodes")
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
    style_axes_eval(ax, "linear velocity error", "episode return")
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


def comparison_figure(series, labels, colors, out) -> None:
    """Write the four-panel shared-x-axis comparison figure, migrated verbatim
    from scripts/plot_run_comparison.py (palette positional, reading-aid
    caption)."""
    plt = mpl()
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
        _plot_metric(ax, series, labels, colors, field)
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


def _plot_metric(ax: Any, series, labels, colors, field: str) -> None:
    """One metric without inventing points for runs that did not log it
    (verbatim from plot_run_comparison.py, warnings returned not printed)."""
    any_points = False
    for rows, label, color in zip(series, labels, colors):
        x, y = _metric_points(rows, field)
        if not x:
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


def _metric_points(rows, field: str) -> tuple[list[float], list[float]]:
    """Finite transition/value pairs, skipping absent or malformed fields."""
    import math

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


# ---------------------------------------------------------------------------
# Comparable-figures helpers (shared_metrics / ppo_training_curves)
# ---------------------------------------------------------------------------


# Slot pairs that read as one colour: two shades of one hue family
# (pink/red, teal/green, orange/yellow, blue/purple). A figure never gives
# two runs one of these pairs while a better slot remains.
PALETTE_SIMILAR = ((4, 7), (2, 5), (1, 3), (0, 6))


def _similar_slot(slot: int) -> int | None:
    for first, second in PALETTE_SIMILAR:
        if slot == first:
            return second
        if slot == second:
            return first
    return None


def _ring_distance(first: int, second: int) -> int:
    step = abs(first - second)
    return min(step, len(PALETTE) - step)


def stable_colours(run_ids: list[str]) -> dict[str, str]:
    """A colour per run identity, deterministic for the figure's run set.

    Identities are allocated in sha256 order, so input order never matters,
    and each run prefers the palette slot its identity hashes to. A slot
    qualifies while it is free and clashes with no earlier slot: not the
    same slot, not a palette neighbour, not the PALETTE_SIMILAR partner.
    The clash rules give way in order as the palette fills — a figure of up
    to three runs never shares a slot, never takes a neighbouring one, and
    never takes a similar pair; a fourth keeps the similar-pair rule but may
    sit next to an earlier slot; beyond four only distinct slots remain
    guaranteed. More runs than palette slots raise: the fixed palette cannot
    keep identities apart.

    The same run set draws the same colours in every figure, and a run keeps
    its hash slot in every figure where no co-runner clashes with it.
    """

    def digest_of(run_id: str) -> bytes:
        return hashlib.sha256(run_id.encode("utf-8")).digest()

    identities = sorted(set(run_ids), key=digest_of)
    if len(identities) > len(PALETTE):
        raise ValueError(
            f"{len(identities)} runs exceed the fixed palette of {len(PALETTE)}"
        )
    assigned: dict[str, str] = {}
    taken: set[int] = set()
    for run_id in identities:
        digest = digest_of(run_id)
        preferred = int.from_bytes(digest[:8], "big") % len(PALETTE)
        probe = [(preferred + step) % len(PALETTE) for step in range(len(PALETTE))]
        slot = next(
            (
                candidate
                for candidate in probe
                if candidate not in taken
                and _similar_slot(candidate) not in taken
                and all(_ring_distance(candidate, other) >= 2 for other in taken)
            ),
            None,
        )
        if slot is None:
            slot = next(
                (
                    candidate
                    for candidate in probe
                    if candidate not in taken and _similar_slot(candidate) not in taken
                ),
                None,
            )
        if slot is None:
            slot = next(candidate for candidate in probe if candidate not in taken)
        taken.add(slot)
        assigned[run_id] = PALETTE[slot]
    return assigned


def _panel_grid(count: int, *, columns: int = 3):
    """A (rows, columns) axes grid sized to the panel count; unused slots
    are switched off. Deterministic given the count."""
    plt = mpl()
    rows = max(1, math.ceil(count / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(4.2 * columns, 2.6 * rows + 1.4), dpi=200
    )
    fig.patch.set_facecolor(SURFACE)
    flat = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for slot in range(count, len(flat)):
        flat[slot].set_visible(False)
    return fig, flat[:count]


def _suptitle_and_caption(fig: Any, suptitle: str, caption: str) -> None:
    fig.suptitle(suptitle, color=INK, fontsize=12, x=0.007, ha="left", y=0.988)
    if caption:
        fig.text(
            0.007,
            0.946,
            caption,
            color=INK_2,
            fontsize=8,
            ha="left",
            va="top",
        )


def _save(fig: Any, out: Any, rect: tuple[float, float, float, float]) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout(rect=rect)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def final_panels_figure(
    panels: list[dict[str, Any]],
    colours: dict[str, str],
    *,
    suptitle: str,
    caption: str,
    out: Any,
) -> None:
    """Final value per run with spread, one fixed panel per metric.

    panels: [{"key", "label", "unit", "runs": [(run_id, label, value|None,
    lo|None, hi|None), ...]}, ...] in fixed metric order. A run without a
    value for a panelled metric prints "unavailable" in its slot — never a
    zero, never an invented bar.
    """
    plt = mpl()
    fig, slots = _panel_grid(len(panels))
    run_labels = [run[1] for run in panels[0]["runs"]] if panels else []
    legend_ids = sorted({run[0] for panel in panels for run in panel["runs"]})
    for index, (ax, panel) in enumerate(zip(slots, panels)):
        runs = panel["runs"]
        xs = list(range(len(runs)))
        for x, (run_id, _label, value, lo, hi) in zip(xs, runs):
            if value is None:
                ax.text(
                    x,
                    0.06,
                    "unavailable",
                    transform=ax.get_xaxis_transform(),
                    color=INK_2,
                    fontsize=7,
                    ha="center",
                    va="bottom",
                    rotation=90,
                )
                continue
            yerr = None
            if lo is not None and hi is not None:
                yerr = [[value - lo], [hi - value]]
            ax.bar(
                [x],
                [value],
                width=0.62,
                color=colours[run_id],
                yerr=yerr,
                error_kw={"elinewidth": 1.0, "ecolor": INK_2},
            )
        style_axes(ax, f"{panel['label']} ({panel['unit']})")
        ax.set_title(panel["label"], color=INK, fontsize=9, loc="left")
        ax.set_xticks(xs)
        ax.set_xticklabels(
            [run[1] for run in runs],
            rotation=20,
            ha="right",
            fontsize=7,
        )
    if len(run_labels) >= 2:
        handles = [
            plt.Line2D([], [], color=colours[run_id], linewidth=2)
            for run_id in legend_ids
        ]
        legend = fig.legend(
            handles=handles,
            labels=legend_ids,
            frameon=False,
            fontsize=8,
            loc="center left",
            bbox_to_anchor=(0.79, 0.5),
        )
        for text in legend.get_texts():
            text.set_color(INK_2)
    _suptitle_and_caption(fig, suptitle, caption)
    _save(fig, out, (0, 0.008, 0.98 if len(run_labels) >= 2 else 1, 0.9))


def metric_curves_figure(
    panels: list[dict[str, Any]],
    colours: dict[str, str],
    *,
    suptitle: str,
    caption: str,
    out: Any,
) -> None:
    """Metric curves over the evaluation checkpoints, one fixed panel per
    metric. panels carry "runs": [(run_id, label, xs, ys)] with xs already
    in millions of transitions. A run with a single checkpoint or no
    axis-backed record shows "unavailable" in its own colour slot of the
    panel legend area — the final-value figure carries its number instead.
    """
    plt = mpl()
    fig, slots = _panel_grid(len(panels))
    for ax, panel in zip(slots, panels):
        any_points = False
        for run_id, _label, xs, ys in panel["runs"]:
            if not xs:
                continue
            ax.plot(xs, ys, color=colours[run_id], linewidth=2)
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
        style_axes(ax, panel["unit"], xlabel=True)
        ax.set_title(panel["label"], color=INK, fontsize=9, loc="left")
    legend_ids = sorted({run[0] for panel in panels for run in panel["runs"]})
    handles = [
        plt.Line2D([], [], color=colours[run_id], linewidth=2, label=run_id)
        for run_id in legend_ids
    ]
    legend = fig.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(0.79, 0.5),
    )
    for text in legend.get_texts():
        text.set_color(INK_2)
    _suptitle_and_caption(fig, suptitle, caption)
    _save(fig, out, (0, 0.008, 0.79, 0.9))


TRAINING_PANELS: tuple[tuple[str, str, str], ...] = (
    ("Train/mean_reward", "Train mean reward", "reward"),
    ("Train/mean_episode_length", "Train mean episode length", "steps"),
    ("Metrics/twist/error_vel_xy", "Twist tracking error (xy)", "m/s"),
    ("Metrics/twist/error_vel_yaw", "Twist tracking error (yaw)", "m/s"),
    ("Curriculum/terrain_levels", "Curriculum terrain levels", "level"),
)


def training_curves_figure(
    panels: list[tuple[str, str, dict[str, tuple[list[float], list[float]]]]],
    colours: dict[str, str],
    *,
    suptitle: str,
    caption: str,
    out: Any,
) -> None:
    """PPO training telemetry, fixed panels by exact tag name. panels are
    (tag, title, {run_id: (xs, ys)}) in TRAINING_PANELS order; a tag no run
    recorded prints "no recorded values" and the missing tags are named in
    the caption by the caller."""
    plt = mpl()
    fig, slots = _panel_grid(len(panels))
    for ax, (tag, title, runs) in zip(slots, panels):
        any_points = False
        for run_id in sorted(runs):
            xs, ys = runs[run_id]
            if not xs:
                continue
            ax.plot(xs, ys, color=colours[run_id], linewidth=1.6)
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
        ylabel = next((unit for name, _t, unit in TRAINING_PANELS if name == tag), "")
        style_axes(ax, ylabel, xlabel=True)
        ax.set_title(title, color=INK, fontsize=9, loc="left")
    legend_ids = sorted({run_id for _tag, _title, runs in panels for run_id in runs})
    handles = [
        plt.Line2D([], [], color=colours[run_id], linewidth=2, label=run_id)
        for run_id in legend_ids
    ]
    legend = fig.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(0.79, 0.5),
    )
    for text in legend.get_texts():
        text.set_color(INK_2)
    _suptitle_and_caption(fig, suptitle, caption)
    _save(fig, out, (0, 0.008, 0.79, 0.9))


def _save_any(fig: Any, out: Any, rect: tuple[float, float, float, float]) -> None:
    """_save for PNG or SVG. SVG drops matplotlib's date metadata so its bytes
    are rerun-stable like the PNG's; the id salt is set in mpl()."""
    import matplotlib.pyplot as plt

    fig.tight_layout(rect=rect)
    metadata = {"Date": None} if str(out).endswith(".svg") else None
    fig.savefig(out, facecolor=SURFACE, metadata=metadata)
    plt.close(fig)


def seed_group_curves_figure(
    panels: list[dict[str, Any]],
    colours: dict[str, str],
    *,
    suptitle: str,
    caption: str,
    out: Any,
    xlabel: str = "transitions (millions)",
    columns: int = 3,
) -> None:
    """Per-seed curves with each group's seed-level aggregate on top (H-E148).

    panels: [{"title", "unit", "groups": [{"group", "seeds": [(label, xs, ys)],
    "aggregate": (xs, ys) | None}]}]. Seed lines are thin and translucent in
    the group's colour; the aggregate is the thick line. A panel without points
    prints "no recorded values"; nothing is interpolated or filled.
    """
    plt = mpl()
    fig, slots = _panel_grid(len(panels), columns=max(1, min(columns, len(panels))))
    for ax, panel in zip(slots, panels):
        any_points = False
        for group in panel["groups"]:
            colour = colours[group["group"]]
            for _label, xs, ys in group["seeds"]:
                if xs:
                    ax.plot(xs, ys, color=colour, linewidth=0.8, alpha=0.35)
                    any_points = True
            aggregate = group.get("aggregate")
            if aggregate and aggregate[0]:
                ax.plot(aggregate[0], aggregate[1], color=colour, linewidth=1.9)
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
        style_axes_eval(ax, xlabel, panel["unit"])
        ax.set_title(panel["title"], color=INK, fontsize=9, loc="left")
    groups = list(dict.fromkeys(g["group"] for panel in panels for g in panel["groups"]))
    handles = [
        plt.Line2D([], [], color=colours[group], linewidth=2, label=group)
        for group in groups
    ]
    legend = fig.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(0.86, 0.5),
    )
    for text in legend.get_texts():
        text.set_color(INK_2)
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 0.86, 0.9))


def stills_grid_figure(
    rows: list[tuple[str, list[Any]]],
    column_labels: list[str],
    *,
    suptitle: str,
    caption: str,
    out: Any,
    cell_width: float = 3.2,
) -> None:
    """A contact sheet of rendered frames (H-E148 R1-R3): one labelled row per
    (terrain, producer or variant), one column per frame fraction. Frames are
    drawn as recorded (uint8 RGB, aspect kept); a row with fewer frames leaves
    its remaining slots empty. PNG only: an SVG of raster frames adds no
    resolution."""
    plt = mpl()
    columns = len(column_labels)
    first = next(image for _label, images in rows for image in images)
    aspect = first.shape[0] / first.shape[1]
    fig, axes = plt.subplots(
        len(rows),
        columns,
        figsize=(cell_width * columns + 1.6, cell_width * aspect * len(rows) + 1.3),
        dpi=200,
        squeeze=False,
    )
    fig.patch.set_facecolor(SURFACE)
    for row_index, (label, images) in enumerate(rows):
        for column in range(columns):
            ax = axes[row_index][column]
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            if column < len(images):
                ax.imshow(images[column], interpolation="antialiased")
            if row_index == 0:
                ax.set_title(column_labels[column], color=INK_2, fontsize=8, loc="left")
            if column == 0:
                ax.set_ylabel(label, color=INK, fontsize=8, rotation=0, ha="right", va="center")
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0, 1, 0.93))


def plt_ticker():
    import matplotlib.ticker

    return matplotlib.ticker


def _seed_offsets(count: int, width: float = 0.18) -> list[float]:
    """Fixed horizontal offsets for seed dots (deterministic, no jitter draw)."""
    if count <= 1:
        return [0.0] * count
    return [-width + 2 * width * i / (count - 1) for i in range(count)]


def interval_points_figure(
    categories: list[dict[str, Any]],
    colours: dict[str, str],
    *,
    ylabel: str,
    suptitle: str,
    caption: str,
    out: Any,
) -> None:
    """F1: one column per cell; seed dots, the seed-IQM point and its CI bar.
    categories: [{"label", "values", "iqm", "ci" | None, "colour_key"}]. A cell
    without values prints "no scored seeds" in its slot."""
    plt = mpl()
    fig, ax = plt.subplots(figsize=(1.15 * max(4, len(categories)) + 1.6, 4.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    for x, category in enumerate(categories):
        colour = colours[category["colour_key"]]
        values = category["values"]
        if not values:
            ax.text(x, 0.06, "no scored seeds", transform=ax.get_xaxis_transform(),
                    color=INK_2, fontsize=7, ha="center", rotation=90)
            continue
        for offset, value in zip(_seed_offsets(len(values)), values):
            ax.plot([x + offset], [value], "o", color=colour, alpha=0.45, markersize=4)
        if category["ci"] is not None:
            ax.plot([x, x], category["ci"], color=colour, linewidth=2.2)
        ax.plot([x], [category["iqm"]], "D", color=colour, markersize=7,
                markeredgecolor=SURFACE)
    style_axes_eval(ax, None, ylabel)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels([c["label"] for c in categories], fontsize=8, rotation=20, ha="right")
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 1, 0.86))


def sweep_figure(
    panels: list[dict[str, Any]], *, suptitle: str, caption: str, out: Any
) -> None:
    """F6: one panel per (student, guided arm); log-x lambda, seed-IQM with CI,
    seed dots, the lambda = 0 control as a horizontal band, selected lambda ringed.
    panels: [{"title", "points": [(lam, values, iqm, ci)], "control": (iqm, ci)
    | None, "selected": lam | None, "note": str | None}]."""
    fig, slots = _panel_grid(len(panels), columns=min(2, max(1, len(panels))))
    for ax, panel in zip(slots, panels):
        colour = PALETTE[0]
        if panel["control"] and panel["control"][0] is not None:
            iqm, ci = panel["control"]
            if ci is not None:
                ax.axhspan(ci[0], ci[1], color=INK_3, alpha=0.18, linewidth=0)
            ax.axhline(iqm, color=INK_3, linewidth=1.2, linestyle="--")
        lams = [p[0] for p in panel["points"] if p[2] is not None]
        for lam, values, iqm, ci in panel["points"]:
            if iqm is None:
                continue
            for value in values:
                ax.plot([lam], [value], "o", color=colour, alpha=0.4, markersize=4)
            if ci is not None:
                ax.plot([lam, lam], ci, color=colour, linewidth=2)
            ax.plot([lam], [iqm], "D", color=colour, markersize=6, markeredgecolor=SURFACE)
            if panel["selected"] == lam:
                ax.plot([lam], [iqm], "o", markersize=15, markerfacecolor="none",
                        markeredgecolor=INK, markeredgewidth=1.2)
        if lams:
            ax.plot(lams, [p[2] for p in panel["points"] if p[2] is not None], color=colour,
                    linewidth=1.2, alpha=0.7)
        ax.set_xscale("log")
        ticks = [p[0] for p in panel["points"]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{lam:g}" for lam in ticks])
        ax.xaxis.set_minor_locator(plt_ticker().NullLocator())
        style_axes_eval(ax, "lambda (log)", "final task return")
        ax.set_title(panel["title"], color=INK, fontsize=9, loc="left")
        if panel.get("note"):
            ax.text(0.01, 0.02, panel["note"], transform=ax.transAxes, color=INK_2, fontsize=6.5,
                    ha="left", va="bottom")
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 1, 0.9))


def contrast_figure(
    contrasts: list[tuple[str, float | None, tuple[float, float] | None, str | None]],
    *,
    xlabel: str,
    suptitle: str,
    caption: str,
    out: Any,
) -> None:
    """F7/F8: one row per contrast; point estimate, CI bar, zero line. A contrast
    without an estimate prints its reason in its row."""
    plt = mpl()
    fig, ax = plt.subplots(figsize=(8.2, 0.75 * len(contrasts) + 1.9), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.axvline(0.0, color=INK_3, linewidth=1.0)
    for y, (label, estimate, ci, reason) in enumerate(contrasts):
        if estimate is None:
            ax.text(0.5, y, reason or "unavailable", transform=ax.get_yaxis_transform(),
                    color=INK_2, fontsize=8, ha="center", va="center")
            continue
        if ci is not None:
            ax.plot(ci, [y, y], color=PALETTE[0], linewidth=2.4)
        ax.plot([estimate], [y], "D", color=PALETTE[0], markersize=7, markeredgecolor=SURFACE)
    ax.set_yticks(range(len(contrasts)))
    ax.set_yticklabels([c[0] for c in contrasts], fontsize=8)
    ax.set_ylim(-0.7, len(contrasts) - 0.3)
    ax.invert_yaxis()
    style_axes_eval(ax, xlabel, "")
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 1, 0.8))


def crossing_figure(
    curves: list[dict[str, Any]],
    marks: list[dict[str, Any]],
    thresholds: list[tuple[float, float, bool]],
    colours: dict[str, str],
    *,
    suptitle: str,
    caption: str,
    out: Any,
) -> None:
    """F2: left, grid curves per group (seed lines + seed-IQM) with threshold
    lines; right, each seed's headline crossing on a log-x transitions axis,
    open markers for censored seeds. Without thresholds only the curves draw."""
    plt = mpl()
    count = 2 if thresholds else 1
    fig, axes = plt.subplots(1, count, figsize=(5.4 * count + 1.6, 4.2), dpi=200, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0][0]
    for group in curves:
        colour = colours[group["group"]]
        for _label, xs, ys in group["seeds"]:
            ax.plot(xs, ys, color=colour, linewidth=0.8, alpha=0.35)
        if group["aggregate"]:
            ax.plot(group["aggregate"][0], group["aggregate"][1], color=colour, linewidth=1.9)
    for fraction, value, headline in thresholds:
        ax.axhline(value, color=INK if headline else INK_3, linestyle="--",
                   linewidth=1.2 if headline else 0.8)
        ax.annotate(f"{fraction:.0%}", xy=(1.0, value), xycoords=("axes fraction", "data"),
                    xytext=(3, 0), textcoords="offset points", color=INK_2, fontsize=7, va="center")
    style_axes_eval(ax, "transitions (millions)", "task return (managed grid)")
    ax.set_title("Checkpoint-grid return", color=INK, fontsize=9, loc="left")
    if thresholds:
        ax = axes[0][1]
        groups = [g["group"] for g in curves]
        for y, group in enumerate(groups):
            mine = [m for m in marks if m["group"] == group]
            for offset, mark in zip(_seed_offsets(len(mine), 0.15), mine):
                x = mark["censored_at"] if mark["censored"] else mark["crossing_transitions"]
                if x is None:
                    continue
                face = "none" if mark["censored"] else colours[group]
                ax.plot([x / 1e6], [y + offset], "o", markersize=6, markerfacecolor=face,
                        markeredgecolor=colours[group])
        ax.set_xscale("log")
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels(groups, fontsize=8)
        ax.invert_yaxis()
        style_axes_eval(ax, "transitions to headline threshold (millions, log)", "")
        ax.set_title("First crossing per seed (open: censored)", color=INK, fontsize=9, loc="left")
    handles = [plt.Line2D([], [], color=colours[g["group"]], linewidth=2, label=g["group"]) for g in curves]
    legend = fig.legend(handles=handles, frameon=False, fontsize=8, loc="center left",
                        bbox_to_anchor=(0.88, 0.5))
    for text in legend.get_texts():
        text.set_color(INK_2)
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 0.88, 0.84))
