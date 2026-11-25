"""Thesis presentation adapters; numeric reductions remain in the published generator."""
from __future__ import annotations
from typing import Any
import math
from .style import (mpl, SURFACE, INK, INK_2, INK_3, PALETTE, ARM_COLOUR, REFERENCE, class_style, style_axes_eval, finish, scope_tag, LIGHT_FILL, interval_colour, interval_legend)

def _suptitle_and_caption(fig, suptitle, caption):
    fig.suptitle(scope_tag(), x=.99, ha="right", fontsize=9)

def _save_any(fig, out, rect):
    plt = mpl()
    finish(fig)
    fig.tight_layout(rect=rect)
    metadata = {"CreationDate": None, "ModDate": None} if str(out).endswith(".pdf") else {"Software": None}
    fig.savefig(out, facecolor=SURFACE, metadata=metadata)
    plt.close(fig)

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
                ax.plot(aggregate[0], aggregate[1], color=colour, linewidth=1.9, **class_style(group.get("student", "trudi")), markersize=3, markevery=max(1, len(group["aggregate"][0]) // 12))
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

def plt_ticker():
    import matplotlib.ticker

    return matplotlib.ticker

def _seed_offsets(count: int, width: float = 0.18) -> list[float]:
    """Fixed horizontal offsets for seed dots (deterministic, no jitter draw)."""
    if count <= 1:
        return [0.0] * count
    return [-width + 2 * width * i / (count - 1) for i in range(count)]

def interval_points_handles(scale=1.0):
    """F1's legend: arm colours, then the class markers."""
    plt = mpl()
    size, width = plt.rcParams["lines.markersize"] * scale, plt.rcParams["lines.linewidth"] * scale
    return [*[plt.Line2D([], [], color=c, lw=2 * scale, label=l) for l, c in [("Base", ARM_COLOUR["zero"]), ("Teacher loss (KD)", ARM_COLOUR["kd"]), ("Teacher reward (AM)", ARM_COLOUR["am"])]], plt.Line2D([], [], color=INK, marker="s", markersize=size, lw=width, markerfacecolor="none", ls=":", label="Gaussian"), plt.Line2D([], [], color=INK, marker="o", markersize=size, lw=width, ls="-", label="TruDi")]

def draw_interval_points(ax, categories, colours, *, ylabel, scale=1.0, legend=True):
    """F1's encoding on one axes: seed dots, the seed-IQM point and its CI bar per cell.
    categories: [{"label", "values", "iqm", "ci" | None, "colour_key"}]. A cell
    without values prints "no scored seeds" in its slot. ``scale`` sizes text and marks."""
    plt = mpl()
    for x, category in enumerate(categories):
        colour = colours[category["colour_key"]]
        student = category.get("student", "trudi")
        marker = "s" if student == "gaussian" else "o"
        face = "none" if student == "gaussian" else colour
        values = category["values"]
        if not values:
            ax.text(x, 0.06, "no scored seeds", transform=ax.get_xaxis_transform(),
                    color=INK_2, fontsize=7 * scale, ha="center", rotation=90)
            continue
        for offset, value in zip(_seed_offsets(len(values)), values):
            ax.plot([x + offset], [value], "o", color=colour, alpha=0.45, markersize=4 * scale)
        if category["ci"] is not None:
            ax.plot([x, x], category["ci"], color=colour, linewidth=2.2 * scale)
        ax.plot([x], [category["iqm"]], marker=marker, color=colour, markerfacecolor=face, markersize=7 * scale)
    style_axes_eval(ax, None, ylabel, scale=scale)
    if legend:
        ax.legend(handles=interval_points_handles(scale), fontsize=8 * scale, ncol=2)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels([c["label"] for c in categories], fontsize=8 * scale, rotation=20, ha="right")


def interval_points_figure(
    categories: list[dict[str, Any]],
    colours: dict[str, str],
    *,
    ylabel: str,
    suptitle: str,
    caption: str,
    out: Any,
) -> None:
    """F1: one column per cell (draw_interval_points) on a thesis-sized figure."""
    plt = mpl()
    fig, ax = plt.subplots(figsize=(1.15 * max(4, len(categories)) + 1.6, 4.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    draw_interval_points(ax, categories, colours, ylabel=ylabel)
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 1, 0.95))

def sweep_figure(
    panels: list[dict[str, Any]], *, suptitle: str, caption: str, out: Any
) -> None:
    """F6: one panel per (student, guided arm); log-x lambda, seed-IQM with CI,
    seed dots, the lambda = 0 control as a horizontal band, selected lambda ringed.
    panels: [{"title", "points": [(lam, values, iqm, ci)], "control": (iqm, ci)
    | None, "selected": lam | None, "note": str | None}]."""
    fig, slots = _panel_grid(len(panels), columns=min(2, max(1, len(panels))))
    for ax, panel in zip(slots, panels):
        colour = ARM_COLOUR[panel.get("arm", "kd")]
        student = panel.get("student", "trudi")
        marker = "s" if student == "gaussian" else "o"
        face = "none" if student == "gaussian" else colour
        if panel["control"] and panel["control"][0] is not None:
            iqm, ci = panel["control"]
            if ci is not None:
                ax.axhspan(ci[0], ci[1], color=LIGHT_FILL, alpha=0.18, linewidth=0)
            ax.axhline(iqm, color=INK_3, linewidth=1.2, linestyle="--")
        lams = [p[0] for p in panel["points"] if p[2] is not None]
        for lam, values, iqm, ci in panel["points"]:
            if iqm is None:
                continue
            for value in values:
                ax.plot([lam], [value], "o", color=colour, alpha=0.4, markersize=4)
            if ci is not None:
                ax.plot([lam, lam], ci, color=colour, linewidth=2)
            ax.plot([lam], [iqm], marker=marker, color=colour, markersize=6, markerfacecolor=face)
            if panel["selected"] == lam:
                ax.plot([lam], [iqm], "o", markersize=15, markerfacecolor="none",
                        markeredgecolor=INK, markeredgewidth=1.2)
        if lams:
            ax.plot(lams, [p[2] for p in panel["points"] if p[2] is not None], color=colour,
                    linewidth=1.2, alpha=0.7, linestyle=":" if student == "gaussian" else "-")
        ax.set_xscale("log")
        ticks = [p[0] for p in panel["points"]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{lam:g}" for lam in ticks])
        ax.xaxis.set_minor_locator(plt_ticker().NullLocator())
        style_axes_eval(ax, r"$\lambda$ (log)", "final task return")
        ax.set_title(panel["title"], color=INK, fontsize=9, loc="left")
        if panel.get("note"):
            ax.text(0.01, 0.02, panel["note"], transform=ax.transAxes, color=INK_2, fontsize=6.5,
                    ha="left", va="bottom")
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 1, 0.9))

def draw_contrasts(ax, contrasts, *, xlabel, scale=1.0, legend=True, labels=True):
    """F7/F8's encoding on one axes: one row per contrast; point estimate, CI bar, zero
    line. A contrast without an estimate prints its reason in its row."""
    ax.axvline(0.0, color=INK_3, linewidth=1.0 * scale)
    for y, (label, estimate, ci, reason) in enumerate(contrasts):
        if estimate is None:
            ax.text(0.5, y, reason or "unavailable", transform=ax.get_yaxis_transform(),
                    color=INK_2, fontsize=8 * scale, ha="center", va="center")
            continue
        colour = interval_colour(ci)
        if ci is not None:
            ax.plot(ci, [y, y], color=colour, linewidth=2.4 * scale)
        ax.plot([estimate], [y], "o", color=colour, markersize=7 * scale, markeredgecolor=SURFACE)
    if legend:
        ax.legend(handles=interval_legend(scale), loc="lower right", fontsize=6.5 * scale)
    ax.set_yticks(range(len(contrasts)))
    ax.set_yticklabels([c[0] for c in contrasts], fontsize=8 * scale)
    if not labels:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_ylim(-0.7, len(contrasts) - 0.3)
    ax.invert_yaxis()
    style_axes_eval(ax, xlabel, "", scale=scale)


def contrast_figure(
    contrasts: list[tuple[str, float | None, tuple[float, float] | None, str | None]],
    *,
    xlabel: str,
    suptitle: str,
    caption: str,
    out: Any,
) -> None:
    """F7/F8: draw_contrasts on a thesis-sized figure."""
    plt = mpl()
    fig, ax = plt.subplots(figsize=(8.2, 0.75 * len(contrasts) + 1.9), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    draw_contrasts(ax, contrasts, xlabel=xlabel)
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 1, 0.92))


DECK_DPI = 150  # a 12.8 in wide deck figure exports 1920 px, twice the 1280x720 frame's width


def paired_panels_figure(panels, *, nrows, ncols, figsize, caption, scale, out, legend=None):
    """Deck layout: a grid of titled panels, each drawn by its own callable, one legend row
    above the panels and a footer caption. panels: [(title, draw(ax))] in row-major order."""
    plt = mpl()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=DECK_DPI, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, (title, draw) in zip(axes.flat, panels):
        draw(ax)
        ax.set_title(title, loc="left", fontsize=9 * scale, color=INK)
    fig.suptitle(scope_tag(), x=.99, ha="right", fontsize=8 * scale)
    size = 7.5 * scale
    top = 0.95
    if legend:
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.005, 1.0), ncol=len(legend),
                   frameon=False, fontsize=size)
        top = 1 - size * 2.6 / 72 / figsize[1]
    fig.text(0.01, 0.012, caption, ha="left", va="bottom", fontsize=size, color=INK_2)
    bottom = (caption.count("\n") + 1) * size * 1.4 / 72 / figsize[1] + 0.02
    _save_any(fig, out, (0, bottom, 1, top))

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
            ax.plot(group["aggregate"][0], group["aggregate"][1], color=colour, linewidth=1.9, **class_style(group.get("student", "trudi")), markersize=3, markevery=max(1, len(group["aggregate"][0]) // 12))
    for fraction, value, headline in thresholds:
        ax.axhline(value, color=REFERENCE, linestyle="--",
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
    handles = [plt.Line2D([], [], color=colours[g["group"]], linewidth=2, **class_style(g.get("student", "trudi")), label=g["group"]) for g in curves]
    legend = fig.legend(handles=handles, frameon=False, fontsize=8, loc="center left",
                        bbox_to_anchor=(0.88, 0.5))
    for text in legend.get_texts():
        text.set_color(INK_2)
    _suptitle_and_caption(fig, suptitle, caption)
    _save_any(fig, out, (0, 0.008, 0.88, 0.94))
