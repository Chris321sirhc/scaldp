"""Thesis method figures drawn from code constants, not from runs (F15-F18).

These ids have no campaign input. F15-F17 read a `thesis-constants/v1` record
(`scripts/thesis_constants.py`, owner `scaldp.tooling.thesis_constants`); the record
is the boundary, because reporting may not import config, policy or supervision code.
Each figure writes `<ID>.png` (the name the thesis `\\thesisfigure` macro reads),
`<ID>.pdf` (vector) and `<ID>-data.csv`, the numbers it plots.

No figure here carries a title or caption: the thesis owns those. Colours are the
house palette in fixed order; every series is labelled in place, because the third
and fourth slots sit below 3:1 contrast on the surface.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable

from . import style as figures

from .style import mpl

CONSTANTS_SCHEMA = "thesis-constants/v1"
TEXT_WIDTH_IN = 6.3  # the thesis \textwidth, so 1:1 placement keeps 8 pt labels 8 pt
DPI = 300


def _style(ax: Any, xlabel: str, ylabel: str) -> None:
    figures.style_axes_eval(ax, xlabel, ylabel)


def _save(
    fig: Any,
    out_dir: Path,
    register_id: str,
    rect: tuple[float, float, float, float] | None = None,
) -> list[Path]:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(figures.SURFACE)
    fig.suptitle(figures.scope_tag(), x=.99, ha="right", fontsize=8)
    figures.finish(fig)
    fig.tight_layout(rect=rect)
    png, pdf = out_dir / f"{register_id}.png", out_dir / f"{register_id}.pdf"
    fig.savefig(png, dpi=DPI, facecolor=figures.SURFACE, metadata={"Software": None})
    # No dates, so the PDF bytes repeat on the same library versions.
    fig.savefig(
        pdf,
        facecolor=figures.SURFACE,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    return [png, pdf]


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------- F15 TruDi chain


CHAIN_SAMPLES = 200
CHAIN_Y0 = 0.7  # one illustrative clean latent; atanh(0.6), a mid-box action
CHAIN_SEED = 0


def chain_paths(chain: dict[str, Any], y0: float, samples: int, seed: int):
    """Forward-noise one latent along the chain: Y_r = kappa_r Y_{r-1} + sqrt(d_r) e."""
    import numpy as np

    rng = np.random.default_rng(seed)
    kappa, d = np.asarray(chain["kappa"]), np.asarray(chain["d"])
    paths = np.empty((samples, len(kappa) + 1))
    paths[:, 0] = y0
    for r in range(len(kappa)):
        paths[:, r + 1] = kappa[r] * paths[:, r] + np.sqrt(d[r]) * rng.standard_normal(
            samples
        )
    return paths


def trudi_chain_figure(record: dict[str, Any], out_dir: Path) -> list[Path]:
    """F15: (a) signal coefficients, (b) variance coefficients, (c) one latent noised."""
    import numpy as np

    chain = record["trudi_chain"]
    plt = mpl()
    r = np.asarray(chain["r"])
    blue, orange, green = figures.PALETTE[:3]
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(TEXT_WIDTH_IN, 2.4), gridspec_kw={"width_ratios": [1, 1, 1.25]}
    )

    def series(ax, values, colour, label, marker):
        ax.plot(r, values, color=colour, linewidth=1.6, marker=marker, markersize=4)
        figures.end_label(ax, r, values, label)

    series(ax_a, chain["kappa"], blue, r"$\kappa_r$", "o")
    series(ax_a, chain["K"], orange, r"$K_r$", "s")
    ax_a.set_ylim(min(chain["K"]) - 0.02, 1.005)
    _style(ax_a, "corruption step $r$", "signal coefficient")
    ax_a.set_title("(a)", loc="left", fontsize=9, color=figures.INK)

    series(ax_b, chain["eta"], blue, r"$\eta_r$", "o")
    series(ax_b, chain["d"], orange, r"$d_r$", "s")
    series(ax_b, chain["V"], green, r"$V_r$", "^")
    _style(ax_b, "corruption step $r$", "variance")
    ax_b.set_title("(b)", loc="left", fontsize=9, color=figures.INK)
    ax_b.text(
        0.04,
        0.62,
        rf"$v_\rho={chain['prior_variance']:g}$" "\n(off scale)",
        transform=ax_b.transAxes,
        fontsize=7,
        color=figures.INK_2,
        va="top",
    )
    for ax in (ax_a, ax_b):
        ax.set_xticks(r)
        ax.set_xlim(r[0] - 0.4, r[-1] + 2.2)

    paths = chain_paths(chain, CHAIN_Y0, CHAIN_SAMPLES, CHAIN_SEED)
    levels = np.arange(paths.shape[1])
    for path in paths:
        ax_c.plot(levels, path, color=blue, linewidth=0.4, alpha=0.18)
    mean = CHAIN_Y0 * np.concatenate([[1.0], chain["K"]])
    spread = 2.0 * np.sqrt(np.concatenate([[0.0], chain["V"]]))
    ax_c.plot(levels, mean, color=figures.INK, linewidth=1.2)
    ax_c.plot(levels, mean + spread, color=figures.INK, linewidth=0.9, linestyle="--")
    ax_c.plot(levels, mean - spread, color=figures.INK, linewidth=0.9, linestyle="--")
    figures.end_label(ax_c, levels, mean, r"$K_rY_0$")
    figures.end_label(ax_c, levels, mean + spread, r"$\pm2\sqrt{V_r}$")
    prior = 2.0 * chain["initial_std"]
    ax_c.errorbar(
        levels[-1] + 4.0, 0.0, yerr=prior, color=orange, capsize=3, linewidth=1.4
    )
    ax_c.annotate(
        r"$\rho$: $\pm2\sigma_\rho$",
        xy=(levels[-1] + 4.0, prior),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        fontsize=7,
        color=figures.INK_2,
    )
    ax_c.set_xticks(levels)
    ax_c.set_xlim(-0.3, levels[-1] + 4.6)
    _style(ax_c, "corruption step $r$", r"latent $Y_r$")
    ax_c.set_title("(c)", loc="left", fontsize=9, color=figures.INK)

    written = _save(fig, out_dir, "F15")
    rows = [
        [
            step,
            chain["eta"][i],
            chain["kappa"][i],
            chain["d"][i],
            chain["K"][i],
            chain["V"][i],
        ]
        for i, step in enumerate(chain["r"])
    ]
    written.append(
        _write_csv(out_dir / "F15-data.csv", ["r", "eta", "kappa", "d", "K", "V"], rows)
    )
    return written


# ---------------------------------------------------------------- F16 action box


def _joint_label(joint: str) -> str:
    leg, part, _ = joint.split("_")
    return f"{leg} {part}"


def expert_ranges(box: dict[str, Any]) -> dict[str, tuple[list[float], list[float]]]:
    """Per family, its p1-p99 range pooled over the measured conditions."""
    ranges: dict[str, tuple[list[float], list[float]]] = {}
    for item in box["measurements"]:
        lo, hi = ranges.get(item["family"], (item["p1"], item["p99"]))
        ranges[item["family"]] = (
            [min(a, b) for a, b in zip(lo, item["p1"])],
            [max(a, b) for a, b in zip(hi, item["p99"])],
        )
    return ranges


def action_box_figure(record: dict[str, Any], out_dir: Path) -> list[Path]:
    """F16: (a) per-expert demand and the pooled box per joint, (b) the projection."""
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    box = record["action_box"]
    plt = mpl()
    joints, families = box["joints"], box["families"]
    colours = dict(zip(families, figures.PALETTE))
    ranges = expert_ranges(box)
    fig, (ax, ax_p) = plt.subplots(
        1,
        2,
        figsize=(TEXT_WIDTH_IN, 4.6),
        gridspec_kw={"width_ratios": [3.1, 1]},
    )
    offsets = np.linspace(-0.24, 0.24, len(families))
    for row, joint in enumerate(joints):
        lo, hi = box["lower"][row], box["upper"][row]
        ax.add_patch(
            Rectangle(
                (lo, row - 0.4),
                hi - lo,
                0.8,
                facecolor=figures.LIGHT_FILL,
                alpha=0.13,
                edgecolor="none",
            )
        )
        for side, x in enumerate((lo, hi)):
            floored = box["floor_binds"][row][side]
            ax.plot(
                [x, x],
                [row - 0.4, row + 0.4],
                color=figures.INK_2,
                linewidth=1.0,
                linestyle=":" if floored else "-",
            )
        for offset, family in zip(offsets, families):
            p1, p99 = ranges[family][0][row], ranges[family][1][row]
            ax.plot(
                [p1, p99],
                [row + offset] * 2,
                color=colours[family],
                linewidth=2.2,
                solid_capstyle="round",
            )
        cap_lo, cap_hi = box["ctrlrange"]["lower"][row], box["ctrlrange"]["upper"][row]
        ax.annotate(
            f"[{cap_lo:.1f}, {cap_hi:.1f}]",
            xy=(1.0, row),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=6.5,
            color=figures.INK_2,
            va="center",
        )
    ax.annotate(
        "ctrlrange",
        xy=(1.0, -0.9),
        xycoords=("axes fraction", "data"),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=6.5,
        color=figures.INK_2,
        va="center",
    )
    ax.set_yticks(range(len(joints)), [_joint_label(j) for j in joints])
    ax.set_ylim(len(joints) - 0.5, -1.3)
    ax.axvline(0.0, color=figures.INK_3, linewidth=0.6, zorder=0)
    _style(ax, "action (policy units)", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=figures.GRID, alpha=figures.GRID_ALPHA, linewidth=0.6)
    ax.set_title("(a)", loc="left", fontsize=9, color=figures.INK)
    handles = [
        Line2D([], [], color=colours[f], linewidth=2.2, label=f) for f in families
    ] + [
        Patch(facecolor=figures.LIGHT_FILL, alpha=0.3, label=r"box $b\pm c$"),
        Line2D(
            [], [], color=figures.INK_2, lw=1.0, ls=":", label=r"edge at floor $\pm1$"
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.04),
        ncol=3,
        fontsize=7,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.0,
    )

    delta = box["delta"]
    q = np.linspace(-1.08, 1.08, 1001)
    clipped = np.clip(q, -1 + delta, 1 - delta)
    inner = np.abs(q) < 0.9995
    ax_p.plot(q[inner], np.arctanh(q[inner]), color=figures.INK_3, lw=0.9, ls="--")
    ax_p.plot(q, np.arctanh(clipped), color=figures.PALETTE[0], linewidth=1.6)
    for sign in (-1, 1):
        ax_p.axvspan(
            sign * (1 - delta), sign * 1.08, color=figures.INK_3, alpha=0.15, lw=0
        )
    top = float(np.arctanh(1 - delta))
    ax_p.annotate(
        rf"$\operatorname{{atanh}}(1-\delta)={top:.2f}$",
        xy=(1 - delta, top),
        xytext=(-4, 6),
        textcoords="offset points",
        ha="right",
        fontsize=7,
        color=figures.INK_2,
    )
    ax_p.text(
        0.04,
        0.04,
        rf"$\delta={delta:g}$",
        transform=ax_p.transAxes,
        fontsize=7,
        color=figures.INK_2,
    )
    ax_p.set_xlim(-1.08, 1.08)
    ax_p.set_ylim(-3.6, 3.6)
    _style(ax_p, r"$q=(a-b)/c$", "teacher latent")
    ax_p.set_title("(b)", loc="left", fontsize=9, color=figures.INK)

    written = _save(fig, out_dir, "F16")
    header = ["joint", "family", "condition", "p1", "p99"]
    rows = [
        [joint, m["family"], m["condition"], m["p1"][i], m["p99"][i]]
        for i, joint in enumerate(joints)
        for m in box["measurements"]
    ]
    rows += [
        [joint, "box", "", box["lower"][i], box["upper"][i]]
        for i, joint in enumerate(joints)
    ]
    written.append(_write_csv(out_dir / "F16-data.csv", header, rows))
    return written


# ---------------------------------------------------------------- F17 footprints


# Schematic only: a rectangle near the Go2 trunk size, so the regions read against a
# body. Not a measured outline; the figure labels it as such.
BODY_OUTLINE = {"x": [-0.30, 0.30], "y": [-0.15, 0.15]}


def _grid(pattern: dict[str, Any]):
    import numpy as np

    step = pattern["resolution"]
    xs = np.linspace(
        *pattern["x"], round((pattern["x"][1] - pattern["x"][0]) / step) + 1
    )
    ys = np.linspace(
        *pattern["y"], round((pattern["y"][1] - pattern["y"][0]) / step) + 1
    )
    return np.meshgrid(xs, ys)


def footprint_figure(record: dict[str, Any], out_dir: Path) -> list[Path]:
    """F17: top-down base frame; critic scan, teacher scan, camera ground footprint.

    Forward (+x) points up the page and left (+y) points left, as seen from above."""
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon, Rectangle

    block = record["observation_footprints"]
    plt = mpl()
    blue, orange, green = figures.PALETTE[:3]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.5))

    def region(pattern, colour, dot):
        (x0, x1), (y0, y1) = pattern["x"], pattern["y"]
        ax.add_patch(
            Rectangle(
                (-y1, x0),
                y1 - y0,
                x1 - x0,
                facecolor=to_rgba(figures.LIGHT_FILL, 0.10),
                edgecolor=colour,
                linewidth=1.2,
            )
        )
        gx, gy = _grid(pattern)
        ax.scatter(-gy.ravel(), gx.ravel(), s=dot, color=colour, linewidths=0)

    region(block["critic_scan"], blue, 0.6)
    region(block["teacher_scan"], orange, 1.8)
    camera = block["camera"]
    corners = [(-y, x) for x, y in camera["corners"]]
    ax.add_patch(
        Polygon(
            corners,
            closed=True,
            facecolor=to_rgba(figures.LIGHT_FILL, 0.25),
            edgecolor=green,
            linewidth=1.6,
        )
    )
    mount_x, mount_y, _ = camera["mount"]
    for near_corner in corners[:2]:
        ax.plot(
            [-mount_y, near_corner[0]],
            [mount_x, near_corner[1]],
            color=green,
            linewidth=0.8,
            linestyle="--",
        )
    (bx0, bx1), (by0, by1) = BODY_OUTLINE["x"], BODY_OUTLINE["y"]
    ax.add_patch(
        Rectangle(
            (-by1, bx0),
            by1 - by0,
            bx1 - bx0,
            facecolor=figures.SURFACE,
            edgecolor=figures.INK,
            linewidth=1.2,
            zorder=3,
        )
    )
    ax.annotate(
        "",
        xy=(0, bx1 - 0.02),
        xytext=(0, bx0 + 0.06),
        arrowprops={"arrowstyle": "-|>", "color": figures.INK, "lw": 1.0},
        zorder=4,
    )
    ax.plot(-mount_y, mount_x, marker="o", color=green, markersize=4, zorder=4)

    teacher, critic = block["teacher_scan"], block["critic_scan"]
    near, far = camera["ground_x"]
    handles = [
        Line2D(
            [],
            [],
            color=blue,
            lw=6,
            alpha=0.35,
            label=f"critic scan, {critic['rays']} rays",
        ),
        Line2D(
            [],
            [],
            color=orange,
            lw=6,
            alpha=0.35,
            label=f"teacher scan, {teacher['rays']} rays",
        ),
        Line2D(
            [],
            [],
            color=green,
            lw=6,
            alpha=0.45,
            label=f"camera on flat ground, {near:.2f}–{far:.2f} m",
        ),
        Line2D([], [], color=figures.INK, lw=1.2, label="body (schematic)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=7,
        frameon=False,
        handlelength=1.4,
    )
    ax.text(
        1.04,
        0.02,
        f"camera {camera['pitch_down_deg']:.1f}° down,\n"
        f"FOV {camera['fovx_deg']:.0f}° × {camera['fovy_deg']:.0f}°,\n"
        f"base {camera['base_height']:.2f} m above ground",
        transform=ax.transAxes,
        fontsize=7,
        color=figures.INK_2,
        va="bottom",
    )
    ax.set_aspect("equal")
    ax.set_xlim(1.65, -1.65)
    ax.set_ylim(-0.95, 2.35)
    ax.set_xticks(
        [1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5],
        ["1.5", "1", "0.5", "0", "-0.5", "-1", "-1.5"],
    )
    figures.style_axes_eval(ax, "lateral y (m, left positive)", "forward x (m)")
    ax.grid(axis="x", color=figures.GRID, alpha=figures.GRID_ALPHA, linewidth=0.6)

    written = _save(fig, out_dir, "F17")
    rows = [
        ["critic_scan", *critic["x"], *critic["y"], critic["rays"]],
        ["teacher_scan", *teacher["x"], *teacher["y"], teacher["rays"]],
    ]
    rows += [
        [f"camera_corner_{i}", x, x, y, y, ""]
        for i, (x, y) in enumerate(camera["corners"])
    ]
    written.append(
        _write_csv(
            out_dir / "F17-data.csv",
            ["region", "x_min", "x_max", "y_min", "y_max", "rays"],
            rows,
        )
    )
    return written


# ---------------------------------------------------------------- F18 mode averaging


# The toy, all CPU and seeded. A visible state s ~ U(-1, 1); a hidden choice z the
# student never sees (pass left or right of an obstacle) picks one of two expert
# modes a = SLOPE * s +- SEP + NOISE * e. The conditional mean E[a | s] = SLOPE * s
# lies between the modes, where no expert ever acts.
TOY = {
    "seed": 0,
    "samples": 4000,
    "slope": 0.25,
    "separation": 0.6,
    "noise": 0.08,
    "mse_degree": 3,  # cubic least squares: it can represent the mean, not assumes it
    "steps": 8,
    "prior_variance": 1.0,
    # TruDi form: kappa_r = 1 - eta_r / v_rho, d_r = 2 eta_r (thesis eq. trudi-schedule).
    # -ln kappa_r grows as r^3 so the clean end takes small steps, as TruDi's does,
    # scaled so that K_N = 0.02 and the chain ends near its Gaussian start.
    "final_signal": 0.02,
    "ramp_power": 3,
    "state_bandwidth": 0.05,  # kernel width in s of the fitted denoiser
    "check_z": 3.0,
}
TOY_STATES = (-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8)


def toy_schedule(toy: dict[str, Any] = TOY) -> dict[str, Any]:
    import numpy as np

    steps, v = toy["steps"], toy["prior_variance"]
    ramp = np.arange(1, steps + 1, dtype=float) ** toy["ramp_power"]
    kappa = np.exp(np.log(toy["final_signal"]) * ramp / ramp.sum())
    eta = v * (1.0 - kappa)
    d = 2.0 * eta
    big_k = np.cumprod(kappa)
    big_v, previous = np.empty(steps), 0.0
    for r in range(steps):
        previous = kappa[r] ** 2 * previous + d[r]
        big_v[r] = previous
    return {"eta": eta, "kappa": kappa, "d": d, "K": big_k, "V": big_v}


def toy_data(toy: dict[str, Any] = TOY, with_mode: bool = False):
    import numpy as np

    rng = np.random.default_rng(toy["seed"])
    n = toy["samples"]
    state = rng.uniform(-1.0, 1.0, n)
    mode = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    action = (
        toy["slope"] * state
        + mode * toy["separation"]
        + toy["noise"] * rng.standard_normal(n)
    )
    return (state, action, mode) if with_mode else (state, action)


def mse_fit(state, action, degree: int):
    """Least squares on [1, s, ..., s^degree]: coefficients, residual variance, cov."""
    import numpy as np

    design = np.vander(state, degree + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(design, action, rcond=None)
    residual = action - design @ coef
    variance = float(residual @ residual / (len(action) - degree - 1))
    covariance = variance * np.linalg.inv(design.T @ design)
    return coef, variance, covariance


def diffusion_samples(state, action, s0: float, count: int, seed: int, toy=TOY):
    """Ancestral sampling of the toy chain at state s0 with a fitted denoiser.

    The denoiser is the minimum-MSE estimate of the clean action from the training
    set: E[a | Y_r = y, s ~ s0], a softmax over training actions weighted by a
    Gaussian kernel in s and the chain's likelihood N(y; K_r a, V_r). Each reverse
    step draws from the Gaussian posterior q(Y_{r-1} | Y_r, a_hat) of the linear
    forward chain; the start is N(0, V_N + K_N^2 E[a^2 | s0])."""
    import numpy as np

    chain = toy_schedule(toy)
    kappa, d, big_k, big_v = chain["kappa"], chain["d"], chain["K"], chain["V"]
    rng = np.random.default_rng(seed)
    log_kernel = -0.5 * ((s0 - state) / toy["state_bandwidth"]) ** 2
    weights = np.exp(log_kernel - log_kernel.max())
    second = float(np.average(action**2, weights=weights))
    y = rng.standard_normal(count) * np.sqrt(big_v[-1] + big_k[-1] ** 2 * second)
    for r in range(len(kappa), 0, -1):
        i = r - 1
        log_w = (
            log_kernel[None, :] - 0.5 * (y[:, None] - big_k[i] * action) ** 2 / big_v[i]
        )
        log_w -= log_w.max(axis=1, keepdims=True)
        w = np.exp(log_w)
        clean = (w @ action) / w.sum(axis=1)
        if r == 1:
            return clean
        precision = 1.0 / big_v[i - 1] + kappa[i] ** 2 / d[i]
        mean = (big_k[i - 1] * clean / big_v[i - 1] + kappa[i] * y / d[i]) / precision
        y = mean + rng.standard_normal(count) / np.sqrt(precision)
    return y


def mode_averaging_toy(toy: dict[str, Any] = TOY) -> dict[str, Any]:
    """Every number F18 draws, plus the P4 check statistic."""
    import numpy as np

    state, action = toy_data(toy)
    coef, variance, covariance = mse_fit(state, action, toy["mse_degree"])
    grid = np.linspace(-0.95, 0.95, 39)
    design = np.vander(grid, toy["mse_degree"] + 1, increasing=True)
    fit = design @ coef
    se = np.sqrt(np.einsum("ij,jk,ik->i", design, covariance, design))
    true_mean = toy["slope"] * grid
    z = np.abs(fit - true_mean) / se
    samples = {
        s0: diffusion_samples(state, action, s0, 150, seed=100 + k, toy=toy)
        for k, s0 in enumerate(TOY_STATES)
    }
    centre = diffusion_samples(state, action, 0.0, 2000, seed=99, toy=toy)
    return {
        "state": state,
        "action": action,
        "grid": grid,
        "true_mean": true_mean,
        "fit": fit,
        "se": se,
        "z": z,
        "max_z": float(z.max()),
        "sigma": float(np.sqrt(variance)),
        "samples": samples,
        "centre": centre,
    }


def toy_lookalike_target(
    toy: dict[str, Any] = TOY, k: int = 128, draws: int = 512, seed: int = 99
) -> dict[str, Any]:
    """The toy read as one look-alike set: the k toy states nearest s = 0.

    The hidden choice z plays the routed expert, so each state's action is its expert's
    target. Diffusion draws come from the fitted toy chain at s = 0; the Gaussian is the
    MSE fit and residual sigma at s = 0. Mode positions and widths are the TOY constants
    (separation, noise), fixed with the toy and not fitted to any thesis case."""
    import numpy as np

    state, action, mode = toy_data(toy, with_mode=True)
    near = np.argsort(np.abs(state), kind="stable")[:k]
    coef, variance, _ = mse_fit(state, action, toy["mse_degree"])
    return {
        "action": action[near],
        "mode": mode[near],
        "diffusion": diffusion_samples(state, action, 0.0, draws, seed=seed, toy=toy),
        "gaussian_mean": float(coef[0]),
        "gaussian_sigma": float(np.sqrt(variance)),
        "generator": {"toy": dict(toy), "k": k, "draws": draws, "draw_seed": seed},
    }


def mode_averaging_figure(_record: dict[str, Any], out_dir: Path) -> list[Path]:
    """F18: (a) data, MSE fit, Gaussian band, diffusion samples; (b) the slice s = 0."""
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    toy = mode_averaging_toy()
    plt = mpl()
    blue, orange, green = figures.INK, figures.INK_3, figures.PALETTE[0]
    fig, (ax, ax_h) = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH_IN, 2.8), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    ax.scatter(
        toy["state"], toy["action"], s=1.5, color=figures.INK_3, alpha=0.35, lw=0
    )
    grid, fit, sigma = toy["grid"], toy["fit"], toy["sigma"]
    ax.fill_between(
        grid, fit - 2 * sigma, fit + 2 * sigma, color=figures.LIGHT_FILL, alpha=0.12, linewidth=0
    )
    ax.plot(grid, fit - 2 * sigma, color=orange, linewidth=0.9)
    ax.plot(grid, fit + 2 * sigma, color=orange, linewidth=0.9)
    ax.plot(grid, fit, color=blue, linewidth=1.8)
    ax.plot(grid, toy["true_mean"], color=figures.INK, linewidth=1.0, linestyle="--")
    rng = np.random.default_rng(7)
    for s0, values in toy["samples"].items():
        jitter = rng.uniform(-0.03, 0.03, len(values))
        ax.scatter(s0 + jitter, values, s=3, color=green, alpha=0.6, lw=0)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylim(-1.8, 1.8)
    _style(ax, "visible state $s$", "action $a$")
    ax.set_title("(a)", loc="left", fontsize=9, color=figures.INK)
    ax.legend(
        handles=[
            Line2D(
                [], [], color=figures.INK_3, marker="o", lw=0, ms=3, label="expert data"
            ),
            Line2D([], [], color=blue, lw=1.8, label="MSE regression"),
            Line2D(
                [],
                [],
                color=figures.INK,
                lw=1.0,
                ls="--",
                label=r"$\mathbb{E}[a\mid s]$",
            ),
            Patch(
                facecolor=orange,
                alpha=0.3,
                edgecolor=orange,
                label=r"Gaussian $\pm2\sigma$",
            ),
            Line2D(
                [], [], color=green, marker="o", lw=0, ms=3, label="diffusion samples"
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.06),
        ncol=3,
        fontsize=7,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.9,
    )

    near = np.abs(toy["state"]) < 0.05
    bins = np.linspace(-1.5, 1.5, 41)
    ax_h.hist(
        toy["action"][near], bins=bins, density=True, color=figures.INK_3, alpha=0.45
    )
    ax_h.hist(
        toy["centre"],
        bins=bins,
        density=True,
        histtype="step",
        color=green,
        linewidth=1.4,
    )
    xs = np.linspace(-1.5, 1.5, 301)
    centre_fit = float(np.interp(0.0, grid, fit))
    density = np.exp(-0.5 * ((xs - centre_fit) / sigma) ** 2) / (
        sigma * np.sqrt(2 * np.pi)
    )
    ax_h.plot(xs, density, color=orange, linewidth=1.4)
    ax_h.axvline(centre_fit, color=blue, linewidth=1.8)
    ax_h.set_xlim(-1.5, 1.5)
    _style(ax_h, r"action $a$ at $s=0$", "density")
    ax_h.set_title("(b)", loc="left", fontsize=9, color=figures.INK)

    written = _save(fig, out_dir, "F18")
    rows = [
        [g, m, f, e, zz, sigma]
        for g, m, f, e, zz in zip(grid, toy["true_mean"], fit, toy["se"], toy["z"])
    ]
    written.append(
        _write_csv(
            out_dir / "F18-data.csv",
            ["s", "conditional_mean", "mse_fit", "mse_se", "abs_z", "gaussian_sigma"],
            rows,
        )
    )
    return written


# ---------------------------------------------------------------- dispatch


# register id -> (constants key it needs or None, figure function)
FIGURES: dict[str, tuple[str | None, Callable[[dict[str, Any], Path], list[Path]]]] = {
    "F15": ("trudi_chain", trudi_chain_figure),
    "F16": ("action_box", action_box_figure),
    "F17": ("observation_footprints", footprint_figure),
    "F18": (None, mode_averaging_figure),
}


def render(
    register_id: str, record: dict[str, Any] | None, out_dir: Path
) -> list[Path]:
    key, draw = FIGURES[register_id]
    if key is not None:
        if record is None or record.get("schema_version") != CONSTANTS_SCHEMA:
            raise ValueError(f"{register_id} needs a {CONSTANTS_SCHEMA} record")
        if key not in record:
            raise ValueError(f"{register_id}: constants record has no {key!r} block")
    with figures.scope("full"):
        return draw(record or {}, out_dir)
