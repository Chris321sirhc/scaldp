"""Figure data and figures for the teacherbox-vs-PPO gait report.

Reads the recordings and summary that ``analysis.gait_probe`` wrote, plus the
training-time evaluation and monitor JSONs of the Base TruDi run directories, and
writes one ``figdata.json`` (the numbers behind every figure) and one PNG per figure.
The report bundle cites this module; it does not copy it.

    python -m analysis.gait_figures --gait DIR --runs NAME=RUN_DIR ... --out DIR
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .gait_metrics import (
    LEG_JOINTS,
    SOLE_HEEL,
    SOLE_TOE,
    STEP_DT,
    _quat_rotate,
    _quat_to_rpy,
    load,
    step_mask,
)

POLICIES = {
    # tag: (label, colour, dashed)
    "ppo": ("PPO teacher", "#2a78d6", False),
    "tbx250": ("Teacherbox 250M", "#eb6834", True),
    "tbx500": ("Teacherbox 500M", "#eb6834", False),
    "id250": ("Identity 250M", "#1baf7a", True),
    "id500": ("Identity 500M", "#1baf7a", False),
}
PHASE_POINTS = 51
PHASE_JOINTS = ("hip_pitch", "knee", "ankle_pitch", "ankle_roll")
ROW0 = "stratified_v2/row_0/"
HEADLINE = (
    ("fall_rate", "Fall rate"),
    ("episode_length_mean", "Episode length (steps)"),
    ("velocity_tracking_error_mean", "Velocity tracking error"),
    ("path_length_mean", "Path length (m)"),
    ("straightness_mean", "Straightness"),
    ("command_progress_efficiency_mean", "Command-progress efficiency"),
)


def phase_curves(
    arrays: dict[str, np.ndarray], meta: dict[str, Any], warmup: int, side: str
) -> dict[str, Any]:
    """One foot's gait cycles (touchdown to touchdown) on straight-walk steps, resampled
    to PHASE_POINTS and summarized as mean and standard deviation per phase point."""
    f = 0 if side == "left" else 1
    valid = step_mask(arrays, warmup, straight=True)
    contact = arrays["contact_found"][..., f] > 0
    names = meta["action_names"]
    q = arrays["foot_quat"][:, :, f]
    heel = arrays["foot_pos"][:, :, f] + _quat_rotate(
        q, np.broadcast_to(SOLE_HEEL, q.shape[:-1] + (3,))
    )
    toe = arrays["foot_pos"][:, :, f] + _quat_rotate(
        q, np.broadcast_to(SOLE_TOE, q.shape[:-1] + (3,))
    )
    signals = {
        j: arrays["joint_pos"][..., names.index(f"{side}_{j}_joint")]
        for j in PHASE_JOINTS
    }
    signals["sole_toe_minus_heel_mm"] = (toe[..., 2] - heel[..., 2]) * 1000.0
    signals["contact"] = contact.astype(float)
    signals["base_pitch_deg"] = np.degrees(_quat_to_rpy(arrays["root_quat"])[..., 1])
    cycles: dict[str, list[np.ndarray]] = {k: [] for k in signals}
    durations: list[float] = []
    grid = np.linspace(0.0, 1.0, PHASE_POINTS)
    for env_id in range(contact.shape[1]):
        c = contact[:, env_id]
        down = np.nonzero(c[1:] & ~c[:-1])[0] + 1
        for start, end in zip(down[:-1], down[1:]):
            if not valid[start:end, env_id].all():
                continue
            length = end - start
            if not 10 <= length <= 75:  # 0.2 .. 1.5 s
                continue
            durations.append(length * STEP_DT)
            src = np.linspace(0.0, 1.0, length + 1)
            for key, sig in signals.items():
                cycles[key].append(np.interp(grid, src, sig[start : end + 1, env_id]))
    out: dict[str, Any] = {
        "cycles": len(durations),
        "cycle_s_median": float(np.median(durations)) if durations else None,
    }
    for key, rows in cycles.items():
        if rows:
            m = np.stack(rows)
            out[key] = {
                "mean": m.mean(0).round(4).tolist(),
                "sd": m.std(0).round(4).tolist(),
            }
    return out


def histogram(values: np.ndarray, edges: np.ndarray) -> list[float]:
    counts, _ = np.histogram(values, bins=edges)
    return (counts / max(1, values.size)).round(5).tolist()


def training_curves(run_dir: Path) -> dict[str, Any]:
    evals = []
    for path in run_dir.glob("evaluation_*.json"):
        step = int(re.search(r"evaluation_(\d+)\.json", path.name).group(1))
        data = json.loads(path.read_text())
        evals.append(
            (
                step,
                {
                    k: data.get(f"play_headline/{k}")
                    for k in (
                        "return_mean",
                        "fall_rate",
                        "velocity_tracking_error_mean",
                        "pelvis_height_mean",
                        "feet_contact_mean",
                        "episode_length_mean",
                    )
                },
            )
        )
    evals.sort()
    monitors = []
    for path in run_dir.glob("monitor_current_*.json"):
        step = int(re.search(r"monitor_current_(\d+)\.json", path.name).group(1))
        data = json.loads(path.read_text())
        fractions = [data.get(f"source_row_fraction_{r}") or 0.0 for r in range(10)]
        monitors.append(
            (step, float(np.dot(fractions, np.arange(10))), float(fractions[0]))
        )
    monitors.sort()
    return {
        "eval_transitions": [s for s, _ in evals],
        "eval": {k: [v[k] for _, v in evals] for k in (evals[0][1] if evals else {})},
        "monitor_transitions": [s for s, _, _ in monitors],
        "mean_row": [m for _, m, _ in monitors],
        "row0_fraction": [r for _, _, r in monitors],
    }


def build(gait_dir: Path, runs: dict[str, Path], warmup: int) -> dict[str, Any]:
    summary = json.loads((gait_dir / "gait-summary.json").read_text())
    figdata: dict[str, Any] = {
        "policies": {},
        "straight_mask": summary["straight_mask"],
        "warmup_steps": warmup,
    }
    action_edges = np.linspace(-3.0, 4.0, 71)
    dz_edges = np.linspace(-40.0, 140.0, 91)
    pitch_edges = np.linspace(-10.0, 25.0, 71)
    figdata["edges"] = {
        "action": action_edges.round(3).tolist(),
        "sole_dz_mm": dz_edges.round(3).tolist(),
        "base_pitch_deg": pitch_edges.round(3).tolist(),
    }
    for tag in POLICIES:
        if tag not in summary["policies"]:
            continue
        arrays, meta = load(gait_dir, tag)
        names = meta["action_names"]
        s = summary["policies"][tag]
        valid = step_mask(arrays, warmup)
        straight = step_mask(arrays, warmup, straight=True)
        contact = arrays["contact_found"] > 0
        q = arrays["foot_quat"]
        heel = arrays["foot_pos"] + _quat_rotate(
            q, np.broadcast_to(SOLE_HEEL, q.shape[:-1] + (3,))
        )
        toe = arrays["foot_pos"] + _quat_rotate(
            q, np.broadcast_to(SOLE_TOE, q.shape[:-1] + (3,))
        )
        dz = (toe[..., 2] - heel[..., 2]) * 1000.0
        stance = contact & straight[..., None]
        pitch = np.degrees(_quat_to_rpy(arrays["root_quat"])[..., 1])
        ev = meta["evaluation"]
        figdata["policies"][tag] = {
            "label": POLICIES[tag][0],
            "checkpoint": meta["checkpoint"],
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "headline": {k: ev.get(ROW0 + k) for k, _ in HEADLINE},
            "gait": s["gait_straight"],
            "gait_all": s["gait_all"],
            "box": s["box"],
            "phase": {
                side: phase_curves(arrays, meta, warmup, side)
                for side in ("left", "right")
            },
            "hist_sole_dz_stance": {
                side: histogram(dz[..., f][stance[..., f]], dz_edges)
                for f, side in enumerate(("left", "right"))
            },
            "hist_base_pitch": histogram(pitch[straight], pitch_edges),
            "hist_action": {
                f"{side}_{j}_joint": histogram(
                    arrays["action"][..., names.index(f"{side}_{j}_joint")][valid],
                    action_edges,
                )
                for side in ("left", "right")
                for j in LEG_JOINTS
            },
        }
    demand = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "configs/campaigns/derived/stairs_teacher_box_2026-09-14.json"
        ).read_text()
    )["demand"]
    figdata["teacher_demand_p1_p99"] = {k: v for k, v in demand.items()}
    figdata["training"] = {name: training_curves(path) for name, path in runs.items()}
    return figdata


# --------------------------------------------------------------------------
# PNG rendering
# --------------------------------------------------------------------------


def _style(plt) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8a8984",
            "axes.labelcolor": "#52514e",
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
            "axes.grid": True,
            "grid.color": "#e6e5e0",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
        }
    )


def render(figdata: dict[str, Any], out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    out_dir.mkdir(parents=True, exist_ok=True)
    pols = figdata["policies"]
    tags = [t for t in POLICIES if t in pols]
    written: list[str] = []

    def save(fig, name):
        fig.savefig(out_dir / name, bbox_inches="tight")
        plt.close(fig)
        written.append(name)

    def bar_style(tag):
        _, colour, dashed = POLICIES[tag]
        return dict(
            color=colour if not dashed else "white",
            edgecolor=colour,
            linewidth=1.4,
            hatch="////" if dashed else None,
        )

    # 1 headline row-0 metrics
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    for ax, (key, title) in zip(axes.flat, HEADLINE):
        vals = [pols[t]["headline"][key] for t in tags]
        for i, t in enumerate(tags):
            ax.bar(i, vals[i], width=0.7, **bar_style(t))
            ax.text(
                i,
                vals[i],
                f"{vals[i]:.2f}" if vals[i] < 100 else f"{vals[i]:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#0b0b0b",
            )
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks(
            range(len(tags)),
            [POLICIES[t][0].replace(" ", "\n", 1) for t in tags],
            fontsize=6.5,
        )
        ax.grid(axis="x", visible=False)
    fig.suptitle(
        "stratified_v2, stairs row 0, 100 episodes per policy",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "fig1-row0-headline.png")

    # 2 stance class per foot and sole tilt per foot
    fig, axes = plt.subplots(
        1, 3, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1.1, 1, 1]}
    )
    a1 = axes[0]
    classes = (("heel", "#e34948"), ("flat", "#8a8984"), ("toe", "#4a3aa7"))
    rows = [(t, side) for t in tags for side in ("left", "right")]
    left = np.zeros(len(rows))
    for cls, colour in classes:
        vals = np.array(
            [pols[t]["gait"]["stance_class_by_foot"][side][cls] for t, side in rows]
        )
        a1.barh(
            range(len(rows)),
            vals,
            left=left,
            color=colour,
            edgecolor="white",
            linewidth=2,
            label=cls,
        )
        for i, v in enumerate(vals):
            if v > 0.1:
                a1.text(
                    left[i] + v / 2,
                    i,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7,
                )
        left += vals
    a1.set_yticks(
        range(len(rows)),
        [f"{POLICIES[t][0]} · {side[0].upper()}" for t, side in rows],
        fontsize=7.5,
    )
    a1.invert_yaxis()
    a1.set_xlim(0, 1)
    a1.set_title(
        "Stance steps by which end of the sole is lower", fontsize=9, loc="left"
    )
    a1.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.22), fontsize=8)
    a1.grid(False)
    edges = np.array(figdata["edges"]["sole_dz_mm"])
    centres = (edges[:-1] + edges[1:]) / 2
    for ax, side in zip(axes[1:], ("left", "right")):
        for t in tags:
            _, colour, dashed = POLICIES[t]
            ax.plot(
                centres,
                pols[t]["hist_sole_dz_stance"][side],
                color=colour,
                lw=2,
                ls="--" if dashed else "-",
                label=POLICIES[t][0],
            )
        ax.axvspan(-5, 5, color="#f0efec", zorder=0)
        ax.set_title(
            f"{side} foot: toe minus heel height in stance (mm)", fontsize=9, loc="left"
        )
        ax.set_xlabel("> 5 mm: on the heel;  < −5 mm: on the toe")
    axes[1].set_ylabel("fraction of stance steps")
    axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig2-stance-heel-toe.png")

    # 3 phase-averaged gait cycle, both legs
    keys = [
        ("hip_pitch", "hip pitch (rad)"),
        ("knee", "knee (rad)"),
        ("ankle_pitch", "ankle pitch (rad)"),
        ("ankle_roll", "ankle roll (rad)"),
        ("sole_toe_minus_heel_mm", "sole toe − heel (mm)"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.2), sharex=True)
    phase = np.linspace(0, 100, PHASE_POINTS)
    for r, side in enumerate(("left", "right")):
        for ax, (key, title) in zip(axes[r], keys):
            for t in tags:
                p = pols[t]["phase"][side].get(key)
                if not p:
                    continue
                _, colour, dashed = POLICIES[t]
                mean, sd = np.array(p["mean"]), np.array(p["sd"])
                ax.plot(
                    phase,
                    mean,
                    color=colour,
                    lw=2,
                    ls="--" if dashed else "-",
                    label=POLICIES[t][0],
                )
                if not dashed:
                    ax.fill_between(
                        phase, mean - sd, mean + sd, color=colour, alpha=0.12, lw=0
                    )
            ax.set_title(f"{side} {title}", fontsize=9, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("% of that foot's gait cycle")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(
        "Mean ± 1 sd over straight-walk gait cycles, touchdown to touchdown "
        "(vx ≥ 0.5 m/s, |wz| ≤ 0.3 rad/s). Stance is roughly 0–55 %.",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "fig3-gait-cycle.png")

    # 4 posture and stride
    items = [
        ("base_pitch_deg", "torso pitch (deg, + = forward)"),
        ("base_height", "pelvis height (m)"),
        ("forward_speed", "forward speed (m/s)"),
        ("cadence_steps_per_s", "cadence (steps/s)"),
        ("step_length_m", "step length (m)"),
        ("stance_s", "stance time (s)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    for ax, (key, title) in zip(axes.flat, items):
        for i, t in enumerate(tags):
            g = pols[t]["gait"][key]
            _, colour, dashed = POLICIES[t]
            ax.plot(
                [i, i],
                [g["p5"], g["p95"]],
                color=colour,
                lw=1.2,
                ls="--" if dashed else "-",
            )
            ax.plot(
                [i, i],
                [g["p25"], g["p75"]],
                color=colour,
                lw=6,
                solid_capstyle="butt",
                alpha=0.35 if dashed else 0.8,
            )
            ax.plot(
                i,
                g["p50"],
                "o",
                ms=8,
                color="white" if dashed else colour,
                mec=colour,
                mew=1.6,
            )
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks(
            range(len(tags)),
            [POLICIES[t][0].replace(" ", "\n", 1) for t in tags],
            fontsize=6.5,
        )
        ax.grid(axis="x", visible=False)
    fig.suptitle(
        "Straight-walk steps: median (dot), p25–p75 (bar), p5–p95 (line)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "fig4-posture-stride.png")

    # 5 actions against the box, leg joints
    joints = [f"{s}_{j}_joint" for s in ("left", "right") for j in LEG_JOINTS]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    box_tags = [t for t in ("ppo", "tbx250", "tbx500") if t in pols]
    for r, joint in enumerate(joints):
        b = pols[box_tags[0]]["box"][joint]
        ax.add_patch(
            matplotlib.patches.Rectangle(
                (b["lo"], r - 0.42), b["hi"] - b["lo"], 0.84, color="#f0efec", zorder=0
            )
        )
        d = figdata["teacher_demand_p1_p99"][joint]
        ax.plot(d, [r - 0.42, r - 0.42], color="#0b0b0b", lw=1, zorder=1)
        for k, t in enumerate(box_tags):
            y = r - 0.25 + k * 0.25
            bt = pols[t]["box"][joint]
            _, colour, dashed = POLICIES[t]
            ax.plot(
                [bt["a_p1"], bt["a_p99"]],
                [y, y],
                color=colour,
                lw=3,
                ls=(0, (2, 1)) if dashed else "-",
                solid_capstyle="round",
            )
            ax.plot(bt["a_p50"], y, "o", ms=4.5, color="white", mec=colour, mew=1.4)
    ax.set_yticks(range(len(joints)), [j.replace("_joint", "") for j in joints])
    ax.invert_yaxis()
    ax.set_xlabel("action (units; target = default + scale × action)")
    ax.set_title(
        "Grey: teacherbox [b−c, b+c].  Black tick: PPO p1–p99 used to build it.  "
        "Coloured: p1–p99 with median, row 0",
        fontsize=9,
        loc="left",
    )
    handles = [
        matplotlib.lines.Line2D(
            [],
            [],
            color=POLICIES[t][1],
            lw=3,
            ls="--" if POLICIES[t][2] else "-",
            label=POLICIES[t][0],
        )
        for t in box_tags
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig5-actions-vs-box.png")

    # 6 training curves
    train = figdata["training"]
    series = [
        ("return_mean", "play_headline return"),
        ("fall_rate", "play_headline fall rate"),
        ("velocity_tracking_error_mean", "play_headline tracking error"),
        ("feet_contact_mean", "play_headline feet contact"),
        ("pelvis_height_mean", "play_headline pelvis height (m)"),
    ]
    colours = {"teacherbox": "#eb6834", "identity": "#1baf7a"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for ax, (key, title) in zip(axes.flat, series):
        for name, curves in train.items():
            x = np.array(curves["eval_transitions"]) / 1e6
            y = np.array(
                [np.nan if v is None else v for v in curves["eval"].get(key, [])],
                dtype=float,
            )
            if y.size:
                ax.plot(x, y, color=colours.get(name, "#52514e"), lw=1.6, label=name)
        ax.axvline(250, color="#8a8984", lw=0.8, ls=":")
        ax.set_title(title, fontsize=9, loc="left")
    ax = axes.flat[5]
    for name, curves in train.items():
        x = np.array(curves["monitor_transitions"]) / 1e6
        y = np.array(curves["mean_row"])
        colour = colours.get(name, "#52514e")
        # Draw lines only between monitors at most 20M apart, so a missing stretch
        # of files shows as a gap and not as an interpolated trend.
        breaks = np.nonzero(np.diff(x) > 20)[0] + 1
        for seg_x, seg_y in zip(np.split(x, breaks), np.split(y, breaks)):
            ax.plot(
                seg_x,
                seg_y,
                color=colour,
                lw=1.6,
                marker="o" if seg_x.size == 1 else None,
                ms=5,
            )
    ax.axvline(250, color="#8a8984", lw=0.8, ls=":")
    ax.set_title("curriculum: mean terrain row (monitor)", fontsize=9, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("transitions (M)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Training-time evaluations. Identity's local evaluation files stop at 200M and predate the "
        "pelvis-height and feet-contact keys; its 500M monitor is a single point.",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "fig6-training-curves.png")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gait", required=True, help="gait_probe output directory")
    parser.add_argument(
        "--runs", nargs="*", default=[], help="NAME=RUN_DIR for training curves"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--warmup", type=int, default=50)
    args = parser.parse_args()
    runs = dict(item.split("=", 1) for item in args.runs)
    figdata = build(Path(args.gait), {k: Path(v) for k, v in runs.items()}, args.warmup)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figdata.json").write_text(json.dumps(figdata) + "\n")
    written = render(figdata, out / "figures")
    print(f"[gait_figures] figdata.json + {len(written)} figures -> {out}", flush=True)


if __name__ == "__main__":
    main()
