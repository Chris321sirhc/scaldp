"""Render the supervisor brief from ``brief-data.json`` (BZ).

Reads the extractor's JSON plus an optional YAML sidecar for the manual slots
(hero sentence, what-it-means, discussion, Viser read). Missing slots render as
visible placeholders. The template is cut from the approved 2026-10-01 brief
page and keeps its design tokens, collapsible structure and print rules; charts
are generated as inline SVG from the data. The generator never copies numbers
into the template — everything shown comes from the JSON.

Usage:
    python scripts/brief/render.py brief-data.json --out OUT_DIR [--sidecar brief.yaml]
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup

SAMPLER_META = {"ode": "deployed policy", "sde": "training-time policy"}
SIDECAR_BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
# same key scripts/brief/extract.py extracts; render.py also runs as a script,
# so the constant is restated here instead of imported
KD_SHARE_KEY = "trudi/teacher/guided_kd/grad/kd_share_postclip"


# ---------------------------------------------------------------- formatting


def f1(x):
    return "–" if x is None else f"{x:.1f}"


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def esc(text):
    return html.escape(str(text), quote=True)


def sidecar_text(text):
    """Escape sidecar prose and retain its documented **bold** markup."""
    escaped = html.escape(str(text), quote=True)
    return Markup(SIDECAR_BOLD.sub(r"<b>\1</b>", escaped))


def format_sidecar(value):
    """Prepare sidecar prose recursively for safe insertion into the template."""
    if isinstance(value, str):
        return sidecar_text(value)
    if isinstance(value, list):
        return [format_sidecar(item) for item in value]
    if isinstance(value, dict):
        return {key: format_sidecar(item) for key, item in value.items()}
    return value


def pm(x, digits=1):
    """+4.7 / −0.3 with a real minus sign."""
    if x is None:
        return "–"
    sign = "+" if x >= 0 else "−"
    return f"{sign}{abs(x):.{digits}f}"


def stat_pair(stats, digits=2):
    if stats is None or stats.get("mean") is None:
        return "–"
    if stats.get("n", 0) > 1 and stats.get("sd") is not None:
        return f"{stats['mean']:.{digits}f} ± {stats['sd']:.{digits}f}"
    return f"{stats['mean']:.{digits}f}"


def tm(transitions):
    return f"{transitions / 1e6:.1f}M"


def arm_roles(training):
    """(accent_key, plain_key): the non-control arm takes the accent colour."""
    keys = list((training or {}).get("arms", {}))
    accent = next((k for k in keys if k != "control"), keys[0] if keys else None)
    plain = (
        "control"
        if "control" in keys and accent != "control"
        else next((k for k in keys if k != accent), None)
    )
    return accent, plain


def arm_styles(data):
    """One stable order and colour per lambda, shared by charts and legends.

    Arms without a lambda (the single-policy ppo arm, grouped by seed) sort
    after the whole KD ladder and take their own colour; they are neither
    control nor kd.
    """
    arms = dict((data.get("experts") or {}).get("arms", {}))
    arms.update((data.get("training") or {}).get("arms", {}))
    keys = sorted(
        arms,
        key=lambda k: (arms[k].get("lambda") is None, arms[k].get("lambda") or 0.0, k),
    )
    kd = [k for k in keys if arms[k].get("lambda") not in (None, 0)]
    styles = []
    for key in keys:
        control = arms[key].get("lambda") == 0
        index = kd.index(key) if key in kd else len(kd)
        rank = index / max(1, len(kd) - 1) if not control else 0
        styles.append(
            {
                "key": key,
                "label": arms[key]["label"],
                "control": control,
                "color": "var(--ct)" if control else f"var(--arm-{index})",
                "variable": None if control else f"--arm-{index}",
                "light": f"hsl(24 {55 + rank * 25:.0f}% {58 - rank * 24:.0f}%)",
                "dark": f"hsl(24 {65 + rank * 25:.0f}% {78 - rank * 22:.0f}%)",
            }
        )
    return styles


def multi_return_chart(data, sampler):
    tr = data["training"]
    curves = tr["curves"][sampler]
    styles = [a for a in arm_styles(data) if a["key"] in curves]
    ts = tr["checkpoints"]
    x_max = max(50, math.ceil(ts[-1] / 1e6 * 1.04 / 50) * 50)
    y_max = max(
        20,
        math.ceil(
            (
                max(m + s for c in curves.values() for m, s in zip(c["mean"], c["sd"]))
                + 1
            )
            / 20
        )
        * 20,
    )
    X = lambda t: 38 + t / 1e6 / x_max * 384
    Y = lambda v: 226 - v / y_max * 181
    out = [
        f'<svg viewBox="0 0 440 260" class="chart" role="img" '
        f'aria-label="{sampler.upper()}: return against transitions, all arms">',
        f'<text x="38" y="16" class="ct">{sampler.upper()}</text>',
    ]
    for t in range(0, x_max + 1, 50):
        out.append(
            f'<text x="{X(t * 1e6):.1f}" y="242" class="tick" text-anchor="middle">{t}M</text>'
        )
    for v in range(0, y_max + 1, 20):
        out.append(
            f'<line x1="38" x2="422" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
        )
        out.append(
            f'<text x="32" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{v}</text>'
        )
    for a in styles:
        c = curves[a["key"]]
        upper = [Y(m + sd) for m, sd in zip(c["mean"], c["sd"])]
        lower = [Y(m - sd) for m, sd in zip(c["mean"], c["sd"])]
        out.append(
            f'<path d="{band_path([X(t) for t in ts], upper, lower)}" '
            f'fill="{a["color"]}" opacity=".12"/>'
        )
    for a in styles:
        c = curves[a["key"]]
        out.append(
            f'<path data-arm="{esc(a["key"])}" d="{polyline([(X(t), Y(m)) for t, m in zip(ts, c["mean"])])}" '
            f'class="draw" pathLength="1" fill="none" stroke="{a["color"]}" stroke-width="2.4"/>'
        )
        for t, m in zip(ts, c["mean"]):
            out.append(
                f'<circle cx="{X(t):.1f}" cy="{Y(m):.1f}" r="2.4" fill="{a["color"]}">'
                f"<title>{esc(a['label'])} {tm(t)}: {f1(m)}</title></circle>"
            )
    out.append("</svg>")
    return "".join(out)


def multi_family_chart(data, sampler):
    tr = data["training"]
    curves = tr["curves"][sampler]
    styles = [a for a in arm_styles(data) if a["key"] in curves]
    families = [
        f
        for f in tr["families"]
        if any(f in curves[a["key"]].get("families_at_checkpoint", {}) for a in styles)
    ]
    values = [
        curves[a["key"]]["families_at_checkpoint"][f]["mean"]
        for a in styles
        for f in families
        if f in curves[a["key"]]["families_at_checkpoint"]
    ]
    if not values:
        return ""
    lo, hi = math.floor((min(values) - 2) / 5) * 5, math.ceil((max(values) + 2) / 5) * 5
    X = lambda v: 62 + (v - lo) / (hi - lo) * 360
    step = max(36, len(styles) * 9 + 12)
    height = 45 + step * len(families)
    out = [
        f'<svg viewBox="0 0 440 {height}" class="chart" role="img" '
        f'aria-label="{sampler.upper()}: return per terrain family, all arms">',
        f'<text x="62" y="16" class="ct">{sampler.upper()}</text>',
    ]
    for v in range(lo, hi + 1, 5):
        out.append(
            f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="24" y2="{height - 25}" class="grid"/>'
        )
        out.append(
            f'<text x="{X(v):.1f}" y="{height - 9}" class="tick" text-anchor="middle">{v}</text>'
        )
    for i, family in enumerate(families):
        y = 32 + i * step
        out.append(
            f'<text x="52" y="{y + len(styles) * 4:.1f}" class="fam" text-anchor="end">{esc(family)}</text>'
        )
        for j, a in enumerate(styles):
            cell = curves[a["key"]]["families_at_checkpoint"].get(family)
            if not cell:
                continue
            out.append(
                f'<circle data-arm="{esc(a["key"])}" cx="{X(cell["mean"]):.1f}" cy="{y + j * 9}" r="3.5" '
                f'fill="{a["color"]}"><title>{esc(a["label"])} {esc(family)}: '
                f"{f1(cell['mean'])} ± {f1(cell['sd'])}</title></circle>"
            )
    out.append("</svg>")
    return "".join(out)


def multi_eta_chart(data):
    block = next(iter(data["training"]["eta"].values()))
    series = [
        s for a in block["arms"].values() for s in a["per_seed"] if s["transitions"]
    ]
    if not series:
        return ""
    bound = block.get("bound") or 1.25
    tmax = max(max(s["transitions"]) for s in series) * 1.02
    vmax = max(bound, max(max(s["values"]) for s in series)) * 1.08
    X = lambda t: 44 + t / tmax * 806
    Y = lambda v: 236 - v / vmax * 200
    out = [
        '<svg viewBox="0 0 900 270" class="chart wide" role="img" aria-label="eta over training, all arms">'
    ]
    out.append(
        f'<line x1="44" x2="850" y1="{Y(bound):.1f}" y2="{Y(bound):.1f}" class="bound"/>'
    )
    out.append(
        f'<text x="44" y="{Y(bound) - 6:.1f}" class="boundlab">clamp bound {f2(bound)}</text>'
    )
    out.append('<text x="44" y="14" class="ct">η_max</text>')
    for i in range(int(vmax / 0.5) + 1):
        value = i * 0.5
        out.append(
            f'<line x1="44" x2="850" y1="{Y(value):.1f}" y2="{Y(value):.1f}" class="grid"/>'
        )
        out.append(
            f'<text x="38" y="{Y(value) + 4:.1f}" class="tick" text-anchor="end">{value:g}</text>'
        )
    for t in range(0, int(tmax) + 1, 50_000_000):
        out.append(f'<text x="{X(t):.1f}" y="252" class="tick">{tm(t)}</text>')
    for a in arm_styles(data):
        for s in block["arms"].get(a["key"], {}).get("per_seed", []):
            if not s["transitions"]:
                continue
            out.append(
                f'<path data-arm="{esc(a["key"])}" d="{polyline([(X(t), Y(v)) for t, v in zip(s["transitions"], s["values"])])}" '
                f'fill="none" stroke="{a["color"]}" stroke-width="1.5"><title>{esc(a["label"])} seed {esc(s["seed"])}</title></path>'
            )
    out.append("</svg>")
    return "".join(out)


def multi_tldr(data):
    tr, ex = data.get("training") or {}, data.get("experts") or {}
    styles = arm_styles(data)
    control = next((a["key"] for a in styles if a["control"]), None)
    if control is None:
        return []
    items = []
    for a in styles:
        key = a["key"]
        if a["control"]:
            continue
        for sampler in ("ode", "sde"):
            bits = []
            curves = tr.get("curves", {}).get(sampler, {})
            if key in curves and control in curves:
                i = tr["checkpoints"].index(tr["checkpoint_T"])
                kd, ctl = curves[key]["mean"][i], curves[control]["mean"][i]
                bits.append(
                    f"return {f1(kd)} vs control {f1(ctl)} ({pm(kd - ctl)}) at {tm(tr['checkpoint_T'])}"
                )
            cells = [
                c
                for name, c in ex.get("cells", {}).items()
                if name.startswith(sampler + "/")
                and key in c["arms"]
                and control in c["arms"]
            ]
            returns = [
                (
                    c["arms"][key]["defined"]["return"]["mean"],
                    c["arms"][control]["defined"]["return"]["mean"],
                )
                for c in cells
            ]
            returns = [(k, c) for k, c in returns if k is not None and c is not None]
            if returns:
                bits.append(
                    f"return above control in {sum(k > c for k, c in returns)} of {len(returns)} family × row groups"
                )
            cpes = [
                (
                    c["arms"][key]["excl"]["cpe"]["mean"],
                    c["arms"][control]["excl"]["cpe"]["mean"],
                )
                for c in cells
            ]
            cpes = [(k, c) for k, c in cpes if k is not None and c is not None]
            if cpes:
                bits.append(
                    f"spawn-excluded CPE above control in {sum(k > c for k, c in cpes)} of {len(cpes)} groups"
                )
            if bits:
                items.append(
                    f"<b>{esc(a['label'])} ({sampler.upper()}):</b> "
                    + "; ".join(bits)
                    + "."
                )
    return items


def multi_hero_cap(data):
    ex = data.get("experts") or {}
    bits = []
    for a in arm_styles(data):
        values = [
            c["arms"]
            .get(a["key"], {})
            .get("fraction", {})
            .get("return", {})
            .get("mean")
            for name, c in ex.get("cells", {}).items()
            if name.startswith("ode/") and c.get("expert_solving")
        ]
        values = [v for v in values if v is not None]
        if values:
            bits.append(f"{esc(a['label'])} {min(values):.2f}–{max(values):.2f}")
    return (
        (
            "ODE return as a fraction of the expert on solved groups: "
            + "; ".join(bits)
            + "."
        )
        if bits
        else None
    )


# ---------------------------------------------------------------- svg helpers


def polyline(points):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)


def band_path(xs, upper, lower):
    fwd = list(zip(xs, upper))
    back = list(zip(xs, lower))[::-1]
    return polyline(fwd + back) + " Z"


def return_chart(data, sampler, accent, plain):
    """Return-vs-transitions line chart, one panel, 440x260, page geometry."""
    if len(arm_styles(data)) > 2:
        return multi_return_chart(data, sampler)
    curves = data["training"]["curves"][sampler]
    checkpoints = data["training"]["checkpoints"]
    xs_v = [t / 1e6 for t in checkpoints]
    tmax = checkpoints[-1] / 1e6
    x_max = math.ceil(tmax * 1.04 / 50) * 50
    X = lambda v: 38 + v / x_max * (376 - 38)  # noqa: E731

    peak_val = max(
        max(c["mean"][i] + c["sd"][i] for c in curves.values())
        for i in range(len(checkpoints))
    )
    y_max = max(20, math.ceil((peak_val + 1) / 20) * 20)
    Y = lambda v: 226 - v / y_max * (226 - 45.1)  # noqa: E731

    out = [
        f'<svg viewBox="0 0 440 260" class="chart" role="img" '
        f'aria-label="{esc(sampler.upper())}: return against transitions">'
    ]
    out.append(f'<text x="38" y="16" class="ct">{sampler.upper()}</text>')
    out.append(f'<text x="70" y="16" class="cs">{esc(SAMPLER_META[sampler])}</text>')
    step = 50
    xticks = list(range(0, int(x_max) + 1, step))
    for i, tv in enumerate(xticks):
        out.append(
            f'<text x="{X(tv):.1f}" y="242" class="tick" text-anchor="middle">{tv}M</text>'
        )
    for gv in range(0, y_max + 1, 20):
        y = Y(gv)
        out.append(f'<line x1="38" x2="376" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(
            f'<text x="32" y="{y + 4:.1f}" class="tick" text-anchor="end">{gv}</text>'
        )
    cls = {accent: "kd", plain: "ct"}
    for key in (plain, accent):
        c = curves[key]
        tag = cls[key]
        upper = [Y(m + s) for m, s in zip(c["mean"], c["sd"])]
        lower = [Y(m - s) for m, s in zip(c["mean"], c["sd"])]
        out.append(
            f'<path d="{band_path([X(v) for v in xs_v], upper, lower)}" class="band-{tag}"/>'
        )
    for key in (plain, accent):
        c = curves[key]
        tag = cls[key]
        pts = list(zip((X(v) for v in xs_v), (Y(m) for m in c["mean"])))
        out.append(f'<path d="{polyline(pts)}" class="ln-{tag} draw" pathLength="1"/>')
    for key in (plain, accent):
        c = curves[key]
        tag = cls[key]
        r = 2.4 if tag == "kd" else 2.2
        label = data["training"]["arms"][key]["label"].split(" λ")[0]
        for t, m in zip(checkpoints, c["mean"]):
            out.append(
                f'<circle cx="{X(t / 1e6):.1f}" cy="{Y(m):.1f}" r="{r}" class="pt-{tag}">'
                f"<title>{esc(label)} {t / 1e6:.1f}M: {f1(m)}</title></circle>"
            )
    # end labels, kept at least 12px apart
    yk = Y(curves[accent]["mean"][-1]) + 3.8
    yc = Y(curves[plain]["mean"][-1]) + 3.8
    if abs(yk - yc) < 12:
        mid = (yk + yc) / 2
        yk, yc = (mid - 6, mid + 6) if yk < yc else (mid + 6, mid - 6)
    lk = data["training"]["arms"][accent]["label"].split(" λ")[0]
    lc = data["training"]["arms"][plain]["label"].split(" λ")[0]
    out.append(
        f'<text x="369.9" y="{yk:.1f}" class="lab-kd">{esc(lk)} {f1(curves[accent]["mean"][-1])}</text>'
    )
    out.append(
        f'<text x="369.9" y="{yc:.1f}" class="lab-ct">{esc(lc)} {f1(curves[plain]["mean"][-1])}</text>'
    )
    # gap flags at the first checkpoint and at the extreme gap (the unsteady part)
    deltas = data["training"].get("deltas", {}).get(sampler)
    if deltas:
        by_t = deltas["by_checkpoint"]
        flagged = {checkpoints[0]}
        extreme = min(by_t, key=lambda t: by_t[t])
        if by_t[extreme] < by_t[str(checkpoints[0])]:
            flagged.add(int(extreme))
        for t in sorted(flagged):
            d = by_t[str(t)]
            x = X(t / 1e6)
            y1, y2 = (
                Y(curves[accent]["mean"][checkpoints.index(t)]),
                Y(curves[plain]["mean"][checkpoints.index(t)]),
            )
            out.append(
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y1:.1f}" y2="{y2:.1f}" class="gap"/>'
            )
            ly = min(y1, y2) - 8 if min(y1, y2) > 40 else max(y1, y2) + 14
            anchor = "middle" if 60 < x < 350 else "start"
            dx = 0 if anchor == "middle" else 6
            out.append(
                f'<text x="{x + dx:.1f}" y="{ly:.1f}" class="gaplab" text-anchor="{anchor}">{pm(d)}</text>'
            )
    out.append("</svg>")
    return "".join(out)


def family_chart(data, sampler, accent, plain):
    """Per-family return dumbbells at the checkpoint, 440x200, page geometry."""
    if len(arm_styles(data)) > 2:
        return multi_family_chart(data, sampler)
    curves = data["training"]["curves"][sampler]
    at_t = curves[accent]["families_at_checkpoint"]
    at_t_plain = curves[plain]["families_at_checkpoint"]
    families = [f for f in data["training"]["families"] if f in at_t]
    if not families:
        return ""
    values = [at_t[f]["mean"] for f in families] + [
        at_t_plain[f]["mean"] for f in families
    ]
    lo = math.floor((min(values) - 2) / 5) * 5
    hi = math.ceil((max(values) + 2) / 5) * 5
    X = lambda v: 62 + (v - lo) / (hi - lo) * 300  # noqa: E731
    n = len(families)
    height = 200 if n == 4 else int(45 + n * 35.4 + 14)
    out = [
        f'<svg viewBox="0 0 440 {height}" class="chart" role="img" '
        f'aria-label="{esc(sampler.upper())}: return per terrain family at the checkpoint">'
    ]
    out.append(f'<text x="62" y="16" class="ct">{sampler.upper()}</text>')
    for gv in range(int(lo), int(hi) + 1, 5):
        x = X(gv)
        out.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="24" y2="{height - 30}" class="grid"/>'
        )
        out.append(
            f'<text x="{x:.1f}" y="{height - 14}" class="tick" text-anchor="middle">{gv}</text>'
        )
    for i, family in enumerate(families):
        y = 49.8 + i * 35.4
        out.append(
            f'<text x="52" y="{y:.1f}" class="fam" text-anchor="end">{esc(family)}</text>'
        )
        xc = X(at_t_plain[family]["mean"])
        xk = X(at_t[family]["mean"])
        out.append(
            f'<line x1="{xc:.1f}" x2="{xk:.1f}" y1="{y - 4:.1f}" y2="{y - 4:.1f}" class="db"/>'
        )
        sd_c, sd_k = at_t_plain[family]["sd"], at_t[family]["sd"]
        out.append(
            f'<circle cx="{xc:.1f}" cy="{y - 4:.1f}" r="5" class="pt-ct">'
            f"<title>{esc(data['training']['arms'][plain]['label'])} {esc(family)}: "
            f"{stat_pair({'mean': at_t_plain[family]['mean'], 'sd': sd_c, 'n': 99}, 1)}</title></circle>"
        )
        out.append(
            f'<circle cx="{xk:.1f}" cy="{y - 4:.1f}" r="5.5" class="pt-kd">'
            f"<title>{esc(data['training']['arms'][accent]['label'])} {esc(family)}: "
            f"{stat_pair({'mean': at_t[family]['mean'], 'sd': sd_k, 'n': 99}, 1)}</title></circle>"
        )
        delta = at_t[family]["mean"] - at_t_plain[family]["mean"]
        klass = "dlab-kd" if abs(delta) >= 0.05 else "dlab-0"
        out.append(
            f'<text x="{max(xc, xk) + 10:.1f}" y="{y:.1f}" class="{klass}">{pm(delta)}</text>'
        )
    out.append("</svg>")
    return "".join(out)


def eta_chart(data):
    """eta_max per iteration for every run, 900x270, page geometry."""
    if len(arm_styles(data)) > 2:
        return multi_eta_chart(data)
    eta_block = next(iter(data["training"]["eta"].values()))
    key = next(iter(data["training"]["eta"]))
    accent, plain = arm_roles(data["training"])
    max_trans = max(
        max(s["transitions"])
        for arm in eta_block["arms"].values()
        for s in arm["per_seed"]
        if s["transitions"]
    )
    t_max = max_trans * 1.02
    X = lambda v: 44 + v / t_max * (750 - 44)  # noqa: E731
    bound = eta_block["bound"] or 1.25
    grid_top = math.floor(bound / 0.5) * 0.5
    Y = lambda v: 236 - v * 150  # noqa: E731

    out = [
        '<svg viewBox="0 0 900 270" class="chart wide" role="img" '
        f'aria-label="{esc(key)} over training for every run against the {f2(bound)} bound">'
    ]
    out.append(
        f'<text x="44" y="14" class="ct">η_max</text>'
        f'<text x="94" y="14" class="cs">largest per-step noise variance in the actor</text>'
    )
    for tv in range(0, int(t_max) + 1, 50_000_000):
        out.append(
            f'<text x="{X(tv):.1f}" y="252" class="tick" text-anchor="middle">{tv // 1_000_000}M</text>'
        )
    gv = 0.0
    while gv <= grid_top + 1e-9:
        out.append(
            f'<line x1="44" x2="750" y1="{Y(gv):.1f}" y2="{Y(gv):.1f}" class="grid"/>'
        )
        out.append(
            f'<text x="38" y="{Y(gv) + 4:.1f}" class="tick" text-anchor="end">{gv:.1f}</text>'
        )
        gv += 0.5
    out.append(
        f'<line x1="44" x2="750" y1="{Y(bound):.1f}" y2="{Y(bound):.1f}" class="bound"/>'
    )
    out.append(
        f'<text x="756" y="{Y(bound) + 4:.1f}" class="boundlab">clamp bound {f2(bound)}</text>'
    )
    tag_of = {accent: "kd", plain: "ct"}
    for key_arm, arm in eta_block["arms"].items():
        tag = tag_of.get(key_arm, "ct")
        for series in arm["per_seed"]:
            pts = list(
                zip(
                    (X(t) for t in series["transitions"]),
                    (Y(v) for v in series["values"]),
                )
            )
            out.append(f'<path d="{polyline(pts)}" class="eta-{tag}"/>')
    for key_arm in (accent, plain):
        arm = eta_block["arms"][key_arm]
        finals = [s["final"] for s in arm["per_seed"] if "final" in s]
        y = Y(statistics_mean(finals)) if finals else 40
        label = arm_label_short(data, key_arm)
        out.append(
            f'<text x="756" y="{y + 4:.1f}" class="lab-{tag_of[key_arm]}">'
            f"{esc(label)} {min(finals):.2f}–{max(finals):.2f}</text>"
        )
    out.append("</svg>")
    return "".join(out)


def statistics_mean(xs):
    return sum(xs) / len(xs)


def arm_label_short(data, key):
    if len(arm_styles(data)) > 2:
        return data["training"]["arms"][key]["label"]
    return (
        data["training"]["arms"][key]["label"].split(" λ")[0]
        if data.get("training")
        else key
    )


# ---------------------------------------------------------------- kd influence

KD_TABLE_ROWS = (
    (
        "KD share of the actor step",
        "guided_kd/grad/kd_share_postclip",
        "trudi/teacher/guided_kd/grad/kd_share_postclip",
        "median",
    ),
    (
        "Q share of the actor step",
        "guided_kd/grad/q_share_postclip",
        "trudi/teacher/guided_kd/grad/q_share_postclip",
        "median",
    ),
    (
        "cosine(∇Q, ∇KD)",
        "guided_kd/grad/cosine_q_kd",
        "trudi/teacher/guided_kd/grad/cosine_q_kd",
        "median",
    ),
    (
        "Gradient cancellation ratio",
        "guided_kd/grad/cancellation_ratio",
        "trudi/teacher/guided_kd/grad/cancellation_ratio",
        "median",
    ),
    (
        "|∇KD| pre-clip",
        "guided_kd/grad/kd_norm_preclip",
        "trudi/teacher/guided_kd/grad/kd_norm_preclip",
        "median",
    ),
    (
        "|∇Q| pre-clip",
        "guided_kd/grad/q_norm_preclip",
        "trudi/teacher/guided_kd/grad/q_norm_preclip",
        "median",
    ),
    ("η_max, median", "eta_bound/eta_max", "trudi/eta_bound/eta_max", "median"),
    ("Teacher-action distance, final", "teacher_action_distance_mean", None, "final"),
    (
        "Teacher-action distance, KD ÷ control",
        "teacher_action_distance_mean",
        None,
        "ratio",
    ),
)


def kd_influence_table(data):
    """The KD-influence table: measure, logging key, value per arm (gap H).

    Values are mean ± sd over seeds of the per-seed statistic; the KD-share
    cell names the linear prediction. Short key suffixes in the table; the JSON
    carries the full v2 names."""
    block = (data.get("training") or {}).get("kd_influence")
    if not block:
        return ""
    arms = sorted(block.values(), key=lambda a: a["lambda"])

    def cell(arm, stat_key, kind):
        if kind == "final":
            finals = [
                row["mean"]
                for row in arm.get("teacher_action_distance_final", {}).values()
                if row and row.get("mean") is not None
            ]
            return f"{statistics_mean(finals):.3f}" if finals else None
        entry = arm.get(stat_key)
        if entry is None:
            return None
        return stat_pair(entry.get(kind), 2)

    def ratio_mean(arm):
        control = next((a for a in arms if a["lambda"] == 0), None)
        if control is None or arm["lambda"] == 0:
            return None
        ratios = arm.get("teacher_action_distance_ratio_to_control") or {}
        vals = list(ratios.values())
        return statistics_mean(vals) if vals else None

    out = [
        '<table class="tight kd-table">',
        "<thead><tr><th>Measure</th><th>Key</th>",
        "".join(f'<th class="n">{esc(a["label"])}</th>' for a in arms),
        "</tr></thead><tbody>",
    ]
    for label, short_key, json_key, kind in KD_TABLE_ROWS:
        cells = []
        for arm in arms:
            value = ratio_mean(arm) if kind == "ratio" else cell(arm, json_key, kind)
            if kind == "ratio" and value is not None:
                value = f"{value:.2f}"
            if (
                kind == "median"
                and json_key == KD_SHARE_KEY
                and value is not None
                and arm["lambda"] > 0
            ):
                measured = (arm[json_key].get("median") or {}).get("mean")
                pred = arm[json_key].get("predicted_linear") or {}
                if measured is not None and pred.get("value") is not None:
                    value = f"{value} <small>(pred {pred['value']:.2f} at λ {arm['lambda']:g})</small>"
            cells.append("–" if value in (None, "–") else value)
        if all(c == "–" for c in cells):
            continue
        out.append(
            f"<tr><td>{label}</td><td><code>{esc(short_key)}</code></td>"
            + "".join(f'<td class="n">{c}</td>' for c in cells)
            + "</tr>"
        )
    out.append("</tbody></table>")
    return "".join(out)


def kd_share_lambda_chart(data):
    """KD share of the actor step against λ: one point per KD arm (± sd over
    seeds) and the linear prediction k·λ as a line through the origin."""
    block = (data.get("training") or {}).get("kd_influence")
    if not block:
        return ""
    kd_arms = sorted(
        (a for a in block.values() if a["lambda"] > 0), key=lambda a: a["lambda"]
    )
    if not kd_arms:
        return ""
    share_key = KD_SHARE_KEY
    W, H, L, R, T, B = 440, 260, 52, 380, 30, 226
    lam_max = max(a["lambda"] for a in kd_arms)
    x_max = lam_max * 1.08
    X = lambda v: L + v / x_max * (R - L)  # noqa: E731
    shares = [a[share_key]["median"] for a in kd_arms]
    y_top = max((s["mean"] or 0) + (s["sd"] or 0) for s in shares) * 1.15
    slope = next(
        (a[share_key]["predicted_linear"] or {}).get("slope_per_lambda")
        for a in kd_arms
        if a[share_key].get("predicted_linear")
    )
    if slope:
        y_top = max(y_top, slope * x_max * 1.05)
    Y = lambda v: B - v / y_top * (B - T)  # noqa: E731

    out = [
        f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" '
        f'aria-label="KD share of the actor step against lambda with the linear prediction">'
    ]
    out.append(
        f'<text x="{L}" y="16" class="ct">KD share vs λ</text>'
        f'<text x="{L + 110}" y="16" class="cs">share of the actor gradient after clipping</text>'
    )
    yticks = 4
    for i in range(yticks + 1):
        v = y_top * i / yticks
        out.append(
            f'<line x1="{L}" x2="{R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
        )
        out.append(
            f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{v:.2f}</text>'
        )
    for i in range(5):
        v = x_max * i / 4
        out.append(
            f'<text x="{X(v):.1f}" y="{B + 16}" class="tick" text-anchor="middle">λ {v:g}</text>'
        )
    if slope:
        out.append(
            f'<path d="{polyline([(X(0), Y(0)), (X(x_max), Y(slope * x_max))])}" class="thr"/>'
        )
        out.append(
            f'<text x="{X(x_max) - 6:.1f}" y="{Y(slope * x_max) - 8:.1f}" class="thrlab" '
            f'text-anchor="end">k·λ prediction</text>'
        )
    out.append(
        f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{T}" y2="{B}" class="bound"/>'
    )
    for a in kd_arms:
        s = a[share_key]["median"]
        x, y = X(a["lambda"]), Y(s["mean"])
        out.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{Y((s["mean"] or 0) - (s["sd"] or 0)):.1f}" '
            f'y2="{Y((s["mean"] or 0) + (s["sd"] or 0)):.1f}" class="db"/>'
        )
        label = esc(a["label"])
        out.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" class="pt-kd">'
            f"<title>{label}: {stat_pair(s, 3)}"
            + (
                f", predicted {a[share_key]['predicted_linear']['value']:.3f}"
                if a[share_key].get("predicted_linear")
                else ""
            )
            + "</title></circle>"
        )
        out.append(
            f'<text x="{x + 8:.1f}" y="{y - 6:.1f}" class="lab-kd">{label}</text>'
        )
    out.append("</svg>")
    return "".join(out)


def group_rows(experts):
    """Flat ordered list of (family, group_spec) rows for the stratified charts."""
    if not experts:  # managed-only brief (EF6b): no expert rows
        return []
    flat = []
    for family in experts["families"]:
        for spec in experts["groups"]:
            if spec["family"] == family:
                flat.append(spec)
    return flat


def dots_chart(data, sampler, kind, accent, plain):
    """Fraction-of-expert or CPE dot chart, 440xH, page geometry.

    kind="fraction": student spawn-excluded return ÷ expert, on solved cells.
    kind="cpe": raw command-progress efficiency with the expert as a tick — the
    expert's CPE appears wherever CPE appears (Chris, 2026-10-01).
    """
    styles = arm_styles(data)
    multi = len(styles) > 2
    keys = [a["key"] for a in styles] if multi else [accent, plain]
    row_step = max(17, len(styles) * 8 + 6) if multi else 17
    experts = data["experts"]
    cells = experts["cells"]
    flat = group_rows(experts)
    n_rows = len(flat)
    n_fams = len(experts["families"])
    height = int(26 + n_rows * row_step + n_fams * 10 + 32)
    row_label_w = 78
    plot_w = 344

    if kind == "fraction":
        vals = []
        for c in cells.values():
            if not c.get("expert_solving"):
                continue
            for k in keys:
                v = (
                    c["arms"]
                    .get(k, {})
                    .get("fraction", {})
                    .get("return", {})
                    .get("mean")
                )
                if v is not None:
                    vals.append(v)
        lo_d, hi_d = data["meta"]["params"]["fraction_domain"]
        lo = min(lo_d, math.floor((min(vals) - 0.03) * 10) / 10) if vals else lo_d
        hi = max(hi_d, math.ceil((max(vals) + 0.03) * 10) / 10) if vals else hi_d
    else:
        lo, hi = 0.0, 1.0
    X = lambda v: row_label_w + (v - lo) / (hi - lo) * plot_w  # noqa: E731

    sid = f"{kind[0]}{sampler[0]}"
    out = [
        f'<svg viewBox="0 0 440 {height}" class="chart" role="img" '
        f'aria-label="{esc(sampler.upper())}: '
        f"{'student return as a fraction of the expert' if kind == 'fraction' else 'command-progress efficiency'}"
        f' per family and row">'
    ]
    out.append(
        f'<defs><pattern id="hx-{sid}" width="6" height="6" patternUnits="userSpaceOnUse" '
        f'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" class="hatch"/></pattern></defs>'
    )
    out.append(
        f'<text x="{row_label_w}" y="16" class="ct">{sampler.upper()}</text>'
        f'<text x="{row_label_w + 34}" y="16" class="cs">{esc(SAMPLER_META[sampler])}</text>'
    )
    if kind == "fraction":
        ticks = [round(lo + i * 0.1, 1) for i in range(int(round((hi - lo) / 0.1)) + 1)]
    else:
        ticks = [0, 0.25, 0.5, 0.75, 1.0]
    for tv in ticks:
        x = X(tv)
        out.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="26" y2="{height - 34}" class="grid"/>'
        )
        label = (
            f"{tv:g}" if kind == "fraction" else (f"{tv:g}" if tv != 0.25 else "0.25")
        )
        out.append(
            f'<text x="{x:.1f}" y="{height - 20}" class="tick" text-anchor="middle">{label}</text>'
        )
    if kind == "fraction" and lo < 1.0 < hi:
        out.append(
            f'<line x1="{X(1.0):.1f}" x2="{X(1.0):.1f}" y1="22" y2="{height - 34}" class="bound"/>'
        )
        out.append(
            f'<text x="{X(1.0) + 4:.1f}" y="20" class="boundlab">= expert</text>'
        )
    if kind == "cpe":
        thr = experts["rule"]["cpe_threshold"]
        if lo < thr < hi:
            out.append(
                f'<line x1="{X(thr):.1f}" x2="{X(thr):.1f}" y1="22" y2="{height - 34}" class="thr"/>'
            )
            out.append(
                f'<text x="{X(thr) + 4:.1f}" y="20" class="thrlab">{thr:g} solving rule</text>'
            )

    ref = experts["reference_expert"]
    y = 42.5
    last_family = None
    for spec in flat:
        cell = cells[f"{sampler}/{spec['key']}"]
        if spec["family"] != last_family:
            out.append(
                f'<text x="6" y="{y:.1f}" class="fam">{esc(spec["family"])}</text>'
            )
            last_family = spec["family"]
        short = spec["label"].replace("row ", "").replace("all rows", "all")
        spawn = any(
            any(a > 0 for a in arm.get("spawn_terminated", []))
            for arm in cell["arms"].values()
        )
        if spawn:
            short += "*"
        out.append(
            f'<text x="{row_label_w - 8}" y="{y:.1f}" class="tick" text-anchor="end">{esc(short)}</text>'
        )
        solved = cell.get("expert_solving")
        if solved is False:
            out.append(
                f'<rect x="{row_label_w}" y="{y - 11.5:.1f}" width="{plot_w}" height="{row_step - 2}" '
                f'fill="url(#hx-{sid})" class="unsolved"/>'
            )
            out.append(
                f'<text x="{row_label_w + plot_w / 2:.1f}" y="{y:.1f}" class="unl" '
                f'text-anchor="middle">expert not solving</text>'
            )
        xc = xk = None
        if plain in cell["arms"]:
            v = _dot_value(cell, plain, kind, sampler, spec, ref, "mean")
            if v is not None:
                xc = X(v)
        if accent in cell["arms"]:
            v = _dot_value(cell, accent, kind, sampler, spec, ref, "mean")
            if v is not None:
                xk = X(v)
        if not multi and xc is not None and xk is not None:
            out.append(
                f'<line x1="{xc:.1f}" x2="{xk:.1f}" y1="{y - 4:.1f}" y2="{y - 4:.1f}" class="db"/>'
            )
        if kind == "cpe" and ref and cell["experts"].get(ref):
            ev = cell["experts"][ref]["command_progress_efficiency_excl_spawn"]
            if ev is not None:
                x = X(ev)
                out.append(
                    f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y - 10:.1f}" y2="{y + 2 + (len(styles) - 1) * 8 if multi else y + 2:.1f}" class="pt-ex">'
                    f"<title>expert: {f2(ev)}</title></line>"
                )
        for j, key in enumerate(keys if multi else [plain, accent]):
            tag = "ct" if key == plain else "kd"
            r = 3.6 if tag == "ct" else 3.8
            if key not in cell["arms"]:
                continue
            v = _dot_value(cell, key, kind, sampler, spec, ref, "mean")
            if v is None:
                continue
            sd = _dot_value(cell, key, kind, sampler, spec, ref, "sd")
            arm_label = experts["arms"][key]["label"] if key in experts["arms"] else key
            unit = " of expert" if kind == "fraction" else ""
            title = (
                f"{esc(spec['family'])} {esc(spec['label'])}, {esc(arm_label)}: "
                f"{stat_pair({'mean': v, 'sd': sd, 'n': 99})}{unit}"
            )
            if multi:
                color = next(a["color"] for a in styles if a["key"] == key)
                out.append(
                    f'<circle data-arm="{esc(key)}" cx="{X(v):.1f}" cy="{y - 4 + j * 8:.1f}" r="3" '
                    f'fill="{color}"><title>{title}</title></circle>'
                )
            else:
                out.append(
                    f'<circle cx="{X(v):.1f}" cy="{y - 4:.1f}" r="{r}" class="pt-{tag}">'
                    f"<title>{title}</title></circle>"
                )
        y += row_step
    out.append("</svg>")
    return "".join(out)


def _dot_value(cell, key, kind, sampler, spec, ref, stat):
    if kind == "fraction":
        frac = cell["arms"].get(key, {}).get("fraction", {}).get("return")
        return None if frac is None else frac.get(stat)
    source = cell["arms"].get(key, {}).get("excl", {}).get("cpe")
    return None if source is None else source.get(stat)


# ---------------------------------------------------------------- drafted text


def draft_episodes(data):
    """Episodes per training-time eval point, from the evaluation records."""
    tr = data.get("training") or {}
    accent, _ = arm_roles(tr)
    try:
        return tr["curves"]["ode"][accent]["families_at_checkpoint"].get("episodes")
    except (KeyError, TypeError, AttributeError):
        return None


def draft_tldr(data):
    """Rule-drafted TLDR from the data; the sidecar can override every line."""
    if len(arm_styles(data)) > 2:
        return multi_tldr(data)
    tr = data.get("training") or {}
    ex = data.get("experts") or {}
    accent, plain = arm_roles(tr)
    items = []
    ode_cells = [
        (spec, c)
        for spec in group_rows(ex)
        if (c := ex["cells"].get(f"ode/{spec['key']}"))
    ]
    solved = [(spec, c) for spec, c in ode_cells if c.get("expert_solving")]
    if tr and ode_cells:
        delta = tr["deltas"]["ode"]["by_checkpoint"][str(tr["checkpoint_T"])]
        n_above = sum(
            1
            for _, c in ode_cells
            if c["arms"][accent]["defined"]["return"]["mean"]
            > c["arms"][plain]["defined"]["return"]["mean"]
        )
        curve = tr["curves"]["ode"]
        items.append(
            f"<b>{esc(tr['arms'][accent]['label'])} (ODE):</b> return above the control's in {n_above} of "
            f"{len(ode_cells)} family × row cells; {pm(delta)} overall on the training-time eval "
            f"({f1(curve[accent]['mean'][-1])} vs {f1(curve[plain]['mean'][-1])})."
        )
    if ex:

        def frange(arm, cells):
            vals = [
                c["arms"][arm]["fraction"]["return"]["mean"]
                for _, c in cells
                if c["arms"]
                .get(arm, {})
                .get("fraction", {})
                .get("return", {})
                .get("mean")
                is not None
            ]
            return f"{min(vals):.2f}–{max(vals):.2f}" if vals else "–"

        sde_cells = [
            (spec, c)
            for spec in group_rows(ex)
            if (c := ex["cells"].get(f"sde/{spec['key']}")) and c.get("expert_solving")
        ]
        if sde_cells:
            items.append(
                f"<b>Training-time policy (SDE):</b> no gain. Both arms reach {frange(accent, sde_cells)} and "
                f"{frange(plain, sde_cells)} of the expert's return; the gain shows only under the "
                f"deterministic sampler."
            )
        s_ode = ode_cells
        if s_ode:
            kd_cpe = [c["arms"][accent]["excl"]["cpe"]["mean"] for _, c in s_ode]
            ctl_cpe = [c["arms"][plain]["excl"]["cpe"]["mean"] for _, c in s_ode]
            n_progress = sum(1 for a, b in zip(ctl_cpe, kd_cpe) if a > b)
            worst = max(
                s_ode,
                key=lambda sc: sc[1]["arms"][plain]["excl"]["cpe"]["mean"]
                - sc[1]["arms"][accent]["excl"]["cpe"]["mean"],
            )
            wf, wc = worst[0]["family"], worst[1]["arms"]
            items.append(
                f"<b>Not more progress:</b> the control moves further along the command than KD on "
                f"{n_progress} of {len(s_ode)} groups ({esc(wf)}: {f2(wc[plain]['excl']['cpe']['mean'])} "
                f"vs {f2(wc[accent]['excl']['cpe']['mean'])}, expert "
                f"{f2(worst[1]['experts'][ex['reference_expert']]['command_progress_efficiency_excl_spawn'])}). "
                f"KD's lead in return comes from elsewhere."
            )
    eta = next(iter(tr.get("eta", {}).values()), None) if tr else None
    if eta and accent:
        bound = eta.get("bound") or 1.25

        def pct_range(key):
            finals = [s["final"] for s in eta["arms"][key]["per_seed"] if "final" in s]
            return min(finals) / bound * 100, max(finals) / bound * 100

        kd_lo, kd_hi = pct_range(accent)
        ctl_lo, ctl_hi = pct_range(plain)
        fired = any(arm.get("clamped_ever") for arm in eta["arms"].values())
        items.append(
            f"<b>Side effect:</b> KD pushes the denoiser's noise η to {kd_lo:.0f}–{kd_hi:.0f}% of the "
            f"{f2(bound)} bound, about twice the control's {ctl_lo:.0f}–{ctl_hi:.0f}%. The clamp "
            f"{'fired' if fired else 'never fired'}."
        )
    return items


def draft_hero_cap(data):
    if len(arm_styles(data)) > 2:
        return multi_hero_cap(data)
    tr, ex = data.get("training") or {}, data.get("experts") or {}
    if not (tr and ex):
        return None
    accent, plain = arm_roles(tr)
    solved = [
        (spec, c)
        for spec in group_rows(ex)
        if (c := ex["cells"].get(f"ode/{spec['key']}")) and c.get("expert_solving")
    ]
    if not solved:
        return None

    def frange(arm):
        vals = [
            c["arms"][arm]["fraction"]["return"]["mean"]
            for _, c in solved
            if c["arms"].get(arm, {}).get("fraction", {}).get("return", {}).get("mean")
            is not None
        ]
        return f"{min(vals):.2f}–{max(vals):.2f}" if vals else "–"

    rows_txt = ", ".join(str(r) for r in ex["rows"])
    pooled = [
        f
        for f in ex["families"]
        if len([s for s in ex["groups"] if s["family"] == f and len(s["rows"]) > 1])
    ]
    groups_txt = f"{len(ex['groups'])} groups" + (
        f" ({', '.join(pooled)} pooled across rows)" if pooled else ""
    )
    n_seeds = len(tr["arms"][accent]["runs"])
    return (
        f"ODE, {tm(tr['checkpoint_T'])} transitions, the {len(solved)} family × row cells the experts "
        f"solve: {esc(tr['arms'][accent]['label'])} reaches {frange(accent)} of the expert's return, "
        f"{esc(tr['arms'][plain]['label'])} {frange(plain)}. {n_seeds} seeds per arm, rows {rows_txt} "
        f"of the mixed grid, {groups_txt}."
    )


def draft_hero_big(data):
    if len(arm_styles(data)) > 2:
        means = []
        ex = data.get("experts") or {}
        for a in arm_styles(data):
            if a["control"]:
                continue
            values = [
                c["arms"]
                .get(a["key"], {})
                .get("fraction", {})
                .get("return", {})
                .get("mean")
                for name, c in ex.get("cells", {}).items()
                if name.startswith("ode/") and c.get("expert_solving")
            ]
            values = [v for v in values if v is not None]
            if values:
                means.append(statistics_mean(values))
        return f"{min(means):.1f}–{max(means):.1f}" if means else None
    ex = data.get("experts") or {}
    accent, _ = arm_roles(data.get("training") or {})
    vals = []
    for spec in group_rows(ex):
        c = ex["cells"].get(f"ode/{spec['key']}")
        if c and c.get("expert_solving"):
            v = (
                c["arms"]
                .get(accent, {})
                .get("fraction", {})
                .get("return", {})
                .get("mean")
            )
            if v is not None:
                vals.append(v)
    if not vals:
        return None
    return f"≈{statistics_mean(vals):.1f}"


# ---------------------------------------------------------------- placeholders


def placeholder(slot, hint):
    return Markup(
        f'<div class="placeholder"><p><strong>PLACEHOLDER: {esc(slot)}.</strong></p>'
        f"<p>{esc(hint)}</p></div>"
    )


def bullets_or_placeholder(items, slot, hint, ordered=False):
    if not items:
        return placeholder(slot, hint)
    tag = "ol" if ordered else "ul"
    body = "".join(f"<li>{b}</li>" for b in items)
    return f"<{tag}>{body}</{tag}>"


# ---------------------------------------------------------------- main


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Render the supervisor brief from brief-data.json"
    )
    parser.add_argument("data", type=Path, help="brief-data.json from extract.py")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--sidecar", type=Path, default=None, help="YAML sidecar with the manual slots"
    )
    return parser.parse_args(argv)


def load_sidecar(path):
    if path is None:
        return {}
    return yaml.safe_load(path.read_text()) or {}


def _managed_value(value, digits=3):
    return "–" if value is None else f"{value:.{digits}g}"


def managed_view(data):
    """Template view of data["managed"] (EF6b); None when the brief has none.

    Values come verbatim from the extractor's verified lines; this only
    arranges them. A condition whose fingerprints differ across runs is split
    into one table per fingerprint, never overlaid.
    """
    managed = data.get("managed")
    if not managed:
        return None
    metrics = managed["metrics"]
    groups = {}
    for run in managed["runs"]:
        for line in run["aggregate"]:
            if line["transitions"] != run["final_transitions"]:
                continue
            key = (line["condition"], line["condition_fingerprint"])
            group = groups.setdefault(
                key,
                {
                    "condition": line["condition"],
                    "protocol": line["protocol"],
                    "rows": ", ".join(str(r) for r in json.loads(line["rows"])),
                    "runs": {},
                },
            )
            group["runs"].setdefault(run["label"], {})[line["metric"]] = line
    labels_by_condition = {}
    for (condition, _fp), group in groups.items():
        labels_by_condition.setdefault(condition, []).append(group)
    conditions = []
    for (condition, fingerprint), group in groups.items():
        labels = list(group["runs"])
        lines = []
        for metric in metrics:
            cells = []
            unit = ""
            for label in labels:
                line = group["runs"][label].get(metric)
                if line is None:
                    cells.append("–")
                    continue
                unit = line["unit"] or unit
                cells.append(
                    f"{_managed_value(line['equal_row_mean'])} "
                    f"({line['valid_count']}/{line['requested_count']})"
                    if line["state"] == "complete"
                    else f"refused: {line['reason']}"
                )
            lines.append({"metric": metric, "unit": unit, "cells": cells})
        note = (
            f"Condition fingerprint {fingerprint[:12]}; another table for this "
            "condition has a different fingerprint and is not overlaid."
            if len(labels_by_condition[condition]) > 1
            else ""
        )
        conditions.append(
            {
                "condition": condition,
                "protocol": group["protocol"],
                "rows": group["rows"],
                "run_labels": labels,
                "lines": lines,
                "note": note,
            }
        )
    per_row = {}
    for run in managed["runs"]:
        for line in run["rows"]:
            key = (run["label"], line["condition"], line["row"])
            per_row.setdefault(key, {})[line["metric"]] = line
    rows = []
    for (label, condition, row), by_metric in per_row.items():
        cells = []
        for metric in metrics:
            line = by_metric.get(metric)
            if line is None or line["mean"] is None:
                cells.append("–")
                continue
            ci = (
                f" [{_managed_value(line['ci95_low'])}, {_managed_value(line['ci95_high'])}]"
                if line["ci95_low"] is not None
                else ""
            )
            cells.append(
                f"{_managed_value(line['mean'])}{ci} "
                f"({line['valid_count']}/{line['requested_count']})"
            )
        rows.append({"label": label, "condition": condition, "row": row, "cells": cells})
    return {
        "metrics": metrics,
        "runs": [
            {**run, "checkpoints": run["grid"]["checkpoints"]}
            for run in managed["runs"]
        ],
        "conditions": conditions,
        "per_row": rows,
    }


def render(data, sidecar):
    sidecar = format_sidecar(sidecar)
    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        undefined=StrictUndefined,
        autoescape=True,
    )
    template = env.get_template("template.html.j2")
    tr, ex = data.get("training") or {}, data.get("experts") or {}
    accent, plain = arm_roles(tr)
    styles = arm_styles(data)
    multi = len(styles) > 2

    slots = sidecar.get("sections", {}) or {}
    hero = sidecar.get("hero", {}) or {}
    tldr_sidecar = sidecar.get("tldr")
    # drafted items are already HTML-safe (built with esc() inside); sidecar text is escaped
    tldr = tldr_sidecar if tldr_sidecar else draft_tldr(data)

    charts = {}
    if tr:
        for sampler in ("ode", "sde"):
            if sampler in tr.get("curves", {}):
                charts[f"return_{sampler}"] = return_chart(data, sampler, accent, plain)
                if "families_at_checkpoint" in tr["curves"][sampler].get(accent, {}):
                    charts[f"families_{sampler}"] = family_chart(
                        data, sampler, accent, plain
                    )
        charts["eta"] = eta_chart(data) if tr.get("eta") else ""
    ex_rows = group_rows(ex) if ex else []
    if ex and ex_rows:
        for sampler in ("ode", "sde"):
            if f"{sampler}/{ex_rows[0]['key']}" in ex.get("cells", {}):
                charts[f"fraction_{sampler}"] = dots_chart(
                    data, sampler, "fraction", accent, plain
                )
                charts[f"cpe_{sampler}"] = dots_chart(
                    data, sampler, "cpe", accent, plain
                )

    # numbers-behind-the-charts table (stride keeps the table readable)
    stride_rows = []
    if tr:
        ckpts = tr["checkpoints"]
        stride = max(1, math.ceil(len(ckpts) / 6))
        rows_t = [
            t for i, t in enumerate(ckpts) if i % stride == 0 or i == len(ckpts) - 1
        ]
        for t in rows_t:
            i = ckpts.index(t)
            row = {"T": t / 1e6}
            for sampler in ("ode", "sde"):
                for j, key in enumerate((accent, plain)):
                    row[f"{sampler}_{j}"] = "–"
                row[f"{sampler}_d"] = "–"
                if sampler not in tr["curves"]:
                    continue
                for j, key in enumerate((accent, plain)):
                    c = tr["curves"][sampler][key]
                    row[f"{sampler}_{j}"] = f"{f1(c['mean'][i])} ± {f1(c['sd'][i])}"
                if tr.get("deltas", {}).get(sampler):
                    row[f"{sampler}_d"] = pm(
                        tr["deltas"][sampler]["by_checkpoint"][str(t)]
                    )
            if multi:
                row["arms"] = {}
                for sampler in ("ode", "sde"):
                    row["arms"][sampler] = {}
                    for a in styles:
                        c = tr["curves"].get(sampler, {}).get(a["key"])
                        row["arms"][sampler][a["key"]] = (
                            f"{f1(c['mean'][i])} ± {f1(c['sd'][i])}" if c else "–"
                        )
            stride_rows.append(row)

    # unsolved cells table, expert CPE beside every student CPE
    unsolved_rows = []
    if ex:
        ref = ex["reference_expert"]
        for spec in group_rows(ex):
            for sampler in ("ode", "sde"):
                cell = ex["cells"].get(f"{sampler}/{spec['key']}")
                if (
                    cell is None
                    or cell.get("expert_solving") is not False
                    or sampler != "ode"
                ):
                    continue
                row = {"family": spec["family"], "rows": spec["label"]}
                expert_cell = cell["experts"].get(ref, {})
                row["expert"] = (
                    f"{f1(expert_cell.get('return_mean'))} / "
                    f"{f2(expert_cell.get('command_progress_efficiency_excl_spawn'))}"
                )
                for name, key in (("kd", accent), ("control", plain)):
                    if key in cell["arms"]:
                        a = cell["arms"][key]
                        row[name] = (
                            f"{stat_pair(a['defined']['return'], 1)} / "
                            f"{stat_pair(a['excl']['cpe'], 2)}"
                        )
                if multi:
                    row["arms"] = {}
                    for a in styles:
                        arm = cell["arms"].get(a["key"])
                        row["arms"][a["key"]] = (
                            f"{stat_pair(arm['defined']['return'], 1)} / {stat_pair(arm['excl']['cpe'], 2)}"
                            if arm
                            else "–"
                        )
                unsolved_rows.append(row)

    # drafted captions and notes (sidecar slots win over every draft)
    gap_txt = ""
    if not multi and tr and tr.get("deltas", {}).get("ode"):
        by_t = {t: d for t, d in tr["deltas"]["ode"]["by_checkpoint"].items()}
        parts = [
            f"{pm(d)} at {tm(int(t))}"
            for t, d in by_t.items()
            if int(t) in (tr["checkpoints"][0], tr["checkpoints"][-1])
        ]
        gap_txt = " The ODE gap moves: " + ", ".join(parts) + "."
    caption_return = (
        f"Return against training transitions, {draft_episodes(data)} episodes per checkpoint."
        + gap_txt
    )
    caption_families = (
        (
            f"Per family at {tm(tr['checkpoint_T'])}, mean over seeds of the family mean; "
            f"filled dot = {tr['arms'][accent]['label']}, open dot = {tr['arms'][plain]['label']}, "
            f"label = difference."
        )
        if tr
        else ""
    )
    if multi and tr:
        caption_families = f"Per family at {tm(tr['checkpoint_T'])}, mean over seeds; dots follow the λ order in the legend."
    caption_eta = ""
    eta_block = next(iter(tr.get("eta", {}).values()), None) if tr else None
    if eta_block:
        ranges = [
            (k, arm["final_range"])
            for k, arm in eta_block["arms"].items()
            if arm.get("final_range")
        ]
        ranges.sort(key=lambda kv: 0 if kv[0] == accent else 1)
        bits = [
            f"{arm_label_short(data, k)} ends at {min(v):.2f}–{max(v):.2f}"
            for k, v in ranges
        ]
        caption_eta = (
            f"η_max per iteration, every run. "
            + "; ".join(bits)
            + (
                ". The clamp fired on no iteration of any run."
                if not any(a.get("clamped_ever") for a in eta_block["arms"].values())
                else ". The clamp fired."
            )
        )
    caption_fraction = (
        "Student return ÷ expert return, per seed, then the mean over seeds. The dashed line "
        "is the expert. Rows marked * leave out spawn-terminated episodes (H-E59), as does "
        "every excluded number in this section."
    )
    caption_cpe = (
        (
            "Command-progress efficiency (CPE), raw: progress along the command ÷ commanded path. "
            "Students: mean over seeds; the expert's CPE is drawn beside every student CPE. The dashed "
            f"line at {ex['rule']['cpe_threshold']:g} is the expert-solving threshold."
        )
        if ex
        else ""
    )
    row_groups = (
        (data["meta"]["params"].get("row_groups") or {}) if data.get("meta") else {}
    )
    pooled = [fam for fam, spec in row_groups.items() if spec == "all"]
    row_group_note = (
        (
            (
                "rough is one row group (all rows pooled, Chris 2026-10-01); other families keep "
                "one group per row"
            )
            if "rough" in pooled
            else f"row groups: {row_groups}"
        )
        if row_groups
        else ""
    )
    protocol_note = (
        (
            f"Records from {ex['campaign']['path']}; rows "
            f"{', '.join(str(r) for r in ex['rows'])}; spawn threshold "
            f"{ex['rule']['spawn_steps']} steps; commanded-path floor "
            f"{ex['rule']['min_commanded_path_m']:g} m."
        )
        if ex
        else ""
    )
    experts_intro = ""
    if ex:
        experts_intro = (
            f"A post hoc eval of the students under ODE and SDE, and of the PPO experts under "
            f"the same oracle router the KD target uses. Rows "
            f"{', '.join(str(r) for r in ex['rows'])}, "
            f"{ex.get('episodes_per_row') or 'n'} episodes per family and row."
        )
    params_note = ""
    if data.get("meta") and ex:
        p = data["meta"]["params"]
        params_note = (
            f"row groups {p.get('row_groups')}; CPE ≥ {ex['rule']['cpe_threshold']:g}, fall ≤ "
            f"{ex['rule']['fall_threshold']:g}, spawn ≤ {ex['rule']['spawn_steps']} steps; "
            f"eta key {p.get('eta_key')}; fraction domain {p.get('fraction_domain')}"
        )
    elif data.get("meta"):
        params_note = f"eta key {data['meta']['params'].get('eta_key')}"

    text = {
        "hero_sentence": hero.get("sentence"),
        "hero_big": hero.get("big") or draft_hero_big(data) or "–",
        "hero_small": (hero.get("small") or "× expert"),
        "hero_cap": (slots.get("hero_cap") or draft_hero_cap(data)),
        "eyebrow": sidecar.get("eyebrow") or ["Progress brief", "", ""],
        "since": slots.get("since"),
        "problem": slots.get("problem"),
        "problem_key": slots.get("problem_key"),
        "approach": slots.get("approach"),
        "engineering": slots.get("engineering"),
        "what_changed_note": slots.get("what_changed_note"),
        "key_result": slots.get("key_result"),
        "experts_points": slots.get("experts_points"),
        "supports": slots.get("supports"),
        "does_not_support": slots.get("does_not_support"),
        "caveats": slots.get("caveats"),
        "viser": slots.get("viser"),
        "next_steps": slots.get("next_steps"),
        "discussion": slots.get("discussion"),
        "caption_return": slots.get("caption_return"),
        "caption_families": slots.get("caption_families"),
        "caption_eta": slots.get("caption_eta"),
        "caption_fraction": slots.get("caption_fraction"),
        "caption_cpe": slots.get("caption_cpe"),
        "sources_extra": sidecar.get("sources_extra") or [],
        "clips_note": slots.get("clips_note"),
    }
    draft_ctx = {
        "joined": lambda labels: ", ".join(labels),
        "caption_return": caption_return,
        "caption_families": caption_families,
        "caption_eta": caption_eta,
        "caption_fraction": caption_fraction,
        "caption_cpe": caption_cpe,
        "experts_intro": experts_intro,
        "row_group_note": row_group_note,
        "protocol_note": protocol_note,
        "params_note": params_note,
        "clips_note": (
            f"Matched clips: the same tile, start pose and command per row. Students at the "
            f"headline checkpoint; experts via the oracle router. Qualitative only."
            + (
                f" Skipped, no complete expert/control/KD set: "
                f"{'; '.join(data.get('clips_skipped') or [])}."
                if data.get("clips_skipped")
                else ""
            )
        ),
    }
    return template.render(
        data=data,
        managed=managed_view(data),
        text=text,
        charts=charts,
        tldr=tldr,
        accent=accent,
        plain=plain,
        arm_styles=styles,
        multi_arm=multi,
        stride_rows=stride_rows,
        unsolved_rows=unsolved_rows,
        draft=draft_ctx,
        kd_table=kd_influence_table,
        kd_chart=kd_share_lambda_chart,
        placeholder=placeholder,
        bullets=bullets_or_placeholder,
        stat_pair=stat_pair,
        f1=f1,
        f2=f2,
        pm=pm,
        tm=tm,
        esc=esc,
    )


def _video_duration(path: Path) -> float | None:
    try:
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return float(out)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def _extract_poster(source: Path, poster: Path) -> bool:
    """Middle frame as the poster JPG; False leaves the video without a poster."""
    duration = _video_duration(source)
    if duration is None:
        return False
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{duration / 2:.3f}",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        "-y",
        str(poster),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return poster.exists()


def _transcode_webm(source: Path, webm: Path) -> None:
    """Write a muted, 640 px wide VP9 copy beside the MP4 source."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vf",
        "scale=640:-2",
        "-c:v",
        "libvpx-vp9",
        "-crf",
        "36",
        "-b:v",
        "0",
        "-an",
        "-y",
        str(webm),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise RuntimeError(
            f"could not transcode {source} to VP9 WebM: {detail}"
        ) from exc
    if not webm.is_file() or webm.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg reported success but did not write {webm}")


def copy_clips(data, out_dir: Path):
    """Copy the listed clip files into out/assets/clips and extract a poster JPG per
    clip (middle frame, ffmpeg). Sets each cell's `files` map to relative URLs."""
    clips = data.get("clips") or []
    if not clips:
        return 0
    assets = out_dir / "assets" / "clips"
    assets.mkdir(parents=True, exist_ok=True)
    n = 0
    for cell in clips:
        cell["files"] = {}
        for policy, source_name in cell["clips"].items():
            source = Path(source_name)
            dest = assets / source.name
            if source.exists():
                if not dest.exists():
                    shutil.copy2(source, dest)
            rel_video = f"assets/clips/{dest.name}"
            webm = dest.with_suffix(".webm")
            if source.exists() and (not webm.exists() or webm.stat().st_size == 0):
                _transcode_webm(dest, webm)
            poster = dest.with_suffix(".jpg")
            have_poster = False
            if source.exists():
                if poster.exists():
                    have_poster = True
                else:
                    have_poster = _extract_poster(source, poster)
            cell["files"][policy] = {
                "video": rel_video,
                "webm": f"assets/clips/{webm.name}" if webm.exists() else None,
                "poster": f"assets/clips/{poster.name}" if have_poster else None,
            }
            n += 1
    return n


def main(argv=None) -> int:
    args = parse_args(argv)
    data = json.loads(args.data.read_text())
    sidecar = load_sidecar(args.sidecar)
    args.out.mkdir(parents=True, exist_ok=True)
    n_clips = copy_clips(data, args.out)
    page = render(data, sidecar)
    (args.out / "index.html").write_text(page)
    print(
        f"wrote {args.out / 'index.html'} ({len(page)} bytes, {n_clips} clip files copied)"
    )
    placeholders = page.count("PLACEHOLDER:")
    print(f"placeholders rendered: {placeholders}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
