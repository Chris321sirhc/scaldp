"""T1–T5 print views. Numeric owner CSVs retain their original precision."""

from __future__ import annotations

import csv
import math
import re
from decimal import Decimal

from . import published_figures as pf
from .tex_formatting import tex_escape

MISSING = r"\textemdash{}"


def decimal(value):
    if value is None or str(value) in ("", "None", "nan"):
        return MISSING
    return format(Decimal(str(value)).normalize(), "f")


def number(value, digits=1, *, preserve_small=False):
    if value is None or str(value) in ("", "None", "nan"):
        return MISSING
    x = float(value)
    if not math.isfinite(x):
        return MISSING
    if preserve_small and x and round(x, digits) == 0:
        return f"{x:.2g}"
    return f"{x:.{digits}f}"


def interval(row, key="estimate", digits=1):
    values = [number(row.get(key), digits)] + [
        number(row.get(k), digits, preserve_small=True) for k in ("ci95_low", "ci95_high")
    ]
    return MISSING if MISSING in values else f"{values[0]} [{values[1]}, {values[2]}]"


def integer(value):
    return MISSING if value is None or str(value) in ("", "None") else str(int(value))


def _uniform_count(counts):
    try:
        counts = [int(count) for count in counts]
    except (TypeError, ValueError):
        return None
    return counts[0] if counts and len(set(counts)) == 1 else None


def _headline_weights(rows):
    weights = {}
    for row in rows:
        if "H" in (row.get("choice") or ""):
            weights[(row["student"], row["arm"])] = decimal(row["lambda"])
    return "; ".join(
        f"{pf.STUDENT_LABEL[student]} {arm}: $\\lambda={weight}$"
        for (student, arm), weight in sorted(weights.items())
    )


def _print_arm_names(text):
    """Translate content labels only; preserve the established lambda subscripts."""
    parts = re.split(r"(\\lambda_(?:\{(?:KD|AM)\}|KD|AM))", text)
    names = {
        "kd": "Teacher loss",
        "am": "Teacher reward",
        "guided distillation": "Teacher loss",
        "action matching": "Teacher reward",
    }
    for index in range(0, len(parts), 2):
        parts[index] = re.sub(
            r"\b(?:KD|AM|guided[ -]distillation|action[ -]matching)\b",
            lambda match: names[match.group().lower().replace("-", " ")],
            parts[index],
            flags=re.IGNORECASE,
        )
    return "".join(parts)


def _longtable(headers, rows, caption, widths):
    """Fixed-width, page-breaking table at 9 pt; never scale the table."""
    headers = [_print_arm_names(cell) for cell in headers]
    rows = [[_print_arm_names(cell) for cell in row] for row in rows]
    caption = _print_arm_names(caption)
    columns = "@{}" + "".join(rf"p{{{w}\linewidth}}" for w in widths) + "@{}"
    head = " & ".join(headers) + r" \\"
    lines = [
        r"\begingroup",
        r"\fontsize{9}{11}\selectfont",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{longtable}}{{{columns}}}",
        rf"\caption{{{caption}}}\\",
        r"\toprule",
        head,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        head,
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    lines += [" & ".join(row) + r" \\" for row in rows]
    return "\n".join(lines + [r"\end{longtable}", r"\endgroup", ""])


def latex(register_id, rows, *, notes=""):
    def label(x):
        return tex_escape(str(x))

    def student(r):
        return label(pf.STUDENT_LABEL.get(r["student"], r["student"]))

    def arm(r):
        return {"zero": "Base", "kd": "KD", "am": "AM"}.get(r["arm"], label(r["arm"]))

    missing = (
        " An em dash means the owner supplied no value; the CSV retains the reason."
    )
    ci = " 95\\% seed-bootstrap CI; estimate [lo, hi]." + missing
    if register_id in ("T1", "T8"):
        cpe = register_id == "T8"
        seed_count = _uniform_count(r["n"] for r in rows)
        has_count_column = seed_count is None
        body = [
            [
                student(r),
                arm(r),
                decimal(r["lambda"]),
                *([integer(r["n"])] if has_count_column else []),
                interval(r, "iqm", 3 if cpe else 1),
                r["choice"] or MISSING,
            ]
            for r in rows
        ]
        caption = (
            (
                "Main results on CPE (command-progress efficiency), the second headline result; all weight cells. H means the headline weight fixed before scoring, the same weight as for task return. Headline weights: "
                if cpe else
                "Main results; all weight cells. H means the headline weight fixed before scoring: the weight the single-terrain runs trained with, used for every headline result. Headline weights: "
            )
            + _headline_weights(rows)
            + (
                ". D means the weight the automatic D7.3 rule would pick on CPE (highest seed-level IQM), shown as supporting evidence only. DH means both; an em dash means neither."
                if cpe else
                ". D means the weight the automatic D7.3 rule would pick (highest seed-level IQM), shown as supporting evidence only. DH means both; an em dash means neither."
            )
            + (f" {seed_count} seeds per cell." if seed_count is not None else "")
            + ci
        )
        excluded = sum(int(r.get("excluded_count") or 0) for r in rows)
        if excluded:
            caption += f" Excluded seeds: {excluded}; see CSV reasons."
        return _longtable(
            [
                "Student",
                "Arm",
                r"$\lambda$",
                *(["n"] if has_count_column else []),
                "CPE IQM [95\\% CI]" if cpe else "Return IQM [95\\% CI]",
                "Choice",
            ],
            body,
            caption,
            [
                0.12,
                0.19,
                0.09,
                *([0.035] if has_count_column else []),
                0.29,
                0.07,
            ],
        )
    if register_id == "T2":
        body = []
        last = None
        for r in rows:
            if r["student"] != last:
                body.append([rf"\multicolumn{{7}}{{l}}{{\textbf{{{student(r)}}}}}"])
                last = r["student"]
            censored = r["censored"] == "True"
            t = r["censored_at"] if censored else r["crossing_transitions"]
            time = number(float(t) / 1e6) if t else MISSING
            if censored:
                time = "$>" + time + "$"
            window = (
                number(float(r["first_observed_transitions"]) / 1e6)
                + "--"
                + number(float(r["last_observed_transitions"]) / 1e6)
            )
            body.append(
                [
                    arm(r),
                    decimal(r["lambda"]),
                    integer(r["seed"]),
                    time,
                    window,
                    number(r["best_threshold_fraction"], 2),
                    label(r["comparability_note"]) or MISSING,
                ]
            )
        thresholds = sorted({number(r["threshold"]) for r in rows})
        caption = (
            "Sample efficiency at 80\\% teacher return (threshold "
            + ", ".join(thresholds)
            + "). Times and observed windows are million transitions. $>x$: right-censored at last checkpoint, not a crossing. "
            "Best/threshold is the largest observed checkpoint return divided by the 80\\% threshold; it is not capped at 1. "
            "70/90\\% sensitivity rows remain in the published CSV. No interpolation or pooled seed times. "
            "E: early-window crossing; R: runtime-mismatch crossing; em dash in Flag means neither flag, otherwise unavailable values retain owner reasons."
        )
        # Keep full comparability notes in the twin; compact flags retain both published booleans.
        for r, printed in zip(rows, [r for r in body if len(r) == 7]):
            printed[-1] = ("E" if r.get("early_window_crossing") == "True" else "") + (
                "R" if r.get("runtime_mismatch_crossing") == "True" else ""
            ) or MISSING
            if r.get("comparability_note") and printed[-1] == MISSING:
                printed[-1] = "See note"
        reasons = sorted({r.get("comparability_note", "") for r in rows} - {""})
        if reasons:
            caption += " Comparability notes: " + label("; ".join(reasons))
        panels = []
        for key in dict.fromkeys(r["student"] for r in rows):
            own = [
                printed
                for r, printed in zip(rows, [p for p in body if len(p) == 7])
                if r["student"] == key
            ]
            panels.append(
                _longtable(
                    [
                        "Arm",
                        r"$\lambda$",
                        "Seed",
                        r"$t_{80}$ (M)",
                        "Window (M)",
                        r"Best/\newline threshold",
                        "Flag",
                    ],
                    own,
                    pf.STUDENT_LABEL[key] + ". " + caption,
                    [0.18, 0.07, 0.055, 0.10, 0.17, 0.15, 0.07],
                )
            )
        return "\n\\clearpage\n".join(panels)
    if register_id in ("T3", "T10"):
        cpe = register_id == "T10"
        counts = (
            count
            for row in rows
            for count in str(row["n_per_arm"]).split("/")
        )
        seed_count = _uniform_count(counts)
        has_count_column = seed_count is None
        body = [
            [
                label(r["contrast"]),
                label(r["weights"]),
                interval(r, digits=3 if cpe else 1),
                *([label(r["n_per_arm"])] if has_count_column else []),
            ]
            for r in rows
        ]
        caption = (
            (
                "CPE (command-progress efficiency), the second headline result: headline contrasts and supporting interaction/KD--Base contrasts at the declared weights. Unpaired resampling; the interaction has four independent arms and is supporting evidence, not the H2 test. No CPE weight-sensitivity annotation is published."
                if cpe else
                "Headline contrasts and supporting interaction/KD--Base contrasts. Unpaired resampling; the interaction has four independent arms."
            )
            + (f" {seed_count} seeds per cell." if seed_count is not None else "")
            + ci
            + ("" if cpe else " " + label(notes))
        )
        return _longtable(
            [
                "Contrast",
                "Weights",
                r"$\Delta$ IQM [95\% CI]",
                *(["n/arm"] if has_count_column else []),
            ],
            body,
            caption,
            [0.26, 0.19, 0.29, *([0.10] if has_count_column else [])],
        )
    if register_id == "T4":
        body = [
            [
                student(r),
                "Four-terrain" if r["question"] == "H1a.2" else "Single-terrain",
                label(r["family"]),
                number(r["disagreement"], 2),
                interval(r),
            ]
            for r in rows
        ]
        panels = sorted({r["panel_id"] for r in rows})
        caption = (
            "Disagreement and KD--Base gain; KD $\\lambda=0.005$. Separate training cohorts; no fitted trend or causal claim. Panel: "
            + label(", ".join(panels))
            + "."
            + ci
        )
        return _longtable(
            [
                "Student",
                "Training cohort",
                "Family",
                r"$D_f$",
                "KD--Base IQM [95\\% CI]",
            ],
            body,
            caption,
            [0.12, 0.19, 0.10, 0.08, 0.32],
        )
    if register_id == "T5":
        seed_count = _uniform_count(len(str(r["seeds"]).split()) for r in rows)
        has_seed_column = seed_count is None
        body = [
            [
                student(r),
                arm(r),
                decimal(r["lambda"]),
                *([label(r["seeds"])] if has_seed_column else []),
                decimal(Decimal(str(r["total_transitions"])) / 1000000)
                if r["total_transitions"]
                else MISSING,
                decimal(Decimal(str(r["checkpoint_interval_transitions"])) / 1000000)
                if r["checkpoint_interval_transitions"]
                else MISSING,
                integer(r["grid_points"]),
            ]
            for r in rows
        ]
        settings = {
            (
                r["eval_protocol"],
                r["eval_rows"],
                str(r["episodes_per_row"]),
                str(r["horizon_steps"]),
                str(r["row_weights"]),
            )
            for r in rows
        }
        if len(settings) != 1:
            raise pf.CheckFailed("T5 print caption needs a single evaluation protocol")
        protocol, terrain_rows, episodes, horizon, weights = settings.pop()
        caption = (
            "Declared protocol map, not observed checkpoint coverage. "
            + label(protocol)
            + "; rows "
            + label(terrain_rows)
            + "; "
            + label(weights)
            + " row weights; "
            + label(episodes)
            + " episodes per row; horizon "
            + label(horizon)
            + " steps. Budgets and checkpoint spacing are million transitions."
            + (f" {seed_count} seeds per cell." if seed_count is not None else "")
            + missing
        )
        return _longtable(
            [
                "Student",
                "Arm",
                r"$\lambda$",
                *(["Seeds"] if has_seed_column else []),
                "Planned budget (M)",
                r"Planned $\Delta$ (M)",
                "Grid points",
            ],
            body,
            caption,
            [
                0.11,
                0.16,
                0.075,
                *([0.09] if has_seed_column else []),
                0.13,
                0.12,
                0.08,
            ],
        )
    raise ValueError(register_id)


def _sorted(rows):
    return sorted(
        rows,
        key=lambda r: (
            r.get("student", ""),
            {"zero": 0, "kd": 1, "am": 2}.get(r.get("arm"), 0),
            float(r.get("lambda") or 0),
            int(r.get("seed") or 0),
        ),
    )


def table_rows(register_id, results):
    condition = pf._mixed_condition(results)
    notes = ""
    if register_id in ("T1", "T8"):
        metric = pf.CPE if register_id == "T8" else pf.RETURN
        if metric != pf.RETURN:
            pf._require_shared_cpe_weights(results)
        selections = [
            r
            for r in results.rows("lambda-selection.csv")
            if r["condition"] == condition and r["metric"] == metric
        ]
        rows = []
        for r in pf._mixed_summaries(results, metric):
            choice = ""
            if r["arm"] != "zero":
                matches = [
                    s
                    for s in selections
                    if s["student"] == r["student"]
                    and s["arm"] == r["arm"]
                    and float(s["lambda"]) == float(r["lambda"])
                ]
                if len(matches) != 1:
                    raise pf.CheckFailed(
                        "T1 needs unique selection metadata for every weight"
                    )
                s = matches[0]
                choice = (
                    "D" if float(r["lambda"]) == float(s["selected_lambda"]) else ""
                ) + ("H" if float(r["lambda"]) == float(s["headline_lambda"]) else "")
            rows.append({**r, "choice": choice})
        rows = _sorted(rows)
    elif register_id == "T2":
        marks = results.rows("headline-crossings.csv")
        curves = results.rows("curves.csv")
        rows = []
        identities = [r["run_id"] for r in marks]
        if len(set(identities)) != len(identities) or set(identities) != {
            r["run_id"] for r in curves
        }:
            raise pf.CheckFailed("T2 crossing identities differ from curves")
        for r in marks:
            own = sorted(
                (float(p["transitions"]), float(p["value"]))
                for p in curves
                if p["run_id"] == r["run_id"]
            )
            if not own or float(r["threshold"]) <= 0:
                raise pf.CheckFailed("T2 needs observed curves and positive threshold")
            at = next((x for x, y in own if y >= float(r["threshold"])), None)
            if (r["censored"] == "True") != (at is None) or (
                at is not None and at != float(r["crossing_transitions"])
            ):
                raise pf.CheckFailed("T2 crossing differs from curves")
            if r["censored"] == "True" and float(r["censored_at"]) != own[-1][0]:
                raise pf.CheckFailed("T2 censoring window differs from curves")
            if (
                float(r["fraction"]) != 0.8
                or float(r["first_observed_transitions"]) != own[0][0]
            ):
                raise pf.CheckFailed("T2 headline threshold/first observation differs")
            rows.append(
                {
                    **r,
                    "last_observed_transitions": own[-1][0],
                    "best_threshold_fraction": max(y for _, y in own)
                    / float(r["threshold"]),
                }
            )
        rows = _sorted(rows)
    elif register_id in ("T3", "T10"):
        metric = pf.CPE if register_id == "T10" else pf.RETURN
        if metric != pf.RETURN:
            pf._require_shared_cpe_weights(results)
        rows = pf._headline_contrasts(results, "F7", metric) + pf._headline_contrasts(
            results, "F8", metric
        )
        if metric != pf.RETURN:
            rows.append(pf.declared_interaction(results, metric))
        summaries = pf._mixed_summaries(results, metric)

        def count(s, a, w):
            return next(
                integer(r["n"])
                for r in summaries
                if r["student"] == s
                and r["arm"] == a
                and float(r["lambda"]) == float(w)
            )

        for i, r in enumerate(rows):
            if i < 2:
                s = pf.STUDENTS[i]
                r["contrast"] = pf.STUDENT_LABEL[s] + " KD − AM"
                r["weights"] = (
                    f"KD {decimal(r['a_lambda'])}; AM {decimal(r['b_lambda'])}"
                )
                r["n_per_arm"] = "/".join(
                    [count(s, "kd", r["a_lambda"]), count(s, "am", r["b_lambda"])]
                )
            else:
                r["contrast"] = (
                    "KD TruDi − Gaussian" if i == 2 else "2×2 interaction (supporting)"
                )
                r["weights"] = f"T {decimal(r['a_lambda'])}; G {decimal(r['b_lambda'])}"
                cells = (
                    [("trudi", "kd", r["a_lambda"]), ("gaussian", "kd", r["b_lambda"])]
                    if i == 2
                    else [
                        ("trudi", "kd", r["a_lambda"]),
                        ("trudi", "zero", 0),
                        ("gaussian", "kd", r["b_lambda"]),
                        ("gaussian", "zero", 0),
                    ]
                )
                r["n_per_arm"] = "/".join(count(*c) for c in cells)
        weights = pf.headline_lambdas(results)
        for s in pf.STUDENTS:
            if metric != pf.RETURN:
                # contrasts.csv is return-only; the same declared KD−Base contrast on CPE is
                # the published H1 headline row.
                candidates = [
                    {**r, "a_lambda": weights[(s, "kd")]}
                    for r in results.rows("headline-contrasts.csv")
                    if r["condition"] == condition
                    and r["question"] == "H1 headline mixed"
                    and r["comparison"] == f"{s} KD − scratch"
                    and r["metric"] == metric
                    and r["status"] == "available"
                ]
            else:
                candidates = [
                    r
                    for r in results.rows("contrasts.csv")
                    if r["condition"] == condition
                    and r["a_student"] == s
                    and r["b_student"] == s
                    and r["a_arm"] == "kd"
                    and r["b_arm"] == "zero"
                    and float(r["a_lambda"]) == float(weights[(s, "kd")])
                ]
            if len(candidates) != 1:
                raise pf.CheckFailed(f"{register_id} needs unique KD--Base supporting contrast")
            r = candidates[0]
            rows.append(
                {
                    **r,
                    "contrast": pf.STUDENT_LABEL[s] + " KD − Base (supporting)",
                    "weights": "KD " + decimal(r["a_lambda"]) + "; Base 0",
                    "n_per_arm": count(s, "kd", r["a_lambda"])
                    + "/"
                    + count(s, "zero", 0),
                }
            )
        notes = " ".join(
            sorted({r.get("weight_sensitive_reason", "") for r in rows} - {""})
        )
    elif register_id == "T4":
        pf._require(pf.check_disagreement_points(results))
        rows = sorted(
            results.rows("h1a2-points.csv"),
            key=lambda r: (r["question"], r["student"], r["family"]),
        )
    else:
        raise ValueError(register_id)
    if not rows:
        raise pf.CheckFailed(f"{register_id}: no published rows")
    return rows, notes


def render(register_id, results, out_dir):
    rows, notes = table_rows(register_id, results)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{register_id}-data.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tex = out_dir / f"{register_id}.tex"
    tex.write_text(latex(register_id, rows, notes=notes), encoding="utf-8")
    return [csv_path, tex]
