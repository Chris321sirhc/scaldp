"""Collapsed pending, crossing, lambda-sweep, and training detail."""

from __future__ import annotations

import html
import math

from ..bundle import BundleError
from ..labels import arm_label, single_arm_label, student_label


def esc(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return html.escape(str(value), quote=False)


def number(value, digits=3) -> str:
    return f"{float(value):.{digits}f}"


def transitions(value) -> str:
    return f"{int(value):,}"


def as_bool(value) -> bool:
    return value if isinstance(value, bool) else str(value).lower() == "true"


class DetailSection:
    section_id = "sec-detail"

    def render(self, bundle, claims) -> str:
        out = ["<h2>Detail</h2>"]
        out.append(self._pending(bundle, claims))
        out.append(self._sensitivity(bundle, claims))
        out.append(self._sweep(bundle, claims))
        out.append(self._training(bundle, claims))
        return "\n".join(out)

    def _pending(self, bundle, claims):
        heading = esc(claims.heading(bundle, "not-answerable"))
        rows = bundle.table("results_verdicts", "pending")
        rows = rows.loc[rows["result"].isna()]
        out = [f'<details class="section"><summary>{heading}</summary><div>',
               '<div class="tscroll"><table class="waits"><thead><tr><th>question</th><th>contrast</th><th>outstanding</th></tr></thead><tbody>']
        answers = None
        for row in rows.to_dict("records"):
            question = row.get("question", row.get("status_id", ""))
            contrast = row.get("contrast")
            if contrast is None or (isinstance(contrast, float) and math.isnan(contrast)) or contrast == "":
                if answers is None:
                    answers = bundle.table("results_verdicts", "hypothesis-answers")
                    if not {"question", "contrast"}.issubset(answers.columns):
                        raise BundleError("hypothesis-answers needs question and contrast columns")
                matches = answers.loc[answers["question"].eq(question), "contrast"].drop_duplicates()
                if len(matches) != 1 or not isinstance(matches.iloc[0], str) or not matches.iloc[0].strip():
                    raise BundleError(f"pending question {question!r} needs one unique contrast in hypothesis-answers")
                contrast = matches.iloc[0]
            out.append(f'<tr><td>{esc(question)}</td><td>{esc(contrast)}</td><td class="vc-pending">{esc(row.get("outstanding", ""))}</td></tr>')
        out.append("</tbody></table></div></div></details>")
        return "".join(out)

    def _sensitivity(self, bundle, claims):
        heading = esc(claims.heading(bundle, "sensitivity-90"))
        frames = bundle.table("results_threshold_crossings", "crossings")
        parts = []
        for fraction in (0.7, 0.9):
            frame = frames.loc[frames["fraction"].astype(float) == fraction]
            threshold = float(frame["threshold"].iloc[0])
            groups = {}
            for row in frame.to_dict("records"):
                groups.setdefault((str(row["student"]), str(row["arm"]), float(row["lambda"])), []).append(row)
            out = ['<div class="tscroll"><table class="se"><thead><tr><th>arm</th><th>crossed</th><th>seed 0</th><th>seed 1</th><th>seed 2</th></tr></thead><tbody>']
            order = [(st, arm) for st in ("gaussian", "trudi") for arm in ("zero", "kd", "am")]
            for student, arm in order:
                for (st, ar, lam), group in sorted(groups.items(), key=lambda item: item[0][2]):
                    if (st, ar) != (student, arm):
                        continue
                    group.sort(key=lambda row: int(row["seed"]))
                    n = sum(not as_bool(row["censored"]) for row in group)
                    label = single_arm_label(st, ar, lam if ar != "zero" else None)
                    out.append(f'<tr><td class="who">{label}</td><td class="{"vc-supported" if n else "vc-flat"}"><b>{n} / 3</b></td>')
                    for row in group:
                        if as_bool(row["censored"]):
                            cell = f'censored at {transitions(row["censored_at"])}'
                        else:
                            flag = ' <span class="flag" title="H-E182 comparability note">H-E182</span>' if as_bool(row.get("early_window_crossing", False)) else ""
                            cell = f'<b>{transitions(row["crossing_transitions"])}</b>{flag}'
                        out.append(f"<td>{cell}</td>")
                    out.append("</tr>")
            out.append("</tbody></table></div>")
            parts.append(f'<h3>{int(fraction * 100)}% of teacher (≥ {threshold:.3f})</h3>{"".join(out)}')
        return f'<details class="section"><summary>{heading}</summary><div>{"".join(parts)}</div></details>'

    def _sweep(self, bundle, claims):
        heading = esc(claims.heading(bundle, "sweep-heading"))
        frame = bundle.table("results_matrix_views", "matrix-cells")
        frame = frame.loc[frame["metric"] == "task_return_v1"]
        teachers = bundle.table("results_teacher_reference", "teacher-reference")
        teachers = teachers.loc[
            (teachers["metric"] == "task_return_v1")
            & (teachers["terrain_row"] == "equal-row mean")
        ]
        out = [f'<details class="section"><summary>{heading}</summary><div>',
               '<p class="body">Open a student and arm to compare its λ values side by side for each condition. Each condition repeats the matched Base reference row. These are fixed-weight observations, not a selected λ.</p>']
        for student in ("gaussian", "trudi"):
            for arm in ("kd", "am"):
                rows = frame.loc[(frame.student == student) & (frame.arm == arm)]
                if rows.empty:
                    continue
                label = f'Lambda sweep · {student_label(student)} · {arm_label(arm)}'
                out.append(f'<details class="minor sweep"><summary>{label}</summary><div>')
                weights = sorted(rows["lambda"].astype(float).unique())
                for condition in bundle.scope.conditions:
                    condition_rows = rows.loc[rows.condition == condition]
                    if condition_rows.empty:
                        continue
                    scratch = frame.loc[
                        (frame.student == student)
                        & (frame.arm == "zero")
                        & (frame["lambda"].astype(float) == 0.0)
                        & (frame.condition == condition)
                    ]
                    if len(scratch) != 1:
                        raise ValueError(f"sweep needs one matched scratch row for {student}/{condition}")
                    teacher = teachers.loc[teachers.condition == condition]
                    if len(teacher) != 1:
                        raise ValueError(f"sweep needs one teacher reference for {condition}")
                    scratch = scratch.iloc[0]
                    teacher_value = float(teacher.iloc[0]["value"])

                    def weight_label(weight):
                        return f"{weight:.1f}" if arm == "am" else f"{weight:g}"

                    def matrix_cell(row):
                        seeds = ", ".join(number(row[f"seed{i}"]) for i in range(3))
                        delta = float(row["delta_vs_zero"])
                        return (f'<td class="matrix-cell"><span class="reading">seeds {seeds}</span>'
                                f'<span class="reading">IQM {number(row["iqm"])}</span>'
                                f'<span class="delta">Δ {delta:+.3f}</span></td>')

                    out.append(f'<h3>{esc(condition)}</h3><div class="tscroll"><table class="matrix"><thead><tr><th>run_type</th>')
                    out.extend(f'<th>λ {weight_label(weight)}</th>' for weight in weights)
                    out.append("</tr></thead><tbody>")
                    out.append('<tr><td>Base reference</td>')
                    out.extend(matrix_cell(scratch) for _ in weights)
                    out.append("</tr>")
                    out.append(f'<tr><td>{arm_label(arm)} sweep</td>')
                    for weight in weights:
                        match = condition_rows.loc[condition_rows["lambda"].astype(float) == weight]
                        if len(match) != 1:
                            raise ValueError(f"sweep needs one {student}/{arm}/{weight:g}/{condition} cell")
                        out.append(matrix_cell(match.iloc[0]))
                    out.append("</tr>")
                    out.append('<tr><td>teacher reference</td>')
                    out.extend(
                        f'<td class="pending"><span class="badge">◷ reference {number(teacher_value)} (equal-row mean)</span></td>'
                        for _ in weights
                    )
                    out.append("</tr>")
                    out.append("</tbody></table></div>")
                    out.append('<p class="src">Source: matrix-cells and teacher-reference</p>')
                out.append("</div></details>")
        out.append("</div></details>")
        return "".join(out)

    def _training(self, bundle, claims):
        heading = esc(claims.heading(bundle, "training-heading"))
        frame = bundle.table("results_telemetry", "training-series")
        if "key" not in frame and "metric" in frame:
            frame = frame.rename(columns={"metric": "key"})
        if "lambda" not in frame and "weight" in frame:
            frame = frame.rename(columns={"weight": "lambda"})
        out = [f'<details class="section"><summary>{heading}</summary><div>',
               '<p class="legend">Seed lines: blue solid, orange dashed, purple dotted in seed order. The thicker foreground line is the three-seed mean. Each plot has its own vertical scale; x is transitions. No smoothing.</p>']
        keys = ["student", "arm", "lambda"]
        group_keys = list(frame.groupby(keys, sort=False, dropna=False).groups)
        group_keys.sort(key=lambda group: (("zero", "kd", "am").index(str(group[1])), str(group[0]), float(group[2])))
        for student, arm, lam in group_keys:
            group = frame.loc[(frame.student == student) & (frame.arm == arm) & (frame["lambda"].astype(float) == float(lam))]
            label = single_arm_label(str(student), str(arm), float(lam) if str(arm) != "zero" else None)
            out.append(f'<details class="minor training"><summary>{esc(label)}</summary><div>')
            ids = group.loc[group.seed.astype(str) != "mean"].sort_values("seed").drop_duplicates("seed")
            out.append('<p class="run-ids">' + "<br>".join(esc(v) for v in ids.run_id.tolist()) + '</p><div class="curve-grid">')
            for key, series in group.groupby("key", sort=True):
                out.append(_training_svg(key, series))
            out.append("</div></div></details>")
        out.append("</div></details>")
        return "".join(out)


def _training_svg(key, rows):
    series = {str(seed): part.sort_values("transitions") for seed, part in rows.groupby("seed", sort=False)}
    points = [row for part in series.values() for row in part.itertuples()]
    xmin, xmax = min(row.transitions for row in points), max(row.transitions for row in points)
    ymin, ymax = min(float(row.value) for row in points), max(float(row.value) for row in points)
    x = lambda value: 52 + 268 * (float(value) - xmin) / (xmax - xmin or 1)
    y = lambda value: 144 - 112 * (float(value) - ymin) / (ymax - ymin or 1)
    out = [f'<figure class="curve"><figcaption>{esc(key)}</figcaption><svg viewBox="0 0 340 182" role="img" aria-label="{esc(key)} by transitions"><title>{esc(key)}; three seeds and their mean</title>',
           '<path d="M52 30V144H320" fill="none" stroke="currentColor" opacity=".5"/>',
           f'<text x="48" y="144" text-anchor="end" fill="currentColor" font-size="10">{ymin:.3g}</text><text x="48" y="32" text-anchor="end" fill="currentColor" font-size="10">{ymax:.3g}</text>',
           f'<text x="52" y="162" fill="currentColor" font-size="10">{xmin}</text><text x="320" y="162" text-anchor="end" fill="currentColor" font-size="10">{xmax}</text><text x="185" y="179" text-anchor="middle" fill="currentColor" font-size="10">transitions</text>']
    colours = {"0": ("#0072b2", ""), "1": ("#d55e00", "5 3"), "2": ("#b070b0", "2 3"), "mean": ("var(--ink)", "")}
    for seed in ("0", "1", "2", "mean"):
        if seed not in series:
            continue
        ordered = series[seed]
        path = " ".join(("M" if i == 0 else "L") + f'{x(row.transitions):.2f},{y(row.value):.2f}' for i, row in enumerate(ordered.itertuples()))
        colour, dash = colours[seed]
        out.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="{2.4 if seed == "mean" else 1}" stroke-dasharray="{dash}"/>')
    out.append("</svg></figure>")
    return "".join(out)


SECTION = DetailSection()
