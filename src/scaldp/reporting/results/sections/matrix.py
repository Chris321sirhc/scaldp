"""Comparison matrices from producer-owned cells and agreement classifications."""
from __future__ import annotations

from collections import Counter
import html
import math

from ..bundle import Bundle, BundleError
from ..claims import ClaimBook
from ..labels import arm_label, single_arm_label, student_label

NR = "task_return_v1"
CPE = "travel_v1/command_progress_efficiency"
METRICS = ((NR, "nr", "Native return", ".1f"),
           (CPE, "cpe", "Command-progress efficiency", ".3f"))
RUN_ORDER = (("gaussian", "zero"), ("trudi", "zero"), ("gaussian", "kd"),
             ("trudi", "kd"), ("gaussian", "am"), ("trudi", "am"))
# Hub artifacts this page links outside its publication (hrefs resolved at publish
# time): the tiered page's expert-teacher scan comparison panel and its owner report.
TIERED_PANEL = "hub:planning/reports/final-results-data/tiered/index.html#supp-scan-comparison"
SCAN_REPORT = "hub:planning/reports/2026-10-28-scan-cohort/report.md"


def esc(value):
    return html.escape(str(value), quote=True)


def scoped_rows(bundle, analysis, artifact):
    frame = bundle.table(analysis, artifact)
    if "condition" not in frame:
        raise BundleError(f"{artifact}: missing condition")
    frame = frame.loc[frame.condition.isin(bundle.scope.conditions)]
    for column, allowed in (("student", bundle.scope.students), ("arm", bundle.scope.arms)):
        if column in frame:
            frame = frame.loc[frame[column].isin(allowed)]
    return frame


def unique_row(frame, **where):
    selected = frame
    for key, value in where.items():
        selected = selected.loc[selected[key] == value]
    if len(selected) != 1:
        raise BundleError(f"expected one row for {where}, found {len(selected)}")
    return selected.iloc[0]


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise BundleError("non-finite results cell")
    return value


def teacher_value(teachers, metric, condition):
    return number(unique_row(teachers, metric=metric, condition=condition,
                             terrain_row="equal-row mean")["value"])


def groups(bundle, frame, *, scratch=True):
    for student, arm in RUN_ORDER:
        if student not in bundle.scope.students or arm not in bundle.scope.arms:
            continue
        if not scratch and arm == "zero":
            continue
        rows = frame.loc[(frame.student == student) & (frame.arm == arm)]
        for weight in sorted(set(rows["lambda"])):
            yield student, arm, number(weight)


def table_start(bundle, css):
    return (f'<div class="tscroll"><table class="{css}"><thead><tr><th>run_type</th>'
            + ''.join(f'<th>{esc(bundle.scope.label_of(c))}</th>' for c in bundle.scope.conditions)
            + '</tr></thead><tbody>')


def seed_strip(values, iqm, low, high):
    # Geometry only: seed statistics and deltas come from the artifact.
    def x(value):
        return 80 if high == low else 6 + 148 * (value - low) / (high - low)
    out = ['<svg class="mark" viewBox="0 0 160 24" aria-hidden="true">',
           '<path d="M6 12H154" stroke="currentColor" opacity=".25"/>']
    if low <= 0 <= high:
        out.append(f'<path d="M{x(0):.2f} 2V22" stroke="currentColor" opacity=".6" stroke-dasharray="2 2"/>')
    step = 12 / max(2, len(values) - 1)
    out.extend(f'<circle cx="{x(v):.2f}" cy="{6 + step*i:g}" r="2.8" fill="currentColor"/>'
               for i, v in enumerate(values))
    out.append(f'<path d="M{x(iqm):.2f} 2V22" stroke="currentColor" stroke-width="2.5"/></svg>')
    return ''.join(out)


def metric_matrix(bundle, cells, teachers, metric, *, comparators=()):
    rows = cells.loc[cells.metric == metric]
    if rows.empty:
        raise BundleError(f"matrix-cells: missing metric {metric}")
    values = [number(v) for key in ("seed0", "seed1", "seed2", "iqm") for v in rows[key]] + [0.0]
    for _, conditions in comparators:
        for seeds, iqm in conditions.values():
            values.extend(seeds)
            values.append(iqm)
    low, high = min(values), max(values)
    dmax = max(abs(number(v)) for v in rows.delta_vs_zero)
    out = [table_start(bundle, "matrix")]
    for student, arm, weight in groups(bundle, rows):
        label = single_arm_label(student, arm, weight if arm != "zero" else None)
        out.append(f'<tr><td>{esc(label)}</td>')
        for condition in bundle.scope.conditions:
            row = unique_row(rows, student=student, arm=arm, condition=condition, **{"lambda": weight})
            seeds = [number(row[f"seed{i}"]) for i in range(3)]
            iqm, delta = number(row.iqm), number(row.delta_vs_zero)
            kind = "positive" if delta > 0 else "negative" if delta < 0 else "neutral"
            tint = 3 + (12 * abs(delta) / dmax if dmax else 0)
            out.append(f'<td class="matrix-cell {kind}" style="background:color-mix(in srgb,currentColor {tint:.2f}%,transparent)">'
                       + seed_strip(seeds, iqm, low, high)
                       + f'<span class="reading">seeds {", ".join(f"{v:.3f}" for v in seeds)}</span>'
                         f'<span class="reading">IQM {iqm:.3f}</span><span class="delta">Δ {delta:+.3f}</span></td>')
        out.append('</tr>')
    for label, conditions in comparators:
        out.append(f'<tr><td>{esc(label)}</td>')
        for condition in bundle.scope.conditions:
            seeds, iqm = conditions[condition]
            out.append('<td class="matrix-cell neutral">'
                       + seed_strip(seeds, iqm, low, high)
                       + f'<span class="reading">seeds {", ".join(f"{v:.3f}" for v in seeds)}</span>'
                         f'<span class="reading">IQM {iqm:.3f}</span></td>')
        out.append('</tr>')
    out.append('<tr><td>teacher reference (routed forward ensemble)</td>')
    out.extend(f'<td class="teacher"><span class="badge">reference {teacher_value(teachers, metric, c):.3f} (equal-row mean)</span></td>'
               for c in bundle.scope.conditions)
    return ''.join(out) + '</tr></tbody></table></div>'


def agreement_matrix(bundle, agreement, view):
    rows = agreement.loc[agreement.view == view]
    if rows.empty:
        raise BundleError(f"agreement: missing view {view}")
    counts = Counter()
    out = [table_start(bundle, "vgrid agree")]
    arrows = {"up": "↑", "down": "↓", "flat": "·"}
    names = {"supported": "agree up", "against": "agree down", "mixed": "disagree", "flat": "one or both flat"}
    for student, arm, weight in groups(bundle, rows, scratch=False):
        label = single_arm_label(student, arm, weight)
        out.append(f'<tr><td class="who">{esc(label)}</td>')
        for condition in bundle.scope.conditions:
            row = unique_row(rows, student=student, arm=arm, condition=condition, **{"lambda": weight})
            cls = row.agreement_class
            if cls not in names or row.nr_move not in arrows or row.cpe_move not in arrows:
                raise BundleError("agreement: unknown display class or move")
            counts[cls] += 1
            out.append(f'<td class="vcell vc-{cls}"><span class="vword">{esc(row.agreement_label)}</span>'
                       f'<span class="vnum">NR Δ {number(row.nr_delta):+.2f} {arrows[row.nr_move]}</span>'
                       f'<span class="vnum">CPE Δ {number(row.cpe_delta):+.3f} {arrows[row.cpe_move]}</span></td>')
        out.append('</tr>')
    tally = ', '.join(f'{counts[k]} {name}' for k, name in names.items() if counts[k])
    return (f'<p class="test">{sum(counts.values())} treatment cells: {tally}.</p>'
            + ''.join(out) + '</tbody></table></div>')


class MatrixSection:
    section_id = "sec-matrix"

    def render(self, bundle: Bundle, claims: ClaimBook) -> str:
        cells = scoped_rows(bundle, "results_matrix_views", "matrix-cells")
        agreement = scoped_rows(bundle, "results_matrix_views", "agreement")
        teachers = scoped_rows(bundle, "results_teacher_reference", "teacher-reference")
        out = ['<h2>4. Comparison matrix</h2>',
               '<details class="minor"><summary>Cell: seed dots, IQM tick, Δ against the Base arm of the same student</summary>'
               '<p>Three dots show seed values; the tick shows IQM. Δ compares each arm with Base for the same student. '
               'Each metric has its own axis, tint scale and routed teacher reference. '
               'The reference uses the equal-row mean over the scoped difficulty rows. '
               'The reference rests on forward-scan experts: see the '
               f'<a href="{esc(TIERED_PANEL)}">expert-teacher scan comparison on the tiered page</a> and the '
               f'<a href="{esc(SCAN_REPORT)}">scan-cohort owner report</a>.</p></details>',
               '<div class="lswitch mswitch" role="radiogroup" aria-label="matrix metric">']
        views = (("nr", "Native return"), ("cpe", "Command-progress efficiency"),
                 ("sign", "Agreement: sign of Δ"), ("spread", "Agreement: outside Base interval"))
        for key, label in views:
            out.append(f'<input type="radio" name="mmetric" id="mm-{key}"{" checked" if key == "nr" else ""}>'
                       f'<label for="mm-{key}">{label}</label>')
        for metric, key, _, _ in METRICS:
            out.append(f'<div class="mview mv-{key}">{metric_matrix(bundle, cells, teachers, metric)}</div>')
        for view, note in (("sign", "Any non-zero Δ counts, however small; no interval."),
                           ("spread", "A metric counts as moved only outside Base’s 95% seed-bootstrap interval; otherwise flat. A comparison against existing intervals, not a test.")):
            out.append(f'<div class="mview mv-{view}"><p class="test">{note}</p>'
                       + agreement_matrix(bundle, agreement, view) + '</div>')
        return ''.join(out) + '</div>'


SECTION = MatrixSection()
