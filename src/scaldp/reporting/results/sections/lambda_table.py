"""D7.3 candidates at the scope's headline condition; selection stays in A8."""
from __future__ import annotations

from ..bundle import Bundle, BundleError
from ..claims import ClaimBook
from ..labels import arm_label, student_label
from .matrix import METRICS, esc, number, scoped_rows, teacher_value, unique_row


def reading(row, key, fmt, *, candidate=False):
    pick = " pick" if candidate else ""
    return (f'<span class="lv m-{key}{pick}">{number(row.iqm):{fmt}} '
            f'<small>[{number(row.ci95_low):{fmt}}, {number(row.ci95_high):{fmt}}]</small></span>')


def candidate(rows):
    """A8 repeats selection metadata on its per-weight rows."""
    statuses = set(rows.status)
    if len(statuses) != 1:
        raise BundleError("lambda-selection: inconsistent status")
    if statuses == {"refused"}:
        reasons = list(dict.fromkeys(str(value) for value in rows.reason))
        return None, '; '.join(reasons)
    picks = set(rows.selected_lambda)
    if len(picks) != 1:
        raise BundleError("lambda-selection: inconsistent selected_lambda")
    pick = number(next(iter(picks)))
    if pick not in set(rows["lambda"]):
        raise BundleError("lambda-selection: candidate has no per-weight row")
    return pick, None


class LambdaSection:
    section_id = "sec-lambda"

    def render(self, bundle: Bundle, claims: ClaimBook) -> str:
        condition = bundle.scope.headline_condition
        label = esc(bundle.scope.label_of(condition))
        rows = scoped_rows(bundle, "results_lambda_selection", "lambda-selection")
        rows = rows.loc[(rows.condition == condition) & (rows.arm != "zero")]
        scratch = scoped_rows(bundle, "results_matrix_views", "matrix-cells")
        teachers = scoped_rows(bundle, "results_teacher_reference", "teacher-reference")
        if rows.empty:
            raise BundleError("lambda-selection: no headline candidates")
        if 'headline_lambda' in rows:
            declared = rows[['student', 'arm', 'headline_lambda', 'headline_as_of', 'headline_reason']].drop_duplicates()
            declaration = '; '.join(f"{r.student} {r.arm.upper()} λ {r.headline_lambda:g}"
                                    for r in declared.itertuples())
        else:
            declaration = ''
        variants = [(student, arm) for student in ("gaussian", "trudi") for arm in ("kd", "am")
                    if student in bundle.scope.students and arm in bundle.scope.arms
                    and ((rows.student == student) & (rows.arm == arm)).any()]
        width = max(len(set(rows.loc[(rows.student == student) & (rows.arm == arm), "lambda"].dropna()))
                    for student, arm in variants)
        out = [f'<h2>3. λ candidates on {label} (D7.3)</h2>',
               f'<p class="test">IQM over 3 seeds, 95% seed-bootstrap interval in brackets. Rule D7.3: '
               f'highest IQM on {label}; the smallest λ whose interval overlaps the best interval wins. '
               'Outlined cell: automatic D7.3 sweep candidate for the shown metric. The declared weights govern the headline verdicts.</p>',
               '<div class="lswitch" role="radiogroup" aria-label="metric">']
        for _, key, name, _ in METRICS:
            out.append(f'<input type="radio" name="lmetric" id="lm-{key}" value="{key}"{" checked" if key == "nr" else ""}>'
                       f'<label for="lm-{key}">{name}</label>')
        out.append('<input type="radio" name="lmetric" id="lm-both" value="both"><label for="lm-both">both</label>')
        out.append('<div class="tscroll"><table class="ltable"><thead><tr><th>variant</th>'
                   + ''.join(f'<th>λ {i+1}</th>' for i in range(width))
                   + '<th>Base (λ = 0)</th><th>D7.3 candidate</th></tr></thead><tbody>')
        for student, arm in variants:
            group = rows.loc[(rows.student == student) & (rows.arm == arm)]
            weights = sorted(set(group["lambda"].dropna()))
            picks = {}
            for metric, _, _, _ in METRICS:
                metric_rows = group.loc[group.metric == metric]
                if metric_rows.empty:
                    raise BundleError(f"lambda-selection: missing {student}/{arm}/{metric}")
                picks[metric] = candidate(metric_rows)
            title = student_label(student)
            out.append(f'<tr><td class="who">{title} {arm_label(arm)}</td>')
            for weight in weights:
                out.append(f'<td><span class="llam">λ {number(weight):g}</span> ')
                for metric, key, _, fmt in METRICS:
                    row = unique_row(group, metric=metric, **{"lambda": weight})
                    pick, refusal = picks[metric]
                    out.append(f'<span class="lv m-{key}">refused: {esc(refusal)}</span> ' if refusal is not None
                               else reading(row, key, fmt, candidate=weight == pick) + ' ')
                out.append('</td>')
            out.extend('<td>—</td>' for _ in range(width - len(weights)))
            out.append('<td class="scr">')
            for metric, key, _, fmt in METRICS:
                row = unique_row(scratch, student=student, arm="zero", condition=condition,
                                 metric=metric, **{"lambda": 0})
                out.append(reading(row, key, fmt) + ' ')
            out.append('</td><td>')
            for metric, key, _, _ in METRICS:
                pick, refusal = picks[metric]
                text = f'refused: {esc(refusal)}' if refusal is not None else f'λ {pick:g}'
                out.append(f'<span class="lv m-{key} lpick">{text}</span> ')
            out.append('</td></tr>')
        out.append('</tbody></table></div></div>')
        if declaration:
            out.append(f'<p class="test">Declared headline weights ({esc(declared.iloc[0].headline_as_of)}): '
                       f'{esc(declaration)}. {esc(declared.iloc[0].headline_reason)}</p>')
        reference = '; '.join(f'{name.lower()} {teacher_value(teachers, metric, condition):{fmt}}'
                              for metric, _, name, fmt in METRICS)
        out.append(f'<p class="test">Routed teacher reference on {label}: {reference}.</p>')
        return ''.join(out)


SECTION = LambdaSection()
