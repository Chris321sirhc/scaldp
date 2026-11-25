"""Teacher loss minus Base: render A2's precomputed cells for both metrics."""

from .hypotheses import METRICS, effect_cell, esc, missing_cell, records, table_start
from ..bundle import BundleError
from ..labels import arm_label, student_label


class KDVsBaseSection:
    section_id = "sec-kd-vs-base"

    def render(self, bundle, claims):
        rows = records(bundle, "results_matrix_views", "kd-vs-base")
        out = ['<h2>2. Teacher loss − Base (λ = 0)</h2>',
               '<p class="test">Difference of seed IQMs, teacher loss arm minus the teacher-free Base (λ = 0) arm '
               'of the same student; 95% seed-bootstrap interval in brackets. '
               'Colour: interval above zero, below zero, or including zero. Source: kd-vs-base.</p>']
        for metric, key, fmt in METRICS:
            view = [r for r in rows if r["metric"] == metric and r["condition"] in bundle.scope.conditions]
            out.append(f'<div class="hv hv-{key}">' + table_start(bundle, "Loss arm"))
            groups = {(r["student"], float(r["lambda"])) for r in view}
            for student, weight in sorted(groups, key=lambda k: (k[0] != "gaussian", k[0], k[1])):
                name = student_label(student)
                out.append(f'<tr><td class="who">{esc(name)} loss λ {weight:g}</td>')
                for condition in bundle.scope.conditions:
                    found = [r for r in view if r["student"] == student and float(r["lambda"]) == weight and r["condition"] == condition]
                    if len(found) > 1:
                        raise BundleError(f"duplicate KD cell: {student}/{weight}/{condition}/{metric}")
                    out.append(effect_cell(found[0], fmt, colour=found[0]["interval_class"]) if found else missing_cell())
                out.append('</tr>')
            if not groups:
                out.append(f'<tr><td colspan="{len(bundle.scope.conditions) + 1}">not in scope</td></tr>')
            out.append('</tbody></table></div></div>')
        return ''.join(out)


SECTION = KDVsBaseSection()
