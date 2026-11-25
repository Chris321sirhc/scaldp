"""Hypothesis wording, owner verdicts, pair evidence and observed crossings."""

from __future__ import annotations

from html import escape

from ..bundle import BundleError
from ..labels import arm_label, contrast_label, headline_comparison_label, single_arm_label, student_label

NR = "task_return_v1"
CPE = "travel_v1/command_progress_efficiency"
METRICS = ((NR, "nr", ".1f"), (CPE, "cpe", ".3f"))


def esc(value):
    return escape(str(value), quote=True)


def records(bundle, analysis, artifact):
    # CSV nulls must not appear as the word "nan" in published status text.
    frame = bundle.table(analysis, artifact)
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def declarations(bundle):
    entries = [e for e in bundle.record.get("analyses", [])
               if e.get("name") == "results_verdicts" and e.get("status") == "available"]
    if len(entries) != 1:
        raise BundleError("RN2 needs one available results_verdicts record")
    data = entries[0].get("metadata", entries[0])
    if not isinstance(data.get("hypotheses"), list) or not isinstance(data.get("verdict_rule"), dict):
        raise BundleError("results_verdicts record needs hypotheses and verdict_rule blocks")
    return data["hypotheses"], data["verdict_rule"]


def interval_class(row):
    """Display the supplied interval, using the brief's closed zero-bound rule."""
    return "supported" if float(row["ci95_low"]) > 0 else "against" if float(row["ci95_high"]) < 0 else "mixed"


def effect_cell(row, fmt, *, colour=None):
    estimate = float(row["estimate"])
    cls = colour if colour is not None else interval_class(row)
    return (f'<td class="vcell vc-{esc(cls)}"><span class="vbig">{estimate:+{fmt}}</span>'
            f'<span class="vnum">[{float(row["ci95_low"]):{fmt}}, '
            f'{float(row["ci95_high"]):{fmt}}]</span></td>')


def missing_cell():
    return '<td class="vcell vc-flat">not in scope</td>'


def table_start(bundle, label):
    return ('<div class="tscroll"><table class="vgrid kdb"><thead><tr>'
            f'<th>{esc(label)}</th>' + ''.join(f'<th>{esc(bundle.scope.label_of(c))}</th>'
                                             for c in bundle.scope.conditions)
            + '</tr></thead><tbody>')


def pair_label(comparison):
    parts = comparison.split(" minus ")
    if len(parts) == 2:
        try:
            st1, a1, w1 = parts[0].split("/")
            st2, a2, w2 = parts[1].split("/")
            return contrast_label(st1, a1, float(w1), st2, a2, float(w2))
        except (ValueError, KeyError):
            pass
    return comparison


def _pairs(bundle, family, student, metric):
    artifact = "contrasts" if metric == NR else "quality-differences"
    rows = records(bundle, "results_contrasts", artifact)
    return [r for r in rows if r["hypothesis"] == family
            and r["comparison"].startswith(student + "/")
            and r["condition"] in bundle.scope.conditions and r.get("metric", NR) == metric]


def pair_table(bundle, rows, fmt):
    out = [table_start(bundle, "pair")]
    for pair in dict.fromkeys(r["comparison"] for r in rows):
        out.append(f'<tr><td class="who">{esc(pair_label(pair))}</td>')
        for condition in bundle.scope.conditions:
            found = [r for r in rows if r["comparison"] == pair and r["condition"] == condition]
            if len(found) > 1:
                raise BundleError(f"duplicate pair cell: {pair}/{condition}")
            out.append(effect_cell(found[0], fmt) if found else missing_cell())
        out.append('</tr>')
    return ''.join(out) + '</tbody></table></div>'


def pair_section(bundle, family, students):
    views, tallies = [], []
    for metric, key, fmt in METRICS:
        all_rows = []
        parts = []
        for student in students:
            rows = _pairs(bundle, family, student, metric)
            all_rows.extend(rows)
            if len(students) > 1:
                parts.append(f'<h4>{"Gaussian" if student == "gaussian" else "TruDi"}</h4>')
            parts.append(pair_table(bundle, rows, fmt))
        classes = [interval_class(r) for r in all_rows]
        tallies.append(f'{len(classes)} intervals: {classes.count("supported")} above zero, '
                       f'{classes.count("against")} below, {classes.count("mixed")} include zero')
        views.append(f'<div class="hv hv-{key}">' + ''.join(parts) + '</div>')
    return ('<details class="minor pairs"><summary>Per-pair contrasts. Native return, '
            + esc(tallies[0]) + '. CPE, ' + esc(tallies[1]) + '</summary><div>'
            '<p class="test">Each cell: difference of seed IQMs, 95% seed-bootstrap interval in brackets; '
            'colour by interval. Sources: contrasts (native return), quality-differences (CPE).</p>'
            + ''.join(views) + '</div></details>')


def _true(value):
    return str(value).lower() == "true"


def sample_efficiency_row(bundle, rows):
    out = [f'<tr><td class="who">sample efficiency, {esc(bundle.scope.label_of(bundle.scope.headline_condition))}</td>'
           f'<td class="vcell secell" colspan="{len(bundle.scope.conditions)}">']
    if not rows:
        return ''.join(out) + 'not in scope</td></tr>'
    thresholds = {float(r["threshold"]) for r in rows}
    fractions = {float(r["fraction"]) for r in rows}
    if len(thresholds) != 1 or len(fractions) != 1:
        raise BundleError("headline-crossings must have one threshold and fraction")
    early_note = ('H-E182: Gaussian early window precedes the common runtime window; Base s0 used a different evaluator runtime there. '
                  if any(_true(r.get("early_window_crossing")) for r in rows) else '')
    out.append(f'<span class="vout">First observed checkpoint (transitions) with '
               f'{esc(bundle.scope.label_of(bundle.scope.headline_condition))} native return ≥ {next(iter(thresholds)):.3f}, '
               f'{next(iter(fractions)) * 100:g}% of the routed teacher reference. '
               'Censored: never reached by the last checkpoint. No interpolation. '
               + early_note + 'Source: sample-efficiency.</span>')
    seeds = sorted({int(r["seed"]) for r in rows})
    prefix = ''.join(out)
    out = []
    out.append('<div class="tscroll"><table class="se"><thead><tr><th>arm</th><th>crossed</th>'
               + ''.join(f'<th>seed {seed}</th>' for seed in seeds) + '</tr></thead><tbody>')
    groups = {(r["student"], r["arm"], float(r["lambda"])) for r in rows}
    for student, arm, weight in sorted(groups, key=lambda k: (k[0] != "gaussian", k[0],
                                                            {"zero": 0, "kd": 1, "am": 2}.get(k[1], 3), k[2])):
        group = [r for r in rows if (r["student"], r["arm"], float(r["lambda"])) == (student, arm, weight)]
        crossed = sum(not _true(r["censored"]) for r in group)
        label = single_arm_label(student, arm, weight if arm != "zero" else None)
        out.append(f'<tr><td class="who">{esc(label)}</td><td class="vc-{"supported" if crossed else "flat"}"><b>{crossed} / {len(group)}</b></td>')
        for seed in seeds:
            selected = [r for r in group if int(r["seed"]) == seed]
            if len(selected) > 1:
                raise BundleError(f"duplicate crossing seed: {label}/{seed}")
            if not selected:
                out.append(missing_cell())
                continue
            row = selected[0]
            if _true(row["censored"]):
                out.append(f'<td class="vc-flat">censored at {int(row["censored_at"]):,}</td>')
            else:
                flag = (f' <span class="flag" title="{esc(row.get("comparability_note") or "")}">H-E182</span>'
                        if _true(row.get("early_window_crossing")) else '')
                out.append(f'<td><b>{int(row["crossing_transitions"]):,}</b>{flag}</td>')
        out.append('</tr>')
    out.append('</tbody></table>')
    return prefix + '\n'.join(out) + '</div></td></tr>'


def _pending_label(question):
    # Presentation labels from the brief; result and outstanding work remain declared inputs.
    return {"H1 headline mixed": "selected λ, mixed", "H1a.1": "H1a.1 single- vs four-terrain",
            "H1a.2": "H1a.2 disagreement vs gain", "H1b selected weights": "selected weights",
            "H2 headline mixed": "selected weights, mixed"}.get(question, question)


def verdict_grid(bundle, hypothesis, answers, pending, crossings, rule, metric):
    family = hypothesis.get("family")
    rows = [r for r in answers if family and r["question"].startswith(family + " /")
            and r["metric"] == metric]
    out = [table_start(bundle, "row")]
    classes = {r["id"]: r["display"] for r in rule["classes"]}
    classes.update({"not in scope": rule["not_in_scope"]["display"],
                    "not_in_scope": rule["not_in_scope"]["display"]})
    students = sorted({r["question"].split(" / ", 1)[1] for r in rows}, key=lambda s: (s != "gaussian", s))
    if family and not students:
        out.append(f'<tr><td colspan="{len(bundle.scope.conditions) + 1}">not in scope</td></tr>')
    for student in students:
        out.append(f'<tr><td class="who">{"Gaussian" if student == "gaussian" else "TruDi"}, fixed λ</td>')
        for condition in bundle.scope.conditions:
            found = [r for r in rows if r["question"].endswith(" / " + student) and r["conditions"] == condition]
            if len(found) > 1:
                raise BundleError(f"duplicate verdict cell: {family}/{student}/{condition}/{metric}")
            if not found:
                out.append(missing_cell())
                continue
            row = found[0]
            verdict = row["verdict"]
            if str(verdict).startswith("not answerable"):
                cls = rule["not_answerable"]["display"]
            else:
                cls = classes.get(verdict)
            if cls is None:
                raise BundleError(f"undeclared verdict class {verdict!r}")
            out.append(f'<td class="vcell vc-{esc(cls)}"><span class="vword">{esc(verdict)}</span>'
                       f'<span class="vnum">Δ {esc(row.get("effect_range") or "")}</span>'
                       f'<span class="vdir">{esc(row.get("direction") or "")}</span></td>')
        out.append('</tr>')
    computed = [r for r in answers if str(r.get('evidence') or '').startswith(('headline-contrasts.csv:', 'group-summaries.csv:'))
                and not _true(r.get('declared'))
                and not r['question'].startswith(('H1 scoped /', 'H1b scoped /', 'H2 scoped /'))
                and r['question'].split(' ')[0].split('.')[0] == hypothesis['id']
                and r['metric'] == metric]
    for row in computed:
        cls = 'pending' if row['verdict'].startswith('not answerable') else classes.get(row['verdict'], 'mixed')
        out.append(f'<tr><td class="who">{esc(row["question"])}: {esc(headline_comparison_label(row["contrast"]))}</td>'
                   f'<td class="vcell vc-{esc(cls)}" colspan="{len(bundle.scope.conditions)}">'
                   f'<span class="vword">{esc(row["verdict"])}</span> '
                   + (f'<a href="{esc(row["sweep_href"])}">weight-sensitive</a> '
                      f'<span>{esc(row["weight_sensitive_reason"])}</span> ' if _true(row.get('weight_sensitive')) else '')
                   + f'<span>{esc(row["conditions"])} · {esc(row["direction"])}</span> '
                   f'<span>Δ {esc(row.get("effect_range") or "")} {esc(row.get("interval_summary") or "")}</span>'
                   + (f'<span class="caveat">{esc(row["caveat"])}</span>' if row.get('caveat') else '')
                    + (f'<table><tr><th>Strict ordering</th><th>Spearman ρ rule</th><th>ρ</th></tr>'
                      f'<tr><td>{esc(row["strict_verdict"])}</td><td>{esc(row["spearman_verdict"])}</td>'
                      f'<td>{esc(row["rho"])}</td></tr></table>'
                      if str(row["question"]).startswith("H1a.2") and row.get("strict_verdict") else '')
                   + f'<small>{esc(row["evidence"])}</small></td></tr>')
    if hypothesis["id"] == "H1":
        out.append(sample_efficiency_row(bundle, crossings))
    for row in pending:
        question = row.get("question") or ""
        # Avoid matching H1 to H1a or H1b.
        if question.split(" ")[0].split(".")[0] != hypothesis["id"]:
            continue
        out.append(f'<tr><td class="who">{esc(_pending_label(question))}</td>'
                   f'<td class="vcell vc-pending" colspan="{len(bundle.scope.conditions)}">'
                   f'<span class="vword">not answerable yet</span>'
                   f'<span class="vout">{esc(row.get("outstanding") or row.get("dependency") or row.get("status") or "")}</span>'
                   f'<small>{esc(row.get("as_of") or "")} · {esc(row.get("attributed_to") or "")}</small></td></tr>')
    return ''.join(out) + '</tbody></table></div>'


class HypothesesSection:
    section_id = "sec-hypotheses"

    def render(self, bundle, claims):
        hypotheses, rule = declarations(bundle)
        answers = records(bundle, "results_verdicts", "hypothesis-answers")
        pending = records(bundle, "results_verdicts", "pending")
        crossings = records(bundle, "results_threshold_crossings", "headline-crossings")
        out = ['<h2>1. Hypotheses and verdicts</h2>',
               # RN1 wraps each section separately. :has keeps the shared switch valid across wrappers.
               '<style>body:has(#hm-cpe:checked) #sec-kd-vs-base .hv-nr,'
               'body:not(:has(#hm-cpe:checked)) #sec-kd-vs-base .hv-cpe {display:none}</style>',
               '<div class="lswitch hswitch" role="radiogroup" aria-label="metric for sections 1 and 2">'
               '<input type="radio" name="hmetric" id="hm-nr" checked><label for="hm-nr">Native return</label>'
               '<input type="radio" name="hmetric" id="hm-cpe"><label for="hm-cpe">Command-progress efficiency</label>'
               '<div class="hwrap">']
        # Preserve the brief's display order even though rule evaluation order differs.
        ordered = sorted(rule["classes"], key=lambda r: {"supported": 0, "mixed": 1, "inconclusive": 2, "against": 3}.get(r["id"], 4))
        legend = [(r["id"], r["display"], r["legend"]) for r in ordered]
        legend.append(("not answerable", rule["not_answerable"]["display"], rule["not_answerable"]["legend"]))
        out.append('<p class="chips">' + ' '.join(f'<span class="chip vc-{esc(cls)}">{esc(word)}</span>' for word, cls, _ in legend) + '</p>')
        out.append('<details class="minor"><summary>Verdict colours: all intervals above zero is supported, all below is against</summary><div><ul>'
                   + ''.join(f'<li><span class="chip vc-{esc(cls)}">{esc(word)}</span> {esc(meaning)}</li>' for word, cls, meaning in legend)
                   + '</ul><p class="lnote">Owner verdicts apply to the fixed weights in this scope. '
                   'Δ gives the range of contrast estimates; counts describe intervals relative to zero. '
                   'The metric switch applies to sections 1 and 2.</p></div></details>')
        for hypothesis in hypotheses:
            out.append(f'<section class="hyp"><h3><span class="hid">{esc(hypothesis["id"])}</span> '
                       f'{esc(hypothesis["wording"])}</h3><p class="test">{esc(hypothesis["test"])}</p>')
            if hypothesis.get("family"):
                for metric, key, _ in METRICS:
                    out.append(f'<div class="hv hv-{key}">' + verdict_grid(bundle, hypothesis, answers, pending, crossings, rule, metric) + '</div>')
                if hypothesis["family"] != "H1 scoped":
                    students = sorted({r["question"].split(" / ", 1)[1] for r in answers
                                       if r["question"].startswith(hypothesis["family"] + " /")}, key=lambda s: (s != "gaussian", s))
                    if students:
                        out.append(pair_section(bundle, hypothesis["family"], students))
            else:
                out.append(verdict_grid(bundle, hypothesis, answers, pending, crossings, rule, NR))
            out.append('</section>')
        teacher = [r for r in answers if r['question'] == 'teacher-vs-student']
        if teacher:
            out.append('<h3>Teacher versus student, declared weights</h3>')
            out.extend(f'<p>{esc(r["conditions"])}: {esc(r["verdict"])} · '
                       f'{esc(r["direction"])} · Δ {esc(r["effect_range"])} · '
                       f'{esc(r["interval_summary"])}</p>' for r in teacher)
        try:
            evidence = records(bundle, 'results_verdicts', 'headline-contrasts')
        except BundleError:
            evidence = []  # Historical bundles predate computed headline evidence.
        if evidence:
            out.append('<details><summary>Declared-weight and H1a per-student/arm contrasts</summary>'
                       '<p>Four-terrain minus single-terrain is a direct performance contrast; '
                       'it does not isolate why the policies differ. Teacher comparisons resample student '
                       'training seeds and draw the routed teacher mean from its trial standard error.</p>'
                       '<table><thead><tr><th>Question / condition</th><th>Comparison</th><th>Δ [95% CI]</th></tr></thead><tbody>')
            for r in evidence:
                reading = (esc(r.get('status', 'unavailable')) if r['estimate'] is None else
                           f'{float(r["estimate"]):+.4f} [{float(r["ci95_low"]):.4f}, {float(r["ci95_high"]):.4f}]')
                metric = '' if r.get('metric', NR) == NR else ' · CPE'
                out.append(f'<tr><td>{esc(r["question"])} / {esc(r["condition"])}{metric}</td>'
                           f'<td>{esc(headline_comparison_label(r["comparison"]))}</td><td>{reading}</td></tr>')
            out.append('</tbody></table></details>')
        for row in answers:
            if _true(row.get("declared")):
                fields = ("question", "contrast", "conditions", "metric", "direction", "effect_range",
                          "interval_summary", "verdict", "evidence")
                out.append('<p data-parity="declared-status">Declared: '
                           + ' · '.join(esc(row[field]) for field in fields if row.get(field) is not None)
                           + '</p>')
        return ''.join(out) + '</div></div>'


SECTION = HypothesesSection()
