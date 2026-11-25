"""Fixed-weight hypothesis answers and attributed, dated status declarations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ..hashing import sha256_file
from ..results.schema import (
    CPE,
    NATIVE_RETURN,
    read_contrasts,
    read_disagreement,
    read_hypotheses,
    read_status,
    read_yaml,
)
from ..results.seed_values import final_seed_values
from ..results.selection import DEFAULT_SELECTION, read_selection
from ..results.headlines import final_contrasts
from ..results import h1a2
from ..results.stats import contrast_table
from ..results.table import scoped, table_inputs
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload

ANSWER_COLUMNS = (
    "question",
    "contrast",
    "conditions",
    "metric",
    "direction",
    "effect_range",
    "interval_summary",
    "verdict",
    "evidence",
    "declared",
    "scope_id",
    "weight_sensitive",
    "weight_sensitive_reason",
    "sweep_href",
    "caveat",
)
PENDING_COLUMNS = (
    "scope_id",
    "status_id",
    "question",
    "result",
    "dependency",
    "blocks",
    "status",
    "outstanding",
    "jobs",
    "lambda_only",
    "as_of",
    "attributed_to",
    "source",
)


def verdict(intervals: pd.DataFrame, book) -> str:
    """Apply the declared first-match rule; absence is never inconclusive."""
    if intervals.empty:
        return "not in scope"
    low, high = book.interval
    if intervals[[low, high]].isna().any().any():
        raise ValueError("verdict requires available contrast intervals")
    if not all(
        float("-inf") < float(v) < float("inf")
        for key in (low, high)
        for v in intervals[key]
    ):
        raise ValueError("verdict requires finite contrast intervals")
    if (intervals[low] > intervals[high]).any():
        raise ValueError("verdict interval endpoints are reversed")
    above = int(intervals[low].gt(0).sum())
    below = int(intervals[high].lt(0).sum())
    matches = {
        "all_above_zero": above == len(intervals),
        "all_below_zero": below == len(intervals),
        "none_clear_zero": above + below == 0,
        "otherwise": True,
    }
    return next(item.class_id for item in book.classes if matches[item.when])


def answer_rows(seeds, scope, book, families, status):
    """Recompute A3 contrasts in-process, then summarize their interval envelope."""
    metrics = tuple(
        dict.fromkeys(
            metric
            for question in book.questions
            if question.family
            for metric in (question.metrics or (NATIVE_RETURN, CPE))
        )
    )
    contrasts = {
        (family.family_id, metric): contrast_table(seeds, family, scope, metric)
        for family in families
        for metric in metrics
    }
    statuses = {entry.status_id: entry for entry in status.entries}
    rows = []
    for question in book.questions:
        if question.computed:
            continue
        base = dict(
            question=question.question,
            contrast=question.contrast,
            declared=question.declared,
            scope_id=scope.scope_id,
        )
        if question.declared:
            # Historical declarations remain verbatim, including their named
            # conditions. Only computed questions receive scope verdicts.
            rows.append(dict(base, metric=NATIVE_RETURN, **question.fields))
            continue
        if question.status:
            entry = statuses[question.status]
            for metric in question.metrics or (NATIVE_RETURN,):
                rows.append(
                    dict(
                        base,
                        metric=metric,
                        conditions="not available",
                        direction="unavailable",
                        effect_range="",
                        interval_summary="",
                        verdict="not answerable: " + entry.dependency,
                        evidence=entry.source,
                    )
                )
            continue
        for metric in question.metrics or (NATIVE_RETURN, CPE):
            frame = contrasts[(question.family, metric)]
            if question.student:
                frame = frame.loc[
                    frame.comparison.str.startswith(question.student + "/")
                ]
            if frame.empty:
                rows.append(
                    dict(
                        base,
                        metric=metric,
                        conditions="/".join(scope.conditions),
                        direction="unavailable",
                        effect_range="",
                        interval_summary="",
                        verdict="not in scope",
                        evidence="no scoped contrasts",
                    )
                )
                continue
            for condition in scope.conditions:
                selected = frame.loc[frame.condition == condition]
                result = verdict(selected, book)
                if selected.empty:
                    raise ValueError(
                        f"missing scoped contrasts: {question.question}/{condition}/{metric}"
                    )
                low, high = book.interval
                above = int(selected[low].gt(0).sum())
                below = int(selected[high].lt(0).sum())
                evidence = (
                    "pipeline/hypothesis/contrasts.csv:"
                    if metric == NATIVE_RETURN
                    else f"quality-differences.csv:metric={metric};"
                )
                evidence += f"hypothesis={question.family};condition={condition};comparison starts {question.student}/"
                rows.append(
                    dict(
                        base,
                        metric=metric,
                        conditions=condition,
                        direction=f"{above} above / {below} below / {len(selected) - above - below} include zero",
                        effect_range=f"{min(selected.estimate):.4f} to {max(selected.estimate):.4f}",
                        interval_summary=f"envelope [{min(selected[low]):.4f}, {max(selected[high]):.4f}]",
                        verdict=result,
                        evidence=evidence,
                    )
                )
    return pd.DataFrame(rows, columns=ANSWER_COLUMNS)


def sample_efficiency_answers(ctx, st, book, selection):
    """Describe owner group-curve crossings; never impute censored seed times.

    These verdicts describe observed checkpoint ordering, without a crossing-time
    bootstrap or survival model. They do not claim interval-based significance.
    """
    import json
    from .results_threshold_crossings import run as crossings_run

    output = crossings_run(ctx)
    groups = next(
        t.csv_rows for t in output.tables if t.artifact_id == "group-summaries"
    )
    groups = [r for r in groups if r["fraction"] == selection["headline_fraction"]]
    records = []
    for student in st.scope.students:

        def group(arm, weight):
            found = [
                r
                for r in groups
                if r["student"] == student and r["arm"] == arm and r["lambda"] == weight
            ]
            if len(found) != 1:
                raise ValueError(
                    f"missing sample-efficiency group: {student}/{arm}/{weight}"
                )
            return found[0]

        kd = group("kd", selection["weights"][student]["kd"])
        zero = group("zero", 0.0)
        ka, za = (r["iqm_return_curve_crossing_transitions"] for r in (kd, zero))
        kc, zc = (r["iqm_return_curve_censored"] for r in (kd, zero))
        # A crossing can only precede a censored comparator if it lies within
        # that comparator's observed window. Two censored groups have no order.
        if not kc and not zc:
            result = (
                "supported" if ka < za else "against" if ka > za else "inconclusive"
            )
        elif not kc and ka <= zero["iqm_return_curve_censored_at"]:
            result = "supported"
        elif not zc and za <= kd["iqm_return_curve_censored_at"]:
            result = "against"
        else:
            result = "inconclusive"

        def describe(r):
            return (
                f"censored at {r['iqm_return_curve_censored_at']}"
                if r["iqm_return_curve_censored"]
                else f"crossed at {r['iqm_return_curve_crossing_transitions']}"
            )

        records.append(
            dict(
                question="H1 sample efficiency",
                contrast=f"{student} KD − scratch; first observed group return-curve crossing",
                conditions=st.scope.headline_condition,
                metric=NATIVE_RETURN,
                direction=f"{student}: KD {describe(kd)}; scratch {describe(zero)}",
                effect_range="",
                interval_summary="descriptive observed-grid ordering; no crossing-time interval",
                verdict=result,
                evidence=f"group-summaries.csv:fraction={selection['headline_fraction']}; "
                f"censored seeds KD={json.dumps(json.loads(kd['censored_seeds']))}, scratch={json.dumps(json.loads(zero['censored_seeds']))}; "
                f"windows KD={kd['summary_window']}, scratch={zero['summary_window']}; "
                "censored seed crossing times remain null; teacher reference fixed; no interpolation",
                declared=False,
                scope_id=st.scope.scope_id,
            )
        )
    return records


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    hypotheses_path = Path(
        ctx.parameters.get("hypotheses_file", "configs/results/hypotheses.yaml")
    )
    status_path = Path(ctx.parameters.get("status_file", "configs/results/status.yaml"))
    contrasts_path = Path("configs/results/contrasts.yaml")
    book, status = read_hypotheses(hypotheses_path), read_status(status_path)
    families = read_contrasts(contrasts_path).families
    seeds = final_seed_values(st, [NATIVE_RETURN, CPE])
    answers = answer_rows(seeds, st.scope, book, families, status)
    selection_path = Path(ctx.parameters.get("selection_file", DEFAULT_SELECTION))
    selection = read_selection(selection_path)
    evidence = final_contrasts(st, seeds, selection)
    # Verdict rows stay return-only; CPE headline rows feed the tiered page.
    native = evidence.loc[evidence.metric == NATIVE_RETURN]
    computed = []
    for question in book.questions:
        if not question.computed or question.computed in ("sample-efficiency", "h1a2"):
            continue
        frame = native.loc[native.question == question.question]
        conditions = (
            (st.scope.headline_condition,)
            if question.computed in ("headline-h1", "headline-h2")
            else tuple(
                c for c in st.scope.conditions if c != st.scope.headline_condition
            )
            if question.computed == "h1a"
            else st.scope.conditions
        )
        blocks = [
            (condition, frame.loc[frame.condition == condition])
            for condition in conditions
        ]
        if question.computed in ("headline-h1", "headline-h1b", "teacher", "h1a"):
            blocks = [
                (condition, group)
                for condition, block in blocks
                for _, group in block.groupby("comparison", sort=True)
            ] or blocks
        for condition, block in blocks:
            unavailable = (
                block.empty or block[["ci95_low", "ci95_high"]].isna().any().any()
            )
            if unavailable:
                result = "not answerable: H1a cohort or training seeds not admitted"
                direction = "unavailable; no subset estimate"
            else:
                result = verdict(block, book)
                direction = f"{int(block.ci95_low.gt(0).sum())} above / {int(block.ci95_high.lt(0).sum())} below / {int((block.ci95_low.le(0) & block.ci95_high.ge(0)).sum())} include zero"
            flag = next(
                (
                    f
                    for f in selection.get("weight_sensitive", [])
                    if f["question"] == question.question
                    and condition in f["conditions"]
                    and f["metric"] == NATIVE_RETURN
                    and not block.empty
                    and block.comparison.iloc[0].startswith(f["student"] + " ")
                ),
                None,
            )
            caveat = " ".join(
                f"Caveat: {c['caveat'].strip()}"
                for c in selection["caveats"]
                if c["question"] == question.question
            )
            computed.append(
                dict(
                    question=question.question,
                    caveat=caveat,
                    contrast=question.contrast
                    if block.empty
                    else block.comparison.iloc[0],
                    weight_sensitive=bool(flag),
                    weight_sensitive_reason=flag["reason"] if flag else "",
                    sweep_href=flag["href"] if flag else "",
                    conditions=condition,
                    metric=NATIVE_RETURN,
                    direction=direction,
                    effect_range=""
                    if unavailable
                    else f"{block.estimate.min():.4f} to {block.estimate.max():.4f}",
                    interval_summary=""
                    if unavailable
                    else f"envelope [{block.ci95_low.min():.4f}, {block.ci95_high.max():.4f}]",
                    verdict=result,
                    evidence=f"headline-contrasts.csv:question={question.question};condition={condition}; Chris {selection['as_of']}; "
                    + selection["reason"],
                    declared=False,
                    scope_id=st.scope.scope_id,
                )
            )
    computed.extend(sample_efficiency_answers(ctx, st, book, selection))
    disagreement_path = Path(
        ctx.parameters.get("disagreement_file", "configs/results/disagreement.yaml")
    )
    declaration = read_disagreement(disagreement_path)
    panel = h1a2.panel_values(
        declaration, ctx.parameters.get("hub_root") or Path(__file__).resolve().parents[5]
    )
    points = h1a2.points(native, panel, st.scope)
    if any(q.computed == "h1a2" for q in book.questions):
        computed.extend(h1a2.answers(points, declaration, panel, st.scope))
    answers = pd.concat([answers, pd.DataFrame(computed)], ignore_index=True)
    answers["weight_sensitive"] = answers["weight_sensitive"].fillna(False).astype(bool)
    for column in ("weight_sensitive_reason", "sweep_href", "caveat"):
        answers[column] = answers[column].fillna("")
    pending = pd.DataFrame(
        [dict(scope_id=st.scope.scope_id, **asdict(entry)) for entry in status.entries],
        columns=PENDING_COLUMNS,
    )
    declarations = read_yaml(hypotheses_path)
    output = AnalysisOutput(
        analysis="results_verdicts",
        metadata={
            key: declarations[key]
            for key in (
                "wording_source",
                "hypotheses",
                "verdict_rule",
                "agreement_classes",
            )
        },
    )
    output.metadata["answered"] = list(status.answered)
    inputs = table_inputs(st) + [
        dict(role=role, path=str(path), sha256=sha256_file(path)[0])
        for role, path in [
            ("hypotheses", hypotheses_path),
            ("declared-status", status_path),
            ("contrast-families", contrasts_path),
            ("declared-selection", selection_path),
            ("declared-disagreement", disagreement_path),
            ("disagreement-panel-manifest", Path(panel["path"]) / "manifest.json"),
        ]
    ]
    for name, frame in [
        ("hypothesis-answers", answers),
        ("pending", pending),
        ("headline-contrasts", evidence),
        ("h1a2-points", points),
    ]:
        records = frame.astype(object).where(frame.notna(), None).to_dict("records")
        payload = table_payload(
            ctx=ctx,
            analysis=output.analysis,
            run_id=None,
            frames=[],
            run_ids=st.runs.loc[st.runs.cohort.isin(st.scope.cohorts)].run_id.tolist(),
            inputs=inputs,
            metadata=dict(scope_id=st.scope.scope_id, rows=records),
        )
        output.tables.append(TableArtifact(name, payload, records))
    return output
