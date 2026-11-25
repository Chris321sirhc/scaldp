"""Declared fixed-weight, all-pairs, interaction and difficulty contrasts."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd

from ..hashing import sha256_file
from ..results.schema import CPE, NATIVE_RETURN, read_contrasts
from ..results.seed_values import final_seed_values
from ..results.stats import (
    _family_pairs,
    SIDE_COLUMNS,
    _seed_lookup,
    contrast_table,
    side_columns,
    exact_permutation_p,
    holm,
)
from ..results.table import corrected_evals, group_frame, scoped, table_inputs
from .base import (
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    table_payload,
)
from .thesis_results import bootstrap_difference


def _difference(a, b):
    estimate, ci = bootstrap_difference([(1, a), (-1, b)])
    return dict(
        estimate=estimate,
        ci95_low=ci[0] if ci else None,
        ci95_high=ci[1] if ci else None,
        a_seeds=json.dumps(a),
        b_seeds=json.dumps(b),
    )


def _parse_pair(comparison):
    result = []
    for side in comparison.split(" minus "):
        student, arm, weight = side.split("/")
        result.append((student, arm, float(weight)))
    return result


def _all_pairs(lookup, families, scope, cross_conditions, metric=NATIVE_RETURN):
    """All within-condition pairs for one metric, Holm-corrected within that metric.

    The Holm family is one metric's pairs only (pre-stated for CPE, Chris option A,
    2026-11-17): adding a metric never changes another metric's adjusted p.
    """
    records = []
    for condition in scope.conditions:
        keys = sorted(k for k in lookup if k[-1] == condition)
        for a, b in itertools.combinations(keys, 2):
            av, bv = lookup[a].value.tolist(), lookup[b].value.tolist()
            hypothesis = "descriptive supplement"
            for family in families:
                if (a[:3], b[:3]) in _family_pairs(lookup, family, scope) or (
                    b[:3],
                    a[:3],
                ) in _family_pairs(lookup, family, scope):
                    hypothesis = family.family_id
                    break
            cross = a[0] != b[0] and condition in cross_conditions
            records.append(
                dict(
                    hypothesis=hypothesis,
                    condition=condition,
                    comparison="/".join(map(str, a[:3]))
                    + " minus "
                    + "/".join(map(str, b[:3])),
                    **_difference(av, bv),
                    exact_permutation_p=exact_permutation_p(av, bv),
                    holm_p_all_pairs=None,
                    holm_sensitivity_flag=None,
                    source=f"seed-values.csv:student/arm/lambda/condition;metric={metric}",
                    scope=(
                        f"exploratory all pairs; direction follows lexical order; cross-family corrected {condition}: evaluator builds differ between students, see results.md §5"
                        if cross
                        else "exploratory all pairs; direction follows lexical order"
                    ),
                    scope_id=scope.scope_id,
                )
            )
    for row, p in zip(records, holm([r["exact_permutation_p"] for r in records])):
        row.update(
            holm_p_all_pairs=p,
            holm_sensitivity_flag="passes 0.05" if p < 0.05 else "does not pass 0.05",
        )
    return pd.DataFrame(records)


def _interactions(lookup, families, scope, cross_conditions, metric=NATIVE_RETURN):
    """The supporting (T-KD − T-0) − (G-KD − G-0) interaction for one metric.

    Each metric is computed from its own seed values with the same four-arm unpaired
    seed bootstrap; return and CPE rows live in separate tables (Chris, 2026-11-24).
    """
    records = []
    # The declared across-student family supplies the students and KD weights;
    # the within-student scratch family supplies each control arm.
    for family in families:
        if family.pairing != "across_students":
            continue
        controls = [
            f
            for f in families
            if f.pairing == "within_student"
            and f.a.arm == family.a.arm
            and f.b.arm == "zero"
        ]
        if not controls:
            continue
        control_arm = controls[0].b.arm
        for a, b in _family_pairs(lookup, family, scope):
            ca = sorted({k[:3] for k in lookup if k[0] == a[0] and k[1] == control_arm})
            cb = sorted({k[:3] for k in lookup if k[0] == b[0] and k[1] == control_arm})
            for za, zb in itertools.product(ca, cb):
                for condition in scope.conditions:
                    vectors = [
                        lookup[(*key, condition)].value.tolist()
                        for key in (a, za, b, zb)
                    ]
                    estimate, ci = bootstrap_difference(
                        list(zip([1, -1, -1, 1], vectors))
                    )
                    cross = condition in cross_conditions
                    records.append(
                        dict(
                            condition=condition,
                            trudi_weight=a[2],
                            gaussian_weight=b[2],
                            contrast="(T-KD − T-0) − (G-KD − G-0)",
                            estimate=estimate,
                            ci95_low=ci[0] if ci else None,
                            ci95_high=ci[1] if ci else None,
                            seed_vectors=json.dumps(vectors),
                            source=f"seed-values.csv:student/arm/lambda/condition;metric={metric}",
                            scope="supporting exploratory interaction; four independent arms; not selected-weight T3"
                            + (
                                f"; cross-family corrected {condition}: evaluator builds differ between students"
                                if cross
                                else ""
                            ),
                            multiplicity="unadjusted exploratory interval; outside permutation sensitivity family",
                            scope_id=scope.scope_id,
                        )
                    )
    return pd.DataFrame(records)


def _secondary(seeds, final, runs, contrasts, scope, quality_metrics):
    metrics = (
        sorted(seeds.metric.unique())
        if quality_metrics is None
        else list(dict.fromkeys(quality_metrics))
    )
    lookups = {metric: _seed_lookup(seeds, metric) for metric in metrics}
    rows = final.loc[final.metric == NATIVE_RETURN].merge(
        runs[["run_id", "student", "arm", "lambda", "seed"]],
        on="run_id",
        validate="many_to_one",
    )
    row_lookup = {}
    for key, items in group_frame(
        rows, ("student", "arm", "lambda", "condition", "terrain_row")
    ):
        items = items.sort_values("seed")
        if items.seed.duplicated().any() or not items.valid_count.gt(0).all():
            raise ValueError(f"invalid difficulty contrast seeds: {key}")
        row_lookup[key] = items
    quality, difficulty = [], []
    for row in contrasts.to_dict("records"):
        a, b = _parse_pair(row["comparison"])
        common = {k: row[k] for k in ("hypothesis", "condition", "comparison")}
        condition = row["condition"]
        for metric in metrics:
            aa, bb = lookups[metric][(*a, condition)], lookups[metric][(*b, condition)]
            quality.append(
                dict(
                    **common,
                    metric=metric,
                    **_difference(aa.value.tolist(), bb.value.tolist()),
                    unit=aa.iloc[0].unit,
                    source="seed-values.csv:student/arm/lambda/condition/metric;summary_paths",
                    multiplicity="secondary exploratory; no adjusted interval",
                    **side_columns(a, b, aa, bb),
                    scope_id=scope.scope_id,
                )
            )
        for level in scope.rows:
            aa, bb = (
                row_lookup[(*a, condition, level)],
                row_lookup[(*b, condition, level)],
            )
            difficulty.append(
                dict(
                    **common,
                    terrain_row=level,
                    **_difference(aa.value.tolist(), bb.value.tolist()),
                    source=json.dumps(
                        aa.summary_path.tolist() + bb.summary_path.tolist()
                    ),
                    scope_id=scope.scope_id,
                )
            )
    quality_columns = [
        "hypothesis",
        "condition",
        "comparison",
        "metric",
        "estimate",
        "ci95_low",
        "ci95_high",
        "unit",
        "a_seeds",
        "b_seeds",
        "source",
        "multiplicity",
        *SIDE_COLUMNS,
        "scope_id",
    ]
    return pd.DataFrame(quality, columns=quality_columns), pd.DataFrame(difficulty)


def _difficulty_figure(frame, scope):
    def render(path):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        labels = sorted(set(frame.comparison)) if len(frame) else []
        columns = [(c, r) for c in scope.conditions for r in scope.rows]
        grid = np.full((max(1, len(labels)), len(columns)), np.nan)
        for row in frame.to_dict("records"):
            grid[
                labels.index(row["comparison"]),
                columns.index((row["condition"], row["terrain_row"])),
            ] = row["estimate"]
        limit = float(np.nanmax(abs(grid))) if np.isfinite(grid).any() else 1.0
        with plt.rc_context({"svg.hashsalt": "results-difficulty-effects"}):
            fig, ax = plt.subplots(figsize=(14, max(4, len(labels) * 0.39)))
            image = ax.imshow(
                grid, aspect="auto", cmap="RdBu", vmin=-limit or -1, vmax=limit or 1
            )
            ax.set_yticks(range(len(labels)), labels, fontsize=7)
            ax.set_xticks(
                range(len(columns)),
                [f"{scope.label_of(c)} r{r}" for c, r in columns],
                rotation=65,
                ha="right",
                fontsize=8,
            )
            ax.set_title(
                "Native-return difference · fixed weights · independent-arm seed IQM\nIntervals and seed vectors in difficulty-differences"
            )
            fig.colorbar(image, ax=ax, label="native return difference")
            fig.tight_layout()
            fig.savefig(
                path, dpi=160, metadata={"Date": None} if path.suffix == ".svg" else {}
            )
            plt.close(fig)

    return render


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    path = Path(ctx.parameters.get("contrasts_file", "configs/results/contrasts.yaml"))
    book = read_contrasts(path)
    seeds = final_seed_values(st)
    runs = st.runs.loc[st.runs.cohort.isin(st.scope.cohorts)]
    final = corrected_evals(st).merge(
        runs[["run_id", "transitions"]],
        on=["run_id", "transitions"],
        validate="many_to_one",
    )
    blocks = [contrast_table(seeds, family, st.scope) for family in book.families]
    contrasts = pd.concat(blocks, ignore_index=True)
    contrasts["interpretation"] = book.interpretation
    contrasts["holm_p_all_report_contrasts"] = holm(
        contrasts.exact_permutation_p.tolist()
    )
    # scope_id is always the last CSV column.
    contrasts = contrasts[[c for c in contrasts if c != "scope_id"] + ["scope_id"]]
    lookup = _seed_lookup(seeds, NATIVE_RETURN)
    quality, difficulty = _secondary(
        seeds, final, runs, contrasts, st.scope, ctx.parameters.get("quality_metrics")
    )
    cross_conditions = set(
        contrasts.loc[contrasts.comparability_note.ne(""), "condition"]
    )
    tables = {
        "contrasts": contrasts,
        "all-pairs": _all_pairs(lookup, book.families, st.scope, cross_conditions),
        "all-pairs-cpe": _all_pairs(
            _seed_lookup(seeds, CPE), book.families, st.scope, cross_conditions, CPE
        ),
        "fixed-weight-interactions": _interactions(
            lookup, book.families, st.scope, cross_conditions
        ),
        "fixed-weight-interactions-cpe": _interactions(
            _seed_lookup(seeds, CPE), book.families, st.scope, cross_conditions, CPE
        ),
        "difficulty-differences": difficulty,
        "quality-differences": quality,
    }
    inputs = table_inputs(st) + [
        dict(role="contrast-families", path=str(path), sha256=sha256_file(path)[0])
    ]
    # Runtime identity is read only for the cross-student corrected comparisons.
    if any(f.pairing == "across_students" for f in book.families):
        for summary in sorted(
            {
                json.loads(r["summary_paths"])[0]
                for r in seeds.to_dict("records")
                if r["condition"] in st.scope.required_corrections
            }
        ):
            identity = Path(summary).with_name("identity.json")
            inputs.append(
                dict(
                    role="evaluator-identity",
                    path=str(identity),
                    sha256=sha256_file(identity)[0],
                )
            )
    output = AnalysisOutput(analysis="results_contrasts")
    for name, frame in tables.items():
        records = frame.astype(object).where(frame.notna(), None).to_dict("records")
        payload = table_payload(
            ctx=ctx,
            analysis=output.analysis,
            run_id=None,
            frames=[],
            run_ids=runs.run_id.tolist(),
            inputs=inputs,
            metadata=dict(scope_id=st.scope.scope_id, rows=records),
        )
        output.tables.append(TableArtifact(name, payload, records))
    render = _difficulty_figure(difficulty, st.scope)
    output.figures = [
        FigureArtifact("difficulty-effects", ext, render) for ext in ("png", "svg")
    ]
    return output
