"""Headline corrected checkpoint curves and Gaussian exploratory AUC."""

from __future__ import annotations

from ..hashing import sha256_file
from ..results.curves import _auc_tables, _curves, comparability, curve_rows
from ..results.table import scoped, table_inputs
from .base import (
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    table_payload,
)


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    metric = ctx.parameters["metric"]
    raw = curve_rows(st, metric)
    curves = _curves(st, metric)
    info = comparability(raw)
    auc, summary = _auc_tables(curves, info, raw)
    common_auc, common_summary = _auc_tables(curves, info, raw, common=True)
    inputs = table_inputs(st)
    for path in sorted({r["source"] for r in info["rows"]}):
        from pathlib import Path

        inputs.append(
            dict(
                role="evaluator-identity", path=path, sha256=sha256_file(Path(path))[0]
            )
        )
    output = AnalysisOutput(analysis="results_curves")
    metadata = dict(
        scope_id=st.scope.scope_id,
        metric=metric,
        headline_condition=st.scope.headline_condition,
        uncorrected_dropped=raw.attrs.get("uncorrected_dropped", []),
        uncertainty="training-seed IQM and bootstrap CI; AUC exploratory, Gaussian only",
    )
    for artifact_id, frame in [
        ("curve-rows", raw),
        ("curves", curves),
        ("auc", auc),
        ("auc-summaries", summary),
        ("common-window-auc", common_auc),
        ("common-window-auc-summaries", common_summary),
        ("curve-comparability", None),
    ]:
        rows = (
            None
            if frame is None
            else frame.astype(object).where(frame.notna(), None).to_dict("records")
        )
        payload = table_payload(
            ctx=ctx,
            analysis=output.analysis,
            run_id=None,
            frames=[],
            run_ids=sorted(curves.run_id.unique()),
            inputs=inputs,
            metadata=metadata,
        )
        payload["data"] = info if frame is None else rows
        output.tables.append(TableArtifact(artifact_id, payload, rows))
    for student in st.scope.students:
        frame = curves.loc[curves.student == student].copy()
        if student == "gaussian":
            frame = frame.loc[frame.transitions.isin(info["common_window"])]
        for ext in ("png", "svg"):

            def render(path, frame=frame, student=student):
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                with plt.rc_context({"svg.hashsalt": "results-curves"}):
                    fig, axes = plt.subplots(
                        1,
                        len(st.scope.arms),
                        figsize=(13, 4),
                        sharey=True,
                        squeeze=False,
                    )
                    for ax, arm in zip(axes[0], st.scope.arms):
                        for _, block in frame.loc[frame.arm == arm].groupby(
                            "run_id", sort=True
                        ):
                            block = block.sort_values("transitions")
                            first = block.iloc[0]
                            ax.plot(
                                block.transitions / 1e6,
                                block.value,
                                label=f"λ={first.weight:g} s{first.seed}",
                            )
                        ax.set_title(f"{student} {arm}")
                        ax.set_xlabel("transitions (millions)")
                        if ax.lines:
                            ax.legend(fontsize=6)
                    axes[0][0].set_ylabel(
                        f"{st.scope.label_of(st.scope.headline_condition)} {metric}"
                    )
                    fig.tight_layout()
                    fig.savefig(
                        path, metadata={"Date": None} if path.suffix == ".svg" else {}
                    )
                    plt.close(fig)

            output.figures.append(FigureArtifact(f"curves-{student}", ext, render))
    return output
