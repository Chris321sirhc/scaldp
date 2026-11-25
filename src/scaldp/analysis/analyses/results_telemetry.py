"""Compute components and verbatim diagnostics from the scoped training histories.

Component timers exclude queue, startup, evaluation and idle time. Diagnostic
keys retain their logged semantics; they do not establish comparable objectives.
Resume overlap has already been resolved by the trainer reader.
"""

from __future__ import annotations

import math

from ..errors import RequestError
from ..results.schema import GROUP_KEYS
from ..results.table import group_frame, scoped, table_inputs
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload

_ANALYSIS = "results_telemetry"
_DISPLAY_KEYS = frozenset(
    (
        "Train/mean_reward",
        "trudi/actor_loss",
        "trudi/critic_loss",
        "trudi/actor_term_reward",
        "trudi/actor_term_beta_kl",
        "trudi/teacher/guided_kd/loss_weighted",
        "trudi/teacher/matching_reward_mean",
        "trudi/teacher/shaped_return_mean",
        "trudi/eta_min",
        "trudi/eta_max",
        "trudi/policy_sigma_min",
        "trudi/policy_sigma_max",
    )
)
_FINAL_PREFIXES = (
    "trudi/teacher/",
    "trudi/return_target",
    "trudi/eta",
    "trudi/policy_sigma",
    "Episode_Metrics/",
    "Episode_Termination/",
    "Metrics/",
    "trudi/objective",
    "trudi/actor",
    "trudi/critic",
    "trudi/mean_q",
    "trudi/soft_reward",
    "trudi/policy_entropy",
)
_DIAGNOSTIC_COLUMNS = (
    "run_id",
    "student",
    "arm",
    "weight",
    "seed",
    "transitions",
    "raw_key",
    "value",
    "source",
    "source_line",
    "scope_id",
)
_COMPUTE_COLUMNS = (
    "run_id",
    "student",
    "arm",
    "weight",
    "seed",
    "gpu",
    "transitions",
    "collection_seconds",
    "learning_seconds",
    "component_seconds",
    "updates",
    "telemetry_rows",
    "collection_count",
    "learning_count",
    "source",
    "scope_id",
)
_FINAL_COLUMNS = (
    "run_id",
    "group",
    "seed",
    "transitions",
    "raw_key",
    "value",
    "source",
    "source_line",
    "scope_id",
)
_TRAINING_COLUMNS = (
    "scope_id",
    "run_id",
    "student",
    "arm",
    "lambda",
    "seed",
    "key",
    "transitions",
    "value",
)
_SOURCE_COLUMNS = ("scope_id", "run_id", "source_path", "source_sha256", "lines")


def _training_series(histories, runs, scope_id):
    """Display samples and arithmetic means at clocks shared by every seed.

    All six grouping keys are retained internally, including input ablation
    and reset regime. No fixed seed roster or interpolation is introduced.
    """
    rows = []
    for _, group in group_frame(runs, GROUP_KEYS):
        ids = set(group.run_id)
        subset = histories.loc[histories.run_id.isin(ids)]
        display = subset.loc[
            subset.key.map(
                lambda k: k in _DISPLAY_KEYS or k.lower().startswith("eval/")
            )
        ]
        seed_runs = group.sort_values("seed")
        for key, metric in display.groupby("key", sort=True):
            vectors = []
            for run in seed_runs.to_dict("records"):
                values = dict(
                    metric.loc[
                        metric.run_id == run["run_id"], ["transitions", "value"]
                    ].itertuples(index=False, name=None)
                )
                vectors.append((run["seed"], run["run_id"], values))
            common = sorted(set.intersection(*(set(v) for _, _, v in vectors)))
            means = {x: sum(v[x] for _, _, v in vectors) / len(vectors) for x in common}
            for seed, run_id, values in [
                *vectors,
                (
                    "mean",
                    "three-seed arithmetic mean"
                    if len(vectors) == 3
                    else f"{len(vectors)}-seed arithmetic mean",
                    means,
                ),
            ]:
                xs = sorted(values)
                sample = xs[:: max(1, math.ceil(len(xs) / 180))]
                if xs and xs[-1] not in sample:
                    sample.append(xs[-1])
                first = seed_runs.iloc[0]
                for x in sample:
                    rows.append(
                        dict(
                            scope_id=scope_id,
                            run_id=run_id,
                            student=first.student,
                            arm=first.arm,
                            **{"lambda": first["lambda"]},
                            seed=str(seed),
                            key=key,
                            transitions=x,
                            value=values[x],
                        )
                    )
    return rows


def _frames(st, keys=None):
    """Build frames without disk access; runner owns serialization."""
    import pandas as pd

    runs = st.runs.loc[st.runs.cohort.isin(st.scope.cohorts)]
    histories = st.histories.loc[st.histories.run_id.isin(runs.run_id)]
    histories = histories.loc[
        histories.value.map(
            lambda v: isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
        )
    ]
    scope_id = st.scope.scope_id
    diagnostics, endpoints, compute, sources = [], [], [], []
    warnings = []
    by_run = {rid: frame for rid, frame in histories.groupby("run_id", sort=True)}
    for run in runs.to_dict("records"):
        h = by_run.get(run["run_id"])
        if h is None or h.empty:
            continue
        # The adapter omits transitions from metric keys; the axis records it
        # verbatim. Restore it once per source/record, without resolving overlap.
        clock = h.drop_duplicates(["source_path", "source_row", "transitions"]).copy()
        clock["key"] = "transitions"
        clock["value"] = clock["transitions"]
        raw = pd.concat([h, clock.loc[~clock["transitions"].isna()]], ignore_index=True)
        raw["source"] = raw["source_path"]
        raw["source_line"] = (
            raw["source_row"] + 1
        )  # trainer reader uses zero-based line indices
        raw["raw_key"] = raw["key"]
        raw["student"], raw["arm"], raw["weight"], raw["seed"] = (
            run["student"],
            run["arm"],
            run["lambda"],
            run["seed"],
        )
        raw["scope_id"] = scope_id
        selected = raw if keys is None else raw.loc[raw.raw_key.isin(keys)]
        diagnostics.append(selected[list(_DIAGNOSTIC_COLUMNS)])
        terminal = h.source_row.max()
        final = selected.loc[
            (selected.source_row == terminal)
            & selected.raw_key.str.startswith(_FINAL_PREFIXES)
        ].copy()
        final["group"] = run["group"]
        endpoints.append(final[list(_FINAL_COLUMNS)])
        identities = h[["source_path", "source_sha256"]].drop_duplicates()
        for identity in identities.to_dict("records"):
            source_h = h.loc[h.source_path == identity["source_path"]]
            sources.append(
                dict(
                    scope_id=scope_id,
                    run_id=run["run_id"],
                    **identity,
                    lines=int(source_h.source_row.max()) + 1,
                )
            )
        # Python accumulation in physical record order matches the collection.
        timers = {}
        counts = {}
        for name in ("collection", "learning"):
            values = (
                h.loc[h.key == f"Perf/{name}_time"]
                .sort_values("source_row")
                .value.tolist()
            )
            timers[name] = sum(values) if values else None
            counts[name] = len(values)
        if all(value is None for value in timers.values()):
            continue  # absence of timers never becomes zero compute
        source = identities.iloc[0].source_path if len(identities) == 1 else None
        gpu = run.get("gpu")
        if gpu is None or pd.isna(gpu):
            warnings.append(
                f"run {run['run_id']}: GPU identity absent from run table; compute GPU is null"
            )
            gpu = None
        compute.append(
            dict(
                run_id=run["run_id"],
                student=run["student"],
                arm=run["arm"],
                weight=run["lambda"],
                seed=run["seed"],
                gpu=gpu,
                transitions=h.loc[h.source_row == terminal, "transitions"].iloc[0],
                collection_seconds=timers["collection"],
                learning_seconds=timers["learning"],
                component_seconds=sum(timers.values())
                if None not in timers.values()
                else None,
                updates=counts["collection"] or None,
                telemetry_rows=int(terminal) + 1,
                collection_count=counts["collection"] or None,
                learning_count=counts["learning"] or None,
                source=f"{source}:all lines;Perf/collection_time+Perf/learning_time"
                if source
                else None,
                scope_id=scope_id,
            )
        )
    selected_histories = (
        histories if keys is None else histories.loc[histories.key.isin(keys)]
    )
    return {
        "compute": pd.DataFrame(compute, columns=_COMPUTE_COLUMNS),
        "diagnostic-histories": pd.concat(diagnostics, ignore_index=True)
        if diagnostics
        else pd.DataFrame(columns=_DIAGNOSTIC_COLUMNS),
        "training-series": pd.DataFrame(
            _training_series(selected_histories, runs, scope_id),
            columns=_TRAINING_COLUMNS,
        ),
        "logged-final-diagnostics": pd.concat(endpoints, ignore_index=True)
        if endpoints
        else pd.DataFrame(columns=_FINAL_COLUMNS),
        "telemetry-sources": pd.DataFrame(sources, columns=_SOURCE_COLUMNS),
    }, warnings


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """One registered analysis, five tables, scoped input provenance on each."""
    st = scoped(ctx)
    keys = ctx.parameters.get("keys")
    if keys is not None and (
        not isinstance(keys, list) or not all(isinstance(k, str) for k in keys)
    ):
        raise RequestError(
            "results_telemetry keys must be null or a list of raw key strings"
        )
    frames, warnings = _frames(st, keys)
    tables = []
    for artifact_id, frame in frames.items():
        rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
        payload = table_payload(
            ctx=ctx,
            analysis=_ANALYSIS,
            run_id=None,
            frames=[],
            inputs=table_inputs(st),
            metadata={
                "rows": rows,
                "scope_id": st.scope.scope_id,
                "columns": list(frame.columns),
                "interpretation": "Logged diagnostics only; component timers exclude queue, startup, evaluation and idle time.",
            },
        )
        tables.append(
            TableArtifact(
                artifact_id,
                payload,
                rows,
                csv_compression="gzip"
                if artifact_id == "diagnostic-histories"
                else None,
            )
        )
    return AnalysisOutput(
        analysis=_ANALYSIS,
        tables=tables,
        warnings=warnings,
        metadata={
            "rows": {name: len(frame) for name, frame in frames.items()},
            "scope_id": st.scope.scope_id,
        },
    )
