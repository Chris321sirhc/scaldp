"""Corrected headline checkpoint curves and observed-grid exploratory AUC."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ..analyses.managed_grid_tables import aggregate_lines
from ..seed_statistics import bootstrap_iqm_ci, iqm
from .schema import NATIVE_RETURN
from .table import ScopedTable, corrected_evals, group_frame

ROW_COLUMNS = [
    "run_id",
    "student",
    "arm",
    "cell",
    "lambda",
    "seed",
    "group",
    "label",
    "transitions",
    "terrain_row",
    "value",
    "valid_count",
    "source",
    "source_sha256",
    "fingerprint",
    "scope_id",
]
CURVE_COLUMNS = [
    "run_id",
    "arm",
    "weight",
    "seed",
    "transitions",
    "value",
    "source",
    "student",
    "scope_id",
]


def curve_rows(st: ScopedTable, metric: str = NATIVE_RETURN) -> pd.DataFrame:
    """Admitted row measurements, excluding every context cohort."""
    evals = corrected_evals(st)
    evals = evals.loc[
        (evals["condition"] == st.scope.headline_condition)
        & (evals["metric"] == metric)
        & (evals["statistic"] == "mean")
    ]
    runs = st.runs.loc[st.runs["cohort"].isin(st.scope.cohorts)]
    records = []
    for _, block in group_frame(runs):
        for run in block.to_dict("records"):
            weights = sorted(
                runs.loc[
                    (runs.student == run["student"]) & (runs.arm == run["arm"]),
                    "lambda",
                ].unique()
            )
            cell = (
                "zero_kd"
                if run["arm"] == "zero"
                else f"{run['arm']}{weights.index(run['lambda']) + 1}"
            )
            for row in evals.loc[evals.run_id == run["run_id"]].to_dict("records"):
                records.append(
                    dict(
                        scope_id=st.scope.scope_id,
                        **{
                            k: run[k]
                            for k in (
                                "run_id",
                                "student",
                                "arm",
                                "lambda",
                                "seed",
                                "group",
                            )
                        },
                        cell=cell,
                        label=f"{run['group']} s{run['seed']}",
                        transitions=int(row["transitions"]),
                        terrain_row=int(row["terrain_row"]),
                        value=row["value"],
                        valid_count=row["valid_count"],
                        source=row["summary_path"],
                        source_sha256=row["summary_sha256"],
                        fingerprint=row["condition_fingerprint"],
                    )
                )
    result = pd.DataFrame(records, columns=ROW_COLUMNS)
    result.attrs["uncorrected_dropped"] = evals.attrs.get("uncorrected_dropped", [])
    return result.sort_values(
        ["arm", "lambda", "seed", "transitions", "terrain_row"],
        key=lambda c: c.map({"zero": 0, "kd": 1, "am": 2}) if c.name == "arm" else c,
        kind="stable",
    ).reset_index(drop=True)


def _curves(st: ScopedTable, metric: str = NATIVE_RETURN) -> pd.DataFrame:
    evals = corrected_evals(st)
    evals = evals.loc[
        (evals.condition == st.scope.headline_condition)
        & (evals.metric == metric)
        & (evals.statistic == "mean")
    ]
    out = []
    for run in st.runs.loc[st.runs.cohort.isin(st.scope.cohorts)].to_dict("records"):
        rows = (
            evals.loc[evals.run_id == run["run_id"]]
            .sort_values(["transitions", "terrain_row"])
            .to_dict("records")
        )
        cells = [
            dict(
                transitions=r["transitions"],
                condition=r["condition"],
                protocol=r["protocol"],
                observation_profile=r["observation_profile"],
                condition_fingerprint=r["condition_fingerprint"],
                row=r["terrain_row"],
                declared_rows=list(st.scope.rows),
                declared_row_weights=[1.0 / len(st.scope.rows)] * len(st.scope.rows),
                metrics={
                    metric: dict(
                        mean=None if pd.isna(r["value"]) else r["value"],
                        unit=r["unit"],
                        valid_count=r["valid_count"],
                        requested_count=r["requested_count"],
                    )
                },
            )
            for r in rows
        ]
        identity = SimpleNamespace(run_id=run["run_id"], label=run["run_id"])
        for line in aggregate_lines(
            identity, SimpleNamespace(source_id="run-table"), {"cells": cells}
        ):
            if line["state"] != "complete":
                continue
            out.append(
                dict(
                    scope_id=st.scope.scope_id,
                    student=run["student"],
                    run_id=run["run_id"],
                    arm=run["arm"],
                    weight=run["lambda"],
                    seed=run["seed"],
                    transitions=int(line["transitions"]),
                    value=line["equal_row_mean"],
                    source=json.dumps(
                        [
                            r["summary_path"]
                            for r in rows
                            if r["transitions"] == line["transitions"]
                        ]
                    ),
                )
            )
    return (
        pd.DataFrame(out, columns=CURVE_COLUMNS)
        .sort_values(["run_id", "transitions"])
        .reset_index(drop=True)
    )


def headline_curves(
    st: ScopedTable, metric: str = NATIVE_RETURN
) -> dict[str, list[tuple[int, float]]]:
    """Run id -> observed (transitions, equal-row mean); refused points stay absent."""
    frame = _curves(st, metric)
    return {
        rid: list(zip(block.transitions, block.value))
        for rid, block in frame.groupby("run_id", sort=True)
    }


def comparability(curve_rows: pd.DataFrame) -> dict:
    """Segment Gaussian fingerprints; retain early measurements with identity provenance.

    Identity files supply only runtime provenance, never measurement values.
    """
    raw = curve_rows.loc[curve_rows.student == "gaussian"]
    fingerprints = defaultdict(set)
    expected_rows = sorted(raw.terrain_row.unique())
    for r in raw.to_dict("records"):
        fingerprints[(int(r["transitions"]), int(r["terrain_row"]))].add(
            r["fingerprint"]
        )
    points = sorted(raw.transitions.unique())
    common = [
        int(t)
        for t in points
        if all(len(fingerprints[(t, row)]) == 1 for row in expected_rows)
    ]
    mismatch = []
    for r in raw.to_dict("records"):
        if r["transitions"] in common:
            continue
        path = Path(r["source"]).with_name("identity.json")
        identity = json.loads(path.read_text(encoding="utf-8"))
        mismatch.append(
            dict(
                run_id=r["run_id"],
                transitions=int(r["transitions"]),
                row=int(r["terrain_row"]),
                fingerprint=r["fingerprint"],
                parent_commit=identity["runtime"]["parent_commit"],
                source=str(path),
            )
        )
    if not mismatch:
        return dict(
            state="comparable", mismatched_points=[], common_window=common, rows=[]
        )
    # The existing campaign's declared interpretation. Preserve the exact provenance
    # record and wording; a different segmentation receives a generic description.
    commits = {r["parent_commit"][:7] for r in mismatch}
    reason = "Evaluator fingerprints differ; no override or equivalence assumed"
    if commits == {"c8eb2d9", "876914c"}:
        reason = (
            "Gaussian zero seed0 first four points use c8eb2d9 instead of 876914c; "
            "condition fingerprint includes runtime.parent_commit; no override or equivalence assumed"
        )
    return dict(
        state="segmented",
        mismatched_points=sorted({r["transitions"] for r in mismatch}),
        common_window=common,
        reason=reason,
        action="Keep raw points; no full-span zero-arm seed-IQM; common-window AUC for all arms; full-span KD/AM remain comparable",
        rows=mismatch,
    )


def trapezoid_auc(
    curve: list[tuple[int, float]], window: tuple[int, int] | None = None
) -> float:
    """Trapezoids between observed points only, without endpoint extrapolation."""
    import numpy as np

    points = sorted(
        (int(t), float(y))
        for t, y in curve
        if window is None or window[0] <= t <= window[1]
    )
    if len(points) < 2:
        raise ValueError("AUC needs at least two observed checkpoints")
    if len({t for t, _ in points}) != len(points):
        raise ValueError("AUC checkpoint transitions must be unique")
    return float(np.trapezoid([y for _, y in points], [t for t, _ in points]))


def _auc_tables(
    curves: pd.DataFrame, info: dict, raw: pd.DataFrame, *, common: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gaussian-only exploratory products, as in the collection's X3/X4."""
    frame = curves.loc[curves.student == "gaussian"]
    if common:
        frame = frame.loc[frame.transitions.isin(info["common_window"])]
    out = []
    for rid, block in frame.groupby("run_id", sort=True):
        block = block.sort_values("transitions")
        if len(block) < 2:
            continue
        first = block.iloc[0]
        area = trapezoid_auc(list(zip(block.transitions, block.value)))
        row = dict(
            scope_id=first.scope_id,
            student="gaussian",
            run_id=rid,
            arm=first.arm,
            weight=float(first.weight),
            seed=int(first.seed),
            first_transitions=int(block.transitions.iloc[0]),
            last_transitions=int(block.transitions.iloc[-1]),
            auc_return_transitions=area,
            normalized_auc=area
            / int(block.transitions.iloc[-1] - block.transitions.iloc[0]),
            source=f"gaussian-curves.csv:run_id={rid}",
            method="trapezoids between observed checkpoints; no t=0 extrapolation; exploratory",
        )
        if common:
            row["source"] += ";transitions in curve-comparability.json:common_window"
            row["method"] = (
                "observed common-fingerprint window; trapezoids; exploratory"
            )
        else:
            run_rows = raw.loc[raw.run_id == rid]
            changed = False
            for (transitions, terrain_row), population in raw.loc[
                raw.student == "gaussian"
            ].groupby(["transitions", "terrain_row"]):
                own = run_rows.loc[
                    (run_rows.transitions == transitions)
                    & (run_rows.terrain_row == terrain_row)
                ]
                if own.empty:
                    continue
                counts = Counter(population.fingerprint)
                maximum = max(counts.values())
                # A tie establishes no reference regime: refuse all tied runs.
                modes = [
                    fingerprint
                    for fingerprint, count in counts.items()
                    if count == maximum
                ]
                changed |= len(modes) != 1 or own.fingerprint.iloc[0] != modes[0]
            row["status"] = "available"
            if changed:
                row.update(
                    auc_return_transitions=float("nan"),
                    normalized_auc=float("nan"),
                    status="unavailable: mixed evaluator runtimes; H-E182",
                )
        out.append(row)
    auc = pd.DataFrame(out)
    summaries = []
    if auc.empty:
        return auc, pd.DataFrame()
    for (arm, weight), block in auc.groupby(["arm", "weight"], sort=True):
        block = block.sort_values("seed")
        values = block.normalized_auc.tolist()
        available = all(pd.notna(v) for v in values)
        ci = bootstrap_iqm_ci(values) if available else (float("nan"), float("nan"))
        row = dict(
            scope_id=block.scope_id.iloc[0],
            student="gaussian",
            arm=arm,
            weight=weight,
            **{f"seed{int(seed)}": value for seed, value in zip(block.seed, values)},
            iqm=iqm(values) if available else float("nan"),
            ci95_low=ci[0],
            ci95_high=ci[1],
            source=f"gaussian-{'common-window-' if common else ''}auc.csv:arm/weight",
        )
        if not common:
            row["status"] = (
                "available"
                if available
                else "not pooled: evaluator fingerprints differ; H-E182"
            )
        summaries.append(row)
    summaries = pd.DataFrame(summaries)
    # Match legacy headers, followed by the merged student and scope identity.
    return tuple(
        frame[
            [c for c in frame if c not in ("student", "scope_id")]
            + ["student", "scope_id"]
        ]
        for frame in (auc, summaries)
    )
