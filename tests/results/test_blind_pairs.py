"""One paired seed stays descriptive and fails closed on incomplete evidence."""
from dataclasses import replace

import pandas as pd
import pytest

from scaldp.analysis.results.blind import paired_values
from scaldp.analysis.results.schema import CPE, NATIVE_RETURN, DeclaredInputError
from scaldp.reporting.results.sections import tiers
from .test_lambda_selection import _table


def _pair():
    st = _table()
    depth = st.runs.loc[(st.runs.student == "trudi") & (st.runs.arm == "zero")
                        & (st.runs.seed == 1)].copy()
    blind = depth.copy()
    blind.run_id = "blind"
    blind["cohort"], blind["inputs_ablation"], blind["observation_profile"] = "ablation-blind", "blind", "blind"
    ev = st.evals.loc[st.evals.run_id == depth.run_id.iloc[0]].copy()
    ev.run_id = "blind"
    ev.summary_path = "blind/" + ev.summary_path
    ev.value -= 2.0
    twin = dict(student="trudi", arm="zero", seed=1, depth_run_id=depth.run_id.iloc[0],
                blind_run_id="blind", **{"lambda": 0.0})
    return replace(st, runs=pd.concat([depth, blind]), evals=pd.concat([st.evals, ev])), twin


@pytest.mark.parametrize("metric", [NATIVE_RETURN, CPE])
def test_fixture_pair_values_and_render_without_interval(metric):
    st, twin = _pair()
    result = paired_values(st.runs, st.evals, st.scope, [twin], metric)
    assert len(result) == 1 and result[0]["estimate"] == pytest.approx(2.0)
    assert "ci95_low" not in result[0]
    cell = dict(id="blind-cell", metric=metric, state="descriptive", twins=result,
                panel=type("Panel", (), dict(title="Depth against blind students"))(),
                student="trudi", scope=type("Scope", (), dict(label="Full"))(),
                reason="depth − blind, one paired seed per variant, no interval")
    tile, detail = tiers._cell_tile(cell), tiers._cell_detail(cell, 0)
    assert "depth − blind" in tile and "no interval" in detail
    assert "#run-blind" in detail and "seed 1" in detail
    assert all(word not in tile + detail for word in ("supported", "inconclusive", "95%"))


def test_missing_twin_refused():
    st, twin = _pair()
    with pytest.raises(DeclaredInputError, match="missing or duplicate blind twin"):
        paired_values(st.runs.loc[st.runs.run_id != "blind"], st.evals, st.scope, [twin], NATIVE_RETURN)


def test_missing_final_row_refused():
    st, twin = _pair()
    ev = st.evals.loc[~((st.evals.run_id == "blind") & (st.evals.terrain_row == 3))]
    with pytest.raises(DeclaredInputError, match="missing or refused final"):
        paired_values(st.runs, ev, st.scope, [twin], NATIVE_RETURN)


def test_row_pairs_match_final_reducer_and_preserve_side_fingerprints():
    from scaldp.analysis.results.blind import paired_row_values
    st, twin = _pair()
    rows = paired_row_values(st.runs, st.evals, st.scope, [twin], [NATIVE_RETURN, CPE])
    assert len(rows) == 2 * (len(st.scope.conditions) * len(st.scope.rows) + 1)
    assert all(r["estimate"] == pytest.approx(2) for r in rows)
    assert all("ci95_low" not in r and "verdict" not in r for r in rows)
    for metric in (NATIVE_RETURN, CPE):
        mean = next(r for r in rows if r["terrain_row"] == "all" and r["metric"] == metric)
        expected = paired_values(st.runs, st.evals, st.scope, [twin], metric)[0]
        assert mean["depth"] == expected["depth"]["value"]
        assert mean["blind"] == expected["blind"]["value"]
        assert len(__import__('json').loads(mean["depth_condition_fingerprints"])) == len(st.scope.rows)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "fingerprint", "checkpoint", "identity", "refused"])
def test_row_pairs_fail_closed(defect):
    from scaldp.analysis.results.blind import paired_row_values
    st, twin = _pair()
    ev, runs = st.evals.copy(), st.runs.copy()
    selected = (ev.run_id == "blind") & (ev.condition == st.scope.conditions[0]) & (ev.metric == NATIVE_RETURN)
    if defect == "missing":
        ev = ev.loc[~(selected & (ev.terrain_row == st.scope.rows[0]))]
    elif defect == "duplicate":
        ev = pd.concat([ev, ev.loc[selected & (ev.transitions == runs.loc[runs.run_id == "blind", "transitions"].iloc[0])].iloc[[0]]])
    elif defect == "fingerprint":
        ev.loc[selected, "condition_fingerprint"] = None
    elif defect == "checkpoint":
        runs.loc[runs.run_id == "blind", "transitions"] += 1
    elif defect == "identity":
        runs.loc[runs.run_id == "blind", "seed"] = 99
    else:
        ev.loc[selected, "valid_count"] = 0
    with pytest.raises((ValueError, DeclaredInputError)):
        paired_row_values(runs, ev, st.scope, [twin], [NATIVE_RETURN])


def test_row_pairs_apply_scope_corrections_and_segment_fingerprints():
    from scaldp.analysis.results.blind import paired_row_values
    st, twin = _pair()
    required = {c: "required" for c in st.scope.conditions}
    st = replace(st, scope=replace(st.scope, required_corrections=required))
    ev = st.evals.copy()
    ev["correction"] = "required"
    ev.loc[ev.run_id == "blind", "condition_fingerprint"] = "blind-condition"
    rows = paired_row_values(st.runs, ev, st.scope, [twin], [NATIVE_RETURN])
    assert all(not r["fingerprints_match"] for r in rows)
    ev.loc[ev.run_id == "blind", "correction"] = "old"
    with pytest.raises(DeclaredInputError, match="missing or refused"):
        paired_row_values(st.runs, ev, st.scope, [twin], [NATIVE_RETURN])
