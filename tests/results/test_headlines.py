"""H-R5 declared choices, singleton admission, censoring and weight sensitivity."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scaldp.analysis.results.selection import read_selection
from scaldp.analysis.results.headlines import (
    final_contrasts,
    selected_seeds,
    seed_vector,
)
from scaldp.analysis.results.seed_values import final_seed_values
from scaldp.analysis.results.schema import NATIVE_RETURN
from scaldp.analysis.analyses import results_verdicts
from scaldp.reporting.thesis.runs_manifest import cell_record
from .test_lambda_selection import _table, _context


def test_declared_choice_changes_without_changing_the_automatic_sweep(tmp_path):
    from scaldp.analysis.analyses.results_lambda_selection import run

    st = _table()
    ctx = _context(st)
    original = pd.DataFrame(run(ctx).tables[0].csv_rows)
    config = read_selection()
    config["weights"]["trudi"]["am"] = 1.0
    path = tmp_path / "selection.yaml"
    path.write_text(yaml.safe_dump(config))
    ctx.parameters["selection_file"] = str(path)
    changed = pd.DataFrame(run(ctx).tables[0].csv_rows)
    pd.testing.assert_series_equal(original.selected_lambda, changed.selected_lambda)
    assert set(
        changed.loc[
            (changed.student == "trudi") & (changed.arm == "am"), "headline_lambda"
        ]
    ) == {1.0}
    assert set(
        original.loc[
            (original.student == "trudi") & (original.arm == "am"), "headline_lambda"
        ]
    ) == {0.1}


@pytest.mark.parametrize(
    "cell,arm", [("zero", "zero"), ("kd_selected", "kd"), ("am_selected", "am")]
)
def test_h1a_cells_have_family_specific_labels(cell, arm):
    identity = dict(
        profile="canonical_reverse_base",
        scope="h1a",
        cell=cell,
        weights={"kd": 0.005, "am": 0.1},
        seed=0,
        train_terrain="stairs",
    )
    stairs = cell_record(identity)
    slopes = cell_record({**identity, "train_terrain": "slopes"})
    assert stairs["arm"] == arm
    assert stairs["label"] != slopes["label"]
    assert stairs["group"].startswith("H1a stairs")


def test_campaign_admission_uses_saved_h1a_terrain(monkeypatch, tmp_path):
    from scaldp.reporting.thesis import run_table_inputs, runs_manifest

    directory = tmp_path / "misleading-mixed-basename"
    directory.mkdir()
    config = {
        "algorithm_profile": "canonical_reverse_base",
        "contract": {"observation_schema_version": 2, "camera_shape": [1, 58, 87]},
        "recipe_parameters": {"scope": "h1a", "family": "stairs"},
        "terrain": {"families": ["stairs"]},
        "managed_checkpoint_grid": {"condition": "stairs"},
    }
    path = directory / "run_identity.json"
    path.write_text(json.dumps({"baseline_config": config}))
    (directory / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        runs_manifest,
        "build",
        lambda *a, **k: SimpleNamespace(
            runs=[SimpleNamespace(record={}, run_dir=directory, notes=[])], excluded=[]
        ),
    )
    records, _ = run_table_inputs.campaign_records(tmp_path, [])
    assert records[0]["run_table"]["cohort"] == "h1a-72"
    assert records[0]["run_table"]["train_terrain"] == "stairs"
    config["terrain"]["families"] = ["rough"]
    path.write_text(json.dumps({"baseline_config": config}))
    (directory / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="inconsistent H1a terrain"):
        run_table_inputs.campaign_records(tmp_path, [])


def test_h1a_contrasts_keep_training_cohorts_and_family_seeds_separate():
    st = _table()
    st = replace(st, runs=st.runs.loc[st.runs.inputs_ablation == "none"].copy())
    declared = read_selection()
    seeds = final_seed_values(st, [NATIVE_RETURN])
    chosen = selected_seeds(seeds, declared)
    runs = st.runs.loc[st.runs.run_id.isin(chosen.run_id)].copy()
    singleton_runs, singleton_evals = [], []
    for family in ("stairs", "waves"):
        own = runs.copy()
        original = own.run_id.tolist()
        own.run_id = family + "." + own.run_id
        own["cohort"], own["train_terrain"] = "h1a-72", family
        ev = st.evals.loc[
            st.evals.run_id.isin(original) & (st.evals.condition == family)
        ].copy()
        ev.run_id = family + "." + ev.run_id
        ev.value -= 10
        singleton_runs.append(own)
        singleton_evals.append(ev)
    augmented = replace(
        st,
        runs=pd.concat([st.runs, *singleton_runs]),
        evals=pd.concat([st.evals, *singleton_evals]),
    )
    result = final_contrasts(augmented, seeds, declared)
    h1a = result.loc[result.question == "H1a.1"]
    assert len(h1a) == 12  # two families × two students × three arms
    assert h1a.estimate.tolist() == pytest.approx([10] * 12)
    assert all("synthetic." in s for s in h1a.a_run_ids)
    assert all(s.startswith(("stairs.", "waves.")) for s in h1a.b_run_ids)
    # The original 42-run contrasts still see only their own training cohort.
    assert len(selected_seeds(seeds, declared)) == len(chosen)


def test_missing_training_seed_cannot_become_an_available_contrast():
    st = _table()
    seeds = final_seed_values(st, [NATIVE_RETURN])
    cell = seeds.loc[
        (seeds.student == "trudi")
        & (seeds.arm == "zero")
        & (seeds.condition == "stairs")
    ]
    with pytest.raises(ValueError, match="seeds 0, 1, 2"):
        seed_vector(cell.loc[cell.seed != 2])


@pytest.mark.parametrize(
    "kd_at,zero_at,kc,zc,expected",
    [
        (20, 40, False, False, "supported"),
        (40, 20, False, False, "against"),
        (20, 20, False, False, "inconclusive"),
        (20, None, False, True, "supported"),
        (None, 20, True, False, "against"),
        (None, None, True, True, "inconclusive"),
        (80, None, False, True, "inconclusive"),
    ],
)
def test_80_percent_verdict_preserves_censored_seed_times(
    monkeypatch, kd_at, zero_at, kc, zc, expected
):
    from scaldp.analysis.analyses import results_threshold_crossings

    groups = []
    for arm, weight, at, censored in [
        ("kd", 0.005, kd_at, kc),
        ("zero", 0.0, zero_at, zc),
    ]:
        groups.append(
            dict(
                student="trudi",
                arm=arm,
                **{"lambda": weight},
                fraction=0.8,
                iqm_return_curve_crossing_transitions=at,
                iqm_return_curve_censored=censored,
                iqm_return_curve_censored_at=50 if censored else None,
                censored_seeds="[1]",
                seed_crossing_transitions="[20,null,40]",
                summary_window="all checkpoints",
            )
        )
    # A sensitivity fraction with the opposite result must not enter the headline.
    groups.append(
        {**groups[0], "fraction": 0.7, "iqm_return_curve_crossing_transitions": 999}
    )
    monkeypatch.setattr(
        results_threshold_crossings,
        "run",
        lambda ctx: SimpleNamespace(
            tables=[SimpleNamespace(artifact_id="group-summaries", csv_rows=groups)]
        ),
    )
    st = _table()
    st = replace(st, scope=replace(st.scope, students=("trudi",)))
    rows = results_verdicts.sample_efficiency_answers(None, st, None, read_selection())
    assert rows[0]["verdict"] == expected
    assert "fraction=0.8" in rows[0]["evidence"]
    assert "censored seeds KD=[1], scratch=[1]" in rows[0]["evidence"]
    assert groups[0]["seed_crossing_transitions"] == "[20,null,40]"


def test_only_chris_named_verdict_is_weight_sensitive():
    flags = read_selection()["weight_sensitive"]
    assert len(flags) == 1
    assert {
        k: flags[0][k] for k in ("question", "student", "evidence_condition", "metric")
    } == {
        "question": "H1b selected weights",
        "student": "trudi",
        "evidence_condition": "mixed",
        "metric": NATIVE_RETURN,
    }
    assert flags[0]["href"] == "#sec-lambda"
    assert flags[0]["conditions"] == ["mixed", "mixed-noslopes"]


def test_weight_sensitive_flag_reaches_answer_artifact(tmp_path):
    from .conftest import write_publishable_synthetic
    from .test_verdicts import context
    from scaldp.analysis.results.table import load_scoped_table

    table, digest, scope = write_publishable_synthetic(tmp_path)
    st = load_scoped_table(table, digest, scope)
    output = results_verdicts.run(context(st))
    answers = pd.DataFrame(output.tables[0].csv_rows)
    flagged = answers.loc[answers.weight_sensitive.fillna(False).astype(bool)]
    assert not flagged.empty
    assert set(flagged.question) == {"H1b selected weights"}
    assert flagged.contrast.str.startswith("trudi ").all()
    assert flagged.sweep_href.eq("#sec-lambda").all()
    assert flagged.conditions.eq("mixed").all()
    assert flagged.weight_sensitive_reason.str.contains("−6.9", regex=False).all()
    unflagged = answers.loc[~answers.index.isin(flagged.index)]
    assert not unflagged.weight_sensitive.fillna(False).any()


def test_h1a_native_contract_is_distinct_from_corrected_mixed_transfer():
    from scaldp.analysis.results.table import corrected_evals

    st = _table()
    rid = st.runs.loc[st.runs.student == "trudi", "run_id"].iloc[0]
    runs = st.runs.copy()
    runs.loc[runs.run_id == rid, ["cohort", "train_terrain"]] = ["h1a-72", "waves"]
    evals = st.evals.copy()
    evals.loc[evals.run_id == rid, "correction"] = None
    kept = corrected_evals(replace(st, runs=runs, evals=evals))
    assert not kept.loc[(kept.run_id == rid) & (kept.condition == "waves")].empty
    assert kept.loc[(kept.run_id == rid) & (kept.condition == "mixed")].empty


def test_outstanding_heading_counts_current_questions_without_lambda_waits(tmp_path):
    from .test_render_core import make_bundle, ROOT
    from scaldp.reporting.results import ClaimBook

    pending = pd.DataFrame([
        {'question': 'H1a.2', 'result': None, 'lambda_only': False},
        {'question': 'forward-vs-older scan', 'result': None, 'lambda_only': False},
        {'question': None, 'result': 'another collection', 'lambda_only': False},
    ])
    bundle = make_bundle(tmp_path, {('results_verdicts', 'pending'): pending})
    claim = ClaimBook.load(ROOT / 'configs/results/claims.yaml').evaluate(bundle, 'not-answerable')
    assert claim.passed
    assert claim.heading == '2 rows are not answerable yet; 0 wait only on λ selection'


def test_cpe_headline_rows_use_the_declared_return_weights():
    """H-R13: each declared return headline row has a CPE twin on the same runs."""
    from scaldp.analysis.results.schema import CPE

    st = _table()
    st = replace(st, runs=st.runs.loc[st.runs.inputs_ablation == "none"].copy())
    declared = read_selection()
    result = final_contrasts(st, final_seed_values(st, [NATIVE_RETURN, CPE]), declared)
    keys = ["question", "condition", "comparison", "a_run_ids", "b_run_ids"]
    nr = result.loc[result.metric == NATIVE_RETURN, keys].copy()
    cpe = result.loc[result.metric == CPE, keys].copy()
    assert len(nr) and set(cpe.question) == set(nr.question)
    # The teacher side names its metric's own trial SE; the run id is shared.
    for frame in (nr, cpe):
        frame["b_run_ids"] = frame.b_run_ids.str.split(" (", regex=False).str[0]
    pd.testing.assert_frame_equal(
        nr.sort_values(keys).reset_index(drop=True),
        cpe.sort_values(keys).reset_index(drop=True),
    )
    # A return-only seed table keeps the old return-only artifact.
    only = final_contrasts(st, final_seed_values(st, [NATIVE_RETURN]), declared)
    assert set(only.metric) == {NATIVE_RETURN}


def test_teacher_cpe_rows_use_the_hr12_uncertainty_method():
    """The student-vs-teacher CPE twin keeps the H-R12 trial SE for its own metric."""
    from scaldp.analysis.results.schema import CPE
    from scaldp.analysis.results.teacher import reference_means
    from scaldp.analysis.seed_statistics import bootstrap_iqm_minus_reference_ci, iqm

    st = _table()
    st = replace(st, runs=st.runs.loc[st.runs.inputs_ablation == "none"].copy())
    declared = read_selection()
    seeds = final_seed_values(st, [NATIVE_RETURN, CPE])
    result = final_contrasts(st, seeds, declared)
    rows = result.loc[result.question == "teacher-vs-student"]
    assert set(rows.metric) == {NATIVE_RETURN, CPE}
    assert not rows.empty
    for metric in (NATIVE_RETURN, CPE):
        chosen = selected_seeds(seeds, declared, metric)
        reference = reference_means(st, [metric]).set_index("condition")
        for r in rows.loc[rows.metric == metric].to_dict("records"):
            a = chosen.loc[
                chosen.run_id.isin(r["a_run_ids"].split(";"))
                & (chosen.condition == r["condition"])
            ].sort_values("seed")
            assert len(a) == 3
            av = a.value.tolist()
            ref = reference.loc[r["condition"]]
            expected = bootstrap_iqm_minus_reference_ci(
                av, float(ref["value"]), float(ref["trial_se"])
            )
            assert r["estimate"] == pytest.approx(iqm(av) - float(ref["value"]))
            assert (r["ci95_low"], r["ci95_high"]) == pytest.approx(expected)
            assert r["b_run_ids"].startswith("fwdscan_oracle (equal-row mean, trial SE ")


def test_h1a_exports_cpe_rows_on_the_same_seed_design():
    """H1a.1 and both H1a.2 variants export CPE twins for the 0/1/2 seed design."""
    from scaldp.analysis.results.schema import CPE

    st = _table()
    st = replace(st, runs=st.runs.loc[st.runs.inputs_ablation == "none"].copy())
    declared = read_selection()
    seeds = final_seed_values(st, [NATIVE_RETURN, CPE])
    chosen = selected_seeds(seeds, declared)
    runs = st.runs.loc[st.runs.run_id.isin(chosen.run_id)].copy()
    singleton_runs, singleton_evals = [], []
    for family in ("stairs", "waves"):
        own = runs.copy()
        original = own.run_id.tolist()
        own.run_id = family + "." + own.run_id
        own["cohort"], own["train_terrain"] = "h1a-72", family
        ev = st.evals.loc[
            st.evals.run_id.isin(original) & (st.evals.condition == family)
        ].copy()
        ev.run_id = family + "." + ev.run_id
        ev.value -= 10
        singleton_runs.append(own)
        singleton_evals.append(ev)
    augmented = replace(
        st,
        runs=pd.concat([st.runs, *singleton_runs]),
        evals=pd.concat([st.evals, *singleton_evals]),
    )
    result = final_contrasts(augmented, seeds, declared)

    h1a = result.loc[result.question == "H1a.1"]
    assert len(h1a) == 24  # two metrics × two families × two students × three arms
    assert set(h1a.metric) == {NATIVE_RETURN, CPE}
    assert h1a.estimate.tolist() == pytest.approx([10] * 24)
    assert all("synthetic." in s for s in h1a.a_run_ids)
    assert all(s.startswith(("stairs.", "waves.")) for s in h1a.b_run_ids)
    for question in ("H1a.2", "H1a.2 single-terrain"):
        rows = result.loc[result.question == question]
        assert set(rows.metric) == {NATIVE_RETURN, CPE}
        assert not rows.empty
    # Every CPE row is a key- and run-identical twin of its return row.
    keys = ["question", "condition", "comparison", "a_run_ids", "b_run_ids"]
    for question in ("H1a.1", "H1a.2", "H1a.2 single-terrain"):
        nr = result.loc[
            (result.metric == NATIVE_RETURN) & (result.question == question), keys
        ]
        cpe = result.loc[
            (result.metric == CPE) & (result.question == question), keys
        ]
        pd.testing.assert_frame_equal(
            nr.sort_values(keys).reset_index(drop=True),
            cpe.sort_values(keys).reset_index(drop=True),
        )
