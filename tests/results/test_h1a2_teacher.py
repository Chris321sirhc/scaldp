"""H-R12: H1a.2 descriptive points, rank rule, single-terrain view; teacher trial SE."""

from dataclasses import replace
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest

from scaldp.analysis.analyses import results_verdicts
from scaldp.analysis.errors import AnalysisError
from scaldp.analysis.results import h1a2
from scaldp.analysis.results.h1a2 import panel_values  # the owner path, unpatched
from scaldp.analysis.results.headlines import final_contrasts, selected_seeds
from scaldp.analysis.results.schema import (
    NATIVE_RETURN,
    DeclaredInputError,
    parse_disagreement,
    read_disagreement,
    read_yaml,
)
from scaldp.analysis.results.seed_values import final_seed_values
from scaldp.analysis.results.selection import read_selection
from scaldp.analysis.results.teacher import MEAN_ROW, reference_rows
from scaldp.analysis.seed_statistics import (
    bootstrap_iqm_ci,
    bootstrap_iqm_minus_reference_ci,
)
from .test_lambda_selection import _table
from .test_verdicts import ROOT, context

DECLARATION = ROOT / "configs/results/disagreement.yaml"
FAMILIES = ("stairs", "slopes", "rough", "waves")


def test_rho_takes_steps_of_point_two_at_four_families_and_four_values_at_three():
    assert h1a2.attainable_rho(4) == pytest.approx([round(-1 + 0.2 * k, 10) for k in range(11)])
    assert h1a2.attainable_rho(3) == pytest.approx([-1.0, -0.5, 0.5, 1.0])
    assert h1a2.spearman([1, 2, 3, 4], [10, 20, 40, 30]) == pytest.approx(0.8)
    assert h1a2.spearman([1, 2, 3, 4], [1, 1, 2, 3]) == pytest.approx(0.9486833)  # ties average
    with pytest.raises(ValueError, match="constant"):
        h1a2.spearman([1, 2, 3], [5, 5, 5])


@pytest.mark.parametrize(
    "rho,expected",
    [(1.0, "supported"), (0.8, "supported"), (0.6, "inconclusive"), (-0.6, "inconclusive"),
     (-0.8, "against"), (-1.0, "against")],
)
def test_rank_rule_reads_its_thresholds_from_config(rho, expected):
    declaration = read_disagreement(DECLARATION)
    assert (declaration.supported_at, declaration.against_at) == (0.8, -0.8)
    assert "1 in 6" in declaration.reason
    assert h1a2.rank_verdict(rho, declaration) == expected


def _evidence(question, gains, student="gaussian"):
    name = {"gaussian": "Gaussian", "trudi": "TruDi"}[student]
    return pd.DataFrame(
        [
            dict(question=question, condition=family,
                 comparison=f"{name}: teacher loss − Base (λ = 0), x", estimate=gain,
                 ci95_low=gain - 1, ci95_high=gain + 1, a_run_ids="a", b_run_ids="b")
            for family, gain in gains.items()
        ]
    )


def _panel(values):
    return dict(path="/p", panel_id="pid", panel_fingerprint="f" * 64, values=values)


@pytest.mark.parametrize("question", [h1a2.H1A2_FOUR, h1a2.H1A2_SINGLE])
def test_descriptive_points_and_rank_verdict_with_caveat_beside_it(question):
    scope = replace(_table().scope, students=("gaussian",))
    declaration = read_disagreement(DECLARATION)
    disagreement = {"stairs": 0.147, "slopes": 0.173, "rough": 0.120, "waves": 0.138}
    # Gains in disagreement order rough < waves < stairs < slopes: rho = +1.
    gains = {"rough": 0.5, "waves": 1.0, "stairs": 2.0, "slopes": 3.0}
    points = h1a2.points(_evidence(question, gains), _panel(disagreement), scope)
    assert len(points) == 4
    assert points.set_index("family").disagreement.to_dict() == disagreement
    (row,) = [r for r in h1a2.answers(points, declaration, _panel(disagreement), scope)
              if r["question"] == question]
    assert row["verdict"] == "supported"
    assert row["conditions"] == "rough/waves/stairs/slopes"
    assert "rho = +1.00 over 4 families" in row["direction"]
    for text in ("n = 4", "-1.0, -0.8, -0.6", "no inferential test", "4 of 24 orderings", "H-E186"):
        assert text in row["caveat"]
    # Swap the two most disagreeing families' gains: rho drops to 0.8, still supported;
    # reversing the order gives against.
    reversed_gains = dict(zip(gains, reversed(list(gains.values()))))
    points = h1a2.points(_evidence(question, reversed_gains), _panel(disagreement), scope)
    (row,) = [r for r in h1a2.answers(points, declaration, _panel(disagreement), scope)
              if r["question"] == question]
    assert row["verdict"] == "against"


def test_caveat_follows_the_families_in_scope():
    """No-slopes scope: three families, chance line for n = 3, no slopes-teacher caveat."""
    scope = replace(_table().scope, students=("gaussian",))
    declaration = read_disagreement(DECLARATION)
    disagreement = {"stairs": 0.147, "rough": 0.120, "waves": 0.138}
    gains = {"rough": 0.5, "waves": 1.0, "stairs": 2.0}
    points = h1a2.points(_evidence(h1a2.H1A2_FOUR, gains), _panel(disagreement), scope)
    (row,) = [r for r in h1a2.answers(points, declaration, _panel(disagreement), scope)
              if r["question"] == h1a2.H1A2_FOUR]
    assert "n = 3" in row["caveat"] and "1 of 6 orderings" in row["caveat"]
    assert "4 of 24" not in row["caveat"] and "H-E186" not in row["caveat"]


def test_missing_family_gives_no_subset_rank():
    scope = replace(_table().scope, students=("gaussian",))
    declaration = read_disagreement(DECLARATION)
    evidence = _evidence(h1a2.H1A2_SINGLE, {"stairs": 1.0, "rough": 2.0, "waves": 3.0, "slopes": 0})
    evidence.loc[evidence.condition == "slopes", ["estimate", "ci95_low", "ci95_high"]] = None
    panel = _panel(dict(zip(FAMILIES, (0.1, 0.2, 0.3, 0.4))))
    rows = h1a2.answers(h1a2.points(evidence, panel, scope), declaration, panel, scope)
    (row,) = [r for r in rows if r["question"] == h1a2.H1A2_SINGLE]
    assert row["verdict"].startswith("not answerable") and "slopes" in row["verdict"]


def test_single_terrain_gain_uses_runs_trained_on_that_family_alone():
    st = _table()
    st = replace(st, runs=st.runs.loc[st.runs.inputs_ablation == "none"].copy())
    declared = read_selection()
    seeds = final_seed_values(st, [NATIVE_RETURN])
    chosen = selected_seeds(seeds, declared)
    runs = st.runs.loc[st.runs.run_id.isin(chosen.run_id)].copy()
    extra_runs, extra_evals = [], []
    for family in ("stairs", "waves"):
        own = runs.copy()
        original = own.run_id.tolist()
        own.run_id = family + "." + own.run_id
        own["cohort"], own["train_terrain"] = "h1a-72", family
        ev = st.evals.loc[st.evals.run_id.isin(original) & (st.evals.condition == family)].copy()
        ev.run_id = family + "." + ev.run_id
        # The specialist's teacher-loss arm gains 3 over its own Base.
        ev.loc[ev.run_id.str.contains("-kd-", regex=False), "value"] += 3
        extra_runs.append(own)
        extra_evals.append(ev)
    augmented = replace(st, runs=pd.concat([st.runs, *extra_runs]),
                        evals=pd.concat([st.evals, *extra_evals]))
    result = final_contrasts(augmented, seeds, declared)
    four = result.loc[result.question == h1a2.H1A2_FOUR].set_index(["condition", "comparison"])
    single = result.loc[result.question == h1a2.H1A2_SINGLE]
    assert len(single) == 4  # two families × two students
    assert single.a_run_ids.str.startswith(("stairs.", "waves.")).all()
    assert single.b_run_ids.str.startswith(("stairs.", "waves.")).all()
    assert single.comparison.str.endswith("single-terrain training").all()
    for r in single.itertuples():
        base = four.loc[(r.condition, r.comparison.replace("single-terrain", "four-terrain"))]
        assert r.estimate == pytest.approx(base.estimate + 3)


def test_verdict_artifacts_carry_points_and_budget_caveat(tmp_path):
    from .conftest import write_publishable_synthetic
    from scaldp.analysis.results.table import load_scoped_table

    table, digest, scope = write_publishable_synthetic(tmp_path)
    output = results_verdicts.run(context(load_scoped_table(table, digest, scope)))
    tables = {t.artifact_id: pd.DataFrame(t.csv_rows) for t in output.tables}
    points = tables["h1a2-points"]
    # The synthetic scope has two families (stairs, waves) and no H1a cohort.
    assert set(points.family) == {"stairs", "waves"}
    assert set(points.question) == {h1a2.H1A2_FOUR}
    answers = tables["hypothesis-answers"]
    h1a2_rows = answers.loc[answers.question.str.startswith("H1a.2")]
    assert len(h1a2_rows) == 4  # two views × two students
    assert h1a2_rows.verdict.str.startswith("not answerable").all()
    h1a1 = answers.loc[answers.question == "H1a.1"]
    assert not h1a1.empty
    assert h1a1.caveat.str.contains("Equal total budget, not equal per-family budget").all()
    others = answers.loc[~answers.question.str.startswith("H1a")]
    assert others.caveat.eq("").all()
    roles = {i["role"] for i in output.tables[0].payload["provenance"]["inputs"]}
    assert {"declared-disagreement", "disagreement-panel-manifest"} <= roles


def _write_panel(root, families=FAMILIES):
    """A one-state-per-family v2 panel; experts act 0, 1, 2, 3 on every joint."""
    from scaldp.eval.results import sha256_facts

    n = len(families)
    actions = np.zeros((n, 4, 12), dtype=np.float32)
    for expert in range(4):
        actions[:, expert, :] = expert
    chunk = root / "part-000.npz"
    np.savez_compressed(
        chunk, observations=np.zeros((n, 234), dtype=np.float32), expert_actions=actions,
        state_id=np.arange(n, dtype=np.int64), episode_id=np.zeros(n, dtype=np.int64),
        episode_step=np.arange(n, dtype=np.int64), env_id=np.zeros(n, dtype=np.int64),
        family_index=np.arange(n, dtype=np.int64), row=np.zeros(n, dtype=np.int64),
        column=np.zeros(n, dtype=np.int64), valid=np.ones(n, dtype=np.bool_),
    )
    manifest = {
        "schema": "expert-disagreement/v2", "metric_version": "pairwise-box-rms/v1",
        "panel_id": "panel-a", "panel_kind": "headline", "suite_hash": "suite-hash",
        "sources": {"teacher": "s"}, "condition": {"fingerprint": "c"}, "suite": {"id": "s"},
        "controller": {"checkpoint": "t"}, "families": list(families),
        "action_center": [0.0] * 12, "action_half_range": [4.0] * 12, "projection_delta": 0.05,
        "joint_order": [f"joint-{i}" for i in range(12)],
        "chunks": [{"path": chunk.name, "sha256": hashlib.sha256(chunk.read_bytes()).hexdigest(),
                    "states": n}],
        "state": "complete", "summary": [],
    }
    manifest["source_fingerprint"] = sha256_facts(manifest["sources"])
    manifest["condition_fingerprint"] = sha256_facts(manifest["condition"])
    facts = {k: v for k, v in manifest.items() if k != "summary"}
    manifest["panel_fingerprint"] = hashlib.sha256(
        json.dumps(facts, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest["panel_fingerprint"]


def _declaration(path, fingerprint):
    data = read_yaml(DECLARATION)
    data["panel"].update(path=str(path), panel_id="panel-a", panel_fingerprint=fingerprint)
    return parse_disagreement(data)


def test_panel_is_read_through_the_owner_reader_and_refused_on_fingerprint_mismatch(tmp_path):
    fingerprint = _write_panel(tmp_path)
    values = panel_values(_declaration(tmp_path.name, fingerprint), tmp_path.parent)
    expected = (0.25 + 0.5 + 0.75 + 0.25 + 0.5 + 0.25) / 6
    assert values["values"] == pytest.approx({f: expected for f in FAMILIES})
    assert values["panel_fingerprint"] == fingerprint
    with pytest.raises(AnalysisError, match="panel_fingerprint does not match"):
        panel_values(_declaration(tmp_path, "0" * 64), tmp_path)


def test_declaration_is_strict():
    data = read_yaml(DECLARATION)
    assert parse_disagreement(data).panel_fingerprint.startswith("d5988395")
    for broken in (
        {**data, "extra": 1},
        {**data, "rank_rule": {**data["rank_rule"], "supported_at": -0.9}},
        {**data, "panel": {**data["panel"], "panel_fingerprint": "d5988395"}},
        {**data, "rank_rule": {**data["rank_rule"], "statistic": "kendall"}},
    ):
        with pytest.raises(DeclaredInputError):
            parse_disagreement(broken)


def test_reference_se_zero_reproduces_the_fixed_teacher_interval_and_noise_widens_it():
    values = [40.0, 42.0, 47.0]
    low, high = bootstrap_iqm_ci(values)
    fixed = bootstrap_iqm_minus_reference_ci(values, 41.0, 0.0)
    assert fixed == pytest.approx((low - 41.0, high - 41.0))
    noisy = bootstrap_iqm_minus_reference_ci(values, 41.0, 2.0)
    assert noisy[0] < fixed[0] and noisy[1] > fixed[1]
    with pytest.raises(ValueError):
        bootstrap_iqm_minus_reference_ci(values, 41.0, -1.0)


def test_teacher_mean_carries_propagated_trial_se_into_the_contrast():
    st = _table()
    st = replace(st, runs=st.runs.loc[st.runs.inputs_ablation == "none"].copy())
    frame = reference_rows(st, [NATIVE_RETURN])
    rows = frame.loc[frame.terrain_row != MEAN_ROW]
    # Synthetic rows: population_sd 1.0 over 200 trials.
    assert rows.trial_se.tolist() == pytest.approx([1 / math.sqrt(199)] * len(rows))
    mean = frame.loc[frame.terrain_row == MEAN_ROW]
    rows_per_condition = len(st.scope.rows)
    assert mean.trial_se.tolist() == pytest.approx(
        [math.sqrt(rows_per_condition / 199) / rows_per_condition] * len(mean))
    seeds = final_seed_values(st, [NATIVE_RETURN])
    teacher = final_contrasts(st, seeds, read_selection())
    teacher = teacher.loc[teacher.question == "teacher-vs-student"]
    assert teacher.b_run_ids.str.contains("trial SE").all()
    assert teacher.b_run_ids.str.contains("normal parametric resample").all()
    assert not teacher.empty
    for r in teacher.itertuples():
        assert r.ci95_low < r.estimate < r.ci95_high


@pytest.mark.parametrize("gains,strict,rank", [
    ([1,2,3,4], "supported", "supported"),
    ([1,2,4,3], "inconclusive", "supported"),
    ([4,3,1,2], "inconclusive", "against"),
    ([4,3,2,1], "against", "against"),
    ([1,1,2,3], "inconclusive", "supported"),
])
def test_g2_saves_both_rules_and_headlines_strict(gains, strict, rank):
    scope = replace(_table().scope, students=("gaussian",))
    declaration = read_disagreement(DECLARATION)
    panel = _panel(dict(zip(FAMILIES, [1,2,3,4])))
    points = h1a2.points(_evidence(h1a2.H1A2_FOUR, dict(zip(FAMILIES, gains))), panel, scope)
    answer = next(r for r in h1a2.answers(points, declaration, panel, scope) if r["question"] == h1a2.H1A2_FOUR)
    assert answer["verdict"] == answer["strict_verdict"] == strict
    assert answer["spearman_verdict"] == rank
    assert answer["rho"] == pytest.approx(h1a2.spearman([1,2,3,4], gains))
