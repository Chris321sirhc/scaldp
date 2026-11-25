"""A3 seed inference, scope isolation and exact collection regressions."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses.results_contrasts import run
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.results import synthetic
from scaldp.analysis.results.regression import assert_matches_csv, regression_paths
from scaldp.analysis.results.schema import CPE, RUN_TABLE_KEY, parse_scope
from scaldp.analysis.results.scope import apply_scope
from scaldp.analysis.results.seed_values import final_seed_values
from scaldp.analysis.results.stats import (
    SIDE_COLUMNS,
    contrast,
    contrast_table,
    exact_permutation_p,
    holm,
    load_contrasts,
)
from scaldp.analysis.results.table import (
    ScopedTable,
    corrected_evals,
    load_scoped_table,
)

ROOT = Path(__file__).resolve().parents[2]
DECLARATION = ROOT / "configs/results/contrasts.yaml"


def _context(st, **parameters):
    return SimpleNamespace(
        parameters={"contrasts_file": str(DECLARATION), **parameters},
        prepared={RUN_TABLE_KEY: st},
        req_hash="r",
        generator={},
        helper_hashes={},
        options=None,
    )


@pytest.fixture
def table(tmp_path):
    scope = parse_scope(
        {**synthetic.synthetic_scope_data(), "inputs_ablations": ["none"]}, "0" * 64
    )
    frames = apply_scope(synthetic.synthetic_frames(), scope)
    evals = frames["evals"].copy()
    # Identities carry runtime provenance; measurements still come from the table.
    path = tmp_path / "identity.json"
    path.write_text(json.dumps({"runtime": {"parent_commit": "a" * 40}}))
    evals["summary_path"] = str(tmp_path / "summary.json")
    return ScopedTable(**{**frames, "evals": evals}, scope=scope, table_sha256="f" * 64)


def test_holm_hand_computed_and_input_order():
    assert holm([0.03, 0.01, 0.04]) == [0.06, 0.03, 0.06]
    assert holm([0.5, 0.5, 0]) == [1.0, 1.0, 0.0]
    assert holm([]) == []
    for value in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            holm([value])


def test_exact_permutation_hand_computed():
    assert exact_permutation_p([0, 0, 0], [1, 1, 1]) == 0.1
    assert exact_permutation_p([0, 0], [1, 1]) == 2 / 6
    assert exact_permutation_p([1, 1], [1, 1]) == 1
    assert exact_permutation_p([0, 1], [2, 3]) == 2 / 6
    assert exact_permutation_p([3, 1, 2], [4, 6, 5]) == exact_permutation_p(
        [1, 2, 3], [4, 5, 6]
    )


def test_no_paired_seed_resampling():
    values = contrast([1, 2, 3], [1, 2, 3])
    assert values["estimate"] == 0
    assert values["ci95_low"] < 0 < values["ci95_high"]
    assert values["bootstrap_interval"] == "includes zero"
    assert contrast([1], [0])["ci95_low"] is None
    with pytest.raises(ValueError):
        contrast([float("inf")], [0])


def test_seed_row_order_does_not_change_contrast(table):
    seeds = final_seed_values(table)
    for family in load_contrasts(DECLARATION):
        original = contrast_table(seeds, family, table.scope)
        shuffled = contrast_table(
            seeds.sample(frac=1, random_state=7), family, table.scope
        )
        pd.testing.assert_frame_equal(original, shuffled, check_exact=True)


def test_cpe_all_pairs_has_its_own_holm_family(table, monkeypatch):
    """Return all-pairs rows ignore CPE values; CPE rows are Holm-corrected among CPE only."""
    import scaldp.analysis.analyses.results_contrasts as module

    def pairs(out):
        tables = {t.artifact_id: t for t in out.tables}
        return tables["all-pairs"].csv_rows, tables["all-pairs-cpe"].csv_rows

    base_return, base_cpe = pairs(run(_context(table)))
    original = module.final_seed_values

    def scrambled(st):
        seeds = original(st)
        cpe = seeds.metric == CPE
        # Seed-dependent shift: changes CPE permutation p values, never return values.
        seeds.loc[cpe, "value"] = seeds.loc[cpe, "value"] * 3 + seeds.loc[cpe, "seed"] * 100
        return seeds

    monkeypatch.setattr(module, "final_seed_values", scrambled)
    new_return, new_cpe = pairs(run(_context(table)))
    assert json.dumps(new_return) == json.dumps(base_return)
    assert new_cpe != base_cpe
    for rows in (base_cpe, new_cpe):
        assert [r["holm_p_all_pairs"] for r in rows] == holm(
            [r["exact_permutation_p"] for r in rows]
        )
        assert all(r["source"].endswith(f";metric={CPE}") for r in rows)
        assert [(r["hypothesis"], r["condition"], r["comparison"]) for r in rows] == [
            (r["hypothesis"], r["condition"], r["comparison"]) for r in base_return
        ]
    assert all(r["source"].endswith(";metric=task_return_v1") for r in base_return)


def test_cpe_interaction_reads_cpe_seeds_and_leaves_return_rows_unchanged(table, monkeypatch):
    """The CPE interaction is the return interaction's computation on CPE seed values only."""
    import scaldp.analysis.analyses.results_contrasts as module
    from scaldp.analysis.analyses.thesis_results import bootstrap_difference

    def interactions(out):
        tables = {t.artifact_id: t for t in out.tables}
        return (tables["fixed-weight-interactions"].csv_rows,
                tables["fixed-weight-interactions-cpe"].csv_rows)

    base_return, base_cpe = interactions(run(_context(table)))
    original = module.final_seed_values

    def scrambled(st):
        seeds = original(st)
        cpe = seeds.metric == CPE
        seeds.loc[cpe, "value"] = seeds.loc[cpe, "value"] * 3 + seeds.loc[cpe, "seed"] * 100
        return seeds

    monkeypatch.setattr(module, "final_seed_values", scrambled)
    new_return, new_cpe = interactions(run(_context(table)))
    assert json.dumps(new_return) == json.dumps(base_return)
    assert new_cpe != base_cpe
    keys = lambda rows: [(r["condition"], r["trudi_weight"], r["gaussian_weight"], r["contrast"]) for r in rows]
    assert keys(base_cpe) == keys(base_return)
    for row in new_cpe:
        assert row["source"].endswith(f";metric={CPE}")
        vectors = json.loads(row["seed_vectors"])
        estimate, ci = bootstrap_difference(list(zip([1, -1, -1, 1], vectors)))
        assert (row["estimate"], row["ci95_low"], row["ci95_high"]) == (estimate, ci[0], ci[1])
    assert all(r["source"].endswith(";metric=task_return_v1") for r in base_return)


def test_refusals_duplicates_and_ambiguous_strata(table):
    seeds = final_seed_values(table)
    family = load_contrasts(DECLARATION)[0]
    refused = seeds.copy()
    refused.loc[refused.index[0], "status"] = "refused"
    with pytest.raises(ValueError, match="refused contrast seed"):
        contrast_table(refused, family, table.scope, metric=refused.iloc[0].metric)
    with pytest.raises(ValueError, match="duplicate contrast seed"):
        contrast_table(pd.concat([seeds, seeds]), family, table.scope)
    blind = seeds.iloc[[0]].assign(inputs_ablation="blind")
    with pytest.raises(ValueError, match="multiple inputs_ablation"):
        contrast_table(
            pd.concat([seeds, blind]), family, table.scope, metric=blind.iloc[0].metric
        )


def test_artifacts_scope_provenance_and_figures(table, tmp_path):
    out = run(_context(table))
    tables = {t.artifact_id: t for t in out.tables}
    assert {k: len(v.csv_rows) for k, v in tables.items()} == {
        "contrasts": 48,
        "all-pairs": 135,
        "all-pairs-cpe": 135,
        "fixed-weight-interactions": 12,
        "fixed-weight-interactions-cpe": 12,
        "difficulty-differences": 96,
        "quality-differences": 96,
    }
    for artifact in tables.values():
        assert all(list(r)[-1] == "scope_id" for r in artifact.csv_rows)
        assert (
            artifact.payload["provenance"]["inputs"][0]["sha256"] == table.table_sha256
        )
    for figure in out.figures:
        path = tmp_path / f"{figure.artifact_id}.{figure.ext}"
        figure.render(path)
        assert path.stat().st_size > 100
    # Change the headline and condition/row subset, and ensure no hidden full-scope constants survive.
    scope = replace(
        table.scope,
        conditions=("stairs",),
        rows=(0,),
        headline_condition="stairs",
        required_corrections={},
    )
    runs = table.runs.copy()
    frames = apply_scope(
        {"runs": runs, "evals": corrected_evals(table), "histories": table.histories},
        scope,
    )
    # The evaluator's declaration must reflect this new one-row test protocol.
    frames["evals"]["declared_rows"] = frames["evals"]["declared_rows"].map(
        lambda _: [0]
    )
    frames["evals"]["declared_row_weights"] = frames["evals"][
        "declared_row_weights"
    ].map(lambda _: [1.0])
    scoped_out = run(
        _context(ScopedTable(**frames, scope=scope, table_sha256="f" * 64))
    )
    assert all(
        r["condition"] == "stairs" for t in scoped_out.tables for r in t.csv_rows
    )
    difficulty = next(
        t for t in scoped_out.tables if t.artifact_id == "difficulty-differences"
    )
    assert {r["terrain_row"] for r in difficulty.csv_rows} == {0}


@pytest.fixture(scope="module")
def real_results():
    paths = regression_paths()
    if paths is None:
        pytest.skip("needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE")
    path, baseline = paths
    st = load_scoped_table(
        path, sha256_file(path)[0], ROOT / "configs/results/scopes/full.yaml"
    )
    output = run(_context(st))
    return baseline / "2026-10-27-results-collection", {
        t.artifact_id: t for t in output.tables
    }


@pytest.mark.results_regression
@pytest.mark.parametrize(
    "artifact,target,keys,ignore,count",
    [
        ("contrasts", "contrasts", ["hypothesis", "condition", "comparison"], [], 165),
        (
            "contrasts",
            "pairwise-comparisons",
            ["hypothesis", "condition", "comparison"],
            [],
            165,
        ),
        (
            "all-pairs",
            "all-pairs-native-return",
            ["condition", "comparison"],
            ["source"],
            455,
        ),
        (
            "fixed-weight-interactions",
            "fixed-weight-interactions",
            ["condition", "trudi_weight", "gaussian_weight"],
            ["source"],
            45,
        ),
        (
            "difficulty-differences",
            "difficulty-differences",
            ["hypothesis", "condition", "comparison", "terrain_row"],
            ["source"],
            660,
        ),
        (
            "quality-differences",
            "quality-differences",
            ["hypothesis", "condition", "comparison", "metric"],
            ["source"],
            2310,
        ),
    ],
)
def test_exact_collection(real_results, artifact, target, keys, ignore, count):
    baseline, tables = real_results
    # H-R13 side/run-id columns have no 10-27 counterpart; every legacy column stays exact.
    actual = pd.DataFrame(tables[artifact].csv_rows).drop(columns=list(SIDE_COLUMNS), errors="ignore")
    if target == "pairwise-comparisons":
        actual["holm_sensitivity_flag"] = actual.holm_p_all_report_contrasts.map(
            lambda p: "passes 0.05" if p < 0.05 else "does not pass 0.05"
        )
        actual["source"] = actual.apply(
            lambda r: f"pipeline/hypothesis/contrasts.csv:{r.hypothesis};{r.condition};{r.comparison}",
            axis=1,
        )
    # Empty legacy note fields read as NaN in pandas.
    actual = actual.replace({"": float("nan")})
    assert assert_matches_csv(
        actual, baseline / f"{target}.csv", keys=keys, ignore=ignore
    ) == {"rows": count, "exact_match": True}


def test_contrast_exports_carry_sides_and_seed_run_ids(table):
    """H-R13: the tiered page reads sides and run ids, never parses `comparison`."""
    out = run(_context(table))
    tables = {t.artifact_id: pd.DataFrame(t.csv_rows) for t in out.tables}
    seeds = final_seed_values(table)
    for artifact in ("contrasts", "quality-differences"):
        frame = tables[artifact]
        assert list(frame.columns)[-1] == "scope_id"
        for row in frame.to_dict("records"):
            for side, label in zip("ab", row["comparison"].split(" minus ")):
                student, arm, weight = label.split("/")
                assert (row[f"{side}_student"], row[f"{side}_arm"]) == (student, arm)
                assert row[f"{side}_lambda"] == float(weight)
                own = seeds.loc[
                    (seeds.student == student)
                    & (seeds.arm == arm)
                    & (seeds["lambda"] == float(weight))
                    & (seeds.condition == row["condition"])
                    & (seeds.metric == row.get("metric", "task_return_v1"))
                ].sort_values("seed")
                assert row[f"{side}_run_ids"] == ";".join(own.run_id)
