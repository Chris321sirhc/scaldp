import json
import os
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses.results_inventory import COLLECTION, _input_proof, _source_line, run
from scaldp.analysis.errors import RequestError
from scaldp.analysis.results.regression import assert_matches_csv, regression_paths
from scaldp.analysis.results.table import load_scoped_table

from .conftest import collection_table


KEYS = {
    "run-inventory": ["run_id"],
    "historical-critical-results": ["card", "field"],
    "historical-milestones": ["source"],
    "historical-owner-values": ["source", "key"],
    "historical-result-tables": ["source"],
    "historical-run-register": ["source"],
    "selected-experts": ["family"],
    "other-results": ["result"],
    "catalogue-map": ["id"],
}


def test_owner_source_reads_current_text(tmp_path: Path) -> None:
    owner_root = tmp_path / "scaldp" / "docs"
    owner_root.mkdir(parents=True)
    source = owner_root / "continuous" / "critical-run-register.md"
    source.parent.mkdir()
    source.write_text("# heading\n- **Result:** value from owner\n", encoding="utf-8")

    path, line = _source_line(
        "scaldp/docs/continuous/critical-run-register.md:2", owner_root
    )

    assert path == source.as_posix()
    assert line == "- **Result:** value from owner"


def test_moved_owner_source_names_missing_path(tmp_path: Path) -> None:
    owner_root = tmp_path / "scaldp" / "docs"
    owner_root.mkdir(parents=True)

    with pytest.raises(RequestError, match="owner source moved or missing") as exc:
        _source_line("scaldp/docs/continuous/moved-register.md:2", owner_root)

    assert "moved-register.md" in str(exc.value)


def test_run_table_refusals_and_uncorrected_cells_determine_admission() -> None:
    evals = pd.DataFrame(
        [
            {
                "run_id": "run-a", "transitions": 100, "condition": "mixed", "terrain_row": 0,
                "checkpoint_sha256": "checkpoint", "summary_sha256": "summary", "source": "rescore",
                "correction": "waves_surface_lift_v1", "condition_fingerprint": "table-cell-fingerprint",
            }
        ]
    )
    evals.attrs = {
        "refusals": [
            {"run_id": "run-a", "source": "grid", "transitions": 100, "reason": "base receipt refused"},
            {"run_id": "run-a", "source": "grid/rescore", "transitions": 200, "reason": "rescore refused"},
        ],
        "uncorrected_dropped": [
            {"run_id": "run-a", "transitions": 300, "condition": "mixed", "terrain_row": 3}
        ],
    }
    scoped_table = SimpleNamespace(
        runs=pd.DataFrame([{"run_id": "run-a"}]),
        scope=SimpleNamespace(scope_id="full"),
    )

    rows = _input_proof(scoped_table, evals)
    status = {(row["source"], row["transitions"]): row["admission"] for row in rows}

    assert status[("rescore", 100)] == "admitted"
    assert status[("grid", 100)] == "superseded"
    assert status[("grid/rescore", 200)] == "refused"
    assert status[(None, 300)] == "uncorrected_dropped"
    assert next(row for row in rows if row["source"] == "rescore")["condition_fingerprint"] == "table-cell-fingerprint"


@pytest.mark.results_regression
def test_inventory_regression_and_reader_proofs() -> None:
    paths = regression_paths()
    if paths is None:
        pytest.skip("needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE")
    table_path, baseline_root = paths
    scope_path = Path("configs/results/scopes/full.yaml")
    table = load_scoped_table(table_path, sha256(table_path.read_bytes()).hexdigest(), scope_path)
    table = collection_table(table)
    context = SimpleNamespace(
        prepared={"__run_table__": table},
        parameters={"owner_root": "docs"},
        req_hash="test",
        options=None,
        generator={},
        helper_hashes={},
    )
    output = run(context)
    collection = baseline_root / COLLECTION
    artifacts = {artifact.artifact_id: artifact.csv_rows for artifact in output.tables}
    for artifact_id, keys in KEYS.items():
        actual = pd.DataFrame(artifacts[artifact_id])
        assert_matches_csv(actual, collection / f"{artifact_id}.csv", keys=keys)

    proof = pd.DataFrame(artifacts["input-proof"])
    final_runs = table.runs.loc[table.runs["cohort"] == "final-42"].set_index("run_id")
    final = proof.loc[
        proof.apply(lambda row: row["run_id"] in final_runs.index
                    and row["transitions"] == final_runs.loc[row["run_id"], "transitions"], axis=1)
    ]
    attempts = json.loads((collection / "reader-proof.json").read_text(encoding="utf-8"))["attempts"]
    expected = {(row["run_id"], row["condition"], row["row"]): row for row in attempts}
    final_cells = final.loc[final["condition"].notna() & final["terrain_row"].notna()]
    actual = {(row.run_id, row.condition, row.terrain_row): row for row in final_cells.itertuples()}
    assert set(actual) == set(expected)
    for key, row in actual.items():
        assert row.condition_fingerprint == expected[key]["condition_fingerprint"]
    assert not (final["admission"] == "refused").any()

    for student, filename, count in (
        ("gaussian", "curve-reader-proof.json", 840),
        ("trudi", "trudi-curve-reader-proof.json", 836),
    ):
        run_ids = set(table.runs.loc[table.runs["student"] == student, "run_id"])
        rows = proof.loc[
            proof["run_id"].isin(run_ids)
            & (proof["condition"] == table.scope.headline_condition)
            & (proof["admission"] == "admitted")
        ]
        expected_proof = json.loads((collection / filename).read_text(encoding="utf-8"))
        assert len(rows) == count
        expected_checkpoints = {}
        for item in expected_proof:
            path = item["directory"]
            parts = path.split("/")
            run_id = next(part for part in parts if part in run_ids)
            expected_checkpoints.setdefault(run_id, set()).add(item["checkpoint"]["sha256"])
        for run_id in run_ids:
            observed = set(rows.loc[rows["run_id"] == run_id, "checkpoint_sha256"])
            assert observed == expected_checkpoints.get(run_id, set())


def _owner_fixture(tmp_path: Path, line: str) -> Path:
    from textwrap import dedent

    root = tmp_path / "scaldp"
    (root / "docs" / "reports").mkdir(parents=True)
    (root / "docs" / "reports" / "parity.html").write_text(f"<table>\n{line}\n</table>\n", encoding="utf-8")
    (root / "configs" / "results").mkdir(parents=True)
    config = root / "configs" / "results" / "owner-results.yaml"
    config.write_text(dedent("""\
        schema_version: results-owner-results/v1
        rows:
          - {id: dmc-walkerrun, group: DMC parity, thesis: Ch6, result: WalkerRun, ours: '795.5',
             reference: '806.9', gap: 1.4%, status: PASS, reading: r, scope: s,
             source: scaldp/docs/reports/parity.html:2, check: [WalkerRun, '795.5', '806.9']}
        """), encoding="utf-8")
    return root


def test_owner_results_reads_declared_rows_against_their_lines(tmp_path: Path) -> None:
    from scaldp.analysis.analyses.results_inventory import owner_results

    root = _owner_fixture(tmp_path, '<tr><td><span>WalkerRun</span></td><td>795.5<br>(1, 2)</td><td>806.9</td></tr>')
    rows = owner_results(root / "docs", Path("configs/results/owner-results.yaml"))
    assert [r["id"] for r in rows] == ["dmc-walkerrun"]
    assert rows[0]["source"] == "scaldp/docs/reports/parity.html:2"


def test_owner_results_refuses_an_owner_line_that_lost_its_value(tmp_path: Path) -> None:
    from scaldp.analysis.analyses.results_inventory import owner_results

    root = _owner_fixture(tmp_path, "<tr><td>WalkerRun</td><td>790.0</td><td>806.9</td></tr>")
    with pytest.raises(RequestError, match=r"no longer carries \['795.5'\]"):
        owner_results(root / "docs", Path("configs/results/owner-results.yaml"))


def test_declared_owner_results_match_the_repository_reports() -> None:
    from scaldp.analysis.analyses.results_inventory import owner_results

    repo = Path(__file__).resolve().parents[2]
    rows = owner_results((repo / "docs").resolve())
    assert {r["group"] for r in rows} == {"DMC parity", "Ant-Flat"}
    assert sum(r["group"] == "DMC parity" for r in rows) == 7
