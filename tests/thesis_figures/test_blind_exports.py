"""Pinned tiered CSV is the only input to the descriptive thesis exports."""
import csv

import pytest

from scaldp.reporting.thesis import blind_exports as be
from scaldp.reporting.thesis import published_figures as pf


def _published(tmp_path):
    from tests.thesis_figures.fixtures import write_tiered_results_scope

    return write_tiered_results_scope(tmp_path / "tiered")


def test_figure_and_table_keep_every_value_in_csv_twins(tmp_path):
    root = _published(tmp_path)
    source = list(csv.DictReader((root / "depth-blind-pairs.csv").open()))
    for rid in ("F26", "T7"):
        out = tmp_path / rid
        files = be.render(rid, be.TieredResults(root), out)
        assert all(f.is_file() for f in files)
        exported = list(csv.DictReader((out / f"{rid}-data.csv").open()))
        assert exported == source
        assert "One seed per twin" in (out / f"{rid}-caption.txt").read_text()
    tex = (tmp_path / "T7/T7.tex").read_text()
    assert tex.count("1.2 & 0.07") == 126
    assert all(label in tex for label in ("Teacher loss", "Teacher reward", "Base"))
    assert r"\resizebox" not in tex and "seed &" not in tex


def test_changed_owner_csv_is_refused(tmp_path):
    root = _published(tmp_path)
    with (root / "depth-blind-pairs.csv").open("a") as stream:
        stream.write("changed\n")
    with pytest.raises(pf.PublishedInputError, match="differs"):
        be.checked_rows(be.TieredResults(root))


@pytest.mark.parametrize("defect", ["missing", "duplicate", "subtraction"])
def test_incomplete_or_changed_pairs_are_refused(tmp_path, defect):
    root = _published(tmp_path)
    results = be.TieredResults(root)
    rows = results.rows("depth-blind-pairs.csv")
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows.append(rows[0])
    else:
        rows[0]["estimate"] = "100"
    with pytest.raises(pf.CheckFailed):
        be.checked_rows(results)


def test_pipeline_registers_main_text_exports_and_reads_tiered_manifest(tmp_path):
    from scaldp.reporting.thesis.render_all import Inputs, render
    root = _published(tmp_path)
    index, code = render(Inputs(campaigns=[], out=tmp_path / "thesis", results=root,
                                only=frozenset(("F26", "T7"))))
    assert code == 0
    assert {e["register_id"] for e in index["figures"]} == {"F26", "T7"}
    assert all(e["state"] == "rendered" and e["venue"] == "main" and not e["synthetic"]
               for e in index["figures"])
    assert (tmp_path / "thesis/by-id/T7.csv").is_file()
