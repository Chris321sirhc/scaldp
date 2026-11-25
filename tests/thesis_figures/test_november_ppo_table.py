"""T9 prints the tiered November PPO verdicts and refuses rows that break the interval rule."""
import csv
import hashlib
import json

import pytest

from scaldp.reporting.thesis import november_ppo_table as nt
from scaldp.reporting.thesis import published_figures as pf
from scaldp.reporting.thesis.blind_exports import TieredResults


def _write(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    path = root / nt.SOURCE
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(schema_version="results-combined-manifest/v1",
                    outputs=[dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())])
    (root / "combined-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _rows():
    rows = []
    for student in pf.STUDENTS:
        for scope in nt.SCOPES:
            for metric in nt.METRIC_LABEL:
                for comparator in nt.COMPARATORS:
                    low = -2.0 if student == "trudi" else 0.5
                    rows.append(dict(
                        cell_id=f"cell-{student}-{scope}-{metric}", student=student, scope=scope,
                        metric=metric, comparator=comparator, student_n="3", ppo_n="3",
                        base_verdict="supported", ppo_verdict="inconclusive" if low < 0 else "supported",
                        estimate=low + 1, ci95_low=low, ci95_high=low + 2.5,
                        exact_permutation_p="0.1", holm_p="0.4", holm_family_size="4",
                        student_summary_paths='["/home/x/summary.json"]', ppo_proof="/home/x/proof"))
    return rows


def test_table_keeps_every_row_and_drops_only_saved_paths(tmp_path):
    root = _write(tmp_path / "tiered", _rows())
    files = nt.render("T9", TieredResults(root), tmp_path / "T9")
    assert all(f.is_file() for f in files)
    exported = list(csv.DictReader((tmp_path / "T9/T9-data.csv").open()))
    assert len(exported) == 16
    assert not set(nt.OMITTED) & set(exported[0])
    tex = (tmp_path / "T9/T9.tex").read_text()
    assert tex.count("PPO 983M &") == 8 and "Holm $p$" in tex


@pytest.mark.parametrize("defect", ["missing", "word", "seeds"])
def test_rows_breaking_the_contract_are_refused(tmp_path, defect):
    rows = _rows()
    if defect == "missing":
        rows.pop()
    elif defect == "word":
        rows[0]["ppo_verdict"] = "against"
    else:
        rows[0]["ppo_n"] = "5"
    root = _write(tmp_path / "tiered", rows)
    with pytest.raises(pf.CheckFailed):
        nt.checked_rows(TieredResults(root))
