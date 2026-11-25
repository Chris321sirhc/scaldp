"""T9: H1 teacher-loss students against generalist depth PPO, from the tiered verdict export."""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import published_figures as pf
from .blind_exports import TieredResults
from .method_figures import _write_csv
from .table_layouts import MISSING, _longtable, interval, number

SOURCE = "november-ppo-verdicts.csv"
SCOPES = ("full", "no-slopes")
SCOPE_LABEL = {"full": "Full", "no-slopes": "No slopes"}
METRIC_LABEL = {pf.RETURN: "Return", pf.CPE: "CPE"}
COMPARATORS = ("vs PPO 150M", "vs PPO 983M")
COMPARATOR_LABEL = {"vs PPO 150M": "PPO 150M", "vs PPO 983M": "PPO 983M"}
WORDS = ("supported", "against", "inconclusive")
# Saved evaluation paths and proof records stay in the owner CSV; the twin keeps the table's
# identities, words, intervals and tests.
OMITTED = ("student_summary_paths", "ppo_proof")
CAPTION = (
    "Teacher-loss students at the declared weight against the generalist depth PPO baselines, "
    "mixed condition of each scope. Estimate: student minus PPO, seed-IQM difference with 95\\% "
    "seed-bootstrap interval. The words apply the H1 interval rule; vs Base repeats the unchanged "
    "H1 word for reference. Exact two-sided permutation p on the seed IQM and Holm p over the four "
    "comparisons of one scope and metric are sensitivity checks; with three seeds per side no exact "
    "p falls below 0.10. PPO 150M is budget-matched; PPO 983M has about 6.5 times the student budget."
)


def _word(low: float, high: float) -> str:
    return "supported" if low > 0 else "against" if high < 0 else "inconclusive"


def checked_rows(results: TieredResults) -> list[dict[str, str]]:
    rows = results.rows(SOURCE)
    keys = [(r["student"], r["scope"], r["metric"], r["comparator"]) for r in rows]
    expected = {(s, sc, m, c) for s in pf.STUDENTS for sc in SCOPES
                for m in METRIC_LABEL for c in COMPARATORS}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise pf.CheckFailed("incomplete or duplicate November PPO verdict rows")
    for r in rows:
        low, estimate, high = (float(r[k]) for k in ("ci95_low", "estimate", "ci95_high"))
        if not all(math.isfinite(x) for x in (low, estimate, high)) or not low <= estimate <= high:
            raise pf.CheckFailed(f"{r['cell_id']} {r['comparator']}: interval does not hold its estimate")
        if r["ppo_verdict"] not in WORDS or r["ppo_verdict"] != _word(low, high):
            raise pf.CheckFailed(f"{r['cell_id']} {r['comparator']}: word differs from the interval rule")
        if r["student_n"] != "3" or r["ppo_n"] != "3" or r["holm_family_size"] != "4":
            raise pf.CheckFailed(f"{r['cell_id']} {r['comparator']}: seed count or Holm family differs")
    order = {k: i for i, k in enumerate(
        (s, sc, m, c) for sc in SCOPES for s in pf.STUDENTS for m in METRIC_LABEL for c in COMPARATORS)}
    return sorted(rows, key=lambda r: order[(r["student"], r["scope"], r["metric"], r["comparator"])])


def render(register_id: str, results: TieredResults, out: Path) -> list[Path]:
    if register_id != "T9":
        raise ValueError(register_id)
    rows = checked_rows(results)
    out.mkdir(parents=True, exist_ok=True)
    header = [k for k in rows[0] if k not in OMITTED]
    files = [_write_csv(out / "T9-data.csv", header, [[r[k] for k in header] for r in rows])]
    body = []
    for r in rows:
        digits = 1 if r["metric"] == pf.RETURN else 3
        body.append([
            pf.STUDENT_LABEL[r["student"]], SCOPE_LABEL[r["scope"]], METRIC_LABEL[r["metric"]],
            COMPARATOR_LABEL[r["comparator"]], r["base_verdict"], r["ppo_verdict"],
            interval(r, "estimate", digits),
            number(r["exact_permutation_p"], 2), number(r["holm_p"], 2),
        ])
    if any(MISSING in cell for line in body for cell in line):
        raise pf.CheckFailed("T9 has an empty cell")
    tex = out / "T9.tex"
    tex.write_text(_longtable(
        ["Student", "Scope", "Metric", "Compar\\-ator", "vs Base", "vs PPO",
         "Student $-$ PPO [95\\% CI]", "exact $p$", "Holm $p$"],
        body, CAPTION, (.085, .085, .066, .09, .11, .11, .194, .05, .05)))
    files.append(tex)
    check = out / "T9-checks.json"
    check.write_text(json.dumps({"rows": len(rows), "complete": True, "words_follow_interval_rule": True,
                                 "seed_counts": 3, "holm_family_size": 4,
                                 "omitted_columns": list(OMITTED)}, indent=2) + "\n")
    return files + [check]
