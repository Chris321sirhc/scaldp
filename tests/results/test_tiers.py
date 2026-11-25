"""H-R13 tiered page: grid declaration, verdict rule, combined refusals, rendering."""

from __future__ import annotations

import json
import os
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses.results_verdicts import verdict
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.results.schema import (
    CPE,
    NATIVE_RETURN,
    DeclaredInputError,
    read_hypotheses,
    read_yaml,
)
from scaldp.reporting.results import combined
from scaldp.reporting.results.sections import tiers

ROOT = Path(__file__).resolve().parents[2]
HYPOTHESES = ROOT / "configs/results/hypotheses.yaml"


def _grid():
    return tiers.parse_grid(read_yaml(HYPOTHESES)["grid"])


def test_declared_grid_parses_and_hypotheses_reader_accepts_it():
    grid = _grid()
    book = read_hypotheses(HYPOTHESES)
    assert grid.scopes == ("full", "no-slopes")
    assert grid.metrics == (NATIVE_RETURN, CPE)
    ids = {h.hypothesis_id for h in book.hypotheses}
    assert {p.hypothesis for p in grid.panels if p.hypothesis} <= ids
    blind = next(p for p in grid.panels if p.paired)
    assert len(blind.paired["twins"]) == 6 and blind.headline is None
    assert [s.supplement_id for s in grid.supplements] == [
        "h1-sample-efficiency", "h1-crossings", "h1a-disagreement", "h1a-points", "h2-interaction",
        "wall-clock", "owner-results", "slopes-teacher-update", "scan-comparison"]
    assert [s.kind for s in grid.supplements] == ["scope-table"] * 7 + ["eval-json", "contrast-table"]


@pytest.mark.parametrize("change,match", [
    (lambda g: g.update(schema_version="results-grid/v0"), "schema_version"),
    (lambda g: g["panels"][0].update(colour="red"), "unknown"),
    (lambda g: g["panels"][0].update(paired=g["panels"][-1]["paired"]), "exactly one"),
    (lambda g: g["panels"][0]["headline"].update(conditions="some"), "headline or all"),
    (lambda g: g.update(metrics=["fall_v1"]), "outside"),
])
def test_grid_declaration_is_strict(change, match):
    data = read_yaml(HYPOTHESES)["grid"]
    change(data)
    with pytest.raises(DeclaredInputError, match=match):
        tiers.parse_grid(data)


@pytest.mark.parametrize("intervals", [
    [(0.1, 2.0)], [(-2.0, -0.1)], [(-1.0, 1.0)], [(0.1, 2.0), (-1.0, 1.0)],
    [(0.1, 2.0), (-2.0, -0.1)], [(-1.0, 1.0), (-2.0, 0.5)], [(0.0, 1.0)],
])
def test_cell_verdict_equals_the_declared_verdict_rule(intervals):
    book = read_hypotheses(HYPOTHESES)
    frame = pd.DataFrame(intervals, columns=["ci95_low", "ci95_high"])
    assert tiers.interval_class(frame.ci95_low, frame.ci95_high, book) == verdict(frame, book)


def test_legacy_pairs_get_sides_and_seed_ordered_run_ids():
    seeds = pd.DataFrame([
        dict(student="trudi", arm=arm, **{"lambda": lam}, seed=seed, condition="mixed",
             metric=NATIVE_RETURN, run_id=f"{arm}-s{seed}")
        for arm, lam in (("kd", 0.005), ("zero", 0.0)) for seed in (2, 0, 1)
    ])
    pairs = pd.DataFrame([dict(hypothesis="H1 scoped", condition="mixed",
                               comparison="trudi/kd/0.005 minus trudi/zero/0")])
    out, source = tiers.normalise_pairs(pairs, seeds, None)
    row = out.iloc[0]
    assert (row.a_student, row.a_arm, row.a_lambda) == ("trudi", "kd", 0.005)
    assert row.a_run_ids == "kd-s0;kd-s1;kd-s2" and row.b_run_ids == "zero-s0;zero-s1;zero-s2"
    assert "predates" in source
    exported, source = tiers.normalise_pairs(out, seeds, None)
    assert source == "exported columns"
    with pytest.raises(ValueError, match="without run ids"):
        tiers.normalise_pairs(pairs.assign(condition="stairs"), seeds, None)


def _scope(sid, **manifest):
    base = dict(run_table_sha256="a" * 64, suite_sha256="b" * 64)
    return tiers.ScopeData(sid, sid, ("mixed",), {}, "mixed", {**base, **manifest}, "x", {})


def test_combined_refuses_mismatched_run_table_or_suite():
    assert combined.check_pair({"full": _scope("full"), "no-slopes": _scope("no-slopes")})
    for key in ("run_table_sha256", "suite_sha256"):
        with pytest.raises(combined.CombinedError, match=key):
            combined.check_pair({"full": _scope("full"), "no-slopes": _scope("no-slopes", **{key: "c" * 64})})


def test_combined_refuses_a_failed_scope_check(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"schema_version": "results-manifest/v1", "checks": {"complete matrix": False}}))
    with pytest.raises(combined.CombinedError, match="complete matrix"):
        combined._manifest(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": "results-manifest/v1"}))
    with pytest.raises(combined.CombinedError, match="none recorded"):
        combined._manifest(tmp_path)


def test_dangling_run_anchor_is_refused():
    combined._anchors_resolve('<a href="#run-x">x</a><details id="run-x"></details>')
    with pytest.raises(combined.CombinedError, match="run-y"):
        combined._anchors_resolve('<a href="#run-y">y</a><details id="run-x"></details>')


def _run_row(**overrides):
    row = dict(run_id="r1", student="trudi", arm="kd", seed=0, train_terrain="mixed",
               inputs_ablation="none", label="T-KD 0.005 s0", cohort="final-42", task_id="t",
               env_profile="e", policy_profile="p", site=None, job_id="1", gpu=None,
               wandb_run_id="abc123", run_dir="/x", transitions=10)
    row["lambda"] = 0.005
    row.update(overrides)
    return pd.Series(row)


def test_run_card_without_wandb_url_states_the_reason_and_uses_ratified_labels():
    card = dict(run_id="r1", label="TruDi · loss · λ=0.005 · seed 0", row=_run_row(), grid={}, protocol={})
    html = tiers._run_card_html(card)
    assert "abc123" in html and "no link" in html and "href=\"http" not in html
    assert "not in today&#x27;s run table" in html  # site and GPU null carry a reason
    assert "T-KD" not in html


def test_blind_and_missing_cells_never_carry_a_verdict():
    grid = _grid()
    blind = next(p for p in grid.panels if p.paired)
    scope = _scope("full")
    missing = dict(id="c", panel=blind, student="trudi", scope=scope, metric=NATIVE_RETURN,
                   state="not computed", reason="no CPE row")
    assert "no CPE row" in tiers._cell_tile(missing)
    assert "no CPE row" in tiers._cell_detail(missing, 0)


def test_supplement_shows_saved_values_verbatim():
    supplement = _grid().supplements[0]
    files = [dict(label="teacher", action_clip="clip 1",
                  data={"diverged": True, "play_headline/return_mean": 28.004995}),
             dict(label="fix", action_clip="unclipped", data={"diverged": False})]
    html = tiers._supplement_html(supplement, files)
    assert "28.005" in html and "true" in html and "not in file" in html
    assert all(tiers.esc(c) in html for c in supplement.caveats)
    assert "supported" not in html and "interval [" not in html


@pytest.mark.results_regression
def test_published_scopes_h1_trudi_cells(tmp_path):
    """Today's values (2026-11-03 publication, scaldp 0a24c70); update if H-R11/H-R12 move them."""
    hub = Path(os.environ.get("SCALDP_RESULTS_BASELINE", ROOT.parent / "planning/reports")).parent.parent
    folders = hub / "planning/reports/final-results-data"
    table = Path(os.environ["SCALDP_RUN_TABLE"])
    if not (folders / "full/manifest.json").exists():
        pytest.skip("published scope folders not present")
    manifest = combined.publish_combined(folders / "full", folders / "no-slopes", table, tmp_path,
                                         data_root=hub / "scaldp")
    cells = {c["id"]: c for c in manifest["cells"]}
    assert cells["cell-h1-trudi-full-return"]["verdict"] == "inconclusive"
    assert cells["cell-h1-trudi-no-slopes-return"]["verdict"] == "supported"
    assert {c["state"] for i, c in cells.items() if i.startswith("cell-depth-vs-blind")} == {"descriptive"}


# ---------------------------------------------------------------------------
# H1a arm × view selector (Chris, 2026-11-03)
# ---------------------------------------------------------------------------

ARMS = ("kd", "zero", "am")
FULL = ("stairs", "slopes", "rough", "waves")
NO_SLOPES = ("stairs", "rough", "waves")
# One interval per (arm, condition): above zero, below zero, or spanning it.
INTERVALS = {"kd": [(1.0, 3.0), (-4.0, -1.0), (-1.0, 2.0), (0.5, 1.5)],
             "zero": [(-3.0, -1.0), (-3.0, -0.5), (-2.0, 2.0), (-1.0, 1.0)],
             "am": [(-1.0, 1.0), (2.0, 4.0), (1.0, 5.0), (-6.0, -2.0)]}


def _h1a_scope(sid, conditions):
    rows = []
    for student in ("trudi", "gaussian"):
        for arm in ARMS:
            for condition in conditions:
                low, high = INTERVALS[arm][FULL.index(condition)]
                rows.append(dict(
                    scope_id=sid, question="H1a.1", condition=condition, metric=NATIVE_RETURN,
                    comparison=f"{student} {arm}: four-terrain − single-terrain",
                    estimate=(low + high) / 2, ci95_low=low, ci95_high=high, status="available",
                    a_run_ids=f"{student}-{arm}-mixed", b_run_ids=f"{student}-{arm}-{condition}"))
    proof = pd.DataFrame(columns=["run_id", "admission", "condition", "terrain_row", "summary_sha256"])
    return tiers.ScopeData(sid, sid, conditions, {}, conditions[0], {}, "x",
                           {"headline-contrasts": pd.DataFrame(rows), "input-proof": proof})


def _h1a_model():
    full = _grid()
    grid = tiers.Grid(full.scopes, full.metrics, tuple(p for p in full.panels if p.panel_id == "H1a-single"))
    runs = pd.DataFrame([
        _run_row(run_id=f"{student}-{arm}-{terrain}", student=student, arm=arm, train_terrain=terrain,
                 **{"lambda": 0.0 if arm == "zero" else 0.005})
        for student in ("trudi", "gaussian") for arm in ARMS for terrain in ("mixed",) + FULL])
    evals = pd.DataFrame(columns=["run_id", "summary_sha256", "metric", "statistic", "condition", "terrain_row",
                                  "value", "protocol", "declared_row_weights", "valid_count", "requested_count",
                                  "condition_fingerprint", "correction", "source", "checkpoint_sha256", "transitions"])
    scopes = {"full": _h1a_scope("full", FULL), "no-slopes": _h1a_scope("no-slopes", NO_SLOPES)}
    model = tiers.build_model(grid, read_hypotheses(HYPOTHESES), scopes, {"runs": runs, "evals": evals}, {})
    return model, scopes


def test_only_h1a_carries_the_selector_and_it_is_strict():
    grid = _grid()
    assert [p.panel_id for p in grid.panels if p.selector] == ["H1a-single"]
    h1a = next(p for p in grid.panels if p.selector)
    assert h1a.arms == ARMS and [v["view"] for v in h1a.selector.views] == ["pooled", "terrain"]
    assert h1a.selector.decided["by"] == "Chris" and h1a.selector.decided["date"] == "2026-11-03"
    assert not any("ratification" in c or "proposed by" in c for c in h1a.caveats)
    for change, match in [
        (lambda s: s["arms"].append({"arm": "guided"}), "ratified label"),
        (lambda s: s["views"].pop(), "views exactly"),
        (lambda s: s["terrain_words"].pop("against"), "terrain_words"),
        (lambda s: s["decided"].pop("quote"), "decided"),
    ]:
        data = read_yaml(HYPOTHESES)["grid"]
        change(next(p for p in data["panels"] if p["id"] == "H1a-single")["selector"])
        with pytest.raises(DeclaredInputError, match=match):
            tiers.parse_grid(data)
    data = read_yaml(HYPOTHESES)["grid"]
    next(p for p in data["panels"] if p["id"] == "H1a-single")["headline"]["comparison"] = "{student} kd: x"
    with pytest.raises(DeclaredInputError, match="arm"):
        tiers.parse_grid(data)


def test_every_arm_and_view_renders_and_the_default_is_teacher_loss_pooled():
    model, _ = _h1a_model()
    page = tiers.render(model)
    for arm in ARMS:
        for view in tiers.VIEWS:
            # 2 students × 2 scopes × 2 metrics
            assert page.count(f'<div class="variant a-{arm} w-{view}">') == 8
    assert 'id="sel-h1a-single-arm-kd" value="kd" checked>' in page
    assert 'id="sel-h1a-single-view-pooled" value="pooled" checked>' in page
    assert page.count(" checked>") == 2
    for label in ("teacher loss", "Base (λ = 0)", "teacher reward"):
        assert f">{tiers.esc(label)}" in page
    # The plain cell id is the default arm's; the other arms carry a suffix.
    ids = {c["id"]: c["arm"] for c in model.cells}
    assert ids["cell-h1a-single-trudi-full-return"] == "kd"
    assert ids["cell-h1a-single-trudi-full-return-zero"] == "zero" and ids["cell-h1a-single-trudi-full-return-am"] == "am"
    pooled = tiers._cell_tile(next(c for c in model.cells if c["id"] == "cell-h1a-single-trudi-full-return"))
    assert '<span class="word">mixed' in pooled and "single wins" in pooled
    terrain = tiers._terrain_tiles(next(c for c in model.cells if c["id"] == "cell-h1a-single-trudi-full-return"))
    assert terrain.count('class="cell tcell') == 4 and "mixed" not in terrain  # no aggregate word


def test_terrain_words_equal_verdict_rule_over_each_h1a1_row():
    model, scopes = _h1a_model()
    book = read_hypotheses(HYPOTHESES)
    words = next(p for p in model.grid.panels if p.selector).selector.terrain_words
    checked = 0
    for cell in model.cells:
        if cell["metric"] != NATIVE_RETURN:
            assert cell["state"] == "not computed"
            continue
        frame = scopes[cell["scope"].scope_id].tables["headline-contrasts"]
        rows = frame.loc[frame.comparison == f'{cell["student"]} {cell["arm"]}: four-terrain − single-terrain']
        assert [h["condition"] for h in cell["headline"]] == list(rows.condition)
        for h, r in zip(cell["headline"], rows.to_dict("records")):
            assert h["word"] == words[tiers.interval_class([r["ci95_low"]], [r["ci95_high"]], book)]
            assert (h["estimate"], h["low"], h["high"]) == (r["estimate"], r["ci95_low"], r["ci95_high"])
            checked += 1
        assert cell["verdict"] == tiers.interval_class(rows.ci95_low, rows.ci95_high, book)
    assert checked == 2 * 3 * (4 + 3)
    kd = next(c for c in model.cells if c["id"] == "cell-h1a-single-trudi-full-return")
    assert [h["word"] for h in kd["headline"]] == ["four wins", "single wins", "even", "four wins"]


def test_selector_works_without_script_and_leaves_no_dangling_anchor():
    model, _ = _h1a_model()
    page = tiers.render(model)
    section = page[page.index('id="panel-h1a-single"'):]
    # The inputs precede .sel, .grids and .drill as siblings, which the `:checked ~` rules need.
    assert section.index('class="pick"') < section.index('class="sel"') < section.index('class="grids"') \
        < section.index('class="drill"')
    for arm in ARMS:
        for view in tiers.VIEWS:
            assert (f"#sel-h1a-single-arm-{arm}:checked ~ #sel-h1a-single-view-{view}:checked ~ .grids "
                    f".variant.a-{arm}.w-{view} {{ display: block; }}") in page
    assert "hidden" not in section[:section.index('class="drill"')]  # CSS switches, never the attribute
    assert 'data-pick="sel-h1a-single-arm-zero"' in page  # the hash-open script switches to a linked arm
    combined._anchors_resolve(page)


@pytest.mark.results_regression
def test_published_scopes_h1a_terrain_words_equal_the_h1a1_rows(tmp_path):
    """Every arm's terrain words on today's publication equal verdict_rule over its own H1a.1 row."""
    hub = ROOT.parent
    folders = hub / "planning/reports/final-results-data"
    if not (folders / "full/manifest.json").exists():
        pytest.skip("published scope folders not present")
    book = read_hypotheses(HYPOTHESES)
    words = next(p for p in _grid().panels if p.selector).selector.terrain_words
    manifest = combined.publish_combined(folders / "full", folders / "no-slopes",
                                         Path(os.environ["SCALDP_RUN_TABLE"]), tmp_path, data_root=hub / "scaldp")
    cells = [c for c in manifest["cells"] if c["id"].startswith("cell-h1a-single-") and "-return" in c["id"]]
    assert len(cells) == 3 * 2 * 2
    for cell in cells:
        scope = "no-slopes" if "-no-slopes-" in cell["id"] else "full"
        student = cell["id"].split("-")[3]
        frame = pd.read_csv(folders / scope / "headline-contrasts.csv")
        # The promoted headline table has separate Return and CPE rows for each terrain.
        rows = frame.loc[(frame.question == "H1a.1") & (frame.metric == NATIVE_RETURN)
                         & (frame.comparison == f"{student} {cell['arm']}: four-terrain − single-terrain")]
        assert len(rows) == (3 if scope == "no-slopes" else 4) == len(cell["terrain"])
        for item, r in zip(cell["terrain"], rows.to_dict("records")):
            assert item["condition"] == r["condition"]
            assert item["word"] == words[tiers.interval_class([r["ci95_low"]], [r["ci95_high"]], book)]
    kd = next(c for c in cells if c["id"] == "cell-h1a-single-trudi-full-return")
    assert [t["word"] for t in kd["terrain"]] == ["single wins", "single wins", "four wins", "even"]


# ---------------------------------------------------------------------------
# Forward-scan against standard-scan supplement (lane scan-comparison, H-R13 v1.3)
# ---------------------------------------------------------------------------

SCAN_DIR = Path("planning/reports/2026-10-28-scan-cohort/evidence")
SCAN_FAMILIES = ("stairs", "slopes", "rough", "waves")
SCAN_CONDITIONS = ("mixed", "stairs", "slopes", "rough", "waves")
SCAN_METRICS = ("task_return_v1", "command_progress_efficiency")
BOUND = {"positive": (2.0, 0.5, 3.0), "negative": (-2.0, -3.0, -0.5), "includes_zero": (0.0, -1.0, 1.0)}


def _contrast_frame():
    """A fixture contrast CSV with the owner file's shape and controlled signs."""
    rows = []
    for f, family in enumerate(SCAN_FAMILIES):
        for condition in SCAN_CONDITIONS:
            for i, row in enumerate(("0", "3", "6", "9", "equal-row")):
                for m, metric in enumerate(SCAN_METRICS):
                    sign = tiers.SIGNS[(f + m + i) % 3]
                    delta, low, high = BOUND[sign]
                    older = 10.0 + f + m + i
                    rows.append(dict(family=family, condition=condition, row=row, metric=metric,
                                     older_seeds="[1, 2, 3]", forward_seeds="[1, 2, 3]",
                                     older_iqm=older, forward_iqm=older + delta,
                                     delta=delta, ci95_low=low, ci95_high=high, sign=sign))
    return pd.DataFrame(rows)


def _scan_supplement(tmp_path):
    """The real contrast-table declaration against a fixture hub tree."""
    grid = _grid()
    grid = tiers.Grid(grid.scopes, grid.metrics, grid.panels,
                      tuple(s for s in grid.supplements if s.kind == "contrast-table"))
    folder = tmp_path / SCAN_DIR
    folder.mkdir(parents=True)
    frame = _contrast_frame()
    frame.to_csv(folder / "nearbudget-comparison.csv", index=False)
    evidence = {"label": "near-budget", "difference": "forward minus older", "training_seeds": [0, 1, 2],
                "statistics": {"reducer_version": "seed-iqm/v1", "bootstrap_replicates": 4000, "analysis_seed": 0,
                               "percentile_method": "linear", "interval": [2.5, 97.5],
                               "resampling_unit": "training seed"}}
    (folder / "nearbudget-comparison.json").write_text(json.dumps(evidence), encoding="utf-8")
    items = combined.load_supplements(grid, data_root=tmp_path, hub_root=tmp_path)[grid.supplements[0].supplement_id]
    return grid.supplements[0], items, frame, evidence


def _word(counts):
    """The owner report's rule, recomputed from the sign counts alone."""
    pos, neg, zero = counts["positive"], counts["negative"], counts["includes_zero"]
    return ("supported" if not neg and not zero else "against" if not pos and not zero
            else "inconclusive" if not pos and not neg else "mixed")


def test_contrast_table_declaration_is_strict():
    scan = next(s for s in read_yaml(HYPOTHESES)["grid"]["supplements"] if s["id"] == "scan-comparison")
    for change, match in [
        (lambda s: s.pop("owner_report"), "missing"),
        (lambda s: s.update(kind="eval-json"), "unknown"),
        (lambda s: s["table"].update(action_clip="clip 1"), "unknown"),
        (lambda s: s["metrics"][0].update(format="0.2f"), "float format"),
        (lambda s: s["metrics"].append(dict(s["metrics"][0])), "distinct"),
    ]:
        data = read_yaml(HYPOTHESES)["grid"]
        target = next(s for s in data["supplements"] if s["id"] == "scan-comparison")
        change(target)
        with pytest.raises(DeclaredInputError, match=match):
            tiers.parse_grid(data)


def test_contrast_supplement_loads_the_csv_and_records_hashes(tmp_path):
    supplement, items, frame, evidence = _scan_supplement(tmp_path)
    table, record = items
    assert supplement.kind == "contrast-table" and supplement.files == ()
    assert table["role"] == "table" and list(table["data"].columns) == list(frame.columns)
    assert record["role"] == "evidence" and record["data"] == evidence
    for item in items:
        assert item["sha256"] == sha256_file(item["source"])[0]
        assert item["sha256"] == sha256_file(tmp_path / SCAN_DIR / item["path"])[0]


def test_contrast_panel_counts_and_family_verdicts_come_from_the_csv(tmp_path):
    supplement, items, frame, _ = _scan_supplement(tmp_path)
    book = read_hypotheses(HYPOTHESES)
    model = tiers.contrast_model(supplement, items, book)
    page = tiers._contrast_table_html(supplement, items, book)
    assert [v["family"] for v in model["verdicts"]] == list(SCAN_FAMILIES)
    for v in model["verdicts"]:
        for metric in SCAN_METRICS:
            picked = frame.loc[(frame.family == v["family"]) & (frame.metric == metric) & (frame.row != "equal-row")]
            counts = v["metrics"][metric]["counts"]
            assert sum(counts.values()) == len(picked) == 20
            for sign in tiers.SIGNS:
                assert counts[sign] == int((picked.sign == sign).sum())
            assert v["metrics"][metric]["word"] == _word(counts)
        pooled = frame.loc[(frame.family == v["family"]) & (frame.row != "equal-row")]
        assert sum(v["verdict"]["counts"].values()) == len(pooled) == 40
        assert v["verdict"]["word"] == _word(v["verdict"]["counts"])
        for metric in SCAN_METRICS:
            c = v["metrics"][metric]["counts"]
            assert f'{v["metrics"][metric]["word"]} ({c["positive"]}/{c["negative"]}/{c["includes_zero"]})' in page
    assert page.count("</b></td></tr>") == len(SCAN_FAMILIES)  # one bold family verdict per row


def test_own_terrain_rows_and_full_table_match_the_csv(tmp_path):
    supplement, items, frame, _ = _scan_supplement(tmp_path)
    model = tiers.contrast_model(supplement, items, read_hypotheses(HYPOTHESES))
    page = tiers._contrast_table_html(supplement, items, read_hypotheses(HYPOTHESES))
    assert [(r["family"], r["condition"]) for r in model["own"]] == [(f, f) for f in SCAN_FAMILIES]
    assert len(model["summary"]) == len(SCAN_FAMILIES) * len(SCAN_CONDITIONS) == 20
    formats = {m["metric"]: m["format"] for m in supplement.contrast.metrics}
    for r in model["own"] + model["summary"]:
        rows = frame.loc[(frame.family == r["family"]) & (frame.condition == r["condition"])
                         & (frame.row == supplement.contrast.equal_row)]
        for metric in SCAN_METRICS:
            m = rows.loc[rows.metric == metric].iloc[0]
            cell = r["cells"][metric]
            assert (cell["older"], cell["forward"], cell["delta"], cell["low"], cell["high"]) == \
                (m.older_iqm, m.forward_iqm, m.delta, m.ci95_low, m.ci95_high)
            fmt = formats[metric]
            assert f'{m.older_iqm:{fmt}} → {m.forward_iqm:{fmt}}' in page
            assert f'{m.delta:+{fmt}} [{m.ci95_low:{fmt}}, {m.ci95_high:{fmt}}]' in page
    assert '<details class="lvl"><summary>all conditions, equal-row summaries (20 rows)</summary>' in page
    combined._anchors_resolve(page)


def test_contrast_panel_caveats_note_source_and_nav_entry(tmp_path):
    supplement, items, _, _ = _scan_supplement(tmp_path)
    page = tiers._contrast_table_html(supplement, items, read_hypotheses(HYPOTHESES))
    assert 'id="supp-scan-comparison"' in page
    for caveat in supplement.caveats:
        assert tiers.esc(caveat) in page
    assert len(supplement.caveats) == 4
    assert tiers.esc(supplement.note) in page
    assert 'href="hub:planning/reports/2026-10-28-scan-cohort/report.md"' in page
    assert "nearbudget-comparison.csv" in page and "nearbudget-comparison.json" in page
    rows = tiers.chapters(SimpleNamespace(grid=_grid(), hypotheses={}))
    assert [r[0] for r in rows] == [f"panel-{p.panel_id.lower()}" for p in _grid().panels] + \
        [f"supp-{s.supplement_id}" for s in _grid().supplements] + ["runs"]
    assert rows[-2][0] == "supp-scan-comparison" and rows[-2][1] == "update"


# ---------------------------------------------------------------------------
# Chapter bar and folded cell lists (Chris, 2026-11-03)
# ---------------------------------------------------------------------------

class _Outline(HTMLParser):
    """Nav links, section ids in page order, and each cell row's enclosing details."""

    VOID = {"input", "br", "meta", "link", "img", "hr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.nav, self.sections, self.ids, self.rows, self.folds = [], [], [], set(), [], []
        self.in_nav = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
        if tag == "nav":
            self.in_nav = True
        elif tag == "a" and self.in_nav:
            self.nav.append(a["href"][1:])
        if tag == "section":
            self.sections.append(a["id"])
        if tag == "details" and a.get("class") == "drill":
            self.folds.append((self.sections[-1], "open" in a))
        if tag == "details" and "cell-d" in (a.get("class") or ""):
            fold = next((t for t in reversed(self.stack) if t[0] == "details"), None)
            self.rows.append((a["id"], self.sections[-1], fold))
        if tag not in self.VOID:
            self.stack.append((tag, a.get("class"), self.sections[-1] if self.sections else None))

    def handle_endtag(self, tag):
        if tag == "nav":
            self.in_nav = False
        if tag not in self.VOID:
            assert self.stack.pop()[0] == tag


def _outline(document):
    parser = _Outline()
    parser.feed(document)
    return parser


def _assert_nav_and_folds(document, grid, *, folded_supplements=()):
    page = _outline(document)
    # The bar lists every section, in page order, and nothing else.
    assert page.nav == page.sections
    chapters = [p for p, *_ in tiers.chapters(SimpleNamespace(grid=grid, hypotheses={}))]
    assert page.nav == [*chapters[:-1], *folded_supplements, chapters[-1]]
    assert set(page.nav) <= page.ids
    # One closed fold per panel and folded supplement. Cell rows stay in their own panel's fold.
    panels = [f"panel-{p.panel_id.lower()}" for p in grid.panels]
    assert page.folds == [(section, False) for section in (*panels, *folded_supplements)]
    assert page.rows and all(fold == ("details", "drill", section) for _, section, fold in page.rows)
    combined._anchors_resolve(document)
    return page


def test_chapters_follow_the_declared_order_with_ids_and_titles():
    grid = _grid()
    data = read_yaml(HYPOTHESES)["grid"]
    hypotheses = {h.hypothesis_id: h.wording for h in read_hypotheses(HYPOTHESES).hypotheses}
    rows = tiers.chapters(SimpleNamespace(grid=grid, hypotheses=hypotheses))
    assert [r[0] for r in rows] == ([f"panel-{p['id'].lower()}" for p in data["panels"]]
                                    + [f"supp-{s['id']}" for s in data["supplements"]] + ["runs"])
    assert [r[1] for r in rows][:5] == ["H1", "H1a", "H1a", "H1b", "H2"]
    assert [r[2] for r in rows][:len(data["panels"])] == [p["title"] for p in data["panels"]]
    assert rows[0][3] == hypotheses["H1"]  # the hover text is the hypothesis statement
    nav = tiers.render_nav(SimpleNamespace(grid=grid, hypotheses=hypotheses))
    assert nav.startswith('<nav class="chapters"') and nav.count("<a ") == len(rows)
    assert f'<b>H1a</b> {tiers.esc(grid.panels[1].title)}</a>' in nav


def test_nav_resolves_and_each_panel_folds_its_cells_into_one_closed_toggle():
    model, scopes = _h1a_model()
    keys = dict(run_table_sha256="a" * 64, suite_sha256="b" * 64)
    document = combined._page(tiers.render(model), scopes, keys, "t", tiers.render_nav(model))
    page = _assert_nav_and_folds(document, model.grid)
    assert page.nav == ["panel-h1a-single", "runs"]
    assert len(page.rows) == len(model.cells) == 3 * 8
    assert "cells (8 per arm)</summary>" in document
    # The nav sits between the header and the lede, so it is the first thing under the title.
    assert document.index("</header>") < document.index('<nav class="chapters"') < document.index('<p class="lede">')


def test_the_hash_walk_opens_the_fold_and_switches_the_arm():
    script = (Path(tiers.__file__).resolve().parents[1] / "assets/tiers.js").read_text()
    assert 'closest("[data-pick]")' in script
    assert 'if (p.tagName === "DETAILS") p.open = true' in script  # every enclosing details, the fold too
    model, _ = _h1a_model()
    page = tiers.render(model)
    zero = page.index('id="cell-h1a-single-trudi-full-return-zero"')
    assert page.rindex('<details class="drill">', 0, zero) > page.index('id="panel-h1a-single"')


@pytest.mark.results_regression
def test_published_page_nav_and_folds(tmp_path):
    hub = ROOT.parent
    folders = hub / "planning/reports/final-results-data"
    if not (folders / "full/manifest.json").exists():
        pytest.skip("published scope folders not present")
    # Match the promoted tiered page, which opts into the November PPO chapter.
    combined.publish_combined(folders / "full", folders / "no-slopes", Path(os.environ["SCALDP_RUN_TABLE"]),
                              tmp_path, data_root=hub / "scaldp", november_ppo=True)
    page = _assert_nav_and_folds((tmp_path / "index.html").read_text(encoding="utf-8"), _grid(),
                                 folded_supplements=("supp-november-ppo",))
    assert page.nav == ["panel-h1", "panel-h1a", "panel-h1a-single", "panel-h1b", "panel-h2",
                        "panel-teacher-vs-student", "panel-depth-vs-blind", "supp-h1-sample-efficiency",
                        "supp-h1-crossings", "supp-h1a-disagreement", "supp-h1a-points",
                        "supp-h2-interaction", "supp-wall-clock", "supp-owner-results",
                        "supp-slopes-teacher-update", "supp-scan-comparison", "supp-november-ppo", "runs"]


# ---------------------------------------------------------------------------
# scope-table supplements (lane results-thesis-coverage)
# ---------------------------------------------------------------------------

def _scope_table_fixture(tmp_path, rows_by_scope):
    folders, scopes = {}, {}
    for sid, rows in rows_by_scope.items():
        folder = tmp_path / sid
        folder.mkdir()
        pd.DataFrame(rows).to_csv(folder / "hypothesis-answers.csv", index=False)
        manifest = {"outputs": [{"path": "hypothesis-answers.csv",
                                 "sha256": sha256_file(folder / "hypothesis-answers.csv")[0]}]}
        folders[sid] = folder
        scopes[sid] = SimpleNamespace(manifest=manifest, label=f"label {sid}", href=f"../{sid}/index.html")
    return folders, scopes


def _scope_table_supplement():
    return tiers.parse_grid({**read_yaml(HYPOTHESES)["grid"], "supplements": [{
        "id": "h1-sample-efficiency", "kind": "scope-table", "hypothesis": "H1", "title": "Sample efficiency",
        "as_of": "2026-11-05", "attributed_to": "test", "table": "hypothesis-answers",
        "where": {"question": ["H1 sample efficiency"]},
        "columns": [{"column": "contrast", "label": "Contrast"}, {"column": "verdict", "label": "Saved word"},
                    {"column": "estimate", "label": "Estimate", "format": ".2f"}],
        "anchor": "sec-detail", "caveats": ["c1"]}]})


def test_declared_scope_tables_parse_and_name_published_tables():
    kinds = {s.supplement_id: s for s in _grid().supplements if s.kind == "scope-table"}
    assert set(kinds) == {"h1-sample-efficiency", "h1-crossings", "h1a-disagreement", "h1a-points",
                          "h2-interaction", "wall-clock", "owner-results"}
    assert kinds["h1a-points"].scope_table.table == "h1a2-points"
    assert kinds["owner-results"].scope_table.anchor == "sec-owner-results"


@pytest.mark.parametrize("change, match", [
    (lambda s: s.pop("table"), r"missing \['table'\]"),
    (lambda s: s.update(extra=1), "unknown"),
    (lambda s: s.update(columns=[]), "non-empty"),
    (lambda s: s.update(columns=[{"column": "a", "label": "A", "format": "2f"}]), "float format"),
])
def test_scope_table_declaration_is_strict(change, match):
    raw = {"id": "x", "kind": "scope-table", "title": "t", "as_of": "d", "attributed_to": "a",
           "table": "hypothesis-answers", "where": {}, "columns": [{"column": "a", "label": "A"}],
           "anchor": "sec-detail", "caveats": []}
    change(raw)
    with pytest.raises(DeclaredInputError, match=match):
        tiers.parse_grid({**read_yaml(HYPOTHESES)["grid"], "supplements": [raw]})


def test_scope_table_keeps_only_declared_rows_and_checks_the_manifest_hash(tmp_path):
    grid = _scope_table_supplement()
    rows = [{"question": "H1 sample efficiency", "contrast": "trudi KD − scratch", "verdict": "inconclusive",
             "estimate": 1.234},
            {"question": "H1a.2", "contrast": "other", "verdict": "supported", "estimate": 9.0}]
    folders, scopes = _scope_table_fixture(tmp_path, {"full": rows, "no-slopes": rows[:1]})
    loaded = combined.load_supplements(grid, tmp_path, tmp_path, folders, scopes)
    items = loaded["h1-sample-efficiency"]
    assert [i["scope_id"] for i in items] == list(grid.scopes)
    assert all(list(i["data"]["contrast"]) == ["trudi KD − scratch"] for i in items)
    assert items[0]["sha256"] == sha256_file(folders["full"] / "hypothesis-answers.csv")[0]
    html = tiers._supplement_panel(grid.supplements[0], items, read_hypotheses(HYPOTHESES))
    assert 'id="supp-h1-sample-efficiency"' in html and "<td class=\"n\">1.23</td>" in html
    assert 'href="../full/index.html#sec-detail"' in html and "<li>c1</li>" in html
    (folders["full"] / "hypothesis-answers.csv").write_text("question\nchanged\n", encoding="utf-8")
    with pytest.raises(combined.CombinedError, match="sha256 differs"):
        combined.load_supplements(grid, tmp_path, tmp_path, folders, scopes)


def test_scope_table_refuses_an_unpublished_table_or_missing_column(tmp_path):
    grid = _scope_table_supplement()
    folders, scopes = _scope_table_fixture(tmp_path, {"full": [{"question": "q", "contrast": "c", "verdict": "v"}],
                                                      "no-slopes": [{"question": "q"}]})
    with pytest.raises(combined.CombinedError, match="lacks columns"):
        combined.load_supplements(grid, tmp_path, tmp_path, folders, scopes)
    scopes["full"].manifest["outputs"] = []
    with pytest.raises(combined.CombinedError, match="no published hypothesis-answers.csv"):
        combined.load_supplements(grid, tmp_path, tmp_path, folders, scopes)


def test_g1_g2_headline_displays_saved_strict_word_and_rho_without_interval_rule():
    from dataclasses import replace
    model, scopes = _h1a_model()
    full = _grid()
    grid = tiers.Grid(full.scopes, full.metrics, tuple(p for p in full.panels if p.panel_id == "H1a"))
    for scope in scopes.values():
        scope.tables["hypothesis-answers"] = pd.DataFrame([
            dict(question="H1a.2", metric=NATIVE_RETURN, contrast=tiers.student_label(student)+": disagreement",
                 verdict="inconclusive", strict_verdict="inconclusive", spearman_verdict="supported", rho=0.8,
                 caveat="descriptive ranks", effect_range="saved points") for student in ("trudi", "gaussian")])
    head = tiers.build_model(grid, model.book, scopes,
                             {"runs": model.runs.reset_index(drop=True), "evals": model.evals}, {})
    page = tiers.render(head)
    assert "Strict ordering</th>" in page and "Spearman ρ rule</th>" in page
    assert "ρ = +0.80: supported" in page
    assert {c["verdict"] for c in head.cells if c["metric"] == NATIVE_RETURN} == {"inconclusive"}
    assert all(c["state"] == "not computed" for c in head.cells if c["metric"] != NATIVE_RETURN)
