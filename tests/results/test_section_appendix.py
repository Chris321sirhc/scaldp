"""RN5 appendix coverage and published-file links."""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

import pandas as pd
import pytest

from scaldp.reporting.results.sections.appendix import SECTION
from .test_render_core import make_bundle


def _add_csv(bundle, analysis: str, artifact: str) -> None:
    path = bundle.root / f"{analysis}-{artifact}.csv"
    if artifact == "compute":
        frame = pd.DataFrame([{"student": "gaussian", "run_id": "synthetic-run", "gpu": "test",
                               "transitions": 100, "collection_seconds": 2.0,
                               "learning_seconds": 3.0, "component_seconds": 5.0}])
    else:
        frame = pd.DataFrame({"value": [1]})
    frame.to_csv(path, index=False)
    entry = next((row for row in bundle.record["analyses"] if row["name"] == analysis), None)
    if entry is None:
        entry = {"name": analysis, "status": "available", "artifacts": []}
        bundle.record["analyses"].append(entry)
    entry["artifacts"].append({"artifact_id": artifact, "media": "csv", "status": "available"})
    bundle.record["artifacts"].append({
        "analysis": analysis,
        "artifact_id": artifact,
        "media": "csv",
        "status": "available",
        "relative_path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })


def _add_figure(bundle, analysis: str, artifact: str, media: str = "svg") -> None:
    path = bundle.root / f"{analysis}-{artifact}.{media}"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    entry = next((row for row in bundle.record["analyses"] if row["name"] == analysis), None)
    if entry is None:
        entry = {"name": analysis, "status": "available", "artifacts": []}
        bundle.record["analyses"].append(entry)
    entry["artifacts"].append({"artifact_id": artifact, "media": media, "status": "available"})
    bundle.record["artifacts"].append({
        "analysis": analysis,
        "artifact_id": artifact,
        "media": media,
        "status": "available",
        "relative_path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })


def _add_json(bundle, analysis: str, artifact: str) -> None:
    path = bundle.root / f"{analysis}-{artifact}.json"
    path.write_text('{"common_window": null}', encoding="utf-8")
    entry = next((row for row in bundle.record["analyses"] if row["name"] == analysis), None)
    if entry is None:
        entry = {"name": analysis, "status": "available", "artifacts": []}
        bundle.record["analyses"].append(entry)
    entry["artifacts"].append({"artifact_id": artifact, "media": "json", "status": "available"})
    bundle.record["artifacts"].append({
        "analysis": analysis,
        "artifact_id": artifact,
        "media": "json",
        "status": "available",
        "relative_path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })


@pytest.fixture
def appendix_bundle(tmp_path):
    bundle = make_bundle(tmp_path / "bundle")
    artifacts = {
        "results_final_rows": ("seed-values", "summaries", "row-metrics", "difficulty-matrix", "combination-matrix"),
        "results_matrix_views": ("matrix-cells", "sweep-tables"),
        "results_contrasts": ("all-pairs", "all-pairs-cpe", "fixed-weight-interactions", "fixed-weight-interactions-cpe", "difficulty-differences", "quality-differences"),
        "results_verdicts": ("pending",),
        "results_teacher_reference": ("teacher-reference",),
        "results_curves": ("curve-rows", "curves", "auc", "auc-summaries",
                            "common-window-auc", "common-window-auc-summaries"),
        "results_telemetry": ("compute", "diagnostic-histories", "training-series", "logged-final-diagnostics", "telemetry-sources"),
        "results_inventory": ("run-inventory", "historical-critical-results", "historical-milestones",
                              "historical-owner-values", "historical-result-tables", "selected-experts",
                              "other-results", "catalogue-map"),
    }
    for analysis, names in artifacts.items():
        for artifact in names:
            _add_csv(bundle, analysis, artifact)
    for student in ("gaussian", "trudi"):
        _add_figure(bundle, "results_curves", f"curves-{student}")
    _add_figure(bundle, "results_contrasts", "difficulty-effects", "png")
    _add_json(bundle, "results_curves", "curve-comparability")
    return bundle


def test_appendix_is_collapsed_and_links_published_files(appendix_bundle):
    fragment = SECTION.render(appendix_bundle, claims=None)
    assert SECTION.section_id == "sec-appendix"
    assert '<details class="section"><summary>Corrected checkpoint curves</summary>' in fragment
    assert '<summary>Published CSV index</summary>' in fragment
    assert "AUC tables" in fragment and "Glossary" in fragment and "Metric key" in fragment
    assert "synthetic-run" in fragment and "Component seconds omit queue" in fragment
    assert "difficulty-effects.png" in fragment
    assert "results_curves-curve-comparability.json" in fragment
    assert "curves-gaussian.svg" in fragment and "curves-trudi.svg" in fragment

    for record in appendix_bundle.record["artifacts"]:
        if record["media"] != "csv":
            continue
        path = appendix_bundle.root / record["relative_path"]
        assert path.is_file()
        assert f'href="{path.name}"' in fragment


@pytest.mark.results_regression
def test_provenance_rows_38_to_61_have_appendix_or_csv_coverage(appendix_bundle):
    reports = os.environ.get("SCALDP_RESULTS_BASELINE")
    if not reports:
        pytest.skip("results regression needs SCALDP_RESULTS_BASELINE")
    provenance = Path(reports) / "final-results-data/audit/provenance.csv"
    if not provenance.is_file():
        pytest.skip("baseline does not include final-results-data/audit/provenance.csv")

    fragment = SECTION.render(appendix_bundle, claims=None)
    html_files = {
        (record["analysis"], record["artifact_id"])
        for record in appendix_bundle.record["artifacts"]
        if record["media"] == "csv" and f'href="{Path(record["relative_path"]).name}"' in fragment
    }
    coverage = {
        38: ("results_contrasts", "all-pairs"),
        39: "Glossary",
        40: "Metric key",
        41: ("results_inventory", "run-inventory"),
        42: ("results_matrix_views", "matrix-cells"),
        43: ("results_matrix_views", "sweep-tables"),
        44: ("results_matrix_views", "sweep-tables"),
        45: ("results_matrix_views", "sweep-tables"),
        46: ("results_matrix_views", "sweep-tables"),
        47: ("results_telemetry", "training-series"),
        48: ("results_final_rows", "combination-matrix"),
        49: ("results_final_rows", "difficulty-matrix"),
        50: ("results_teacher_reference", "teacher-reference"),
        51: ("results_contrasts", "all-pairs"),
        52: ("results_contrasts", "fixed-weight-interactions"),
        53: ("figure", "difficulty-effects"),
        54: ("figure", "curves-trudi"),
        55: ("figure", "curves-gaussian"),
        56: ("results_contrasts", "quality-differences"),
        57: ("results_curves", "auc"),
        58: ("results_telemetry", "compute"),
        59: ("results_inventory", "historical-critical-results"),
        60: ("results_inventory", "selected-experts"),
        61: ("results_verdicts", "pending"),
    }
    with provenance.open(newline="", encoding="utf-8") as stream:
        captions = {index: row["id_or_caption"] for index, row in enumerate(csv.DictReader(stream), start=1)
                    if 38 <= index <= 61}
    assert set(captions) == set(coverage)
    for index, target in coverage.items():
        caption = captions[index]
        assert caption.startswith(("Table:", "Tables:", "Figure:", "Figures:")), (index, caption)
        if isinstance(target, str):
            assert target in fragment, (index, caption, target)
        elif target[0] == "figure":
            assert target[1] in fragment, (index, caption, target)
        else:
            assert target in html_files, (index, caption, target)

