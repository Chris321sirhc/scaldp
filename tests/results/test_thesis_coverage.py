"""The thesis coverage map names only things the three result tiers publish."""

from __future__ import annotations

import re
from pathlib import Path

from scaldp.analysis.registry import REGISTRY
from scaldp.analysis.results.schema import read_yaml
from scaldp.reporting.results.sections import tiers

ROOT = Path(__file__).resolve().parents[2]
COVERAGE = ROOT / "configs/results/thesis-coverage.yaml"
SECTIONS = ROOT / "src/scaldp/reporting/results/sections"


def _published_tables() -> set[str]:
    return {out.artifact_id for name, spec in REGISTRY.items() if name.startswith("results_")
            for out in spec.outputs if out.media == "csv"}


def _scope_anchors() -> set[str]:
    text = "".join(path.read_text(encoding="utf-8") for path in SECTIONS.glob("*.py"))
    return set(re.findall(r'section_id = "(sec-[a-z-]+)"', text)) | set(re.findall(r'id="(sec-[a-z-]+)"', text))


def _tiered_ids() -> set[str]:
    grid = tiers.parse_grid(read_yaml(ROOT / "configs/results/hypotheses.yaml")["grid"])
    return ({f"panel-{p.panel_id.lower()}" for p in grid.panels}
            | {f"supp-{s.supplement_id}" for s in grid.supplements} | {"runs"})


def test_every_coverage_entry_resolves_on_its_tier():
    data = read_yaml(COVERAGE)
    assert data["schema_version"] == "results-thesis-coverage/v1"
    tables, anchors, tiered = _published_tables(), _scope_anchors(), _tiered_ids()
    ids = [item["id"] for item in data["items"]]
    assert len(ids) == len(set(ids))
    for item in data["items"]:
        assert set(item) <= {"id", "thesis", "raw", "scope", "tiered", "gap"}, item["id"]
        assert not set(item["raw"]) - tables, (item["id"], set(item["raw"]) - tables)
        assert not set(item["scope"]) - anchors, (item["id"], set(item["scope"]) - anchors)
        assert not set(item["tiered"]) - tiered, (item["id"], set(item["tiered"]) - tiered)
        # An item missing from a tier must say why.
        if not (item["raw"] and item["scope"] and item["tiered"]):
            assert item.get("gap"), item["id"]


def test_every_scope_table_supplement_serves_a_coverage_item():
    data = read_yaml(COVERAGE)
    used = {t for item in data["items"] for t in item["tiered"]}
    grid = tiers.parse_grid(read_yaml(ROOT / "configs/results/hypotheses.yaml")["grid"])
    scope_tables = {f"supp-{s.supplement_id}" for s in grid.supplements if s.kind == "scope-table"}
    assert scope_tables <= used, scope_tables - used
