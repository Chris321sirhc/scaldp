"""Publish the tiered hypothesis page from two published scope folders.

Run with ``python -m scaldp.reporting.results.combined --help``. The page is a
thin third publication (design §2): it reads the full and no-slopes folders
through their manifests, refuses unless both pass their checks and name the
same run-table and suite hashes, and reruns no training or evaluation.
The combined manifest lists the page and companion exports.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from ...analysis.hashing import sha256_file
from ...analysis.results.schema import parse_hypotheses, read_yaml
from ...analysis.results.scope import load_scope as load_analysis_scope
from .publish import ROOT, _identity, _validate_page_references, rewrite_hub_links
from .sections import tiers

SCHEMA = "results-combined-manifest/v1"
MANIFEST = "combined-manifest.json"
DEFAULT_HYPOTHESES = ROOT / "configs/results/hypotheses.yaml"
DEFAULT_SCOPES = ROOT / "configs/results/scopes"
TABLES = ("headline-contrasts", "contrasts", "quality-differences", "seed-values",
          "hypothesis-answers", "input-proof")


class CombinedError(ValueError):
    """An input folder cannot back the combined page as declared."""


def _manifest(folder: Path) -> dict:
    path = folder / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CombinedError(f"{path}: unreadable manifest: {error}") from error
    if manifest.get("schema_version") != "results-manifest/v1":
        raise CombinedError(f"{path}: expected results-manifest/v1")
    failed = sorted(name for name, ok in (manifest.get("checks") or {}).items() if ok is not True)
    if failed or not manifest.get("checks"):
        raise CombinedError(f"{path}: scope checks did not pass: {failed or 'none recorded'}")
    return manifest


def _read(folder: Path, manifest: dict, name: str) -> pd.DataFrame:
    """Read one published CSV after checking it against the scope manifest."""
    declared = {entry["path"]: entry["sha256"] for entry in manifest["outputs"]}
    relative = f"{name}.csv"
    if relative not in declared:
        raise CombinedError(f"{folder}: manifest lists no {relative}")
    path = folder / relative
    if sha256_file(path)[0] != declared[relative]:
        raise CombinedError(f"{path}: sha256 differs from its manifest")
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def load_scope(folder: Path, scope_file: Path, out: Path) -> tiers.ScopeData:
    folder = Path(folder).resolve()
    manifest = _manifest(folder)
    if sha256_file(scope_file)[0] != manifest.get("scope_sha256"):
        raise CombinedError(f"{scope_file}: sha256 differs from the scope the folder was published with")
    scope = read_yaml(scope_file)
    if scope["scope_id"] != manifest["scope_id"]:
        raise CombinedError(f"{folder}: scope id {manifest['scope_id']!r}, expected {scope['scope_id']!r}")
    tables = {name: _read(folder, manifest, name) for name in TABLES}
    sources = {}
    tables["contrasts"], sources["contrasts"] = tiers.normalise_pairs(
        tables["contrasts"], tables["seed-values"], None)
    tables["quality-differences"], sources["quality-differences"] = tiers.normalise_pairs(
        tables["quality-differences"], tables["seed-values"], "metric")
    href = Path(os.path.relpath(folder / "index.html", Path(out).resolve())).as_posix()
    return tiers.ScopeData(
        scope_id=scope["scope_id"], label=scope["label"], conditions=tuple(scope["conditions"]),
        condition_labels=dict(scope.get("condition_labels") or {}),
        headline_condition=scope["headline_condition"], manifest=manifest, href=href,
        tables=tables, sources=sources, analysis_scope=load_analysis_scope(scope_file))


def load_supplements(grid: tiers.Grid, data_root: Path = ROOT, hub_root: Path | None = None,
                     scope_folders: dict[str, Path] | None = None,
                     scopes: dict[str, tiers.ScopeData] | None = None) -> dict[str, list[dict]]:
    """Read each declared supplement source once and record its hash.

    Eval supplements (kind eval-json) read JSON files under ``data_root``; a
    contrast-table supplement reads its owner CSV and evidence JSON under the
    hub root. Both record every file's sha256 for the combined manifest.
    """
    hub_root = Path(hub_root) if hub_root else ROOT.parent
    loaded = {}
    for supplement in grid.supplements:
        if supplement.kind == "scope-table":
            loaded[supplement.supplement_id] = _scope_table_items(supplement, grid, scope_folders, scopes)
            continue
        if supplement.kind == "contrast-table":
            items = []
            for role in ("table", "evidence"):
                entry = getattr(supplement.contrast, role)
                path = Path(supplement.source_dir) / entry["path"]
                path = path if path.is_absolute() else hub_root / path
                try:
                    data = (pd.read_csv(path, float_precision="round_trip", low_memory=False) if role == "table"
                            else json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError) as error:
                    raise CombinedError(f"supplement {supplement.supplement_id}: {path}: {error}") from error
                items.append(dict(entry, role=role, source=path, sha256=sha256_file(path)[0], data=data))
            loaded[supplement.supplement_id] = items
            continue
        folder = Path(supplement.source_dir)
        folder = folder if folder.is_absolute() else Path(data_root) / folder
        items = []
        for item in supplement.files:
            path = folder / item["path"]
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise CombinedError(f"supplement {supplement.supplement_id}: {path}: {error}") from error
            items.append(dict(item, source=path, sha256=sha256_file(path)[0], data=data))
        loaded[supplement.supplement_id] = items
    return loaded


def _scope_table_items(supplement, grid, scope_folders, scopes) -> list[dict]:
    """Each scope's rows of the declared table, read through that folder's manifest hash."""
    if not scope_folders or not scopes:
        raise CombinedError(f"supplement {supplement.supplement_id}: scope-table needs the scope folders")
    spec = supplement.scope_table
    items = []
    for sid in grid.scopes:
        folder = Path(scope_folders[sid]).resolve()
        manifest = scopes[sid].manifest
        name = f"{spec.table}.csv"
        declared = {entry["path"]: entry["sha256"] for entry in manifest["outputs"]}
        if name not in declared:
            raise CombinedError(f"supplement {supplement.supplement_id}: {folder} has no published {name}")
        frame = _read(folder, manifest, spec.table)
        missing = [c["column"] for c in spec.columns if c["column"] not in frame.columns]
        missing += [k for k in spec.where if k not in frame.columns]
        if missing:
            raise CombinedError(f"supplement {supplement.supplement_id}: {name} in {sid} lacks columns {missing}")
        keep = pd.Series(True, index=frame.index)
        for column, values in spec.where.items():
            keep &= frame[column].astype(str).isin(values)
        items.append({"label": scopes[sid].label, "scope_id": sid, "href": scopes[sid].href,
                      "source": folder / name, "sha256": declared[name],
                      "data": frame.loc[keep].reset_index(drop=True)})
    return items


def check_pair(scopes: dict[str, tiers.ScopeData]) -> dict:
    """Both scopes must come from one run table and one suite."""
    keys = {}
    for key in ("run_table_sha256", "suite_sha256"):
        values = {s.manifest.get(key) for s in scopes.values()}
        if len(values) != 1 or None in values:
            raise CombinedError(f"scope manifests disagree on {key}: {sorted(map(str, values))}")
        keys[key] = values.pop()
    return keys


def _anchors_resolve(document: str) -> None:
    class Ids(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.ids, self.hrefs = set(), set()

        def handle_starttag(self, tag, attrs):
            for name, value in attrs:
                if name == "id":
                    self.ids.add(value)
                elif name == "href" and value and value.startswith("#") and len(value) > 1:
                    self.hrefs.add(value[1:])

    parser = Ids()
    parser.feed(document)
    dangling = sorted(parser.hrefs - parser.ids)
    if dangling:
        raise CombinedError("dangling page anchors: " + ", ".join(dangling[:10]))


def _page(body: str, scopes, keys, title: str, nav: str = "", *, november_ppo: bool = False) -> str:
    assets = Path(__file__).resolve().parent / "assets"
    style = (assets / "style.css").read_text(encoding="utf-8") + (assets / "tiers.css").read_text(encoding="utf-8")
    script = (assets / "switches.js").read_text(encoding="utf-8") + (assets / "tiers.js").read_text(encoding="utf-8")
    links = " · ".join(f'<a href="{html.escape(s.href, quote=True)}">{html.escape(s.label)}</a>'
                       for s in scopes.values())
    sources = "; ".join(f"{s.scope_id}: {', '.join(sorted(set(s.sources.values())))}" for s in scopes.values())
    descriptive = " and the declared descriptive November PPO means" if november_ppo else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&amp;family=IBM+Plex+Sans:wght@400;500;600&amp;family=Spectral:wght@500;600;700&amp;display=swap" rel="stylesheet">
<style>
{style}
</style>
</head>
<body>
<main class="tiers">
<header class="page">
<h1>{html.escape(title)}</h1>
<button id="theme" type="button">light / dark</button>
</header>
{nav}
<p class="lede">Each hypothesis gets one 2×2 per student: evaluation scope by metric. The word is the declared
<code>verdict_rule</code> over the declared headline contrast. H1a instead shows its saved strict-ordering verdict,
with the retained Spearman ρ rule beside it. H1a.1 is the supporting single-versus-four comparison.
Open a cell for every contrast behind it, a contrast for its seeds, a seed for its run, a run for its protocol.</p>
<ul class="meta"><li>Scope pages: {links}</li><li>Run table <code>{keys['run_table_sha256'][:12]}</code> ·
suite <code>{keys['suite_sha256'][:12]}</code>. Experiment authority: scaldp.</li></ul>
{body}
<footer><p class="small">Built from the two published scope folders and the run table they name; no statistic is
computed here apart from the declared one-seed depth − blind subtraction (no interval){descriptive}. Contrast sides read from: {html.escape(sources)}. Hashes in <code>{MANIFEST}</code>.</p></footer>
</main>
<script>
{script}
</script>
</body>
</html>
"""


def publish_combined(full: Path, no_slopes: Path, run_table: Path, out: Path, *,
                     hypotheses: Path = DEFAULT_HYPOTHESES, scopes_dir: Path = DEFAULT_SCOPES,
                     title: str = "Hypotheses, tiered", data_root: Path = ROOT,
                     hub_root: Path | None = None, november_ppo: bool = False) -> dict:
    out = Path(out).resolve()
    hub_root = Path(hub_root).resolve() if hub_root else ROOT.parent
    data = read_yaml(hypotheses)
    if "grid" not in data:
        raise CombinedError(f"{hypotheses}: no grid block")
    grid = tiers.parse_grid(data["grid"])
    book = parse_hypotheses(data)
    folders = {"full": Path(full), "no-slopes": Path(no_slopes)}
    if set(grid.scopes) != set(folders):
        raise CombinedError(f"grid scopes {grid.scopes} must be {sorted(folders)}")
    scopes = {sid: load_scope(folders[sid], Path(scopes_dir) / f"{sid}.yaml", out) for sid in grid.scopes}
    keys = check_pair(scopes)
    table_sha = sha256_file(run_table)[0]
    if table_sha != keys["run_table_sha256"]:
        raise CombinedError(f"{run_table}: sha256 {table_sha[:12]} is not the scopes' run table "
                            f"{keys['run_table_sha256'][:12]}")
    supplements = load_supplements(grid, data_root, hub_root, folders, scopes)
    table = pd.read_pickle(run_table)
    november_items = []
    if november_ppo:
        from .november_ppo import describe

        values, evidence = describe(table)
        supplement = tiers.Supplement(
            "november-ppo", "November Go2 PPO: scan and depth", "2026-11-22",
            "Saved managed evaluations: KIT 9232833, 9242088 and 9247533", "", (),
            (
                "Scan reads proprioception and height scan; depth reads proprioception and the front camera.",
                "150M is the scan final and a KISSKI depth intermediate. KIT depth finals are 983M, not budget-matched to scan.",
                "Means weight rows 0, 3, 6 and 9 equally within each seed, then weight training seeds equally.",
                "KIT and KISSKI depth repeat seeds 0–2. Separate cohorts; no pooled estimate, interval or significance claim.",
            ),
            kind="november-ppo",
        )
        grid = replace(grid, supplements=(*grid.supplements, supplement))
        november_items = [
            dict(role="table", source=Path("november-ppo.csv"), data=values),
            dict(role="evidence", source=Path("november-ppo-evidence.json"), data=evidence),
        ]
        supplements[supplement.supplement_id] = november_items
    model = tiers.build_model(grid, book, scopes, table, {h.hypothesis_id: h.wording for h in book.hypotheses},
                              supplements)
    if november_ppo:
        from .november_ppo_verdicts import compare

        model.ppo_verdicts = compare(model, table)
        november_items.append(dict(
            role="table", source=Path("november-ppo-verdicts.csv"), data=model.ppo_verdicts,
        ))
    from ...analysis.results.blind import paired_row_values
    paired_rows = []
    for panel in grid.panels:
        if panel.paired:
            for scope in scopes.values():
                paired_rows.extend(paired_row_values(
                    table["runs"], table["evals"], scope.analysis_scope,
                    panel.paired["twins"], grid.metrics))
    document = _page(tiers.render(model), scopes, keys, title, tiers.render_nav(model),
                     november_ppo=november_ppo)
    document, linked, missing = rewrite_hub_links(document, hub_root, out)
    if missing:
        raise CombinedError("hub link targets missing: " + ", ".join(missing))
    _anchors_resolve(document)

    previous = out / MANIFEST
    page = out / "index.html"
    if page.exists():
        try:
            recorded = json.loads(previous.read_text(encoding="utf-8"))
            owned = {e["path"]: e["sha256"] for e in recorded["outputs"]}
            if recorded.get("schema_version") != SCHEMA or sha256_file(page)[0] != owned.get("index.html"):
                raise ValueError("index.html is not an unchanged combined publication")
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise CombinedError(f"{page}: refusing to overwrite: {error}") from error
    out.mkdir(parents=True, exist_ok=True)
    staged = out / ".index.html.tmp"
    staged.write_text(document, encoding="utf-8")
    root = Path(os.path.commonpath([out, *(folders[s].resolve() for s in folders)]))
    try:
        _validate_page_references(staged, root, linked)
    except ValueError:
        staged.unlink()
        raise
    staged.replace(page)
    paired_path = out / "depth-blind-pairs.csv"
    pd.DataFrame(paired_rows).to_csv(paired_path, index=False)
    extra_outputs = []
    for item in november_items:
        path = out / item["source"]
        if item["role"] == "table":
            pd.DataFrame(item["data"]).to_csv(path, index=False)
        else:
            path.write_text(json.dumps({
                "schema_version": "november-ppo-evidence/v1",
                "run_table_sha256": table_sha, "rows": item["data"],
            }, indent=2) + "\n", encoding="utf-8")
        item["sha256"] = sha256_file(path)[0]
        extra_outputs.append(dict(path=path.name, sha256=item["sha256"]))
    commit, dirty = _identity()
    manifest = dict(
        schema_version=SCHEMA, generated_at=datetime.now(timezone.utc).isoformat(),
        scaldp_commit=commit, scaldp_dirty=dirty, run_table_sha256=table_sha,
        suite_sha256=keys["suite_sha256"],
        hypotheses_sha256=sha256_file(hypotheses)[0],
        inputs=[dict(scope_id=sid, folder=str(folders[sid].resolve()),
                     manifest_sha256=sha256_file(folders[sid] / "manifest.json")[0],
                     scope_sha256=s.manifest["scope_sha256"], scaldp_commit=s.manifest.get("scaldp_commit"),
                     side_columns=s.sources) for sid, s in scopes.items()],
        cells=[dict(id=c["id"], arm=c.get("arm"), state=c["state"], verdict=c.get("verdict"), reason=c["reason"],
                    **({"pairs": c["twins"]} if c["state"] == "descriptive" else {}),
                    **({"terrain": [dict(condition=h["condition"], word=h["word"], estimate=h["estimate"],
                                         ci95_low=h["low"], ci95_high=h["high"]) for h in c["headline"]]}
                       if c.get("arm") else {}))
               for c in model.cells],
        runs=len(model.run_cards),
        supplements={sid: [dict(path=str(item["source"]), sha256=item["sha256"]) for item in items]
                     for sid, items in supplements.items()},
        outputs=[dict(path="index.html", sha256=sha256_file(page)[0]),
                 dict(path=paired_path.name, sha256=sha256_file(paired_path)[0]), *extra_outputs],
    )
    previous.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", required=True, type=Path)
    parser.add_argument("--no-slopes", required=True, type=Path)
    parser.add_argument("--run-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--hypotheses", type=Path, default=DEFAULT_HYPOTHESES)
    parser.add_argument("--scopes-dir", type=Path, default=DEFAULT_SCOPES)
    parser.add_argument("--data-root", type=Path, default=ROOT,
                        help="checkout whose logs/ holds supplement sources (default: this one)")
    parser.add_argument("--hub-root", type=Path, default=None,
                        help="root for hub: links and contrast-table sources (default: this checkout's parent)")
    parser.add_argument("--november-ppo", action="store_true",
                        help="include the descriptive November PPO supplement")
    args = parser.parse_args(argv)
    try:
        manifest = publish_combined(args.full, args.no_slopes, args.run_table, args.out,
                                    hypotheses=args.hypotheses, scopes_dir=args.scopes_dir,
                                    data_root=args.data_root, hub_root=args.hub_root,
                                    november_ppo=args.november_ppo)
    except (OSError, ValueError) as error:
        parser.exit(2, f"combined: {error}\n")
    print(json.dumps({"out": str(args.out), "runs": manifest["runs"],
                      "cells": {c["id"]: c["verdict"] or c["state"] for c in manifest["cells"]}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
