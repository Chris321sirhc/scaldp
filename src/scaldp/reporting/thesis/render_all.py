"""Campaigns or published results in, registered thesis exports out, with an index.

`render()` builds the runs manifest, then calls the shipped runner
(`build_analysis_bundle`) once per registered analysis the plan cut needs, so
every artifact keeps registry validation, output preflight, provenance
sidecars and the runner's exit codes. Each analysis gets its own bundle root
`<out>/<analysis>/` and a per-analysis manifest holding only the runs and
sources it reads (a training figure never opens a managed grid).

`<out>/thesis-figure-index.json` (thesis-figure-index/v1) maps every register
id in the cut to its state, artifacts (relative path + sha256), runs, request
hash and code commit. Ids that cannot be built say why; nothing is dropped.

With `synthetic=True` every id the real pass could not render is rendered
again from a seeded synthetic campaign (`synthetic.write_campaign`) under
`<out>/synthetic/`, with the SYNTHETIC watermark (`placeholders.watermarking`).
Ids without an analysis get a placeholder card. Every rendered id is then
copied to `<out>/by-id/<ID>.*`, the stable names LaTeX reads (H-E154).

Published ids (`kind="published"`, `published_figures.py`) read one results scope
folder (`--results`), every file checked against its manifest hash; no campaign
is required. Method ids (`kind="method"`, `method_figures.py`) read no runs. They render in every
mode, from the `--constants` record (`scripts/thesis_constants.py`) when they need
one, and are never watermarked: their numbers are the code's, not a campaign's.

F14 (`kind="repro"`, `repro_figure.py`) reads the pinned DMC parity run set
(`configs/results/f14-repro-run-set.json`) from the paper-repro directory
(`--repro`); every record is checked against its manifest hash, and any mismatch
or missing record is an error, never a substitute.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scaldp.analysis import registry
from scaldp.analysis.export import write_json
from scaldp.analysis.provenance import code_state
from scaldp.analysis.request import AnalysisRequest
from scaldp.analysis.runner import build_analysis_bundle
from scaldp.analysis.selector import load_manifest

from . import (
    FIGURE_INDEX_SCHEMA,
    figures_plan,
    method_figures,
    placeholders,
    published_figures,
    protocol_table,
    repro_figure,
    runs_manifest,
)

INDEX_NAME = "thesis-figure-index.json"
MANIFESTS_DIR = "manifests"
GENERATED_DIR = "generated"
SYNTHETIC_DIR = "synthetic"


@dataclass
class Inputs:
    campaigns: list[Path]
    out: Path
    cut: str = "all"
    receipts: list[Path] = field(default_factory=list)
    campaign_env: Path | None = None
    suite: Path | None = None
    config_root: Path | None = None
    parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    renders: Path | None = None
    synthetic: bool = False  # fill every id the real pass could not render
    synthetic_seed: int = 0
    only: frozenset[str] | None = None  # restrict the plan to these register ids
    constants: Path | None = None  # thesis-constants/v1 record for the method ids
    results: Path | None = None  # one published results scope (manifest.json inside)
    action_probes: Path | None = None  # SHA-256-verified F13 harvest directory
    repro: Path | None = None  # paper-repro directory holding F14's pinned run set


def runs_dir_of(campaign: Path) -> Path:
    return campaign / "runs" if (campaign / "runs").is_dir() else campaign


def _collect(
    inputs: Inputs,
) -> tuple[list[runs_manifest.CampaignRun], list[dict[str, str]]]:
    runs: list[runs_manifest.CampaignRun] = []
    excluded: list[dict[str, str]] = []
    for campaign in inputs.campaigns:
        built = runs_manifest.build(
            runs_dir_of(campaign), receipts=inputs.receipts, renders=inputs.renders
        )
        runs.extend(built.runs)
        excluded.extend({"campaign": str(campaign), **item} for item in built.excluded)
    ids = [run.record["id"] for run in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("two campaigns hold runs with the same name")
    return runs, excluded


def _matches(source_id: str, wanted: str) -> bool:
    """Exact id, or a prefix family such as `stills` -> `stills-<manifest>`."""
    return source_id == wanted or source_id.startswith(wanted + "-")


def _analysis_manifest(
    runs: list[runs_manifest.CampaignRun],
    sources: tuple[str, ...],
    input_roots: dict[str, str],
) -> dict[str, Any]:
    """Runs carrying every wanted source, each reduced to just those sources."""
    records = []
    for run in runs:
        picked = [
            source
            for source in run.record["sources"]
            if not sources or any(_matches(source["id"], wanted) for wanted in sources)
        ]
        if all(any(_matches(s["id"], wanted) for s in picked) for wanted in sources):
            records.append({**run.record, "sources": picked})
    used = {s.get("input_root") for record in records for s in record["sources"]}
    roots = {name: path for name, path in input_roots.items() if name in used}
    return {"schema_version": "analysis-runs/v1", "runs": records, "input_roots": roots}


def _entry_base(entry: figures_plan.PlanEntry) -> dict[str, Any]:
    return {
        "register_id": entry.register_id,
        "title": entry.title,
        "venue": entry.venue,
        "analysis": entry.analysis,
    }


def _run_analysis(
    name: str,
    sources: tuple[str, ...],
    runs: list[runs_manifest.CampaignRun],
    inputs: Inputs,
) -> dict[str, Any]:
    roots = {runs_manifest.RENDERS_ROOT: str(inputs.renders)} if inputs.renders else {}
    manifest = _analysis_manifest(runs, sources, roots)
    if not manifest["runs"]:
        notes = sorted({note for run in runs for note in run.notes})
        return {
            "state": "unavailable",
            "reason": f"no admitted run carries source(s) {', '.join(sources)}",
            "notes": notes,
        }
    manifest_path = inputs.out / MANIFESTS_DIR / f"{name}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)
    request = AnalysisRequest(
        analyses=[name],
        selector=load_manifest(manifest_path),
        output_dir=inputs.out / name,
        parameters={name: inputs.parameters[name]} if name in inputs.parameters else {},
    )
    result = build_analysis_bundle(request)
    bundle = result.bundle
    status = next(
        (item for item in bundle.get("analyses", []) if item["name"] == name), {}
    )
    artifacts = [
        {
            "relative_path": f"{name}/{artifact['relative_path']}",
            "artifact_id": artifact["artifact_id"],
            "media": artifact["media"],
            "sha256": artifact.get("sha256"),
            "status": artifact["status"],
        }
        for artifact in bundle.get("artifacts", [])
    ]
    state = (
        "rendered"
        if result.exit_code == 0 and status.get("status") == "available"
        else ("error" if result.exit_code == 2 else "unavailable")
    )
    return {
        "state": state,
        "reason": status.get("reason"),
        "exit_code": result.exit_code,
        "request_hash": bundle.get("request_hash"),
        "bundle": f"{name}/analyses.json",
        "runs": [record["id"] for record in manifest["runs"]],
        "labels": [record["label"] for record in manifest["runs"]],
        "artifacts": artifacts,
        "warnings": bundle.get("warnings", []),
    }


def _owned(result: dict[str, Any], entry: figures_plan.PlanEntry) -> dict[str, Any]:
    """The analysis result narrowed to the artifacts this register id owns.

    An entry whose required figure did not render is unavailable, with reason."""
    if not entry.artifacts or result.get("state") != "rendered":
        return dict(result)
    owned = [a for a in result["artifacts"] if a["artifact_id"] in entry.artifacts]
    narrowed = {**result, "artifacts": owned}
    rendered = {a["artifact_id"] for a in owned if a["media"] in ("png", "svg")}
    missing = [figure for figure in entry.figures if figure not in rendered]
    if missing:
        narrowed.update(
            state="unavailable",
            reason=f"no {', '.join(missing)} rendered: its inputs are missing "
            "(see the analysis warnings)",
        )
    return narrowed


def _run_generator(entry: figures_plan.PlanEntry, inputs: Inputs) -> dict[str, Any]:
    if entry.register_id != "T5":
        return {"state": "not_built", "reason": f"no generator for {entry.register_id}"}
    if (
        inputs.campaign_env is None
        or inputs.suite is None
        or inputs.config_root is None
    ):
        return {"state": "unavailable", "reason": "T5 needs --campaign-env and --suite"}
    out_dir = inputs.out / GENERATED_DIR / "T5"
    written = protocol_table.write(
        inputs.campaign_env, inputs.suite, inputs.config_root, out_dir
    )
    from scaldp.analysis.hashing import sha256_file

    return {
        "state": "rendered",
        "reason": None,
        "rows": written["rows"],
        "inputs": written["inputs"],
        "artifacts": [
            {
                "relative_path": path.relative_to(inputs.out).as_posix(),
                "artifact_id": "protocol-map",
                "media": path.suffix.lstrip("."),
                "sha256": sha256_file(path)[0],
                "status": "available",
            }
            for path in written["files"]
        ],
    }


def _run_method(entry: figures_plan.PlanEntry, inputs: Inputs) -> dict[str, Any]:
    """A figure from code constants: the --constants record in, files out."""
    from scaldp.analysis.hashing import sha256_file

    record, sources = None, []
    if entry.constants is not None:
        if inputs.constants is None:
            return {
                "state": "unavailable",
                "reason": f"{entry.register_id} needs --constants "
                "(python scripts/thesis_constants.py --out <file>)",
            }
        record = json.loads(inputs.constants.read_text(encoding="utf-8"))
        sources = [
            {"path": str(inputs.constants), "sha256": sha256_file(inputs.constants)[0]},
            *record.get("sources", []),
        ]
    out_dir = inputs.out / GENERATED_DIR / entry.register_id
    files = method_figures.render(entry.register_id, record, out_dir)
    return {
        "state": "rendered",
        "reason": None,
        "inputs": sources,
        "artifacts": [
            {
                "relative_path": path.relative_to(inputs.out).as_posix(),
                "artifact_id": "data" if path.suffix == ".csv" else "figure",
                "media": path.suffix.lstrip("."),
                "sha256": sha256_file(path)[0],
                "status": "available",
            }
            for path in files
        ],
    }


def _run_published(entry: figures_plan.PlanEntry, inputs: Inputs) -> dict[str, Any]:
    """A figure from a published results scope: manifest-verified CSVs in, files out."""
    if inputs.results is None:
        return {
            "state": "unavailable",
            "reason": f"{entry.register_id} needs --results <published scope folder>",
        }
    try:
        out_dir = inputs.out / GENERATED_DIR / entry.register_id
        if entry.register_id in {"F26", "T7", "T9"}:
            from . import blind_exports
            results = blind_exports.TieredResults(inputs.results)
            if entry.register_id == "T9":
                from . import november_ppo_table
                files = november_ppo_table.render(entry.register_id, results, out_dir)
            else:
                files = blind_exports.render(entry.register_id, results, out_dir)
            return _rendered(results.provenance(), files, inputs.out)
        results = published_figures.PublishedResults(inputs.results)
        if entry.register_id in {"T1", "T2", "T3", "T4", "T8", "T10"}:
            from . import table_layouts
            files = table_layouts.render(entry.register_id, results, out_dir)
        else:
            files = published_figures.render(entry.register_id, results, out_dir)
    except (published_figures.PublishedInputError, published_figures.CheckFailed) as error:
        return {"state": "error", "reason": str(error)}
    return _rendered(results.provenance(), files, inputs.out)


def _run_repro(entry: figures_plan.PlanEntry, inputs: Inputs) -> dict[str, Any]:
    """F14 from the pinned run set: manifest-verified eval records in, files out."""
    from scaldp.resources import source_root

    if inputs.repro is None:
        return {
            "state": "unavailable",
            "reason": f"{entry.register_id} needs --repro <paper-repro directory>",
        }
    root = inputs.config_root or source_root()
    try:
        run_set = repro_figure.ReproRunSet(
            root / repro_figure.MANIFEST_PATH, inputs.repro, root
        )
        out_dir = inputs.out / GENERATED_DIR / entry.register_id
        files = repro_figure.render(run_set, out_dir)
    except (published_figures.PublishedInputError, published_figures.CheckFailed) as error:
        return {"state": "error", "reason": str(error)}
    return _rendered(run_set.provenance(), files, inputs.out)


def _rendered(provenance: dict[str, Any], files: list[Path], out: Path) -> dict[str, Any]:
    from scaldp.analysis.hashing import sha256_file

    return {
        "state": "rendered",
        "reason": None,
        "inputs": provenance,
        "artifacts": [
            {
                "relative_path": path.relative_to(out).as_posix(),
                "artifact_id": {".csv": "data", ".json": "checks"}.get(path.suffix, "figure"),
                "media": path.suffix.lstrip("."),
                "sha256": sha256_file(path)[0],
                "status": "available",
            }
            for path in files
        ],
    }


def _run_action_probes(entry: figures_plan.PlanEntry, inputs: Inputs) -> dict[str, Any]:
    from scaldp.analysis.errors import AnalysisError
    from scaldp.analysis.hashing import sha256_file
    from scaldp.resources import source_root
    from . import action_probe_figures

    if inputs.action_probes is None:
        return {"state": "unavailable", "reason": "F13 needs --action-probes <harvest folder>"}
    root = inputs.config_root or source_root(require_running=True)
    pins = root / "eval/configs/action-probe/harvest-8752332.json"
    try:
        files, provenance = action_probe_figures.render(
            inputs.action_probes, pins, inputs.out / GENERATED_DIR / entry.register_id)
    except (ValueError, OSError, KeyError, AnalysisError) as error:
        return {"state": "error", "reason": str(error)}
    return {
        "state": "rendered", "reason": None, "inputs": provenance,
        "artifacts": [
            {"relative_path": path.relative_to(inputs.out).as_posix(),
             "artifact_id": "checks" if path.suffix == ".json" else "figure",
             "media": path.suffix.lstrip("."), "sha256": sha256_file(path)[0],
             "status": "available"} for path in files
        ],
    }


_REAL_INPUT_KINDS = {"method": _run_method, "published": _run_published, "repro": _run_repro,
                     "action_probe": _run_action_probes}


def _render_entries(
    inputs: Inputs, plan: list[figures_plan.PlanEntry]
) -> tuple[list[runs_manifest.CampaignRun], list[dict[str, str]], list[dict[str, Any]]]:
    """The real pass: runs manifest, then every plan entry in order."""
    runs, excluded = _collect(inputs)
    full = {
        "schema_version": "analysis-runs/v1",
        "runs": [run.record for run in runs],
        "input_roots": {},
        "excluded": excluded,
        "notes": {run.record["id"]: run.notes for run in runs if run.notes},
    }
    write_json(inputs.out / runs_manifest.MANIFEST_NAME, full)

    done: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    index_entries = []
    for entry in plan:
        record = _entry_base(entry)
        if entry.kind == "blocked":
            record.update(state="blocked", reason=entry.blocked_reason)
        elif entry.kind == "generator":
            record.update(_run_generator(entry, inputs))
        elif entry.kind in _REAL_INPUT_KINDS:
            record.update(_REAL_INPUT_KINDS[entry.kind](entry, inputs))
        elif entry.analysis not in registry.REGISTRY:
            record.update(
                state="not_built",
                reason=f"analysis {entry.analysis!r} is not registered yet",
            )
        else:
            key = (entry.analysis, entry.sources)
            if key not in done:
                done[key] = _run_analysis(entry.analysis, entry.sources, runs, inputs)
            record.update(_owned(done[key], entry))
        index_entries.append(record)
    return runs, excluded, index_entries


def _placeholder(record: dict[str, Any], reason: str, out: Path) -> dict[str, Any]:
    """A card (figure ids) or a one-row table (table ids) naming the absence."""
    register_id = record["register_id"]
    folder = out / SYNTHETIC_DIR / placeholders.PLACEHOLDER_DIR
    if placeholders.is_table(register_id):
        path = placeholders.placeholder_table(
            register_id, record["title"], reason, folder / f"{register_id}.csv"
        )
    else:
        path = placeholders.placeholder_figure(
            register_id, record["title"], reason, folder / f"{register_id}.png"
        )
    from scaldp.analysis.hashing import sha256_file

    return {
        "state": "placeholder",
        "artifacts": [
            {
                "relative_path": path.relative_to(out).as_posix(),
                "artifact_id": "placeholder",
                "media": path.suffix.lstrip("."),
                "sha256": sha256_file(path)[0],
                "status": "available",
            }
        ],
    }


def _synthetic_pass(
    inputs: Inputs, gaps: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Render the gap ids from a seeded synthetic campaign; register id -> record."""
    from . import synthetic

    root = inputs.out / SYNTHETIC_DIR
    campaign = synthetic.write_campaign(root / "inputs", seed=inputs.synthetic_seed)
    sub = Inputs(
        campaigns=[campaign.campaign],
        out=root,
        cut=inputs.cut,
        receipts=list(campaign.receipts),
        campaign_env=campaign.campaign_env,
        suite=campaign.suite,
        config_root=inputs.config_root,
        parameters={
            "threshold_crossings": {"reference_file": str(campaign.reference_return)}
        },
        renders=campaign.renders,
        only=frozenset(record["register_id"] for record in gaps),
    )
    by_id: dict[str, dict[str, Any]] = {}
    with placeholders.watermarking():
        sub_index, _ = render(sub)
        fakes = {item["register_id"]: item for item in sub_index["figures"]}
        for real in gaps:
            fake = fakes[real["register_id"]]
            record = {
                **_entry_base(figures_plan.by_id(real["register_id"])),
                "synthetic": True,
                "real_state": real["state"],
                "real_reason": real.get("reason"),
            }
            if fake["state"] == "rendered":
                record.update(
                    {
                        key: value
                        for key, value in fake.items()
                        if key not in ("register_id", "title", "venue", "analysis", "synthetic")
                    }
                )
                record["artifacts"] = [
                    {**a, "relative_path": f"{SYNTHETIC_DIR}/{a['relative_path']}"}
                    for a in fake.get("artifacts", [])
                ]
                record["state"] = "synthetic"
            else:
                # The plan's own reason (blocked, not built) beats "no campaign given".
                why = fake.get("reason") or real.get("reason") or "no analysis yet"
                record.update(_placeholder(record, why, inputs.out))
                record["synthetic_reason"] = fake.get("reason")
            by_id[real["register_id"]] = record
    return by_id


def render(inputs: Inputs) -> tuple[dict[str, Any], int]:
    """Regenerate the cut; returns (index, exit code: 0 ok, 1 unavailable, 2 error).

    In synthetic mode the exit code is 0 once every id has a by-id file; a real
    pass error still gives 2."""
    inputs.out.mkdir(parents=True, exist_ok=True)
    plan = figures_plan.entries(inputs.cut)
    if inputs.only is not None:
        plan = [entry for entry in plan if entry.register_id in inputs.only]
    if inputs.campaigns or inputs.action_probes is not None or inputs.results is not None:
        runs, excluded, index_entries = _render_entries(inputs, plan)
    elif inputs.synthetic:
        runs, excluded = [], []
        index_entries = [
            {**_entry_base(entry), **_REAL_INPUT_KINDS[entry.kind](entry, inputs)}
            if entry.kind in _REAL_INPUT_KINDS
            else {
                **_entry_base(entry),
                "state": "unavailable",
                "reason": "no campaign given",
            }
            for entry in plan
        ]
    else:
        raise ValueError("render needs a campaign, action probes or published results unless synthetic=True")
    real_error = any(item["state"] == "error" for item in index_entries)

    if inputs.synthetic:
        gaps = [item for item in index_entries if item["state"] != "rendered"]
        filled = _synthetic_pass(inputs, gaps) if gaps else {}
        index_entries = [
            filled.get(item["register_id"], {**item, "synthetic": False})
            for item in index_entries
        ]
    for item in index_entries:
        item.setdefault("synthetic", False)
        # Real renders write the same by-id names, so LaTeX never changes.
        item["by_id"] = placeholders.export_by_id(item, inputs.out)

    synthetic_count = sum(1 for item in index_entries if item.get("synthetic"))
    index = {
        "schema_version": FIGURE_INDEX_SCHEMA,
        "cut": inputs.cut,
        "mode": (
            "real"
            if not synthetic_count
            else ("synthetic" if synthetic_count == len(index_entries) else "mixed")
        ),
        "code_state": code_state(),
        "campaigns": [str(path) for path in inputs.campaigns],
        "runs": [
            {
                "id": run.record["id"],
                "label": run.record["label"],
                "cell": run.cell,
                "source_commit": run.record.get("source_commit"),
                "gpu": run.record.get("gpu"),
                "sources": [source["id"] for source in run.record["sources"]],
                "notes": run.notes,
            }
            for run in runs
        ],
        "excluded": excluded,
        "figures": index_entries,
    }
    write_json(inputs.out / INDEX_NAME, index)
    if inputs.synthetic:
        missing = [item for item in index_entries if not item["by_id"]]
        exit_code = 2 if real_error else (1 if missing else 0)
        return index, exit_code
    states = [item["state"] for item in index_entries]
    exit_code = 2 if "error" in states else (1 if "unavailable" in states else 0)
    return index, exit_code


def summary_lines(index: dict[str, Any]) -> list[str]:
    lines = []
    for item in index["figures"]:
        count = len(
            [a for a in item.get("artifacts", []) if a.get("status") == "available"]
        )
        why = item.get("real_reason") or item.get("reason")
        reason = f" ({why})" if why and item["state"] != "rendered" else ""
        lines.append(
            f"{item['register_id']:<4} {item['state']:<11} {count:>2} artifact(s){reason}"
        )
    for item in index["excluded"]:
        lines.append(f"excluded {item['run']}: {item['reason']}")
    return lines


def load_index(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
