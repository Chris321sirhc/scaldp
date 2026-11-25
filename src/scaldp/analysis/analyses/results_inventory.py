"""Run inventory and owner-history tables for the results pipeline.

Historical values remain owned by scaldp's dated reports and registers. The
10-27 collection supplies source pointers and exact regression targets.
The historical run register is a dated snapshot: its line numbers are from
the inventory at collection time, not from the regenerated inventory.
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any

from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload
from ..errors import RequestError
from ..results.table import corrected_evals, scoped, table_inputs

COLLECTION = "2026-10-27-results-collection"
ARTIFACTS = (
    "run-inventory",
    "historical-critical-results",
    "historical-milestones",
    "historical-owner-values",
    "historical-result-tables",
    "historical-run-register",
    "selected-experts",
    "other-results",
    "owner-results",
    "catalogue-map",
    "input-proof",
)
OWNER_RESULTS = Path("configs/results/owner-results.yaml")
OWNER_RESULT_COLUMNS = ("id", "group", "thesis", "result", "ours", "reference", "gap", "status",
                        "reading", "scope", "source")


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            {key: (value if value != "" else None) for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]


def _baseline() -> Path:
    root = os.environ.get("SCALDP_RESULTS_BASELINE")
    if not root:
        raise RequestError("results_inventory needs SCALDP_RESULTS_BASELINE to read owner-source indexes")
    root_path = Path(root)
    path = root_path / COLLECTION
    if not path.is_dir() and (root_path / "run-inventory.csv").is_file():
        path = root_path
    if not path.is_dir():
        raise RequestError(f"results_inventory source collection is missing: {path}")
    return path


def _owner_root(ctx: AnalysisContext) -> Path:
    value = Path(ctx.parameters.get("owner_root", "docs"))
    if not value.is_absolute():
        value = Path.cwd() / value
    # owner_root is the docs directory; source references use repo-relative
    # scaldp/docs/... or docs/... spellings.
    return value.resolve()


def _resolve_owner(owner_root: Path, source: str) -> tuple[Path, str | None]:
    file_part, separator, suffix = source.partition(":")
    candidates = []
    if file_part.startswith("scaldp/"):
        candidates.append(owner_root.parent / file_part.removeprefix("scaldp/"))
    elif file_part.startswith("docs/"):
        candidates.append(owner_root.parent / file_part)
    else:
        candidates.append(owner_root / file_part)
        candidates.append(owner_root.parent / file_part)
    path = next((p.resolve() for p in candidates if p.is_file()), None)
    if path is None:
        raise RequestError(f"owner source moved or missing: {file_part}")
    return path, suffix if separator else None


def _source_line(source: str, owner_root: Path) -> tuple[str, str]:
    path, suffix = _resolve_owner(owner_root, source)
    if not suffix or not suffix.isdigit():
        raise RequestError(f"owner source needs a line number: {source}")
    lines = path.read_text(encoding="utf-8").splitlines()
    number = int(suffix)
    if number < 1 or number > len(lines):
        raise RequestError(f"owner source moved: {source} (file has {len(lines)} lines)")
    return path.as_posix(), lines[number - 1]


def owner_results(owner_root: Path, path: Path = OWNER_RESULTS) -> list[dict[str, Any]]:
    """Declared owner verdicts (configs/results/owner-results.yaml), checked against their lines.

    Each row names one owner line by `path:line`; every `check` string must occur on
    that line once HTML tags are stripped, so a moved or edited owner row refuses the
    publication instead of carrying a stale transcription.
    """
    import yaml

    if not path.is_absolute():
        path = owner_root.parent / path
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "results-owner-results/v1":
        raise RequestError(f"{path}: schema_version must be results-owner-results/v1")
    rows, seen = [], set()
    for raw in data.get("rows") or []:
        missing = [k for k in (*OWNER_RESULT_COLUMNS, "check") if k not in raw]
        if missing:
            raise RequestError(f"{path}: owner-results row {raw.get('id')!r} lacks {missing}")
        if raw["id"] in seen:
            raise RequestError(f"{path}: duplicate owner-results id {raw['id']!r}")
        seen.add(raw["id"])
        _, line = _source_line(raw["source"], owner_root)
        text = " ".join(re.sub(r"<[^>]+>", " ", line).split())
        absent = [c for c in raw["check"] if str(c) not in text]
        if absent:
            raise RequestError(f"owner-results {raw['id']}: {raw['source']} no longer carries {absent}")
        rows.append({k: str(raw[k]) for k in OWNER_RESULT_COLUMNS})
    return rows


def _owner_path(owner_root: Path, source: str) -> Path:
    path, _ = _resolve_owner(owner_root, source)
    return path


def _json_leaves(value: Any, pointer: str = "$") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        return [leaf for key, item in value.items() for leaf in _json_leaves(item, f"{pointer}.{key}")]
    if isinstance(value, list):
        return [leaf for index, item in enumerate(value) for leaf in _json_leaves(item, f"{pointer}[{index}]")]
    return [(pointer, value)]


def _historical_outputs(baseline: Path, owner_root: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    critical = []
    for row in _csv(baseline / "historical-critical-results.csv"):
        source_path, line = _source_line(row["source"], owner_root)
        # The register is the authority. Parse the card and field from the
        # pointed line while retaining wrapped prose in the source row.
        m = re.match(r"- \*\*(.+?):\*\*\s*(.*)", line)
        if not m:
            raise RequestError(f"historical critical-result owner row changed: {row['source']}")
        lines = Path(source_path).read_text(encoding="utf-8").splitlines()
        number = int(row["source"].rsplit(":", 1)[1])
        value = m.group(2)
        for continuation in lines[number:]:
            if not continuation.startswith("  "):
                break
            value += " " + continuation.strip()
        critical.append({"card": row["card"], "field": m.group(1), "value": value, "source": row["source"]})
    out["historical-critical-results"] = critical

    milestones = []
    for row in _csv(baseline / "historical-milestones.csv"):
        _, line = _source_line(row["source"], owner_root)
        milestones.append({"owner_row": line, "source": row["source"]})
    out["historical-milestones"] = milestones

    owner_values = []
    sources = sorted({row["source"] for row in _csv(baseline / "historical-owner-values.csv")})
    for source in sources:
        path = _owner_path(owner_root, source)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key, value in _json_leaves(payload):
            owner_values.append({"source": source, "key": key, "value": None if value is None else json.dumps(value),
                                 "scope": "historical owner value; no protocol harmonization; waves spawn caveat"})
    out["historical-owner-values"] = owner_values

    tables = []
    for row in _csv(baseline / "historical-result-tables.csv"):
        _, line = _source_line(row["source"], owner_root)
        tables.append({"report": row["report"], "owner_row": line, "source": row["source"], "scope": row["scope"]})
    out["historical-result-tables"] = tables

    # The generated inventory can reorder or lose paths as the log tree changes.
    # Replaying its old line offsets against today's inventory can cite another run.
    out["historical-run-register"] = _csv(baseline / "historical-run-register.csv")

    experts_path = owner_root / "reports/2026-10-18-go2-fwdscan-experts/selection-partial.json"
    if not experts_path.is_file():
        raise RequestError(f"owner source moved or missing: {experts_path}")
    selected = json.loads(experts_path.read_text(encoding="utf-8"))["selected_experts"]
    selected_index = _csv(baseline / "selected-experts.csv")
    out["selected-experts"] = [
        {"family": row["family"], "seed": row["seed"], "return_mean": row["return_mean"],
         "checkpoint": row["checkpoint"], "sha256": row["sha256"],
         "protocol": selected_index[i]["protocol"], "source": selected_index[i]["source"]}
        for i, row in enumerate(selected)
    ]
    old_teachers = json.loads((owner_root.parent / "configs/go2_teachers/artifacts.json").read_text(encoding="utf-8"))["specialists"]
    old_inventory = [
        {"run_id": row["training_run"]["run_name"], "family": f"PPO {family}", "arm": "expert",
         "weight": None, "seed": row["seed"], "scan": "older standard", "status": "final-evaluated",
         "reason": "historical selection protocol; clipping/divergence caveats retained in owner manifest; superseded teacher",
         "source": f"scaldp/configs/go2_teachers/artifacts.json:specialists.{family}"}
        for family, row in old_teachers.items()
    ]
    kisski_path = owner_root / "reports/2026-10-19-go2-fwdscan-experts-kisski/production-runs.json"
    kisski = json.loads(kisski_path.read_text(encoding="utf-8"))["cells"]
    duplicate_inventory = [
        {"run_id": row["rendered_run_name"], "family": f"PPO {row['task']}", "arm": "expert duplicate",
         "weight": None, "seed": row["seed"], "scan": "forward KISSKI", "status": "training only",
         "reason": "submission snapshot; production outcome not verified by this report",
         "source": f"scaldp/docs/reports/2026-10-19-go2-fwdscan-experts-kisski/production-runs.json:cells[{i}]"}
        for i, row in enumerate(kisski)
    ]
    out["inventory-supplement"] = old_inventory + duplicate_inventory
    return out


def _input_proof(st: Any, evals: Any) -> list[dict[str, Any]]:
    keep = ["run_id", "transitions", "condition", "terrain_row", "checkpoint_sha256", "summary_sha256",
            "source", "correction", "condition_fingerprint"]
    present = [key for key in keep if key in evals.columns]
    frame = evals[present].drop_duplicates(subset=["run_id", "transitions", "condition", "terrain_row"])
    rows = []
    for record in frame.to_dict("records"):
        row = {key: _plain(record.get(key)) for key in keep}
        row.update(admission="admitted", reason=None)
        row["scope_id"] = st.scope.scope_id
        rows.append(row)

    # The run-table reader owns admission. Refusal identity is checkpoint
    # scoped; base-source failures are superseded only when a correction at
    # that checkpoint was admitted. Refusals have no condition or row.
    run_ids = set(st.runs["run_id"])
    correction_points = {
        (row["run_id"], int(row["transitions"]))
        for row in frame.to_dict("records")
        if _plain(row.get("correction")) is not None
    }
    for refusal in evals.attrs.get("refusals", []):
        if refusal.get("run_id") not in run_ids or refusal.get("transitions") is None:
            continue
        source = refusal.get("source")
        point = (refusal["run_id"], int(refusal["transitions"]))
        base_refusal = not str(source).endswith("/rescore")
        admission = "superseded" if base_refusal and point in correction_points else "refused"
        row = {key: None for key in keep}
        row.update(
            run_id=refusal["run_id"], transitions=int(refusal["transitions"]), source=source,
            admission=admission, reason=refusal.get("reason"), scope_id=st.scope.scope_id,
        )
        rows.append(row)

    for dropped in evals.attrs.get("uncorrected_dropped", []):
        row = {key: None for key in keep}
        row.update(
            run_id=dropped["run_id"], transitions=int(dropped["transitions"]),
            condition=dropped["condition"], terrain_row=int(dropped["terrain_row"]),
            admission="uncorrected_dropped",
            reason="required correction is absent or does not match the scoped correction",
            scope_id=st.scope.scope_id,
        )
        rows.append(row)
    rows.sort(key=lambda r: (r["run_id"], r["transitions"], str(r["condition"]), str(r["terrain_row"]), str(r["source"])))
    return rows


def _plain(value: Any) -> Any:
    if pd_isna(value):
        return None
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def pd_isna(value: Any) -> bool:
    try:
        import pandas as pd
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    baseline = _baseline()
    owner_root = _owner_root(ctx)
    output = AnalysisOutput(analysis="results_inventory")

    runs = st.runs.copy()
    records = []
    active_runs = runs.loc[runs["cohort"].isin(("final-42", "h1a-72", "fwdscan-experts"))]
    expert_doc = owner_root / "reports/2026-10-18-go2-fwdscan-experts/production-runs.json"
    expert_rows = json.loads(expert_doc.read_text(encoding="utf-8"))["runs"]
    experts_by_name = {row["run_name"]: (i, row) for i, row in enumerate(expert_rows)}
    for row in active_runs.to_dict("records"):
        if row["cohort"] == "fwdscan-experts":
            index, owner_row = experts_by_name[row["run_id"]]
            family = f"PPO {owner_row['family']}"
            status = "failed" if owner_row["state"] == "FAILED" else "final-evaluated" if owner_row.get("selection_state") == "COMPLETED" else "training only"
            reason = f"historical selection protocol; waves spawn caveat; not final-suite teacher reference; {owner_row['state']}"
            source = f"scaldp/docs/reports/2026-10-18-go2-fwdscan-experts/production-runs.json:runs[{index}]"
        else:
            family = row.get("student")
            status = "final-evaluated"
            reason = "stairs/slopes/rough verified; mixed/waves corrected (correction-campaign harvest)" if row.get("student") == "trudi" else "stairs/slopes/rough verified; mixed/waves corrected"
            source = f"planning/reports/2026-10-27-results-collection/pipeline/readiness/canonical-analysis-manifest.json:runs[id={row['run_id']}]"
        if row["cohort"] == "h1a-72":
            status = row.get("evaluation_status", "no_source")
            reason = f"H1a singleton {row['train_terrain']}; owner-reader admission: {status}"
            source = row["source_path"]
        records.append({
            "run_id": row["run_id"],
            "family": family,
            "arm": row.get("arm") if row["cohort"] in ("final-42", "h1a-72") else "expert",
            "weight": row.get("lambda") if row["cohort"] in ("final-42", "h1a-72") else None,
            "seed": row.get("seed"), "scan": "depth" if row["cohort"] in ("final-42", "h1a-72") else "forward",
            "status": status, "reason": reason, "source": source,
        })
    historical = _historical_outputs(baseline, owner_root)
    records.extend(historical["inventory-supplement"])
    out_tables = {
        "run-inventory": records,
        **historical,
        "other-results": _csv(baseline / "other-results.csv"),
        "owner-results": owner_results(owner_root, Path(ctx.parameters.get("owner_results_file", OWNER_RESULTS))),
        "catalogue-map": _csv(baseline / "catalogue-map.csv"),
        "input-proof": _input_proof(st, corrected_evals(st)),
    }
    for artifact_id in ARTIFACTS:
        rows = out_tables[artifact_id]
        for row in rows:
            row.pop("scope_id", None)
            row["scope_id"] = st.scope.scope_id
        payload = table_payload(
            ctx=ctx, analysis="results_inventory", run_id=None, frames=[],
            run_ids=sorted(r["run_id"] for r in records if r.get("run_id")),
            metadata={"rows": rows, "scope_id": st.scope.scope_id},
            inputs=table_inputs(st),
        )
        output.tables.append(TableArtifact(artifact_id, payload, rows))
    output.metadata["artifact_rows"] = {name: len(out_tables[name]) for name in ARTIFACTS}
    return output
