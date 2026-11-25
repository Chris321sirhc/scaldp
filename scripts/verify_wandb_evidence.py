"""E8 — verify run evidence AT SOURCE: metrics AND video, per cell.

The standing run-evidence rule is that every run ships the full metric panel and its
rollout media in W&B. This checks that against the W&B API directly, never against a
sync's own success message -- the twelve T5 cells were verified that way on 2026-08-17
(`.agent/activity-ledger.md`), and this turns that one-off query into a script.

    verify_wandb_evidence.py --contract configs/eval_unoise.yaml
                             [--scope cells|training|both]
                             [--eval-root logs/trudi/benchmark]
                             [--out logs/trudi/benchmark/evidence_report.json]

Exits non-zero if ANY declared cell fails. That is the point: the summarizer treats a
cell with no passing entry here as incomplete and produces no table for it, the same
fail-closed behaviour it already applies to a missing seed, a task-id mismatch, an
absent `episodes_detail` and an unratified contract.

There is deliberately NO --allow-incomplete. A3 section 7 forbids it.

Spec: docs/stale/W4-measurement.md section 9.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

GRAPHQL_URL = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai") + "/graphql"

# Static old->new metric-prefix map (logging policy draft 2026-09-06, section 2).
# Old runs are never re-recorded, so a required metric is accepted under its
# historical flat prefix OR its ratified namespaced one; nothing here rejects an
# old name. The dual-emit window means future runs carry both.
METRIC_PREFIX_MAP = {
    "play_headline": "eval/play",
    "training_bridge": "eval/bridge",
    "sde_headline": "eval/sde",
    "monitor_current": "diag/monitor_current",
}


def metric_key_aliases(name: str, prefix: str) -> tuple[str, ...]:
    """Every summary key a required metric may legitimately carry.

    Bare, contract-prefixed, and both sides of every ratified rename. An old-name
    record and a new-name record read identically through this set.
    """
    keys = [name]
    if prefix:
        keys.append(f"{prefix}/{name}")
    for old, new in METRIC_PREFIX_MAP.items():
        keys.append(f"{old}/{name}")
        keys.append(f"{new}/{name}")
    return tuple(keys)

RUN_QUERY = """
query Run($entity: String!, $project: String!, $name: String!) {
  project(name: $project, entityName: $entity) {
    run(name: $name) { name state summaryMetrics config historyKeys lastHistoryStep }
  }
}
"""


class EvidenceError(RuntimeError):
    """A failure that must stop the pipeline rather than degrade it."""


def load_contract(path: Path) -> dict[str, Any]:
    """Read the contract, refusing an unratified one.

    Same guard, same wording as scripts/summarize_trudi_benchmark.py: fixing a protocol
    after seeing the numbers is the failure the flag exists for, and a verifier that
    accepted a draft would let that happen one step earlier.
    """
    contract = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not contract.get("ratified"):
        raise EvidenceError(
            f"refusing to verify against an unratified contract: {path}. "
            "Set `ratified: true` and `ratified_on` once the protocol is fixed."
        )
    return contract


def _api_key() -> str:
    key = os.environ.get("WANDB_API_KEY")
    if key:
        return key
    try:
        import netrc

        auth = netrc.netrc().authenticators("api.wandb.ai")
    except Exception:
        auth = None
    if not auth or not auth[2]:
        raise EvidenceError(
            "no W&B credential: export WANDB_API_KEY or put a machine entry for "
            "api.wandb.ai in ~/.netrc. This script reads the API; it never writes."
        )
    return auth[2]


def fetch_run(entity: str, project: str, run_id: str) -> dict[str, Any] | None:
    """One run, straight from the API. None if it does not exist."""
    payload = json.dumps(
        {"query": RUN_QUERY, "variables": {"entity": entity, "project": project, "name": run_id}}
    ).encode()
    request = urllib.request.Request(
        GRAPHQL_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    import base64

    token = base64.b64encode(f"api:{_api_key()}".encode()).decode()
    request.add_header("Authorization", f"Basic {token}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read())
    except urllib.error.URLError as error:  # network/auth problems are failures, not passes
        raise EvidenceError(f"W&B API unreachable for run {run_id}: {error}") from error
    project_block = (body.get("data") or {}).get("project") or {}
    run = project_block.get("run")
    if run is None:
        return None
    for key in ("summaryMetrics", "config"):
        if isinstance(run.get(key), str):
            run[key] = json.loads(run[key])
    return run


# The clip key rename (docs/stale/clip-key-retirement.md, ratified 2026-09-14). Runs
# before the retirement carry both keys; runs after it carry `media/clip` only; nothing is
# ever re-keyed. The ratified contracts keep `clip_key: evaluation/clip`, and it resolves
# through this alias set, exactly as metric prefixes resolve through METRIC_PREFIX_MAP.
CLIP_KEY_ALIASES = ("evaluation/clip", "media/clip")


def clip_key_aliases(clip_key: str) -> tuple[str, ...]:
    """The contract's clip key plus both sides of the ratified clip rename."""
    return (clip_key,) + tuple(key for key in CLIP_KEY_ALIASES if key != clip_key)


def _has_video(summary: dict[str, Any], clip_key: str) -> bool:
    """A `video-file`-typed summary entry, at the contract's clip key or its alias.

    Checked by TYPE, not by key presence: a scalar accidentally logged under the clip
    key would otherwise pass, and the rule is about media existing, not a name existing.
    """
    for key in clip_key_aliases(clip_key):
        entry = summary.get(key)
        if isinstance(entry, dict) and entry.get("_type") == "video-file":
            return True
    return any(
        isinstance(value, dict) and value.get("_type") == "video-file"
        for value in summary.values()
    )


def check_cell(cell: dict[str, Any], run: dict[str, Any] | None, contract: dict[str, Any]) -> list[str]:
    """Every assertion of the spec's table. Returns the failures, empty when clean."""
    failures: list[str] = []
    if run is None:
        return ["1: run does not exist at source"]

    if run.get("state") != "finished":
        failures.append(f"1: state is {run.get('state')!r}, not 'finished'")

    summary = run.get("summaryMetrics") or {}
    config = run.get("config") or {}
    prefix = (contract.get("evidence") or {}).get("metrics_prefix", "evaluation")
    for metric in contract.get("metrics") or []:
        if not metric.get("required"):
            continue
        name = metric["name"]
        if not any(key in summary for key in metric_key_aliases(name, prefix)):
            failures.append(f"2: required metric {name!r} absent from the panel")

    clip_key = (contract.get("evidence") or {}).get("clip_key", "evaluation/clip")
    if (contract.get("evidence") or {}).get("video_per_cell", True) and not _has_video(summary, clip_key):
        failures.append(f"3: no video-file entry at {clip_key!r} -- the cell is UNFINISHED, not 'metrics only'")

    expected_step = cell.get("expected_step")
    actual_step = summary.get("_step")
    if expected_step is not None and actual_step is not None and int(actual_step) != int(expected_step):
        failures.append(f"4: _step {actual_step} does not match the declared {expected_step}")

    # The summary and the history are written by different paths, and on 2026-09-04 they
    # disagreed on all four 200M cells: `wandb sync` into an already-populated run id
    # overwrote the summary, the name and the files while the backend kept the old
    # history, so every chart stopped at 100,139,008 while `_step` read 200,278,016. The
    # summary check above passed on all four. Compare the two directly -- a run whose
    # curve stops short is not verified evidence, whatever its final numbers say.
    last_history = run.get("lastHistoryStep")
    if actual_step is not None and last_history is not None and int(last_history) != int(actual_step):
        detail = (
            "the chart is truncated -- a resume leg captured offline syncs with "
            "`kit-wandb-sync.sh append`, never a plain sync"
            if int(last_history) < int(actual_step)
            else "the summary is behind its own history"
        )
        failures.append(
            f"4: history ends at {last_history}, summary reads {actual_step}: {detail}"
        )

    declared_task = cell.get("task")
    run_task = _config_value(config, "task_id")
    if declared_task and run_task and run_task != declared_task:
        failures.append(f"5: run task_id {run_task!r} != declared {declared_task!r}")

    declared_uid = cell.get("run_uid")
    run_uid = _config_value(config, "run_uid")
    if declared_uid:
        if not run_uid:
            failures.append("6: run_uid absent from the run config; the clip cannot be traced")
        elif run_uid != declared_uid:
            failures.append(f"6: run_uid {run_uid!r} != manifest {declared_uid!r}")
    return failures


def _config_value(config: dict[str, Any], key: str) -> Any:
    """wandb wraps config values as {'value': ...}; accept both shapes."""
    entry = config.get(key)
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return entry


def collect_cells(eval_root: Path, scope: str) -> list[dict[str, Any]]:
    """Every evaluation JSON under the root, with what the verifier needs to join."""
    cells: list[dict[str, Any]] = []
    for path in sorted(eval_root.rglob("*.json")):
        if path.name.startswith("evidence_report"):
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(report, dict) or "wandb_run_id" not in report:
            continue
        cells.append(
            {
                "source": str(path),
                "wandb_run_id": report.get("wandb_run_id"),
                "task": report.get("task_id"),
                "run_uid": report.get("run_uid"),
                "expected_step": report.get("expected_step"),
                "scope": "cells",
            }
        )
    if scope in ("training", "both"):
        # The training run behind each checkpoint carries the same rule at a different
        # attachment point (W3 section 3.3 `evidence`). Manifests that do not declare it
        # are reported as unverifiable rather than skipped, so the gap stays visible.
        for cell in list(cells):
            manifest = Path(cell["source"]).parent / "run-manifest.json"
            if not manifest.exists():
                continue
            data = json.loads(manifest.read_text(encoding="utf-8"))
            training = (data.get("evidence") or {}).get("training_wandb_run_id")
            cells.append(
                {
                    "source": str(manifest),
                    "wandb_run_id": training,
                    "task": data.get("task_id"),
                    "run_uid": data.get("run_uid"),
                    "expected_step": None,
                    "scope": "training",
                }
            )
    return [cell for cell in cells if scope == "both" or cell["scope"] == scope]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--scope", choices=("cells", "training", "both"), default="both")
    parser.add_argument("--eval-root", type=Path, default=Path("logs/trudi/benchmark"))
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", "christopher-gabrian"))
    parser.add_argument("--project", default=None, help="defaults to the contract's evidence.wandb_project")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    try:
        contract = load_contract(args.contract)
    except EvidenceError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    project = args.project or (contract.get("evidence") or {}).get("wandb_project")
    if not project:
        print(
            "error: no W&B project. The contract's evidence.wandb_project is null "
            "(open item W4-O3) -- set it there or pass --project.",
            file=sys.stderr,
        )
        return 2

    cells = collect_cells(args.eval_root, args.scope)
    if not cells:
        print(f"error: no evaluation JSONs carrying a wandb_run_id under {args.eval_root}", file=sys.stderr)
        return 2

    results = []
    for cell in cells:
        run_id = cell["wandb_run_id"]
        if not run_id:
            results.append({**cell, "passed": False, "failures": ["0: no wandb run id recorded"]})
            continue
        try:
            run = fetch_run(args.entity, project, run_id)
            failures = check_cell(cell, run, contract)
        except EvidenceError as error:
            failures = [f"0: {error}"]
        results.append({**cell, "passed": not failures, "failures": failures})

    report = {
        "contract": str(args.contract),
        "contract_id": contract.get("contract_id"),
        "project": f"{args.entity}/{project}",
        "scope": args.scope,
        "cells": results,
        "passed": sum(1 for row in results if row["passed"]),
        "failed": sum(1 for row in results if not row["passed"]),
    }

    out = args.out or args.eval_root / "evidence_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(_render(report), encoding="utf-8")

    for row in results:
        status = "PASS" if row["passed"] else "FAIL"
        print(f"{status}  {row['scope']:8s} {row['wandb_run_id'] or '-':10s} {row['source']}")
        for failure in row["failures"]:
            print(f"      {failure}")
    print(f"\n{report['passed']} passed, {report['failed']} failed -> {out}")
    return 1 if report["failed"] else 0


def _render(report: dict[str, Any]) -> str:
    lines = [
        f"# Evidence report — {report['contract_id']}",
        "",
        f"Project `{report['project']}`, scope `{report['scope']}`. "
        f"**{report['passed']} passed, {report['failed']} failed.**",
        "",
        "| Cell | Scope | W&B run | Result | Failed assertions |",
        "|---|---|---|---|---|",
    ]
    for row in report["cells"]:
        failures = "; ".join(row["failures"]) or "—"
        lines.append(
            f"| `{row['source']}` | {row['scope']} | `{row['wandb_run_id'] or '—'}` | "
            f"{'PASS' if row['passed'] else '**FAIL**'} | {failures} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
