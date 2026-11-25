"""Explicit local inputs for the run table; no remote queries or log-wide crawl."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
from pathlib import Path

from scaldp.analysis.adapters.managed_grid import (
    CANDIDATES_KEY,
    RESCORE_DIR_KEY,
    RESCORE_ROOT_KEY,
)
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.run_table import _json, _site
from scaldp.analysis.selector import Selection, RunRecord, SourceRef, load_manifest
from scaldp.reporting.thesis.runs_manifest import CorrectionCampaign

FINAL_CAMPAIGN = "2026-10-17-go2-depth-final-mixed"
EXPERT_CAMPAIGN = "2026-10-18-go2-fwdscan-experts"


def _actor_profile(config: dict, run_dir: Path) -> str:
    """Read saved actor inputs; historical camera contracts retain depth identity."""
    contract = config.get("contract") or {}
    observations = config.get("observations") or {}
    inputs = (observations.get("inputs") or {}).get("actor")
    reads_camera = contract.get("actor_reads_camera")
    if inputs is not None:
        streams = observations.get("streams") or {}
        try:
            groups = [streams[name]["group"] for name in inputs]
        except (KeyError, TypeError):
            raise ValueError(f"{run_dir}: unreadable actor input identity") from None
        if contract.get("actor_inputs", inputs) != inputs:
            raise ValueError(f"{run_dir}: conflicting actor input identity")
        if groups == ["actor"] and reads_camera is False:
            return "blind"
        if "camera" in groups and reads_camera is not False:
            return "depth"
        raise ValueError(f"{run_dir}: conflicting actor input identity")
    # resolve_actor_inputs deliberately leaves historical depth configs untouched.
    # Their saved schema-v2 camera contract is also the playback/preflight fallback.
    if (reads_camera is not False and not contract.get("actor_inputs")
            and contract.get("observation_schema_version") == 2
            and contract.get("camera_shape") == [1, 58, 87]):
        return "depth"
    raise ValueError(f"{run_dir}: unreadable actor input identity")


def campaign_records(
    runs: Path,
    receipts: list[Path],
    correction: CorrectionCampaign | None = None,
):
    # Reuse the campaign owner's admission and identity reducer.
    from scaldp.reporting.thesis.runs_manifest import build
    from scaldp.analysis.lambda_selection import _run_identity
    import yaml

    built = build(runs, receipts=receipts, correction=correction)
    records = []
    notes = list(built.excluded)
    for item in built.runs:
        record = dict(item.record)
        identity = _run_identity(item.run_dir)
        config = yaml.safe_load((item.run_dir / "resolved_config.yaml").read_text())
        parameters = config.get("recipe_parameters") or {}
        h1a = parameters.get("scope") == "h1a"
        if h1a != (identity.get("scope") == "h1a"):
            raise ValueError(f"{item.run_dir}: inconsistent H1a scope identity")
        terrain = parameters.get("family") if h1a else "mixed"
        if h1a and (terrain not in ("stairs", "slopes", "rough", "waves")
                    or (config.get("terrain") or {}).get("families") != [terrain]
                    or identity["grid_condition"] != terrain
                    or identity.get("train_terrain") != terrain):
            raise ValueError(f"{item.run_dir}: inconsistent H1a terrain identity")
        profile = _actor_profile(config, item.run_dir)
        record["run_table"] = {
            "robot": "go2",
            "family": identity.get("grid_condition"),
            "observation_profile": profile,
            "site": _site(item.run_dir),
            "cohort": "ablation-blind" if profile == "blind" else ("h1a-72" if h1a else "final-42"),
            "train_terrain": terrain,
            "inputs_ablation": "blind" if profile == "blind" else "none",
            "spawn_regime": "default",
        }
        records.append(record)
        notes.extend({"run": item.run_dir.name, "reason": note} for note in item.notes)
    return records, notes


def _source(kind: str, path: Path, run_dir: Path, **extra):
    return SourceRef(
        path.name, kind, str(path), None, kind, {}, run_dir, resolved_path=path, **extra
    )


def expert_records(repo: Path) -> list[RunRecord]:
    owner = repo / "docs/reports" / EXPERT_CAMPAIGN / "production-runs.json"
    data = _json(owner)
    records = []
    for row in data["runs"]:
        directory = (
            repo / Path(row["checkpoint"]).parent
            if row.get("checkpoint")
            else repo
            / "logs/kit"
            / EXPERT_CAMPAIGN
            / "production/rsl_rl/go2_velocity"
            / row["run_name"]
        )
        sources = []
        for path in sorted(directory.glob("events.out.tfevents.*")):
            source = _source("tfevents", path, directory)
            source.axis_mapping = {
                "iteration_zero_based": True,
                "transitions_per_iteration": data["num_envs"] * data["steps_per_env"],
            }
            sources.append(source)
        # Historical clipped/unclipped selection stays in its own protocol.
        selection = repo / "logs/kit" / EXPERT_CAMPAIGN / "selection/job7837634"
        for path in sorted(selection.glob(f"{row['family']}-s{row['seed']}-*.json")):
            source = _source("ppo_eval_json", path, directory)
            source.input_root = "expert-selection"
            sources.append(source)
        raw = {
            "wandb_run_id": row.get("wandb_run_id"),
            "run_table": {
                "robot": "go2",
                "family": row["family"],
                "arm": "expert",
                "seed": row["seed"],
                "job_id": row["job_id"],
                "site": "kit",
                "observation_profile": "scan",
                "source_path": str(owner),
                "transitions": (row.get("completion") or {}).get("end_transitions"),
                "cohort": "fwdscan-experts",
                "train_terrain": row["family"],
                "inputs_ablation": "none",
                "spawn_regime": "default",
            },
        }
        records.append(
            RunRecord(
                row["run_name"],
                directory,
                row["run_name"],
                "go2_velocity",
                "",
                row["state"],
                row["task_id"],
                sources,
                manifest_path=owner,
                raw=raw,
            )
        )
    return records


def teacher_record(repo: Path, report: Path) -> RunRecord:
    """The routed oracle is one reference run, with no invented training seed."""
    report = report.resolve(strict=True)
    expected = json.loads((report / "expected-cells.json").read_text())
    sources = []
    receipt = report / "deployment/runtime-evidence.json"
    verdict_path = report / "verdict.json"
    verdict = _json(verdict_path) if verdict_path.is_file() else {}
    mapping = {"/workspace": str(repo), "runtime-evidence": str(receipt)}
    # The verifier binds the oracle and producer source hashes from each attempt.
    for cell_id in expected:
        path = report / "cells" / cell_id
        sources.append(_source("managed_attempt", path, report, artifact_map=mapping))
    return RunRecord(
        "fwdscan_oracle",
        report,
        "Routed forward-scan teacher reference",
        "go2_velocity",
        "",
        "complete",
        "",
        sources,
        manifest_path=report / "verification.json",
        raw={
            "run_table": {
                "robot": "go2",
                "arm": "teacher_reference",
                "job_id": verdict.get("array_job_id"),
                "observation_profile": "scan",
                "family": "mixed",
                "site": "kit",
                "cohort": "teacher-reference",
                "train_terrain": "mixed",
                "inputs_ablation": "none",
                "spawn_regime": "default",
            }
        },
    )


def historical_pointers(repo: Path) -> list[dict]:
    """Inventory paths are identities; status and details remain owner pointers.

    Table cells stay verbatim. No historical evaluation value enters evals.
    Paths mentioning deprecated are excluded without opening their targets.
    Explicit eval, smoke, scheduler and media receipts are inventory-only.
    Their descendants are not separate training identities either.
    """
    inventory = repo / "docs/continuous/run-inventory.csv"
    overview = repo / "docs/continuous/run-overview.md"
    details = repo / "docs/continuous/run-details.md"
    overview_lines = overview.read_text().splitlines()
    rows = {}
    receipt_roots = set()
    with inventory.open(newline="") as stream:
        for number, item in enumerate(csv.DictReader(stream), 2):
            path = item["path"]
            rel = Path(path)
            if item.get("type") in {"eval", "smoke", "scheduler", "media"}:
                receipt_roots.add(rel)
                continue
            if "deprecated" in rel.parts:
                continue
            ref = item.get("run_id") or ""
            job = item.get("job_id") or ""
            status, status_path = "pointer_only", str(overview)
            for line_number, line in enumerate(overview_lines, 1):
                if not line.startswith("|") or line.startswith("|---"):
                    continue
                cells = line.strip("|").split("|")
                if len(cells) >= 10 and (
                    (job and job in cells[3]) or (ref and f"[{ref}]" in cells[0])
                ):
                    status = cells[-1].strip()
                    status_path = f"{overview}:{line_number}"
                    break
            rows[path] = {
                "run_id": path,
                "run_dir": str(repo / path),
                "wandb_run_id": item.get("wandb") or None,
                "job_id": job or None,
                "status": status,
                "evaluation_status": "pointer_only",
                "cohort": "historical-pointer",
                "train_terrain": "not-recorded",
                "inputs_ablation": "not-recorded",
                "spawn_regime": "not-recorded",
                "source_path": f"{inventory}:{number}; {status_path}; {details}#{ref}",
            }
    # The generated inventory also contains unannotated run directories.
    generated = repo / "docs/continuous/run-inventory.md"
    for number, line in enumerate(generated.read_text().splitlines(), 1):
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 10:
            continue
        found = re.fullmatch(r"`(logs/[^`]+)`", cells[8])
        if not found:
            continue
        path = found[1]
        rel = Path(path)
        if path in rows or "deprecated" in rel.parts or (
            receipt_roots.intersection((rel, *rel.parents))
        ):
            continue
        rows[path] = {
            "run_id": path,
            "run_dir": str(repo / path),
            "status": "pointer_only",
            "evaluation_status": "pointer_only",
            "cohort": "historical-pointer",
            "train_terrain": "not-recorded",
            "inputs_ablation": "not-recorded",
            "spawn_regime": "not-recorded",
            "source_path": f"{generated}:{number}; {overview}; {details}",
        }
    return list(rows.values())


def ensure_correction_mirrors(records: list[dict]) -> list[dict]:
    """Materialize the relocation mirrors declared by bound correction grids.

    The verifier relocates one remote prefix per path, and a harvested
    re-score's checkpoints (the run's own training models) and producer files
    only stand together under a mirror, so each mirror holds
    `<mirror>/<site>/<run>/model_<t>.pt` beside
    `<mirror>/<site>/<run>/<rescore>/<t>/producer.json` — hard-linked from
    their owners, hash-checked against the harvested grid on first creation
    and reused unchanged afterwards. Nothing outside `mirror` is written.
    """
    notes: list[dict] = []
    for record in records:
        run_dir = Path(record["run_dir"])
        for source in record["sources"]:
            keys = source.get("artifact_map") or {}
            if source.get("kind") != "managed_grid" or RESCORE_DIR_KEY not in keys:
                continue
            harvested = Path(keys[RESCORE_DIR_KEY])
            mirror_run = Path(keys[RESCORE_ROOT_KEY])
            grid = _json(harvested / "grid.json")
            if grid.get("state") != "complete":
                raise ValueError(f"{harvested}: harvested re-score grid is not complete")
            mirror_run.mkdir(parents=True, exist_ok=True)
            for entry in grid["checkpoints"]:
                transitions = entry["transitions"]
                model = mirror_run / f"model_{transitions}.pt"
                if not model.exists():
                    resident = run_dir / model.name
                    try:
                        model.hardlink_to(resident)
                    except OSError:
                        shutil.copyfile(resident, model)
                    got = sha256_file(model)[0]
                    if got != entry["checkpoint_sha256"]:
                        raise ValueError(
                            f"{resident}: sha256 {got} differs from the harvested "
                            f"re-score record for checkpoint {transitions}"
                        )
                producer = mirror_run / harvested.name / str(transitions) / "producer.json"
                if not producer.exists():
                    producer.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        producer.hardlink_to(
                            harvested / str(transitions) / "producer.json"
                        )
                    except OSError:
                        shutil.copyfile(
                            harvested / str(transitions) / "producer.json", producer
                        )
            notes.append(
                {
                    "run": record["id"],
                    "reason": (
                        f"correction bound: {harvested.name} from site "
                        f"{harvested.parents[2].name}, relocation mirror {mirror_run}"
                    ),
                }
            )
    return notes


def prepare_selection(
    repo: Path,
    output_manifest: Path,
    *,
    campaigns: list[Path] = (),
    receipts: list[Path] = (),
    manifests: list[Path] = (),
    teacher: Path | None = None,
    correction: Path | None = None,
    correction_mirror: Path | None = None,
    eval_campaigns: list[Path] = (),
    eval_campaign_skip_slugs: list[str] = (),
) -> tuple[Selection, list[dict]]:
    """Prepare the final student cohort plus explicit optional H1a campaigns.

    New completed campaigns use the same manifest owner; unfinished/missing H1a
    cohorts need no placeholder runs or invented observations. `correction`
    names a correction-campaign report dir whose harvested re-score grids bind
    to runs without a local re-score; `correction_mirror` is the local root its
    relocation mirrors are materialized under.
    `eval_campaigns` appends separate harvested no-slopes sources to identities
    already selected; callers supply their runtime evidence through `receipts`.
    `eval_campaign_skip_slugs` declares training campaigns not yet ingested.
    """
    binding = None
    if correction is not None:
        if correction_mirror is None:
            raise ValueError("correction needs correction_mirror")
        binding = CorrectionCampaign(
            campaign=correction.resolve(strict=True), mirror=correction_mirror
        )
    roots = [
        repo / "logs" / site / FINAL_CAMPAIGN / "production"
        for site in ("kit", "kisski")
    ]
    candidates = list(receipts)
    for root in roots:
        candidates.extend(sorted(root.glob("receipts*/**/runtime-evidence.json")))
    if binding is not None:
        candidates.extend(sorted(binding.campaign.glob("receipts-*/runtime-evidence.json")))
    records, notes = [], []
    for runs in [root / "runs" for root in roots] + list(campaigns):
        if not runs.is_dir():
            notes.append({"run": str(runs), "reason": "not harvested"})
            continue
        added, excluded = campaign_records(runs, candidates, correction=binding)
        records.extend(added)
        notes.extend(excluded)
    if binding is not None:
        notes.extend(ensure_correction_mirrors(records))
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(
        json.dumps(
            {"schema_version": "analysis-runs/v1", "runs": records, "excluded": notes},
            indent=2,
        )
        + "\n"
    )
    selection = load_manifest(output_manifest) if records else Selection([])
    for index, manifest in enumerate(manifests):
        other = load_manifest(manifest)
        for name, root in other.input_roots.items():
            selection.input_roots[f"manifest-{index}-{name}"] = root
        for run in other.runs:
            for source in run.sources:
                if source.input_root:
                    source.input_root = f"manifest-{index}-{source.input_root}"
            selection.runs.append(run)
    selection.input_roots["expert-selection"] = (
        repo / "logs/kit" / EXPERT_CAMPAIGN / "selection/job7837634"
    )
    selection.runs.extend(expert_records(repo))
    if teacher:
        selection.runs.append(teacher_record(repo, teacher))
    for campaign in dict.fromkeys(path.resolve(strict=True) for path in eval_campaigns):
        notes.extend(bind_eval_campaign(
            selection, repo, campaign, candidates, skip_slugs=eval_campaign_skip_slugs
        ))
    manifest = _json(output_manifest)
    manifest["excluded"] = notes
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    return selection, notes


def bind_eval_campaign(
    selection: Selection, repo: Path, campaign: Path, receipts: list[Path],
    *, skip_slugs: list[str] = (),
) -> list[dict]:
    """Bind the no-slopes campaign's harvest to existing run identities only.

    The deployment plan owns run names and remote paths. Harvested run roots
    already hold the checkpoints/config and evaluation producers together.
    Readers, not the campaign's verification summaries, admit saved values.
    Declared skips leave one exclusion per harvested grid; unknown slugs refuse.
    """
    plan = _json(campaign / "deployment-plan.json")
    skipped = set(skip_slugs)
    plan_slugs = {
        job["campaign_slug"] for wave in plan["waves"] for job in wave["jobs"]
        if job.get("campaign_slug")
    }
    unknown = skipped - plan_slugs
    if unknown:
        raise ValueError(
            f"{campaign}: unknown evaluation campaign skip slug: {', '.join(sorted(unknown))}"
        )
    # Explicitly declare the external source root; source resolution must not
    # treat a harvested evaluation as an escape from its training run.
    input_root = f"eval-campaign-{campaign.name}"
    if input_root in selection.input_roots and selection.input_roots[input_root] != campaign:
        raise ValueError(f"conflicting evaluation campaign root: {input_root}")
    selection.input_roots[input_root] = campaign
    jobs = {}
    for wave in plan["waves"]:
        for job in wave["jobs"]:
            if job.get("campaign_slug") and job.get("run"):
                key = (job["campaign_slug"], job["run"])
                remote = job["run_dir"]
                if key in jobs and jobs[key] != remote:
                    raise ValueError(f"{campaign}: ambiguous remote run for {key}")
                jobs[key] = remote
    notes = []
    for (slug, name), remote in sorted(jobs.items()):
        root = campaign / "harvest" / slug / name
        grid = root / "eval-mixed-noslopes"
        if not grid.is_dir():
            continue
        if slug in skipped:
            notes.append({
                "run": name,
                "reason": (
                    f"eval grid skipped: campaign {slug} not ingested "
                    "(declared --eval-campaign-skip-slug)"
                ),
            })
            continue
        matches = [run for run in selection.runs if run.run_dir.name == name]
        if len(matches) != 1:
            raise ValueError(f"{grid}: expected one existing run, found {len(matches)}")
        run = matches[0]
        if any(source.declared_path == str(grid) for source in run.sources):
            continue
        source = _source(
            "managed_grid", grid, run.run_dir,
            artifact_map={
                remote: str(root),
                "rescore": "off",
                CANDIDATES_KEY: os.pathsep.join(str(path.resolve()) for path in receipts),
            },
        )
        source.condition = "mixed-noslopes"
        source.input_root = input_root
        run.sources.append(source)
        notes.append({"run": run.run_id, "reason": f"eval campaign bound: {grid}"})

    oracle = campaign / "harvest/2026-10-30-mixed-noslopes-expert-reference"
    attempts = sorted(oracle.glob("go2-fwdscan-noslopes-reference*"))
    if attempts:
        matches = [run for run in selection.runs if run.run_id == "fwdscan_oracle"]
        if len(matches) != 1:
            raise ValueError(f"{oracle}: requires the existing --teacher-reference run")
        run = matches[0]
        # The attempt reader accepts one exact receipt, not grid-reader keys.
        receipt_by_sha = {sha256_file(path)[0]: path for path in receipts}
        for path in attempts:
            if not path.is_dir() or any(s.declared_path == str(path) for s in run.sources):
                continue
            try:
                digest = _json(path / "runtime-verification.json").get("evidence_sha256")
            except (OSError, ValueError):
                digest = None
            mapping = {"/workspace": str(repo)}
            if digest in receipt_by_sha:
                mapping["runtime-evidence"] = str(receipt_by_sha[digest].resolve())
            source = _source("managed_attempt", path, run.run_dir, artifact_map=mapping)
            source.source_id = f"eval-mixed-noslopes/{path.name}"
            source.condition = "mixed-noslopes"
            source.input_root = input_root
            run.sources.append(source)
        notes.append({"run": run.run_id, "reason": f"eval campaign bound: {oracle}"})
    return notes
