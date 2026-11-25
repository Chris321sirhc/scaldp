"""Campaign runs dir -> one analysis-runs/v1 manifest for the thesis figures.

Explicit inputs only: the caller names the runs dir; every immediate child
directory is a candidate run. Identity comes from the run's own records, never
from guessing or from the run name: student/cell/λ/seed from `run_identity.json` (the same reader D7.3 λ selection
uses), env profile and task id from `resolved_config.yaml` (the manifest
helper's reader).

A run that fails a check is excluded and the exclusion is listed with its
reason; nothing is excluded silently. The checks are the contract's selection
rule as far as a run dir can show it: a `run_complete.json`
whose iterations reached the expected count, zero failed evaluations, a known
student profile and environment profile. Managed-grid evidence needs the
runtime-evidence receipt its cells were verified against. The caller supplies
candidate receipts; each grid takes the one whose sha256 its cells recorded.
Without a match the grid source is left out, the run stays in, and the note
says why. A run with a `rescore-*/` beside its grid (H-E159) ran part of its
cells from another deploy: the grid source then carries every receipt its
cells recorded as candidates, and the reader overlays the re-score. Every
recorded receipt must be supplied, or the grid source is left out.

A correction campaign whose re-score grids live in a harvest outside the run
directories (the 2026-10-27 campaign) binds the same way: `correction` names
the campaign report dir and a local mirror root. For a run without a local
re-score, the grid source also declares the harvested grid and the mirror root
through the reader keys, every receipt the harvested cells recorded joins the
candidates, and the run-table input layer materializes the mirror before any
read. The harvested cells must record the same remote run root the run's own
grid relocates, or the grid source is left out with a note.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from scaldp.analysis import RUNS_MANIFEST_SCHEMA, RUN_RECORD_SCHEMA
from scaldp.analysis.adapters.managed_grid import (
    CANDIDATES_KEY,
    RESCORE_DIR_KEY,
    RESCORE_PREFIX,
    RESCORE_ROOT_KEY,
    rescore_dirs,
)
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.lambda_selection import STUDENTS, SelectionRefused, _run_identity
from scaldp.analysis.manifest_helper import (
    _env_profile_from_config,
    _parse_resolved_config,
    _task_id_from_config,
)

MANIFEST_NAME = "runs.json"
GRID_DIR = "managed-grid"
METRICS_FILE = "metrics.jsonl"
VIDEOS_DIR = "videos"
POSTHOC_PREFIX = "posthoc_manifest"
RENDERS_ROOT = "renders"
EVIDENCE_KEY = "runtime-evidence"
STUDENT_LETTER = {"trudi": "T", "gaussian": "G"}
SLURM_LOGS = "slurm-logs"
# A child dir is a candidate run when it holds any run record.
RUN_MARKERS = ("run_complete.json", "run_identity.json", METRICS_FILE)
# warp's device banner in the training log: `"cuda:0"   : "NVIDIA A100-SXM4-80GB" (...)`.
_GPU_LINE = re.compile(r'"cuda:0"\s*:\s*"(?P<name>[^"]+)"')


@dataclass
class CampaignRun:
    """One admitted run: its manifest record and the thesis cell it belongs to."""

    run_dir: Path
    record: dict[str, Any]
    cell: dict[str, Any]
    notes: list[str] = field(default_factory=list)


@dataclass
class CampaignManifest:
    runs: list[CampaignRun]
    excluded: list[dict[str, str]]
    input_roots: dict[str, str] = field(default_factory=dict)

    def manifest(self) -> dict[str, Any]:
        return {
            "schema_version": RUNS_MANIFEST_SCHEMA,
            "generated_by": {
                "helper": "scaldp.reporting.thesis.runs_manifest",
                "generated_at": None,
            },
            "runs": [run.record for run in self.runs],
            "input_roots": self.input_roots,
            "excluded": self.excluded,
        }


@dataclass(frozen=True)
class CorrectionCampaign:
    """A correction campaign's harvested re-score grids (2026-10-27 layout).

    `campaign` is the report directory holding
    `harvest/<site>/<campaign name>/<run>/rescore-*/` and `receipts-<site>/`;
    `mirror` is the local root the run-table input layer materializes
    relocation mirrors under, `<mirror>/<site>/<run>/`.
    """

    campaign: Path
    mirror: Path

    def find(self, campaign_name: str, run_dir: Path) -> Path | None:
        """The run's single harvested re-score grid, or None when not corrected."""
        hits = [
            path
            for path in sorted(
                self.campaign.glob(
                    f"harvest/*/{campaign_name}/{run_dir.name}/{RESCORE_PREFIX}*"
                )
            )
            if path.is_dir()
        ]
        if not hits:
            return None
        if len(hits) > 1:
            raise ValueError(
                f"{run_dir.name}: {len(hits)} harvested re-score directories "
                f"{[path.name for path in hits]}; which one holds the thesis "
                "numbers is ambiguous"
            )
        return hits[0]

    def mirror_root(self, harvested: Path) -> Path:
        """`<mirror>/<site>/<run>/`, the relocation root for one harvested grid."""
        relative = harvested.relative_to(self.campaign).parts
        if len(relative) != 5:  # harvest/<site>/<campaign>/<run>/<rescore>
            raise ValueError(f"unexpected harvest layout: {harvested}")
        site, _campaign, run_name, _rescore = relative[1:]
        return self.mirror / site / run_name


def arm_of(cell: str) -> str:
    """Cell suffix -> arm: zero_kd is the shared zero arm, kd*/am* the guided arms."""
    if cell == "zero_kd":
        return "zero"
    for arm in ("kd", "am"):
        if cell.startswith(arm) and cell[len(arm) :].isdigit():
            return arm
    raise ValueError(f"unknown cell {cell!r}")


def cell_record(identity: dict[str, Any]) -> dict[str, Any]:
    """The thesis cell of one run: student, arm, λ, seed, and display labels."""
    student = STUDENTS[identity["profile"]]
    cell_name = str(identity["cell"])
    h1a_arms = {"zero": "zero", "kd_selected": "kd", "am_selected": "am"}
    arm = h1a_arms[cell_name] if identity.get("scope") == "h1a" and cell_name in h1a_arms else arm_of(cell_name)
    lam = 0.0 if arm == "zero" else identity["weights"][arm]
    if arm != "zero" and lam is None:
        raise ValueError(f"{arm} cell {identity['cell']!r} has no effective lambda")
    letter = STUDENT_LETTER[student]
    group = f"{letter}-0" if arm == "zero" else f"{letter}-{arm.upper()} {lam:g}"
    if identity.get("scope") == "h1a":
        group = f"H1a {identity['train_terrain']} {group}"
    return {
        "student": student,
        "arm": arm,
        "cell": identity["cell"],
        "lambda": lam,
        "seed": identity["seed"],
        "group": group,
        "label": f"{group} s{identity['seed']}",
    }


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return payload


def _exclusion(run_dir: Path, run_complete: Path) -> str | None:
    if not run_complete.is_file():
        return "no run_complete.json (unfinished or not copied back)"
    complete = _read_json(run_complete)
    if complete.get("actual_iterations") != complete.get("expected_iterations"):
        return (
            f"actual_iterations {complete.get('actual_iterations')!r} != "
            f"expected_iterations {complete.get('expected_iterations')!r}"
        )
    if complete.get("evaluations_failed", 0) != 0:
        return f"evaluations_failed = {complete['evaluations_failed']!r}"
    return None


def gpu_of(run_dir: Path, complete: dict[str, Any]) -> str | None:
    """The GPU the run trained on, from its Slurm log's warp device banner.

    The log is the one `<campaign>/slurm-logs/*_<array task>.out`, keyed by
    `run_complete.json`'s `slurm_array_task_id`. No log, two logs or no banner
    gives None; the GPU is never assumed from the cluster name.
    """
    task = complete.get("slurm_array_task_id")
    logs = run_dir.parent.parent / SLURM_LOGS
    if not isinstance(task, str) or not task.isdigit() or not logs.is_dir():
        return None
    candidates = sorted(logs.glob(f"*_{task}.out"))
    if len(candidates) != 1:
        return None
    with candidates[0].open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            found = _GPU_LINE.search(line)
            if found:
                return found["name"]
    return None


def _grid_source(
    run_dir: Path,
    complete: dict[str, Any],
    evidence: Path,
    candidates: list[Path] = (),
    *,
    harvested: Path | None = None,
    correction: CorrectionCampaign | None = None,
) -> dict[str, Any]:
    # Cells record remote paths under the run's own remote dir; relocate exactly that.
    remote_run = str(PurePosixPath(complete["final_checkpoint"]).parent)
    artifact_map = {remote_run: str(run_dir), EVIDENCE_KEY: str(evidence)}
    if candidates:
        artifact_map[CANDIDATES_KEY] = os.pathsep.join(str(path) for path in candidates)
    if harvested is not None:
        artifact_map[RESCORE_DIR_KEY] = str(harvested)
        artifact_map[RESCORE_ROOT_KEY] = str(correction.mirror_root(harvested))
    return {
        "id": "grid",
        "kind": "managed_grid",
        "path": GRID_DIR,
        "condition": None,
        "schema": "managed-checkpoint-grid",
        "axis_mapping": {},
        "artifact_map": artifact_map,
    }


def harvested_remote_root(harvested: Path) -> str | None:
    """The remote run root the harvested cells' first checkpoint records.

    None when no cell record is readable; the verifier still refuses any cell
    whose declared artifacts an artifact_map prefix cannot relocate.
    """
    for path in sorted(harvested.glob("*/out/*/resolved.json")):
        try:
            checkpoint = _read_json(path)["cell"]["policy"]["checkpoint"]["path"]
        except (KeyError, TypeError, ValueError):
            return None
        return str(PurePosixPath(checkpoint).parent)
    return None


def recorded_evidence_sha(run_dir: Path, directory: str = GRID_DIR) -> str | None:
    """The runtime-evidence sha256 the grid's first verified cell recorded."""
    for path in sorted((run_dir / directory).glob("*/out/*/runtime-verification.json")):
        value = _read_json(path).get("evidence_sha256")
        return value if isinstance(value, str) else None
    return None


def recorded_evidence_shas(directory: Path) -> set[str | None]:
    """Every runtime-evidence sha256 a grid's cells recorded."""
    return {
        _read_json(path).get("evidence_sha256")
        for path in sorted(directory.glob("*/out/*/runtime-verification.json"))
    }


def stills_sources(run_dir: Path, renders: Path | None) -> list[dict[str, Any]]:
    """One clip_stills source per post-hoc clip manifest of the run.

    Manifests sit in the run's own `videos/` or, for renders made elsewhere, in
    `<renders>/<run name>/` (declared through the `renders` input root)."""
    found: list[tuple[str | None, Path, Path]] = [
        (None, path, path.relative_to(run_dir))
        for path in sorted((run_dir / VIDEOS_DIR).glob(f"{POSTHOC_PREFIX}*.json"))
    ]
    if renders is not None:
        found += [
            (RENDERS_ROOT, path, path.relative_to(renders))
            for path in sorted((renders / run_dir.name).glob(f"{POSTHOC_PREFIX}*.json"))
        ]
    sources = []
    for root, path, relative in found:
        source = {
            "id": f"stills-{'renders-' if root else ''}{path.stem}",
            "kind": "clip_stills",
            "path": relative.as_posix(),
            "condition": None,
            "schema": "posthoc-clip-manifest/v1",
            "axis_mapping": {},
        }
        if root:
            source["input_root"] = root
        sources.append(source)
    return sources


def _run(
    run_dir: Path,
    receipts: dict[str, Path],
    renders: Path | None = None,
    correction: CorrectionCampaign | None = None,
    campaign_name: str | None = None,
) -> CampaignRun:
    complete = _read_json(run_dir / "run_complete.json")
    identity = _run_identity(run_dir)
    if identity["profile"] not in STUDENTS:
        raise ValueError(f"profile {identity['profile']!r} is not a student profile")
    config = _parse_resolved_config(run_dir)
    env_profile = _env_profile_from_config(config)
    task_id = _task_id_from_config(config)
    if env_profile is None or task_id is None:
        raise ValueError("resolved_config.yaml names no known env profile or task id")
    cell = cell_record(identity)
    notes: list[str] = []
    sources: list[dict[str, Any]] = []
    if (run_dir / METRICS_FILE).is_file():
        sources.append(
            {
                "id": "metrics",
                "kind": "trainer_log",
                "path": METRICS_FILE,
                "condition": None,
                "schema": "jsonl",
                "axis_mapping": {"x": "transitions"},
            }
        )
    else:
        notes.append("no metrics.jsonl: training figures skip this run")
    if (run_dir / GRID_DIR / "grid.json").is_file():
        remote_run = str(PurePosixPath(complete["final_checkpoint"]).parent)
        recorded = recorded_evidence_sha(run_dir)
        local = rescore_dirs(run_dir)
        harvested = None
        if correction is not None and campaign_name is not None:
            harvested = correction.find(campaign_name, run_dir)
        if local and harvested is not None:
            raise ValueError(
                f"{run_dir.name}: local re-score directories {[p.name for p in local]} "
                f"and harvested {harvested.name} both exist; which one holds the "
                "thesis numbers is ambiguous"
            )
        grid_note = None
        if harvested is not None:
            grid = _read_json(harvested / "grid.json")
            remote = harvested_remote_root(harvested)
            if grid.get("state") != "complete":
                grid_note = (
                    f"harvested re-score grid is {grid.get('state')!r}, not complete: "
                    "grid figures skip this run"
                )
            elif remote != remote_run:
                grid_note = (
                    f"harvested re-score cells record remote run root {remote!r}, "
                    f"not {remote_run!r}: grid figures skip this run"
                )
        if grid_note is not None:
            notes.append(grid_note)
        else:
            extra = {
                sha
                for directory in local
                for sha in recorded_evidence_shas(directory)
            }
            if harvested is not None:
                extra |= recorded_evidence_shas(harvested)
            extra -= {recorded}
            unmatched = sorted(str(sha)[:12] for sha in extra if sha not in receipts)
            if recorded in receipts and unmatched:
                notes.append(
                    f"re-score cells recorded runtime evidence {', '.join(unmatched)}…, but no "
                    "supplied receipt matches: grid figures skip this run"
                )
            elif recorded in receipts:
                candidates = [receipts[recorded]] + [receipts[sha] for sha in sorted(extra)] if extra else []
                sources.append(
                    _grid_source(
                        run_dir,
                        complete,
                        receipts[recorded],
                        candidates,
                        harvested=harvested,
                        correction=correction,
                    )
                )
            else:
                notes.append(
                    f"managed-grid cells recorded runtime evidence {str(recorded)[:12]}…, "
                    "but no supplied receipt matches: grid figures skip this run"
                )
    else:
        notes.append("no managed-grid/grid.json: grid figures skip this run")
    sources.extend(stills_sources(run_dir, renders))
    if not sources:
        raise ValueError("no readable source (no metrics.jsonl, grid or clips)")
    record = {
        "schema_version": RUN_RECORD_SCHEMA,
        "id": run_dir.name,
        "run_dir": str(run_dir),
        "label": cell["label"],
        "env_profile": env_profile,
        "policy_profile": identity["profile"],
        "state": "terminal",
        "task_id": task_id,
        "sources": sources,
        "thesis_cell": cell,
        "source_commit": complete.get("source_commit"),
        "wandb_run_id": complete.get("wandb_run_id"),
        "gpu": gpu_of(run_dir, complete),
    }
    return CampaignRun(run_dir=run_dir, record=record, cell=cell, notes=notes)


def build(
    runs_dir: Path,
    *,
    receipts: list[Path] = (),
    renders: Path | None = None,
    correction: CorrectionCampaign | None = None,
) -> CampaignManifest:
    """Admit or exclude every child directory of `runs_dir`, in name order.

    `receipts` are candidate runtime-evidence files, matched by sha256;
    `renders` is a root holding `<run name>/posthoc_manifest*.json` clip sets;
    `correction` binds harvested re-score grids for runs without a local
    re-score, but only under the `<campaign>/production/runs` layout its
    campaign name comes from."""
    renders = renders.resolve(strict=True) if renders is not None else None
    runs_dir = runs_dir.resolve(strict=True)
    campaign_name = (
        runs_dir.parent.parent.name if runs_dir.parent.name == "production" else None
    )
    by_sha = {
        sha256_file(path.resolve(strict=True))[0]: path.resolve(strict=True)
        for path in receipts
    }
    admitted: list[CampaignRun] = []
    excluded: list[dict[str, str]] = []
    for run_dir in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        if not any((run_dir / name).exists() for name in RUN_MARKERS):
            continue  # slurm-logs/, wandb/ and the like: not a run, nothing to exclude
        if run_dir.is_symlink():
            excluded.append({"run": run_dir.name, "reason": "symlinked run dir"})
            continue
        reason = _exclusion(run_dir, run_dir / "run_complete.json")
        if reason is None:
            try:
                admitted.append(
                    _run(
                        run_dir,
                        by_sha,
                        renders,
                        correction=correction,
                        campaign_name=campaign_name,
                    )
                )
                continue
            except (OSError, KeyError, ValueError, SelectionRefused) as error:
                reason = f"{type(error).__name__}: {error}"
        excluded.append({"run": run_dir.name, "reason": reason})
    labels = [run.cell["label"] for run in admitted]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(
            f"two runs claim the same cell and seed: {', '.join(duplicates)}"
        )
    roots = {RENDERS_ROOT: str(renders)} if renders is not None else {}
    return CampaignManifest(runs=admitted, excluded=excluded, input_roots=roots)


def write(manifest: CampaignManifest, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.manifest(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path
