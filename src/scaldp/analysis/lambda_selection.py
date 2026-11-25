"""λ selection for the final four-terrain campaign (D7.3, `best_final_seed_iqm`).

One call reads the copied-back run directories of a campaign and returns, per
student (TruDi, Gaussian) and arm (KD, AM), every λ's seed values, seed-IQM and
95% seed-bootstrap CI, the selected λ, and the `H1A_*_LAMBDA` assignment H1a's
submit reads. The rule is Chris's (hub `.agent/decisions.md`, 2026-10-16, D7
part 3) as each recipe declares it under `recipe_parameters.campaign_values.
selection_protocol`: highest seed-IQM of the final checkpoint's native task
return on the mixed condition, per arm; when CIs overlap, the smaller λ wins.

Read precisely: the best λ has the highest IQM (an exact tie goes to the
smaller λ). Every smaller λ whose CI overlaps the best λ's CI is a candidate,
and the smallest candidate is selected; with none, the best λ is selected.

The design comes from the campaign env (`CELL_<n>_CONFIG/SEED/RUN_ALGO`) and
its recipes, never from run names, which do not name the student. Every score
goes through the `managed_grid` reader, so each cell is a verified attempt.
Inputs are refused, all reasons at once, when a design cell has no run or two,
a run is outside the design, its identity contradicts its recipe, it has not
finished, its grid's last checkpoint is not the run's final checkpoint, or the
final checkpoint has no complete mixed aggregate of `task_return_v1`.

Re-scored conditions (H-E159): the managed-grid reader overlays a run's
`rescore-<rule>/` (waves and mixed under `waves_surface_lift_v1`) and keeps every
other condition from `managed-grid/`; a condition never takes rows from both
(`adapters/managed_grid`). A selection never mixes sources across runs either:
it refuses when some runs carry a re-score and others do not, or when they carry
different ones. `--grid-only` reads `managed-grid/` alone. The re-score's cells
bind to the receipt of the deploy that ran them (`--rescore-evidence`). Each run
records the source of every final cell.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from . import seed_statistics
from .adapters import read_source
from .adapters.managed_grid import CANDIDATES_KEY, RESCORE_KEY, rescore_dirs
from .analyses.managed_grid_tables import aggregate_lines
from .errors import AnalysisError
from .selector import RunRecord, SourceRef

PROTOCOL = {
    "id": "best_final_seed_iqm",
    "condition": "mixed",
    "checkpoint": "final",
    "metric": "native_task_return",
    "per_arm": True,
    "tie_break": "smaller_lambda_when_confidence_intervals_overlap",
}
METRIC = "task_return_v1"
UNIT = "native_reward"
STUDENTS = {"canonical_reverse_base": "trudi", "gaussian_reverse_base": "gaussian"}
GUIDED_ALGORITHMS = {"trudi-base": "kd", "trudi-action-matching": "am"}
# The config block that carries the effective weight of each arm.
WEIGHT_BLOCKS = {"kd": "guided_distillation", "am": "action_matching"}
GRID_DIR = "managed-grid"
EVIDENCE_KEY = "runtime-evidence"
_PRUNE = {GRID_DIR, "videos", "slurm-logs", "receipts"}


class SelectionRefused(Exception):
    """The inputs cannot carry a selection; `reasons` names every problem."""

    def __init__(self, reasons: Iterable[str]):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


@dataclass(frozen=True)
class DesignCell:
    index: int
    recipe: str
    seed: int
    run_algorithm: str
    profile: str
    student: str
    arm: str  # kd | am | zero
    cell: str
    lam: float | None
    condition: str | None
    campaign_total_transitions: int | None
    protocol: dict[str, Any] | None

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.profile, self.cell, self.seed)


@dataclass(frozen=True)
class Design:
    campaign: str
    task_id: str
    cells: tuple[DesignCell, ...]


@dataclass
class RunScore:
    run_dir: Path
    cell: DesignCell
    final_transitions: int
    score: float
    valid_count: int
    requested_count: int
    # "<condition> r<row>" -> source directory, for every final-checkpoint cell
    cell_sources: dict[str, str] = field(default_factory=dict)
    rescore: str | None = None


@dataclass
class LambdaRow:
    lam: float
    cell: str
    seeds: list[int]
    values: list[float]
    iqm: float
    ci: tuple[float, float] | None
    run_dirs: list[str] = field(default_factory=list)


@dataclass
class ArmSelection:
    student: str
    arm: str
    rows: list[LambdaRow]
    reference: LambdaRow | None
    best: float | None
    selected: float | None
    reason: str

    @property
    def variable(self) -> str:
        return f"H1A_{self.student.upper()}_{self.arm.upper()}_LAMBDA"


# ---------------------------------------------------------------- design


def read_campaign_env(path: Path, root: Path) -> dict[str, str]:
    """The exported variables of a campaign env, by sourcing it in bash.

    NUM_ENVS is a launch switch the env requires but the design ignores.
    """
    script = (
        'source "$1" >/dev/null || exit 3; '
        'for name in $(compgen -v); do case "$name" in '
        'CAMPAIGN|TASK|ARRAY|CELL_*) printf "%s=%s\\0" "$name" "${!name}";; '
        "esac; done"
    )
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "NUM_ENVS": "4096"}
    done = subprocess.run(
        ["bash", "-c", script, "campaign", str(Path(path).resolve())],
        capture_output=True,
        env=env,
        cwd=root,
        check=False,
    )
    if done.returncode != 0:
        raise SelectionRefused(
            [f"{path}: sourcing the campaign env failed: {done.stderr.decode().strip()}"]
        )
    pairs = [item.split("=", 1) for item in done.stdout.decode().split("\0") if item]
    return {name: value for name, value in pairs}


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml  # lazy, as in manifest_helper

    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise SelectionRefused([f"{path}: recipe is not a mapping"])
    return data


def _arm(run_algorithm: str, lam: Any, cell: str, recipe: str) -> str:
    if run_algorithm not in GUIDED_ALGORITHMS:
        raise SelectionRefused([f"{recipe}: unknown RUN_ALGO {run_algorithm!r}"])
    arm = GUIDED_ALGORITHMS[run_algorithm]
    if arm == "kd" and lam is None:
        return "zero"
    if lam is None:
        raise SelectionRefused([f"{recipe}: AM cell {cell!r} declares no lambda"])
    return arm


def load_design(campaign_env: Path, root: Path) -> Design:
    """Design cells from a campaign env and the recipes it names under `root`."""
    values = read_campaign_env(campaign_env, root)
    indices = sorted(
        int(name[5:-7]) for name in values if name.startswith("CELL_") and name.endswith("_CONFIG")
    )
    if not indices or "CAMPAIGN" not in values or "TASK" not in values:
        raise SelectionRefused([f"{campaign_env}: no CAMPAIGN, TASK or CELL_<n>_CONFIG"])
    cells = []
    for index in indices:
        recipe = values[f"CELL_{index}_CONFIG"]
        data = _load_yaml(root / recipe)
        parameters = data.get("recipe_parameters") or {}
        campaign_values = parameters.get("campaign_values") or {}
        profile = data.get("algorithm_profile")
        if profile not in STUDENTS:
            raise SelectionRefused([f"{recipe}: algorithm_profile {profile!r} is not a known student"])
        cell = parameters.get("cell")
        lam = campaign_values.get("lambda")
        run_algorithm = values[f"CELL_{index}_RUN_ALGO"]
        cells.append(
            DesignCell(
                index=index,
                recipe=recipe,
                seed=int(values[f"CELL_{index}_SEED"]),
                run_algorithm=run_algorithm,
                profile=profile,
                student=STUDENTS[profile],
                arm=_arm(run_algorithm, lam, cell, recipe),
                cell=str(cell),
                lam=None if lam is None else float(lam),
                condition=(data.get("managed_checkpoint_grid") or {}).get("condition"),
                campaign_total_transitions=campaign_values.get("total_transitions"),
                protocol=campaign_values.get("selection_protocol"),
            )
        )
    keys = [cell.key for cell in cells]
    if len(set(keys)) != len(keys):
        raise SelectionRefused([f"{campaign_env}: two cells share a (profile, cell, seed)"])
    return Design(values["CAMPAIGN"], values["TASK"], tuple(cells))


def check_protocol(design: Design, *, proof: bool) -> list[str]:
    """Every cell must declare the protocol this module implements."""
    reasons = []
    for cell in design.cells:
        if cell.condition != PROTOCOL["condition"]:
            reasons.append(
                f"cell {cell.index} ({cell.recipe}): grid condition {cell.condition!r}, "
                f"protocol needs {PROTOCOL['condition']!r}"
            )
        declared = cell.protocol
        if declared is None:
            if not proof:
                reasons.append(f"cell {cell.index} ({cell.recipe}): no selection_protocol declared")
            continue
        differing = {
            key: declared.get(key) for key, value in PROTOCOL.items() if declared.get(key) != value
        }
        if differing:
            reasons.append(
                f"cell {cell.index} ({cell.recipe}): declared protocol differs from "
                f"{PROTOCOL['id']} in {differing}"
            )
    return reasons


# ---------------------------------------------------------------- runs


def find_run_dirs(paths: Iterable[Path]) -> list[Path]:
    """Directories holding run_identity.json, at or below each given path."""
    found: list[Path] = []
    for path in paths:
        path = Path(path)
        if not path.is_dir():
            raise SelectionRefused([f"{path}: not a directory"])
        for current, dirs, files in os.walk(path):
            if "run_identity.json" in files:
                found.append(Path(current))
                dirs[:] = []
                continue
            dirs[:] = sorted(d for d in dirs if d not in _PRUNE)
    unique = sorted({p.resolve() for p in found})
    if not unique:
        raise SelectionRefused(["no run directory (run_identity.json) under the given paths"])
    return unique


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise SelectionRefused([f"{path}: {error}"]) from error
    if not isinstance(data, dict):
        raise SelectionRefused([f"{path}: not a JSON object"])
    return data


def _run_identity(run_dir: Path) -> dict[str, Any]:
    config = _read_json(run_dir / "run_identity.json").get("baseline_config") or {}
    parameters = config.get("recipe_parameters") or {}
    return {
        "profile": config.get("algorithm_profile"),
        "cell": parameters.get("cell"),
        "seed": config.get("seed"),
        "run_algorithm": config.get("run_algorithm"),
        "task_id": config.get("task_id"),
        "lambda": (parameters.get("campaign_values") or {}).get("lambda"),
        "weights": {arm: (config.get(block) or {}).get("lambda") for arm, block in WEIGHT_BLOCKS.items()},
        "total_transitions": (config.get("training") or {}).get("total_transitions"),
        "grid_condition": (config.get("managed_checkpoint_grid") or {}).get("condition"),
        "scope": parameters.get("scope"),
        "train_terrain": parameters.get("family"),
    }


def _identity_reasons(run_dir: Path, identity: dict[str, Any], cell: DesignCell, design: Design) -> list[str]:
    expected = {
        "run_algorithm": cell.run_algorithm,
        "task_id": design.task_id,
        "lambda": cell.lam,
        "grid_condition": cell.condition,
    }
    reasons = [
        f"{run_dir.name}: {name} {identity[name]!r}, recipe {cell.recipe} needs {value!r}"
        for name, value in expected.items()
        if identity[name] != value
    ]
    if cell.arm in WEIGHT_BLOCKS and identity["weights"][cell.arm] != cell.lam:
        reasons.append(
            f"{run_dir.name}: effective {WEIGHT_BLOCKS[cell.arm]}.lambda "
            f"{identity['weights'][cell.arm]!r}, recipe declares {cell.lam!r}"
        )
    return reasons


def _source(
    run_dir: Path,
    logs_root: Path | None,
    evidence: Path | None,
    *,
    grid_only: bool = False,
    rescore_evidence: Iterable[Path] = (),
) -> SourceRef:
    logs_root = logs_root or run_dir.parent.parent
    evidence = evidence or logs_root / "receipts" / "runtime-evidence.json"
    artifact_map = {"/workspace/logs": str(logs_root)}
    if evidence.is_file():
        artifact_map[EVIDENCE_KEY] = str(evidence)
    if grid_only:
        artifact_map[RESCORE_KEY] = "off"
    elif rescore_evidence:
        # Each cell binds to the receipt its runtime-verification.json recorded.
        artifact_map[CANDIDATES_KEY] = os.pathsep.join(
            str(path) for path in (evidence, *rescore_evidence) if Path(path).is_file()
        )
    return SourceRef(
        source_id="grid",
        kind="managed_grid",
        declared_path=GRID_DIR,
        condition=None,
        schema="managed-checkpoint-grid",
        axis_mapping={},
        run_dir=run_dir,
        resolved_path=run_dir / GRID_DIR,
        artifact_map=artifact_map,
    )


def rescore_name(run_dir: Path, *, grid_only: bool) -> str | None:
    """The run's one re-score directory name, None without one or in grid-only mode."""
    if grid_only:
        return None
    found = rescore_dirs(run_dir)
    if len(found) > 1:
        raise SelectionRefused(
            [f"{run_dir.name}: {len(found)} re-score directories {[p.name for p in found]}; "
             "which one holds the thesis numbers is ambiguous"]
        )
    return found[0].name if found else None


def score_run(
    run_dir: Path,
    cell: DesignCell,
    design: Design,
    *,
    proof: bool,
    logs_root: Path | None = None,
    evidence: Path | None = None,
    rescore: str | None = None,
    rescore_evidence: Iterable[Path] = (),
) -> RunScore:
    """The final mixed native task return of one verified run, or a refusal.

    `rescore` names the run's re-score directory, None in grid-only mode or
    without one; the reader overlays it (see the module doc).
    """
    identity = _run_identity(run_dir)
    complete_path = run_dir / "run_complete.json"
    if not complete_path.is_file():
        raise SelectionRefused([f"{run_dir.name}: no run_complete.json; the run has not finished"])
    complete = _read_json(complete_path)
    provenance = _read_json(run_dir / "provenance.json")
    reasons = _identity_reasons(run_dir, identity, cell, design)
    if provenance.get("campaign") != design.campaign:
        reasons.append(
            f"{run_dir.name}: provenance campaign {provenance.get('campaign')!r}, "
            f"design is {design.campaign!r}"
        )
    budget = identity["total_transitions"]
    if not proof and budget != cell.campaign_total_transitions:
        reasons.append(
            f"{run_dir.name}: trained budget {budget!r} is not the campaign's "
            f"{cell.campaign_total_transitions!r}"
        )
    if complete.get("target_transitions") != budget:
        reasons.append(
            f"{run_dir.name}: run_complete target {complete.get('target_transitions')!r} "
            f"is not the resolved budget {budget!r}"
        )
    if reasons:
        raise SelectionRefused(reasons)

    source = _source(
        run_dir,
        logs_root,
        evidence,
        grid_only=rescore is None,
        rescore_evidence=rescore_evidence,
    )
    record = RunRecord(
        run_id=run_dir.name,
        run_dir=run_dir,
        label=run_dir.name,
        env_profile="",
        policy_profile=cell.profile,
        state="complete",
        task_id=design.task_id,
        sources=[source],
    )
    try:
        asset = read_source(source, record).typed_assets["managed_grid"]
    except AnalysisError as error:
        raise SelectionRefused([f"{run_dir.name}: {error}"]) from error

    training = asset["training"] or {}
    if training.get("training_seed") != cell.seed:
        reasons.append(
            f"{run_dir.name}: verified training seed {training.get('training_seed')!r}, "
            f"design cell {cell.index} needs {cell.seed}"
        )
    final = max(asset["grid"]["checkpoints"])
    actual = complete.get("actual_transitions")
    if asset["grid"]["requested_total_transitions"] != budget:
        reasons.append(
            f"{run_dir.name}: grid requested {asset['grid']['requested_total_transitions']!r} "
            f"transitions, the run's budget is {budget!r}"
        )
    if actual != final or not isinstance(actual, int) or actual < budget:
        reasons.append(
            f"{run_dir.name}: last grid checkpoint {final} is not the final checkpoint "
            f"(run_complete actual_transitions {actual!r}, budget {budget!r})"
        )
    lines = [
        line
        for line in aggregate_lines(record, source, asset)
        if line["transitions"] == final and line["metric"] == METRIC
    ]
    mixed = [line for line in lines if line["condition"] == PROTOCOL["condition"]]
    if not mixed:
        reasons.append(
            f"{run_dir.name}: final checkpoint {final} has no {PROTOCOL['condition']!r} "
            f"condition (scored: {sorted(line['condition'] for line in lines)})"
        )
    elif mixed[0]["state"] != "complete" or mixed[0]["unit"] != UNIT:
        reasons.append(
            f"{run_dir.name}: final mixed {METRIC} is {mixed[0]['state']} "
            f"({mixed[0]['reason']}), unit {mixed[0]['unit']!r}"
        )
    if reasons:
        raise SelectionRefused(reasons)
    line = mixed[0]
    return RunScore(
        run_dir=run_dir,
        cell=cell,
        final_transitions=final,
        score=float(line["equal_row_mean"]),
        valid_count=int(line["valid_count"]),
        requested_count=int(line["requested_count"]),
        cell_sources={
            f"{item['condition']} r{item['row']}": item["source"]
            for item in sorted(asset["cells"], key=lambda c: (c["condition"], c["row"]))
            if item["transitions"] == final
        },
        rescore=rescore,
    )


def collect_scores(
    design: Design,
    run_dirs: list[Path],
    *,
    proof: bool,
    logs_root: Path | None = None,
    evidence: Path | None = None,
    jobs: int = 1,
    grid_only: bool = False,
    rescore_evidence: Iterable[Path] = (),
) -> list[RunScore]:
    """Match run directories to design cells one-to-one and score each.

    The verifier recomputes every cell summary from its episodes (about 0.7 s
    a cell), so `jobs` > 1 verifies runs in parallel processes.
    """
    reasons = check_protocol(design, proof=proof)
    by_key = {cell.key: cell for cell in design.cells}
    matched: dict[tuple[str, str, int], list[Path]] = {}
    for run_dir in run_dirs:
        identity = _run_identity(run_dir)
        key = (identity["profile"], identity["cell"], identity["seed"])
        campaign = _read_json(run_dir / "provenance.json").get("campaign") if (
            run_dir / "provenance.json"
        ).is_file() else None
        if campaign != design.campaign:
            reasons.append(f"{run_dir}: run of campaign {campaign!r}, design is {design.campaign!r}")
            continue
        if key not in by_key:
            reasons.append(
                f"{run_dir}: (profile, cell, seed) {key} is not a cell of {design.campaign}"
            )
            continue
        matched.setdefault(key, []).append(run_dir)
    for cell in design.cells:
        found = matched.get(cell.key, [])
        if not found:
            reasons.append(
                f"missing cell {cell.index}: {cell.recipe} seed {cell.seed} has no run directory"
            )
        elif len(found) > 1:
            reasons.append(
                f"cell {cell.index}: {cell.recipe} seed {cell.seed} has {len(found)} runs: "
                + ", ".join(str(path) for path in found)
            )
    if reasons:
        raise SelectionRefused(reasons)
    rescores: dict[int, str | None] = {}
    for cell in design.cells:
        try:
            rescores[cell.index] = rescore_name(matched[cell.key][0], grid_only=grid_only)
        except SelectionRefused as refused:
            reasons.extend(refused.reasons)
    kinds = sorted({str(name) for name in rescores.values()})
    if not reasons and len(kinds) > 1:
        reasons.append(
            "runs read different sources for the re-scored conditions ("
            + "; ".join(
                f"{name}: cells {[i for i, n in rescores.items() if str(n) == name]}"
                for name in kinds
            )
            + "); copy back every re-score or pass --grid-only"
        )
    if reasons:
        raise SelectionRefused(reasons)
    tasks = [
        (
            matched[cell.key][0],
            cell,
            design,
            proof,
            logs_root,
            evidence,
            rescores[cell.index],
            rescore_evidence,
        )
        for cell in design.cells
    ]
    if jobs > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
            outcomes = list(pool.map(_score_task, tasks))
    else:
        outcomes = [_score_task(task) for task in tasks]
    scores = []
    for score, refused in outcomes:
        if score is None:
            reasons.extend(refused)
        else:
            scores.append(score)
    if reasons:
        raise SelectionRefused(reasons)
    return scores


def _score_task(task) -> tuple[RunScore | None, list[str]]:
    """One run's score or its refusal reasons; plain data, so it crosses processes."""
    run_dir, cell, design, proof, logs_root, evidence, rescore, rescore_evidence = task
    try:
        return score_run(
            run_dir,
            cell,
            design,
            proof=proof,
            logs_root=logs_root,
            evidence=evidence,
            rescore=rescore,
            rescore_evidence=rescore_evidence,
        ), []
    except SelectionRefused as refused:
        return None, refused.reasons


# ---------------------------------------------------------------- selection


def _row(lam: float, cell: str, scores: list[RunScore]) -> LambdaRow:
    scores = sorted(scores, key=lambda score: score.cell.seed)
    values = [score.score for score in scores]
    return LambdaRow(
        lam=lam,
        cell=cell,
        seeds=[score.cell.seed for score in scores],
        values=values,
        iqm=seed_statistics.iqm(values),
        ci=seed_statistics.bootstrap_iqm_ci(values),
        run_dirs=[str(score.run_dir) for score in scores],
    )


def choose(rows: list[LambdaRow]) -> tuple[float, float, str]:
    """(best λ, selected λ, reason) under the declared tie-break."""
    if not rows:
        raise SelectionRefused(["no λ to select from"])
    ordered = sorted(rows, key=lambda row: row.lam)
    best = max(ordered, key=lambda row: row.iqm)  # max keeps the first, smaller λ on ties
    if len(ordered) == 1:
        return best.lam, best.lam, "only one λ in the arm"
    missing = [row.lam for row in ordered if row.ci is None]
    if missing:
        raise SelectionRefused(
            [f"λ {missing}: {seed_statistics.INSUFFICIENT_SEEDS}; the tie-break needs a CI per λ"]
        )
    overlapping = [
        row
        for row in ordered
        if row.lam < best.lam and seed_statistics.intervals_overlap(row.ci, best.ci)
    ]
    if overlapping:
        chosen = overlapping[0]
        return best.lam, chosen.lam, (
            f"λ={_fmt(chosen.lam)} CI overlaps best λ={_fmt(best.lam)} CI; smaller λ wins"
        )
    return best.lam, best.lam, "highest IQM; no smaller λ has an overlapping CI"


def select(scores: list[RunScore]) -> list[ArmSelection]:
    """One selection per (student, guided arm); λ = 0 is shown as reference."""
    groups: dict[tuple[str, str, float | None], list[RunScore]] = {}
    for score in scores:
        groups.setdefault((score.cell.student, score.cell.arm, score.cell.lam), []).append(score)
    selections = []
    for student in ("trudi", "gaussian"):
        zero = [scores for (s, arm, _), scores in groups.items() if s == student and arm == "zero"]
        reference = _row(0.0, zero[0][0].cell.cell, zero[0]) if zero else None
        for arm in ("kd", "am"):
            rows = sorted(
                (
                    _row(lam, members[0].cell.cell, members)
                    for (s, a, lam), members in groups.items()
                    if s == student and a == arm
                ),
                key=lambda row: row.lam,
            )
            if not rows:
                continue
            best, selected, reason = choose(rows)
            selections.append(ArmSelection(student, arm, rows, reference, best, selected, reason))
    if not selections:
        raise SelectionRefused(["no KD or AM arm in the scored runs"])
    return selections


def run_selection(
    campaign_env: Path,
    paths: list[Path],
    *,
    root: Path,
    proof: bool = False,
    logs_root: Path | None = None,
    evidence: Path | None = None,
    jobs: int = 1,
    grid_only: bool = False,
    rescore_evidence: Iterable[Path] = (),
) -> tuple[Design, list[RunScore], list[ArmSelection]]:
    design = load_design(campaign_env, root)
    scores = collect_scores(
        design,
        find_run_dirs(paths),
        proof=proof,
        logs_root=logs_root,
        evidence=evidence,
        jobs=jobs,
        grid_only=grid_only,
        rescore_evidence=rescore_evidence,
    )
    return design, scores, select(scores)


# ---------------------------------------------------------------- output


def _fmt(lam: float) -> str:
    """The λ spelling the H1a campaign env accepts (0.005, 0.01, 1.0, 10.0)."""
    return repr(float(lam))


def _num(value: float | None) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:.3f}"


def _ci(ci: tuple[float, float] | None) -> str:
    return seed_statistics.INSUFFICIENT_SEEDS if ci is None else f"[{_num(ci[0])}, {_num(ci[1])}]"


def render(design: Design, scores: list[RunScore], selections: list[ArmSelection], *, proof: bool) -> str:
    final = sorted({score.final_transitions for score in scores})
    out = []
    if proof:
        out.append("PROOF ONLY: mechanics on non-campaign inputs; not a λ selection.")
    out += [
        f"campaign {design.campaign}, task {design.task_id}, {len(scores)} runs",
        f"protocol {PROTOCOL['id']}: condition {PROTOCOL['condition']}, final checkpoint "
        f"({', '.join(map(str, final))} transitions), {METRIC} [{UNIT}], per arm",
        f"tie-break: smallest λ whose CI overlaps the best λ's CI; "
        f"{seed_statistics.REDUCER_VERSION}, {seed_statistics.BOOTSTRAP_REPLICATES} seed-bootstrap "
        f"replicates, analysis seed {seed_statistics.ANALYSIS_SEED}",
        "headline label: selected on the same seeds",
        f"sources: {_sources_line(scores)}",
        "",
    ]
    for selection in selections:
        out.append(f"{selection.student} {selection.arm.upper()}")
        out.append(f"  {'λ':>8}  {'IQM':>10}  {'95% CI':>24}  seeds: values")
        shown = ([selection.reference] if selection.reference else []) + selection.rows
        for row in shown:
            mark = ""
            if row is selection.reference:
                mark = "  (λ=0 reference, not a candidate)"
            elif row.lam == selection.selected:
                mark = "  <- selected"
            elif row.lam == selection.best:
                mark = "  (best IQM)"
            seeds = ", ".join(f"s{seed}={_num(value)}" for seed, value in zip(row.seeds, row.values))
            out.append(f"  {_fmt(row.lam):>8}  {_num(row.iqm):>10}  {_ci(row.ci):>24}  {seeds}{mark}")
        out.append(f"  selected λ={_fmt(selection.selected)}: {selection.reason}")
        out.append("")
    assignment = " ".join(f"{s.variable}={_fmt(s.selected)}" for s in selections)
    flags = " ".join(
        f"--{s.student}-{s.arm}-lambda {_fmt(s.selected)}" for s in selections
    )
    prefix = "# PROOF ONLY, never submit: " if proof else ""
    out.append(f"{prefix}{assignment}")
    out.append(f"{prefix}deploy.sh h1a flags: {flags}")
    return "\n".join(out) + "\n"


def _sources_line(scores: list[RunScore]) -> str:
    rescores = sorted({score.rescore for score in scores if score.rescore})
    if not rescores:
        return f"every condition from {GRID_DIR}/"
    rescored = sorted(
        {
            key.split(" ")[0]
            for score in scores
            for key, source in score.cell_sources.items()
            if source != GRID_DIR
        }
    )
    return (
        f"{', '.join(rescored)} from {', '.join(r + '/' for r in rescores)}; "
        f"every other condition from {GRID_DIR}/"
    )


def as_json(design: Design, scores: list[RunScore], selections: list[ArmSelection], *, proof: bool) -> dict[str, Any]:
    def row(item: LambdaRow | None):
        if item is None:
            return None
        return {
            "lambda": item.lam,
            "cell": item.cell,
            "seeds": item.seeds,
            "values": item.values,
            "iqm": item.iqm,
            "ci95": list(item.ci) if item.ci else None,
            "ci_reason": None if item.ci else seed_statistics.INSUFFICIENT_SEEDS,
            "run_dirs": item.run_dirs,
        }

    return {
        "schema": "lambda-selection/v1",
        "proof_only": proof,
        "campaign": design.campaign,
        "task_id": design.task_id,
        "protocol": PROTOCOL,
        "metric": {"id": METRIC, "unit": UNIT},
        "statistics": seed_statistics.settings(),
        "sources": _sources_line(scores),
        "runs": [
            {
                "cell": score.cell.index,
                "recipe": score.cell.recipe,
                "seed": score.cell.seed,
                "run_dir": str(score.run_dir),
                "final_transitions": score.final_transitions,
                "score": score.score,
                "valid_episodes": score.valid_count,
                "requested_episodes": score.requested_count,
                "rescore": score.rescore,
                "cell_sources": score.cell_sources,
            }
            for score in scores
        ],
        "selections": [
            {
                "student": s.student,
                "arm": s.arm,
                "variable": s.variable,
                "best": s.best,
                "selected": s.selected,
                "selected_text": _fmt(s.selected),
                "reason": s.reason,
                "rows": [row(item) for item in s.rows],
                "reference": row(s.reference),
            }
            for s in selections
        ],
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Select the KD and AM λ per student from a finished campaign "
        "(D7.3 best_final_seed_iqm) and print the H1a assignment."
    )
    parser.add_argument("runs", nargs="+", type=Path, help="copied-back run dirs, or roots above them")
    parser.add_argument(
        "--campaign",
        type=Path,
        default=Path("containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env"),
        help="campaign env that defines the design (default: the final 42)",
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="scaldp tree the recipes resolve against")
    parser.add_argument(
        "--logs-root",
        type=Path,
        help="local root of the container's /workspace/logs (default: each run dir's grandparent)",
    )
    parser.add_argument(
        "--runtime-evidence",
        type=Path,
        help="runtime-evidence.json receipt (default: <logs-root>/receipts/runtime-evidence.json)",
    )
    parser.add_argument("--json", type=Path, help="also write the full selection record here")
    parser.add_argument(
        "--grid-only",
        action="store_true",
        help="ignore rescore-*/ directories and read every condition from managed-grid/",
    )
    parser.add_argument(
        "--rescore-evidence",
        type=Path,
        action="append",
        default=[],
        help="runtime-evidence.json of a deploy that ran the re-score; repeat for "
        "several deploys (each cell binds to the receipt it recorded)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="parallel run verifications (default: all cores)",
    )
    parser.add_argument(
        "--proof",
        action="store_true",
        help="mechanics proof on smoke inputs: admit recipes without a declared protocol "
        "and budgets below the campaign value; output is labelled and the H1a line commented",
    )
    args = parser.parse_args(argv)
    campaign = args.campaign if args.campaign.is_absolute() else args.root / args.campaign
    try:
        design, scores, selections = run_selection(
            campaign,
            args.runs,
            root=args.root,
            proof=args.proof,
            logs_root=args.logs_root,
            evidence=args.runtime_evidence,
            jobs=args.jobs,
            grid_only=args.grid_only,
            rescore_evidence=args.rescore_evidence,
        )
    except SelectionRefused as refused:
        print(f"REFUSED: {len(refused.reasons)} problem(s); no λ selected", file=sys.stderr)
        for reason in refused.reasons:
            print(f"  - {reason}", file=sys.stderr)
        return 2
    sys.stdout.write(render(design, scores, selections, proof=args.proof))
    if args.json:
        args.json.write_text(
            json.dumps(as_json(design, scores, selections, proof=args.proof), indent=2) + "\n"
        )
    return 0
