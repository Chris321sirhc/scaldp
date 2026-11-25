"""F14: the DMC reproduction overlay, our TruDi against the reference implementation.

F14 reads one pinned run set, `configs/results/f14-repro-run-set.json`
(`repro-run-set/v1`). The manifest names every frozen `eval_*.json` record the overlay
draws, by path under the paper-repro directory and by sha256, together with each seed's
W&B run id, both arms' code identity and the comparison estimator
(`paper-repro/repro/compare.py`). Every file goes through the published figures'
manifest check (`published_figures.verify_listed`) before it is read. A missing file,
an unlisted file or a byte difference refuses the figure, and nothing is substituted.

The run set is the accepted evidence of the reimplementation parity report
(`docs/reports/2026-09-07-reimplementation-parity`): WalkerRun and CartpoleBalance at
15M from the current-code campaign, and the five extension tasks at the accepted 10M
budget (job 6748416), each against the 9.83M prefix of the 15M reference trajectory.
Ant-Flat is outside the seven comparable tasks and is not drawn.

The plan check recomputes every endpoint with the estimator the report used and
compares it against the owner verdicts transcribed in
`configs/results/owner-results.yaml` (pinned by sha256 too). HopperHop is takeoff-only
(T34): it is drawn per seed with no IQM, no interval and no gap.

`pin()` writes the manifest from the records on disk and refuses a run set that breaks
the frozen-record contract (logging-authority, "Frozen evaluation records").
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from . import style as figures

from .method_figures import TEXT_WIDTH_IN, _save, _write_csv
from .published_figures import (
    PublishedInputError,
    _require,
    _sha256,
    _write_checks,
    verify_listed,
)
from .style import mpl

SCHEMA = "repro-run-set/v1"
REGISTER_ID = "F14"
# Relative to the scaldp source root.
MANIFEST_PATH = Path("configs/results/f14-repro-run-set.json")
OWNER_FILE = "configs/results/owner-results.yaml"
# Relative to the paper-repro directory (the --repro root).
ESTIMATOR = "repro/compare.py"
METRIC = "episode_return_ode_100"
SAMPLER, ODE_COEF, NUM_EPISODES = "ode", 1.0, 1024
SEEDS = (1000, 2000, 3000, 4000, 5000)
ARMS = ("ours", "reference")
ARM_LABEL = {"ours": "ours (scaldp TruDi)", "reference": "reference implementation"}
ARM_COLOUR = {"ours": figures.PALETTE[0], "reference": figures.PALETTE[1]}

OURS = {
    "code": "scaldp TruDi, paper-repro `ours` arm",
    "commit": "816bd704f97ab23b5ae14f97bd9f58c58feb282e",
    "record_key": "trudi_sha",
}
REFERENCE = {
    "code": "TruDi upstream, vendored as paper-repro/vendor/trudi-b564c531",
    "commit": "b564c531575be7149a88a31f520f798bd32b3118",
    "record_key": "vendor_commit",
    "archive": "artifacts/trudi/trudi.zip",
    "archive_sha256": "b148b2c6a9ce368e3a31c1cf7168a3935f1173f4e725677125bf2482b46f0246",
    "trainer": "src/torchrl/reppo_dime_rev_kl.py --config-name=reppo_dime_torch",
    "lineage": "paper-repro/docs/P0-reference-arm-lineage.md",
}
# Gates the frozen record cannot decide (logging-authority, "Gate surfaces").
UNAVAILABLE_GATES = (
    "return_mean",
    "return_std",
    "episode_length_max",
    "terminated_fraction",
    "velocity_tracking_error_mean",
    "velocity_tracking_error_yaw_mean",
    "fall_rate",
)
UNAVAILABLE_REASON = "no surface carries this metric for this family"

EXTENSION = "runs/screen-10m-6748416"


@dataclass(frozen=True)
class TaskSpec:
    task: str
    role: str
    budget: str
    final_step: int
    ours_dir: str
    percentage: bool = True  # False: takeoff-only, no IQM, interval or gap (T34)

    @property
    def reference_dir(self) -> str:
        return f"runs/{self.task}/reference"

    def arm_dir(self, arm: str) -> str:
        return self.ours_dir if arm == "ours" else self.reference_dir

    @property
    def owner_row(self) -> str:
        return f"dmc-{self.task.lower()}"


# The accepted evidence of the 2026-09-07 parity report, in its row order.
RUN_SET: tuple[TaskSpec, ...] = (
    TaskSpec("WalkerRun", "repair target", "15M", 14_417_920, "runs/WalkerRun/ours"),
    TaskSpec("CartpoleBalance", "control", "15M", 14_417_920, "runs/CartpoleBalance/ours"),
    TaskSpec("BallInCup", "regression check", "accepted 10M", 9_830_400, f"{EXTENSION}/BallInCup/ours"),
    TaskSpec("FingerSpin", "generalisation test", "accepted 10M", 9_830_400, f"{EXTENSION}/FingerSpin/ours"),
    TaskSpec("ReacherEasy", "regression check", "accepted 10M", 9_830_400, f"{EXTENSION}/ReacherEasy/ours"),
    TaskSpec("CheetahRun", "regression check", "accepted 10M", 9_830_400, f"{EXTENSION}/CheetahRun/ours"),
    TaskSpec(
        "HopperHop",
        "hard-exploration read",
        "accepted 10M",
        9_830_400,
        f"{EXTENSION}/HopperHop/ours",
        percentage=False,
    ),
)

_RECORD_NAME = re.compile(r"^seed(\d+)/eval_(\d+)\.json$")


def _identity(arm: str) -> dict[str, str]:
    return OURS if arm == "ours" else REFERENCE


def _record_problems(
    record: dict[str, Any], spec: TaskSpec, arm: str, seed: int, step: int
) -> list[str]:
    """What breaks the frozen-record contract or this slot of the run set."""
    where = f"{spec.task}/{arm}/seed{seed}/eval_{step}.json"
    problems = []
    expected = {
        "task": spec.task,
        "arm": arm,
        "seed": seed,
        "step": step,
        "sampler": SAMPLER,
        "ode_coef": ODE_COEF,
        "num_episodes": NUM_EPISODES,
        _identity(arm)["record_key"]: _identity(arm)["commit"],
    }
    for key, value in expected.items():
        if record.get(key) != value:
            problems.append(f"{where}: {key} is {record.get(key)!r}, expected {value!r}")
    if not record.get("wandb_run"):
        problems.append(f"{where}: no wandb_run (an invalid evidence record)")
    if not isinstance(record.get(METRIC), (int, float)):
        problems.append(f"{where}: {METRIC} is {record.get(METRIC)!r}")
    return problems


# ---------------------------------------------------------------- pinning


def pin(repro_root: Path, source_root: Path) -> dict[str, Any]:
    """The manifest for the run set as it sits under `repro_root`; refuses a broken set."""
    files: dict[str, str] = {}
    tasks, problems = [], []
    for spec in RUN_SET:
        arms = {}
        for arm in ARMS:
            base = repro_root / spec.arm_dir(arm)
            seeds: dict[int, set[str]] = {}
            steps: dict[int, set[int]] = {}
            for path in sorted(base.glob("seed*/eval_*.json")):
                match = _RECORD_NAME.match(path.relative_to(base).as_posix())
                if match is None:
                    continue
                seed, step = int(match.group(1)), int(match.group(2))
                if step > spec.final_step:
                    continue  # past the accepted budget: not read, so not pinned
                record = json.loads(path.read_text(encoding="utf-8"))
                problems += _record_problems(record, spec, arm, seed, step)
                seeds.setdefault(seed, set()).add(str(record.get("wandb_run")))
                steps.setdefault(seed, set()).add(step)
                files[path.relative_to(repro_root).as_posix()] = _sha256(path)
            if tuple(sorted(seeds)) != SEEDS:
                problems.append(f"{spec.task}/{arm}: seeds {sorted(seeds)}, expected {list(SEEDS)}")
            for seed, ids in seeds.items():
                if len(ids) != 1:
                    problems.append(f"{spec.task}/{arm}/seed{seed}: records of {len(ids)} runs {sorted(ids)}")
            grids = {tuple(sorted(s)) for s in steps.values()}
            if len(grids) != 1:
                problems.append(f"{spec.task}/{arm}: seeds do not share one step grid")
            grid = sorted(set.intersection(*steps.values())) if steps else []
            if spec.final_step not in grid:
                problems.append(f"{spec.task}/{arm}: no record at the final step {spec.final_step}")
            arms[arm] = {
                "dir": spec.arm_dir(arm),
                "commit": _identity(arm)["commit"],
                "wandb_runs": {str(seed): sorted(ids)[0] for seed, ids in sorted(seeds.items())},
                "steps": grid,
            }
        if arms["ours"]["steps"] != arms["reference"]["steps"]:
            problems.append(f"{spec.task}: ours and reference evaluate at different steps")
        tasks.append(
            {
                "task": spec.task,
                "role": spec.role,
                "budget": spec.budget,
                "final_step": spec.final_step,
                "evaluation": "percentage" if spec.percentage else "takeoff-only (T34)",
                "owner_row": spec.owner_row,
                "arms": arms,
            }
        )
    estimator = repro_root / ESTIMATOR
    if not estimator.is_file():
        problems.append(f"estimator {ESTIMATOR} missing under {repro_root}")
    else:
        files[ESTIMATOR] = _sha256(estimator)
    owner = source_root / OWNER_FILE
    if not owner.is_file():
        problems.append(f"{OWNER_FILE} missing under {source_root}")
    if problems:
        raise PublishedInputError(f"run set not pinnable: {problems[:10]}")
    return {
        "schema_version": SCHEMA,
        "register_id": REGISTER_ID,
        "title": "Reproduction overlay vs reference implementation",
        "source_report": "docs/reports/2026-09-07-reimplementation-parity/report.html",
        "metric": METRIC,
        "protocol": {"sampler": SAMPLER, "ode_coef": ODE_COEF, "num_episodes": NUM_EPISODES},
        "seeds": list(SEEDS),
        "estimator": {
            "path": ESTIMATOR,
            "functions": ["iqm", "bootstrap_ci", "overlaps"],
            "gate": "relative IQM gap <= 5% and overlapping 95% bootstrap intervals",
        },
        "ours": {k: v for k, v in OURS.items() if k != "record_key"},
        "reference": {k: v for k, v in REFERENCE.items() if k != "record_key"},
        "owner": {"path": OWNER_FILE, "sha256": _sha256(owner)},
        "tasks": tasks,
        "files": [{"path": p, "sha256": h} for p, h in sorted(files.items())],
    }


def write_manifest(manifest: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- reading


@dataclass
class ReproRunSet:
    """The pinned run set, read only through manifest-verified files."""

    manifest_path: Path
    repro_root: Path
    source_root: Path
    manifest: dict[str, Any] = field(init=False)
    _hashes: dict[str, str] = field(init=False)
    _read: dict[str, str] = field(init=False, default_factory=dict)
    _owner_read: dict[str, str] = field(init=False, default_factory=dict)
    _compare: ModuleType | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not self.manifest_path.is_file():
            raise PublishedInputError(f"no run-set manifest at {self.manifest_path}")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != SCHEMA:
            raise PublishedInputError(f"{self.manifest_path} is not {SCHEMA}")
        self._hashes = {item["path"]: item["sha256"] for item in self.manifest["files"]}
        declared = [spec.task for spec in RUN_SET]
        pinned = [task["task"] for task in self.manifest["tasks"]]
        if pinned != declared:
            raise PublishedInputError(f"manifest tasks {pinned} are not the run set {declared}")

    def verified(self, name: str) -> Path:
        return verify_listed(self.repro_root, name, self._hashes, self._read)

    def record(self, task: dict[str, Any], arm: str, seed: int, step: int) -> dict[str, Any]:
        name = f"{task['arms'][arm]['dir']}/seed{seed}/eval_{step}.json"
        return json.loads(self.verified(name).read_text(encoding="utf-8"))

    def estimator(self) -> ModuleType:
        """paper-repro's compare.py, the bytes the manifest pins."""
        if self._compare is None:
            path = self.verified(self.manifest["estimator"]["path"])
            spec = importlib.util.spec_from_file_location("_f14_compare", path)
            module = importlib.util.module_from_spec(spec)
            # compare.py declares dataclasses, which look their module up by name.
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            self._compare = module
        return self._compare

    def owner_rows(self) -> dict[str, dict[str, Any]]:
        import yaml

        owner = self.manifest["owner"]
        path = verify_listed(
            self.source_root, owner["path"], {owner["path"]: owner["sha256"]}, self._owner_read
        )
        rows = yaml.safe_load(path.read_text(encoding="utf-8"))["rows"]
        return {row["id"]: row for row in rows}

    def provenance(self) -> dict[str, Any]:
        return {
            "manifest": str(self.manifest_path),
            "manifest_sha256": _sha256(self.manifest_path),
            "repro_root": str(self.repro_root),
            "ours": self.manifest["ours"],
            "reference": self.manifest["reference"],
            "files": [
                {"path": p, "sha256": h}
                for p, h in sorted({**self._read, **self._owner_read}.items())
            ],
        }


# ---------------------------------------------------------------- series and checks


@dataclass
class Series:
    """One task's two arms: arm -> seed -> {step: value}."""

    task: dict[str, Any]
    values: dict[str, dict[int, dict[int, float]]]

    def at(self, arm: str, step: int):
        import numpy as np

        return np.array([self.values[arm][seed][step] for seed in SEEDS], dtype=float)


def load_series(run_set: ReproRunSet) -> tuple[list[Series], list[str]]:
    """Every pinned record, checked against its manifest slot and the record contract."""
    specs = {spec.task: spec for spec in RUN_SET}
    out, problems = [], []
    for task in run_set.manifest["tasks"]:
        spec = specs[task["task"]]
        values: dict[str, dict[int, dict[int, float]]] = {}
        for arm in ARMS:
            pinned = task["arms"][arm]
            if pinned["commit"] != _identity(arm)["commit"]:
                problems.append(f"{spec.task}/{arm}: pinned commit {pinned['commit']} is not the run set's")
            for seed in SEEDS:
                for step in pinned["steps"]:
                    record = run_set.record(task, arm, seed, step)
                    problems += _record_problems(record, spec, arm, seed, step)
                    if record.get("wandb_run") != pinned["wandb_runs"][str(seed)]:
                        problems.append(
                            f"{spec.task}/{arm}/seed{seed}/eval_{step}.json: wandb_run "
                            f"{record.get('wandb_run')!r} is not the pinned {pinned['wandb_runs'][str(seed)]!r}"
                        )
                    values.setdefault(arm, {}).setdefault(seed, {})[step] = float(record[METRIC])
        if task["final_step"] != spec.final_step or spec.final_step not in task["arms"]["ours"]["steps"]:
            problems.append(f"{spec.task}: final step is not {spec.final_step}")
        if task["arms"]["ours"]["steps"] != task["arms"]["reference"]["steps"]:
            problems.append(f"{spec.task}: ours and reference evaluate at different steps")
        out.append(Series(task, values))
    return out, problems


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_INTERVAL = re.compile(r"^\s*(-?[\d.]+)\s*\((-?[\d.]+),\s*(-?[\d.]+)\)")
_GAP = re.compile(r"([\d.]+)%")


def endpoint(series: Series, compare: ModuleType) -> dict[str, Any]:
    """The final-step reading, seed values first (logging-authority: per seed before aggregate)."""
    task = series.task
    step = task["final_step"]
    row: dict[str, Any] = {"task": task["task"], "step": step, "evaluation": task["evaluation"]}
    for arm in ARMS:
        values = series.at(arm, step)
        row[arm] = {
            "seeds": {str(s): float(v) for s, v in zip(SEEDS, values)},
            "wandb_runs": task["arms"][arm]["wandb_runs"],
        }
        if task["evaluation"] == "percentage":
            low, high = compare.bootstrap_ci(values)
            row[arm].update(iqm=compare.iqm(values), ci95=[low, high])
    if task["evaluation"] == "percentage":
        ours, ref = row["ours"], row["reference"]
        row["gap"] = abs(ours["iqm"] - ref["iqm"]) / max(abs(ref["iqm"]), 1e-9)
        row["overlap"] = bool(compare.overlaps(tuple(ours["ci95"]), tuple(ref["ci95"])))
        row["formal_pass"] = row["gap"] <= compare.GATE and row["overlap"]
    return row


def _owner_failures(reading: dict[str, Any], owner: dict[str, Any]) -> list[str]:
    """Recomputed endpoint against the owner verdict, at the owner's one decimal."""
    name, failures = reading["task"], []
    if reading["evaluation"] != "percentage":
        # Takeoff-only: the owner quotes the one seed that leaves the floor, per arm.
        for arm in ARMS:
            quoted = _NUMBER.findall(owner[arm].split(";")[-1])
            best = f"{max(reading[arm]['seeds'].values()):.1f}"
            if not quoted or quoted[-1] != best:
                failures.append(f"{name}/{arm}: best seed {best} is not the owner's {owner[arm]!r}")
        return failures
    for arm in ARMS:
        observed = [f"{reading[arm]['iqm']:.1f}"]
        match = _INTERVAL.match(str(owner[arm]))
        quoted = list(match.groups()) if match else _NUMBER.findall(str(owner[arm]))[:1]
        if match:
            observed += [f"{v:.1f}" for v in reading[arm]["ci95"]]
        if observed != quoted:
            failures.append(f"{name}/{arm}: {observed} is not the owner's {owner[arm]!r}")
    gap = _GAP.search(str(owner["gap"]))
    if gap is None or gap.group(1) != f"{reading['gap'] * 100:.1f}":
        failures.append(f"{name}: gap {reading['gap'] * 100:.1f}% is not the owner's {owner['gap']!r}")
    if ("intervals overlap" in str(owner["gap"])) != reading["overlap"]:
        failures.append(f"{name}: interval overlap {reading['overlap']} disagrees with {owner['gap']!r}")
    if str(owner["status"]).startswith("PASS") != reading["formal_pass"]:
        failures.append(f"{name}: formal gate {reading['formal_pass']} disagrees with {owner['status']!r}")
    return failures


def check_reproduction(run_set: ReproRunSet) -> tuple[dict[str, Any], list[Series]]:
    series, failures = load_series(run_set)
    compare = run_set.estimator()
    owners = run_set.owner_rows()
    readings = []
    for one in series:
        reading = endpoint(one, compare)
        owner = owners.get(one.task["owner_row"])
        if owner is None:
            failures.append(f"{one.task['task']}: no owner row {one.task['owner_row']}")
        else:
            failures += _owner_failures(reading, owner)
        readings.append(reading)
    checks = {
        "check": "Every pinned eval record matches its run-set slot, seed W&B id and code commit; "
        "the final-step IQM, 95% interval, gap and formal gate recomputed with the pinned "
        "estimator reproduce the owner verdicts",
        "tolerance": "owner's one decimal",
        "metric": METRIC,
        "gates_read": [METRIC, "episode_length (frozen-record name of episode_length_mean)"],
        "gates_unavailable": {gate: UNAVAILABLE_REASON for gate in UNAVAILABLE_GATES},
        "records": sum(
            len(t["arms"][arm]["steps"]) * len(SEEDS) for t in run_set.manifest["tasks"] for arm in ARMS
        ),
        "endpoints": readings,
        "failures": failures,
        "passed": not failures,
    }
    return checks, series


# ---------------------------------------------------------------- figure


def _curve_rows(series: list[Series], compare: ModuleType) -> list[list[Any]]:
    rows = []
    for one in series:
        task = one.task
        percentage = task["evaluation"] == "percentage"
        for arm in ARMS:
            for step in task["arms"][arm]["steps"]:
                values = one.at(arm, step)
                stats = ["", "", ""]
                if percentage:
                    low, high = compare.bootstrap_ci(values)
                    stats = [f"{compare.iqm(values):.6g}", f"{low:.6g}", f"{high:.6g}"]
                rows.append(
                    [task["task"], task["role"], arm, step, *stats, *(f"{v:.6g}" for v in values)]
                )
    return rows


def reproduction_figure(run_set: ReproRunSet, out_dir: Path) -> list[Path]:
    """F14: return against environment steps per task, both arms, seeds and seed IQM."""
    checks, series = check_reproduction(run_set)
    _require(checks)
    compare = run_set.estimator()
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ["task", "role", "arm", "step", "iqm", "ci95_low", "ci95_high", *(f"seed_{s}" for s in SEEDS)]
    rows = _curve_rows(series, compare)
    data = _write_csv(out_dir / f"{REGISTER_ID}-data.csv", header, rows)

    plt = mpl()
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH_IN, 3.9))
    for ax, one in zip(axes.flat, series):
        task = one.task
        percentage = task["evaluation"] == "percentage"
        for arm in ARMS:
            own = [r for r in rows if r[0] == task["task"] and r[2] == arm]
            x = [r[3] / 1e6 for r in own]
            for column in range(len(SEEDS)):
                ax.plot(x, [float(r[7 + column]) for r in own], color=ARM_COLOUR[arm],
                        lw=0.5, alpha=0.35 if percentage else 0.8)
            if percentage:
                ax.fill_between(x, [float(r[5]) for r in own], [float(r[6]) for r in own],
                                color=figures.LIGHT_FILL, alpha=0.2, lw=0)
                ax.plot(x, [float(r[4]) for r in own], color=ARM_COLOUR[arm], lw=1.2)
        title = task["task"] if percentage else f"{task['task']} (takeoff only)"
        ax.set_title(title, loc="left", fontsize=8)
        ax.tick_params(labelsize=7)
        figures.style_axes_eval(ax, None, "")
        ax.set_xlim(left=0)
    for ax in axes[1]:
        ax.set_xlabel("env steps (M)", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("ODE return", fontsize=7)
    legend = axes.flat[-1]
    legend.axis("off")
    for arm in ARMS:
        legend.plot([], [], color=ARM_COLOUR[arm], lw=1.2, label=ARM_LABEL[arm])
    legend.plot([], [], color=figures.INK_3, lw=0.5, label="single seed")
    legend.fill_between([], [], [], color=figures.LIGHT_FILL, alpha=0.2, label="seed IQM, 95% CI")
    legend.legend(loc="center", frameon=False, fontsize=7)
    files = _save(fig, out_dir, REGISTER_ID)
    checks["inputs"] = run_set.provenance()
    return files + [data, _write_checks(out_dir / f"{REGISTER_ID}-checks.json", checks)]


def render(run_set: ReproRunSet, out_dir: Path) -> list[Path]:
    with figures.scope("full"):
        return reproduction_figure(run_set, out_dir)
