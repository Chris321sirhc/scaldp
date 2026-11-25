"""A small synthetic run-table/v2 for unit tests of every results package.

Shape: two students × three arms (zero at λ 0 only; kd and am at two λ each)
× three seeds = 30 final-cohort runs, three conditions (stairs, mixed, waves)
× two difficulty rows × two checkpoints × two metrics. Context: one teacher
attempt, one blind run, one historical pointer row. One deliberate gap: the
first checkpoint of `SYNTHETIC_UNCORRECTED_RUN` has only uncorrected mixed
cells, which `corrected_evals` must drop.

Values are a closed formula of the identity (`synthetic_value`), so a test can
recompute any expected number without reading the frames back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .schema import (
    CPE,
    DEFAULT_SPAWN_REGIME,
    NATIVE_RETURN,
    NOT_RECORDED,
    POINTER_COHORT,
    RUN_TABLE_SCHEMA,
    SCOPE_SCHEMA,
    WAVES_SURFACE_LIFT,
)

STUDENTS = ("trudi", "gaussian")
LAMBDAS = {"zero": (0.0,), "kd": (0.005, 0.01), "am": (0.1, 1.0)}
SEEDS = (0, 1, 2)
CONDITIONS = ("stairs", "mixed", "waves")
CORRECTED = ("mixed", "waves")
ROWS = (0, 3)
CHECKPOINTS = (1000, 2000)  # the last one is runs.transitions
METRIC_UNITS = {NATIVE_RETURN: "native_reward", CPE: "ratio"}
COHORT = "final-42"
SYNTHETIC_UNCORRECTED_RUN = "synthetic.trudi-kd-0.005-s0"
BLIND_RUN = "synthetic.gaussian-kd-0.005-blind-s0"
TEACHER_RUN = "synthetic.teacher-reference"
POINTER_RUN = "synthetic.historical-pointer"


def run_id(student: str, arm: str, lam: float, seed: int) -> str:
    return f"synthetic.{student}-{arm}-{lam:g}-s{seed}"


def synthetic_value(student: str, arm: str, lam: float, seed: int, condition: str,
                    row: int, transitions: int, metric: str) -> float:
    """Deterministic, distinct per identity; dyadic steps keep sums exact."""
    base = {"stairs": 20.0, "mixed": 15.0, "waves": 10.0}[condition] - 0.5 * row
    shift = {"zero": 0.0, "kd": 2.0, "am": 1.0}[arm] + lam + (0.25 if student == "gaussian" else 0.0)
    value = base + shift + 0.125 * seed + transitions / 1000.0
    return value / 40.0 if metric == CPE else value


def _run(rid: str, **fields: Any) -> dict[str, Any]:
    row = {
        "run_id": rid,
        "robot": "go2",
        "task_id": "go2-depth-synthetic",
        "family": "synthetic",
        "student": None,
        "arm": None,
        "lambda": None,
        "seed": None,
        "observation_profile": "depth",
        "site": "local",
        "job_id": None,
        "wandb_run_id": None,
        "transitions": CHECKPOINTS[-1],
        "status": "COMPLETED",
        "source_path": f"/synthetic/{rid}/manifest.json",
        "run_dir": f"/synthetic/{rid}",
        "env_profile": "go2_depth_velocity_v2",
        "policy_profile": "canonical_reverse_base",
        "group": None,
        "evaluation_status": "verified",
        "cohort": COHORT,
        "train_terrain": "mixed",
        "inputs_ablation": "none",
        "spawn_regime": DEFAULT_SPAWN_REGIME,
    }
    row.update(fields)
    return row


def _eval(rid: str, transitions: int, condition: str, row: int, metric: str, value: float,
          correction: str | None) -> dict[str, Any]:
    source = f"rescore-{correction}" if correction else "managed-grid"
    return {
        "run_id": rid,
        "transitions": transitions,
        "checkpoint_sha256": f"{rid}@{transitions}".encode().hex()[:64].ljust(64, "0"),
        "condition": condition,
        "protocol": f"{condition}-v1",
        "terrain_row": row,
        "terrain_family": condition,
        "observation_profile": "depth",
        "metric": metric,
        "statistic": "mean",
        "raw_key": None,
        "sample_count": None,
        "value": value,
        "unit": METRIC_UNITS[metric],
        "valid_count": 200,
        "requested_count": 200,
        "population_sd": 1.0,
        "trial_ci_95": [value - 0.1, value + 0.1],
        "invalid_reasons": {},
        "summary_path": f"/synthetic/{rid}/{source}/{transitions}/{condition}-{row}/summary.json",
        "summary_sha256": "0" * 64,
        "source": source,
        "condition_fingerprint": f"fp-{condition}-{row}",
        "declared_rows": list(ROWS),
        "declared_row_weights": [0.5, 0.5],
        "correction": correction,
    }


def _cells(rid: str, student: str, arm: str, lam: float, seed: int) -> list[dict[str, Any]]:
    out = []
    for transitions in CHECKPOINTS:
        for condition in CONDITIONS:
            gap = rid == SYNTHETIC_UNCORRECTED_RUN and transitions == CHECKPOINTS[0] and condition == "mixed"
            correction = WAVES_SURFACE_LIFT if condition in CORRECTED and not gap else None
            for row in ROWS:
                for metric in METRIC_UNITS:
                    value = synthetic_value(student, arm, lam, seed, condition, row, transitions, metric)
                    out.append(_eval(rid, transitions, condition, row, metric, value, correction))
    return out


def synthetic_frames() -> dict[str, Any]:
    """{"runs", "evals", "histories"} with run-table/v2 columns and attrs."""
    import pandas as pd

    from .schema import EVAL_COLUMNS_V2, HISTORY_COLUMNS_V2, RUN_COLUMNS_V2

    runs, evals, histories = [], [], []
    for student in STUDENTS:
        for arm, lambdas in LAMBDAS.items():
            for lam in lambdas:
                for seed in SEEDS:
                    rid = run_id(student, arm, lam, seed)
                    runs.append(_run(rid, student=student, arm=arm, **{"lambda": lam}, seed=seed,
                                     group=f"{student}-{arm}"))
                    evals.extend(_cells(rid, student, arm, lam, seed))
                    for transitions in CHECKPOINTS:
                        histories.append({
                            "run_id": rid, "key": "Train/mean_reward", "axis_kind": "transitions",
                            "axis_value": transitions, "transitions": transitions, "iteration": transitions // 100,
                            "value": synthetic_value(student, arm, lam, seed, "mixed", 0, transitions, NATIVE_RETURN),
                            "source_path": f"/synthetic/{rid}/metrics.jsonl", "source_sha256": "0" * 64,
                            "source_row": transitions // 100,
                        })
    # Blind run: same student/arm/λ as a final run, its own inputs_ablation group.
    runs.append(_run(BLIND_RUN, student="gaussian", arm="kd", **{"lambda": 0.005}, seed=0,
                     group="gaussian-kd", inputs_ablation="blind"))
    evals.extend(_cells(BLIND_RUN, "gaussian", "kd", 0.005, 0))
    # Teacher reference: one managed attempt per condition and row at one checkpoint.
    runs.append(_run(TEACHER_RUN, cohort="teacher-reference", policy_profile="ppo_reference"))
    for condition in CONDITIONS:
        correction = WAVES_SURFACE_LIFT if condition in CORRECTED else None
        for row in ROWS:
            for metric in METRIC_UNITS:
                value = synthetic_value("teacher", "zero", 0.0, 0, condition, row, CHECKPOINTS[-1], metric) + 5.0
                evals.append(_eval(TEACHER_RUN, CHECKPOINTS[-1], condition, row, metric, value, correction))
    # Historical pointer: identity only, no evidence.
    runs.append(_run(POINTER_RUN, cohort=POINTER_COHORT, train_terrain=NOT_RECORDED,
                     inputs_ablation=NOT_RECORDED, spawn_regime=NOT_RECORDED, transitions=None,
                     run_dir=None, evaluation_status="no_source", status="pointer"))
    frames = {
        "runs": pd.DataFrame(runs, columns=list(RUN_COLUMNS_V2)),
        "evals": pd.DataFrame(evals, columns=list(EVAL_COLUMNS_V2)),
        "histories": pd.DataFrame(histories, columns=list(HISTORY_COLUMNS_V2)),
    }
    for name, columns in {
        "runs": ("seed", "transitions"),
        "evals": ("transitions", "terrain_row", "valid_count", "requested_count"),
        "histories": ("transitions", "iteration", "source_row"),
    }.items():
        for column in columns:
            frames[name][column] = pd.array(frames[name][column], dtype="Int64")
    for frame in frames.values():
        frame.attrs = {"schema_version": RUN_TABLE_SCHEMA, "refusals": [], "inputs": []}
    return frames


def synthetic_scope_data(**overrides: Any) -> dict[str, Any]:
    """A `results-scope/v1` mapping that keeps the whole synthetic table."""
    data = {
        "schema_version": SCOPE_SCHEMA,
        "scope_id": "synthetic",
        "label": "Synthetic contract table",
        "cohorts": [COHORT],
        "context_cohorts": ["teacher-reference", POINTER_COHORT],
        "train_terrains": ["mixed"],
        "conditions": list(CONDITIONS),
        "condition_labels": {},
        "headline_condition": "mixed",
        "students": list(STUDENTS),
        "arms": list(LAMBDAS),
        "inputs_ablations": ["none", "blind"],
        "spawn_regimes": [DEFAULT_SPAWN_REGIME],
        "rows": list(ROWS),
        "required_corrections": {condition: WAVES_SURFACE_LIFT for condition in CORRECTED},
    }
    data.update(overrides)
    return data


def write_synthetic(directory: Path, frames: dict[str, Any] | None = None,
                    scope: dict[str, Any] | None = None) -> tuple[Path, str, Path]:
    """Write the pickle and scope YAML; returns (pickle path, its sha256, scope path)."""
    import yaml

    from ..hashing import sha256_file
    from ..run_table import save_table

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    table = directory / "runs.pkl"
    save_table(synthetic_frames() if frames is None else frames, table)
    scope_path = directory / "scope.yaml"
    scope_path.write_text(yaml.safe_dump(synthetic_scope_data() if scope is None else scope, sort_keys=False),
                          encoding="utf-8")
    return table, sha256_file(table)[0], scope_path
