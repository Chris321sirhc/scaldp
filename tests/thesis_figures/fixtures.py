"""Toy campaign fixtures for the thesis figure pipeline (standard library only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

ITERATION_TRANSITIONS = 262_144


def metrics_rows(
    iterations: int = 6, *, kd: bool = False, media_at: int | None = 3
) -> list[dict]:
    rows = []
    for iteration in range(1, iterations + 1):
        row = {
            "iteration": iteration,
            "transitions": iteration * ITERATION_TRANSITIONS,
            "Perf/collection_time": 10.0 + iteration,
            "Perf/learning_time": 5.0,
            "Perf/total_fps": 12_000.0,
            "trudi/policy_entropy": 18.0 - iteration,
            "trudi/actor_loss": 0.5 / iteration,
            "trudi/critic_loss": 2.0 / iteration,
            "trudi/entropy_temperature": 0.01,
            "Episode_Reward/track_linear_velocity": 0.1 * iteration,
            "Episode_Reward/action_rate_l2": -0.01 * iteration,
            "Train/mean_reward": float(iteration),
        }
        if kd:
            row["trudi/guided_kd/loss"] = 0.2 / iteration
        rows.append(row)
        if media_at == iteration:
            rows.append(
                {
                    "video": {
                        "type": "Video",
                        "path": "videos/train/rl-video-step-1.mp4",
                    },
                    "iteration": iteration,
                    "transitions": iteration * ITERATION_TRANSITIONS - 1000,
                }
            )
    return rows


RESOLVED_CONFIG = """algorithm_profile: {profile}
contract:
  actor_observation_dim: 47
  critic_observation_dim: 1222
  action_dim: 12
  teacher_observation_dim: 5093
  observation_schema_version: 2
  camera_shape:
  - 1
  - 58
  - 87
task_id: Unitree-Go2-Rough-G1Cmd-Depth
"""


def run_name(seed: int = 0, task: int = 21, algo: str = "trudi-base") -> str:
    return f"go2-depth.g1cmd.{algo}-mixed-uniformnoise-s{seed}-job16783128-{task}"


def write_identity(
    run_dir: Path,
    *,
    profile: str = "gaussian_reverse_base",
    cell: str = "zero_kd",
    seed: int = 0,
    kd_lambda: float | None = None,
    am_lambda: float | None = None,
) -> None:
    run_algorithm = "trudi-action-matching" if cell.startswith("am") else "trudi-base"
    config = {
        "algorithm_profile": profile,
        "seed": seed,
        "run_algorithm": run_algorithm,
        "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
        "recipe_parameters": {
            "cell": cell,
            "campaign_values": {"lambda": kd_lambda or am_lambda},
        },
        "training": {"total_transitions": 150_000_000},
        "managed_checkpoint_grid": {"condition": "mixed"},
    }
    if kd_lambda is not None:
        config["guided_distillation"] = {"lambda": kd_lambda}
    if am_lambda is not None:
        config["action_matching"] = {"lambda": am_lambda}
    (run_dir / "run_identity.json").write_text(
        json.dumps({"baseline_config": config}), encoding="utf-8"
    )
    (run_dir / "resolved_config.yaml").write_text(
        RESOLVED_CONFIG.format(profile=profile), encoding="utf-8"
    )


def write_slurm_log(
    campaign: Path, task: int, gpu: str = "NVIDIA A100-SXM4-80GB"
) -> None:
    logs = campaign / "slurm-logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"train-camp-16783128_{task}.out").write_text(
        f'Warp init\n     "cuda:0"   : "{gpu}" (79 GiB, sm_80, mempool enabled)\n',
        encoding="utf-8",
    )


def write_run(
    runs: Path,
    name: str,
    *,
    seed: int = 0,
    wandb_run_id: str = "abcd1234",
    rows: list[dict] | None = None,
    complete: bool = True,
    identity: dict | None = None,
) -> Path:
    run_dir = runs / name
    run_dir.mkdir(parents=True)
    if identity is not None:
        write_identity(run_dir, seed=seed, **identity)
    rows = metrics_rows() if rows is None else rows
    (run_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    if complete:
        (run_dir / "run_complete.json").write_text(
            json.dumps(
                {
                    "schema_version": "trudi-run-complete/v2",
                    "algorithm": "trudi-base",
                    "profile": "gaussian_reverse_base",
                    "task": "Unitree-Go2-Rough-G1Cmd-Depth",
                    "seed": seed,
                    "actual_transitions": rows[-1]["transitions"],
                    "evaluations_failed": 0,
                    "final_checkpoint": f"/workspace/logs/camp/{name}/model_final.pt",
                    "expected_iterations": len(rows),
                    "actual_iterations": len(rows),
                    "source_commit": "0" * 40,
                    "wandb_run_id": wandb_run_id,
                    "slurm_job_id": "1",
                    "slurm_array_task_id": name.rsplit("-", 1)[-1]
                    if name[-1].isdigit()
                    else "0",
                }
            ),
            encoding="utf-8",
        )
    return run_dir


def write_wandb_offline(campaign: Path, run_id: str) -> Path:
    offline = campaign / "wandb" / f"offline-run-20261021_000000-{run_id}"
    (offline / "files" / "media" / "videos").mkdir(parents=True)
    (offline / f"run-{run_id}.wandb").write_bytes(b"\x00binary")
    return offline


def constants_record() -> dict:
    """A structurally valid thesis-constants/v1 record for pipeline tests.

    Toy numbers, not the code's: tests of the real constants build them with
    `scaldp.tooling.thesis_constants.build()` and need torch."""
    eta = [0.01 * (step + 1) for step in range(8)]
    kappa = [1.0 - value / 6.25 for value in eta]
    d = [2.0 * value for value in eta]
    big_k, big_v, k, v = [], [], 1.0, 0.0
    for a, b in zip(kappa, d):
        k, v = k * a, a * a * v + b
        big_k.append(k)
        big_v.append(v)
    return {
        "schema_version": "thesis-constants/v1",
        "config": "fixture",
        "sources": [],
        "trudi_chain": {
            "steps": 8,
            "initial_std": 2.5,
            "prior_variance": 6.25,
            "r": list(range(1, 9)),
            "eta": eta,
            "kappa": kappa,
            "d": d,
            "K": big_k,
            "V": big_v,
        },
        "action_box": {
            "joints": ["FL_hip_joint", "FL_thigh_joint"],
            "families": ["stairs", "slopes"],
            "measurements": [
                {
                    "family": "stairs",
                    "condition": "c",
                    "p1": [-0.5, -1.2],
                    "p99": [0.4, 1.5],
                },
                {
                    "family": "slopes",
                    "condition": "c",
                    "p1": [-0.3, -1.0],
                    "p99": [0.6, 2.0],
                },
            ],
            "lower": [-1.0, -1.84],
            "upper": [1.0, 2.64],
            "b": [0.0, 0.4],
            "c": [1.0, 2.24],
            "floor_binds": [[True, True], [False, False]],
            "ctrlrange": {"lower": [-8.0, -14.0], "upper": [9.0, 15.0]},
            "delta": 0.02,
        },
        "observation_footprints": {
            "teacher_scan": {
                "x": [-0.8, 2.2],
                "y": [-0.5, 0.5],
                "resolution": 0.1,
                "rays": 341,
            },
            "critic_scan": {
                "x": [-0.8, 2.2],
                "y": [-1.5, 1.5],
                "resolution": 0.1,
                "rays": 961,
            },
            "camera": {
                "base_height": 0.3,
                "mount": [0.35, 0.0, 0.1],
                "pitch_down_deg": 42.5,
                "fovx_deg": 79.5,
                "fovy_deg": 58.0,
                "corners": [[0.5, -0.3], [0.5, 0.3], [2.0, 1.25], [2.0, -1.25]],
                "ground_x": [0.5, 2.0],
            },
        },
    }


def write_constants(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(constants_record()), encoding="utf-8")
    return path


# ---------------------------------------------------------------- published results

RESULT_STUDENTS = ("gaussian", "trudi")
RESULT_ARMS = (("zero", ("0.0",)), ("kd", ("0.005", "0.01", "0.02")), ("am", ("0.1", "1.0", "10.0")))
RESULT_CONDITIONS = ("stairs", "slopes", "rough", "waves", "mixed")
RESULT_ROWS = ("0", "3", "6", "9")
RESULT_METRICS = (
    "task_return_v1",
    "fall_v1",
    "survived_to_horizon_v1",
    "tracking_xy_v1",
    "tracking_yaw_v1",
)


def _group(student: str, arm: str, lam: str) -> str:
    head = {"gaussian": "G", "trudi": "T"}[student]
    if arm == "zero":
        return f"{head}-0"
    return f"{head}-{arm.upper()} {float(lam):g}"


def _row_value(student, arm, lam, seed, condition, metric, row) -> float:
    """A deterministic toy value; nothing here is a measurement."""
    base = {"task_return_v1": 20.0, "fall_v1": 0.05, "survived_to_horizon_v1": 0.7,
            "tracking_xy_v1": 0.3, "tracking_yaw_v1": 0.25}[metric]
    shift = (RESULT_STUDENTS.index(student) * 3 + [a for a, _ in RESULT_ARMS].index(arm)
             + float(lam)) * 0.01 + seed * 0.003 + RESULT_CONDITIONS.index(condition) * 0.002
    return base * (1.0 + shift) * (1.0 - 0.05 * RESULT_ROWS.index(row))


def _write_rows(path: Path, header: list[str], rows: list[list]) -> None:
    import csv

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_results_scope(root: Path, scope_id: str = "fixture") -> Path:
    """A small, self-consistent published scope (results-manifest/v1) for tests.

    Toy numbers only. Cross-file relations hold the way the real pipeline's do:
    a run's condition value is the equal-row mean of its terrain rows, summaries
    carry seed-iqm/v1 of the seed values, matrix cells repeat the summaries."""

    from scaldp.analysis.seed_statistics import iqm

    root.mkdir(parents=True, exist_ok=True)
    summaries, cells, seeds_out, rows_out, selection = [], [], [], [], []
    for student in RESULT_STUDENTS:
        for arm, lambdas in RESULT_ARMS:
            for lam in lambdas:
                group = _group(student, arm, lam)
                for condition in RESULT_CONDITIONS:
                    for metric in RESULT_METRICS:
                        per_seed = []
                        for seed in range(3):
                            run = f"{student}-{arm}-{lam}-s{seed}"
                            row_values = [
                                _row_value(student, arm, lam, seed, condition, metric, r)
                                for r in RESULT_ROWS
                            ]
                            value = sum(row_values) / len(row_values)
                            per_seed.append(value)
                            seeds_out.append([student, arm, lam, seed, group, condition,
                                              metric, value, "u", 400, 400, run, 150208512,
                                              "", scope_id])
                            for r, rv in zip(RESULT_ROWS, row_values):
                                regime = ("rescore-waves_surface_lift_v1"
                                          if condition in ("mixed", "waves") else "managed-grid")
                                rows_out.append([run, group, student, arm, arm, lam, seed,
                                                 group, "gpu", condition, r, 150208512,
                                                 metric, "u", rv, 0.0, rv, rv, 100, 100,
                                                 "", regime, "", "", "", scope_id])
                        centre = iqm(per_seed)
                        low, high = min(per_seed), max(per_seed)
                        summaries.append([student, arm, lam, condition, metric, group, 3,
                                          *per_seed, centre, low, high, "u", 1200, 1200,
                                          scope_id])
                        if metric == "task_return_v1":
                            cells.append([scope_id, student, arm, lam, condition, metric,
                                          *per_seed, centre, low, high, 0.0, 50.0,
                                          "native_reward"])
            if arm != "zero":
                headline = "0.005" if arm == "kd" else "0.1"
                for lam in lambdas:
                    selection.append([scope_id, student, arm, "mixed", "task_return_v1",
                                      lam, 0, 0, 0, headline, headline, "", "available",
                                      headline, "fixture", "2026-11-02"])
    # matrix cells carry the teacher's equal-row mean in every row
    teacher = []
    for condition in RESULT_CONDITIONS:
        for r in RESULT_ROWS:
            teacher.append(["routed_teacher_reference", condition, r, "task_return_v1",
                            50.0, "native_reward", 200, 1.0, "fixture", scope_id])
        teacher.append(["routed_teacher_reference", condition, "equal-row mean",
                        "task_return_v1", 50.0, "native_reward", 800, 0.5, "fixture",
                        scope_id])
    files = {
        "summaries.csv": (["student", "arm", "lambda", "condition", "metric", "group", "n",
                           "seed0", "seed1", "seed2", "iqm", "ci95_low", "ci95_high", "unit",
                           "valid_observations", "requested_observations", "scope_id"],
                          summaries),
        "matrix-cells.csv": (["scope_id", "student", "arm", "lambda", "condition", "metric",
                              "seed0", "seed1", "seed2", "iqm", "ci95_low", "ci95_high",
                              "delta_vs_zero", "teacher_value", "unit"], cells),
        "seed-values.csv": (["student", "arm", "lambda", "seed", "group", "condition",
                             "metric", "value", "unit", "valid_observations",
                             "requested_observations", "run_id", "transitions",
                             "summary_paths", "scope_id"], seeds_out),
        "row-metrics.csv": (["run_id", "label", "student", "arm", "cell", "lambda", "seed",
                             "group", "gpu", "condition", "terrain_row", "transitions",
                             "metric", "unit", "mean", "population_sd", "trial_ci95_low",
                             "trial_ci95_high", "valid_count", "requested_count",
                             "invalid_reasons", "spawn_regime", "condition_fingerprint",
                             "summary_path", "summary_sha256", "scope_id"], rows_out),
        "teacher-reference.csv": (["role", "condition", "terrain_row", "metric", "value",
                                   "unit", "valid_count", "trial_se", "source", "scope_id"],
                                  teacher),
        "lambda-selection.csv": (["scope_id", "student", "arm", "condition", "metric",
                                  "lambda", "iqm", "ci95_low", "ci95_high", "best_lambda",
                                  "selected_lambda", "reason", "status", "headline_lambda",
                                  "headline_reason", "headline_as_of"], selection),
    }
    files.update(_h1a_tables(scope_id))
    files.update(_efficiency_tables(seeds_out, scope_id))
    files.update(_core_tables(files, seeds_out, scope_id))
    for name, (header, rows) in files.items():
        _write_rows(root / name, header, rows)
    _write_histories(root / "diagnostic-histories.csv.gz", scope_id)
    # The all-plan renderer takes one fixture directory. Publish its independent
    # tiered input as well as the ordinary scope input, each with its own manifest.
    write_tiered_results_scope(root)
    rewrite_results_manifest(root, scope_id)
    return root


def _efficiency_tables(seeds_out: list[list], scope_id: str) -> dict:
    """curves, auc, auc summaries and compute for the toy runs (T6, F24)."""
    from scaldp.analysis.seed_statistics import iqm

    grid = [15_000_000 * k for k in range(1, 11)]
    runs = sorted({(r[0], r[1], r[2], r[3], r[11]) for r in seeds_out})  # student, arm, lam, seed, run
    curves, auc, compute = [], [], []
    per_group: dict[tuple, list[float]] = {}
    for student, arm, lam, seed, run in runs:
        values = [10.0 + 0.1 * k + seed for k in range(len(grid))]
        if run == runs[0][4]:
            values = [0.0] * len(grid)  # one deliberately right-censored seed
        curves += [[run, arm, lam, seed, t, v, "fixture", student, scope_id]
                   for t, v in zip(grid, values)]
        area = sum(0.5 * (a + b) * (t1 - t0)
                   for a, b, t0, t1 in zip(values, values[1:], grid, grid[1:]))
        norm = area / (grid[-1] - grid[0])
        if student == "gaussian":
            auc.append([run, arm, lam, seed, grid[0], grid[-1], area, norm, "fixture",
                        "trapezoids", "available", student, scope_id])
            per_group.setdefault((arm, lam), []).append(norm)
        compute.append([run, student, arm, lam, seed, "GPU-A" if seed else "GPU-B", 150208512,
                        1000.0 + seed, 2000.0, 3000.0 + seed, 573, 575, 573, 573, "fixture",
                        scope_id])
    summaries = [[arm, lam, *vals, iqm(vals), min(vals), max(vals), "fixture", "available",
                  "gaussian", scope_id] for (arm, lam), vals in sorted(per_group.items())]
    common = [[arm, lam, *vals, iqm(vals), min(vals), max(vals), "fixture", "gaussian", scope_id]
              for (arm, lam), vals in sorted(per_group.items())]
    return {
        "curves.csv": (["run_id", "arm", "weight", "seed", "transitions", "value", "source",
                        "student", "scope_id"], curves),
        "auc.csv": (["run_id", "arm", "weight", "seed", "first_transitions",
                     "last_transitions", "auc_return_transitions", "normalized_auc", "source",
                     "method", "status", "student", "scope_id"], auc),
        "auc-summaries.csv": (["arm", "weight", "seed0", "seed1", "seed2", "iqm", "ci95_low",
                               "ci95_high", "source", "status", "student", "scope_id"],
                              summaries),
        "common-window-auc-summaries.csv": (["arm", "weight", "seed0", "seed1", "seed2", "iqm",
                                             "ci95_low", "ci95_high", "source", "student",
                                             "scope_id"], common),
        "compute.csv": (["run_id", "student", "arm", "weight", "seed", "gpu", "transitions",
                         "collection_seconds", "learning_seconds", "component_seconds",
                         "updates", "telemetry_rows", "collection_count", "learning_count",
                         "source", "scope_id"], compute),
    }


def _write_histories(path: Path, scope_id: str) -> None:
    """Training histories for the guided runs: AM reward parts (shaped = task +
    matching exactly), per-family KD losses, score error by step, projection."""
    import csv
    import gzip

    families = ("stairs", "slopes", "rough", "waves")
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["run_id", "student", "arm", "weight", "seed", "transitions",
                         "raw_key", "value", "source", "source_line", "scope_id"])
        for student in RESULT_STUDENTS:
            for arm, lambdas in RESULT_ARMS:
                for lam in lambdas:
                    for seed in range(3):
                        run = f"{student}-{arm}-{lam}-s{seed}"
                        for step in range(1, 41):
                            for key, total in (("Perf/collection_time", 1000.0 + seed),
                                               ("Perf/learning_time", 2000.0)):
                                writer.writerow([run, student, arm, lam, seed,
                                    step * 3_750_000, key, total / 40, "fixture", step, scope_id])
            for arm, lambdas in RESULT_ARMS[1:]:
                for lam in lambdas:
                    for seed in range(3):
                        run = f"{student}-{arm}-{lam}-s{seed}"
                        for step in range(1, 41):
                            t = step * 3_750_000
                            rows: dict[str, float] = {}
                            if arm == "am":
                                task, matching = 1.0 + 0.01 * step, -0.1 * float(lam)
                                rows.update({
                                    "trudi/teacher/task_reward_mean": task,
                                    "trudi/teacher/matching_reward_mean": matching,
                                    "trudi/teacher/shaped_reward_mean": task + matching,
                                })
                            else:
                                loss = "ell_a_active_mean" if student == "trudi" else "kl_active_mean"
                                for k, family in enumerate(families):
                                    rows[f"trudi/teacher/family/{family}/guided_kd/{loss}"] = 10.0 / step + k
                                    rows[f"trudi/teacher/family/{family}/guided_kd/active_rows"] = 100 + k
                                rows[f"trudi/teacher/guided_kd/{loss}"] = 10.0 / step + 1.5
                                rows["trudi/teacher/guided_kd/projection_fraction"] = 0.01
                                if student == "trudi":
                                    for r in range(1, 9):
                                        rows[f"trudi/teacher/guided_kd/score_sq_error_by_timestep/r{r}"] = 1.0 / r
                            for key, value in rows.items():
                                writer.writerow([run, student, arm, lam, seed, t, key, value,
                                                 "fixture", step, scope_id])


def rewrite_results_manifest(root: Path, scope_id: str = "fixture") -> None:
    """(Re)hash every file in a fixture scope into its manifest."""
    import hashlib

    outputs = [
        {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(root.iterdir())
        if path.is_file() and path.name != "manifest.json"
    ]
    manifest = {
        "schema_version": "results-manifest/v1",
        "scope_id": scope_id,
        "run_table_sha256": "0" * 64,
        "scaldp_commit": "fixture",
        "generated_at": "2026-11-04T00:00:00+00:00",
        "outputs": outputs,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _h1a_tables(scope_id):
    """Complete saved H1a contrast/point cells for the published figure plan."""
    contrasts, points = [], []
    for student in RESULT_STUDENTS:
        for arm, _ in RESULT_ARMS:
            for i, family in enumerate(("stairs", "slopes", "rough", "waves")):
                contrasts.append([scope_id, "H1a.1", family,
                                  f"{student} {arm}: four-terrain − single-terrain",
                                  "task_return_v1", i+1, i, i+2, student+"a", student+"b", "available"])
        for question in ("H1a.2", "H1a.2 single-terrain"):
            for i, family in enumerate(("stairs", "slopes", "rough", "waves")):
                contrasts.append([scope_id, question, family, student,
                                  "task_return_v1", i+1, i, i+2, student+"a", student+"b", "available"])
                points.append([scope_id, question, student, family, (i+1)/10,
                               i+1, i, i+2, student+"a", student+"b", "fixture-panel", "f"*64])
    return {
        "headline-contrasts.csv": (["scope_id", "question", "condition", "comparison", "metric", "estimate",
                                    "ci95_low", "ci95_high", "a_run_ids", "b_run_ids", "status"], contrasts),
        "h1a2-points.csv": (["scope_id", "question", "student", "family", "disagreement", "estimate",
                            "ci95_low", "ci95_high", "a_run_ids", "b_run_ids", "panel_id", "panel_fingerprint"], points),
    }


def _core_tables(files, seeds_out, scope_id):
    """Small published crossing, headline-contrast and annotation inputs."""
    from scaldp.analysis.seed_statistics import iqm

    header, raw = files["curves.csv"]
    curves = [dict(zip(header, row)) for row in raw]
    marks = []
    for run_id in sorted({r["run_id"] for r in curves}):
        own = sorted((r for r in curves if r["run_id"] == run_id),
                     key=lambda r: r["transitions"])
        r = own[0]
        for fraction in (0.7, 0.8, 0.9):
            threshold = fraction * 10
            at = next((p["transitions"] for p in own if p["value"] >= threshold), None)
            marks.append([run_id, r["student"], _group(r["student"], r["arm"], r["weight"]),
                          fraction, fraction == 0.8, threshold, at, at is None,
                          own[-1]["transitions"] if at is None else None,
                          r["arm"], r["weight"], r["seed"], False, False, "",
                          own[0]["transitions"], len(own), own[-1]["value"], scope_id])
    vectors = {}
    for r in seeds_out:
        if r[5] == "mixed" and r[6] == "task_return_v1":
            vectors.setdefault((r[0], r[1], float(r[2])), []).append(r[7])
    selected = {"am": 0.1, "kd": 0.005, "zero": 0.0}
    pairs = [(s, "kd", s, "am") for s in RESULT_STUDENTS]
    pairs += [("trudi", "kd", "gaussian", "kd")]
    pairs += [(s, "kd", s, "zero") for s in RESULT_STUDENTS]
    contrasts = []
    headline_header, h1a_rows = files["headline-contrasts.csv"]
    headline_rows, answers = [], []
    for s, a, t, b in pairs:
        left, right = vectors[(s, a, selected[a])], vectors[(t, b, selected[b])]
        contrasts.append(["mixed", s, a, selected[a], t, b, selected[b],
                          iqm(left) - iqm(right), min(left) - max(right),
                          max(left) - min(right), f"{s}/{a} minus {t}/{b}"])
        if b == "am":
            question, comparison = "H1b selected weights", f"{s} KD − AM"
            answers.append([question, comparison, "mixed", "task_return_v1", False, "", ""])
        elif s != t:
            question, comparison = "H2 headline mixed", "TruDi KD − Gaussian KD"
        else:
            question, comparison = "H1 headline mixed", f"{s} KD − scratch"
        run_ids = lambda student, arm: ";".join(
            r[11] for r in seeds_out
            if (r[0], r[1], float(r[2]), r[5], r[6]) ==
               (student, arm, selected[arm], "mixed", "task_return_v1"))
        headline_rows.append([scope_id, question, "mixed", comparison, "task_return_v1",
                              *contrasts[-1][7:10], run_ids(s, a), run_ids(t, b), "available"])
    terms = [vectors[(s, a, selected[a])]
             for s, a in (("trudi", "kd"), ("trudi", "zero"),
                          ("gaussian", "kd"), ("gaussian", "zero"))]
    estimate = sum(sign * iqm(v) for sign, v in zip((1, -1, -1, 1), terms))
    # Conservative toy intervals: extrema of independent arm combinations.
    low = min(terms[0]) - max(terms[1]) - max(terms[2]) + min(terms[3])
    high = max(terms[0]) - min(terms[1]) - min(terms[2]) + max(terms[3])
    crossing_header = ["run_id", "student", "group", "fraction", "headline",
                       "threshold", "crossing_transitions", "censored", "censored_at",
                       "arm", "lambda", "seed", "early_window_crossing",
                       "runtime_mismatch_crossing", "comparability_note",
                       "first_observed_transitions", "checkpoint_count", "final_return",
                       "scope_id"]
    return {
        "headline-contrasts.csv": (headline_header, h1a_rows + headline_rows),
        "hypothesis-answers.csv": (
            ["question", "contrast", "conditions", "metric", "weight_sensitive",
             "weight_sensitive_reason", "sweep_href"], answers),
        "crossings.csv": (crossing_header, marks),
        "headline-crossings.csv": (crossing_header, [row for row in marks if row[4]]),
        "contrasts.csv": (["condition", "a_student", "a_arm", "a_lambda", "b_student",
                          "b_arm", "b_lambda", "estimate", "ci95_low", "ci95_high",
                          "comparison"], contrasts),
        "fixed-weight-interactions.csv": (
            ["condition", "trudi_weight", "gaussian_weight", "contrast",
             "estimate", "ci95_low", "ci95_high"],
            [["mixed", 0.005, 0.005, "(T-KD − T-0) − (G-KD − G-0)", estimate, low, high]]),
    }


def write_tiered_results_scope(root: Path) -> Path:
    """Publish toy descriptive depth/blind rows and their tiered manifest."""
    import hashlib

    root.mkdir(parents=True, exist_ok=True)
    rows = []
    cells = [(c, str(r)) for c in RESULT_CONDITIONS for r in RESULT_ROWS] + [("mixed", "all")]
    for student in RESULT_STUDENTS:
        for arm in ("zero", "kd", "am"):
            for condition, terrain_row in cells:
                for metric in ("task_return_v1", "travel_v1/command_progress_efficiency"):
                    value = 1.2345 if metric == "task_return_v1" else .07123
                    rows.append(dict(
                        student=student, arm=arm, condition=condition, terrain_row=terrain_row,
                        metric=metric, scope_id="full", depth=value + 2, blind=2,
                        estimate=value, **{"lambda": {"zero": 0, "kd": .02, "am": 10}[arm]},
                        depth_condition_fingerprints='["depth"]',
                        blind_condition_fingerprints='["blind"]'))
    path = root / "depth-blind-pairs.csv"
    header = list(rows[0])
    _write_rows(path, header, [[r[k] for k in header] for r in rows])
    manifest = dict(
        schema_version="results-combined-manifest/v1",
        outputs=[dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())])
    (root / "combined-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root
