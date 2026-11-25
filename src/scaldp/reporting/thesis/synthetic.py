"""Seeded synthetic campaign generator for the thesis figures (H-E154 step 2).

`write_campaign(root, seed=...)` writes a complete synthetic stand-in for the
final Go2 depth campaign under `root`: 42 runs — both students x
{zero, kd1-3, am1-3} x seeds 0-2, the cell set the canonical campaign env
names — each carrying its identity records, a `metrics.jsonl` mirror, a Slurm
log with the warp GPU banner, and a managed checkpoint grid whose every cell
is a saved attempt built by the real EF3 writer. The unchanged verifier
(`scaldp.eval.saved_results.read_verified_attempt`) checks those bytes at
read time; nothing here bypasses it. Beside the runs: one runtime-evidence
receipt every grid cell binds to by sha256, post-hoc clip sets for the stills
sheets, and the `thesis-reference-return/v1` file F2 reads. `campaign_env`
and `suite` point at the canonical repo configs so T5 renders the design's
own protocol map instead of a drifted copy.

Every measured value is invented here from `numpy.random.default_rng(seed)`:
a saturating curve per run plus noise, so the same seed writes
byte-identical files (canonical JSON, a fixed analysis seed and bootstrap
replicate count, deterministic clip encodings, no timestamps). Clip sets need
imageio; without it the renders tree exists but stays empty and R1-R3 fall
back to placeholder cards in `render --synthetic`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scaldp.eval.identity import build_trial_identity
from scaldp.eval.interfaces import EpisodeRecord, RunOutcome
from scaldp.eval.results import ResultWriter
from scaldp.eval.saved_results import digest, saved_trial

TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
# The container's recorded run root; run_complete.json and every attempt's
# declared checkpoint/producer path live under it, and runs_manifest's grid
# source relocates exactly this prefix onto the local run directory.
REMOTE_CAMP = "/workspace/logs/camp"
SPEC_ID = "go2-depth-checkpoint-grid"
SUITE_ID = "go2-depth-synthetic-v1"

CHECKPOINT_INTERVAL = 15_000_000
TOTAL_TRANSITIONS = 150_000_000
CHECKPOINTS = tuple(
    CHECKPOINT_INTERVAL * step for step in range(1, TOTAL_TRANSITIONS // CHECKPOINT_INTERVAL + 1)
)
ITERATION_TRANSITIONS = 7_500_000  # 20 trainer iterations cover the budget
GRID_ROWS = (0, 3, 6, 9)  # the suite's declared difficulty rows
ROW_WEIGHT = 0.25
EPISODES_PER_ROW = 2
HORIZON_STEPS = 1000
CONTROL_HZ = 50
METRIC_IDS = (
    "task_return_v1",
    "survival_v1",
    "fall_v1",
    "tracking_xy_v1",
    "tracking_yaw_v1",
    "travel_v1",
)
ANALYSIS_SEED = 0
BOOTSTRAP_REPLICATES = 200  # small on purpose: fixtures, not inference claims

# The final campaign's cell axis, as its recipes declare it: cell name ->
# (arm, lambda). Both students share it; zero declares no lambda.
LAMBDAS: dict[str, tuple[str, float | None]] = {
    "zero_kd": ("zero", None),
    "kd1": ("kd", 0.005),
    "kd2": ("kd", 0.01),
    "kd3": ("kd", 0.02),
    "am1": ("am", 0.1),
    "am2": ("am", 1.0),
    "am3": ("am", 10.0),
}
PROFILE_OF = {"trudi": "canonical_reverse_base", "gaussian": "gaussian_reverse_base"}
LOADER_OF = {"trudi": "go2_depth_trudi", "gaussian": "go2_depth_gaussian"}
ALGO_OF = {"zero": "trudi-base", "kd": "trudi-base", "am": "trudi-action-matching"}
GPU_OF = {"trudi": "NVIDIA A100-SXM4-80GB", "gaussian": "NVIDIA H100-80GB-HBM3"}
SLURM_JOB = "2400001"  # invented array job id; one task id per run
EPISODE_KEYS = (
    "path_length",
    "displacement",
    "straightness",
    "commanded_path",
    "path_efficiency",
    "displacement_efficiency",
    "command_progress",
    "command_progress_efficiency",
)
CLIP_FAMILIES = ("stairs", "waves")
CLIP_ROW = 5
CLIP_FRAMES = 10
CLIP_TRANSITIONS = (15_000_000, 150_000_000)  # early + final checkpoint
REFERENCE_RETURN = 100.0
# Invented final plateaus on a made-up 0-100 scale, round on purpose so no
# value can pass for a measured return. KD/AM beat zero, the arms peak at
# different lambdas, and the students differ where F7/F8 contrast them.
PLATEAU: dict[tuple[str, str], float] = {
    ("trudi", "zero_kd"): 90.0,
    ("trudi", "kd1"): 92.0,
    ("trudi", "kd2"): 96.0,
    ("trudi", "kd3"): 94.0,
    ("trudi", "am1"): 98.0,
    ("trudi", "am2"): 97.0,
    ("trudi", "am3"): 93.0,
    ("gaussian", "zero_kd"): 90.0,
    ("gaussian", "kd1"): 91.0,
    ("gaussian", "kd2"): 94.0,
    ("gaussian", "kd3"): 92.0,
    ("gaussian", "am1"): 97.0,
    ("gaussian", "am2"): 95.0,
    ("gaussian", "am3"): 91.0,
}
# One seed of one cell plateaus far below the 80% headline threshold
# (0.8 x REFERENCE_RETURN): F2 right-censors it at its last checkpoint.
CENSORED = ("trudi", "kd3", 1)
CENSORED_PLATEAU = 40.0


@dataclass(frozen=True)
class SyntheticCampaign:
    campaign: Path  # holds runs/ and slurm-logs/
    receipts: list[Path]  # the runtime-evidence receipt(s) the synthetic grids recorded (sha256 must match)
    renders: Path  # <renders>/<run name>/posthoc_manifest_*.json + mp4 clip sets
    reference_return: Path  # thesis-reference-return/v1 JSON for F2
    campaign_env: Path  # shaped like containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env
    suite: Path  # shaped like eval/configs/suites/go2-depth-final-v1.yaml
    runs: tuple[Path, ...] = field(default=())  # the 42 run directories, design order


def _design() -> list[dict[str, Any]]:
    """The 42 (student, cell, seed) runs, in the campaign env's array order."""
    runs = []
    for student in ("trudi", "gaussian"):
        for cell in ("zero_kd", "kd1", "kd2", "kd3", "am1", "am2", "am3"):
            for seed in (0, 1, 2):
                arm, lam = LAMBDAS[cell]
                index = len(runs)
                runs.append(
                    {
                        "student": student,
                        "profile": PROFILE_OF[student],
                        "loader": LOADER_OF[student],
                        "cell": cell,
                        "arm": arm,
                        "lambda": lam,
                        "seed": seed,
                        "algo": ALGO_OF[arm],
                        "index": index,
                        "task": str(100 + index),  # one array task id per run
                    }
                )
    return runs


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_name(spec: dict[str, Any]) -> str:
    return (
        f"go2-depth.g1cmd.{spec['algo']}-mixed-uniformnoise-s{spec['seed']}"
        f"-job{SLURM_JOB}-{spec['task']}"
    )


# ------------------------------------------------------------------ one run's records


def _identity_config(spec: dict[str, Any]) -> dict[str, Any]:
    """run_identity.json's baseline_config, shaped as the fixtures write it."""
    config: dict[str, Any] = {
        "algorithm_profile": spec["profile"],
        "seed": spec["seed"],
        "run_algorithm": spec["algo"],
        "task_id": TASK,
        "recipe_parameters": {
            "cell": spec["cell"],
            "campaign_values": {
                "lambda": spec["lambda"],
                "total_transitions": TOTAL_TRANSITIONS,
                "checkpoint_interval_transitions": CHECKPOINT_INTERVAL,
            },
        },
        "training": {
            "total_transitions": TOTAL_TRANSITIONS,
            "checkpoint_interval_transitions": CHECKPOINT_INTERVAL,
        },
        "managed_checkpoint_grid": {"condition": "mixed"},
    }
    if spec["arm"] == "kd":
        config["guided_distillation"] = {"lambda": spec["lambda"]}
    if spec["arm"] == "am":
        config["action_matching"] = {"lambda": spec["lambda"]}
    return config


RESOLVED_CONFIG_TEMPLATE = """algorithm_profile: {profile}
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


def _condition_facts() -> dict[str, Any]:
    """The grid cells' declared condition: the final suite's mixed condition,
    with an invented (small) episode count."""
    return {
        "id": "mixed",
        "robot": "go2",
        "factory_profile": "go2-g1cmd-mixed-v1",
        "observation_profiles": {
            "depth": {"task_id": TASK, "schema": 2, "diagnostic_teacher": "scan_actor"}
        },
        "protocol": "mixed_grid_v1",
        "terrain": {
            "families": ["stairs", "slopes", "rough", "waves"],
            "num_rows": 10,
            "num_cols": 20,
            "difficulty_range": [0.0, 1.0],
            "family_allocation": "uniform",
            "restrict_to_teacher_subterrains": True,
        },
        "rows": list(GRID_ROWS),
        "episodes": EPISODES_PER_ROW,
        "batch_envs": EPISODES_PER_ROW,
        "control_hz": CONTROL_HZ,
        "horizon_steps": HORIZON_STEPS,
        "scoring_reward": "native_go2_g1cmd_v1",
        "seeds": {"terrain": 0, "command": 0, "sensor": 0, "actor": 0},
        "row_weights": [ROW_WEIGHT] * len(GRID_ROWS),
        "metrics": list(METRIC_IDS),
    }


def _resolved_facts(
    spec: dict[str, Any], row: int, transitions: int, remote_run: str, checkpoint: Path
) -> dict[str, Any]:
    checkpoint_sha = digest(checkpoint)
    producer = (
        checkpoint.parent
        / "managed-grid"
        / str(transitions)
        / "producer.json"
    )
    provenance = {
        "checkpoint_format": "synthetic",
        "checkpoint_sha256": checkpoint_sha,
        "profile": spec["profile"],
        "source": {
            "path": f"{remote_run}/managed-grid/{transitions}/producer.json",
            "sha256": digest(producer),
        },
        "source_validated": True,
        "training_seed": spec["seed"],
        "training_task_id": TASK,
        "transitions": transitions,
        "wandb_run_id": spec["wandb_run_id"],
    }
    condition = _condition_facts()
    observation = {
        "profile": "depth",
        "schema_version": 2,
        "groups": {},
        "manager": {},
        "sensors": {},
    }
    policy = {
        "policy_id": "student",
        "robot": "go2",
        "training_task_id": TASK,
        "observation_profile": "depth",
        "observation": observation,
        "action": {"class": "synthetic"},
        "control_hz": CONTROL_HZ,
        "required_capabilities": ["task_reward", "end_flags", "twist", "fall", "travel"],
        "architecture": {"class": "synthetic", "profile": spec["profile"]},
        "normalizer": {},
        "sampler": "ode",
        "provenance": dict(provenance),
    }
    return {
        "cell": {
            "id": _cell_id(row),
            "spec_id": SPEC_ID,
            "suite_id": SUITE_ID,
            "policy": {
                "id": "student",
                "loader": spec["loader"],
                "observation_profile": "depth",
                "checkpoint": {
                    "path": f"{remote_run}/model_{transitions}.pt",
                    "sha256": checkpoint_sha,
                },
                "sampling": "ode",
                "provenance": dict(provenance),
            },
            "condition": condition,
            "row": row,
            "episodes": EPISODES_PER_ROW,
            "weight": ROW_WEIGHT,
        },
        "policy": policy,
        "pins": {
            "parent_commit": "a" * 40,
            "env_commit": "b" * 40,
            "image_digest": "sha256:" + "c" * 64,
        },
        "world": {
            "scene": {"terrain": {"rows": list(GRID_ROWS)}, "entities": {"robot": {"name": "go2 synthetic"}}},
            "events": {"reset_base": {"fields": {}}},
            "commands": {"twist": {"ranges": {}}},
            "terminations": {"fell_over": {"synthetic": True}},
            "episode_length_s": HORIZON_STEPS / CONTROL_HZ,
            "sim": {"dt": 0.005},
            "decimation": 4,
            "rewards": {"task": {"synthetic": True}},
        },
        "observation": observation,
        "action": {"class": "synthetic"},
        "capabilities": ["task_reward", "end_flags", "twist", "fall", "travel"],
        "provenance": {
            "target_task_id": TASK,
            "training_task_id": TASK,
            "factory_profile": "go2-g1cmd-mixed-v1",
            "seed_streams": "shared_env_rng",
            "batch_partition": "one_episode_per_env; final batch may be smaller",
            "physics_device": "cpu",
            "batch_seed_convention": "(role_seed + batch_index) mod 2**32",
            "source_validation_owner": "EF2",
        },
        "runtime_options": {"device": "cpu"},
        "batches": [
            {
                "batch_index": 0,
                "start_trial_id": 0,
                "num_envs": EPISODES_PER_ROW,
                "env_seed": 0,
                "actor_seed": 0,
            }
        ],
    }


def _cell_id(row: int) -> str:
    seed_slug = "terrain0-command0-sensor0-actor0"
    return f"{SPEC_ID}--student--mixed--r{row}--{seed_slug}"


def _episode_metrics(rng, task_return: float, sat: float, fell: bool, steps: int) -> dict[str, Any]:
    path = max(0.2, 2.5 + 4.0 * sat + float(rng.normal(0, 0.25)))
    displacement_fraction = float(rng.uniform(0.78, 0.92))
    commanded = max(1.0, 5.0 + 3.0 * sat + float(rng.normal(0, 0.2)))
    progress_fraction = float(rng.uniform(0.85, 0.95))
    return {
        "task_return_v1": {"value": round(task_return, 4)},
        "survival_v1": {
            "survived_to_horizon": float(not fell and steps >= HORIZON_STEPS),
            "survival_seconds": round(steps / CONTROL_HZ, 3),
        },
        "fall_v1": {"value": float(fell)},
        "tracking_xy_v1": {"value": round(max(0.02, 0.34 - 0.2 * sat + rng.normal(0, 0.02)), 4)},
        "tracking_yaw_v1": {"value": round(max(0.01, 0.18 - 0.1 * sat + rng.normal(0, 0.01)), 4)},
        "travel_v1": {
            "path_length": round(path, 4),
            "displacement": round(path * displacement_fraction, 4),
            "straightness": round(displacement_fraction, 4),
            "commanded_path": round(commanded, 4),
            "path_efficiency": round(path / commanded, 4),
            "displacement_efficiency": round(path * displacement_fraction / commanded, 4),
            "command_progress": round(commanded * progress_fraction, 4),
            "command_progress_efficiency": round(progress_fraction, 4),
            "travel_episodes": 1,
        },
    }


def _write_attempt(
    spec: dict[str, Any],
    row: int,
    transitions: int,
    remote_run: str,
    checkpoint: Path,
    evidence_sha: str,
    rng,
    target: float,
    sat: float,
) -> Path:
    """One verified saved attempt via the real EF3 writer."""
    directory = checkpoint.parent / "managed-grid" / str(transitions) / "out" / _cell_id(row)
    resolved = _resolved_facts(spec, row, transitions, remote_run, checkpoint)
    writer = ResultWriter(
        directory,
        requested={"schema": "eval-spec/v1", "id": SPEC_ID, "synthetic": True},
        resolved=resolved,
        policy=resolved["policy"],
        metric_ids=METRIC_IDS,
        requested_count=EPISODES_PER_ROW,
        analysis_seed=ANALYSIS_SEED,
        bootstrap_replicates=BOOTSTRAP_REPLICATES,
    )
    records = []
    for trial in range(EPISODES_PER_ROW):
        fell = bool(rng.random() < 0.2 * (1.0 - sat) + 0.03)
        steps = HORIZON_STEPS if not fell else int(rng.integers(150, 950))
        task_return = target + float(rng.normal(0, 4.0))
        record = EpisodeRecord(
            cell_id=_cell_id(row),
            trial_id=trial,
            batch_index=0,
            env_id=trial,
            env_seed=0,
            actor_seed=0,
            task_return=round(task_return, 4),
            steps=steps,
            terminated=fell,
            truncated=False,
            horizon_censored=False,
            terminal={"fell_over": fell},
            metrics=_episode_metrics(rng, task_return, sat, fell, steps),
        )
        writer.episode(record)
        records.append(record)
    writer.outcome(
        RunOutcome(
            cell_id=_cell_id(row),
            state="complete",
            requested=EPISODES_PER_ROW,
            records=tuple(records),
            batches=tuple(),
            error=None,
        )
    )
    identity = build_trial_identity(saved_trial(resolved))
    (directory / "identity.json").write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_json(
        directory / "runtime-verification.json",
        {
            "verified": True,
            "kind": "oci",
            "evidence_sha256": evidence_sha,
            "container_id": "d" * 64,
        },
    )
    return directory


def _write_metrics_mirror(run_dir: Path, spec: dict[str, Any], rng) -> None:
    """metrics.jsonl: 20 iterations of trainer telemetry, invented shapes."""
    iterations = TOTAL_TRANSITIONS // ITERATION_TRANSITIONS
    kd = spec["arm"] == "kd"
    lines = []
    for iteration in range(1, iterations + 1):
        progress = iteration / iterations
        row = {
            "iteration": iteration,
            "transitions": iteration * ITERATION_TRANSITIONS,
            "Perf/collection_time": round(38.0 + 2.0 * progress + rng.normal(0, 1.0), 3),
            "Perf/learning_time": round(21.0 + progress + rng.normal(0, 0.5), 3),
            "Perf/total_fps": round(90000.0 + 5000.0 * progress, 1),
            "trudi/policy_entropy": round(12.0 - 8.0 * progress + rng.normal(0, 0.3), 4),
            "trudi/actor_loss": round(max(0.01, 0.65 * (1.0 - progress) + rng.normal(0, 0.02)), 5),
            "trudi/critic_loss": round(2.5 * (1.0 - progress) + 0.1 + rng.normal(0, 0.05), 5),
            "trudi/entropy_temperature": round(0.012 * (1.0 - progress) + 0.002, 5),
            "trudi/reverse_kl": round(max(0.001, 0.15 * math.exp(-3.0 * progress) + rng.normal(0, 0.005)), 5),
            "Episode_Reward/track_linear_velocity": round(0.12 + 0.35 * progress + rng.normal(0, 0.02), 4),
            "Episode_Reward/action_rate_l2": round(-0.14 + 0.08 * progress + rng.normal(0, 0.01), 4),
            "Train/mean_reward": round(1.0 + 7.0 * progress + rng.normal(0, 0.3), 4),
        }
        if kd:
            row["trudi/guided_kd/loss"] = round(
                0.3 * math.exp(-2.0 * progress) + 0.02 + rng.normal(0, 0.01), 5
            )
        lines.append(json.dumps(row, sort_keys=True))
    (run_dir / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_run(
    run_dir: Path, spec: dict[str, Any], evidence_sha: str, rng
) -> None:
    """One complete synthetic run directory, as the copyback would shape it."""
    spec["wandb_run_id"] = rng.bytes(4).hex()
    name = _run_name(spec)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "run_identity.json", {"baseline_config": _identity_config(spec)})
    (run_dir / "resolved_config.yaml").write_text(
        RESOLVED_CONFIG_TEMPLATE.format(profile=spec["profile"]), encoding="utf-8"
    )
    _write_json(
        run_dir / "run_complete.json",
        {
            "schema_version": "trudi-run-complete/v2",
            "algorithm": spec["algo"],
            "profile": spec["profile"],
            "task": TASK,
            "seed": spec["seed"],
            "target_transitions": TOTAL_TRANSITIONS,
            "actual_transitions": TOTAL_TRANSITIONS,
            "expected_iterations": TOTAL_TRANSITIONS // ITERATION_TRANSITIONS,
            "actual_iterations": TOTAL_TRANSITIONS // ITERATION_TRANSITIONS,
            "evaluations_expected": len(CHECKPOINTS) * len(GRID_ROWS),
            "evaluations_written": len(CHECKPOINTS) * len(GRID_ROWS),
            "evaluations_failed": 0,
            "clips_written": 0,
            "final_checkpoint": f"{REMOTE_CAMP}/{name}/model_final.pt",
            "source_commit": "0" * 40,
            "wandb_project": "chrismitschmiss",
            "wandb_run_id": spec["wandb_run_id"],
            "slurm_job_id": SLURM_JOB,
            "slurm_array_task_id": spec["task"],
        },
    )
    _write_metrics_mirror(run_dir, spec, rng)

    # The run's return curve: a saturating approach to an invented plateau.
    plateau = PLATEAU[(spec["student"], spec["cell"])]
    if (spec["student"], spec["cell"], spec["seed"]) == CENSORED:
        plateau = CENSORED_PLATEAU
    plateau += float(rng.uniform(-1.5, 1.5))
    tau = float(rng.uniform(40_000_000.0, 50_000_000.0))

    remote_run = f"{REMOTE_CAMP}/{name}"
    grid_records = []
    for transitions in CHECKPOINTS:
        checkpoint = run_dir / f"model_{transitions}.pt"
        checkpoint.write_bytes(f"synthetic checkpoint {name} {transitions}\n".encode())
        grid_dir = run_dir / "managed-grid" / str(transitions)
        _write_json(
            grid_dir / "producer.json",
            {
                "checkpoint_sha256": digest(checkpoint),
                "resolved_config": {"algorithm_profile": spec["profile"], "task_id": TASK, "seed": spec["seed"]},
            },
        )
        sat = 1.0 - math.exp(-transitions / tau)
        cells = []
        for row in GRID_ROWS:
            row_offset = 3.0 if row == GRID_ROWS[0] else (-3.0 if row == GRID_ROWS[-1] else 0.0)
            target = 10.0 + (plateau - 10.0) * sat + row_offset
            _write_attempt(spec, row, transitions, remote_run, checkpoint, evidence_sha, rng, target, sat)
            cells.append(_cell_id(row))
        grid_records.append(
            {
                "transitions": transitions,
                "checkpoint_sha256": digest(checkpoint),
                "cells": cells,
            }
        )
    _write_json(
        run_dir / "managed-grid" / "grid.json",
        {
            "state": "complete",
            "checkpoints": grid_records,
            "requested_interval_transitions": CHECKPOINT_INTERVAL,
            "requested_total_transitions": TOTAL_TRANSITIONS,
        },
    )


# ------------------------------------------------------------------ receipts, clips, reference


def _write_evidence(root: Path) -> Path:
    """The runtime-evidence receipt every grid cell's record binds to."""
    receipt = root / "receipts" / "runtime-evidence.json"
    _write_json(
        receipt,
        {
            "schema": "eval-runtime-evidence/v1",
            "kind": "oci",
            "container": {"Id": "d" * 64},
            "synthetic": True,
        },
    )
    return receipt


def _clip_name(prefix: str, family: str, transitions: int, column: int) -> str:
    return f"{prefix}_posthoc_{family}_{transitions}_r{CLIP_ROW}c{column}.mp4"


def _write_clip(out: Path, shade: int) -> None:
    import imageio.v2 as imageio
    import numpy as np

    with imageio.get_writer(out, fps=10, macro_block_size=1) as writer:
        for frame in range(CLIP_FRAMES):
            image = np.full((48, 64, 3), shade, dtype=np.uint8)
            image[:, frame * 6 : frame * 6 + 6] = 250
            writer.append_data(image)


def _write_clip_set(
    renders: Path,
    run_dir_name: str,
    transitions: int,
    *,
    producer: str,
    perturbed: bool,
    shade: int,
) -> None:
    """One posthoc-clip-manifest/v1 set: manifest, clips, sidecars."""
    out = renders / run_dir_name
    out.mkdir(parents=True, exist_ok=True)
    tag = ("_perturbed" if perturbed else "") + ("_teacher" if producer == "ppo" else "")
    prefix = "clip" + tag
    key = (
        "posthoc/teacher_clip"
        if producer == "ppo"
        else ("media/clip_perturbed" if perturbed else "media/clip")
    )
    records = []
    for column, family in enumerate(CLIP_FAMILIES):
        clip = out / _clip_name(prefix, family, transitions, column)
        _write_clip(clip, shade + 10 * column)
        clip.with_suffix(".metadata.json").write_text(
            json.dumps({"media_key": key, "episode_count": 1}) + "\n", encoding="utf-8"
        )
        records.append(
            {
                "family": family,
                "row": CLIP_ROW,
                "column": column,
                "path": f"/workspace/elsewhere/{clip.name}",
                "key": key,
                "producer": producer,
                "status": "ok",
            }
        )
    manifest = out / f"posthoc_manifest{tag}_{transitions}.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "posthoc-clip-manifest/v1",
                "checkpoint": f"{REMOTE_CAMP}/{run_dir_name}/model_{transitions}.pt",
                "transitions": transitions,
                "wandb_run_id": None,
                "producer": producer,
                "teacher": (
                    {"manifest": "configs/go2_teachers/fwdscan/artifacts.json"}
                    if producer == "ppo"
                    else None
                ),
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_renders(renders: Path, run_names: list[str]) -> None:
    """Clip sets for R1 (student vs teacher), R2 (perturbed), R3 (progress)."""
    renders.mkdir(parents=True, exist_ok=True)
    try:
        import imageio  # noqa: F401
    except ImportError:
        return  # no media extra: R1-R3 fall back to placeholder cards
    for name in run_names:
        early, final = CLIP_TRANSITIONS
        _write_clip_set(renders, name, early, producer="student", perturbed=False, shade=20)
        _write_clip_set(renders, name, final, producer="student", perturbed=False, shade=40)
        _write_clip_set(renders, name, final, producer="student", perturbed=True, shade=60)
        _write_clip_set(renders, name, final, producer="ppo", perturbed=False, shade=90)


def _write_reference(root: Path) -> Path:
    path = root / "thesis-reference-return.json"
    _write_json(
        path,
        {
            "schema_version": "thesis-reference-return/v1",
            "reference_return": REFERENCE_RETURN,
            "unit": "native_reward",
            "condition": "mixed",
            "synthetic": True,
        },
    )
    return path


def _canonical_configs() -> tuple[Path, Path]:
    """T5's inputs: the canonical campaign env and suite in the source tree.

    The synthetic runs implement exactly the design this env names (same
    cells, seeds and recipes), so T5's protocol map describes them; pointing
    at the canonical files also keeps protocol_table's identity records
    inside the config root it hashes against."""
    from scaldp.resources import source_root

    root = source_root(require_running=True)
    return (
        root / "containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env",
        root / "eval/configs/suites/go2-depth-final-v1.yaml",
    )


# ------------------------------------------------------------------ entry point


def write_campaign(root: Path, *, seed: int = 0) -> SyntheticCampaign:
    """Write the complete synthetic campaign under `root`; same seed, same bytes."""
    import numpy as np

    rng = np.random.default_rng(seed)
    root = Path(root)
    campaign = root / "campaign"
    renders = root / "renders"
    evidence = _write_evidence(root)
    evidence_sha = digest(evidence)
    reference = _write_reference(root)

    design = _design()
    run_dirs = []
    for spec in design:
        run_dir = campaign / "runs" / _run_name(spec)
        _write_run(run_dir, spec, evidence_sha, rng)
        run_dirs.append(run_dir)

    logs = campaign / "slurm-logs"
    logs.mkdir(parents=True, exist_ok=True)
    for spec in design:
        banner = (
            f"Warp init (synthetic seed {seed})\n"
            f'     "cuda:0"   : "{GPU_OF[spec["student"]]}" (80 GiB, synthetic banner)\n'
        )
        (logs / f"train-synthetic-{SLURM_JOB}_{spec['task']}.out").write_text(banner, encoding="utf-8")

    # The zero-arm seed-0 run of each student carries the clip sets: enough
    # for every stills sheet, without inventing clips for all 42 runs.
    clip_runs = [
        run_dir.name
        for run_dir, spec in zip(run_dirs, design)
        if spec["arm"] == "zero" and spec["seed"] == 0
    ]
    _write_renders(renders, clip_runs)

    campaign_env, suite = _canonical_configs()
    return SyntheticCampaign(
        campaign=campaign,
        receipts=[evidence],
        renders=renders,
        reference_return=reference,
        campaign_env=campaign_env,
        suite=suite,
        runs=tuple(run_dirs),
    )
