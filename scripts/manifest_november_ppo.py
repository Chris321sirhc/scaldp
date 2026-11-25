#!/usr/bin/env python3
"""Assemble the explicit November Go2 PPO run-table input from saved artifacts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_TRAIN = "logs/kit/2026-10-04-go2-mixed-ppo-uniform"
SCAN_EVAL = "logs/kit/2026-11-21-go2-scan-ppo-even-150m-eval"
DEPTH_EVAL = "logs/kit/2026-11-22-go2-depth-ppo-150m-eval"
KIT_FINAL_EVAL = "logs/kit/2026-11-22-go2-depth-ppo-983m-eval"
SCAN_PRODUCERS = "go2-mixed-scan-ppo-sources-v1.json"
SCAN_TASK = "Unitree-Go2-Rough-G1Cmd-Mixed-Uniform"
DEPTH_TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
REPLAY_CLOCK = 150_208_512
DEPTH_FINAL_CLOCK = 983_040_000
ROWS = (0, 3, 6, 9)
SUITES = {
    "final": ("go2-depth-final-v1", ("mixed", "stairs", "slopes", "rough", "waves")),
    "noslopes": ("go2-depth-noslopes-v1", ("mixed-noslopes",)),
}
TERRAIN = {
    "hf_pyramid_slope": 0.125,
    "hf_pyramid_slope_inv": 0.125,
    "pyramid_stairs": 0.125,
    "pyramid_stairs_inv": 0.125,
    "random_rough": 0.25,
    "wave_terrain": 0.25,
}


def load(path):
    return json.loads(path.read_text())


def require(ok, path, detail):
    if not ok:
        raise ValueError(f"{path}: {detail}")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checksums(path):
    return dict(line.split(maxsplit=1)[::-1] for line in path.read_text().splitlines())


def source(kind, key, path, **extra):
    return {
        "id": key, "kind": kind, "path": path, "condition": None,
        "schema": kind, "axis_mapping": {}, **extra,
    }


def producer(repo, row, cohort, task, profile, transitions):
    run = repo / row["path"]
    identity = load(run / "ppo_run_identity.json")
    require(identity["run_name"] == run.name, run, "training identity differs from registered path")
    baseline = identity["baseline_config"]
    agent, env = baseline["agent"], baseline["env"]
    actor_terms = {term for group in agent["obs_groups"]["actor"] for term in env["observations"][group]["terms"]}
    sensors = actor_terms & {"height_scan", "forward_height_scan", "front_depth"}
    require(sensors == ({"height_scan"} if profile == "scan" else {"front_depth"}), run, "unexpected actor inputs")
    terrain = env["scene"]["terrain"]["terrain_generator"]["sub_terrains"]
    require({key: cfg["proportion"] for key, cfg in terrain.items()} == TERRAIN, run, "unexpected terrain allocation")
    reset = env["events"]["reset_base"]
    require("reset_root_state_uniform" in reset["func"] and reset["params"]["pose_range"]["z"] == [0.0, 0.0], run, "unexpected training spawn")
    complete = load(run / "run_complete.json")
    require(complete["end_transitions"] == transitions, run, "wrong completion clock")
    legs = [json.loads(line) for line in (run / "legs.jsonl").read_text().splitlines()]
    site, task_index = legs[-1]["site"], legs[-1]["array_task_id"]
    require(
        str(task_index) == row["job_id"].split("_")[-1]
        and agent["seed"] == int(task_index)
        and site == Path(row["path"]).parts[1],
        run, "training seed/site/task differs from register",
    )
    require(identity["wandb_run_id"] and row["wandb"] in ("", identity["wandb_run_id"]), run, "W&B identity differs from register")
    sources = []
    if profile == "depth":
        sources.append(source("trainer_log", "metrics", "metrics.jsonl", schema="jsonl", axis_mapping={"x": "transitions"}))
    return {
        "id": row["run_id"], "run_dir": str(run), "label": identity["run_name"],
        "task_id": task, "policy_profile": "ppo_rsl_rl" if profile == "scan" else "go2_depth_ppo",
        "env_profile": "go2-g1cmd", "state": "complete", "sources": sources,
        "wandb_run_id": identity["wandb_run_id"],
        "run_table": {
            "robot": "go2", "seed": agent["seed"], "site": site, "job_id": row["job_id"],
            "cohort": cohort, "family": "mixed", "train_terrain": "mixed",
            "inputs_ablation": profile, "observation_profile": profile,
            "spawn_regime": "default", "transitions": transitions,
        },
    }


def bind_replay(
    root, array, records, checkpoint_pins, runtime, *,
    manifest=None, checkpoint_name="model_1527.pt", transitions=REPLAY_CLOCK,
    scan_source=None, depth_inputs=None,
):
    summed = checksums(root / (manifest or f"SHA256SUMS-{array}"))
    receipt_hash = sha(runtime)
    source_hash = sha(scan_source) if scan_source else None
    for preview, (suite, conditions) in SUITES.items():
        preview_name = f"{preview}.preview.json"
        require(sha(root / preview_name) == summed[preview_name], root, "preview changed since harvest")
        doc = load(root / preview_name)
        cells = doc["cells"]
        expected = {(seed, condition, row) for seed in records for condition in conditions for row in ROWS}
        actual = {(c["provenance"]["training_seed"], c["condition"], c["row"]) for c in cells}
        require(actual == expected and len(cells) == len(expected), root, f"wrong {suite} cell population")
        for cell in cells:
            seed = cell["provenance"]["training_seed"]
            record = records[seed]
            run = Path(record["run_dir"])
            checkpoint = cell["checkpoint"]
            require(checkpoint["sha256"] == checkpoint_pins[seed] and Path(checkpoint["path"]).name == checkpoint_name, root, f"wrong checkpoint for {cell['cell_id']}")
            require(cell["training_task_id"] == record["task_id"] and cell["provenance"]["transitions"] == transitions and cell["episodes"] == 200, root, f"wrong training identity or clock for {cell['cell_id']}")
            require(f"suite:{suite}" in cell["naming"]["tags"], root, f"wrong suite for {cell['cell_id']}")
            attempt = root / "out" / cell["cell_id"]
            rel = str(attempt.relative_to(root))
            resolved = attempt / "resolved.json"
            require(sha(resolved) == summed[f"{rel}/resolved.json"], attempt, "resolved record changed since harvest")
            saved = load(resolved)["cell"]
            require((saved["id"], saved["row"], saved["condition"]["id"], saved["policy"]["checkpoint"], saved["policy"]["provenance"]["source"]) == (cell["cell_id"], cell["row"], cell["condition"], checkpoint, cell["source"]), attempt, "saved attempt differs from preview")
            runtime_verification = attempt / "runtime-verification.json"
            require(sha(runtime_verification) == summed[f"{rel}/runtime-verification.json"] and load(runtime_verification)["evidence_sha256"] == receipt_hash, attempt, "wrong runtime evidence")
            artifact_map = {str(Path(checkpoint["path"]).parent): str(run), "runtime-evidence": str(runtime)}
            recorded_source = Path(cell["source"]["path"])
            if scan_source:
                require(recorded_source.name == scan_source.name and source_hash == cell["source"]["sha256"], scan_source, "wrong pinned scan producer manifest")
                artifact_map[str(recorded_source.parent)] = str(scan_source.parent)
            else:
                require(recorded_source.parent == Path(checkpoint["path"]).parent, attempt, "producer and checkpoint roots differ")
                staged = depth_inputs / run.name
                require(recorded_source.parent.name == run.name, attempt, "wrong staged producer")
                artifact_map[str(recorded_source.parent)] = str(staged)
            record["sources"].append(source(
                "managed_attempt", f"{array}/{suite}/{cell['cell_id']}", rel,
                condition=cell["condition"], input_root=array, artifact_map=artifact_map,
            ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True, help="main checkout holding the read-only harvests")
    parser.add_argument("--scan-runtime", type=Path, required=True, help="the exact 9232833 runtime-evidence.json")
    parser.add_argument("--scan-producers", type=Path, required=True, help=f"the deployed {SCAN_PRODUCERS}")
    parser.add_argument("--depth-replay-inputs", type=Path, required=True,
                        help="the preserved 9242088 input bundle (exact pre-final identity bytes)")
    parser.add_argument("--output", type=Path, required=True, help="new manifest file in scratch")
    args = parser.parse_args()
    repo = args.repo_root.resolve(strict=True)
    with (ROOT / "docs/continuous/run-inventory.csv").open(newline="") as stream:
        annotations = {row["run_id"]: row for row in csv.DictReader(stream)}
    scan = {i: producer(repo, annotations[f"SCAN-EVEN-S{i}"], "ppo-scan-even", SCAN_TASK, "scan", REPLAY_CLOCK) for i in range(5)}
    kisski = {i: producer(repo, annotations[f"DEPTH-KISSKI-S{i}"], "ppo-depth-kisski", DEPTH_TASK, "depth", DEPTH_FINAL_CLOCK) for i in range(3)}
    kit = {i: producer(repo, annotations[f"DEPTH-KIT-S{i}"], "ppo-depth-kit", DEPTH_TASK, "depth", DEPTH_FINAL_CLOCK) for i in range(3)}
    scan_pins = {row["seed"]: row["sha256"] for row in load(repo / SCAN_TRAIN / "cy-final-checkpoints.json")}
    depth_pins = checksums(repo / DEPTH_EVAL / "inputs/KISSKI-SHA256SUMS")
    kisski_pins = {i: depth_pins[f"{Path(row['run_dir']).name}/model_1527.pt"] for i, row in kisski.items()}
    bind_replay(
        repo / SCAN_EVAL, "9232833", scan, scan_pins, args.scan_runtime.resolve(strict=True),
        scan_source=args.scan_producers.resolve(strict=True),
    )
    bind_replay(
        repo / DEPTH_EVAL, "9242088", kisski, kisski_pins,
        repo / DEPTH_EVAL / "runtime-receipts/runtime-evidence.json",
        depth_inputs=args.depth_replay_inputs.resolve(strict=True),
    )
    final_name = "model_9999.pt"
    kit_pins = {}
    for i, record in kit.items():
        run = Path(record["run_dir"])
        training = checksums(run.parent / f"SHA256SUMS-kit-{record['run_table']['job_id']}")
        kit_pins[i] = training[f"{run.name}/{final_name}"]
    final = repo / KIT_FINAL_EVAL
    bind_replay(
        final, "9247533", kit, kit_pins, final / "runtime-receipts/runtime-evidence.json",
        manifest="SHA256SUMS-kit-9247533", checkpoint_name=final_name,
        transitions=DEPTH_FINAL_CLOCK, depth_inputs=final / "inputs",
    )
    with args.output.open("x") as stream:
        json.dump({
            "schema_version": "analysis-runs/v1",
            "input_roots": {
                "9232833": str(repo / SCAN_EVAL), "9242088": str(repo / DEPTH_EVAL),
                "9247533": str(final),
            },
            "runs": [*scan.values(), *kisski.values(), *kit.values()],
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
