#!/usr/bin/env python3
"""Select a chained smoke checkpoint and delegate scoring to eval.cli.

Campaign packaging only: actor loading, admission, rollout and metrics remain
with the managed evaluator.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def select_checkpoint(campaign_root):
    with (campaign_root / "runs.tsv").open() as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["cell", "seed", "run name", "first job"]:
            raise ValueError("invalid training registry header")
        rows = list(reader)
    if len(rows) != 1 or rows[0]["cell"] != "0" or rows[0]["seed"] != "0":
        raise ValueError("expected exactly one seed-0 training cell")
    name = rows[0]["run name"]
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("invalid registry run name")
    paths = [
        p
        for p in (campaign_root / name).glob("model_*.pt")
        if p.stem.removeprefix("model_").isdigit()
    ]
    if not paths:
        raise ValueError("training cell has no numeric checkpoint")
    return max(paths, key=lambda p: int(p.stem.removeprefix("model_")))


def check_training_videos(run_directory, *, evaluation_clips=True):
    """Require recorder output and, for students, evaluation clips too."""
    patterns = ["videos/train/rl-video-step-*.mp4"]
    if evaluation_clips:
        patterns.append("videos/clip_*.mp4")
    for pattern in patterns:
        if not any(
            p.is_file() and p.stat().st_size > 0 for p in run_directory.glob(pattern)
        ):
            raise ValueError(
                "missing nonempty smoke video: " + str(run_directory / pattern)
            )


def prepare(checkpoint, output, loader):
    import torch
    import yaml
    from scaldp.eval.spec import load_spec, load_suite, expand_cells
    from scaldp.eval.cli import preview

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    privileged = loader == "go2_depth_privileged_ppo"
    if privileged:
        source_record = json.loads(
            (checkpoint.parent / "ppo_run_identity.json").read_text()
        )
        baseline = source_record["baseline_config"]
        config = {
            "task_id": "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
            "seed": baseline["agent"]["seed"],
        }
        transitions = (
            (payload["iter"] + 1)
            * baseline["env"]["scene"]["num_envs"]
            * baseline["agent"]["num_steps_per_env"]
        )
        if (
            payload["iter"] != 2
            or config["seed"] != 0
            or transitions != 294912
            or baseline["env"]["scene"]["num_envs"] != 4096
            or baseline["agent"]["num_steps_per_env"] != 24
        ):
            raise ValueError(
                "privileged smoke checkpoint seed/three-iteration clock mismatch"
            )
    else:
        config = payload["resolved_config"]
        transitions = payload["global_transitions"]
        source_record = {
            "checkpoint_sha256": digest(checkpoint),
            "resolved_config": config,
        }
    if not privileged and (
        config["task_id"] != "Unitree-Go2-Stairs-G1Cmd-Depth"
        or config["seed"] != 0
        or payload["global_transitions"] != 1572864
    ):
        raise ValueError("smoke checkpoint task/seed/three-update clock mismatch")
    gaussian = payload.get("profile") == "gaussian_reverse_base"
    if gaussian != (loader == "go2_depth_gaussian"):
        raise ValueError("checkpoint/loader profile mismatch")
    output.mkdir(parents=True, exist_ok=False)
    source = output / "producer.json"
    source.write_text(json.dumps(source_record, indent=2) + "\n")
    suite_data = yaml.safe_load(
        (ROOT / "eval/configs/suites/go2-native-stairs-v1.yaml").read_text()
    )
    suite_data["conditions"]["stairs"].update(
        rows=[0], episodes_per_row=4, batch_envs=4
    )
    suite = output / "suite.yaml"
    suite.write_text(yaml.safe_dump(suite_data, sort_keys=False))
    ref = lambda p: {"path": str(p.resolve()), "sha256": digest(p)}
    policy_id = "teacher" if privileged else "student"
    spec_data = {
        "schema": "eval-spec/v1",
        "id": "go2-final-smoke",
        "suite": ref(suite),
        "policies": {
            policy_id: {
                "loader": loader,
                "observation_profile": "depth",
                "checkpoint": ref(checkpoint),
                "sampling": "deterministic_mean" if privileged else "ode",
                "provenance": {
                    "training_task_id": config["task_id"],
                    "training_seed": 0,
                    "transitions": transitions,
                    "source": ref(source),
                },
            }
        },
        "cells": [{"policies": [policy_id], "conditions": ["stairs"]}],
        "comparisons": [],
        "runtime": {
            "parent_commit": (ROOT / ".scaldp-commit").read_text().strip(),
            "env_commit": (ROOT / ".scaldp-mjlab-commit").read_text().strip(),
            "image_digest": "sha256:a580149c25606988f17dcc82f1ebff412272348d01a9f4c06444f80940b17ecf",
        },
        "publication": {"mode": "disk_only"},
    }
    path = output / "spec.yaml"
    path.write_text(yaml.safe_dump(spec_data, sort_keys=False))
    spec = load_spec(path)
    loaded_suite = load_suite(spec.suite.path)
    cells = expand_cells(spec, loaded_suite)
    (output / "preview.json").write_text(
        json.dumps(preview(spec, loaded_suite, cells), indent=2) + "\n"
    )
    return path, cells


def check_result(directory):
    summary = json.loads((directory / "summary.json").read_text())
    verification = json.loads((directory / "runtime-verification.json").read_text())
    if (
        summary["state"] != "complete"
        or summary["episodes_actual"] != 4
        or not verification["verified"]
    ):
        raise ValueError("managed smoke incomplete or unverified")
    for name, metric in summary["metrics"].items():
        if metric["valid_count"] != 4:
            raise ValueError("invalid metric samples: " + name)
        values = metric["fields"].values() if name == "travel_v1" else [metric]
        for value in values:
            keys = (
                ("survived_to_horizon_fraction", "survival_seconds_mean")
                if name == "survival_v1"
                else ("mean",)
            )
            for key in keys:
                if not isinstance(value[key], (int, float)) or not math.isfinite(
                    value[key]
                ):
                    raise ValueError("nonfinite metric: " + name + "/" + key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["Unitree-Go2-Stairs-G1Cmd-Depth"])
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--loader",
        choices=["go2_depth_trudi", "go2_depth_gaussian", "go2_depth_privileged_ppo"],
        required=True,
    )
    parser.add_argument("--runtime-evidence", required=True)
    args = parser.parse_args()
    from scaldp.eval.cli import main as managed_main

    checkpoint = (
        args.train_root / "model_2.pt"
        if args.loader == "go2_depth_privileged_ppo"
        else select_checkpoint(args.train_root)
    )
    check_training_videos(
        checkpoint.parent, evaluation_clips=args.loader != "go2_depth_privileged_ppo"
    )
    path, cells = prepare(checkpoint, args.output, args.loader)
    status = managed_main(
        [
            args.task,
            "--operation",
            "run",
            "--spec",
            str(path),
            "--all",
            "--device",
            "cuda:0",
            "--output",
            str(args.output / "out"),
            "--runtime-evidence",
            args.runtime_evidence,
        ]
    )
    if status:
        return status
    for cell in cells:
        check_result(args.output / "out" / cell.id)
    print("FINAL SMOKE MANAGED EVAL PASS: 4 episodes, all metrics finite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
