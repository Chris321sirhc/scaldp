#!/usr/bin/env python3
"""Bounded rough Gaussian-KD H1a recipe smoke followed by forward disagreement.

The overlay shortens training only. It is smoke evidence, never an H1a campaign
cell or a selected-lambda result. All outputs live in a new exclusive directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def file_ref(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def smoke_overlay(recipe):
    return {
        "extends": "recipe.yaml",
        "recipe_parameters": {"scope": "h1a", "campaign_values": {
            "total_transitions": 16384, "checkpoint_interval_transitions": 8192,
            "selected_lambda": 0.01}},
        "training": {"total_transitions": 16384, "rollout_steps": 4, "epochs": 1,
                     "minibatches": 2, "target_minibatch_size": 4096,
                     "checkpoint_interval_transitions": 8192, "evaluation_interval_transitions": 8192},
        "logging": {"checkpoint": {"interval_transitions": 8192}},
        "guided_distillation": {"lambda": 0.01},
    }


def student_command(root, overlay, output):
    from scaldp.runs.naming import run_name
    name = run_name("Unitree-Go2-Rough-G1Cmd-Depth", algo="trudi-base", seed=0, terrain="rough")
    student = output / name
    return [
        sys.executable, str(root / "scripts/train_trudi_mjlab.py"),
        "Unitree-Go2-Rough-G1Cmd-Depth", "--config", str(overlay),
        "--profile", "gaussian_reverse_base", "--num-envs", "2048", "--max-iterations", "2",
        "--run-dir", str(student), "--run-name", name, "--seed", "0",
    ], student


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    recipe = root / "configs/trudi/h1a_go2_depth_rough_gaussian_kd_selected.yaml"
    (output / "shared.yaml").symlink_to(root / "configs/trudi/shared.yaml")
    (output / "recipe.yaml").symlink_to(recipe)
    overlay = output / "h1a-smoke.yaml"
    overlay.write_text(json.dumps(smoke_overlay(recipe), indent=2) + "\n")
    command, student = student_command(root, overlay, output)
    subprocess.run(command, cwd=root, check=True)
    import torch
    checkpoints = list(student.glob("model_*.pt"))
    checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime_ns)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = output / "source.json"
    source.write_text(json.dumps({"recipe": file_ref(recipe), "smoke_overlay": file_ref(overlay)}, indent=2))
    from scaldp.eval.spec import load_spec
    from scaldp.eval.diagnostics.collect_disagreement import main as collect
    template = root / "eval/configs/comparisons/go2-disagreement-smoke-cu126.yaml"
    spec = json.loads(template.read_text())
    # Resolve all shipped relative references before moving the generated spec.
    spec["suite"]["path"] = str(load_spec(template).suite.path)
    for policy in spec["policies"].values():
        for field in (policy["checkpoint"], policy["provenance"]["source"]):
            field["path"] = str((template.parent / field["path"]).resolve())
    spec["id"] = "h1a-disagreement-fwdscan-smoke"
    spec["policies"]["h1a_smoke"] = {
        "loader": "go2_depth_gaussian", "observation_profile": "depth",
        "checkpoint": file_ref(checkpoint), "sampling": "ode",
        "provenance": {"source": file_ref(source), "training_task_id": saved["resolved_config"]["task_id"],
                       "training_seed": saved["resolved_config"]["seed"], "transitions": saved["global_transitions"]},
    }
    spec["cells"][0]["policies"].append("h1a_smoke")
    generated = output / "spec.yaml"
    generated.write_text(json.dumps(spec, indent=2) + "\n")
    collection = ["--spec", str(generated), "--oracle", "fwdscan_oracle", "--condition", "mixed",
        "--box", str(root / "eval/configs/disagreement/fwdscan-box.json"),
        "--panel-id", "h1a-rough-gaussian-kd-fwdscan-smoke", "--student", "h1a_smoke",
        "--cell-id", "h1a-rough-gaussian-kd-smoke", "--seed", "0", "--output", str(output / "panel")]
    collect(collection + ["--construct-only"])
    collect(collection)
    from scaldp.analysis.adapters.disagreement import read_panel
    result = read_panel(output / "panel")
    print(json.dumps({"result": "PASS", "panel": result}, indent=2), flush=True)


if __name__ == "__main__":
    main()
