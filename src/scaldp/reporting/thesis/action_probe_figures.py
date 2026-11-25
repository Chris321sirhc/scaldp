"""F13: verified final-cell marginals, never conditional multimodality evidence."""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import style as figures
from scaldp.analysis.adapters.action_probe import read_action_source
from scaldp.analysis.export import write_json
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.request import AnalysisRequest
from scaldp.analysis.runner import build_analysis_bundle
from scaldp.analysis.selector import load_manifest, resolve_record

STAGE = "post-tanh normalized manager action; no extra clip"
SAMPLING = "policy-visited marginal; valid first-episode steps only"
ROWS = (0, 3, 6, 9)
ARMS = ("kd", "zero", "am")  # KD is the main-text export; Base and AM follow.
FIELDS = set("mode cell rows task_id robot family policy_tag policy_kind checkpoint "
             "checkpoint_sha256 training_seed transitions sampler protocol_seeds spec_sha256 "
             "suite_sha256 stage sampling samples_per_joint_cap wandb_run_id wandb_name "
             "action_statistics".split())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_cell(cell: dict, outcome: dict, resolved: dict, policy: dict,
                policy_id: str, row: int, spec_sha: str, suite_sha: str) -> None:
    where = f"{policy_id} row {row}"
    _require(set(cell) == FIELDS, f"{where}: unexpected cell keys")
    _require(cell["spec_sha256"] == spec_sha and cell["suite_sha256"] == suite_sha,
             f"{where}: declaration hash mismatch")
    _require(cell["checkpoint_sha256"] == policy["checkpoint"]["sha256"]
             and cell["checkpoint"] == policy["checkpoint"]["path"],
             f"{where}: checkpoint mismatch")
    actual = dict(resolved["cell"]["policy"])
    _require(actual.pop("id") == policy_id and actual == policy,
             f"{where}: resolved policy/producer pins differ")
    _require(cell["policy_tag"] == policy_id and cell["rows"] == row
             and resolved["cell"]["row"] == row and resolved["cell"]["id"] == cell["cell"],
             f"{where}: cell identity mismatch")
    _require(cell["mode"] == "probe" and cell["robot"] == "go2" and cell["family"] == "mixed"
             and cell["task_id"] == "Unitree-Go2-Rough-G1Cmd-Depth",
             f"{where}: task identity mismatch")
    _require(cell["policy_kind"] == ("gaussian" if "gaussian" in policy["loader"] else "ctrudi")
             and cell["training_seed"] == policy["provenance"]["training_seed"]
             and cell["transitions"] == policy["provenance"]["transitions"]
             and cell["sampler"] == policy["sampling"], f"{where}: training identity mismatch")
    _require(cell["stage"] == STAGE and cell["sampling"] == SAMPLING
             and cell["protocol_seeds"] == dict.fromkeys(("actor", "command", "sensor", "terrain"), 0),
             f"{where}: action stage or sampling mismatch")
    condition = resolved["cell"]["condition"]
    _require(condition["episodes"] == condition["batch_envs"] == 200
             and condition["horizon_steps"] == 1000 and condition["rows"] == list(ROWS),
             f"{where}: production protocol mismatch")
    records = outcome["records"]
    stats = cell["action_statistics"]
    _require(outcome["state"] == "complete" and outcome["error"] is None
             and outcome["cell_id"] == cell["cell"], f"{where}: incomplete outcome")
    _require(len(records) == len({r["env_id"] for r in records}) == stats["environments"] == 200
             and all(0 < r["steps"] <= 1000 for r in records)
             and stats["steps"] == sum(r["steps"] for r in records),
             f"{where}: first-episode accounting mismatch")
    joints = resolved["action"]["actuator_order"]
    _require(len(joints) == len(set(joints)) == 12
             and joints == [j["joint"] for j in stats["per_joint"]]
             and joints == [j["joint"] for j in stats["per_joint_target"]],
             f"{where}: resolved joint order mismatch")
    forbidden = {"binding_threshold", "max_abs_action_over_clip", "fraction_steps_any_dim_over_clip",
                 "fraction_dimsteps_over_clip", "fraction_dimsteps_saturated"}
    _require(stats["clip"] is None and not forbidden.intersection(stats),
             f"{where}: fabricated unit-box clipping fields")
    _require(cell["samples_per_joint_cap"] == 1000 and bool(cell["wandb_run_id"]),
             f"{where}: sample cap or logger identity mismatch")
    for joint in stats["per_joint"]:
        _require(not {"binding_fraction", "saturation_fraction"}.intersection(joint),
                 f"{where}: fabricated joint saturation fields")
        _require(len(joint["sample"]) == min(1000, stats["steps"])
                 and all(math.isfinite(v) for v in joint["sample"])
                 and all(math.isfinite(v) for v in joint.values() if isinstance(v, (int, float))),
                 f"{where}: invalid joint samples/statistics")
    for target in stats["per_joint_target"]:
        _require(all(math.isfinite(v) for v in target.values() if isinstance(v, (int, float))),
                 f"{where}: invalid physical target statistics")


def _load_dataset(root: Path, pin_path: Path) -> tuple[list[dict], dict]:
    pins = json.loads(pin_path.read_text())
    manifest_path = root / pins["manifest"]
    _require(sha256_file(manifest_path)[0] == pins["manifest_sha256"], "harvest manifest hash mismatch")
    spec_path = pin_path.parent / pins["spec"]
    _require(sha256_file(spec_path)[0] == pins["spec_sha256"], "production spec hash mismatch")
    spec = json.loads(spec_path.read_text())
    suite_path = spec_path.parent / spec["suite"]["path"]
    _require(sha256_file(suite_path)[0] == spec["suite"]["sha256"], "production suite hash mismatch")
    inventory = dict(line.split("  ", 1)[::-1] for line in manifest_path.read_text().splitlines())
    expected = {f"job-{pins['array_id']}-{index}/row-{row}/{name}.json"
                for index in range(18) for row in ROWS for name in ("cell", "outcome", "resolved")}
    _require(set(inventory) == expected, "harvest must contain exactly 18 tasks x four rows x three files")
    for relative, digest in inventory.items():
        _require(sha256_file(root / relative)[0] == digest, f"harvest hash mismatch: {relative}")
    policies = spec["cells"][0]["policies"]
    _require(len(policies) == 18 and len(set(policies)) == 18, "production policy matrix mismatch")
    cells = []
    for index, policy_id in enumerate(policies):
        for row in ROWS:
            directory = root / f"job-{pins['array_id']}-{index}" / f"row-{row}"
            cell, outcome, resolved = [json.loads((directory / f"{name}.json").read_text())
                                       for name in ("cell", "outcome", "resolved")]
            _check_cell(cell, outcome, resolved, spec["policies"][policy_id], policy_id, row,
                        pins["spec_sha256"], spec["suite"]["sha256"])
            cells.append({"directory": directory, "cell": cell})
    return cells, {"manifest": str(manifest_path), "manifest_sha256": pins["manifest_sha256"],
                   "spec_sha256": pins["spec_sha256"], "suite_sha256": spec["suite"]["sha256"]}


def _comparisons(cells: dict, out: Path) -> list[Path]:
    """One arm per figure; rows and training seeds never pooled."""
    from matplotlib.patches import Patch
    plt = figures.mpl()
    colors = tuple(figures.CLASS_COLOUR[s] for s in ("gaussian", "trudi"))
    paths = []
    for number, arm in enumerate(ARMS):
        fig, axes = plt.subplots(4, 3, figsize=(19, 15), sharex=True, sharey=True)
        for r, row in enumerate(ROWS):
            for seed in range(3):
                ax = axes[r, seed]
                for family, shift, color in zip(("gaussian", "trudi"), (-0.18, 0.18), colors):
                    cell = cells[f"{family}-{arm}-s{seed}-r{row}"]
                    joints = cell["action_statistics"]["per_joint"]
                    violin = ax.violinplot([j["sample"] for j in joints],
                                           positions=[i + shift for i in range(12)],
                                           widths=0.32, showmedians=True, showextrema=False)
                    for body in violin["bodies"]:
                        body.set_facecolor(color)
                        body.set_edgecolor(color)
                        body.set_alpha(0.65)
                    violin["cmedians"].set_color(color)
                ax.set_title(f"Row {row} / training seed {seed}", fontsize=10)
                ax.set_xticks(range(12))
                ax.set_xticklabels([j["joint"].replace("_joint", "") for j in joints],
                                   rotation=90, fontsize=7)
                ax.axhline(0, linewidth=0.5, color=figures.GRID, alpha=figures.GRID_ALPHA)
                ax.spines[["top", "right"]].set_visible(False)
                if seed == 0:
                    ax.set_ylabel("Normalized manager action")
        label = {"kd": "KD (lambda = 0.005)", "zero": "Base (lambda = 0)",
                 "am": "Action matching (lambda = 0.1)"}[arm]
        fig.suptitle(figures.scope_tag(), fontsize=10, y=0.995)
        fig.legend([Patch(color=c) for c in colors], ["Gaussian", "TruDi"],
                   loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.975), frameon=False)
        fig.text(0.5, 0.005, "Policy-visited marginals, not matched-state conditional multimodality. "
                 "First episodes only; 1000 observed samples/joint; rows and seeds separate.",
                 ha="center", fontsize=10)
        figures.finish(fig)
        fig.tight_layout(rect=(0, 0.025, 1, 0.95))
        path = out / f"F13-{number + 1}-{arm}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def render(root: Path, pin_path: Path, out: Path) -> tuple[list[Path], dict]:
    verified, provenance = _load_dataset(root.resolve(), pin_path)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for item in verified:
        c = item["cell"]
        pid = c["policy_tag"]
        records.append({"id": f"{pid}-r{c['rows']}", "run_dir": str(item["directory"]),
                        "label": f"{pid}, mixed row {c['rows']}", "env_profile": "go2_depth_velocity_v2",
                        "policy_profile": ("gaussian_reverse_base" if c["policy_kind"] == "gaussian"
                                           else "action_matching_student" if "-am-" in pid
                                           else "canonical_reverse_base"),
                        "state": "complete", "task_id": c["task_id"],
                        "sources": [{"id": "action-probe", "kind": "action_probe", "path": "cell.json",
                                     "condition": None, "schema": "action_probe_cell_v1", "axis_mapping": {}}]})
    manifest = out / "runs.json"
    write_json(manifest, {"schema_version": "analysis-runs/v1", "runs": records})
    selection = load_manifest(manifest)
    result = build_analysis_bundle(AnalysisRequest(
        analyses=["action_distributions"], selector=selection, output_dir=out / "analysis",
        parameters={"action_distributions": {"stage": "post_clip"}}))
    _require(result.exit_code == 0, f"action-distribution analysis failed: {result.bundle.get('analyses')}")
    # Comparisons consume the same typed assets as the registered analysis, not a second parser.
    typed = {}
    for run in selection.runs:
        resolve_record(run, selection.input_roots)
        typed[run.run_id] = read_action_source(run.sources[0], run).typed_assets["cell"]
    with figures.scope("full"):
        paths = _comparisons(typed, out)
    checks = out / "F13-checks.json"
    write_json(checks, {"schema": "f13-checks/v1", "status": "pass", "inputs": provenance,
                        "row_cells": len(verified), "checkpoint_tasks": 18, "joints": 12,
                        "stage": STAGE, "units": "normalized_action", "sampling": SAMPLING,
                        "conditional_multimodality": "not established by these marginals",
                        "analysis_bundle": "analysis/analyses.json",
                        "cells": [{"policy": i["cell"]["policy_tag"], "row": i["cell"]["rows"],
                                   "steps": i["cell"]["action_statistics"]["steps"],
                                   "sha256": sha256_file(i["directory"] / "cell.json")[0]}
                                  for i in verified]})
    return [*paths, checks], provenance
