"""F13 refuses provenance/accounting drift and preserves normalized Go2 units."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from scaldp.analysis.request import AnalysisRequest
from scaldp.analysis.runner import build_analysis_bundle
from scaldp.analysis.selector import load_manifest
from scaldp.reporting.thesis import action_probe_figures as f13
from tests.analysis import _analysis_support as support


def fixture():
    policy = {"checkpoint": {"path": "/workspace/model.pt", "sha256": "a" * 64},
              "loader": "go2_depth_gaussian", "sampling": "ode", "observation_profile": "depth",
              "provenance": {"training_seed": 0, "transitions": 150208512,
                             "source": {"path": "/workspace/producer.json", "sha256": "b" * 64}}}
    names = [f"joint_{i}" for i in range(12)]
    joints = [{"joint": name, "mean": 0.0, "std": 0.2, "p50": 0.0, "p95": 0.3,
               "sample": [-0.2, 0.2] * 100} for name in names]
    cell = dict.fromkeys(f13.FIELDS)
    cell.update(mode="probe", cell="cell-0", rows=0, task_id="Unitree-Go2-Rough-G1Cmd-Depth",
                robot="go2", family="mixed", policy_tag="gaussian-am-s0", policy_kind="gaussian",
                checkpoint=policy["checkpoint"]["path"], checkpoint_sha256="a" * 64,
                training_seed=0, transitions=150208512, sampler="ode",
                protocol_seeds=dict.fromkeys(("actor", "command", "sensor", "terrain"), 0),
                spec_sha256="c" * 64, suite_sha256="d" * 64, stage=f13.STAGE,
                sampling=f13.SAMPLING, samples_per_joint_cap=1000,
                wandb_run_id="fixture-only", wandb_name="fixture-only",
                action_statistics={"clip": None, "steps": 200, "environments": 200,
                                   "per_joint": joints,
                                   "per_joint_target": [{"joint": n, "scale": 0.2, "offset": 0.0}
                                                        for n in names]})
    outcome = {"state": "complete", "error": None, "cell_id": "cell-0",
               "records": [{"env_id": i, "steps": 1} for i in range(200)]}
    resolved = {"cell": {"id": "cell-0", "row": 0, "policy": {"id": "gaussian-am-s0", **policy},
                         "condition": {"episodes": 200, "batch_envs": 200, "horizon_steps": 1000,
                                       "rows": list(f13.ROWS)}},
                "action": {"actuator_order": names}}
    return cell, outcome, resolved, policy


class ContractTests(unittest.TestCase):
    def check(self, cell, outcome, resolved, policy):
        f13._check_cell(cell, outcome, resolved, policy, "gaussian-am-s0", 0, "c" * 64, "d" * 64)

    def test_rejects_wrong_resolved_producer(self):
        cell, outcome, resolved, policy = fixture()
        resolved = copy.deepcopy(resolved)
        resolved["cell"]["policy"]["provenance"]["source"]["sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "producer pins"):
            self.check(cell, outcome, resolved, policy)

    def test_rejects_joint_order_drift(self):
        cell, outcome, resolved, policy = fixture()
        resolved["action"]["actuator_order"].reverse()
        with self.assertRaisesRegex(ValueError, "joint order"):
            self.check(cell, outcome, resolved, policy)

    def test_rejects_post_termination_step_accounting(self):
        cell, outcome, resolved, policy = fixture()
        cell["action_statistics"]["steps"] += 1
        with self.assertRaisesRegex(ValueError, "first-episode accounting"):
            self.check(cell, outcome, resolved, policy)

    def test_rejects_fabricated_unit_box_saturation(self):
        cell, outcome, resolved, policy = fixture()
        cell["action_statistics"]["fraction_dimsteps_saturated"] = 0.0
        with self.assertRaisesRegex(ValueError, "fabricated unit-box"):
            self.check(cell, outcome, resolved, policy)

    def test_go2_adapter_analysis_preserves_normalized_units(self):
        cell, outcome, resolved, policy = fixture()
        self.check(cell, outcome, resolved, policy)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "run"
            run_dir.mkdir()
            (run_dir / "cell.json").write_text(json.dumps(cell))
            manifest = support.write_manifest(root, [support.run_record(
                run_dir, "go2", [support.action_source("cell.json")],
                meta={"env_profile": "go2_depth_velocity_v2", "policy_profile": "gaussian_reverse_base",
                      "state": "complete", "task_id": cell["task_id"]})])
            out = root / "out"
            result = build_analysis_bundle(AnalysisRequest(
                analyses=["action_distributions"], selector=load_manifest(manifest), output_dir=out))
            self.assertEqual(result.exit_code, 0, result.bundle)
            table = support.artifact_path(out, "action_distributions", "go2", None,
                                          "action-distributions", "json")
            frames = json.loads(table.read_text())["frames"]
            self.assertEqual({f["joint"] for f in frames}, {f"joint_{i}" for i in range(12)})
            self.assertEqual({f["unit"] for f in frames}, {"normalized_action"})
