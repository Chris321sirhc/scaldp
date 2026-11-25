"""Runs manifest: admission, exclusion reasons, cell labels, GPU, receipt matching."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx
from scaldp.reporting.thesis import runs_manifest


class RunsManifestTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.campaign = Path(self._tmp.name)
        self.runs = self.campaign / "runs"

    def make_run(self, seed=0, task=21, **identity):
        identity = {"cell": "zero_kd", **identity}
        return fx.write_run(
            self.runs, fx.run_name(seed, task), seed=seed, identity=identity
        )

    def test_zero_kd_runs_admitted_with_labels_and_gpu(self):
        for seed in range(3):
            self.make_run(seed=seed, task=21 + seed)
            fx.write_slurm_log(self.campaign, 21 + seed)
        built = runs_manifest.build(self.runs)
        self.assertEqual(built.excluded, [])
        self.assertEqual(
            [run.cell["label"] for run in built.runs], ["G-0 s0", "G-0 s1", "G-0 s2"]
        )
        record = built.runs[0].record
        self.assertEqual(record["env_profile"], "go2_depth_velocity_v2")
        self.assertEqual(record["policy_profile"], "gaussian_reverse_base")
        self.assertEqual(record["gpu"], "NVIDIA A100-SXM4-80GB")
        self.assertEqual([source["id"] for source in record["sources"]], ["metrics"])

    def test_kd_and_am_cells_carry_effective_lambda(self):
        self.make_run(seed=0, task=24, cell="kd2", kd_lambda=0.01)
        self.make_run(
            seed=0, task=33, cell="am1", am_lambda=0.1, profile="canonical_reverse_base"
        )
        labels = sorted(
            run.cell["label"] for run in runs_manifest.build(self.runs).runs
        )
        self.assertEqual(labels, ["G-KD 0.01 s0", "T-AM 0.1 s0"])

    def test_exclusions_are_listed_with_reasons(self):
        fx.write_run(self.runs, "no-identity")
        fx.write_run(
            self.runs,
            fx.run_name(1, 22),
            seed=1,
            complete=False,
            identity={"cell": "zero_kd"},
        )
        unfinished = self.make_run(seed=2, task=23)
        complete = json.loads((unfinished / "run_complete.json").read_text())
        complete["actual_iterations"] -= 1
        (unfinished / "run_complete.json").write_text(json.dumps(complete))
        built = runs_manifest.build(self.runs)
        self.assertEqual(built.runs, [])
        reasons = {item["run"]: item["reason"] for item in built.excluded}
        self.assertIn("run_identity.json", reasons["no-identity"])
        self.assertIn("run_complete.json", reasons[fx.run_name(1, 22)])
        self.assertIn("actual_iterations", reasons[fx.run_name(2, 23)])

    def test_dirs_without_run_records_are_not_candidates(self):
        self.make_run()
        (self.runs / "slurm-logs").mkdir()
        built = runs_manifest.build(self.runs)
        self.assertEqual(len(built.runs), 1)
        self.assertEqual(built.excluded, [])

    def test_duplicate_cell_and_seed_refused(self):
        self.make_run(seed=0, task=21)
        self.make_run(seed=0, task=22)
        with self.assertRaises(ValueError):
            runs_manifest.build(self.runs)

    def test_grid_needs_a_receipt_matching_the_recorded_sha(self):
        run_dir = self.make_run()
        cell = run_dir / "managed-grid" / "15204352" / "out" / "cell-r0"
        cell.mkdir(parents=True)
        (run_dir / "managed-grid" / "grid.json").write_text("{}")
        receipt = self.campaign / "runtime-evidence.json"
        receipt.write_text('{"receipt": true}\n')
        from scaldp.analysis.hashing import sha256_file

        sha = sha256_file(receipt)[0]
        (cell / "runtime-verification.json").write_text(
            json.dumps({"evidence_sha256": "f" * 64})
        )
        record = runs_manifest.build(self.runs, receipts=[receipt]).runs[0]
        self.assertEqual([s["id"] for s in record.record["sources"]], ["metrics"])
        self.assertIn("no supplied receipt matches", record.notes[0])
        (cell / "runtime-verification.json").write_text(
            json.dumps({"evidence_sha256": sha})
        )
        record = runs_manifest.build(self.runs, receipts=[receipt]).runs[0]
        grid = record.record["sources"][1]
        self.assertEqual(grid["kind"], "managed_grid")
        self.assertEqual(
            grid["artifact_map"],
            {
                f"/workspace/logs/camp/{run_dir.name}": str(run_dir.resolve()),
                "runtime-evidence": str(receipt.resolve()),
            },
        )

    def test_a_rescore_adds_its_own_receipt_as_a_candidate(self):
        from scaldp.analysis.hashing import sha256_file

        run_dir = self.make_run()
        receipts = []
        for name, directory in (("train", "managed-grid"), ("rescore", "rescore-x")):
            receipt = self.campaign / f"{name}-runtime-evidence.json"
            receipt.write_text(json.dumps({"receipt": name}) + "\n")
            receipts.append(receipt)
            cell = run_dir / directory / "15204352" / "out" / "cell-r0"
            cell.mkdir(parents=True)
            (run_dir / directory / "grid.json").write_text("{}")
            (cell / "runtime-verification.json").write_text(
                json.dumps({"evidence_sha256": sha256_file(receipt)[0]})
            )
        record = runs_manifest.build(self.runs, receipts=receipts[:1]).runs[0]
        self.assertEqual([s["id"] for s in record.record["sources"]], ["metrics"])
        self.assertIn("re-score cells recorded runtime evidence", record.notes[0])
        record = runs_manifest.build(self.runs, receipts=receipts).runs[0]
        grid = record.record["sources"][1]["artifact_map"]
        self.assertEqual(grid["runtime-evidence"], str(receipts[0].resolve()))
        self.assertEqual(
            grid["runtime-evidence-candidates"].split(os.pathsep),
            [str(r.resolve()) for r in receipts],
        )


class HarvestedCorrectionTests(unittest.TestCase):
    """A correction campaign's harvested re-score binds runs without a local one."""

    CAMPAIGN = "2026-10-17-c"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.runs = self.base / self.CAMPAIGN / "production" / "runs"
        self.correction_root = self.base / "correction"
        self.mirror = self.base / "mirror"
        self.run_dir = fx.write_run(self.runs, fx.run_name(), identity={"cell": "zero_kd"})
        receipt = self.base / "train-runtime-evidence.json"
        receipt.write_text(json.dumps({"receipt": "train"}) + "\n")
        self.train_receipt = receipt
        self.grid_cell = self.run_dir / "managed-grid" / "15204352" / "out" / "cell-r0"
        self.grid_cell.mkdir(parents=True)
        (self.run_dir / "managed-grid" / "grid.json").write_text("{}")
        from scaldp.analysis.hashing import sha256_file

        self.train_sha = sha256_file(receipt)[0]
        (self.grid_cell / "runtime-verification.json").write_text(
            json.dumps({"evidence_sha256": self.train_sha})
        )
        self.campaign_receipt = self.correction_root / "receipts-kit" / "runtime-evidence.json"
        self.campaign_receipt.parent.mkdir(parents=True)
        self.campaign_receipt.write_text(json.dumps({"receipt": "campaign"}) + "\n")
        self.campaign_sha = sha256_file(self.campaign_receipt)[0]
        self.harvest = (
            self.correction_root / "harvest" / "kit" / self.CAMPAIGN
            / self.run_dir.name / "rescore-x"
        )
        self.cell = self.harvest / "15204352" / "out" / "cell-r0"
        self.cell.mkdir(parents=True)
        (self.cell / "runtime-verification.json").write_text(
            json.dumps({"evidence_sha256": self.campaign_sha})
        )
        (self.cell / "resolved.json").write_text(
            json.dumps(
                {
                    "cell": {
                        "policy": {
                            "checkpoint": {
                                "path": f"/workspace/logs/camp/{self.run_dir.name}/model_15204352.pt"
                            }
                        }
                    }
                }
            )
        )

    def write_harvest_grid(self, *, state="complete"):
        (self.harvest / "grid.json").write_text(
            json.dumps({"state": state, "kind": "rescore", "checkpoints": []})
        )

    def build(self, receipts):
        return runs_manifest.build(
            self.runs,
            receipts=receipts,
            correction=runs_manifest.CorrectionCampaign(
                campaign=self.correction_root, mirror=self.mirror
            ),
        ).runs[0]

    def test_the_harvested_re_score_binds_with_its_receipt_and_mirror(self):
        self.write_harvest_grid()
        record = self.build([self.train_receipt, self.campaign_receipt])
        grid = record.record["sources"][1]["artifact_map"]
        self.assertEqual(grid["rescore-dir"], str(self.harvest))
        self.assertEqual(
            grid["rescore-root"],
            str(self.mirror / "kit" / self.run_dir.name),
        )
        self.assertEqual(
            grid["runtime-evidence-candidates"].split(os.pathsep),
            [str(self.train_receipt.resolve()), str(self.campaign_receipt.resolve())],
        )

    def test_a_missing_campaign_receipt_leaves_the_grid_out(self):
        self.write_harvest_grid()
        record = self.build([self.train_receipt])
        self.assertEqual([s["id"] for s in record.record["sources"]], ["metrics"])
        self.assertIn("no supplied receipt matches", record.notes[0])

    def test_an_incomplete_harvested_grid_leaves_the_grid_out(self):
        self.write_harvest_grid(state="partial")
        record = self.build([self.train_receipt, self.campaign_receipt])
        self.assertEqual([s["id"] for s in record.record["sources"]], ["metrics"])
        self.assertIn("not complete", record.notes[0])

    def test_a_remote_root_mismatch_leaves_the_grid_out(self):
        self.write_harvest_grid()
        (self.cell / "resolved.json").write_text(
            json.dumps(
                {
                    "cell": {
                        "policy": {
                            "checkpoint": {
                                "path": "/workspace/other/model_15204352.pt"
                            }
                        }
                    }
                }
            )
        )
        record = self.build([self.train_receipt, self.campaign_receipt])
        self.assertEqual([s["id"] for s in record.record["sources"]], ["metrics"])
        self.assertIn("remote run root", record.notes[0])

    def test_a_local_re_score_beside_a_harvested_one_excludes_the_run(self):
        self.write_harvest_grid()
        (self.run_dir / "rescore-local").mkdir()
        built = runs_manifest.build(
            self.runs,
            receipts=[self.train_receipt, self.campaign_receipt],
            correction=runs_manifest.CorrectionCampaign(
                campaign=self.correction_root, mirror=self.mirror
            ),
        )
        self.assertEqual(built.runs, [])
        self.assertIn("both exist", built.excluded[0]["reason"])


if __name__ == "__main__":
    unittest.main()
