"""Offline latest metadata fixtures. Synthetic files are DOUBLE evidence."""

import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
import yaml
from scaldp.eval.cli import prepare_latest, main
from scaldp.eval.spec import load_spec, load_suite, expand_cells
from .test_core_spec import write_pair, pair_data, suite_data


class LatestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.template = write_pair(self.root)
        self.cp = self.root / "depth.empty"
        self.cp.write_bytes(b"DOUBLE checkpoint")
        self.source = self.root / "evidence.json"
        self.source.write_text("{}")
        self.companion = self.root / "schema.json"
        self.companion.write_text('{"kind":"DOUBLE"}')

        def ref(path):
            return {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }

        self.source_ref = ref(self.source)
        self.checkpoint = {
            **ref(self.cp),
            "complete": True,
            "iteration": 5086,
            "num_envs": 4096,
            "num_steps_per_env": 24,
            "transitions": 500072448,
            "files": [ref(self.companion)],
        }
        self.run = {
            "id": "new",
            "site": "kisski",
            "kind": "train",
            "robot": "go2",
            "observation_profile": "depth",
            "purpose": "training",
            "started_at": "2026-10-08T12:00:00Z",
            "training_task_id": "Unitree-Go2-Stairs-G1Cmd-Depth",
            "training_seed": 0,
            "source": self.source_ref,
            "checkpoints": [self.checkpoint],
        }
        older = {**self.run, "id": "old", "started_at": "2026-10-07T12:00:00Z"}
        smoke = {
            **self.run,
            "id": "smoke",
            "purpose": "smoke",
            "started_at": "2026-10-09T12:00:00Z",
        }
        self.index = self.root / "index.json"
        self.data = {"schema": "eval-source-index/v1", "runs": [older, self.run, smoke]}
        self.save()

    def tearDown(self):
        self.temp.cleanup()

    def save(self):
        self.index.write_text(json.dumps(self.data))

    def prepare(self, name="resolved.yaml"):
        return prepare_latest(self.index, self.template, "depth", self.root / name)

    def test_latest_by_start_then_complete_progress_not_mtime(self):
        unfinished = {**self.checkpoint, "complete": False, "transitions": 999999999}
        self.run["checkpoints"].append(unfinished)
        old_progress = {**self.checkpoint, "iteration": 1, "transitions": 2 * 4096 * 24}
        self.run["checkpoints"].append(old_progress)
        self.save()
        os.utime(self.cp, (1, 1))
        selected = self.prepare()
        self.assertEqual(selected["run_id"], "new")
        self.assertEqual(selected["transitions"], 500072448)
        self.assertEqual(
            selected["clock_convention"], "(iteration+1)*num_envs*num_steps_per_env"
        )
        spec = load_spec(self.root / "resolved.yaml")
        self.assertEqual(
            spec.policies["depth"].checkpoint.sha256, self.checkpoint["sha256"]
        )

    def test_newest_run_pending_never_falls_back(self):
        self.run["checkpoints"] = [{**self.checkpoint, "complete": False}]
        self.save()
        with self.assertRaisesRegex(ValueError, "pending"):
            self.prepare()
        self.assertFalse((self.root / "resolved.yaml").exists())

    def test_pinned_spec_stays_fixed_when_source_advances(self):
        selected = self.prepare()
        before = (self.root / "resolved.yaml").read_bytes()
        later = self.root / "later.pt"
        later.write_bytes(b"later DOUBLE")
        cp = {
            **self.checkpoint,
            "path": str(later),
            "sha256": hashlib.sha256(later.read_bytes()).hexdigest(),
            "iteration": 6000,
            "transitions": 6001 * 4096 * 24,
        }
        self.run["checkpoints"].append(cp)
        self.save()
        self.assertEqual((self.root / "resolved.yaml").read_bytes(), before)
        self.assertEqual(
            load_spec(self.root / "resolved.yaml").policies["depth"].checkpoint.sha256,
            selected["checkpoint"]["sha256"],
        )
        self.assertEqual(self.prepare("advanced.yaml")["transitions"], 6001 * 4096 * 24)
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_missing_ambiguous_clock_or_corrupt_copies_refused(self):
        original = copy.deepcopy(self.data)
        mutations = [
            lambda: self.run.update(started_at="not a date"),
            lambda: self.run["checkpoints"].append(copy.deepcopy(self.checkpoint)),
            lambda: self.checkpoint.update(transitions=5086),
            lambda: self.checkpoint.update(sha256="f" * 64),
            lambda: self.checkpoint["files"][0].update(sha256="f" * 64),
            lambda: self.data["runs"].append({**self.run, "id": "also-new"}),
        ]
        for mutate in mutations:
            self.data = copy.deepcopy(original)
            self.run = self.data["runs"][1]
            self.checkpoint = self.run["checkpoints"][0]
            mutate()
            self.save()
            with self.assertRaises((ValueError, TypeError)):
                self.prepare()
            self.assertFalse((self.root / "resolved.yaml").exists())

    def test_one_policy_multiple_conditions_without_relabelling_source(self):
        # Frozen EF1 supports native stairs only. This exercises expansion, not a
        # held-out terrain claim; EF6a owns the slopes subset and registry extension.
        suite = suite_data()
        suite["conditions"]["stairs_repeat"] = copy.deepcopy(
            suite["conditions"]["stairs"]
        )
        template = pair_data()
        template["policies"] = {"depth": template["policies"]["depth"]}
        template["cells"] = [
            {"policies": ["depth"], "conditions": ["stairs", "stairs_repeat"]}
        ]
        template["comparisons"] = []
        self.template = write_pair(self.root, suite, template)
        self.cp.write_bytes(b"DOUBLE checkpoint")
        self.checkpoint["sha256"] = hashlib.sha256(self.cp.read_bytes()).hexdigest()
        self.save()
        self.prepare()
        s = load_spec(self.root / "resolved.yaml")
        cells = expand_cells(s, load_suite(s.suite.path))
        self.assertEqual(len(cells), 8)
        self.assertTrue(all(c.policy is s.policies["depth"] for c in cells))
        self.assertEqual(
            {c.policy.provenance["training_task_id"] for c in cells},
            {"Unitree-Go2-Stairs-G1Cmd-Depth"},
        )
