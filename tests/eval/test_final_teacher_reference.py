"""Final-suite teacher declaration and offline reduction admission."""

import copy
import json
import shlex
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scaldp.eval.cli import decode_dispatch
from scaldp.eval.interfaces import PolicyDescription
from scaldp.eval.protocols.mixed import build_mixed_config
from scaldp.eval.protocols.native import actor_observation_signature, describe_config
from scaldp.eval.reference_return import reduce_reference
from scaldp.eval.resolve import resolve_cell
from scaldp.eval.spec import expand_cells, load_spec, load_suite

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "eval/configs/comparisons/go2-fwdscan-final-reference.yaml"


class FinalTeacherReferenceTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec(SPEC)
        self.suite = load_suite(self.spec.suite.path)
        self.cells = expand_cells(self.spec, self.suite)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.paths = [Path(self.temp.name) / str(i) for i in range(20)]
        for path in self.paths:
            path.mkdir()
            (path / "requested-spec.yaml").write_text(SPEC.read_text())

    def test_final_protocol_matches_students_and_all_cells_resolve_on_cpu(self):
        student = load_suite(ROOT / "eval/configs/suites/go2-depth-final-v1.yaml")
        self.assertEqual(len(self.cells), 20)
        for cell in self.cells:
            with self.subTest(cell=cell.id):
                condition = cell.condition
                other = student.conditions[condition.id]
                for field in ("protocol", "terrain", "rows", "episodes", "batch_envs",
                              "control_hz", "horizon_steps", "seeds", "row_weights", "metrics"):
                    self.assertEqual(getattr(condition, field), getattr(other, field))
                cfg = build_mixed_config(cell)
                _, obs, action = describe_config(cfg, cell)
                desc = PolicyDescription(
                    cell.policy.id, "go2", cell.policy.provenance["training_task_id"], "scan",
                    actor_observation_signature(obs), action, 50, ("oracle_labels",),
                    {"families": ("stairs", "slopes", "rough", "waves")}, {},
                    "deterministic_mean", {},
                )
                trial = resolve_cell(cell, desc, self.spec.runtime)
                self.assertEqual(trial.observation["groups"], {"actor": (388,)})
                self.assertEqual(trial.provenance["terrain_exposure"]["spawn_rule"]["id"],
                                 "waves_surface_lift_v1")
                self.assertTrue(callable(trial.runtime_factory))

    def test_campaign_dispatch_matches_every_preview_cell(self):
        campaign = (ROOT / "containers/kit/campaigns/2026-10-27-go2-fwdscan-final-reference.env").read_text()
        self.assertIn("export ARRAY=0-19", campaign)
        self.assertIn("export TIME=00:30:00", campaign)
        self.assertIn("export PARTITION=gpu_h100_short", campaign)
        encoded = [shlex.split(line.partition("=")[2])[0].split()[1]
                   for line in campaign.splitlines() if line.startswith("export CELL_") and "_ARGS=" in line]
        dispatch = [decode_dispatch(value) for value in encoded]
        self.assertEqual([item["cell"] for item in dispatch], [cell.id for cell in self.cells])
        self.assertTrue(all(item["spec_sha256"] == self.spec.source.sha256 for item in dispatch))
        self.assertTrue(all(item["accept_stripped"] is False for item in dispatch))

    def attempts(self):
        result = []
        for cell in self.cells:
            result.append(SimpleNamespace(
                resolved={"cell": {"id": cell.id, "spec_id": self.spec.id,
                    "suite_id": self.suite.id, "row": cell.row,
                    "condition": {"id": cell.condition.id},
                    "policy": {"loader": "oracle_ppo", "checkpoint": {
                        "sha256": cell.policy.checkpoint.sha256}}},
                    "provenance": {"terrain_exposure": {"spawn_rule": {"id": "waves_surface_lift_v1"}}}},
                status={"input_hashes": {"requested_spec_sha256": self.spec.source.sha256}},
                summary={"actual_count": 200, "metrics": {"task_return_v1": {"mean": 100 + cell.row}}},
            ))
        return result

    def reduce(self, attempts):
        with patch("scaldp.eval.reference_return.read_verified_attempt", side_effect=attempts) as reader, \
             patch("scaldp.eval.reference_return.digest", return_value="a" * 64):
            result = reduce_reference(SPEC, self.paths[:len(attempts)])
            self.assertEqual(reader.call_count, len(attempts))
            return result

    def test_equal_row_reference_consumable_by_thesis_schema(self):
        from scaldp.analysis.analyses.thesis_results import load_reference

        result = self.reduce(self.attempts())
        self.assertEqual(result["schema_version"], "thesis-reference-return/v1")
        self.assertEqual(result["reference_return"], 104.5)
        self.assertEqual(len(result["cells"]), 20)
        output = Path(self.temp.name) / "reference.json"
        output.write_text(json.dumps(result))
        self.assertEqual(load_reference(str(output))["reference_return"], 104.5)

    def test_canonical_writer_document_matches_pretty_requested_spec(self):
        from scaldp.eval.results import atomic_write_json

        for path in self.paths:
            atomic_write_json(path / "requested-spec.yaml", json.loads(SPEC.read_text()))
        self.assertEqual(self.reduce(self.attempts())["reference_return"], 104.5)

    def test_refuses_missing_duplicate_wrong_spec_and_unfixed_spawn(self):
        original = self.attempts()
        variants = [original[:-1], [original[0]] + original[:-1]]
        unfixed = copy.deepcopy(original)
        unfixed[0].resolved["provenance"]["terrain_exposure"] = {}
        variants.append(unfixed)
        for attempts in variants:
            with self.subTest(count=len(attempts)), self.assertRaises(ValueError):
                self.reduce(attempts)

    def test_refuses_changed_requested_document(self):
        (self.paths[0] / "requested-spec.yaml").write_text('{}')
        with self.assertRaises(ValueError):
            self.reduce(self.attempts())
