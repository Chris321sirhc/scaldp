"""Four-cell waves s1 sensitivity declaration and dispatch."""

import hashlib
import json
import shlex
from pathlib import Path
import unittest

from scaldp.eval.cli import decode_dispatch
from scaldp.eval.spec import expand_cells, load_spec, load_suite

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "eval/configs/comparisons/go2-fwdscan-waves-s1-sensitivity.yaml"
ORACLE_PATH = ROOT / "eval/configs/disagreement/fwdscan-waves-s1-sensitivity.json"
SOURCE_PATH = ROOT / "configs/go2_teachers/fwdscan-sensitivity.json"


class WavesS1SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec(SPEC_PATH)
        self.suite = load_suite(self.spec.suite.path)
        self.cells = expand_cells(self.spec, self.suite)

    def test_spec_is_four_waves_cells_on_the_final_protocol(self):
        self.assertIn("sensitivity", self.spec.id)
        self.assertEqual(len(self.cells), 4)
        self.assertEqual([cell.row for cell in self.cells], [0, 3, 6, 9])
        self.assertEqual({cell.condition.id for cell in self.cells}, {"waves"})
        self.assertEqual({cell.episodes for cell in self.cells}, {200})

        final_suite = load_suite(ROOT / "eval/configs/suites/go2-fwdscan-final-v1.yaml")
        waves = self.suite.conditions["waves"]
        final_waves = final_suite.conditions["waves"]
        for field in (
            "protocol", "terrain", "rows", "episodes", "batch_envs", "control_hz",
            "horizon_steps", "seeds", "row_weights", "metrics",
        ):
            self.assertEqual(getattr(waves, field), getattr(final_waves, field))

    def test_expert_provenance_and_bundle_hash_are_pinned(self):
        oracle = json.loads(ORACLE_PATH.read_text())
        source = json.loads(SOURCE_PATH.read_text())
        self.assertEqual(len(oracle["experts"]), 1)
        expert = oracle["experts"][0]
        self.assertEqual(expert["family"], "waves")
        self.assertEqual(expert["training_task_id"], "Unitree-Go2-Waves-G1Cmd-FwdScan")
        self.assertEqual(expert["training_seed"], 1)
        self.assertEqual(expert["transitions"], 500072448)
        self.assertEqual(
            expert["checkpoint"]["sha256"],
            source["specialists"]["go2_waves_g1cmd_s1"]["checkpoint"]["sha256"],
        )
        self.assertEqual(
            expert["source"]["sha256"],
            hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            source["specialists"]["go2_waves_g1cmd_s1"]["source_checkpoint"][
                "source_checkpoint_sha256"
            ],
            "5ca131cd2fe258c6ac6845698b3b25ef8ba069400c3437c2075eea8126475bb3",
        )

    def test_campaign_dispatch_matches_all_four_sensitivity_cells(self):
        campaign = (
            ROOT / "containers/kit/campaigns/"
            "2026-10-27-go2-fwdscan-waves-s1-sensitivity.env"
        ).read_text()
        self.assertIn("export ARRAY=0-3", campaign)
        self.assertIn("export TIME=00:30:00", campaign)
        self.assertIn("export PARTITION=gpu_h100_short", campaign)
        self.assertIn("export RUN_PURPOSE=sensitivity", campaign)
        encoded = [
            shlex.split(line.partition("=")[2])[0].split()[1]
            for line in campaign.splitlines()
            if line.startswith("export CELL_") and "_ARGS=" in line
        ]
        dispatch = [decode_dispatch(value) for value in encoded]
        self.assertEqual([item["cell"] for item in dispatch], [cell.id for cell in self.cells])
        self.assertTrue(all(item["spec_sha256"] == self.spec.source.sha256 for item in dispatch))
        self.assertTrue(all(item["accept_stripped"] is False for item in dispatch))


if __name__ == "__main__":
    unittest.main()
