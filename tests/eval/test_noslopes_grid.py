"""H-R3 no-slopes evaluation: mixed rows of chosen grid checkpoints, self-describing record."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from scaldp.eval import checkpoint_grid
from scaldp.eval.protocols.spawn import SPAWN_RULE


def fake_cells():
    return [
        SimpleNamespace(
            id=f"go2-depth-noslopes--student--mixed-noslopes--r{row}",
            condition=SimpleNamespace(id="mixed-noslopes"),
            row=row,
            episodes=200,
        )
        for row in (0, 3, 6, 9)
    ]


class NoslopesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        config = {
            "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
            "managed_checkpoint_grid": {"enabled": True, "condition": "mixed", "intent": "x"},
            "eval_preflight": "x",
            "training": {"checkpoint_interval_transitions": 10, "total_transitions": 30},
        }
        (self.run / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        for transitions in (10, 20, 30):
            (self.run / f"model_{transitions}.pt").write_bytes(b"checkpoint %d" % transitions)

    def tearDown(self):
        self.temp.cleanup()

    def run_noslopes(self, cells, step1=0, checkpoints="final", purpose_capture=None):
        calls = {"prepared": []}

        def prepare(checkpoint, output, **kwargs):
            calls["prepare"] = (checkpoint, output, kwargs)
            calls["prepared"].append(checkpoint.name)
            output.mkdir(parents=True)
            return output / "spec.yaml", cells

        def managed(argv):
            calls["argv"] = argv
            calls.setdefault("argvs", []).append(argv)
            out = Path(argv[argv.index("--output") + 1])
            for index, flag in enumerate(argv):
                if flag != "--cell":
                    continue
                cell = next(c for c in cells if c.id == argv[index + 1])
                directory = out / cell.id
                directory.mkdir(parents=True)
                (directory / "summary.json").write_text(json.dumps({
                    "state": "complete", "episodes_actual": cell.episodes,
                    "metrics": {"task_return_v1": {"valid_count": cell.episodes}},
                }))
                (directory / "runtime-verification.json").write_text('{"verified": true}')
                episodes = [
                    {"trial_id": i, "terminated": i < step1, "steps": 1 if i < step1 else 1000}
                    for i in range(cell.episodes)
                ]
                (directory / "episodes.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in episodes) + "\n"
                )
            return 0

        with patch.object(
            checkpoint_grid, "prepare_noslopes_checkpoint", prepare
        ), patch("scaldp.eval.cli.main", managed):
            record, selected = checkpoint_grid.noslopes_checkpoints(
                self.run, root=self.root, pins={}, runtime_evidence="evidence.json",
                campaign="2026-10-31-mixed-noslopes-kit-w1",
                checkpoints=checkpoints,
            )
        return calls, record, selected

    def test_every_mixed_row_of_the_final_checkpoint_runs_under_the_noslopes_condition(self):
        calls, record, selected = self.run_noslopes(fake_cells())
        checkpoint, output, kwargs = calls["prepare"]
        self.assertEqual(checkpoint.name, "model_30.pt")
        self.assertEqual(output, self.run / "eval-mixed-noslopes" / "30")
        self.assertEqual(kwargs, {"root": self.root, "pins": {}})
        ids = [calls["argv"][i + 1] for i, f in enumerate(calls["argv"]) if f == "--cell"]
        self.assertEqual(ids, [f"go2-depth-noslopes--student--mixed-noslopes--r{row}" for row in (0, 3, 6, 9)])
        self.assertEqual(calls["argv"][calls["argv"].index("--purpose") + 1], "ablation-noslopes")
        grid = json.loads((self.run / "eval-mixed-noslopes" / "grid.json").read_text())
        self.assertEqual(grid, record)
        self.assertEqual(grid["kind"], "noslopes-eval")
        self.assertEqual(grid["spawn_rule"], SPAWN_RULE)
        self.assertEqual(grid["scope"], {"conditions": ["mixed-noslopes"], "rows": [0, 3, 6, 9]})
        self.assertNotIn("replaces", grid)
        self.assertIn("H-R3", grid["reason"])
        self.assertEqual(grid["checkpoints"][0]["transitions"], 30)
        self.assertEqual(grid["checkpoints"][0]["conditions"], ["mixed-noslopes"])
        self.assertEqual(len(grid["checkpoints"][0]["cells"]), 4)

    def test_a_remaining_step1_termination_fails_the_evaluation(self):
        with self.assertRaisesRegex(RuntimeError, "step-1 terminations"):
            self.run_noslopes(fake_cells(), step1=2)
        self.assertFalse((self.run / "eval-mixed-noslopes" / "grid.json").exists())

    def test_a_missing_suite_cell_refuses_before_scoring(self):
        cells = [c for c in fake_cells() if c.row != 9]
        with self.assertRaisesRegex(ValueError, "no cell for"):
            self.run_noslopes(cells)

    def test_earlier_checkpoints_score_in_the_same_layout(self):
        calls, record, selected = self.run_noslopes(fake_cells(), checkpoints="earlier")
        self.assertEqual(calls["prepared"], ["model_10.pt", "model_20.pt"])
        self.assertEqual(len(selected), 8)
        for transitions in (10, 20):
            self.assertTrue(
                (self.run / "eval-mixed-noslopes" / str(transitions) / "out"
                 / "go2-depth-noslopes--student--mixed-noslopes--r9" / "summary.json").is_file()
            )
        grid = json.loads((self.run / "eval-mixed-noslopes" / "grid.json").read_text())
        self.assertEqual([e["transitions"] for e in grid["checkpoints"]], [10, 20])

    def test_a_checkpoint_already_scored_refuses_before_scoring(self):
        self.run_noslopes(fake_cells(), checkpoints="20")
        with self.assertRaisesRegex(ValueError, "already scored"):
            self.run_noslopes(fake_cells(), checkpoints="all")
        (self.run / "eval-mixed-noslopes" / "10").mkdir()
        with self.assertRaisesRegex(ValueError, "already scored"):
            self.run_noslopes(fake_cells(), checkpoints="10")

    def test_main_pairs_checkpoint_sets_with_run_dirs(self):
        seen = []

        def fake(run_dir, **kwargs):
            seen.append((Path(run_dir).name, kwargs["checkpoints"]))
            return {"state": "complete"}, []

        config = yaml.safe_load((self.run / "resolved_config.yaml").read_text())
        config["task_id"] = "Task"
        other = Path(self.temp.name) / "other"
        other.mkdir()
        for run in (self.run, other):
            (run / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        env = {"SCALDP_COMMIT": "a", "SCALDP_MJLAB_COMMIT": "b", "SCALDP_IMAGE_DIGEST": "c"}
        argv = ["Task", "--root", self.temp.name, "--run-dir", str(self.run), "--run-dir", str(other)]
        with patch.object(checkpoint_grid, "noslopes_checkpoints", fake), patch.dict(
            "os.environ", env
        ), patch("sys.stdout"):
            checkpoint_grid.noslopes_main(argv + ["--checkpoints", "10,20", "--checkpoints", "earlier"])
            checkpoint_grid.noslopes_main(argv)
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                checkpoint_grid.noslopes_main(argv + ["--checkpoints", "a", "--checkpoints", "b", "--checkpoints", "c"])
        self.assertEqual(
            seen, [("run", "10,20"), ("other", "earlier"), ("run", "final"), ("other", "final")]
        )


if __name__ == "__main__":
    unittest.main()
