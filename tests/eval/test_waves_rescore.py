"""H-E157 re-score: every waves/mixed row of chosen grid checkpoints, self-describing record."""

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
            id=f"grid--student--{condition}--r{row}", condition=SimpleNamespace(id=condition),
            row=row, episodes=200 if condition == "waves" else 50,
        )
        for condition in ("mixed", "stairs", "waves")
        for row in (0, 3, 6, 9)
    ]


class RescoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name) / "run"
        self.run.mkdir()
        config = {
            "managed_checkpoint_grid": {"enabled": True, "condition": "mixed", "intent": "x"},
            "eval_preflight": "x",
            "training": {"checkpoint_interval_transitions": 10, "total_transitions": 30},
        }
        (self.run / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        for transitions in (10, 20, 30):
            (self.run / f"model_{transitions}.pt").write_bytes(b"checkpoint %d" % transitions)

    def tearDown(self):
        self.temp.cleanup()

    def run_rescore(self, cells, step1=0, checkpoints="final"):
        calls = {"prepared": []}

        def prepare(checkpoint, output, **kwargs):
            calls["prepare"] = (checkpoint, output, kwargs)
            calls["prepared"].append(checkpoint.name)
            output.mkdir(parents=True)
            # Earlier grid points score the primary condition (mixed) alone.
            chosen = cells if kwargs["final_suite"] else [c for c in cells if c.condition.id == "mixed"]
            return output / "spec.yaml", chosen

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

        with patch.object(checkpoint_grid, "prepare_checkpoint", prepare), patch(
            "scaldp.eval.cli.main", managed
        ):
            record, selected = checkpoint_grid.rescore_checkpoints(
                self.run, root=Path("."), pins={}, runtime_evidence="evidence.json",
                campaign="2026-10-22-go2-depth-final-waves-rescore",
                checkpoints=checkpoints,
            )
        return calls, record, selected

    def test_all_waves_and_mixed_rows_of_the_final_checkpoint_run_and_nothing_else(self):
        calls, record, selected = self.run_rescore(fake_cells())
        checkpoint, output, kwargs = calls["prepare"]
        self.assertEqual(checkpoint.name, "model_30.pt")
        self.assertTrue(kwargs["final_suite"])
        self.assertEqual(output, self.run / "rescore-waves_surface_lift_v1" / "30")
        ids = [calls["argv"][i + 1] for i, f in enumerate(calls["argv"]) if f == "--cell"]
        self.assertEqual(ids, [
            f"grid--student--{condition}--r{row}"
            for condition in ("mixed", "waves")
            for row in (0, 3, 6, 9)
        ])
        self.assertNotIn("--all", calls["argv"])
        self.assertEqual(calls["argv"][calls["argv"].index("--purpose") + 1], "repair")
        grid = json.loads((self.run / "rescore-waves_surface_lift_v1" / "grid.json").read_text())
        self.assertEqual(grid, record)
        self.assertEqual(grid["kind"], "rescore")
        self.assertEqual(grid["spawn_rule"], SPAWN_RULE)
        self.assertEqual(grid["scope"], {"conditions": ["waves", "mixed"], "rows": [0, 3, 6, 9]})
        self.assertIn("H-E157", grid["reason"])
        self.assertEqual(grid["checkpoints"][0]["transitions"], 30)
        self.assertEqual(len(grid["checkpoints"][0]["cells"]), 8)

    def test_a_remaining_step1_termination_fails_the_rescore(self):
        with self.assertRaisesRegex(RuntimeError, "step-1 terminations"):
            self.run_rescore(fake_cells(), step1=2)
        self.assertFalse((self.run / "rescore-waves_surface_lift_v1" / "grid.json").exists())

    def test_missing_target_cells_refuse_before_scoring(self):
        cells = [c for c in fake_cells() if not (c.condition.id == "waves" and c.row == 0)]
        with self.assertRaisesRegex(ValueError, "no cell for"):
            self.run_rescore(cells)


    def grid(self):
        return json.loads((self.run / "rescore-waves_surface_lift_v1" / "grid.json").read_text())

    def test_earlier_checkpoints_rescore_mixed_rows_in_the_grid_layout(self):
        calls, record, selected = self.run_rescore(fake_cells(), checkpoints="earlier")
        self.assertEqual(calls["prepared"], ["model_10.pt", "model_20.pt"])
        self.assertEqual(len(selected), 8)
        self.assertEqual({c.condition.id for c in selected}, {"mixed"})
        for argv in calls["argvs"]:
            self.assertEqual(
                [argv[i + 1] for i, f in enumerate(argv) if f == "--cell"],
                [f"grid--student--mixed--r{row}" for row in (0, 3, 6, 9)],
            )
        for transitions in (10, 20):
            self.assertTrue(
                (self.run / "rescore-waves_surface_lift_v1" / str(transitions) / "out"
                 / "grid--student--mixed--r9" / "summary.json").is_file()
            )
        grid = self.grid()
        self.assertEqual(grid, record)
        self.assertEqual([e["transitions"] for e in grid["checkpoints"]], [10, 20])
        self.assertEqual(grid["checkpoints"][0]["conditions"], ["mixed"])
        self.assertEqual(grid["scope"], {"conditions": ["mixed"], "rows": [0, 3, 6, 9]})

    def test_later_jobs_merge_into_the_existing_record(self):
        self.run_rescore(fake_cells(), checkpoints="final")
        self.run_rescore(fake_cells(), checkpoints="20")
        _, record, _ = self.run_rescore(fake_cells(), checkpoints="10")
        grid = self.grid()
        self.assertEqual(grid, record)
        self.assertEqual([e["transitions"] for e in grid["checkpoints"]], [10, 20, 30])
        self.assertEqual(grid["checkpoints"][2]["conditions"], ["waves", "mixed"])
        self.assertEqual(grid["scope"]["conditions"], ["waves", "mixed"])
        self.assertFalse((self.run / "rescore-waves_surface_lift_v1" / ".grid.lock").exists())

    def test_a_checkpoint_already_rescored_refuses_before_scoring(self):
        self.run_rescore(fake_cells(), checkpoints="20")
        with self.assertRaisesRegex(ValueError, "already re-scored"):
            self.run_rescore(fake_cells(), checkpoints="all")
        # A half-written checkpoint directory (a killed job) refuses too.
        (self.run / "rescore-waves_surface_lift_v1" / "10").mkdir()
        with self.assertRaisesRegex(ValueError, "already re-scored"):
            self.run_rescore(fake_cells(), checkpoints="10")

    def test_a_held_lock_fails_the_merge_and_keeps_the_record(self):
        base = self.run / "rescore-waves_surface_lift_v1"
        base.mkdir()
        (base / ".grid.lock").write_text("other job")
        with patch.object(checkpoint_grid, "LOCK_WAIT_S", 0):
            with self.assertRaisesRegex(RuntimeError, "grid.json not merged"):
                self.run_rescore(fake_cells(), checkpoints="10")
        self.assertFalse((base / "grid.json").exists())
        self.assertEqual((base / ".grid.lock").read_text(), "other job")

    def test_checkpoint_sets(self):
        points = (10, 20, 30)
        select = checkpoint_grid.select_checkpoints
        self.assertEqual(select(points, "final"), (30,))
        self.assertEqual(select(points, "earlier"), (10, 20))
        self.assertEqual(select(points, "all"), points)
        self.assertEqual(select(points, "30,10"), (10, 30))
        for bad in ("15", "10,10", "first"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select(points, bad)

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
        with patch.object(checkpoint_grid, "rescore_checkpoints", fake), patch.dict(
            "os.environ", env
        ), patch("sys.stdout"):
            checkpoint_grid.rescore_main(argv + ["--checkpoints", "10,20", "--checkpoints", "earlier"])
            checkpoint_grid.rescore_main(argv)
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                checkpoint_grid.rescore_main(argv + ["--checkpoints", "a", "--checkpoints", "b", "--checkpoints", "c"])
        self.assertEqual(
            seen, [("run", "10,20"), ("other", "earlier"), ("run", "final"), ("other", "final")]
        )


if __name__ == "__main__":
    unittest.main()
