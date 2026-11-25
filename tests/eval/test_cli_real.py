"""Real approved scan/depth CPU actors + runtime DOUBLE. Never a simulation result."""

from dataclasses import replace
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import yaml
from scaldp.eval.cli import digest
from scaldp.eval.interfaces import ObservationBatch
from scaldp.eval.resolve import resolve_cell
from scaldp.eval.adapters import load_actor
from .test_adapters import batch, guards, ROOT
from .test_adapters_real import SCAN, DEPTH, real_ref
from .test_core_runner import RuntimeDouble
from .test_core_spec import suite_data
from .test_cli import invoke


@unittest.skipUnless(
    all((ROOT / p).is_file() for p in (SCAN, DEPTH)),
    "requires approved artifact read-only mount",
)
class RealCliDoubleTests(unittest.TestCase):
    def exercise(self, root, fail=False):
        suite = suite_data()
        suite["conditions"]["stairs"].update(
            rows=[0], episodes_per_row=2, batch_envs=2, horizon_steps=5
        )
        suite_path = root / "suite.yaml"
        suite_path.write_text(yaml.safe_dump(suite))
        spec = yaml.safe_load(
            (ROOT / "eval/examples/native-pair-pinned.yaml").read_text()
        )
        spec["suite"] = {"path": str(suite_path), "sha256": digest(suite_path)}
        for key in ("scan", "depth"):
            ref = real_ref(key)
            spec["policies"][key]["checkpoint"]["path"] = str(ref.checkpoint.path)
            spec["policies"][key]["provenance"]["source"]["path"] = str(
                ref.provenance["source"].path
            )
        template = root / "template.yaml"
        template.write_text(yaml.safe_dump(spec))
        depth = real_ref("depth")
        companion = depth.checkpoint.path.parent / "params/agent.yaml"
        source_index = {
            "schema": "eval-source-index/v1",
            "runs": [
                {
                    "id": "DOUBLE-source-index-with-real-pinned-files",
                    "site": "kisski",
                    "kind": "train",
                    "robot": "go2",
                    "observation_profile": "depth",
                    "purpose": "training",
                    "started_at": "2026-10-08T12:00:00Z",
                    "training_task_id": depth.provenance["training_task_id"],
                    "training_seed": 0,
                    "source": {
                        "path": str(depth.provenance["source"].path),
                        "sha256": depth.provenance["source"].sha256,
                    },
                    "checkpoints": [
                        {
                            "path": str(depth.checkpoint.path),
                            "sha256": depth.checkpoint.sha256,
                            "complete": True,
                            "iteration": 5086,
                            "num_envs": 4096,
                            "num_steps_per_env": 24,
                            "transitions": 500072448,
                            "files": [
                                {"path": str(companion), "sha256": digest(companion)}
                            ],
                        }
                    ],
                }
            ],
        }
        index = root / "index.json"
        index.write_text(json.dumps(source_index))
        pinned = root / "resolved.yaml"
        code, out, err = invoke(
            [
                "--operation",
                "prepare-latest",
                "--source-index",
                str(index),
                "--spec",
                str(template),
                "--output",
                str(pinned),
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["transitions"], 500072448)
        runtimes = []
        actors = []

        def resolver(*args, **kwargs):
            trial = resolve_cell(*args, **kwargs)
            is_depth = trial.cell.policy.observation_profile == "depth"

            class Runtime(RuntimeDouble):
                def reset(self, seed):
                    return batch(self.num_envs, depth=is_depth)

                def step(self, actions):
                    self.observed_actions = actions
                    result = super().step(actions)
                    return replace(
                        result, observations=batch(self.num_envs, depth=is_depth)
                    )

            def factory(n, seed):
                r = Runtime(n, fail_at=2 if fail else None)
                runtimes.append(r)
                return r

            return replace(trial, runtime_factory=factory)

        def actor_loader(*args):
            actor = load_actor(*args)
            actors.append(actor)
            return actor

        with (
            guards(),
            patch(
                "scaldp.eval.cli.verify_runtime",
                return_value={
                    "verified": False,
                    "kind": "runtime DOUBLE; real pinned CPU actors",
                },
            ),
            patch("scaldp.eval.resolve.resolve_cell", side_effect=resolver),
            patch("scaldp.eval.adapters.load_actor", side_effect=actor_loader),
        ):
            code, out, err = invoke(
                [
                    "--operation",
                    "run",
                    "--spec",
                    str(pinned),
                    "--all",
                    "--output",
                    str(root / "results"),
                    "--runtime-evidence",
                    "DOUBLE",
                ]
            )
        self.assertEqual(code, 1 if fail else 0, err)
        self.assertTrue(all(r.closed for r in runtimes))
        self.assertTrue(all(a._closed for a in actors))
        result = json.loads(out)
        dirs = [root / "results" / r["cell_id"] for r in result["runs"]]
        for d in dirs:
            self.assertEqual(
                invoke(["--operation", "summary", "--result", str(d)])[0], 0
            )
        if not fail:
            code, out, err = invoke(
                [
                    "--operation",
                    "compare",
                    "--result",
                    str(dirs[0]),
                    "--result",
                    str(dirs[1]),
                    "--output",
                    str(root / "comparison.json"),
                ]
            )
            self.assertEqual(code, 0, err)
            self.assertTrue(
                json.loads(out)["eligibility"]["metrics"]["task_return_v1"]["eligible"]
            )
            self.assertEqual(
                json.loads(out)["differences"]["task_return_v1"]["estimate"], 0.0
            )
        print("REAL CPU ACTORS / RUNTIME DOUBLE:", result, flush=True)
        return pinned

    def test_real_scan_depth_cli_latest_actor_runtime_double_saved_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            self.exercise(Path(td))

    def test_real_actor_incomplete_double_retains_failed_population(self):
        with tempfile.TemporaryDirectory() as td:
            self.exercise(Path(td), fail=True)

    def test_wrong_checkpoint_hash_refuses_before_rollout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec_path = self.exercise(root)
            data = yaml.safe_load(spec_path.read_text())
            data["policies"]["depth"]["checkpoint"]["sha256"] = "f" * 64
            bad = root / "bad.yaml"
            bad.write_text(yaml.safe_dump(data))
            with (
                patch(
                    "scaldp.eval.cli.verify_runtime",
                    return_value={"verified": False, "kind": "DOUBLE"},
                ),
                patch(
                    "scaldp.eval.runner.run_cell",
                    side_effect=AssertionError("must not roll out"),
                ),
            ):
                code, _, err = invoke(
                    [
                        "--operation",
                        "run",
                        "--spec",
                        str(bad),
                        "--all",
                        "--output",
                        str(root / "bad-results"),
                        "--runtime-evidence",
                        "DOUBLE",
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("SHA-256 mismatch", err)
