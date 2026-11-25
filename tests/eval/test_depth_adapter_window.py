"""PF4-fix A B2 (+ B1 through the closure): ``eval/adapters/depth.construct``.

B2: a privileged-teacher window student (teacher_kind ``privileged_critic``)
constructs -- its schema differs from the registered schema-2 identity only in
teacher_kind and the history stamp, and both are accepted fail-closed. Any
other schema drift is still refused.

B1: the returned ``predict`` keeps a per-env window carry that survives a
batch-size change (the last ``plan_batches`` batch is shorter,
src/scaldp/eval/interfaces.py:218).

Fixture: a real privileged-window checkpoint payload built from the committed
overlay with a fixture teacher (tests/trudi/test_privfb_combinations, no staged
artifacts) and a minimal PolicyRef stand-in -- nothing here is artifact-gated.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.eval.interfaces import FileRef, PolicyRef
from tests.trudi.test_depth_window_eval_load import (
    camera_row,
    proprio_row,
    reference_windows,
)

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"


class ConstructPrivilegedWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from tests.trudi.test_privfb_combinations import (
            PRIV_WINDOW,
            pinned_config,
            write_privileged_teacher,
        )
        from scaldp.trainers.base import create_base_trainer
        from scaldp.training_eval.policy_adapters import sha256

        directory = Path(tempfile.mkdtemp())
        config = pinned_config(
            PRIV_WINDOW, write_privileged_teacher(directory), directory
        )
        torch.manual_seed(5)
        trainer = create_base_trainer(config, 2, "cpu")
        cls.payload = trainer.checkpoint_payload()
        source = directory / "source.json"
        source.write_text(json.dumps({"training_task_id": TASK}), encoding="utf-8")
        cls.ref = PolicyRef(
            "privwin",
            "go2_depth_trudi",
            "depth",
            FileRef(Path("/unused"), "0" * 64),
            "ode",
            {
                "training_task_id": TASK,
                "training_seed": config["seed"],
                "transitions": cls.payload["global_transitions"],
                "source": FileRef(source, sha256(source)),
            },
        )

    def test_privileged_window_student_constructs(self) -> None:
        from scaldp.eval.adapters.depth import construct

        description, model, normalizer, predict = construct(
            self.ref, self.payload, "cpu"
        )
        self.assertEqual(description.policy_id, "privwin")
        self.assertEqual(description.architecture["class"], "DiffusionActor")
        self.assertIsNotNone(model.window)
        self.assertTrue(callable(predict))

    def test_other_schema_drift_is_still_refused(self) -> None:
        from scaldp.eval.adapters.depth import construct

        payload = copy.deepcopy(self.payload)
        payload["resolved_config"]["perception"]["near"] = 0.299
        with self.assertRaisesRegex(ValueError, "camera/action schema mismatch"):
            construct(self.ref, payload, "cpu")

    def test_predict_survives_a_smaller_second_batch(self) -> None:
        """B1 through the closure: batch 2 is shorter (plan_batches tail) and
        starts fresh trials, so its windows must not inherit batch 1 history."""
        from scaldp.eval.adapters.depth import construct

        description, model, normalizer, predict = construct(
            self.ref, self.payload, "cpu"
        )
        captured: list[torch.Tensor] = []
        model.sample = lambda obs, sampler=None, generator=None: (
            captured.append(obs.detach().clone()) or torch.zeros(obs.shape[0], 12)
        )
        n_frames = model.window.n_frames
        stride = model.window.stride

        def rows(count: int, tag: float, steps: int) -> dict:
            return {
                step: {
                    "actor": torch.stack(
                        [proprio_row(step, e) + tag for e in range(count)]
                    ),
                    "camera": torch.stack([camera_row(step, e) for e in range(count)]),
                }
                for step in range(steps)
            }

        first = rows(2, 0.0, 2)
        for step in range(2):
            predict(
                first[step],
                SimpleNamespace(actor_seed=7),
                torch.Generator().manual_seed(7),
            )
            self.assertTrue(
                torch.allclose(
                    captured[step],
                    reference_windows(
                        normalizer,
                        model,
                        first,
                        step,
                        [0, 0],
                        num_envs=2,
                        n_frames=n_frames,
                        stride=stride,
                    ),
                )
            )
        shorter = rows(1, 500.0, 2)  # the last plan_batches batch is shorter
        for step in range(2):
            predict(
                shorter[step],
                SimpleNamespace(actor_seed=8),
                torch.Generator().manual_seed(8),
            )
            self.assertTrue(
                torch.allclose(
                    captured[2 + step],
                    reference_windows(
                        normalizer,
                        model,
                        shorter,
                        step,
                        [0],
                        num_envs=1,
                        n_frames=n_frames,
                        stride=stride,
                    ),
                ),
                f"shorter-batch window at step {step} is not a fresh-batch window",
            )
        self.assertEqual(len(captured), 4)


if __name__ == "__main__":
    unittest.main()
