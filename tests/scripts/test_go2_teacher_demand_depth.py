"""O6M (H-E68): the demand measurement runs the real depth PPO on stand-in env/runner (no CPU camera)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import eval_go2_teacher_demand, go2_teacher_demand
from scaldp.config import load_config

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
CHECKPOINT = (
    ROOT
    / "artifacts/go2_depth_ppo/go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/model_5086.pt"
)
DIGEST = "cc6ec8a777603785596b1c055283385bf781e3e663306c15aa863821d99b3cd2"
JOINTS = [
    f"{leg}_{part}_joint"
    for leg in ("FL", "FR", "RL", "RR")
    for part in ("hip", "thigh", "calf")
]


def rows():
    generator = torch.Generator().manual_seed(3)
    return [
        torch.cat(
            (
                torch.randn(1, 47, generator=generator),
                torch.rand(1, 5046, generator=generator) - 0.5,
            ),
            1,
        )
        for _ in range(4)
    ]


class FakeRunner:
    """Calls the probe trainer the way CTrudiMjlabRunner.evaluate does, with packed schema-2 rows."""

    def __init__(self, env, config, out_dir, repo_root, **kwargs):
        self.config = config

    def evaluate(self, episodes):
        (condition,) = self.config["evaluation"]["conditions"]
        for packed in rows():
            self.trainer.actor.sample(self.trainer.actor_normalizer(packed))
        return {
            f"{condition}/episodes_detail": {"length": [4.0]},
            f"{condition}/fall_rate": 0.0,
            f"{condition}/episode_length_mean": 4.0,
            f"{condition}/return_mean": 1.0,
            f"{condition}/return_std": 0.0,
            f"{condition}/terminated_fraction": 0.0,
        }


class DepthTeacherDemandTests(unittest.TestCase):
    def test_overlay_is_the_student_schema2_contract_under_the_scan_conditions(
        self,
    ) -> None:
        overlay = load_config(ROOT / go2_teacher_demand.DEPTH_CONFIG)
        student = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
        )
        self.assertEqual(
            (
                overlay["task_id"],
                overlay["contract"],
                overlay["perception"],
                overlay["evaluation"]["conditions"],
            ),
            (
                TASK,
                student["contract"],
                student["perception"],
                list(go2_teacher_demand.CONDITIONS),
            ),
        )

    def test_depth_task_refuses_without_a_pinned_checkpoint(self) -> None:
        with self.assertRaisesRegex(SystemExit, "--checkpoint and --checkpoint-sha256"):
            go2_teacher_demand.main(
                [
                    "--task",
                    TASK,
                    "--condition",
                    "play_headline",
                    "--device",
                    "cpu",
                    "--output",
                    "x",
                ]
            )

    def test_kit_shim_maps_the_positional_task(self) -> None:
        with patch.object(eval_go2_teacher_demand, "main") as main:
            eval_go2_teacher_demand.run([TASK, "--condition", "training_bridge"])
        main.assert_called_once_with(["--task", TASK, "--condition", "training_bridge"])
        self.assertRaises(
            SystemExit, eval_go2_teacher_demand.run, ["--condition", "play_headline"]
        )

    @unittest.skipUnless(
        CHECKPOINT.is_file(), f"teacher checkpoint not mounted: {CHECKPOINT}"
    )
    def test_real_depth_teacher_measures_unclipped_demand_on_packed_rows(self) -> None:
        from scaldp.supervision.depth_teacher import load_depth_ppo_teacher

        scale = (torch.full((12,), 0.25), torch.zeros(12), JOINTS)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "scaldp.envs.mjlab.build_mjlab_env",
                return_value=SimpleNamespace(close=lambda: None),
            ) as build,
            patch("scaldp.runs.runner.CTrudiMjlabRunner", FakeRunner),
            patch.object(go2_teacher_demand, "_action_term_scale", return_value=scale),
            patch.object(
                go2_teacher_demand,
                "load_teacher_records_for_robot",
                side_effect=AssertionError,
            ),
        ):
            output = Path(directory) / "play_headline.json"
            go2_teacher_demand.main(
                [
                    "--task",
                    TASK,
                    "--condition",
                    "play_headline",
                    "--device",
                    "cpu",
                    "--episodes",
                    "1",
                    "--checkpoint",
                    str(CHECKPOINT),
                    "--checkpoint-sha256",
                    DIGEST,
                    "--output",
                    str(output),
                    "--save-actions",
                ]
            )
            report = json.loads(output.read_text())
            saved = (Path(directory) / "play_headline_actions.npz").is_file()
        self.assertEqual(
            (
                build.call_args.args[0],
                build.call_args.kwargs["expected_contract"],
                saved,
            ),
            (TASK, (47, 1222, 12), True),
        )
        self.assertEqual(
            (report["mode"], report["clip"], report["checkpoint_sha256"]),
            ("raw", None, DIGEST),
        )
        self.assertEqual(report["task_id_as_trained"], TASK)
        self.assertEqual(
            (
                report["teacher_normalization"]["eps"],
                report["teacher_normalization"]["groups"],
            ),
            (0.01, ["actor"]),
        )
        # The recorded stream is the teacher's own raw output on those rows, unclipped.
        teacher = load_depth_ppo_teacher(CHECKPOINT, DIGEST, task_id=TASK)
        expected = torch.cat([teacher(row) for row in rows()]).abs().max().item()
        self.assertAlmostEqual(
            report["action_statistics"]["max_abs_action"], expected, places=5
        )


if __name__ == "__main__":
    unittest.main()
