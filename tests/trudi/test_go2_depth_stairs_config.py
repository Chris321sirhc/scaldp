"""H-E68 package 13: the matched Go2 stairs depth student pair (KD 0.01 and no-KD)."""

from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

import yaml

from scaldp.config import load_config
from scaldp.supervision.config import parse_guided_settings

ROOT = Path(__file__).resolve().parents[2]
KD = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
ZERO = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd0.yaml"
SMOKE = ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml"
TEACHER_SHA = "cc6ec8a777603785596b1c055283385bf781e3e663306c15aa863821d99b3cd2"
UNION_LOG_DET = 10.311815916045688


def _flat(value, prefix=""):
    if isinstance(value, dict):
        return {
            key: item
            for name, child in value.items()
            for key, item in _flat(child, f"{prefix}{name}.").items()
        }
    return {prefix.rstrip("."): value}


class StairsDepthStudentPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kd, cls.zero = load_config(KD), load_config(ZERO)

    def test_arms_differ_only_in_lambda(self) -> None:
        kd, zero = _flat(self.kd), _flat(self.zero)
        self.assertEqual(kd.keys(), zero.keys())
        self.assertEqual(
            {key for key in kd if kd[key] != zero[key]}, {"guided_distillation.lambda"}
        )
        self.assertEqual(
            (
                self.kd["guided_distillation"]["lambda"],
                self.zero["guided_distillation"]["lambda"],
            ),
            (0.01, 0.0),
        )

    def test_schema2_contract_and_perception_are_the_smoke_overlays(self) -> None:
        with SMOKE.open(encoding="utf-8") as stream:
            smoke = yaml.safe_load(stream)
        for config in (self.kd, self.zero):
            self.assertEqual(config["task_id"], "Unitree-Go2-Stairs-G1Cmd-Depth")
            self.assertEqual(config["terrain_family"], "stairs")
            self.assertNotIn("terrain", yaml.safe_load(KD.read_text(encoding="utf-8")))
            self.assertEqual(config["contract"], smoke["contract"])
            self.assertEqual(config["perception"], smoke["perception"])
            self.assertEqual(
                config["diffusion"]["action_bounds"],
                smoke["diffusion"]["action_bounds"],
            )
            self.assertAlmostEqual(
                sum(math.log(c) for c in config["diffusion"]["action_bounds"]["c"]),
                UNION_LOG_DET,
                places=12,
            )

    def test_budget_is_954_updates_of_4096_by_128(self) -> None:
        training = self.kd["training"]
        per_update = 4096 * training["rollout_steps"]
        updates = math.ceil(training["total_transitions"] / per_update)
        self.assertEqual(
            (training["rollout_steps"], updates, updates * per_update),
            (128, 954, 500_170_752),
        )
        self.assertEqual(training["checkpoint_interval_transitions"], 25 * per_update)
        self.assertEqual(training["evaluation_interval_transitions"], 25 * per_update)
        self.assertGreater(training["video_every_n_evaluations"], 0)

    def test_teacher_is_the_pinned_depth_ppo_and_lambda0_keeps_only_the_distance(
        self,
    ) -> None:
        kd, zero = parse_guided_settings(self.kd), parse_guided_settings(self.zero)
        for settings in (kd, zero):
            self.assertEqual(settings.teacher.loader, "go2_depth_ppo")
            self.assertEqual(settings.teacher.sha256, TEACHER_SHA)
            self.assertEqual(
                (settings.teacher.observation_dim, settings.teacher.family),
                (5093, "stairs"),
            )
            self.assertIsNone(settings.routing)
            self.assertTrue(settings.teacher_action_distance)
        self.assertEqual((kd.active, zero.active), (True, False))

    def test_launch_resolution_pins_the_real_teacher_and_its_per_joint_std(
        self,
    ) -> None:
        import copy

        from scaldp.supervision.guided_kd import resolve_guided_config

        teacher = (
            ROOT
            / "artifacts/go2_depth_ppo/go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/model_5086.pt"
        )
        if not teacher.is_file():
            self.skipTest(f"teacher checkpoint not mounted: {teacher}")
        for source in (self.kd, self.zero):
            config = copy.deepcopy(source)
            record = resolve_guided_config(config, teacher, ROOT)
            self.assertEqual(record["teacher"]["sha256"], TEACHER_SHA)
            stds = record["smoothing_std"]["teacher_std"]
            self.assertEqual(len(stds), 12)
            self.assertTrue(all(0.4 < std < 0.7 for std in stds))
            self.assertGreater(config["guided_distillation"]["smoothing_std"], 0.0)
            self.assertEqual(
                parse_guided_settings(config).teacher.loader, "go2_depth_ppo"
            )

    def test_both_arms_pass_the_declared_eval_preflight(self) -> None:
        from scaldp.eval.preflight import prepare_trudi

        spec = importlib.util.spec_from_file_location(
            "p13_base_train", ROOT / "src/scaldp/runs/launch_base.py"
        )
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        for path in (KD, ZERO):
            with self.subTest(path=path.name):
                config = base.load_profile_config(path, "canonical_reverse_base")
                self.assertEqual(
                    config["eval_preflight"],
                    "configs/trudi/managed_go2_depth_trudi_intent.yaml",
                )
                self.assertEqual(prepare_trudi(config)["mode"], "managed")


if __name__ == "__main__":
    unittest.main()
