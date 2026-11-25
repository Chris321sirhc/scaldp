"""The routed PPO input stays separate from the deployable depth actor."""

import copy
import unittest
from pathlib import Path

from scaldp.config import load_config
from scaldp.envs.recipe import configure_scan_teacher_input
from scaldp.inference.contracts import facts

ROOT = Path(__file__).resolve().parents[2]


class DepthScanRouteTests(unittest.TestCase):
    def test_teacher_free_and_am_schemas_keep_native_action_coordinates(self):
        from scaldp.checkpoints.depth import depth_policy_schema

        actions = []
        for cell in ("zero_kd", "kd1", "am1"):
            config = load_config(
                ROOT / f"configs/trudi/final_go2_depth_mixed_gaussian_{cell}.yaml"
            )
            actions.append(depth_policy_schema(config)["action"])
        self.assertEqual(actions[0], actions[1])
        self.assertEqual(actions[1], actions[2])

    def test_both_kd_classes_admit_the_campaign_scan_teacher(self):
        for student in ("trudi", "gaussian"):
            for cell in ("kd1", "kd2", "kd3"):
                with self.subTest(student=student, cell=cell):
                    config = load_config(
                        ROOT
                        / f"configs/trudi/final_go2_depth_mixed_{student}_{cell}.yaml"
                    )
                    self.assertEqual(config["contract"]["teacher_kind"], "fwdscan_actor")
                    self.assertEqual(config["contract"]["teacher_observation_dim"], 388)
                    self.assertEqual(
                        config["guided_distillation"]["teacher"]["observation_dim"], 388
                    )

    def test_teacher_group_copies_native_scan_actor_without_changing_student_inputs(
        self,
    ):
        import mjlab.tasks
        import src.tasks
        from mjlab.tasks.registry import load_env_cfg

        config = load_env_cfg("Unitree-Go2-Rough-G1Cmd-Depth", play=False)
        original = copy.deepcopy(config.observations)
        native = load_env_cfg("Unitree-Go2-Rough-G1Cmd", play=False)
        configure_scan_teacher_input(config)
        self.assertEqual(
            facts(config.observations["teacher_scan"]),
            facts(native.observations["actor"]),
        )
        for name in original:
            self.assertEqual(facts(config.observations[name]), facts(original[name]))
        self.assertNotIn("height_scan", config.observations["actor"].terms)
        self.assertIn("height_scan", config.observations["teacher_scan"].terms)


if __name__ == "__main__":
    unittest.main()
