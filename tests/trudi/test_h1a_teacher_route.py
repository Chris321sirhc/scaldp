"""Exercise the real single-family H1a AM gate against pinned Go2 teachers.

The selected AM weight is synthetic test input (1.0), not a campaign selection.
No simulator or training run is constructed.
"""

from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from scaldp.config import load_config_sources
from scaldp.config_action_matching import load_action_matching_config
from scaldp.supervision.guided_kd import (
    TeacherGateError,
    load_depth_am_gate,
    resolve_depth_am_config,
)


ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("stairs", "slopes", "rough", "waves")
STUDENTS = ("trudi", "gaussian")


class H1aTeacherRouteTests(unittest.TestCase):
    def test_each_student_family_loads_and_queries_only_its_pinned_teacher(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            (temp_root / "shared.yaml").write_bytes(
                (ROOT / "configs/trudi/shared.yaml").read_bytes()
            )

            for family in FAMILIES:
                for student in STUDENTS:
                    with self.subTest(family=family, student=student):
                        source = ROOT / (
                            f"configs/trudi/h1a_go2_depth_{family}_{student}_"
                            "am_selected.yaml"
                        )
                        _, overlay = load_config_sources(source)
                        overlay["recipe_parameters"]["campaign_values"][
                            "selected_lambda"
                        ] = 1.0
                        test_config_path = temp_root / source.name
                        test_config_path.write_text(
                            yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8"
                        )

                        config = load_action_matching_config(
                            test_config_path, config_root=ROOT / "configs"
                        )
                        self.assertEqual(
                            config["recipe_parameters"]["campaign_values"][
                                "selected_lambda"
                            ],
                            1.0,
                        )
                        self.assertEqual(config["action_matching"]["lambda"], 1.0)

                        # Historical selected 234-D weights remain loadable; the new
                        # campaign manifest deliberately has no selected weights yet.
                        config["contract"].update(teacher_kind="scan_actor", teacher_observation_dim=234)
                        config["teacher_manifest"] = "configs/go2_teachers/artifacts.json"
                        config["action_matching"]["teacher"].update(
                            manifest="configs/go2_teachers/artifacts.json", observation_dim=234)
                        resolved = resolve_depth_am_config(config, ROOT)
                        self.assertEqual(set(resolved), {family})
                        expert = config["action_matching"]["teacher"]["experts"]
                        self.assertEqual(tuple(expert), (family,))
                        self.assertEqual(expert[family]["sha256"], resolved[family]["sha256"])

                        gate = load_depth_am_gate(config, ROOT, device="cpu")
                        self.assertEqual(gate.families, (family,))
                        self.assertEqual(len(gate.experts), 1)
                        self.assertEqual(len(gate.settings.routing.experts), 1)
                        self.assertEqual(
                            gate.settings.routing.experts[0].family, family
                        )
                        self.assertEqual(
                            gate.settings.routing.experts[0].sha256,
                            resolved[family]["sha256"],
                        )
                        gate.validate_routing((family,))

                        wrong_family = next(
                            candidate for candidate in FAMILIES if candidate != family
                        )
                        with self.assertRaises(TeacherGateError):
                            gate.validate_routing((wrong_family,))

                        scan = torch.linspace(-0.1, 0.1, 2 * 234).reshape(2, 234)
                        labels = torch.zeros(2, dtype=torch.long)
                        actions = gate.query(scan, labels)
                        self.assertEqual(actions.shape, (2, 12))
                        self.assertEqual(actions.dtype, torch.float32)
                        self.assertTrue(torch.isfinite(actions).all())

                        with self.assertRaises(TeacherGateError):
                            gate.query(scan, torch.ones(2, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
