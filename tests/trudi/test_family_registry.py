"""Navigation must remain host-light and fail before runtime construction."""

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import subprocess
import sys
import unittest

from scaldp.registry import FAMILIES, SymbolRef, resolve_family
from scaldp.tasks import TASK_SPECS

ROOT = Path(__file__).resolve().parents[2]


class FamilyRegistryTests(unittest.TestCase):
    def test_every_declared_row_resolves_and_is_immutable(self):
        self.assertEqual(len({row.name for row in FAMILIES}), len(FAMILIES))
        covered = set()
        for family in FAMILIES:
            self.assertTrue(
                (ROOT / family.launch_script).is_file() or family.name.endswith("ppo")
            )
            for task in family.tasks:
                covered.add(task)
                for supervision in family.supervision:
                    if (
                        family.name in ("candidate_a", "gaussian")
                        and task == "Unitree-Go2-Rough-G1Cmd-Depth"
                        and supervision == "guided_kd"
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "teacher-free zero_kd only"
                        ):
                            resolve_family(family.name, task, supervision=supervision)
                        continue
                    descriptor = resolve_family(
                        family.name, task, supervision=supervision
                    )
                    self.assertIs(descriptor.task, TASK_SPECS[task])
                    value = descriptor.as_dict()
                    self.assertEqual(value["supervision"], supervision)
                    if descriptor.launch_config:
                        self.assertTrue(
                            (ROOT / descriptor.launch_config).is_file(),
                            descriptor.launch_config,
                        )
                    with self.assertRaises(FrozenInstanceError):
                        descriptor.supervision = "changed"
                    value["task"]["action_dim"] = -1
                    self.assertGreater(descriptor.as_dict()["task"]["action_dim"], 0)
        self.assertEqual(
            covered, {key for key, spec in TASK_SPECS.items() if not spec.legacy}
        )

    def test_fail_closed_axes_and_known_mixed_depth_gap(self):
        for arguments in (
            ("missing", "Ant-Flat"),
            ("scan_ppo", "missing"),
            ("scan_ppo", "Unitree-G1-RoughOnly"),
            ("depth_ppo", "Ant-Flat"),
            ("depth_student", "Unitree-Go2-Stairs-G1Cmd-Depth", 1),
            ("scan_ppo", "Ant-Flat", True),
            ("scan_ppo", "Ant-Flat", None, "guided_kd"),
            ("depth_student", "Unitree-Go2-Rough-G1Cmd-Depth"),
            ("candidate_a", "Unitree-Go2-Rough-G1Cmd-Depth", None, "guided_kd"),
            ("gaussian", "Unitree-Go2-Rough-G1Cmd-Depth", None, "guided_kd"),
            ("depth_dagger", "Unitree-Go2-Rough-G1Cmd-Depth"),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                resolve_family(*arguments)

    def test_depth_uses_existing_dispatch_key_and_actor_camera_teacher(self):
        row = resolve_family("depth_student", "Unitree-Go2-Stairs-G1Cmd-Depth")
        self.assertEqual(row.family.loader, "ctrudi")
        self.assertEqual(row.observations.teacher_groups, ("actor", "camera"))
        self.assertEqual(row.observations.teacher_dim, 5093)
        self.assertEqual(row.as_dict()["base_profile"]["format_version"], 5)
        self.assertEqual(
            resolve_family("action_matching", "Ant-Flat").family.loader, "trudi_student"
        )
        self.assertIsNone(
            resolve_family("multihead_student", "Unitree-G1-Rough").family.loader
        )
        self.assertEqual(
            resolve_family("candidate_a", "Unitree-Go2-Rough-G1Cmd").env_builder.name,
            "build_routed_mixed_env",
        )
        self.assertEqual(
            resolve_family("action_matching", "Ant-Flat").env_builder.name,
            "build_flat_task_env",
        )

    def test_all_descriptions_import_neither_simulation_nor_torch(self):
        code = """
import sys
from trudi.registry import FAMILIES, resolve_family
for row in FAMILIES:
    for task in row.tasks:
        for supervision in row.supervision:
            if row.name in {'candidate_a', 'gaussian'} and task == 'Unitree-Go2-Rough-G1Cmd-Depth' and supervision == 'guided_kd':
                try: resolve_family(row.name, task, supervision=supervision)
                except ValueError: continue
                raise AssertionError('mixed depth guided row must refuse')
            resolve_family(row.name, task, supervision=supervision).as_dict()
assert not any(key.split('.')[0] in {'torch', 'mjlab', 'src', 'rsl_rl', 'yaml'} for key in sys.modules)
"""
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_json_and_error_exit(self):
        command = [
            sys.executable,
            "-m",
            "trudi.registry",
            "describe",
            "--family",
            "scan_ppo",
            "--task",
            "Ant-Flat",
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["task"]["action_dim"], 8)
        result = subprocess.run(
            command[:-1] + ["missing"], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

    def test_lazy_symbol_resolves_only_on_request(self):
        self.assertIs(SymbolRef("scaldp.tasks", "TASK_SPECS").resolve(), TASK_SPECS)

    def test_descriptor_configs_and_cli_validation(self):
        for path in sorted((ROOT / "configs/families").glob("*.json")):
            axes = json.loads(path.read_text())
            expected = resolve_family(**axes).as_dict()
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "trudi.registry",
                    "describe",
                    "--config",
                    str(path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), expected)

    def test_runtime_references_and_exact_launch_defaults(self):
        try:
            import torch  # noqa: F401
            import src.tasks  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("runtime source references require the simulation image")
        from scaldp.training_eval.policy_adapters import LOADERS
        from scaldp.config import load_config, load_student_config
        from scaldp.supervision.action_matching_config import (
            load_action_matching_config,
        )

        for family in FAMILIES:
            self.assertTrue(callable(family.policy.resolve()), family.name)
            self.assertTrue(callable(family.trainer.resolve()), family.name)
            if family.loader:
                self.assertIn(family.loader, LOADERS)
            nested = ROOT / family.launch_script
            self.assertTrue(nested.is_file(), nested)
            for task in family.tasks:
                for supervision in family.supervision:
                    if (
                        family.name in ("candidate_a", "gaussian")
                        and task == "Unitree-Go2-Rough-G1Cmd-Depth"
                        and supervision == "guided_kd"
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "teacher-free zero_kd only"
                        ):
                            resolve_family(family.name, task, supervision=supervision)
                        continue
                    descriptor = resolve_family(
                        family.name, task, supervision=supervision
                    )
                    for ref in (
                        descriptor.env_builder,
                        descriptor.env_recipe,
                        descriptor.reward_recipe,
                        descriptor.action_recipe,
                        descriptor.policy_bounds,
                        descriptor.teacher_factory,
                        descriptor.ppo_config,
                        descriptor.observations.source,
                    ):
                        if ref:
                            self.assertTrue(callable(ref.resolve()), ref.qualified_name)
                    if descriptor.launch_config:
                        load = {
                            "action_matching": load_action_matching_config,
                            "multihead_student": load_student_config,
                        }.get(family.name, load_config)
                        config = load(ROOT / descriptor.launch_config)
                        self.assertEqual(
                            config["task_id"], task, descriptor.launch_config
                        )
                        if family.base_profile:
                            self.assertEqual(
                                config["algorithm_profile"], family.base_profile
                            )
                    value = descriptor.as_dict()
                    for name in value["network_components"]:
                        module, symbol = name.rsplit(".", 1)
                        self.assertTrue(callable(SymbolRef(module, symbol).resolve()))
                    for name in value["override_owners"].values():
                        if name:
                            module, symbol = name.rsplit(".", 1)
                            self.assertTrue(
                                callable(SymbolRef(module, symbol).resolve())
                            )
                    if descriptor.family.policy.module.startswith("scaldp."):
                        policy_path = value["source_files"]["policy"]
                        self.assertIsNotNone(policy_path, family.name)
                        self.assertTrue((ROOT / policy_path).is_file(), policy_path)
                    for key, path in value["source_files"].items():
                        if path:
                            self.assertTrue((ROOT / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
