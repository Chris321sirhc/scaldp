"""Config owner moves preserve lookup, patching, and pickle behavior."""

import importlib
import importlib.util
from pathlib import Path
import pickle
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MOVES = (
    ("scaldp.supervision.config", "scaldp.config_guided"),
    ("scaldp.supervision.action_matching_config", "scaldp.config_action_matching"),
)


class ConfigOwnerTests(unittest.TestCase):
    def test_module_identity_and_function_globals_in_both_fresh_import_orders(self):
        for old, new in MOVES:
            for order in ((old, new), (new, old)):
                with self.subTest(order=order):
                    code = f"""
import importlib
for name in {order!r}:
    importlib.import_module(name)
old = importlib.import_module({old!r})
new = importlib.import_module({new!r})
assert old is new
for value in vars(new).values():
    if getattr(value, '__module__', None) == {old!r} and hasattr(value, '__globals__'):
        assert value.__globals__ is vars(old)
"""
                    subprocess.run(
                        [sys.executable, "-B", "-c", code],
                        check=True,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                    )

    def test_old_source_loader_patch_reaches_loader_and_keeps_default_anchor(
        self,
    ):
        from scaldp import config_action_matching as new
        from scaldp.config import default_shared_path, load_config_sources

        overlay = ROOT / "configs/trudi/action_matching_student.yaml"
        self.assertIs(new.load_config_sources, load_config_sources)
        self.assertEqual(
            default_shared_path(overlay), ROOT / "configs/trudi/shared.yaml"
        )
        expected = new.load_action_matching_config(overlay)
        with patch(
            "scaldp.supervision.action_matching_config.load_config_sources",
            wraps=load_config_sources,
        ) as shared:
            self.assertEqual(new.load_action_matching_config(overlay), expected)
            shared.assert_called_once_with(overlay)
        self.assertIs(new.load_config_sources, load_config_sources)

    def test_old_guided_helper_patch_reaches_parser(self):
        from scaldp import config_guided as new

        with patch(
            "scaldp.supervision.config._finite", side_effect=RuntimeError("patched")
        ):
            with self.assertRaisesRegex(RuntimeError, "patched"):
                new.parse_guided_settings(
                    {
                        "algorithm_profile": "canonical_reverse_base",
                        "guided_distillation": {"lambda": 1},
                    }
                )

    def test_serialized_lookups_and_contract_rows_keep_historical_modules(self):
        from scaldp import config_action_matching as am, config_guided as guided

        teacher = guided.TeacherSpec(
            None, None, "stairs", 3, 2, ("a", "b"), "joint_pos", (1.0, 1.0), (0.0, 0.0)
        )
        expert = guided.ExpertSpec(
            "stairs", "/teacher.pt", "a" * 64, "Unitree-G1-Stairs"
        )
        routing = guided.RoutingSpec("/manifest.json", ("stairs",), (expert,), (0.5,))
        settings = guided.GuidedKdSettings(
            1.0,
            "uniform",
            0.1,
            0.5,
            None,
            0.1,
            0.1,
            7919,
            0,
            teacher,
            True,
            True,
            0.25,
            routing=routing,
        )
        for obj in (
            teacher,
            expert,
            routing,
            settings,
            *am.ACTION_MATCHING_TASK_CONTRACTS.values(),
        ):
            with self.subTest(type=type(obj).__name__):
                expected = (
                    MOVES[1][0]
                    if isinstance(obj, am.ActionMatchingTaskContract)
                    else MOVES[0][0]
                )
                self.assertEqual(type(obj).__module__, expected)
                restored = pickle.loads(pickle.dumps(obj))
                self.assertEqual(restored, obj)
                self.assertIs(type(restored), type(obj))
        for old, new in MOVES:
            module = importlib.import_module(new)
            for name, value in vars(module).items():
                if callable(value) and getattr(value, "__module__", None) == old:
                    self.assertIs(pickle.loads(pickle.dumps(value)), value, name)

    def test_direct_file_delegates_export_identical_public_objects(self):
        for old, new in MOVES:
            owner = importlib.import_module(new)
            spec = importlib.util.spec_from_file_location(
                "_m2_delegate", ROOT / "src" / Path(*old.split(".")).with_suffix(".py")
            )
            delegate = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(delegate)
                for name in owner.__all__:
                    self.assertIs(getattr(delegate, name), getattr(owner, name), name)
            finally:
                sys.modules.pop("_m2_delegate", None)

    def test_guided_import_and_routing_do_not_load_supervision_implementation(self):
        code = """
import sys
from scaldp import config_guided as guided
routing = guided._parse_routing(
    {'manifest': '/teachers.json', 'families': ['stairs', 'rough']},
    {'terrain_family': 'mixed'}, None, 'teacher_std_centre', 29)
assert routing.families == ('stairs', 'rough')
assert 'torch' not in sys.modules
assert not any(name.startswith('scaldp.supervision') for name in sys.modules)
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            check=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )


if __name__ == "__main__":
    unittest.main()
