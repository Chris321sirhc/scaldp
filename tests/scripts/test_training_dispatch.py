"""Family dispatch preserves delegated arguments and restores argv after refusal."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scaldp.runs import launch


class TrainingDispatchTests(unittest.TestCase):
    def test_dispatch_forwards_family_arguments_without_training(self):
        entry = Mock(return_value=7)
        with patch.object(launch, "family_main", entry):
            self.assertEqual(
                launch.main(
                    [
                        "--family",
                        "action_matching",
                        "--device",
                        "cpu",
                        "--config",
                        "relative.yaml",
                    ]
                ),
                7,
            )
        entry.assert_called_once_with(
            "action_matching", ["--device", "cpu", "--config", "relative.yaml"]
        )

    def test_refusal_restores_process_arguments(self):
        prior = sys.argv
        observed = []

        def refuse():
            observed.append(sys.argv[1:])
            raise ValueError("admission failed")

        with patch.object(
            launch, "family_module", return_value=SimpleNamespace(main=refuse)
        ):
            with self.assertRaisesRegex(ValueError, "admission failed"):
                launch.family_main("trudi", ["Unitree-G1-Stairs", "--device", "cpu"])
        self.assertIs(sys.argv, prior)
        self.assertEqual(observed, [["Unitree-G1-Stairs", "--device", "cpu"]])

    def test_dagger_keeps_explicit_argv_and_return_code(self):
        main = Mock(return_value=0)
        with patch.object(
            launch, "family_module", return_value=SimpleNamespace(main=main)
        ):
            self.assertEqual(launch.family_main("depth_dagger", ["--device", "cpu"]), 0)
        main.assert_called_once_with(["--device", "cpu"])

    def test_unknown_family_refuses_before_import(self):
        with patch.object(launch, "import_module") as importer:
            with self.assertRaisesRegex(ValueError, "unsupported training family"):
                launch.family_module("missing")
        importer.assert_not_called()
