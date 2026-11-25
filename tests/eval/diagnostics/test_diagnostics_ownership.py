"""R6: diagnostics owners, inert imports and the two historical delegates."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[3]
PROBE_SCRIPT = ROOT / "scripts" / "probe_expert_disagreement.py"


def _fresh_modules(statement):
    """Modules a fresh interpreter holds after ``statement``, plus env/path drift."""
    code = (
        'import os, sys; gl = os.environ.get("MUJOCO_GL"); path = list(sys.path)\n'
        f"{statement}\n"
        'print(sorted(sys.modules)); print(os.environ.get("MUJOCO_GL") != gl, sys.path != path)'
    )
    env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        stdin=subprocess.DEVNULL,
    ).stdout.splitlines()
    return eval(out[0]), out[1]


def _loaded(modules, root):
    return any(m == root or m.startswith(root + ".") for m in modules)


class DisagreementKernelTests(unittest.TestCase):
    def test_kernel_is_versioned_and_keeps_directed_std_semantics(self):
        from scaldp.eval.diagnostics import disagreement_metrics as kernel

        self.assertEqual(
            kernel.DISAGREEMENT_METRIC_VERSION, "ct-expert-probe-package1@3ba2ccb"
        )
        actions = torch.tensor([[[1.0, 2.0], [1.0, 2.0]], [[5.0, 10.0], [5.0, 10.0]]])
        std = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
        result = kernel.distances(
            actions, std, torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0]), 0.25
        )
        # Directed: the denominator is the on-family (row) expert's std.
        torch.testing.assert_close(result["std_rms"][0, 1], torch.tensor([1.5, 1.5]))
        torch.testing.assert_close(result["std_rms"][1, 0], torch.tensor([0.75, 0.75]))
        summary = kernel.summarize(
            {"std_rms": [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]}
        )
        self.assertEqual(
            summary["std_rms"]["share_above"], {"1": 0.75, "2": 0.5, "3": 0.25}
        )

    def test_script_delegate_reexports_the_package_owners(self):
        from scaldp.eval.diagnostics import disagreement_metrics, expert_disagreement

        spec = importlib.util.spec_from_file_location("probe_delegate", PROBE_SCRIPT)
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        self.assertIs(probe.distances, disagreement_metrics.distances)
        self.assertIs(probe.summarize, disagreement_metrics.summarize)
        self.assertIs(probe.main, expert_disagreement.main)
        self.assertIs(probe.write_report, expert_disagreement.write_report)
        self.assertIs(expert_disagreement.distances, disagreement_metrics.distances)
        self.assertEqual(expert_disagreement.ROOT, ROOT)


class InertImportTests(unittest.TestCase):
    LIVE = (
        "mjlab",
        "mujoco",
        "wandb",
        "src.tasks",
        "scaldp.envs",
        "scaldp.runs",
        "scaldp.trainers",
        "scaldp.eval.runner",
        "scaldp.eval.diagnostics.gait",
        "scaldp.eval.diagnostics.expert_disagreement",
    )

    def test_package_initializers_load_nothing(self):
        modules, drift = _fresh_modules(
            "import scaldp, scaldp.eval, scaldp.eval.diagnostics"
        )
        self.assertEqual(drift, "False False")
        for root in ("torch",) + self.LIVE:
            self.assertFalse(_loaded(modules, root), root)

    def test_kernel_loads_torch_and_no_live_owner(self):
        modules, drift = _fresh_modules(
            "import scaldp.eval.diagnostics.disagreement_metrics"
        )
        self.assertEqual(drift, "False False")
        self.assertTrue(_loaded(modules, "torch"))
        for root in self.LIVE:
            self.assertFalse(_loaded(modules, root), root)

    def test_offline_gait_readers_load_no_tensor_or_live_owner(self):
        modules, drift = _fresh_modules(
            "import scaldp.analysis.gait_probe, scaldp.analysis.gait_figures"
        )
        self.assertEqual(drift, "False False")
        for root in ("torch", "scaldp.eval.diagnostics") + self.LIVE:
            self.assertFalse(_loaded(modules, root), root)


class GaitDelegateTests(unittest.TestCase):
    def test_record_delegates_with_the_parsed_namespace(self):
        from scaldp.analysis import gait_probe
        from scaldp.eval.diagnostics import gait

        argv = [
            "gait_probe",
            "record",
            "--policy",
            "teacher:stairs",
            "--tag",
            "ppo",
            "--out",
            "D",
            "--rows",
            "0",
            "3",
        ]
        with (
            mock.patch.object(gait, "record") as live,
            mock.patch.object(sys, "argv", argv),
        ):
            gait_probe.main()
        (args,), _ = live.call_args
        self.assertEqual(
            vars(args),
            {
                "mode": "record",
                "policy": "teacher:stairs",
                "tag": "ppo",
                "out": "D",
                "rows": [0, 3],
                "episodes": 100,
                "device": "cuda:0",
                "family": None,
                "task": None,
            },
        )

    def test_live_owner_keeps_record_anchors(self):
        from scaldp.analysis import gait_probe
        from scaldp.eval.diagnostics import gait

        self.assertEqual(gait.REPO_ROOT, ROOT)
        self.assertEqual(gait.FOOT_BODIES, gait_probe.FOOT_BODIES)
        self.assertFalse(hasattr(gait_probe, "_StateTap"))


if __name__ == "__main__":
    unittest.main()
