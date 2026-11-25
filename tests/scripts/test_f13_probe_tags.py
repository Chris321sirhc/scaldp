"""F13 W&B admission: every smoke/production cell fits the service tag limit."""

from itertools import product
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scaldp.eval.interfaces import FileRef, PolicyRef, RuntimePins, Spec
from scaldp.eval.spec import expand_cells, load_suite
from scripts.tools.action_distribution import _managed_probe_identity

ROOT = Path(__file__).resolve().parents[2]


class F13ProbeTagTests(unittest.TestCase):
    def test_all_f13_cells_fit_wandb_tag_limit(self):
        for kind in ("smoke", "production"):
            suite = load_suite(ROOT / f"eval/configs/action-probe/{kind}-suite.json")
            cases = (
                [("trudi", "kd", 0)] if kind == "smoke"
                else product(("trudi", "gaussian"), ("zero", "kd", "am"), range(3))
            )
            policies, descriptions = {}, {}
            for student, arm, seed in cases:
                policy_id = f"{student}-{arm}-s{seed}"
                profile = (
                    "gaussian_reverse_base" if student == "gaussian"
                    else "canonical_reverse_base"
                )
                architecture = {"profile": profile}
                if arm == "am":
                    architecture["training_mode"] = "action_matching"
                descriptions[policy_id] = SimpleNamespace(architecture=architecture)
                # Naming consumes declarations only, never checkpoint bytes or a GPU.
                policies[policy_id] = PolicyRef(
                    policy_id, f"go2_depth_{'gaussian' if student == 'gaussian' else 'trudi'}",
                    "depth", FileRef(Path("unused-checkpoint.pt"), "0" * 64), "ode",
                    {"training_task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
                     "training_seed": seed, "transitions": 150208512},
                )
            spec = Spec(
                f"f13-action-probe-{kind}-v1", suite.source, policies,
                ({"policies": tuple(policies), "conditions": ("mixed",)},), (),
                RuntimePins("0" * 40, "0" * 40, "sha256:" + "0" * 64),
                FileRef(Path("unused-spec.json"), "0" * 64),
            )
            purpose = "smoke" if kind == "smoke" else "probe"
            with patch.dict(os.environ, {
                "RUN_SITE": "kisski", "SLURM_ARRAY_JOB_ID": "17232746",
                "SLURM_ARRAY_TASK_ID": "0",
                "RUN_CAMPAIGN": f"2026-11-11-f13-action-probe-kisski-{kind}",
            }, clear=True):
                for cell in expand_cells(spec, suite):
                    identity = _managed_probe_identity(
                        cell, descriptions[cell.policy.id], purpose=purpose
                    )
                    for tag in identity["tags"]:
                        with self.subTest(cell=cell.id, tag=tag):
                            self.assertGreaterEqual(len(tag), 1)
                            self.assertLessEqual(len(tag), 64)
