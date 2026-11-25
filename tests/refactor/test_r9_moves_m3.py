"""R9 MOVES leaf M3 verification tests.

Verifies:
- resolve_eta_bounds and SCHEDULE_MARGIN_RTOL moved to scaldp.checkpoints.contracts.
- scaldp.policies.diffusion and scaldp.supervision.denoising_targets re-export exact objects.
- Object identity holds across both import orders in fresh subprocesses.
- check_eta_bounds_against_guard works without acquiring supervision.
- Subprocess import checks prove checkpoints.contracts and config do not import supervision, trainers, or start logging.
- Mathematical, error ordering, and tolerance behavior remain exact.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
src_dir = str(ROOT / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from scaldp.checkpoints.contracts import (
    SCHEDULE_MARGIN_RTOL,
    check_eta_bounds_against_guard,
    resolve_eta_bounds,
)
import scaldp.policies.diffusion as diffusion
import scaldp.supervision.denoising_targets as denoising_targets


class R9MovesM3ObjectIdentityTests(unittest.TestCase):
    def test_reexports_are_identical_objects(self):
        self.assertIs(diffusion.resolve_eta_bounds, resolve_eta_bounds)
        self.assertEqual(denoising_targets.SCHEDULE_MARGIN_RTOL, SCHEDULE_MARGIN_RTOL)
        self.assertEqual(SCHEDULE_MARGIN_RTOL, 1e-6)

    def test_diffusion_all_contains_resolve_eta_bounds(self):
        self.assertIn("resolve_eta_bounds", diffusion.__all__)

    def _run_probe(self, code: str) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{ROOT}/src:{ROOT}:{ROOT}/unitree_rl_mjlab"
        res = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res.returncode,
            0,
            f"Probe failed:\nstdout: {res.stdout}\nstderr: {res.stderr}",
        )

    def test_subprocess_import_order_diffusion_then_contracts(self):
        self._run_probe("""
import scaldp.policies.diffusion as d
import scaldp.checkpoints.contracts as c
assert d.resolve_eta_bounds is c.resolve_eta_bounds
""")

    def test_subprocess_import_order_contracts_then_diffusion(self):
        self._run_probe("""
import scaldp.checkpoints.contracts as c
import scaldp.policies.diffusion as d
assert d.resolve_eta_bounds is c.resolve_eta_bounds
""")

    def test_subprocess_import_order_targets_then_contracts(self):
        self._run_probe("""
import scaldp.supervision.denoising_targets as t
import scaldp.checkpoints.contracts as c
assert t.SCHEDULE_MARGIN_RTOL is c.SCHEDULE_MARGIN_RTOL
assert t.SCHEDULE_MARGIN_RTOL == 1e-6
""")

    def test_subprocess_import_order_contracts_then_targets(self):
        self._run_probe("""
import scaldp.checkpoints.contracts as c
import scaldp.supervision.denoising_targets as t
assert t.SCHEDULE_MARGIN_RTOL is c.SCHEDULE_MARGIN_RTOL
assert t.SCHEDULE_MARGIN_RTOL == 1e-6
""")


class R9MovesM3SemanticsTests(unittest.TestCase):
    def test_optional_off_semantics(self):
        self.assertIsNone(resolve_eta_bounds(None, None, 2.5))

    def test_one_sided_refusal_ordering(self):
        with self.assertRaisesRegex(
            ValueError, "eta_max_fraction and eta_min must be set together"
        ):
            resolve_eta_bounds(0.2, None, 2.5)
        with self.assertRaisesRegex(
            ValueError, "eta_max_fraction and eta_min must be set together"
        ):
            resolve_eta_bounds(None, 1e-4, 2.5)

    def test_fraction_bounds_and_finiteness(self):
        for bad_fraction in (
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            -0.1,
            1.0,
            1.5,
        ):
            with self.subTest(bad_fraction=bad_fraction):
                with self.assertRaisesRegex(
                    ValueError, "eta_max_fraction must be in \\(0, 1\\)"
                ):
                    resolve_eta_bounds(bad_fraction, 1e-4, 2.5)

    def test_lower_bounds_and_finiteness(self):
        for bad_lower in (float("nan"), float("inf"), float("-inf"), 0.0, -1e-4):
            with self.subTest(bad_lower=bad_lower):
                with self.assertRaisesRegex(ValueError, "eta_min must be positive"):
                    resolve_eta_bounds(0.2, bad_lower, 2.5)

    def test_bounds_ordering_refusal(self):
        # upper = 0.2 * 2.0**2 = 0.8
        with self.assertRaisesRegex(
            ValueError, "eta_min must be below eta_max_fraction \\* initial_std\\*\\*2"
        ):
            resolve_eta_bounds(0.2, 0.8, 2.0)
        with self.assertRaisesRegex(
            ValueError, "eta_min must be below eta_max_fraction \\* initial_std\\*\\*2"
        ):
            resolve_eta_bounds(0.2, 0.9, 2.0)

    def test_valid_bounds_calculation(self):
        fraction = 0.2
        eta_min = 1e-4
        initial_std = 2.5
        prior = initial_std**2  # 6.25
        expected_upper = fraction * prior  # 1.25
        bounds = resolve_eta_bounds(fraction, eta_min, initial_std)
        self.assertIsNotNone(bounds)
        lower, upper = bounds
        self.assertEqual(lower, eta_min)
        self.assertEqual(upper, expected_upper)


class R9MovesM3GuardTests(unittest.TestCase):
    def test_guard_with_none_inputs(self):
        # None eta_bounds or None guided_settings exits silently without raising
        check_eta_bounds_against_guard(None, None, 2.5)
        check_eta_bounds_against_guard((1e-4, 1.25), None, 2.5)
        check_eta_bounds_against_guard(
            None, SimpleNamespace(a_min=0.8, eta_min=1e-4), 2.5
        )

    def test_guard_valid_boundaries(self):
        initial_std = 2.5
        # guard_upper = (1 - 0.8) * 2.5**2 = 1.25
        settings = SimpleNamespace(a_min=0.8, eta_min=1e-4)
        check_eta_bounds_against_guard((1e-4, 1.25), settings, initial_std)

        # Right at the margin with SCHEDULE_MARGIN_RTOL tolerance:
        tol = SCHEDULE_MARGIN_RTOL
        guard_upper = (1.0 - settings.a_min) * initial_std**2
        check_eta_bounds_against_guard(
            (settings.eta_min * (1.0 - tol), guard_upper * (1.0 + tol)),
            settings,
            initial_std,
        )

    def test_guard_rejects_exceeded_upper_margin(self):
        initial_std = 2.5
        settings = SimpleNamespace(a_min=0.8, eta_min=1e-4)
        tol = SCHEDULE_MARGIN_RTOL
        with self.assertRaisesRegex(
            ValueError, "bounds eta at .*, above the guided_distillation.a_min margin"
        ):
            check_eta_bounds_against_guard(
                (1e-4, 1.25 * (1.0 + tol * 2.0)), settings, initial_std
            )

    def test_guard_rejects_under_lower_margin(self):
        initial_std = 2.5
        settings = SimpleNamespace(a_min=0.8, eta_min=1e-4)
        tol = SCHEDULE_MARGIN_RTOL
        with self.assertRaisesRegex(ValueError, "is below guided_distillation.eta_min"):
            check_eta_bounds_against_guard(
                (1e-4 * (1.0 - tol * 2.0), 1.25), settings, initial_std
            )


class R9MovesM3ImportPurityTests(unittest.TestCase):
    def _run_probe(self, code: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{ROOT}/src:{ROOT}:{ROOT}/unitree_rl_mjlab"
        res = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res.returncode,
            0,
            f"Purity probe failed:\nstdout: {res.stdout}\nstderr: {res.stderr}",
        )
        return res

    def test_checkpoints_contracts_import_does_not_acquire_supervision_or_trainers(
        self,
    ):
        self._run_probe("""
import sys
import scaldp.checkpoints.contracts as contracts

assert not any(m.startswith("scaldp.supervision") for m in sys.modules), (
    f"scaldp.supervision loaded: {[m for m in sys.modules if m.startswith('scaldp.supervision')]}"
)
assert not any(m.startswith("scaldp.trainers") for m in sys.modules), (
    f"scaldp.trainers loaded: {[m for m in sys.modules if m.startswith('scaldp.trainers')]}"
)
if "wandb" in sys.modules:
    import wandb
    assert wandb.run is None, "active wandb run detected"
""")

    def test_guard_execution_does_not_acquire_supervision(self):
        self._run_probe("""
import sys
from types import SimpleNamespace
import scaldp.checkpoints.contracts as contracts

settings = SimpleNamespace(a_min=0.8, eta_min=1e-4)
contracts.check_eta_bounds_against_guard((1e-4, 1.25), settings, 2.5)

assert not any(m.startswith("scaldp.supervision") for m in sys.modules), (
    f"scaldp.supervision acquired during guard execution: {[m for m in sys.modules if m.startswith('scaldp.supervision')]}"
)
""")

    def test_config_import_does_not_acquire_supervision_or_trainers(self):
        self._run_probe("""
import sys
import scaldp.config as config

assert not any(m.startswith("scaldp.supervision") for m in sys.modules), (
    f"scaldp.supervision loaded: {[m for m in sys.modules if m.startswith('scaldp.supervision')]}"
)
assert not any(m.startswith("scaldp.trainers") for m in sys.modules), (
    f"scaldp.trainers loaded: {[m for m in sys.modules if m.startswith('scaldp.trainers')]}"
)
if "wandb" in sys.modules:
    import wandb
    assert wandb.run is None, "active wandb run detected"
""")


class R9MovesM3PatchCompatibilityTests(unittest.TestCase):
    def test_patch_on_diffusion_resolve_eta_bounds(self):
        sentinel = (0.5, 0.5)
        with patch.object(diffusion, "resolve_eta_bounds", return_value=sentinel):
            self.assertEqual(diffusion.resolve_eta_bounds(None, None, 1.0), sentinel)

    def test_patch_on_contracts_resolve_eta_bounds(self):
        sentinel = (0.5, 0.5)
        with patch(
            "scaldp.checkpoints.contracts.resolve_eta_bounds", return_value=sentinel
        ):
            import scaldp.checkpoints.contracts as c

            self.assertEqual(c.resolve_eta_bounds(None, None, 1.0), sentinel)


if __name__ == "__main__":
    unittest.main()
