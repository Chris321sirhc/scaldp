"""P4a: our diffusion actor must stay numerically equal to the reference's.

This is the fast guard. If a future change to trudi/ breaks congruence, this fails
in seconds instead of after a 45 GPU-hour campaign.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "trudi-b564c531"


@unittest.skipUnless(VENDOR.exists(), "vendor tree absent; run scripts/setup_vendor.py")
class EquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from equivalence.compare_terms import collect_terms

        cls.terms, cls.notes = collect_terms()

    def test_every_term_agrees(self):
        differing = [f"{t.name} (abs {t.max_abs:.2e}, rel {t.max_rel:.2e})" for t in self.terms if not t.agrees]
        self.assertEqual(differing, [], "terms diverged from the reference: " + "; ".join(differing))

    def test_the_comparison_actually_covered_the_load_bearing_terms(self):
        # Guards against a refactor that quietly stops comparing something and then
        # reports a clean sweep of whatever is left.
        names = {t.name for t in self.terms}
        for required in (
            "trajectory KL, perturbed old",
            "total actor loss",
            "action, SDE sampler",
            "action, ODE sampler",
            "d(loss)/d(friction)",
        ):
            self.assertIn(required, names)

    def test_kl_is_exactly_zero_when_old_equals_new(self):
        term = next(t for t in self.terms if "old == new" in t.name)
        self.assertEqual(float(term.ours), 0.0)
        self.assertEqual(float(term.theirs), 0.0)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(VENDOR.exists(), "vendor tree absent; run scripts/setup_vendor.py")
class CriticTargetTests(unittest.TestCase):
    """B1 is a measured quantity, not an opinion. These pin the measurement."""

    def test_the_two_targets_are_valid_distributions(self):
        import torch

        from equivalence.critic_target import ATOMS, VMAX, VMIN

        sys.path.insert(0, str(VENDOR))
        from src.torchrl.reppo_util import hl_gauss

        from trudi.policies.critic import DistributionalCritic

        targets = torch.rand(256) * (VMAX - VMIN) + VMIN
        ours = DistributionalCritic(4, 2, 32, ATOMS, (VMIN, VMAX), 16).target_distribution(targets)
        theirs = hl_gauss(targets.reshape(-1, 1), VMIN, VMAX, ATOMS).reshape(ours.shape)
        for name, dist in (("ours", ours), ("theirs", theirs)):
            self.assertTrue(torch.allclose(dist.sum(-1), torch.ones(dist.shape[0]), atol=1e-3), name)

    def test_the_targets_measurably_differ_inside_the_support(self):
        import torch

        from equivalence.critic_target import compare

        stats = compare(torch.rand(1024) * 150.0)
        # If this ever drops to zero, someone has changed one of the two
        # implementations and register entry B1 needs revisiting rather than deleting.
        self.assertGreater(stats["tv_mean"], 0.01)
        self.assertLess(stats["tv_mean"], 0.5)
