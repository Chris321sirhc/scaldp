"""Prove that our observation normaliser is the correct one, and the reference's is not.

The re-implementation deliberately keeps our version rather than copying the
reference's (`.agent/decisions.md`, 2026-08-29). That decision rests on a
correctness claim, so the claim is executable rather than asserted. See
`docs/normalizer-correctness.md` for the derivation these tests check.

Nothing here needs a GPU, an environment or the vendored tree: both update rules
are reproduced in a few lines each, which is the whole point. The reference rule is
transcribed from `vendor/trudi-b564c531/src/torchrl/reppo_util.py:441-470`; ours from
`trudi/normalizer.py:21-40`.
"""

from __future__ import annotations

import unittest

import torch


def _ours(chunks: list[torch.Tensor]) -> torch.Tensor:
    """Chan's parallel algorithm, with the group-mean difference taken before the
    running mean moves."""
    mean = torch.zeros(1, dtype=torch.float64)
    var = torch.zeros(1, dtype=torch.float64)
    count = 0.0
    for x in chunks:
        n = x.shape[0]
        batch_mean, batch_var = x.mean(), x.var(unbiased=False)
        if count == 0:
            mean, var, count = batch_mean.reshape(1), batch_var.reshape(1), float(n)
            continue
        total = count + n
        delta = batch_mean - mean
        m2 = var * count + batch_var * n + delta.square() * count * n / total
        mean = mean + delta * (n / total)
        var = m2 / total
        count = total
    return var


def _reference(chunks: list[torch.Tensor]) -> torch.Tensor:
    """The same algorithm with the mean updated first, so the cross term uses the
    post-update mean."""
    mean = torch.zeros(1, dtype=torch.float64)
    var = torch.zeros(1, dtype=torch.float64)
    count = 0.0
    for x in chunks:
        n = x.shape[0]
        batch_mean = x.mean()
        total = count + n
        delta = batch_mean - mean
        mean = mean + delta * (n / total)
        if count > 0:
            delta2 = batch_mean - mean
            m2 = var * count + x.var(unbiased=False) * n + delta2.square() * (count * n / total)
            var = m2 / total
        else:
            var = ((x - mean) ** 2).mean().reshape(1)
        count = total
    return var


def _stream(drift: float, batches: int = 200, size: int = 1024) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return [
        torch.randn(size, generator=generator, dtype=torch.float64) + drift * index
        for index in range(batches)
    ]


class TestNormalizerCorrectness(unittest.TestCase):
    def test_ours_reproduces_the_exact_population_variance(self):
        """The strong form of the claim: not "close", but equal to round-off."""
        for drift in (0.0, 0.02, 0.2):
            with self.subTest(drift=drift):
                chunks = _stream(drift)
                exact = torch.cat(chunks).var(unbiased=False)
                self.assertLess(abs(float(_ours(chunks) - exact) / float(exact)), 1e-12)

    def test_the_reference_underestimates_and_never_overestimates(self):
        for drift in (0.0, 0.02, 0.2):
            with self.subTest(drift=drift):
                chunks = _stream(drift)
                exact = float(torch.cat(chunks).var(unbiased=False))
                self.assertLess(float(_reference(chunks)), exact)

    def test_the_bias_grows_with_distribution_shift(self):
        """A stationary stream barely notices; a drifting one does not recover."""
        errors = []
        for drift in (0.0, 0.02, 0.2):
            chunks = _stream(drift)
            exact = float(torch.cat(chunks).var(unbiased=False))
            errors.append((exact - float(_reference(chunks))) / exact)
        self.assertLess(errors[0], 1e-4)
        self.assertGreater(errors[1], errors[0])
        self.assertGreater(errors[2], errors[1])

    def test_the_cross_term_is_off_by_exactly_the_derived_factor(self):
        """Chan's term is delta^2 * n_a * n_b / N. Taking delta after the mean moves
        multiplies it by (n_a / N)^2, and nothing else changes."""
        n_a, n_b, delta = 8192.0, 1024.0, 0.37
        total = n_a + n_b
        correct = delta**2 * n_a * n_b / total
        post_update_delta = delta * (n_a / total)
        reference = post_update_delta**2 * (n_a * n_b / total)
        self.assertAlmostEqual(reference / correct, (n_a / total) ** 2, places=12)
        self.assertLess(reference, correct)


if __name__ == "__main__":
    unittest.main()
