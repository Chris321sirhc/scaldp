from __future__ import annotations

import unittest

import torch

from scaldp.observations.normalizer import EmpiricalNormalizer


class ChanDeltaTests(unittest.TestCase):
    @staticmethod
    def _feed(normalizer: EmpiricalNormalizer) -> EmpiricalNormalizer:
        normalizer.update(torch.tensor([[0.0], [2.0]]))
        normalizer.update(torch.tensor([[4.0], [6.0]]))
        return normalizer

    def test_default_chan_delta_is_pre(self) -> None:
        normalizer = EmpiricalNormalizer(1)

        self.assertEqual(normalizer.chan_delta, "pre")

    def test_pre_chan_delta_matches_the_correct_chan_formula(self) -> None:
        normalizer = self._feed(EmpiricalNormalizer(1, chan_delta="pre"))

        self.assertAlmostEqual(float(normalizer.mean), 3.0)
        self.assertAlmostEqual(float(normalizer.var), 5.0)

    def test_post_chan_delta_reproduces_the_reference_formula(self) -> None:
        normalizer = self._feed(EmpiricalNormalizer(1, chan_delta="post"))

        self.assertAlmostEqual(float(normalizer.mean), 3.0)
        self.assertAlmostEqual(float(normalizer.var), 2.0)

    def test_chan_delta_rejects_unknown_modes(self) -> None:
        with self.assertRaisesRegex(ValueError, "chan_delta"):
            EmpiricalNormalizer(1, chan_delta="middle")


if __name__ == "__main__":
    unittest.main()
