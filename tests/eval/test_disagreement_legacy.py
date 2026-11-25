"""CPU parity checks for the package-1 disagreement kernel and summaries."""

import unittest

import torch

from scaldp.eval.diagnostics.disagreement_metrics import distances, summarize


class LegacyDisagreementParityTests(unittest.TestCase):
    def test_projection_clips_to_interior_box_before_distances(self):
        # Raw normalized actions are +3 and -3. The legacy projection clips these
        # to +0.9 and -0.9 with delta=0.1, so the box distance is 1.8.
        actions = torch.tensor([[[3.0]], [[-3.0]]], device="cpu")
        result = distances(
            actions,
            torch.ones((2, 1), device="cpu"),
            torch.zeros(1, device="cpu"),
            torch.ones(1, device="cpu"),
            0.1,
        )

        torch.testing.assert_close(result["box_rms"][0, 1], torch.tensor([1.8]))
        torch.testing.assert_close(result["box_rms"][1, 0], torch.tensor([1.8]))
        torch.testing.assert_close(result["box_rms"][0, 0], torch.tensor([0.0]))

    def test_std_distance_is_directed_by_on_family_std(self):
        actions = torch.tensor([[[0.0]], [[1.0]]], device="cpu")
        result = distances(
            actions,
            torch.tensor([[1.0], [2.0]], device="cpu"),
            torch.tensor([0.0], device="cpu"),
            torch.tensor([2.0], device="cpu"),
            0.01,
        )

        # q difference is 0.5. Dividing by std_on / half_range yields
        # 0.5/(1/2)=1.0 for family 0 and 0.5/(2/2)=0.5 for family 1.
        torch.testing.assert_close(result["std_rms"][0, 1], torch.tensor([1.0]))
        torch.testing.assert_close(result["std_rms"][1, 0], torch.tensor([0.5]))

    def test_summary_quantiles_and_strict_std_shares(self):
        summary = summarize(
            {"std_rms": [torch.tensor([0.0, 1.0, 2.0, 3.0], device="cpu")]}
        )["std_rms"]

        self.assertEqual(summary["mean"], 1.5)
        self.assertEqual(summary["p50"], 1.5)
        self.assertAlmostEqual(summary["p90"], 2.7, places=6)
        self.assertAlmostEqual(summary["p99"], 2.97, places=6)
        self.assertEqual(summary["share_above"], {"1": 0.5, "2": 0.25, "3": 0.0})


if __name__ == "__main__":
    unittest.main()
