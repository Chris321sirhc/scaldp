import importlib.util
from pathlib import Path
import unittest
import torch

path = Path(__file__).resolve().parents[1] / "scripts" / "probe_expert_disagreement.py"
spec = importlib.util.spec_from_file_location("probe", path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class DisagreementTests(unittest.TestCase):
    def test_projection_scaling_and_on_family_std(self):
        # Two experts, two identical observations, nonuniform shifted support.
        actions = torch.tensor([[[1.0, 2.0], [1.0, 2.0]], [[5.0, 10.0], [5.0, 10.0]]])
        std = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
        result = probe.distances(
            actions, std, torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0]), 0.25
        )
        # Clipped q difference .75 each; policy diff [1.5, 3]; z_on [1.5,1.5].
        torch.testing.assert_close(result["box_rms"][0, 1], torch.tensor([0.75, 0.75]))
        torch.testing.assert_close(result["std_rms"][0, 1], torch.tensor([1.5, 1.5]))
        torch.testing.assert_close(result["std_rms"][1, 0], torch.tensor([0.75, 0.75]))
        torch.testing.assert_close(
            result["policy_l2"][0, 1], torch.tensor([11.25**0.5] * 2)
        )
        self.assertEqual(float(result["std_rms"][0, 0].sum()), 0)
        summary = probe.summarize({"std_rms": [torch.tensor([1.0, 2.0, 3.0, 4.0])]})
        self.assertEqual(
            summary["std_rms"]["share_above"], {"1": 0.75, "2": 0.5, "3": 0.25}
        )

    def test_matches_training_projection(self):
        from scaldp.supervision.denoising_targets import projected_teacher_latent

        torch.manual_seed(3)
        actions = torch.randn(4, 7, 12) * 4
        center = torch.linspace(-1, 1, 12)
        half = torch.linspace(0.5, 3, 12)
        std = torch.rand(4, 12) + 0.1
        result = probe.distances(actions, std, center, half, 0.02)
        latent, _ = projected_teacher_latent(
            actions.reshape(-1, 12),
            action_center=center,
            action_half_range=half,
            delta=0.02,
        )
        projected = latent.tanh().reshape(4, 7, 12)
        expected = (projected[1] - projected[0]) / (std[0] / half)
        torch.testing.assert_close(
            result["std_rms"][0, 1], expected.square().mean(-1).sqrt()
        )

    def test_nonfinite_or_zero_std_refused(self):
        for value in (0.0, float("nan")):
            with self.assertRaises(ValueError):
                probe.distances(
                    torch.zeros(2, 1, 2),
                    torch.full((2, 2), value),
                    torch.zeros(2),
                    torch.ones(2),
                    0.01,
                )


if __name__ == "__main__":
    unittest.main()
