"""KD checkpoint RNG reload accepts device-mapped state without changing draws."""

import io
import unittest

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.supervision.gaussian_kd import GaussianKdLoss
from scaldp.supervision.guided_kd import GuidedKdLoss
from tests.trudi.test_gaussian_arm import kd_settings


class DeviceMappedState:
    """CPU-only stand-in for an RNG ByteTensor moved by map_location=cuda."""

    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self.value


class CpuStateGenerator:
    """Use a real generator, enforcing the same state type as Torch."""

    def __init__(self, generator):
        self.generator = generator

    def set_state(self, state):
        if (
            not isinstance(state, torch.Tensor)
            or state.device.type != "cpu"
            or state.dtype != torch.uint8
        ):
            raise TypeError("RNG state must be a torch.ByteTensor")
        self.generator.set_state(state)


class KdRngResumeTests(unittest.TestCase):
    def _check_resume(self, owner):
        def make(seed):
            return owner(
                kd_settings(),
                steps=8,
                action_dim=8,
                initial_std=2.5,
                seed=seed,
                device=torch.device("cpu"),
            )

        uninterrupted, resumed = make(5), make(99)
        torch.randn(37, generator=uninterrupted.generator)
        # Exercise real checkpoint serialization before simulating device mapping.
        checkpoint = io.BytesIO()
        torch.save(uninterrupted.state_dict(), checkpoint)
        checkpoint.seek(0)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        saved = state["generator"].clone()
        expected = torch.randn(64, generator=uninterrupted.generator)
        generator = resumed.generator
        resumed.generator = CpuStateGenerator(generator)
        mapped = DeviceMappedState(state["generator"])
        # Prove the stand-in reproduces the pre-fix failure.
        with self.assertRaisesRegex(TypeError, "RNG state must be a torch.ByteTensor"):
            resumed.generator.set_state(mapped)
        resumed.load_state_dict({"generator": mapped})
        resumed.generator = generator
        self.assertTrue(torch.equal(saved, state["generator"]))
        self.assertTrue(torch.equal(saved, resumed.state_dict()["generator"]))
        self.assertTrue(torch.equal(expected, torch.randn(64, generator=generator)))

    def test_guided_device_mapped_state_resumes_exact_draws(self):
        self._check_resume(GuidedKdLoss)

    def test_gaussian_device_mapped_state_resumes_exact_draws(self):
        self._check_resume(GaussianKdLoss)


if __name__ == "__main__":
    unittest.main()
