"""PF4 KIT K1: every tensor the window path builds lands on the carry's device.

``window_offsets`` built its tensor on the CPU, which only failed on CUDA
(KIT 7637539). CPU-only CI cannot see that, so these tests use two stand-ins:
the ``meta`` device, where a mixed-device operand raises, and a spy on the
factory that records the device each call site asks for.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM
from scaldp.observations import window_buffer
from scaldp.observations.window_buffer import WindowCarry, WindowLayout, window_offsets
from scaldp.inference.window import WindowEvalPredictor
from tests.trudi.test_depth_window_storage import N_ENVS, fill_storage

N, STRIDE = 3, 2


def layout(mode: str) -> WindowLayout:
    return WindowLayout(
        n_frames=N, stride=STRIDE, history_storage=mode, temporal="mean"
    )


class OffsetsDeviceTests(unittest.TestCase):
    def test_offsets_follow_the_requested_device(self) -> None:
        self.assertEqual(window_offsets(N, STRIDE, device="meta").device.type, "meta")
        self.assertEqual(window_offsets(N, STRIDE).device.type, "cpu")
        self.assertEqual(window_offsets(N, STRIDE).tolist(), [4, 2])
        self.assertEqual(
            window_offsets(N, STRIDE, include_now=True, device="meta").shape, (3,)
        )

    def test_past_rows_on_a_meta_carry_mixes_no_devices(self) -> None:
        for mode in ("embeddings", "frames"):
            with self.subTest(mode=mode):
                carry = WindowCarry(layout(mode), N_ENVS, "meta")
                offsets = window_offsets(N, STRIDE, device=carry.device)
                time_ext = torch.full(
                    (N_ENVS,), carry.capacity, dtype=torch.long, device="meta"
                )
                ep_ring = torch.zeros(N_ENVS, dtype=torch.long, device="meta")
                width = carry.rows.shape[-1] + (
                    PROPRIO_DIM if carry.proprio is not None else 0
                )
                current = torch.zeros(N_ENVS, width, device="meta")
                out = carry.past_rows(time_ext, ep_ring, offsets, current=current)
                self.assertEqual(out.shape, (N_ENVS, N - 1, width))
                # The CPU offsets that KIT 7637539 hit must still fail loudly.
                with self.assertRaises(RuntimeError):
                    carry.past_rows(
                        time_ext, ep_ring, window_offsets(N, STRIDE), current=current
                    )

    def test_predictor_window_runs_on_a_meta_carry(self) -> None:
        carry = WindowCarry(layout("frames"), N_ENVS, "meta")
        carry.initialized = True
        predictor = WindowEvalPredictor.__new__(WindowEvalPredictor)
        predictor.carry = carry
        packed = torch.zeros(
            N_ENVS,
            PROPRIO_DIM + CAMERA_SHAPE[0] * CAMERA_SHAPE[1] * CAMERA_SHAPE[2],
            device="meta",
        )
        out = predictor._window(packed, packed)
        self.assertEqual(out.shape[0], N_ENVS)
        self.assertEqual(out.device.type, "meta")


class CallSiteDeviceTests(unittest.TestCase):
    """Each window_offsets call site passes the device of the tensors it indexes."""

    def spy(self, module):
        seen: list = []
        real = window_offsets

        def wrapper(*args, **kwargs):
            seen.append(kwargs.get("device"))
            return real(*args, **kwargs)

        return mock.patch.object(module, "window_offsets", wrapper), seen

    def test_storage_gather_passes_its_device(self) -> None:
        from scaldp.trainers.storage import depth as depth_storage

        patch, seen = self.spy(depth_storage)
        storage = fill_storage("embeddings", N, STRIDE)
        with patch:
            storage.windows(torch.tensor([0, 1]))
        self.assertEqual(
            seen, [storage.carry.device]
        )  # time_ext lives on storage.device

    def test_eval_predictor_passes_the_carry_device(self) -> None:
        from scaldp.inference import window as window_eval

        patch, seen = self.spy(window_eval)
        carry = WindowCarry(layout("frames"), 2, "cpu")
        predictor = WindowEvalPredictor.__new__(WindowEvalPredictor)
        predictor.carry = carry
        packed = torch.zeros(
            2, PROPRIO_DIM + CAMERA_SHAPE[0] * CAMERA_SHAPE[1] * CAMERA_SHAPE[2]
        )
        with patch:
            predictor._window(packed, packed)
        self.assertEqual(seen, [carry.device])

    def test_engine_collection_window_passes_the_carry_device(self) -> None:
        from scaldp.trainers.base import engine
        from scaldp.observations import window_buffer as wb

        seen: list = []
        real = wb.window_offsets
        with mock.patch.object(
            wb,
            "window_offsets",
            lambda *a, **k: (seen.append(k.get("device")), real(*a, **k))[1],
        ):
            carry = WindowCarry(layout("frames"), 2, "cpu")
            fake = SimpleNamespace(
                window_carry=carry, _collection_second=lambda packed: packed
            )
            packed = torch.zeros(
                2, PROPRIO_DIM + CAMERA_SHAPE[0] * CAMERA_SHAPE[1] * CAMERA_SHAPE[2]
            )
            engine.BaseTrainer._collection_window(fake, packed)
        self.assertEqual(seen, [carry.device])


if __name__ == "__main__":
    unittest.main()
