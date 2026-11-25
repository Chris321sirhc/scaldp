from __future__ import annotations

import unittest

import torch

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM, TRANSPORT_DIM
from scaldp.observations.normalizer import DepthNormalizer
from scaldp.observations.normalizer import EmpiricalNormalizer


class DepthNormalizerTests(unittest.TestCase):
    def test_updates_only_proprio_and_preserves_image_bits(self) -> None:
        normalizer = DepthNormalizer()
        proprio = torch.arange(3 * PROPRIO_DIM, dtype=torch.float32).reshape(
            3, PROPRIO_DIM
        )
        camera = torch.randn(3, *CAMERA_SHAPE)
        packed = torch.cat((proprio, camera.flatten(start_dim=1)), dim=1)
        normalizer.update(packed)
        output = normalizer(packed)
        self.assertEqual(tuple(output.shape), (3, TRANSPORT_DIM))
        self.assertTrue(torch.equal(output[:, PROPRIO_DIM:], packed[:, PROPRIO_DIM:]))
        expected = (proprio - normalizer.mean) / torch.sqrt(
            normalizer.var + normalizer.eps
        )
        self.assertTrue(torch.equal(output[:, :PROPRIO_DIM], expected))
        self.assertEqual(tuple(normalizer.mean.shape), (47,))
        self.assertEqual(tuple(normalizer.var.shape), (47,))
        self.assertEqual(tuple(normalizer.count.shape), ())
        self.assertEqual(float(normalizer.count), 3.0)

    def test_freeze_schema_and_tensor_only_state_roundtrip(self) -> None:
        normalizer = DepthNormalizer(eps=0.02, chan_delta="post")
        packed = torch.randn(2, TRANSPORT_DIM)
        normalizer.update(packed)
        count = normalizer.count.clone()
        with normalizer.frozen():
            normalizer.update(torch.randn(4, TRANSPORT_DIM))
        self.assertTrue(torch.equal(normalizer.count, count))
        self.assertEqual(
            normalizer.schema(),
            {
                "version": 1,
                "kind": "proprio_camera_identity",
                "statistic_width": 47,
                "camera_shape": [1, 58, 87],
                "eps": 0.02,
                "chan_delta": "post",
            },
        )
        state = normalizer.state_dict()
        self.assertEqual(set(state), {"mean", "var", "count"})
        self.assertTrue(all(torch.is_tensor(value) for value in state.values()))
        restored = DepthNormalizer(eps=0.02, chan_delta="post")
        restored.load_state_dict(state)
        self.assertTrue(
            all(
                torch.equal(value, restored.state_dict()[key])
                for key, value in state.items()
            )
        )

    def test_rejects_incompatible_observation_or_normalizer_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "camera_shape"):
            DepthNormalizer(camera_shape=(1, 58, 86))
        with self.assertRaisesRegex(ValueError, "shape"):
            DepthNormalizer()(torch.zeros(2, TRANSPORT_DIM - 1))
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            DepthNormalizer().load_state_dict(EmpiricalNormalizer(46).state_dict())
