from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from dp_client import DPClient  # noqa: E402
from nav_stage1 import (  # noqa: E402
    ACTION_DIM,
    DEPTH_SHAPE,
    FPS,
    SOURCE_TAGS,
    STATE_DIM,
    WALKER_PATH,
    depth_to_policy_chw,
    depth_to_uint8_hwc,
    deterministic_episode_replication,
    filter_failure_correction_episodes,
    validate_sources,
)


class DatasetContractTest(unittest.TestCase):
    def _source(self, root: Path, tag: str, walker: str = WALKER_PATH) -> Path:
        directory = root / tag
        directory.mkdir()
        terrain = "flat" if tag == "nav_flat" else "obstacles"
        manifest = {
            "expert_tag": tag,
            "task_family": "navigation",
            "terrain": terrain,
            "action_target": "high_level",
            "state_group": "state",
            "fps": FPS,
            "low_level_policy_path": walker,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest))
        for index in range(2):
            np.savez(
                directory / f"ep_{index:06d}.npz",
                depth=np.zeros((4, *DEPTH_SHAPE), np.float32),
                state=np.zeros((4, STATE_DIM), np.float32),
                action=np.ones((4, ACTION_DIM), np.float32),
                fps=np.int64(FPS),
            )
        return directory

    def test_two_sources_and_depth_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [self._source(Path(tmp), tag) for tag in SOURCE_TAGS]
            info = validate_sources(paths)
            self.assertEqual([item["tag"] for item in info], list(SOURCE_TAGS))
            depth = np.linspace(
                -0.5, 0.5, np.prod(DEPTH_SHAPE), dtype=np.float32
            ).reshape(DEPTH_SHAPE)
            assembled = depth_to_uint8_hwc(depth)
            live = depth_to_policy_chw(depth[None], quantize=True)[0].transpose(1, 2, 0)
            np.testing.assert_array_equal(assembled, (live * 255).astype(np.uint8))

    def test_walker_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [
                self._source(Path(tmp), SOURCE_TAGS[0], "wrong/walker"),
                self._source(Path(tmp), SOURCE_TAGS[1]),
            ]
            with self.assertRaisesRegex(ValueError, "walker"):
                validate_sources(paths)

    def test_complete_episode_balancing(self):
        cells = {
            (source, terrain): [
                (Path(f"{source}-{terrain}-{index}"), 60)
                for index in range(1 if source == "correction" else 2)
            ]
            for source in ("offline", "correction")
            for terrain in ("flat", "obstacles")
        }
        selected = deterministic_episode_replication(cells)
        self.assertTrue(all(len(paths) == 2 for paths in selected.values()))

    def test_v2_failure_episode_filter(self):
        episodes = [
            (Path("ep_000000.npz"), 60, "time_out", 10042),
            (Path("ep_000001.npz"), 17, "fell_over", 10043),
            (Path("ep_000002.npz"), 23, "base_contact", 10044),
            (Path("ep_000003.npz"), 60, "time_out", 10045),
        ]
        kept, dropped = filter_failure_correction_episodes(episodes)
        self.assertEqual(
            [path.name for path, _ in kept], ["ep_000000.npz", "ep_000003.npz"]
        )
        self.assertEqual(
            [(item["seed"], item["termination_reason"]) for item in dropped],
            [(10043, "fell_over"), (10044, "base_contact")],
        )
        with self.assertRaisesRegex(ValueError, "dropped every correction episode"):
            filter_failure_correction_episodes([(Path("ep.npz"), 17, "fell_over", 1)])


class _FakePolicyHandler(BaseHTTPRequestHandler):
    previous = np.zeros((1, ACTION_DIM), np.float32)

    def log_message(self, *_args):
        pass

    def _send(self, body: bytes, content_type="application/octet-stream"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send(b"ok", "text/plain")
        else:
            self._send(
                json.dumps(
                    {
                        "protocol_version": 1,
                        "depth_shape": list(DEPTH_SHAPE),
                        "state_dim": STATE_DIM,
                        "action_dim": ACTION_DIM,
                        "max_batch": 1,
                    }
                ).encode(),
                "application/json",
            )

    def do_POST(self):  # noqa: N802
        import struct

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if self.path == "/reset":
            type(self).previous[:] = 0
            self._send(b"ok", "text/plain")
            return
        offset = 0
        batch = struct.unpack_from("<I", body, offset)[0]
        offset += 4
        depth_bytes = struct.unpack_from("<I", body, offset)[0]
        offset += 4 + depth_bytes
        state_bytes = struct.unpack_from("<I", body, offset)[0]
        offset += 4
        state = np.frombuffer(
            body, dtype="<f4", count=state_bytes // 4, offset=offset
        ).reshape(batch, -1)
        action = state[:, :ACTION_DIM] + type(self).previous
        type(self).previous = action.copy()
        payload = action.astype("<f4").tobytes()
        self._send(struct.pack("<I", len(payload)) + payload)


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakePolicyHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_9_to_3_roundtrip_and_reset(self):
        url = f"http://127.0.0.1:{self.server.server_port}"
        client = DPClient(
            url,
            device="cpu",
            depth_key="camera",
            state_key="state",
            expected_state_dim=STATE_DIM,
            expected_action_dim=ACTION_DIM,
        )
        obs = {
            "camera": torch.zeros((1, *DEPTH_SHAPE)),
            "state": torch.arange(STATE_DIM, dtype=torch.float32).view(1, -1),
        }
        client.reset()
        first = client(obs)
        self.assertEqual(tuple(first.shape), (1, ACTION_DIM))
        self.assertFalse(torch.equal(first, client(obs)))
        client.reset()
        torch.testing.assert_close(first, client(obs))

    def test_incompatible_expected_dimensions_rejected(self):
        url = f"http://127.0.0.1:{self.server.server_port}"
        with self.assertRaisesRegex(ValueError, "state_dim"):
            DPClient(url, device="cpu", expected_state_dim=98)


if __name__ == "__main__":
    unittest.main()
