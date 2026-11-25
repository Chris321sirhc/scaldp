from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from assemble_lerobot import _build  # noqa: E402
from nav_stage2 import (  # noqa: E402
    ACTION_DIM,
    DEPTH_IMAGE_KEY,
    DEPTH_SHAPE,
    FPS,
    SOURCE_TAGS,
    STATE_DIM,
    WALKER_PATH,
)
from validate_lerobot import validate_one  # noqa: E402


class Stage2LeRobotSmoke(unittest.TestCase):
    def test_image_backed_98_to_29_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episodes = []
            for index, tag in enumerate(SOURCE_TAGS):
                path = root / f"ep_{index:06d}.npz"
                np.savez(
                    path,
                    depth=np.linspace(
                        -0.5, 0.5, 3 * np.prod(DEPTH_SHAPE), dtype=np.float32
                    ).reshape(3, *DEPTH_SHAPE),
                    state=np.ones((3, STATE_DIM), np.float32),
                    action=np.ones((3, ACTION_DIM), np.float32),
                )
                episodes.append((path, tag))
            dataset_root = root / "dataset"
            frames, count = _build(
                "scaldp/test_nav_stage2",
                dataset_root,
                episodes,
                FPS,
                flatten_depth=False,
                depth_as_image=True,
            )
            (dataset_root / "provenance.json").write_text(
                json.dumps(
                    {
                        "selected_tags": list(SOURCE_TAGS),
                        "state_dim": STATE_DIM,
                        "action_dim": ACTION_DIM,
                        "fps": FPS,
                        "walker_path": WALKER_PATH,
                        "num_frames": frames,
                        "num_episodes": count,
                        "sources": [{"tag": tag} for tag in SOURCE_TAGS],
                    }
                )
            )
            self.assertTrue(
                validate_one(
                    "test_nav_stage2",
                    dataset_root,
                    root / "render",
                    1,
                    expected_state_dim=STATE_DIM,
                    expected_action_dim=ACTION_DIM,
                    expected_fps=FPS,
                    provenance_profile="nav_stage2",
                    expected_walker=WALKER_PATH,
                )
            )
            self.assertEqual(DEPTH_IMAGE_KEY, "observation.images.depth")


if __name__ == "__main__":
    unittest.main()
