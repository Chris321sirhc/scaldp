"""PF4b: the Go2 stairs depth window student configs (ruling PF4 items 5 and 7a).

The two window configs must be kd001 plus an ``observations`` block and nothing
else: they load through :func:`trudi.config.load_config`, resolve to the
intended compiled windows (n=20 span=96 at stride 5; n=100 span=100 at
stride 1), build the window actor with the tconv temporal head, and keep
passing the same declared eval preflight kd001 passes.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from scaldp.config import load_config

ROOT = Path(__file__).resolve().parents[2]
KD = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
WINDOW = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_window_kd001.yaml"
WINDOW_N100 = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_window_n100_kd001.yaml"


class WindowConfigResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kd = load_config(KD)
        cls.window = load_config(WINDOW)
        cls.n100 = load_config(WINDOW_N100)

    def test_window_configs_differ_from_kd001_only_by_the_observations_block(
        self,
    ) -> None:
        self.assertNotIn("observations", self.kd)
        for path, config in ((WINDOW, self.window), (WINDOW_N100, self.n100)):
            with self.subTest(path=path.name):
                self.assertIn("observations", config)
                self.assertEqual(set(config), set(self.kd) | {"observations"})
                self.assertEqual(
                    {
                        key: value
                        for key, value in config.items()
                        if key != "observations"
                    },
                    {
                        key: value
                        for key, value in self.kd.items()
                        if key != "observations"
                    },
                )

    def test_window_resolves_to_n20_span96_and_n100_span100(self) -> None:
        from scaldp.observations.specs import parse_observation_block
        from scaldp.observations.window_buffer import resolve_window_layout

        for path, config, n_frames, span, stride in (
            (WINDOW, self.window, 20, 96, 5),
            (WINDOW_N100, self.n100, 100, 100, 1),
        ):
            with self.subTest(path=path.name):
                spec = parse_observation_block(config, control_hz=50)
                canonical = spec.canonical()
                for stream in ("proprio", "depth"):
                    history = canonical["streams"][stream]["history"]
                    self.assertEqual(
                        (
                            history["window_steps"],
                            history["stride"],
                            history["n_frames"],
                            history["span_steps"],
                        ),
                        (100, stride, n_frames, span),
                    )
                self.assertEqual(
                    canonical["student_encoder"],
                    {"history_storage": "embeddings", "temporal": "tconv"},
                )
                self.assertEqual(
                    canonical["history_semantics"],
                    {
                        "order": "oldest_first",
                        "reset": "repeat_first",
                        "side": "trainer",
                    },
                )
                layout, compiled_n, compiled_stride = resolve_window_layout(spec)
                self.assertEqual((compiled_n, compiled_stride), (n_frames, stride))
                self.assertEqual(
                    (
                        layout.n_frames,
                        layout.stride,
                        layout.history_storage,
                        layout.temporal,
                    ),
                    (n_frames, stride, "embeddings", "tconv"),
                )

    def test_window_configs_build_the_window_actor(self) -> None:
        import copy

        from scaldp.trainers.base import create_base_trainer
        from scaldp.observations.temporal import WindowLayout

        for config, n_frames, stride in ((self.window, 20, 5), (self.n100, 100, 1)):
            with self.subTest(n_frames=n_frames):
                build = copy.deepcopy(config)
                # The launch resolves guided_distillation.smoothing_std's
                # teacher_std_centre rule from the staged teacher checkpoint
                # (resolve_guided_config, trudi/guided_kd.py:107) before any
                # trainer builds; materialize that one rule here so the actor
                # builds without the checkpoint, at the float
                # tests/trudi/test_go2_depth_guided.py builds with.
                build["guided_distillation"]["smoothing_std"] = 0.1
                trainer = create_base_trainer(build, 2, "cpu")
                expected = WindowLayout(
                    n_frames=n_frames,
                    stride=stride,
                    history_storage="embeddings",
                    temporal="tconv",
                )
                self.assertEqual(trainer.window_layout, expected)
                score = trainer.actor.forward_score
                self.assertEqual(score.window, expected)
                self.assertEqual(score.temporal_head.kind, "tconv")
                self.assertEqual(score.temporal_head.output_width, 175)
                self.assertEqual(
                    type(trainer.storage).__name__, "WindowDepthGuidedRolloutStorage"
                )

    def test_window_configs_pass_the_declared_eval_preflight(self) -> None:
        from scaldp.eval.preflight import prepare_trudi

        spec = importlib.util.spec_from_file_location(
            "pf4b_base_train", ROOT / "src/scaldp/runs/launch_base.py"
        )
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        for path in (WINDOW, WINDOW_N100):
            with self.subTest(path=path.name):
                config = base.load_profile_config(path, "canonical_reverse_base")
                self.assertEqual(
                    config["eval_preflight"],
                    "configs/trudi/managed_go2_depth_trudi_intent.yaml",
                )
                self.assertEqual(prepare_trudi(config)["mode"], "managed")


if __name__ == "__main__":
    unittest.main()
