import json, os, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from scripts import render_go2_depth_smoke_preview as preview


class PreviewEvidenceTests(unittest.TestCase):
    def test_b_d_dispatch_hash_facade_axes_and_sidecar(self):
        schema = {"depth": "schema"}
        bounds = {
            "joints": [f"j{i}" for i in range(12)],
            "b": [0.0] * 12,
            "c": [1.0] * 12,
        }
        config = {
            "task_id": preview.TASK,
            "seed": 0,
            "contract": {"critic_observation_dim": 261},
            "depth_protocol_source": {"checkpoint_sha256": "s" * 64},
            "preview_protocol_digest": "p" * 64,
            "diffusion": {"action_bounds": bounds},
        }
        seen = []

        class Policy:
            def act_groups(self, groups):
                seen.append(groups)
                return torch.zeros(groups["actor"].shape[0], 12)

        with tempfile.TemporaryDirectory() as tmp:
            for arm, algo, sampler in (
                ("b", "go2_depth_ppo", "deterministic_mean"),
                ("d", "go2_depth_trudi", "ode"),
            ):
                path = Path(tmp) / f"{arm}.mp4"
                with (
                    patch(
                        "scaldp.training_eval.depth_adapters.depth_policy_schema",
                        return_value=schema,
                    ),
                    patch(
                        "scaldp.training_eval.policy_adapters.load_go2_depth_policy",
                        return_value=Policy(),
                    ) as loader,
                    patch("scaldp.media.video.record_deployment_clip") as recorder,
                    patch.object(
                        preview,
                        "_decode",
                        return_value={
                            "frames": 300,
                            "width": 960,
                            "height": 540,
                            "encoder_fps": 30.0,
                        },
                    ) as decode,
                ):

                    def record(facade, cfg, device, out, **kwargs):
                        self.assertFalse(hasattr(facade, "train"))
                        self.assertFalse(hasattr(facade, "trainer"))
                        self.assertFalse(hasattr(facade, "teacher"))
                        self.assertIsNot(cfg, config)
                        self.assertEqual(cfg["diffusion"]["deployment_seed"], 0)
                        self.assertEqual(cfg["task_id"], preview.TASK)
                        self.assertEqual(
                            (
                                kwargs["curriculum"],
                                kwargs["difficulty"],
                                kwargs["seconds"],
                                kwargs["fps"],
                            ),
                            (False, 0.8, 10, 30),
                        )
                        self.assertNotIn("source_snapshot", kwargs)
                        self.assertNotIn("wandb_run_id", kwargs)
                        packed = torch.zeros(1, 47 + 58 * 87)
                        packed[:, 47:] = torch.linspace(-0.5, 0.5, 58 * 87)
                        facade.actor.sample(packed, sampler="ode")
                        Path(out).write_bytes(b"encoded")

                    recorder.side_effect = record
                    result = preview.render_preview(
                        arm, "model.pt", "a" * 64, path, config, device="cpu"
                    )
                spec = loader.call_args.args[1]
                self.assertEqual(
                    spec["checkpoint"],
                    {"path": str(Path("model.pt").resolve()), "sha256": "a" * 64},
                )
                self.assertEqual(loader.call_args.kwargs["algorithm"], algo)
                self.assertEqual(
                    (
                        spec["task_id"],
                        spec["depth_schema"],
                        spec["control_frequency_hz"],
                    ),
                    (preview.TASK, schema, 50),
                )
                self.assertEqual(spec["action_bounds"], bounds)
                self.assertEqual(seen[-1]["camera"].shape, (1, 1, 58, 87))
                self.assertTrue(path.is_file())
                decode.assert_called_once()
                self.assertEqual(result["sampler"], sampler)
                self.assertEqual(result["source_snapshot"], None)
                self.assertEqual(result["wandb_mode"], "offline")
                side = json.loads(path.with_suffix(".capture.json").read_text())
                self.assertEqual(
                    (side["iteration"], side["transitions"], side["fps"]),
                    (preview.BUDGET[arm][1], preview.BUDGET[arm][2], 30),
                )
                self.assertEqual(side["checkpoint_sha256"], "a" * 64)
                self.assertFalse(side["perturbed"])
                self.assertEqual(
                    side["wandb_publication"], "not_requested_standalone_preview"
                )
                self.assertEqual(side["protocol_source_sha256"], "s" * 64)
                self.assertEqual(side["protocol_digest"], "p" * 64)
                self.assertEqual(
                    side["camera_input_witness"]["sha256"],
                    __import__(
                        "scaldp.supervision.manifests", fromlist=["sha256"]
                    ).sha256(path.with_name(f"{arm}.camera.png")),
                )

    @unittest.skipUnless(
        os.environ.get("GO2_DEPTH_D_CHECKPOINT"),
        "set to a real guided depth checkpoint for CPU loader coverage",
    )
    def test_real_d_checkpoint_load_uses_evaluator_protocol_bounds_on_cpu(self):
        from scaldp.supervision.manifests import sha256

        checkpoint = Path(os.environ["GO2_DEPTH_D_CHECKPOINT"])
        protocol = Path("/workspace/artifacts/kit-eval-protocol/model_144179200.pt")
        config = preview.resolve_protocol_config(
            Path("/workspace/configs/trudi/candidate_a_go2_depth_smoke.yaml"), protocol
        )
        policy = preview.load_preview_policy(
            "d", checkpoint, sha256(checkpoint), config, device="cpu"
        )
        self.assertEqual(
            policy.metadata["action_bounds"], config["diffusion"]["action_bounds"]
        )
        self.assertEqual(policy.metadata["loader"], "go2_depth_trudi")

    def test_decode_failure_never_publishes_mp4_or_sidecar(self):
        config = {
            "task_id": preview.TASK,
            "contract": {"critic_observation_dim": 261},
            "diffusion": {
                "action_bounds": {
                    "joints": [f"j{i}" for i in range(12)],
                    "b": [0.0] * 12,
                    "c": [1.0] * 12,
                }
            },
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "scaldp.training_eval.depth_adapters.depth_policy_schema",
                return_value={},
            ),
            patch(
                "scaldp.training_eval.policy_adapters.load_go2_depth_policy",
                return_value=SimpleNamespace(act_groups=lambda groups: None),
            ),
            patch(
                "scaldp.media.video.record_deployment_clip",
                side_effect=lambda *a, **k: Path(a[3]).write_bytes(b"partial"),
            ),
            patch.object(
                preview, "_decode", side_effect=ValueError("empty or corrupt")
            ),
        ):
            output = Path(tmp) / "bad.mp4"
            with self.assertRaisesRegex(ValueError, "corrupt"):
                preview.render_preview("b", "m", "hash", output, config)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".capture.json").exists())
            self.assertFalse((Path(tmp) / "bad.partial.mp4").exists())

    def test_stairs_native_cnn_cpu_load_and_recorded_clocks(self):
        from tensordict import TensorDict
        from rsl_rl.models import CNNModel
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )
        from scaldp.config import load_config
        from scaldp.training_eval.depth_adapters import native_depth_checkpoint_stamp

        config = load_config(
            Path(__file__).resolve().parents[2]
            / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
        )
        cfg = unitree_go2_depth_ppo_runner_cfg()
        obs = TensorDict(
            {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
            batch_size=[1],
        )
        model = CNNModel(
            obs,
            {"actor": ["actor", "camera"]},
            "actor",
            12,
            hidden_dims=cfg.actor.hidden_dims,
            activation=cfg.actor.activation,
            obs_normalization=True,
            distribution_cfg=cfg.actor.distribution_cfg,
            cnn_cfg=cfg.actor.cnn_cfg,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model_6.pt"
            torch.save(
                {
                    "iter": 6,
                    "actor_state_dict": model.state_dict(),
                    "infos": {
                        "depth_schema": native_depth_checkpoint_stamp(
                            preview.STAIRS_TASK
                        )
                    },
                },
                checkpoint,
            )
            (root / "ppo_run_identity.json").write_text(
                json.dumps(
                    {
                        "baseline_config": {
                            "env": {"scene": {"num_envs": 8}},
                            "agent": {"num_steps_per_env": 24, "seed": 0},
                        }
                    }
                )
            )
            config["depth_protocol_source"] = {"checkpoint_sha256": "s" * 64}
            config["preview_protocol_digest"] = "p" * 64
            with (
                patch(
                    "scaldp.media.video.record_deployment_clip",
                    side_effect=lambda facade, cfg, dev, out, **kw: (
                        facade.actor.sample(
                            torch.cat(
                                (
                                    torch.zeros(1, 47),
                                    torch.linspace(-0.5, 0.5, 58 * 87).reshape(1, -1),
                                ),
                                1,
                            )
                        ),
                        Path(out).write_bytes(b"clip"),
                    ),
                ),
                patch.object(
                    preview,
                    "_decode",
                    return_value={
                        "frames": 300,
                        "width": 960,
                        "height": 540,
                        "encoder_fps": 30.0,
                    },
                ),
            ):
                result = preview.render_preview(
                    "b",
                    checkpoint,
                    __import__(
                        "scaldp.supervision.manifests", fromlist=["sha256"]
                    ).sha256(checkpoint),
                    root / "stairs.mp4",
                    config,
                    device="cpu",
                )
            self.assertEqual(
                (result["iteration"], result["transitions"], result["seed"]),
                (6, 7 * 8 * 24, 0),
            )
            self.assertEqual(result["schema_version"], "go2-depth-smoke-preview/v2")
            self.assertTrue((root / "stairs.camera.png").is_file())

    def test_rough_protocol_uses_explicit_historical_reader(self):
        from scripts.eval_routed_stratified import DEPTH_PROTOCOL_SOURCE_SHA256

        with (
            patch(
                "scaldp.supervision.manifests.sha256",
                return_value=DEPTH_PROTOCOL_SOURCE_SHA256,
            ),
            patch("torch.load", return_value={"resolved_config": {}}),
            patch(
                "scaldp.config.load_config",
                side_effect=AssertionError("training loader used"),
            ),
            patch(
                "scaldp.training_eval.depth_adapters.load_historical_depth_eval_config",
                return_value={"task_id": preview.TASK},
            ) as reader,
            patch(
                "scripts.eval_routed_stratified.derive_depth_protocol",
                return_value={"depth_protocol_source": {}},
            ),
            patch("scripts.eval_routed_stratified.protocol_digest", return_value="d"),
        ):
            preview.resolve_protocol_config("historical.yaml", "protocol.pt")
        reader.assert_called_once_with("historical.yaml")

    def test_full_decoder_rejects_empty_corrupt_non_rgb_and_wrong_rate(self):
        class Reader:
            def __init__(self, frames, fail=False, fps=30):
                self.frames, self.fail, self.fps = frames, fail, fps

            def get_meta_data(self):
                return {"fps": self.fps}

            def __iter__(self):
                if self.fail:
                    raise RuntimeError("decode failed")
                return iter(self.frames)

            def close(self):
                pass

        cases = (
            (Reader([]), "empty"),
            (Reader([], True), "decode failed"),
            (Reader([np.zeros((4, 4), dtype=np.uint8)]), "RGB"),
            (Reader([np.zeros((4, 4, 3), dtype=np.uint8)], fps=24), "frame rate"),
        )
        for reader, message in cases:
            with (
                self.subTest(message=message),
                patch("imageio.v2.get_reader", return_value=reader),
                self.assertRaisesRegex((ValueError, RuntimeError), message),
            ):
                preview._decode("clip.mp4", 30)


if __name__ == "__main__":
    unittest.main()
