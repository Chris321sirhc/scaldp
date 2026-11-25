"""PF4a item 3: schema-3 history-stamped checkpoints load through the eval
paths, and the per-env window carry repeats the first post-reset frame on
reset (repeat_first).

The drive is the eval loop's shape: one observation batch per env-step through
``act(groups)`` / ``WindowEvalPredictor(groups)``, with a reset in the middle.
Every captured window is compared against a brute-force assembly over the
normalised rows (frozen normalizer, PF1 ``window_indices`` clamp rule).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM, TRANSPORT_DIM
from scaldp.observations.inputs import window_indices
from scaldp.inference.window import WindowEvalPredictor, window_layout_from_stamp

N_ENVS = 3
N_FRAMES = 7  # window_seconds 0.14 at 50 Hz


def proprio_row(step: int, env: int) -> torch.Tensor:
    return torch.full((PROPRIO_DIM,), float(step)) + float(env) * 100


def camera_row(step: int, env: int) -> torch.Tensor:
    # _groups enforces the sensor range [-0.5, 0.5].
    return torch.full(CAMERA_SHAPE, (step * 0.01 + env * 0.002) - 0.3)


def groups_at(step: int) -> dict[str, torch.Tensor]:
    return {
        "actor": torch.stack([proprio_row(step, e) for e in range(N_ENVS)]),
        "camera": torch.stack([camera_row(step, e) for e in range(N_ENVS)]),
    }


def window_config(temporal: str = "mean", storage: str = "embeddings") -> dict:
    from tests.trudi.test_go2_depth_checkpoint import depth_config

    config = depth_config(0.0)
    config["observations"] = {
        "streams": {
            "proprio": {
                "group": "actor",
                "history": {"window_seconds": 0.14, "stride": 1, "enabled": True},
            },
            "depth": {
                "group": "camera",
                "history": {"window_seconds": 0.14, "stride": 1, "enabled": True},
            },
            "privileged": {"group": "critic"},
        },
        "history_semantics": {
            "order": "oldest_first",
            "reset": "repeat_first",
            "side": "trainer",
        },
        "inputs": {"actor": ["proprio", "depth"], "teacher_actor": ["privileged"]},
        "student_encoder": {"temporal": temporal, "history_storage": storage},
    }
    return config


def save_checkpoint(config) -> tuple[Path, str, dict]:
    """Build a window trainer, seed its normalizer and save the payload."""
    from scaldp.trainers.base import create_base_trainer
    from scaldp.training_eval.policy_adapters import sha256

    torch.manual_seed(7)
    trainer = create_base_trainer(config, N_ENVS, "cpu")
    for step in range(3):
        trainer.normalize_collection(
            torch.stack(
                [
                    torch.cat((proprio_row(step, e), camera_row(step, e).flatten()))
                    for e in range(N_ENVS)
                ]
            ),
            torch.zeros(N_ENVS, 1222),
        )
    payload = trainer.checkpoint_payload()
    directory = tempfile.mkdtemp()
    path = Path(directory) / "window.pt"
    torch.save(payload, path)
    return path, sha256(path), payload


def reference_windows(
    normalizer,
    model,
    rows: dict,
    step: int,
    ep_starts: list[int],
    num_envs: int = N_ENVS,
    n_frames: int = N_FRAMES,
    stride: int = 1,
) -> torch.Tensor:
    """Brute-force windows for every env at ``step`` under the PF1 clamp rule."""
    norm = {
        g: normalizer(
            torch.cat((rows[g]["actor"], rows[g]["camera"].flatten(1)), dim=1)
        )
        for g in rows
    }
    emb = {
        g: model.forward_score.depth_encoder.cnn(
            norm[g][:, PROPRIO_DIM:].reshape(num_envs, *CAMERA_SHAPE)
        )
        for g in rows
    }
    outs = []
    for env in range(num_envs):
        indices = window_indices(step, ep_starts[env], stride, n_frames)
        past = [
            torch.cat((norm[g][env, :PROPRIO_DIM], emb[g][env])) for g in indices[:-1]
        ]
        outs.append(torch.cat(past + [norm[step][env]]))
    return torch.stack(outs)


class WindowStampTests(unittest.TestCase):
    def test_stamp_rebuild_and_refusal(self) -> None:
        layout = window_layout_from_stamp(
            {
                "history_steps": 20,
                "history_stride": 5,
                "history_storage": "embeddings",
                "temporal": "tconv",
            }
        )
        self.assertEqual((layout.n_frames, layout.stride), (20, 5))
        self.assertEqual(
            layout.actor_input_width, 19 * (PROPRIO_DIM + 64) + TRANSPORT_DIM
        )
        for bad in (
            None,
            {},
            {"history_steps": 20},
            {
                "history_steps": 20,
                "history_stride": 5,
                "history_storage": "embeddings",
                "temporal": "tconv",
                "extra": 1,
            },
        ):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "history stamp"):
                    window_layout_from_stamp(bad)


class LoadDepthModelWindowTests(unittest.TestCase):
    """load_depth_model: the loader the eval arms use."""

    def _load(self):
        from scaldp.training_eval.depth_adapters import (
            depth_policy_schema,
            load_depth_model,
        )

        config = window_config()
        path, digest, payload = save_checkpoint(config)
        act, digest_out, metadata, model = load_depth_model(
            path,
            digest,
            depth_policy_schema(config),
            "go2_depth_trudi",
            "cpu",
            return_model=True,
        )
        self.assertEqual(digest_out, digest)
        self.assertIsNotNone(model.window)
        self.assertTrue(callable(getattr(act, "reset", None)))
        return act, model, payload, config

    def test_window_checkpoint_loads_and_repeats_first_on_reset(self) -> None:
        act, model, payload, config = self._load()
        from scaldp.observations.normalizer import DepthNormalizer

        normalizer = DepthNormalizer(
            chan_delta=config["training"].get("normalizer_chan_delta", "pre")
        )
        normalizer.load_state_dict(payload["actor_normalizer"], strict=True)
        # Capture the windows the actor consumes instead of sampling.
        captured: list[torch.Tensor] = []
        real_sample = model.sample

        def capture(obs, sampler=None, generator=None):
            captured.append(obs.detach().clone())
            return torch.zeros(obs.shape[0], 12)

        model.sample = capture
        rows = {step: groups_at(step) for step in range(8)}
        ep_starts = [0, 0, 0]
        for step in range(8):
            act(rows[step])
            self.assertTrue(
                torch.allclose(
                    captured[step],
                    reference_windows(normalizer, model, rows, step, ep_starts),
                )
            )
            if step == 2:
                act.reset()  # every env starts a fresh episode at step 3
                ep_starts = [3, 3, 3]
            if step == 5:
                act.reset([1])  # only env 1 resets at step 6
                ep_starts[1] = 6
        self.assertEqual(len(captured), 8)
        # The carry is per-env: after the env-1 reset only that env's window
        # repeats its first frame.
        model.sample = real_sample
        actions = act(rows[8 - 1])
        self.assertEqual(tuple(actions.shape), (N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())

    def test_frame_storage_window_loads_too(self) -> None:
        from scaldp.training_eval.depth_adapters import (
            depth_policy_schema,
            load_depth_model,
        )

        config = window_config(temporal="mean", storage="frames")
        path, digest, payload = save_checkpoint(config)
        act, _, _, model = load_depth_model(
            path,
            digest,
            depth_policy_schema(config),
            "go2_depth_trudi",
            "cpu",
            return_model=True,
        )
        self.assertEqual(model.window.history_storage, "frames")
        self.assertEqual(model.window.actor_input_width, N_FRAMES * TRANSPORT_DIM)
        actions = act(groups_at(0))
        self.assertEqual(tuple(actions.shape), (N_ENVS, 12))


class BaseModelWindowTests(unittest.TestCase):
    """The evaluator's base_model path (src/scaldp/eval/adapters/flat.py)."""

    def test_base_model_builds_the_window_actor_and_the_carry_resets(self) -> None:
        from scaldp.eval.adapters.flat import base_model
        from scaldp.observations.normalizer import DepthNormalizer

        config = window_config()
        _, _, payload = save_checkpoint(config)
        model, normalizer, profile, graph = base_model(payload, "cpu")
        self.assertIsNotNone(model.window)
        self.assertEqual(model.window.n_frames, N_FRAMES)
        self.assertEqual(profile.name, "canonical_reverse_base")
        # Mirror eval/adapters/depth.py:predict -- reset at a batch boundary.
        predictor = WindowEvalPredictor(model, normalizer, model.window, sampler="ode")
        captured: list[torch.Tensor] = []
        model.sample = lambda obs, sampler=None, generator=None: (
            captured.append(obs.detach().clone()) or torch.zeros(obs.shape[0], 12)
        )
        rows = {step: groups_at(step) for step in range(6)}
        ep_starts = [0, 0, 0]
        actor_seed = 11
        for step in range(6):
            if step == 3:
                actor_seed = 12  # a new eval batch: every env restarts
                predictor.reset()
                ep_starts = [3, 3, 3]
            predictor(rows[step], generator=torch.Generator().manual_seed(actor_seed))
            self.assertTrue(
                torch.allclose(
                    captured[step],
                    reference_windows(normalizer, model, rows, step, ep_starts),
                )
            )
        self.assertEqual(len(captured), 6)

    def test_base_model_without_history_stays_flat(self) -> None:
        from scaldp.eval.adapters.flat import base_model
        from tests.trudi.test_go2_depth_checkpoint import depth_config
        from scaldp.trainers.base import create_base_trainer

        torch.manual_seed(3)
        trainer = create_base_trainer(depth_config(0.0), N_ENVS, "cpu")
        payload = trainer.checkpoint_payload()
        model, _, _, _ = base_model(payload, "cpu")
        self.assertIsNone(model.window)


class BatchSizeChangeTests(unittest.TestCase):
    """PF4-fix A B1: the carry survives a batch-size change.

    ``plan_batches`` (src/scaldp/eval/interfaces.py:218) makes the last batch shorter, so
    the predictor must drop and rebuild the carry rather than raise or leak the
    previous batch's history into the new one.
    """

    def test_smaller_second_batch_rebuilds_the_carry(self) -> None:
        from scaldp.eval.adapters.flat import base_model

        config = window_config()
        _, _, payload = save_checkpoint(config)
        model, normalizer, _, _ = base_model(payload, "cpu")
        captured: list[torch.Tensor] = []
        model.sample = lambda obs, sampler=None, generator=None: (
            captured.append(obs.detach().clone()) or torch.zeros(obs.shape[0], 12)
        )
        predictor = WindowEvalPredictor(model, normalizer, model.window, sampler="ode")

        def rows_for(count: int, tag: float, steps: int = 2) -> dict:
            return {
                s: {
                    "actor": torch.stack(
                        [proprio_row(s, e) + tag for e in range(count)]
                    ),
                    "camera": torch.stack(
                        [camera_row(s, e) + tag for e in range(count)]
                    ),
                }
                for s in range(steps)
            }

        first = rows_for(3, 0.0)
        for step in range(2):
            predictor(first[step], generator=torch.Generator().manual_seed(1))
            self.assertTrue(
                torch.allclose(
                    captured[step],
                    reference_windows(normalizer, model, first, step, [0, 0, 0]),
                )
            )
        self.assertEqual(predictor.carry.num_envs, 3)
        # The shorter second batch: 2 envs. Fresh carry, repeat_first fill.
        second = rows_for(2, 1000.0)
        for step in range(2):
            predictor(second[step], generator=torch.Generator().manual_seed(2))
            self.assertTrue(
                torch.allclose(
                    captured[2 + step],
                    reference_windows(
                        normalizer, model, second, step, [0, 0], num_envs=2
                    ),
                ),
                f"batch-2 window at step {step} is not the fresh-batch window",
            )
        self.assertEqual(predictor.carry.num_envs, 2)
        self.assertEqual(len(captured), 4)


class InRunEvaluationTests(unittest.TestCase):
    """PF4-fix A B3: ``_evaluate_single`` drives a window actor through the
    per-env carry and resets it on episode boundaries."""

    def test_window_trainer_runs_in_run_eval_on_stub_env(self) -> None:
        from unittest import mock

        from tests.trudi.test_privfb_combinations import StubEnv, wire_stub

        class EvalStubEnv(StubEnv):
            def close(self) -> None:  # _evaluate_single always closes the env
                pass

        config = window_config()
        config["evaluation"]["max_episode_steps"] = 6  # keep the stub run short
        # No teacher gate for this stub: the eval-time teacher distance wants a
        # staged checkpoint, and B3 is about the window path, not the gate.
        config["guided_distillation"]["evaluation"]["teacher_action_distance"] = False
        trainer, runner, _ = wire_stub(config)
        runner._twist_metrics = False  # the stub publishes no E3 snapshots
        runner.logger = SimpleNamespace(run_id=None)  # report tail reads it
        captured: list[torch.Tensor] = []
        trainer.actor.sample = lambda obs, sampler=None, generator=None: (
            captured.append(obs.detach().clone()) or torch.zeros(obs.shape[0], 12)
        )
        with mock.patch(
            "scaldp.envs.mjlab.build_mjlab_env", lambda *args, **kwargs: EvalStubEnv()
        ):
            report = runner._evaluate_single(2, play_env=False)
        self.assertEqual(report["episodes"], 2)
        self.assertEqual(len(captured), 6)
        # The stub ends env 0's episode at its step 2 (iteration 2), so from
        # sample 2 on that env's window repeats its first post-reset row;
        # env 1 ends only at the metric cap, which is not an env reset.
        rows = {
            step: {
                "actor": torch.stack([proprio_row(step, e) for e in range(2)]),
                "camera": torch.stack([camera_row(step, e) for e in range(2)]),
            }
            for step in range(6)
        }
        normalizer = trainer.actor_normalizer
        for step in range(6):
            ep_starts = [2 if step >= 2 else 0, 0]
            self.assertTrue(
                torch.allclose(
                    captured[step],
                    reference_windows(
                        normalizer, trainer.actor, rows, step, ep_starts, num_envs=2
                    ),
                ),
                f"in-run eval window at sample {step} does not match the carry rule",
            )


if __name__ == "__main__":
    unittest.main()
