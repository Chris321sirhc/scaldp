"""Resume seam for Base TruDi: what a resumed trainer must reproduce.

The claim under test is the seam, not bit-for-bit episode replay. Same-seed episodes
are not reproducible across processes once a simulator is involved, so the strongest
assertion available at the trainer level is: an uninterrupted run's (K+1)-th update
and a run that saved at K, restored everything, and took its (K+1)-th update on the
same transition stream must agree exactly.

Everything the checkpoint carries has to come back from the file. The restored
trainer is therefore constructed from a DIFFERENT seed than the saved one: any
quantity that matches afterwards can only have come from the payload, which is what
makes the test fail loudly if a restore is ever dropped.
"""

from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.trainers.base.reverse import (
    ReverseBaseTrainer as CTrudiTrainer,
)
from scaldp.checkpoints.io import (
    load_checkpoint,
    save_checkpoint,
)
from scaldp.config import load_config

ROOT = Path(__file__).resolve().parents[2]

K = 3  # updates before the checkpoint
N = 2  # updates after the resume, compared against the uninterrupted run
ROLLOUT_STEPS = 4


def _config() -> dict:
    config = load_config(ROOT / "configs/trudi/stairs.yaml")
    config["network"].update(
        actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4
    )
    config["training"].update(rollout_steps=ROLLOUT_STEPS, epochs=1, minibatches=1)
    return config


def _stream(iterations: int, seed: int = 777):
    """Raw observations and rewards for every step, independent of trainer RNG.

    Drawn from a dedicated generator so the inputs are identical for the
    uninterrupted and the resumed sequence by construction; any output difference
    then comes from trainer state, not from the input stream.
    """
    generator = torch.Generator().manual_seed(seed)
    # One extra observation per iteration: the next-observation column of the
    # last rollout step. Actor and critic observation groups have different
    # widths on the G1 contract (285 vs 300).
    actor_obs = torch.randn(iterations, ROLLOUT_STEPS + 1, 285, generator=generator)
    critic_obs = torch.randn(iterations, ROLLOUT_STEPS + 1, 300, generator=generator)
    rewards = torch.randn(iterations, ROLLOUT_STEPS, generator=generator)
    return actor_obs, critic_obs, rewards


def _run(trainer, stream, first: int, count: int) -> list[dict]:
    """Collect-and-update `count` iterations starting at stream index `first`."""
    actor_stream, critic_stream, rewards = stream
    history = []
    for iteration in range(first, first + count):
        raw_actor = actor_stream[iteration, :-1, :]
        raw_critic = critic_stream[iteration, :-1, :]
        next_raw_actor = actor_stream[iteration, 1:, :]
        next_raw_critic = critic_stream[iteration, 1:, :]
        drawn_actions = []
        for step in range(ROLLOUT_STEPS):
            actor_obs, critic_obs = trainer.normalize_collection(
                raw_actor[step : step + 1], raw_critic[step : step + 1]
            )
            next_actor_obs, next_critic_obs = trainer.normalize_collection(
                next_raw_actor[step : step + 1], next_raw_critic[step : step + 1]
            )
            action, value = trainer.action_and_value(
                actor_obs, critic_obs, sampler="sde"
            )
            drawn_actions.append(action.detach().clone())
            trainer.add_transition(
                actor_obs,
                critic_obs,
                next_actor_obs,
                next_critic_obs,
                action,
                rewards[iteration, step],
                terminated=torch.tensor([False]),
                truncated=torch.tensor([False]),
                value=value,
                bootstrap_value=torch.zeros_like(value),
                episode_length=torch.zeros(1, dtype=torch.long),
            )
        metrics = trainer.update()
        history.append({"metrics": metrics, "actions": torch.stack(drawn_actions)})
    return history


def _snapshot(trainer) -> dict:
    """Deep copies of every restorable quantity, taken at the checkpoint point."""
    return {
        "global_transitions": trainer.global_transitions,
        "iteration": trainer.iteration,
        "support_restarts": trainer.support_restarts,
        "weights": {
            name: {key: value.clone() for key, value in module.state_dict().items()}
            for name, module in (
                ("actor", trainer.actor),
                ("reference_actor", trainer.reference_actor),
                ("critic", trainer.critic),
            )
        },
        "normalizers": {
            name: {key: value.clone() for key, value in module.state_dict().items()}
            for name, module in (
                ("actor", trainer.actor_normalizer),
                ("critic", trainer.critic_normalizer),
            )
        },
        "duals": {
            "log_temperature": trainer.actor.log_temperature.detach().clone(),
            "log_lagrangian": trainer.actor.log_lagrangian.detach().clone(),
        },
        "optimizers": {
            name: copy.deepcopy(getattr(trainer, name).state_dict())
            for name in ("actor_optimizer", "critic_optimizer")
        },
        "torch_rng": torch.get_rng_state().clone(),
        "generators": [
            generator.get_state().clone()
            for generator in trainer.per_environment_generators
        ],
        "storage_cursor": trainer.storage.cursor,
    }


def _assert_snapshot(self, trainer, snapshot: dict, origin: str) -> None:
    """Assert the trainer equals the snapshot; every match must come from the file."""
    self.assertEqual(trainer.global_transitions, snapshot["global_transitions"], origin)
    self.assertEqual(trainer.iteration, snapshot["iteration"], origin)
    self.assertEqual(trainer.support_restarts, snapshot["support_restarts"], origin)

    for name, original in snapshot["weights"].items():
        module = {
            "actor": trainer.actor,
            "reference_actor": trainer.reference_actor,
            "critic": trainer.critic,
        }[name]
        restored = module.state_dict()
        self.assertEqual(sorted(restored), sorted(original), f"{origin} {name}")
        for key, value in original.items():
            self.assertTrue(torch.equal(restored[key], value), f"{origin} {name}.{key}")

    for name, original in snapshot["normalizers"].items():
        module = {
            "actor": trainer.actor_normalizer,
            "critic": trainer.critic_normalizer,
        }[name]
        for key, value in original.items():
            self.assertTrue(
                torch.equal(module.state_dict()[key], value.cpu()),
                f"{origin} {name}.{key}",
            )

    self.assertTrue(
        torch.equal(
            trainer.actor.log_temperature, snapshot["duals"]["log_temperature"]
        ),
        f"{origin} log_temperature",
    )
    self.assertTrue(
        torch.equal(trainer.actor.log_lagrangian, snapshot["duals"]["log_lagrangian"]),
        f"{origin} log_lagrangian",
    )

    for name, original in snapshot["optimizers"].items():
        restored = getattr(trainer, name).state_dict()
        self.assertEqual(
            sorted(original["state"].keys()),
            sorted(restored["state"].keys()),
            f"{origin} {name}",
        )
        for index, states in original["state"].items():
            for key, value in states.items():
                self.assertTrue(
                    torch.equal(restored["state"][index][key], value),
                    f"{origin} {name}.state[{index}].{key}",
                )

    self.assertTrue(
        torch.equal(torch.get_rng_state(), snapshot["torch_rng"]), f"{origin} torch rng"
    )
    for index, (generator, state) in enumerate(
        zip(trainer.per_environment_generators, snapshot["generators"])
    ):
        self.assertTrue(
            torch.equal(generator.get_state(), state), f"{origin} generator {index}"
        )

    self.assertEqual(
        trainer.storage.cursor, snapshot["storage_cursor"], f"{origin} storage cursor"
    )


class ResumeSeamTests(unittest.TestCase):
    def test_resume_reproduces_the_seam(self) -> None:
        config = _config()
        stream = _stream(K + N)

        # Uninterrupted run: K updates, checkpoint, then N more from the same objects.
        torch.manual_seed(1234)
        trainer_a = CTrudiTrainer(copy.deepcopy(config), 1, "cpu")
        _run(trainer_a, stream, 0, K)
        trainer_a.support_restarts = 1  # exercise the restart counter's restore too
        snapshot = _snapshot(trainer_a)

        # Construct both checkpoint formats at the same seam. New payloads keep
        # only the cursor; pre-slim checkpoints carried every empty storage row.
        slim_payload = copy.deepcopy(
            trainer_a.checkpoint_payload({"note": "seam test"})
        )
        legacy_payload = copy.deepcopy(slim_payload)
        legacy_payload["storage"] = copy.deepcopy(trainer_a.storage.state_dict())
        self.assertEqual(slim_payload["storage"], {"cursor": 0})
        self.assertEqual(legacy_payload["storage"]["cursor"], 0)
        legacy_rows = {
            key: value
            for key, value in legacy_payload["storage"].items()
            if isinstance(value, torch.Tensor)
        }
        self.assertTrue(
            legacy_rows, "old full-storage payload must include tensor rows"
        )

        # A continues uninterrupted. Each resumed trainer starts from a different
        # seed, and each load restores the checkpoint RNG before its next update.
        history_a = _run(trainer_a, stream, K, 1)
        snapshot_a_after_next = _snapshot(trainer_a)
        history_a.extend(_run(trainer_a, stream, K + 1, N - 1))
        snapshot_a_after_all = _snapshot(trainer_a)
        resumed = []
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_files = (
                ("slim", 9999, Path(directory) / "slim.pt"),
                ("legacy full", 4321, Path(directory) / "legacy-full.pt"),
            )
            save_checkpoint(checkpoint_files[0][2], slim_payload)
            save_checkpoint(checkpoint_files[1][2], legacy_payload)
            for label, seed, checkpoint_path in checkpoint_files:
                torch.manual_seed(seed)
                trainer = CTrudiTrainer(copy.deepcopy(config), 1, "cpu")
                payload = load_checkpoint(checkpoint_path)
                trainer.load_checkpoint_payload(payload)
                _assert_snapshot(self, trainer, snapshot, f"{label} after load")
                history = _run(trainer, stream, K, 1)
                _assert_snapshot(
                    self, trainer, snapshot_a_after_next, f"{label} after next update"
                )
                history.extend(_run(trainer, stream, K + 1, N - 1))
                resumed.append((label, trainer, history))

        def assert_history_equal(
            expected: list[dict], actual: list[dict], origin: str
        ) -> None:
            for offset, (step_expected, step_actual) in enumerate(
                zip(expected, actual)
            ):
                tag = f"{origin} update {K + offset + 1}"
                self.assertTrue(
                    torch.equal(step_expected["actions"], step_actual["actions"]),
                    f"{tag} actions",
                )
                for key, value in step_expected["metrics"].items():
                    actual_value = step_actual["metrics"][key]
                    if isinstance(value, float):
                        # Two NaNs from the same empty mask side are the same
                        # reproduction; NaN means missing coverage, not zero.
                        if math.isnan(value):
                            self.assertTrue(math.isnan(actual_value), f"{tag}.{key}")
                        else:
                            self.assertEqual(actual_value, value, f"{tag}.{key}")
                    else:
                        self.assertEqual(actual_value, value, f"{tag}.{key}")

        for label, trainer, history in resumed:
            assert_history_equal(history_a, history, label)
            # Compare the complete restorable trainer snapshot, including actor
            # parameters and both optimizer states, after the next update(s).
            _assert_snapshot(
                self, trainer, snapshot_a_after_all, f"{label} after all updates"
            )

        # The requested direct compatibility assertion: slim and old full rows,
        # loaded by separate trainers, produce the same next update and state.
        assert_history_equal(
            resumed[0][2][:1], resumed[1][2][:1], "slim vs legacy full"
        )


if __name__ == "__main__":
    unittest.main()
