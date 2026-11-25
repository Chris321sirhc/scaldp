"""Action-matching convenience alias identity and isolated actor loading."""

import importlib
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
OLD = "scaldp.checkpoints.action_matching"
OWNER = "scaldp.runs.action_matching_checkpoint"
FUNCTIONS = (
    "action_matching_metadata",
    "load_action_matching_checkpoint",
    "action_matching_clip_snapshot",
    "load_action_matching_clip_snapshot",
)


class ConvenienceOwnerTests(unittest.TestCase):
    def test_fresh_import_orders_share_module_and_actual_globals(self):
        for first, second in ((OLD, OWNER), (OWNER, OLD)):
            with self.subTest(first=first):
                code = f"""
import importlib
first = importlib.import_module({first!r})
second = importlib.import_module({second!r})
assert first is second
assert first.load_action_matching_checkpoint.__globals__ is vars(second)
from unittest.mock import patch
with patch({OLD!r} + '.load_checkpoint', return_value={{}}) as load:
    try:
        second.load_action_matching_checkpoint('unused', 'cpu')
    except ValueError as error:
        assert str(error) == 'checkpoint is not a marked reward-shaped action-matching student'
    else:
        raise AssertionError('missing marker accepted')
    load.assert_called_once_with('unused', map_location='cpu')
"""
                result = subprocess.run(
                    [sys.executable, "-B", "-c", code],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_exports_pickle_and_codec_identity(self):
        old, owner = map(importlib.import_module, (OLD, OWNER))
        from scaldp.checkpoints import action_matching_codec as codec

        self.assertIs(old, owner)
        self.assertEqual(
            owner.__all__, [*FUNCTIONS, "checkpoint_payload", "load_checkpoint_payload"]
        )
        for name in FUNCTIONS:
            function = getattr(owner, name)
            self.assertEqual(function.__module__, OLD)
            self.assertIs(pickle.loads(pickle.dumps(function)), function)
        for name in codec.__all__:
            self.assertIs(getattr(owner, name), getattr(codec, name))

    def test_snapshot_copies_actor_state_and_preserves_field_order(self):
        old = importlib.import_module(OLD)
        actor = torch.nn.Linear(2, 1)
        normalizer = torch.nn.Linear(2, 2)
        trainer = SimpleNamespace(
            base=SimpleNamespace(actor=actor, actor_normalizer=normalizer)
        )
        config, metadata = {"nested": {"x": 1}}, {"nested": {"x": 2}}
        with patch(OLD + ".validate_shaping_contract") as validate:
            payload = old.action_matching_clip_snapshot(trainer, config, metadata, 9)
        self.assertEqual(
            list(payload),
            [
                "format",
                "training_mode",
                "objective",
                "global_transitions",
                "resolved_config",
                "metadata",
                "actor",
                "actor_normalizer",
            ],
        )
        self.assertEqual(payload["format"], "trudi-action-matching-clip-snapshot/v1")
        validate.assert_called_once_with(
            payload["metadata"], payload["resolved_config"]
        )
        payload["resolved_config"]["nested"]["x"] = 3
        payload["metadata"]["nested"]["x"] = 4
        self.assertEqual(config["nested"]["x"], 1)
        self.assertEqual(metadata["nested"]["x"], 2)
        for key, tensor in actor.state_dict().items():
            self.assertTrue(torch.equal(payload["actor"][key], tensor))
            self.assertNotEqual(payload["actor"][key].data_ptr(), tensor.data_ptr())

    def test_both_loaders_use_old_patch_globals_and_lazy_trainer(self):
        owner = importlib.import_module(OWNER)
        from scaldp.config_action_matching import (
            ACTION_MATCHING_MODE,
            ACTION_MATCHING_OBJECTIVE,
        )

        payload = dict(
            training_mode=ACTION_MATCHING_MODE,
            objective=ACTION_MATCHING_OBJECTIVE,
            resolved_config={},
            metadata={},
            global_transitions=1,
            format="trudi-action-matching-clip-snapshot/v1",
            actor={},
            actor_normalizer={},
        )
        with (
            patch(OLD + ".load_checkpoint", return_value=payload),
            patch(OLD + ".validate_shaping_contract") as validate,
            patch(
                "scaldp.trainers.action_matching.ActionMatchingTrainer"
            ) as constructor,
        ):
            trainer, actual = owner.load_action_matching_checkpoint(
                "x", "cpu", num_envs=2
            )
            self.assertIs(actual, payload)
            constructor.assert_called_once_with({}, 2, "cpu")
            trainer.load_checkpoint_payload.assert_called_once_with(
                payload, restore_rng=False, load_training_state=False
            )
            constructor.reset_mock()
            owner.load_action_matching_clip_snapshot("x", "cpu")
            constructor.assert_called_once_with({}, num_envs=1, device="cpu")
            trainer.base.actor.load_state_dict.assert_called_once_with({}, strict=True)
            trainer.base.actor_normalizer.load_state_dict.assert_called_once_with(
                {}, strict=True
            )
            self.assertEqual(validate.call_count, 2)

    def test_fresh_actor_load_never_imports_convenience_or_trainers(self):
        from tests.trudi.test_action_matching import ActionMatchingTrainerTests
        from scaldp.trainers.action_matching import ActionMatchingTrainer
        from scaldp.config_action_matching import (
            shaping_contract,
            shaping_contract_digest,
        )
        from scaldp.actions.projection import action_contract_digest

        config = ActionMatchingTrainerTests()._config()
        scaling = dict(
            coordinate="post_tanh_pre_action_scale",
            dimension=29,
            scale=[1.0] * 29,
            offset=[0.0] * 29,
            joint_order=[f"joint_{i}" for i in range(29)],
        )
        scaling["sha256"] = action_contract_digest(scaling)
        contract = shaping_contract(
            config,
            action_contract=scaling,
            families=config["student"]["families"],
            teacher_hashes={
                family: "0" * 64 for family in config["student"]["families"]
            },
        )
        metadata = dict(
            shaping_contract=contract,
            shaping_contract_sha256=shaping_contract_digest(contract),
        )
        trainer = ActionMatchingTrainer(config, 1, "cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(trainer.checkpoint_payload(metadata), path)
            code = f"""
import importlib.abc
import sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'scaldp.trainers' or fullname.startswith('scaldp.trainers.') or fullname in ({OLD!r}, {OWNER!r}):
            raise AssertionError('actor load imported ' + fullname)
sys.meta_path.insert(0, Guard())
from scaldp.inference.loading import load_action_matching_actor_checkpoint
actor, payload = load_action_matching_actor_checkpoint({str(path)!r}, 'cpu')
assert actor.config == payload['resolved_config']
assert not hasattr(actor, 'critic')
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", code],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
