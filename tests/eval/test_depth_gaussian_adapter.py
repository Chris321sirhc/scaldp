"""PF7: the managed evaluator loads the depth tanh-Gaussian student.

Fixture: the committed PF6b config (privileged teacher, php_small_v1 encoder)
with a fixture teacher, trained for two CPU updates over the stub env of
tests/trudi/test_privfb_combinations, saved to disk and reloaded. Nothing here
needs a staged artifact or a simulator.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.eval.interfaces import FileRef, PolicyRef
from tests.eval.test_adapters import (
    PINS,
    batch,
    guards,
    make_cell,
    trial_from_description,
)
from tests.trudi import test_privfb_combinations as combos

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
GAUSSIAN_PHP = (
    ROOT
    / "configs/trudi/candidate_a_go2_depth_stairs_privileged_gaussian_php_kd001.yaml"
)
TRUDI_PHP = (
    ROOT / "configs/trudi/candidate_a_go2_depth_stairs_privileged_php_kd001.yaml"
)
FLAT_GAUSSIAN = ROOT / "configs/trudi/candidate_a_go2_mixed_gaussian_zero_kd.yaml"


def _source(directory: Path, task: str) -> FileRef:
    from scaldp.training_eval.policy_adapters import sha256

    path = directory / f"source-{task}.json"
    path.write_text(json.dumps({"training_task_id": task}), encoding="utf-8")
    return FileRef(path, sha256(path))


def _ref(
    payload,
    config,
    directory,
    *,
    loader="go2_depth_gaussian",
    profile="depth",
    sampling="ode",
    task=TASK,
    checkpoint=None,
) -> PolicyRef:
    return PolicyRef(
        "gauss",
        loader,
        profile,
        checkpoint or FileRef(Path("/unused"), "0" * 64),
        sampling,
        {
            "training_task_id": task,
            "training_seed": config["seed"],
            "transitions": payload["global_transitions"],
            "source": _source(directory, task),
        },
    )


def _flat_gaussian_payload():
    """A scan-task Gaussian checkpoint, built the way tests/eval/test_adapters builds one."""
    from scaldp.trainers.base import create_base_trainer
    from scaldp.config import load_config

    config = load_config(FLAT_GAUSSIAN)
    config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
    config["guided_distillation"]["lambda"] = 0.0
    config["network"].update(
        actor_width=8,
        actor_layers=1,
        critic_width=8,
        critic_atoms=5,
        auxiliary_feature_dim=4,
    )
    trainer = create_base_trainer(config, 1, "cpu")
    return config, trainer.checkpoint_payload()


class DepthGaussianLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from scaldp.training_eval.policy_adapters import sha256

        cls._temp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._temp.name)
        cls.teacher = combos.write_privileged_teacher(cls.tmp / "privileged")
        cls.config = combos.pinned_config(GAUSSIAN_PHP, cls.teacher, cls.tmp / "g")
        cls.trainer, runner, _ = combos.wire_stub(cls.config)
        for _ in range(2):  # two CPU updates through the PF6b path
            runner.collect_and_update()
        cls.path = cls.tmp / "model.pt"
        torch.save(cls.trainer.checkpoint_payload(), cls.path)
        cls.payload = torch.load(cls.path, map_location="cpu", weights_only=False)
        cls.ref = _ref(
            cls.payload,
            cls.config,
            cls.tmp,
            checkpoint=FileRef(cls.path, sha256(cls.path)),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def construct(self, ref=None, payload=None):
        from scaldp.eval.adapters.depth import construct

        with guards():
            return construct(
                ref or self.ref,
                payload if payload is not None else copy.deepcopy(self.payload),
                "cpu",
            )

    # ---- load round trip ------------------------------------------------------------

    def test_fixture_ran_two_updates(self) -> None:
        self.assertEqual(self.trainer.iteration, 2)
        self.assertEqual(
            self.payload["global_transitions"], 2 * combos.N_ENVS * combos.ROLLOUT_STEPS
        )
        self.assertEqual(self.payload["profile"], "gaussian_reverse_base")

    def test_deterministic_actions_equal_the_trainers(self) -> None:
        from scaldp.policies.gaussian import GaussianActor

        description, model, normalizer, predict = self.construct()
        self.assertIsInstance(model, GaussianActor)
        self.assertEqual(model.depth_encoder.kind, "php_small_v1")
        self.assertEqual(description.architecture["class"], "GaussianActor")
        self.assertEqual(
            description.architecture["score_architecture"]["depth_encoder"]["kind"],
            "php_small_v1",
        )
        self.assertIsNone(description.architecture["denoising_steps"])
        self.assertEqual(description.normalizer["kind"], "proprio_camera_identity")
        self.assertEqual(description.sampler, "ode")
        groups = combos.groups_batch()
        packed = torch.cat((groups["actor"], groups["camera"].flatten(1)), dim=1)
        critic = torch.stack([combos.critic_row(3, e) for e in range(combos.N_ENVS)])
        expected, _ = self.trainer.action_and_value(
            self.trainer.actor_normalizer(packed),
            self.trainer.critic_normalizer(critic),
            sampler="ode",
        )
        with torch.inference_mode():
            first = predict(
                groups, SimpleNamespace(actor_seed=0), torch.Generator().manual_seed(0)
            )
            second = predict(
                groups, SimpleNamespace(actor_seed=1), torch.Generator().manual_seed(99)
            )
            squashed_mean = model._squash(model.mean(normalizer(packed)))
        self.assertEqual(tuple(first.shape), (combos.N_ENVS, 12))
        self.assertTrue(torch.equal(first, expected))
        # Deterministic: tanh of the mean through the box; the generator draws nothing.
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first, squashed_mean))

    def test_describe_admit_and_act_through_the_managed_adapters(self) -> None:
        from scaldp.eval.adapters import describe_policy, load_actor
        from scaldp.eval.interfaces import ActorContext
        from scaldp.eval.resolve import resolve_cell

        with guards():
            description = describe_policy(self.ref)
            # Target admission on go2-native-stairs-v1, depth input profile.
            resolve_cell(make_cell(self.ref), description, PINS)
            actor = load_actor(
                self.ref, trial_from_description(self.ref, description), "cpu"
            )
        action = actor.act(batch(2, depth=True), ActorContext("gauss", (0, 1), 0, {}))
        self.assertEqual(tuple(action.shape), (2, 12))
        self.assertTrue(torch.isfinite(action).all())
        actor.close()

    # ---- refusals ---------------------------------------------------------------------

    def test_stochastic_and_mean_samplers_are_refused(self) -> None:
        for sampling in ("sde", "deterministic_mean"):
            with (
                self.subTest(sampling=sampling),
                self.assertRaisesRegex(ValueError, "requires ode"),
            ):
                self.construct(replace(self.ref, sampling=sampling))

    def test_encoder_record_other_than_php_is_refused(self) -> None:
        payload = copy.deepcopy(self.payload)
        payload["score_architecture"]["depth_encoder"]["kind"] = "conv_elu_gap_v1"
        with self.assertRaisesRegex(ValueError, "requires encoder 'php_small_v1'"):
            self.construct(payload=payload)
        payload = copy.deepcopy(self.payload)
        payload["resolved_config"]["network"]["depth_encoder"] = "conv_elu_gap_v1"
        with self.assertRaisesRegex(
            ValueError, "resolved_config selects 'conv_elu_gap_v1'"
        ):
            self.construct(payload=payload)

    def test_depth_trudi_loader_refuses_a_gaussian_checkpoint(self) -> None:
        with self.assertRaisesRegex(ValueError, "declare go2_depth_gaussian"):
            self.construct(replace(self.ref, loader="go2_depth_trudi"))

    def test_depth_gaussian_loader_refuses_a_depth_trudi_checkpoint(self) -> None:
        from scaldp.trainers.base import create_base_trainer

        config = combos.pinned_config(TRUDI_PHP, self.teacher, self.tmp / "t")
        payload = create_base_trainer(config, combos.N_ENVS, "cpu").checkpoint_payload()
        self.assertEqual(payload["profile"], "canonical_reverse_base")
        with self.assertRaisesRegex(ValueError, "requires gaussian_reverse_base"):
            self.construct(_ref(payload, config, self.tmp), payload)

    def test_depth_gaussian_checkpoint_on_a_flat_suite_is_refused(self) -> None:
        from scaldp.eval.adapters import describe_policy
        from scaldp.eval.adapters.flat import construct as flat_construct
        from scaldp.eval.resolve import resolve_cell

        # Declared as the flat Gaussian loader with its true depth source task.
        with self.assertRaisesRegex(ValueError, "source observation profile mismatch"):
            flat_construct(
                replace(self.ref, loader="trudi_gaussian", observation_profile="scan"),
                self.payload,
                "cpu",
            )
        # Declared depth but through the flat Gaussian loader name: dispatch reaches
        # the depth adapter, whose TruDi path refuses the Gaussian profile.
        with self.assertRaisesRegex(ValueError, "declare go2_depth_gaussian"):
            describe_policy(replace(self.ref, loader="trudi_gaussian"))
        # A correctly described depth Gaussian policy is refused by a scan target.
        with guards():
            description = describe_policy(self.ref)
        scan_cell = make_cell(replace(self.ref, observation_profile="scan"))
        with self.assertRaisesRegex(ValueError, "profile"):
            resolve_cell(scan_cell, description, PINS)

    def test_flat_gaussian_checkpoint_on_a_depth_suite_is_refused(self) -> None:
        config, payload = _flat_gaussian_payload()
        self.assertEqual(payload["profile"], "gaussian_reverse_base")
        flat_task = config["task_id"]
        # Its own (scan) source task cannot be declared under the depth profile.
        with self.assertRaisesRegex(ValueError, "source observation profile mismatch"):
            self.construct(_ref(payload, config, self.tmp, task=flat_task), payload)
        # Claimed as a depth-task checkpoint, the recorded task gives it away.
        with self.assertRaisesRegex(ValueError, "training task mismatch"):
            self.construct(_ref(payload, config, self.tmp), payload)


class DepthGaussianDeclarationTests(unittest.TestCase):
    def _load(self, loader, profile, task, sampling="ode"):
        from scaldp.eval.spec import expand_cells, load_spec, load_suite
        from tests.eval.test_core_spec import pair_data, write_pair

        pair = pair_data()
        pair["policies"]["depth"].update(
            loader=loader, observation_profile=profile, sampling=sampling
        )
        pair["policies"]["depth"]["provenance"]["training_task_id"] = task
        with tempfile.TemporaryDirectory() as td:
            spec = load_spec(write_pair(td, pair=pair))
            return expand_cells(spec, load_suite(spec.suite.path))

    def test_depth_gaussian_cell_is_declarable_on_native_stairs(self) -> None:
        cells = [
            c
            for c in self._load("go2_depth_gaussian", "depth", TASK)
            if c.policy.id == "depth"
        ]
        self.assertTrue(cells)
        self.assertEqual(
            {(c.suite_id, c.policy.loader, c.policy.sampling) for c in cells},
            {("go2-native-stairs-v1", "go2_depth_gaussian", "ode")},
        )

    def test_profile_and_loader_mismatches_are_refused(self) -> None:
        from scaldp.eval.spec import DeclarationError

        for loader, profile, task in (
            ("go2_depth_gaussian", "scan", "Unitree-Go2-Stairs-G1Cmd"),
            ("trudi_gaussian", "depth", TASK),
        ):
            with (
                self.subTest(loader=loader, profile=profile),
                self.assertRaises(DeclarationError),
            ):
                self._load(loader, profile, task)


class DepthGaussianPreflightTests(unittest.TestCase):
    def config(self):
        from scaldp.config import load_config

        return load_config(GAUSSIAN_PHP)

    def test_training_intent_admits_the_depth_gaussian_student(self) -> None:
        from scaldp.eval.preflight import prepare_trudi

        record = prepare_trudi(self.config())
        self.assertEqual(
            (record["mode"], record["actor_family"], record["profile"]),
            ("managed", "go2_depth_trudi", "gaussian_reverse_base"),
        )
        self.assertEqual(record["suite"]["id"], "go2-native-stairs-v1")
        self.assertEqual(record["teacher_kind"], "privileged_critic")

    def test_the_diffusion_intent_refuses_the_gaussian_profile(self) -> None:
        from scaldp.eval.preflight import PreflightError, prepare_trudi

        config = self.config()
        config["eval_preflight"] = "configs/trudi/managed_go2_depth_trudi_intent.yaml"
        with self.assertRaisesRegex(PreflightError, "actor profile mismatch"):
            prepare_trudi(config)

    def test_family_and_input_profile_mismatches_are_refused(self) -> None:
        from scaldp.eval.preflight import (
            FAMILIES,
            PreflightError,
            TrainingIntent,
            check_intent,
        )

        self.assertEqual(
            FAMILIES["go2_depth_trudi"],
            {"canonical_reverse_base", "gaussian_reverse_base"},
        )
        # Unchanged for every other family.
        self.assertEqual(
            FAMILIES["ctrudi"],
            {
                "canonical_reverse_base",
                "forward_trajectory_kl_base",
                "gaussian_reverse_base",
            },
        )
        stub = TrainingIntent(
            None,
            ("stairs",),
            "ctrudi",
            "gaussian_reverse_base",
            "depth",
            "go2",
            50,
            {},
            {},
            {},
            {},
            (),
            TASK,
        )
        for family, profile in (("ctrudi", "depth"), ("go2_depth_trudi", "scan")):
            with (
                self.subTest(family=family, profile=profile),
                self.assertRaisesRegex(
                    PreflightError, "actor family/input profile mismatch"
                ),
            ):
                check_intent(
                    replace(stub, actor_family=family, observation_profile=profile)
                )

    def test_live_check_accepts_the_gaussian_depth_actor(self) -> None:
        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from mjlab.tasks.registry import load_env_cfg

        from scaldp.eval.preflight import (
            PreflightError,
            check_trudi_live,
            prepare_trudi,
        )

        with tempfile.TemporaryDirectory() as td:
            teacher = combos.write_privileged_teacher(Path(td) / "privileged")
            config = combos.pinned_config(GAUSSIAN_PHP, teacher, Path(td) / "g")
            trainer, runner, _ = combos.wire_stub(config)
        record = prepare_trudi(config)
        env = SimpleNamespace(cfg=load_env_cfg(TASK, play=False), step_dt=0.02)
        checked = check_trudi_live(record, env, runner)
        self.assertEqual(
            (checked["actual_checked"], checked["actor_class"]), (True, "GaussianActor")
        )
        # The same live trainer under the diffusion intent is refused.
        diffusion = dict(record, profile="canonical_reverse_base")
        with self.assertRaisesRegex(PreflightError, "actual actor profile"):
            check_trudi_live(diffusion, env, runner)


if __name__ == "__main__":
    unittest.main()


class DepthTrudiEncoderRecordTests(unittest.TestCase):
    """PF7 fix: go2_depth_trudi builds the actor and its window from the
    checkpoint's encoder record. php_small_v1 now loads strictly; v1 loads as
    before. Each case compares the evaluator's first-step action with the
    trainer's own actor on the trainer's own (windowed) row, same generator seed.
    """

    CASES = {
        (
            "conv_elu_gap_v1",
            False,
        ): "candidate_a_go2_depth_stairs_privileged_kd001.yaml",
        (
            "conv_elu_gap_v1",
            True,
        ): "candidate_a_go2_depth_stairs_privileged_window_kd001.yaml",
        (
            "php_small_v1",
            False,
        ): "candidate_a_go2_depth_stairs_privileged_php_kd001.yaml",
        (
            "php_small_v1",
            True,
        ): "candidate_a_go2_depth_stairs_privileged_php_window_kd001.yaml",
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._temp.name)
        cls.teacher = combos.write_privileged_teacher(cls.tmp / "privileged")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def test_both_encoders_single_frame_and_window(self) -> None:
        from scaldp.eval.adapters.depth import construct
        from scaldp.trainers.base import create_base_trainer

        for (encoder, window), name in self.CASES.items():
            with self.subTest(encoder=encoder, window=window):
                config = combos.pinned_config(
                    ROOT / "configs/trudi" / name, self.teacher, self.tmp / name
                )
                torch.manual_seed(3)
                trainer = create_base_trainer(config, combos.N_ENVS, "cpu")
                payload = trainer.checkpoint_payload()
                self.assertEqual(
                    payload["score_architecture"]["depth_encoder"]["kind"], encoder
                )
                with guards():
                    _, model, normalizer, predict = construct(
                        _ref(payload, config, self.tmp, loader="go2_depth_trudi"),
                        payload,
                        "cpu",
                    )
                self.assertEqual(model.forward_score.depth_encoder.kind, encoder)
                self.assertEqual(model.window is not None, window)
                if window:
                    self.assertEqual(model.window, trainer.window_layout)
                for key, value in trainer.actor.state_dict().items():
                    self.assertTrue(torch.equal(model.state_dict()[key], value), key)
                groups = combos.groups_batch()
                packed = torch.cat(
                    (groups["actor"], groups["camera"].flatten(1)), dim=1
                )
                row = trainer.actor_normalizer(packed)
                if window:
                    row = trainer._collection_window(row)
                with torch.inference_mode():
                    expected = trainer.actor.sample(
                        row, sampler="ode", generator=torch.Generator().manual_seed(11)
                    )
                    actual = predict(
                        groups,
                        SimpleNamespace(actor_seed=0),
                        torch.Generator().manual_seed(11),
                    )
                self.assertTrue(torch.equal(actual, expected))

    def test_missing_encoder_record_is_refused(self) -> None:
        from scaldp.eval.adapters.flat import _depth_encoder

        self.assertEqual(_depth_encoder({}, None), {})
        with self.assertRaisesRegex(ValueError, "no depth_encoder architecture record"):
            _depth_encoder({"score_architecture": {}}, (1, 58, 87))


class DepthGaussianPublishFamilyTests(unittest.TestCase):
    def test_family_is_the_training_campaigns_trudi_base(self) -> None:
        from scaldp.eval.publish import policy_family

        self.assertEqual(
            policy_family("go2_depth_gaussian", {"profile": "gaussian_reverse_base"}),
            "trudi-base",
        )
        for loader, architecture in (
            ("go2_depth_gaussian", {"profile": "canonical_reverse_base"}),
            ("go2_depth_gaussian", {}),
            # Flat trudi_gaussian behaviour is unchanged: still unmapped.
            ("trudi_gaussian", {"profile": "gaussian_reverse_base"}),
        ):
            with (
                self.subTest(loader=loader, architecture=architecture),
                self.assertRaisesRegex(ValueError, "family is unavailable"),
            ):
                policy_family(loader, architecture)
