"""P3 raw-coordinate teacher telemetry, numerical weighting and prebuild support."""

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tests.logging.harness import ROOT, TinyEnv, runner, wire
from scaldp.supervision.guided_kd import TeacherCollectionStats
from scaldp.runs.telemetry import TeacherActionStats, public_update_key


class ScheduledEnv(TinyEnv):
    def __init__(self):
        super().__init__()
        self.index = 0

    def terrain_labels(self):
        if self.index % 2 == 0:
            self.labels = torch.tensor([0, 1, 1, 1])
            self.valid = torch.tensor([True, True, False, False])
        else:
            self.labels = torch.tensor([0, 0, 0, 1])
            self.valid = torch.tensor([True, True, True, False])
        return super().terrain_labels()

    def step(self, action):
        result = super().step(action)
        self.index += 1
        return result


def scheduled_subject(directory, *, student=False, guided=False):
    subject = runner(directory, student=student, guided=guided)
    subject.env = ScheduledEnv()
    sources = [
        torch.tensor([2.0, 1.0, -1.0, 10000.0]).unsqueeze(1).expand(4, 8).clone(),
        torch.tensor([0.5, 0.5, 0.5, 10000.0]).unsqueeze(1).expand(4, 8).clone(),
    ]

    def targets(*args):
        return sources[subject.env.index % 2]

    if student:
        subject.teachers.deterministic_targets = targets
        subject.teacher_box = (
            torch.full((8,), 3.0, dtype=torch.float64),
            torch.full((8,), 2.0, dtype=torch.float64),
        )
    if guided:
        subject._guided_gate.query = targets
    return subject, sources


class TeacherNumericalTests(unittest.TestCase):
    def test_strict_nominal_exceedance_coordinate_mean_and_state_are_read_only(self):
        for dimension in (8, 12, 29):
            with self.subTest(dimension=dimension):
                values = torch.tensor([1.0, -1.0, 1.001, -2.0], dtype=torch.float64)
                actions = (
                    values[torch.arange(dimension) % 4].repeat(3, 1).requires_grad_()
                )
                original = actions.detach().clone()
                rng = torch.get_rng_state().clone()
                stats = TeacherActionStats(("flat",))
                stats.observe(actions)
                metrics = stats.drain()
                self.assertAlmostEqual(
                    metrics["teacher/flat/action_abs_mean"],
                    float(original.abs().mean()),
                )
                self.assertAlmostEqual(
                    metrics["teacher/flat/action_nominal_exceedance"],
                    float((original.abs() > 1).double().mean()),
                )
                self.assertTrue(torch.equal(original, actions.detach()))
                self.assertIsNone(actions.grad)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(stats.drain(), {})
                self.assertNotIn("teacher/flat/action_saturation", metrics)
                self.assertEqual(
                    public_update_key("teacher/flat/action_abs_mean", student=True),
                    "trudi/teacher/flat/action_abs_mean",
                )

    def test_student_records_before_box_conversion_and_weights_valid_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            subject, sources = scheduled_subject(directory, student=True)
            before = [value.clone() for value in sources]
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            # Per stairs step means are 2 and .5, but sample counts are 1 and 3.
            self.assertEqual(emitted["trudi/teacher/stairs/action_abs_mean"], 0.875)
            self.assertEqual(
                emitted["trudi/teacher/stairs/action_nominal_exceedance"], 0.25
            )
            self.assertEqual(emitted["trudi/teacher/slopes/action_abs_mean"], 1.0)
            self.assertEqual(
                emitted["trudi/teacher/slopes/action_nominal_exceedance"], 0.0
            )
            self.assertNotEqual(
                emitted["trudi/teacher/stairs/action_abs_mean"], 1.25
            )  # unweighted step mean
            self.assertNotEqual(
                emitted["trudi/teacher/stairs/action_abs_mean"], 1.0625
            )  # converted box view
            self.assertTrue(
                all(torch.equal(old, new) for old, new in zip(before, sources))
            )
            self.assertFalse(
                any(
                    key.endswith("/action_saturation")
                    and key.startswith("trudi/teacher/")
                    for key in emitted
                )
            )

    def test_routed_candidate_same_raw_sample_weights_and_legacy_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            subject, sources = scheduled_subject(directory, guided=True)
            original = [value.clone() for value in sources]
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            self.assertEqual(emitted["trudi/teacher/stairs/action_abs_mean"], 0.875)
            self.assertEqual(
                emitted["trudi/teacher/stairs/action_nominal_exceedance"], 0.25
            )
            self.assertEqual(emitted["trudi/teacher/slopes/action_abs_mean"], 1.0)
            self.assertEqual(
                emitted["trudi/teacher/slopes/action_nominal_exceedance"], 0.0
            )
            self.assertEqual(emitted["trudi/teacher/guided_kd/route/count/stairs"], 8.0)
            self.assertEqual(emitted["trudi/teacher/guided_kd/route/count/slopes"], 2.0)
            self.assertEqual(emitted["trudi/teacher/guided_kd/route/invalid_rows"], 6.0)
            self.assertEqual(emitted["trudi/teacher/oracle/valid_fraction"], 10 / 16)
            self.assertTrue(
                all(torch.equal(old, new) for old, new in zip(original, sources))
            )

    def test_all_invalid_or_unvisited_families_are_omitted(self):
        for student in (False, True):
            for all_invalid in (False, True):
                with (
                    self.subTest(student=student, all_invalid=all_invalid),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    subject = runner(directory, student=student, guided=not student)
                    subject.env.labels.zero_()
                    subject.env.valid.fill_(not all_invalid)
                    with patch("builtins.print"):
                        subject.train(max_iterations=1)
                    emitted = wire(subject)
                    self.assertNotIn("trudi/teacher/slopes/action_abs_mean", emitted)
                    self.assertNotIn(
                        "trudi/teacher/slopes/action_nominal_exceedance", emitted
                    )
                    if all_invalid:
                        self.assertNotIn(
                            "trudi/teacher/stairs/action_abs_mean", emitted
                        )
                    else:
                        self.assertEqual(
                            emitted["trudi/teacher/stairs/action_abs_mean"], 0.5
                        )

    def test_optional_single_family_does_not_add_route_keys_or_change_projection(self):
        for dimension in (8, 12, 29):
            with self.subTest(dimension=dimension):
                joints = tuple(f"joint_{index}" for index in range(dimension))
                legacy = TeacherCollectionStats(joints, 0.02)
                current = TeacherCollectionStats(
                    joints, 0.02, teacher_families=("flat",)
                )
                actions = torch.tensor([1.0, -1.0, 1.001, -2.0])[
                    torch.arange(dimension) % 4
                ].repeat(3, 1)
                for stats in (legacy, current):
                    stats.observe(
                        actions, torch.zeros(dimension), torch.full((dimension,), 2.0)
                    )
                before, after = legacy.drain(), current.drain()
                self.assertEqual(
                    before,
                    {
                        key: value
                        for key, value in after.items()
                        if key.startswith("guided_kd/")
                    },
                )
                self.assertNotIn("guided_kd/route/valid_fraction", after)
                self.assertIn("teacher/flat/action_nominal_exceedance", after)
                self.assertIsNone(current.families)

    def test_single_teacher_runner_resolves_configured_family_without_routed_storage(
        self,
    ):
        from tests.trudi.test_trudi_candidate_a import kd_config, write_teacher
        from scaldp.trainers.base import create_base_trainer
        from scaldp.trainers.storage.rollout import GuidedKdRolloutStorage

        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory)
            path = write_teacher(Path(directory) / "teacher.pt")
            subject.config = kd_config(path, lambda_=1.0)
            subject.config["training"].update(
                epochs=1, minibatches=1, critic_boundary_restart_threshold=2.0
            )
            subject.trainer = create_base_trainer(subject.config, 4, "cpu")
            subject.actor_obs, subject.critic_obs = (
                subject.trainer.normalize_collection(
                    subject.actor_raw, subject.critic_raw
                )
            )
            from scaldp.supervision.config import parse_guided_settings

            spec = parse_guided_settings(subject.config).teacher
            contract = {
                "joint_order": spec.joint_order,
                "scale": spec.action_scale,
                "offset": spec.action_offset,
            }
            with patch(
                "scaldp.actions.projection.resolve_action_contract",
                return_value=contract,
            ):
                subject._setup_guided_teacher(subject.env)
            self.assertIs(type(subject.trainer.storage), GuidedKdRolloutStorage)
            self.assertIsNone(subject._guided_collection_stats.families)
            family = subject._guided_gate.spec.family
            source = subject._guided_gate.query(subject.actor_raw).clone()
            subject._guided_gate.query = lambda obs: source
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            self.assertAlmostEqual(
                emitted[f"trudi/teacher/{family}/action_abs_mean"],
                float(source.abs().mean()),
            )
            self.assertFalse(
                any("/route/" in key or "/oracle/" in key for key in emitted)
            )

    def test_zero_lambda_publishes_only_l0_l1_even_with_engine_diagnostics(self):
        from tests.trudi.test_trudi_candidate_a import kd_config
        from scaldp.trainers.base import create_base_trainer

        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory)
            subject.config = kd_config(None, lambda_=0.0, diagnostics_every=1)
            subject.config["training"].update(
                epochs=1, minibatches=1, critic_boundary_restart_threshold=2.0
            )
            subject.trainer = create_base_trainer(subject.config, 4, "cpu")
            subject.actor_obs, subject.critic_obs = (
                subject.trainer.normalize_collection(
                    subject.actor_raw, subject.critic_raw
                )
            )
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            self.assertFalse(any(key.startswith("trudi/teacher/") for key in emitted))
            self.assertIn("trudi/eta_min", emitted)

    def test_student_telemetry_does_not_change_losses_rng_or_actor_state(self):
        for student in (True, False):
            with self.subTest(student=student):
                results = []
                for enabled in (True, False):
                    with tempfile.TemporaryDirectory() as directory:
                        subject, sources = scheduled_subject(
                            directory, student=student, guided=not student
                        )
                        torch.manual_seed(912)
                        if enabled:
                            metrics = subject.collect_and_update()
                        else:
                            with patch.object(
                                TeacherActionStats, "observe", return_value=None
                            ):
                                metrics = subject.collect_and_update()
                        results.append(
                            (
                                metrics["actor_loss"],
                                torch.get_rng_state().clone(),
                                copy.deepcopy(subject.trainer.actor.state_dict()),
                                copy.deepcopy(subject.trainer.critic.state_dict()),
                                subject.trainer.guided_kd.generator.get_state().clone()
                                if not student
                                else None,
                            )
                        )
                self.assertEqual(results[0][0], results[1][0])
                self.assertTrue(torch.equal(results[0][1], results[1][1]))
                for index in (2, 3):
                    self.assertTrue(
                        all(
                            torch.equal(value, results[1][index][key])
                            for key, value in results[0][index].items()
                        )
                    )
                if not student:
                    self.assertTrue(torch.equal(results[0][4], results[1][4]))


class CandidatePrebuildTests(unittest.TestCase):
    def test_support_hook_runs_before_construction_and_composes_existing_callback(self):
        from tests.trudi.test_trudi_candidate_a_routing import g1_config
        from scaldp.actions.bounds import resolve_action_bounds
        from scaldp.supervision.guided_kd import resolve_guided_config
        from scaldp.runs.environments import build_routed_mixed_env

        with tempfile.TemporaryDirectory() as directory:
            cfg = g1_config(Path(directory))
            resolve_guided_config(cfg, None, Path(directory))
            dimension = cfg["contract"]["action_dim"]
            cfg["diffusion"]["action_bounds"] = {
                "b": [0.5] * dimension,
                "c": [2.0] * dimension,
            }
            expected = resolve_action_bounds(
                cfg["diffusion"]["action_bounds"], dimension
            )
            phases = []
            captured = {}

            def prior(env_cfg):
                phases.append("prior callback")
                env_cfg.existing_behavior = True

            def build(*args, **kwargs):
                env_cfg = SimpleNamespace(metrics={"existing_metric": object()})
                kwargs["configure_env_cfg"](env_cfg)
                phases.append("construct")
                captured.update(env_cfg=env_cfg, kwargs=kwargs)
                return env_cfg

            with patch(
                "scaldp.runs.environments.build_mixed_family_env", side_effect=build
            ):
                result = build_routed_mixed_env(
                    cfg, 4, "cpu", 1, configure_env_cfg=prior
                )
            self.assertEqual(phases, ["prior callback", "construct"])
            self.assertTrue(result.existing_behavior)
            self.assertIn("existing_metric", result.metrics)
            self.assertEqual(
                result.metrics["action_saturation"].params["lower"],
                list(expected.lower),
            )
            self.assertEqual(
                result.metrics["action_saturation"].params["upper"],
                list(expected.upper),
            )
            self.assertIn("action_nominal_exceedance", result.metrics)
