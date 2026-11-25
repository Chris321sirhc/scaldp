import importlib
import os
import random
from pathlib import Path
import subprocess
import sys
import unittest
from dataclasses import replace

import yaml

try:
    import torch
except ImportError:  # pragma: no cover - exercised in dependency-free harnesses
    torch = None


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class GuidedDistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = importlib.import_module("scaldp.supervision.denoising_targets")
        cls.torch = torch
        cls.dtype = torch.float64

    def schedule(self, eta=(0.5,), prior=1.0):
        return self.mod.snapshot_schedule(
            torch.tensor(eta, dtype=self.dtype).reshape(-1, 1),
            prior_variance=prior,
            eta_min=min(eta) / 2,
            a_min=0.1,
        )

    def targets(self, schedule, center, steps, teacher_noise, diffusion_noise, probs):
        return self.mod.make_denoising_targets(
            center,
            schedule,
            smoothing_std=1.0,
            teacher_noise=teacher_noise,
            timesteps=torch.tensor(steps, dtype=torch.int64),
            diffusion_noise=diffusion_noise,
            timestep_probabilities=torch.tensor(probs, dtype=self.dtype),
        )

    def test_schedule_reverses_and_freezes_input(self):
        source = torch.tensor([[0.25], [0.5]], dtype=self.dtype, requires_grad=True)
        before = source.detach().clone()
        schedule = self.mod.snapshot_schedule(
            source, prior_variance=1.0, eta_min=0.2, a_min=0.2
        )
        self.assertTrue(torch.equal(source, before))
        with torch.no_grad():
            source[0, 0] = 0.9
        self.assertTrue(
            torch.allclose(
                schedule.eta, torch.tensor([[0.5], [0.25]], dtype=self.dtype)
            )
        )
        self.assertTrue(
            torch.allclose(schedule.a, torch.tensor([[0.5], [0.75]], dtype=self.dtype))
        )
        self.assertTrue(
            torch.allclose(
                schedule.variance, torch.tensor([[1.0], [0.5]], dtype=self.dtype)
            )
        )
        self.assertTrue(
            torch.allclose(
                schedule.cumulative_signal,
                torch.tensor([[0.5], [0.375]], dtype=self.dtype),
            )
        )
        self.assertTrue(
            torch.allclose(
                schedule.cumulative_variance,
                torch.tensor([[1.0], [1.0625]], dtype=self.dtype),
            )
        )
        self.assertTrue(
            torch.allclose(
                schedule.score_weight, torch.tensor([[2.0], [4 / 9]], dtype=self.dtype)
            )
        )
        self.assertFalse(schedule.eta.requires_grad)

    def test_teacher_projection_marks_boundary_and_detaches(self):
        actions = torch.tensor([[2.0, 5.0, -1.0]], dtype=self.dtype)
        center = torch.tensor([2.0, 2.0, 2.0], dtype=self.dtype)
        half_range = torch.tensor([1.0, 3.0, 3.0], dtype=self.dtype)
        latent, mask = self.mod.projected_teacher_latent(
            actions, action_center=center, action_half_range=half_range, delta=0.1
        )
        boundary = torch.atanh(torch.tensor(0.9, dtype=self.dtype))
        expected = torch.tensor([[0.0, boundary, -boundary]], dtype=self.dtype)
        self.assertTrue(torch.allclose(latent, expected))
        self.assertTrue(torch.equal(mask, torch.tensor([[False, True, True]])))
        self.assertFalse(latent.requires_grad)
        self.assertFalse(mask.requires_grad)

    def test_float32_delta_must_leave_a_representable_interior(self):
        with self.assertRaises(ValueError):
            self.mod.projected_teacher_latent(
                torch.tensor([[2.0]], dtype=torch.float32),
                action_center=torch.zeros(1, dtype=torch.float32),
                action_half_range=torch.ones(1, dtype=torch.float32),
                delta=1.0e-9,
            )
        with self.assertRaises(ValueError):
            self.mod.projected_teacher_latent(
                torch.zeros((1, 1), dtype=self.dtype, requires_grad=True),
                action_center=torch.zeros(1, dtype=self.dtype),
                action_half_range=torch.ones(1, dtype=self.dtype),
                delta=0.1,
            )

    def test_one_step_targets_and_loss(self):
        schedule = self.schedule()
        center = torch.zeros((1, 1), dtype=self.dtype)
        targets = self.targets(
            schedule,
            center,
            [1],
            torch.zeros_like(center),
            torch.ones_like(center),
            [1.0],
        )
        self.assertTrue(torch.allclose(targets.noisy, torch.ones_like(center)))
        self.assertTrue(torch.allclose(targets.target_score, -torch.ones_like(center)))
        self.assertTrue(torch.equal(targets.code_steps, torch.tensor([0])))
        self.assertTrue(
            torch.allclose(targets.importance_weight, torch.full_like(center, 2.0))
        )
        loss = self.mod.denoising_losses(
            lambda noisy, features, code: torch.zeros_like(noisy),
            torch.ones((1, 1), dtype=self.dtype),
            targets,
            schedule,
        )
        self.assertTrue(torch.allclose(loss, torch.tensor([0.125], dtype=self.dtype)))

    def test_one_step_regression_uses_prior_variance_and_preserves_gradient(self):
        schedule = self.mod.snapshot_schedule(
            torch.tensor([[0.25]], dtype=self.dtype),
            prior_variance=1.0,
            eta_min=0.1,
            a_min=0.1,
        )
        center = torch.zeros((1, 1), dtype=self.dtype)
        targets = self.targets(
            schedule,
            center,
            [1],
            torch.zeros_like(center),
            torch.full_like(center, 2.0**0.5),
            [1.0],
        )
        prediction = torch.zeros((), dtype=self.dtype, requires_grad=True)
        loss = self.mod.denoising_losses(
            lambda noisy, features, code: prediction.expand_as(noisy),
            torch.ones((1, 1), dtype=self.dtype),
            targets,
            schedule,
        )
        loss.sum().backward()
        self.assertAlmostEqual(loss.item(), 0.5625)
        self.assertAlmostEqual(prediction.grad.item(), 0.375)

    def test_loss_matches_independent_a2_a3_formula_and_gradient(self):
        schedule = self.mod.snapshot_schedule(
            torch.tensor([[0.2], [0.4]], dtype=self.dtype),
            prior_variance=1.0,
            eta_min=0.1,
            a_min=0.1,
        )
        center = torch.tensor([[0.7]], dtype=self.dtype)
        diffusion_noise = torch.tensor([[0.3]], dtype=self.dtype)
        targets = self.targets(
            schedule,
            center,
            [2],
            torch.zeros_like(center),
            diffusion_noise,
            [0.65, 0.35],
        )
        parameter = torch.tensor(0.3, dtype=self.dtype, requires_grad=True)
        features = torch.tensor([[1.7]], dtype=self.dtype)

        def score_fn(noisy, actor_features, code):
            return parameter * actor_features + 0.11 * noisy

        loss = self.mod.denoising_losses(score_fn, features, targets, schedule)
        loss.sum().backward()

        # Independent A2/A3 fixture: r=2 selects eta=.2, a=.8, d=.4.
        # The forward variance is only used to construct the realized y and
        # target score; the reverse mean must use the fixed prior variance.
        eta = 0.2
        prior_variance = 1.0
        a = 0.8
        d = 0.4
        forward_variance = (0.8**2) * 0.8 + 0.4
        y = (0.6 * 0.8) * 0.7 + forward_variance**0.5 * 0.3
        target_score = -0.3 / forward_variance**0.5
        prediction = 0.3 * 1.7 + 0.11 * y
        mean = y + eta * (-y / prior_variance + prediction)
        represented_score = (a * mean - y) / d
        importance = (d / (2.0 * a**2)) / 0.35
        expected_loss = importance * (represented_score - target_score) ** 2
        expected_gradient = (
            2.0 * importance * (represented_score - target_score) * (a / d) * eta * 1.7
        )
        self.assertAlmostEqual(loss.item(), expected_loss, places=12)
        self.assertAlmostEqual(parameter.grad.item(), expected_gradient, places=12)

        # The old cumulative-variance substitution is deliberately separated
        # from the intended prior-variance formula by this nondegenerate y.
        old_mean = y + eta * (-y / forward_variance + prediction)
        old_score = (a * old_mean - y) / d
        old_loss = importance * (old_score - target_score) ** 2
        old_gradient = (
            2.0 * importance * (old_score - target_score) * (a / d) * eta * 1.7
        )
        self.assertGreater(abs(expected_loss - old_loss), 1.0e-4)
        self.assertGreater(abs(expected_gradient - old_gradient), 1.0e-4)

    def test_mixed_steps_use_code_dependent_callback(self):
        schedule = self.mod.snapshot_schedule(
            torch.tensor([[0.5], [0.25]], dtype=self.dtype),
            prior_variance=1.0,
            eta_min=0.1,
            a_min=0.1,
        )
        center = torch.zeros((2, 1), dtype=self.dtype)
        targets = self.targets(
            schedule,
            center,
            [1, 2],
            torch.zeros_like(center),
            torch.ones_like(center),
            [0.5, 0.5],
        )
        seen = []

        def callback(noisy, features, code):
            seen.append(code)
            return features * (code + 1.0)

        loss = self.mod.denoising_losses(
            callback, torch.ones((2, 1), dtype=self.dtype), targets, schedule
        )
        self.assertEqual(sorted(seen), [0, 1])
        self.assertTrue(torch.isfinite(loss).all())
        self.assertNotEqual(loss[0].item(), loss[1].item())

    def test_encoded_features_keep_gradient_and_targets_are_detached(self):
        schedule = self.schedule()
        encoded = torch.ones((1, 1), dtype=self.dtype, requires_grad=True)
        actor_weight = torch.ones((), dtype=self.dtype, requires_grad=True)
        teacher_center = torch.zeros((1, 1), dtype=self.dtype)
        teacher_noise = torch.zeros_like(teacher_center)
        diffusion_noise = torch.ones_like(teacher_center)
        probability = torch.ones((1,), dtype=self.dtype)
        targets = self.mod.make_denoising_targets(
            teacher_center,
            schedule,
            smoothing_std=1.0,
            teacher_noise=teacher_noise,
            timesteps=torch.tensor([1]),
            diffusion_noise=diffusion_noise,
            timestep_probabilities=probability,
        )
        loss = self.mod.denoising_losses(
            lambda noisy, features, code: actor_weight * features,
            encoded,
            targets,
            schedule,
        )
        loss.sum().backward()
        self.assertTrue(torch.allclose(loss, torch.tensor([0.5], dtype=self.dtype)))
        self.assertAlmostEqual(actor_weight.grad.item(), 0.5)
        self.assertAlmostEqual(encoded.grad.item(), 0.5)
        for tensor in (
            targets.noisy,
            targets.target_score,
            targets.code_steps,
            targets.importance_weight,
        ):
            self.assertIsNone(tensor.grad)
        self.assertFalse(targets.noisy.requires_grad)
        self.assertFalse(targets.target_score.requires_grad)
        self.assertFalse(targets.importance_weight.requires_grad)

    def test_encoder_head_captures_actor_and_feature_gradients(self):
        schedule = self.schedule()
        center = torch.zeros((1, 1), dtype=self.dtype)
        targets = self.targets(
            schedule,
            center,
            [1],
            torch.zeros_like(center),
            torch.ones_like(center),
            [1.0],
        )
        encoder = torch.nn.Linear(1, 1, bias=False, dtype=self.dtype)
        with torch.no_grad():
            encoder.weight.fill_(1.0)
        encoded = torch.ones((1, 1), dtype=self.dtype, requires_grad=True)
        loss = self.mod.denoising_losses(
            lambda noisy, features, code: encoder(features), encoded, targets, schedule
        )
        loss.sum().backward()
        self.assertAlmostEqual(loss.item(), 0.5)
        self.assertAlmostEqual(encoder.weight.grad.item(), 0.5)
        self.assertAlmostEqual(encoded.grad.item(), 0.5)

    def test_loss_sums_dimensions_and_restores_row_order(self):
        schedule = self.mod.snapshot_schedule(
            torch.tensor([[0.5, 0.5], [0.25, 0.25]], dtype=self.dtype),
            prior_variance=1.0,
            eta_min=0.1,
            a_min=0.1,
        )
        center = torch.zeros((2, 2), dtype=self.dtype)
        targets = self.mod.make_denoising_targets(
            center,
            schedule,
            smoothing_std=1.0,
            teacher_noise=torch.zeros_like(center),
            timesteps=torch.tensor([1, 2]),
            diffusion_noise=torch.zeros_like(center),
            timestep_probabilities=torch.tensor([0.25, 0.75], dtype=self.dtype),
        )
        # With zero diffusion noise, the selected p=.25 row has a fourfold
        # importance weight.  Two dimensions must sum, and mixed codes must
        # return to the caller's original row order.
        features = torch.tensor([[2.0], [3.0]], dtype=self.dtype)
        loss = self.mod.denoising_losses(
            lambda noisy, actor_features, code: actor_features.expand(-1, 2),
            features,
            targets,
            schedule,
        )
        self.assertEqual(tuple(loss.shape), (2,))
        self.assertTrue(
            torch.allclose(loss, torch.tensor([2.0, 3.0], dtype=self.dtype))
        )

    def test_validation_failures(self):
        with self.assertRaises(ValueError):
            self.mod.snapshot_schedule(
                torch.tensor([[0.2]], dtype=self.dtype),
                prior_variance=0,
                eta_min=0.1,
                a_min=0.1,
            )
        with self.assertRaises(ValueError):
            self.mod.snapshot_schedule(
                torch.tensor([[0.2]], dtype=self.dtype),
                prior_variance=float("inf"),
                eta_min=0.1,
                a_min=0.1,
            )
        with self.assertRaises(ValueError):
            self.mod.snapshot_schedule(
                torch.tensor([[float("nan")]], dtype=self.dtype),
                prior_variance=1,
                eta_min=0.1,
                a_min=0.1,
            )
        with self.assertRaises(ValueError):
            self.mod.snapshot_schedule(
                torch.tensor([[0.2]], dtype=self.dtype),
                prior_variance=1,
                eta_min=0.1,
                a_min=1.0,
            )
        with self.assertRaises(ValueError):
            self.mod.snapshot_schedule(
                torch.tensor([[0.05]], dtype=self.dtype),
                prior_variance=1,
                eta_min=0.1,
                a_min=0.1,
            )
        with self.assertRaises(ValueError):
            self.mod.snapshot_schedule(
                torch.tensor([[0.95]], dtype=self.dtype),
                prior_variance=1,
                eta_min=0.1,
                a_min=0.1,
            )
        with self.assertRaises(ValueError):
            self.mod.projected_teacher_latent(
                torch.zeros((1, 1), dtype=self.dtype),
                action_center=torch.zeros(1, dtype=self.dtype),
                action_half_range=torch.zeros(1, dtype=self.dtype),
                delta=0.1,
            )
        with self.assertRaises(ValueError):
            self.mod.projected_teacher_latent(
                torch.zeros((1, 1), dtype=self.dtype),
                action_center=torch.zeros(1, dtype=self.dtype),
                action_half_range=torch.ones(1, dtype=self.dtype),
                delta=1.0,
            )
        schedule = self.schedule()
        center = torch.zeros((1, 1), dtype=self.dtype)
        common = dict(
            latent_center=center,
            schedule=schedule,
            smoothing_std=1.0,
            teacher_noise=center,
            timesteps=torch.tensor([2]),
            diffusion_noise=center,
            timestep_probabilities=torch.ones(1, dtype=self.dtype),
        )
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(**common)
        common["timesteps"] = torch.tensor([1])
        common["smoothing_std"] = 0.0
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(**common)
        common["smoothing_std"] = 1.0
        common["timestep_probabilities"] = torch.tensor([0.5], dtype=self.dtype)
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(**common)
        common["timestep_probabilities"] = torch.tensor([0.0], dtype=self.dtype)
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(**common)
        common["timestep_probabilities"] = torch.tensor([1.0], dtype=self.dtype)
        common["teacher_noise"] = torch.full_like(center, float("inf"))
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(**common)
        invalid_schedule = self.mod.DenoisingSchedule(
            eta=torch.ones((1, 1), dtype=self.dtype),
            a=torch.ones((1, 1), dtype=self.dtype),
            variance=torch.ones((1, 1), dtype=self.dtype),
            cumulative_signal=torch.ones((1, 1), dtype=self.dtype),
            cumulative_variance=torch.zeros((1, 1), dtype=self.dtype),
            score_weight=torch.ones((1, 1), dtype=self.dtype),
            prior_variance=1.0,
        )
        common["teacher_noise"] = center
        common["schedule"] = invalid_schedule
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(**common)
        valid_targets = self.targets(
            schedule,
            center,
            [1],
            torch.zeros_like(center),
            torch.ones_like(center),
            [1.0],
        )
        with self.assertRaises(ValueError):
            self.mod.denoising_losses(
                lambda noisy, features, code: torch.zeros((2, 1), dtype=self.dtype),
                center,
                valid_targets,
                schedule,
            )
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(
                center,
                schedule,
                smoothing_std=1.0,
                teacher_noise=torch.zeros_like(center, requires_grad=True),
                timesteps=torch.tensor([1]),
                diffusion_noise=torch.zeros_like(center),
                timestep_probabilities=torch.ones(1, dtype=self.dtype),
            )
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(
                center,
                schedule,
                smoothing_std=1.0,
                teacher_noise=torch.zeros_like(center),
                timesteps=torch.tensor([1]),
                diffusion_noise=torch.zeros_like(center),
                timestep_probabilities=torch.ones(
                    1, dtype=self.dtype, requires_grad=True
                ),
            )

        with self.assertRaises(ValueError):
            self.mod.denoising_losses(
                lambda noisy, features, code: torch.zeros_like(noisy),
                center,
                replace(
                    valid_targets,
                    importance_weight=-torch.ones_like(valid_targets.importance_weight),
                ),
                schedule,
            )
        with self.assertRaises(ValueError):
            self.mod.denoising_losses(
                lambda noisy, features, code: torch.zeros_like(noisy),
                center,
                replace(
                    valid_targets, noisy=valid_targets.noisy.detach().requires_grad_()
                ),
                schedule,
            )
        with self.assertRaises(ValueError):
            self.mod._validate_schedule(
                replace(schedule, eta=schedule.eta.detach().requires_grad_())
            )
        schedule32 = self.mod.snapshot_schedule(
            torch.tensor([[0.5]], dtype=torch.float32),
            prior_variance=1.0,
            eta_min=0.1,
            a_min=0.1,
        )
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(
                center,
                schedule32,
                smoothing_std=1.0,
                teacher_noise=torch.zeros_like(center),
                timesteps=torch.tensor([1]),
                diffusion_noise=torch.ones_like(center),
                timestep_probabilities=torch.ones(1, dtype=self.dtype),
            )

        overflow_center = torch.full((1, 1), 3.0e38, dtype=torch.float32)
        with self.assertRaises(ValueError):
            self.mod.make_denoising_targets(
                overflow_center,
                schedule32,
                smoothing_std=1.0,
                teacher_noise=torch.zeros_like(overflow_center),
                timesteps=torch.tensor([1]),
                diffusion_noise=torch.full_like(overflow_center, 3.0e38),
                timestep_probabilities=torch.ones(1, dtype=torch.float32),
            )
        valid32 = self.mod.make_denoising_targets(
            torch.zeros((1, 1), dtype=torch.float32),
            schedule32,
            smoothing_std=1.0,
            teacher_noise=torch.zeros((1, 1), dtype=torch.float32),
            timesteps=torch.tensor([1]),
            diffusion_noise=torch.ones((1, 1), dtype=torch.float32),
            timestep_probabilities=torch.ones(1, dtype=torch.float32),
        )
        with self.assertRaises(ValueError):
            self.mod.denoising_losses(
                lambda noisy, features, code: torch.full_like(noisy, 1.0e30),
                torch.ones((1, 1), dtype=torch.float32),
                valid32,
                schedule32,
            )
        with self.assertRaises(ValueError):
            self.mod.denoising_losses(
                lambda noisy, features, code: torch.zeros_like(noisy),
                torch.ones((1, 1), dtype=torch.float32),
                valid_targets,
                schedule,
            )

    def test_rng_and_inputs_are_unchanged(self):
        schedule_source = torch.tensor([[0.5]], dtype=self.dtype)
        center = torch.zeros((1, 1), dtype=self.dtype)
        noise = torch.ones_like(center)
        state = torch.random.get_rng_state()
        schedule = self.mod.snapshot_schedule(
            schedule_source, prior_variance=1, eta_min=0.1, a_min=0.1
        )
        targets = self.targets(
            schedule, center, [1], torch.zeros_like(center), noise, [1.0]
        )
        self.mod.denoising_losses(
            lambda noisy, features, code: torch.zeros_like(noisy),
            center,
            targets,
            schedule,
        )
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(
            torch.equal(schedule_source, torch.tensor([[0.5]], dtype=self.dtype))
        )
        self.assertTrue(torch.equal(center, torch.zeros_like(center)))
        self.assertTrue(torch.equal(noise, torch.ones_like(noise)))

    def test_zero_gate_reduction_contract_is_caller_side(self):
        schedule = self.schedule()
        targets = self.targets(
            schedule,
            torch.zeros((2, 1), dtype=self.dtype),
            [1, 1],
            torch.zeros((2, 1), dtype=self.dtype),
            torch.ones((2, 1), dtype=self.dtype),
            [1.0],
        )
        per_row = self.mod.denoising_losses(
            lambda noisy, features, code: torch.zeros_like(noisy),
            torch.ones((2, 1), dtype=self.dtype),
            targets,
            schedule,
        )
        one_active = torch.tensor([1.0, 0.0], dtype=self.dtype)
        self.assertAlmostEqual((one_active * per_row).sum().item() / 2.0, 0.0625)
        zero_gate = torch.zeros_like(per_row)
        self.assertEqual((zero_gate * per_row).sum().item() / 2.0, 0.0)

    def test_zero_kd_mock_skips_teacher_callback_and_preserves_rng(self):
        state = torch.random.get_rng_state()

        def forbidden_teacher():
            raise AssertionError("teacher target was called for zero KD")

        def caller(lambda_value):
            if lambda_value == 0.0:
                return torch.tensor(0.0, dtype=self.dtype)
            return forbidden_teacher()

        result = caller(0.0)
        self.assertEqual(result.item(), 0.0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))


class GuidedKdConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[2]
        cls.mod = importlib.import_module("scaldp.supervision.config")

    def config(self):
        with (
            self.root / "configs/trudi/candidate_a_go2_stairs_kd.yaml"
        ).open() as stream:
            config = yaml.safe_load(stream)
        config["algorithm_profile"] = "canonical_reverse_base"
        return config

    def depth_config(self):
        config = self.config()
        config["task_id"] = "Unitree-Go2-Stairs-G1Cmd-Depth"
        config["contract"].update(
            actor_observation_dim=47,
            teacher_observation_dim=5093,
            observation_schema_version=2,
            teacher_kind="actor_camera",
            camera_shape=[1, 58, 87],
        )
        config["guided_distillation"]["teacher"].update(
            loader="go2_depth_ppo", observation_dim=5093
        )
        return config

    def test_existing_configs_default_to_mlp_loader(self):
        for name in ("candidate_a_go2_stairs_kd.yaml", "candidate_a_go2_mixed_kd.yaml"):
            with self.subTest(config=name):
                with (self.root / "configs/trudi" / name).open() as stream:
                    config = yaml.safe_load(stream)
                config["algorithm_profile"] = "canonical_reverse_base"
                self.assertEqual(
                    self.mod.parse_guided_settings(config).teacher.loader, "ppo_mlp"
                )

    def test_depth_loader_accepts_schema_two_contract(self):
        settings = self.mod.parse_guided_settings(self.depth_config())
        self.assertEqual(settings.teacher.loader, "go2_depth_ppo")
        self.assertEqual(settings.teacher.observation_dim, 5093)

    def test_depth_loader_refuses_inconsistent_contracts(self):
        cases = (
            (
                "unknown loader",
                lambda c: c["guided_distillation"]["teacher"].update(loader="other"),
            ),
            (
                "routed",
                lambda c: c["guided_distillation"]["teacher"].update(
                    manifest="x", families=["stairs", "rough"]
                ),
            ),
            ("non-depth task", lambda c: c.update(task_id="Unitree-Go2-Stairs-G1Cmd")),
            ("schema 1", lambda c: c["contract"].update(observation_schema_version=1)),
            (
                "wrong teacher kind",
                lambda c: c["contract"].update(teacher_kind="actor"),
            ),
            (
                "dimension mismatch",
                lambda c: c["guided_distillation"]["teacher"].update(
                    observation_dim=234
                ),
            ),
        )
        for name, mutate in cases:
            with self.subTest(case=name):
                config = self.depth_config()
                mutate(config)
                with self.assertRaises(ValueError):
                    self.mod.parse_guided_settings(config)

    def test_zero_lambda_depth_loader_is_inactive(self):
        config = self.depth_config()
        config["guided_distillation"]["lambda"] = 0.0
        settings = self.mod.parse_guided_settings(config)
        self.assertEqual(settings.teacher.loader, "go2_depth_ppo")
        self.assertFalse(settings.active)

    def test_config_module_imports_without_torch(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import scaldp.supervision.config; assert 'torch' not in sys.modules",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class TeacherGateLoaderTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[2]
    task_id = "Unitree-Go2-Stairs-G1Cmd-Depth"
    digest = "cc6ec8a777603785596b1c055283385bf781e3e663306c15aa863821d99b3cd2"

    def settings(self, loader):
        from scaldp.config import load_config
        from scaldp.supervision.config import parse_guided_settings

        config = load_config(
            self.root / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
        )
        teacher = config["guided_distillation"]["teacher"]
        if loader is None:
            teacher.pop("loader", None)
        else:
            teacher["loader"] = loader
        teacher.update(path="synthetic-teacher.pt", sha256=self.digest)
        return parse_guided_settings(config)

    def test_depth_loader_dispatches_with_task_and_pin(self):
        from unittest.mock import patch

        from scaldp.supervision.guided_kd import TeacherGate

        teacher = torch.nn.Identity()
        teacher.normalization = {"kind": "depth"}
        with (
            patch("scaldp.supervision.guided_kd.sha256", return_value=self.digest),
            patch(
                "scaldp.supervision.depth_teacher.load_depth_ppo_teacher",
                return_value=teacher,
            ) as depth_loader,
            patch("scaldp.supervision.ppo.load_ppo_teacher") as mlp_loader,
        ):
            gate = TeacherGate(
                self.settings("go2_depth_ppo"),
                task_id=self.task_id,
                terrain_family="stairs",
                teacher_observation_dim=5093,
                device="cpu",
            )
        depth_loader.assert_called_once_with(
            "synthetic-teacher.pt",
            self.digest,
            task_id=self.task_id,
            device=torch.device("cpu"),
        )
        mlp_loader.assert_not_called()
        self.assertIs(gate.teacher, teacher)
        self.assertEqual(gate.teacher_normalization, teacher.normalization)

    def test_default_loader_keeps_the_mlp_path(self):
        from unittest.mock import patch

        from scaldp.supervision.guided_kd import TeacherGate

        teacher = torch.nn.Identity()
        with (
            patch("scaldp.supervision.guided_kd.sha256", return_value=self.digest),
            patch(
                "scaldp.supervision.ppo.load_ppo_teacher", return_value=teacher
            ) as mlp_loader,
            patch(
                "scaldp.supervision.depth_teacher.load_depth_ppo_teacher"
            ) as depth_loader,
        ):
            gate = TeacherGate(
                self.settings(None),
                task_id=self.task_id,
                terrain_family="stairs",
                teacher_observation_dim=5093,
                device="cpu",
            )
        mlp_loader.assert_called_once_with(
            "synthetic-teacher.pt", "cpu", expected_contract=(5093, 12)
        )
        depth_loader.assert_not_called()
        self.assertIs(gate.teacher, teacher)
        self.assertIsNone(gate.teacher_normalization)


if __name__ == "__main__":
    unittest.main()
