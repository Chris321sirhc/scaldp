"""Candidate A integration gates (hub H-E21, ADR "Ratify Candidate A", 2026-09-23).

One test class per gate the ratification ADR lists:

* `ZeroLambdaIsBaseTests`       -- bit-exact lambda = 0 against Base (loss, gradients, RNG)
* `IsolatedTeacherRngTests`     -- KD randomness never touches the global stream
* `KdGradientReachesPsiTests`   -- the KD gradient reaches the score network only
* `GateGTests`                  -- gate G's four checks fail closed (the teacher-walks
                                   smoke is `scripts/candidate_a_teacher_walks.py`,
                                   run here when SCALDP_SIM_SMOKE=1 and CUDA exist)
* `SnapshotMarginTests`         -- snapshot_schedule fails closed outside A1
* `DiagnosticsTests`            -- section 12.7 diagnostics incl. post-clip shares
* `EndToEndSmokeTests`          -- the launcher trains, evaluates and checkpoints on
                                   Ant-Flat (SCALDP_SIM_SMOKE=1 and CUDA)
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

import yaml

from scaldp.trainers.base import create_base_trainer
from scaldp.config import load_config
from scaldp.supervision.guided_kd import (
    GuidedKdLoss,
    TeacherGate,
    TeacherGateError,
    resolve_guided_config,
)
from scaldp.supervision.config import parse_guided_settings
from scaldp.trainers.storage.rollout import GuidedKdRolloutStorage, RolloutStorage
from scaldp.runs.telemetry import split_metric_namespaces

ROOT = Path(__file__).resolve().parents[2]
KD_CONFIG = ROOT / "configs/trudi/candidate_a_ant_flat_kd.yaml"
ZERO_CONFIG = ROOT / "configs/trudi/candidate_a_ant_flat_zero_kd.yaml"
BASE_CONFIG = ROOT / "configs/trudi/ant_flat_vs_ppo.yaml"
JOINTS = [
    "hip_1",
    "ankle_1",
    "hip_2",
    "ankle_2",
    "hip_3",
    "ankle_3",
    "hip_4",
    "ankle_4",
]
NUM_ENVS = 6
STEPS = 4


def write_teacher(
    path: Path, *, observation_dim: int = 48, action_dim: int = 8, seed: int = 3
) -> Path:
    """A tiny rsl_rl-layout PPO actor: mlp 48 -> 16 -> 8, std_param, normalizer."""
    generator = torch.Generator().manual_seed(seed)
    state = {
        "mlp.0.weight": torch.randn(16, observation_dim, generator=generator) * 0.2,
        "mlp.0.bias": torch.zeros(16),
        "mlp.2.weight": torch.randn(action_dim, 16, generator=generator) * 0.2,
        "mlp.2.bias": torch.zeros(action_dim),
        "distribution.std_param": torch.full((action_dim,), 0.1),
    }
    torch.save({"actor_state_dict": state, "iter": 1}, path)
    return path


def small(config: dict) -> dict:
    config = copy.deepcopy(config)
    config["training"].update(rollout_steps=STEPS, epochs=2, minibatches=2)
    config["network"].update(actor_width=32, critic_width=32, auxiliary_feature_dim=16)
    config["seed"] = 11
    return config


def kd_config(teacher: Path | None, *, lambda_: float = 1.0, **block) -> dict:
    config = small(load_config(ZERO_CONFIG if lambda_ == 0.0 else KD_CONFIG))
    config["guided_distillation"]["lambda"] = lambda_
    config["guided_distillation"].update(block)
    if teacher is None:
        # Trainer-only fixtures: the trainer never reads the teacher file (the runner
        # does), so sigma_E is set directly instead of resolved from a checkpoint.
        config["guided_distillation"]["smoothing_std"] = 0.1
        config["guided_distillation"]["evaluation"]["teacher_action_distance"] = False
        parse_guided_settings(config)
    else:
        resolve_guided_config(config, teacher)
    return config


def fill(trainer, *, seed: int = 5, teacher_scale: float = 0.8) -> None:
    generator = torch.Generator().manual_seed(seed)
    guided = getattr(trainer, "guided_kd", None) is not None
    for step in range(STEPS):
        obs = torch.randn(NUM_ENVS, 48, generator=generator)
        nxt = torch.randn(NUM_ENVS, 48, generator=generator)
        teacher = torch.randn(NUM_ENVS, 8, generator=generator) * teacher_scale
        kwargs = {}
        if guided:
            kwargs["guided_kd_columns"] = {
                "teacher_actions": teacher,
                "teacher_valid": torch.ones(NUM_ENVS, dtype=torch.bool),
            }
        trainer.add_transition(
            obs,
            obs,
            nxt,
            nxt,
            torch.rand(NUM_ENVS, 8, generator=generator) * 2 - 1,
            torch.randn(NUM_ENVS, generator=generator),
            torch.zeros(NUM_ENVS, dtype=torch.bool),
            torch.tensor([step == STEPS - 1] * NUM_ENVS),
            torch.zeros(NUM_ENVS),
            torch.zeros(NUM_ENVS),
            torch.full((NUM_ENVS,), step, dtype=torch.long),
            **kwargs,
        )


def build(config: dict, init_seed: int = 101):
    torch.manual_seed(init_seed)
    return create_base_trainer(config, NUM_ENVS, "cpu")


def record_steps(trainer) -> tuple[list[list[torch.Tensor]], list[torch.Tensor]]:
    """Wrap the actor optimizer to capture every applied (post-clip) gradient and loss."""
    grads: list[list[torch.Tensor]] = []
    losses: list[torch.Tensor] = []
    original_step = trainer.actor_optimizer.step
    original_loss = trainer.objective

    def step(*args, **kwargs):
        grads.append(
            [
                p.grad.detach().clone() if p.grad is not None else None
                for p in trainer.actor.parameters()
            ]
        )
        return original_step(*args, **kwargs)

    def loss(*args, **kwargs):
        result = original_loss(*args, **kwargs)
        losses.append(result.loss.detach().clone())
        return result

    trainer.actor_optimizer.step = step
    trainer.objective = loss
    return grads, losses


class ZeroLambdaIsBaseTests(unittest.TestCase):
    def test_lambda_zero_reproduces_base_loss_gradients_and_rng(self) -> None:
        base_config = small(load_config(BASE_CONFIG))
        zero_config = kd_config(None, lambda_=0.0, diagnostics_every=1)
        base, zero = build(base_config), build(zero_config)
        self.assertIsNone(zero.guided_kd)
        self.assertIs(type(zero.storage), RolloutStorage)
        fill(base), fill(zero)
        base_grads, base_losses = record_steps(base)
        zero_grads, zero_losses = record_steps(zero)
        torch.manual_seed(77)
        base_metrics = base.update()
        base_rng = torch.get_rng_state()
        torch.manual_seed(77)
        zero_metrics = zero.update()
        zero_rng = torch.get_rng_state()

        self.assertTrue(torch.equal(base_rng, zero_rng), "global RNG stream diverged")
        self.assertGreater(len(base_losses), 0)
        self.assertEqual(len(base_losses), len(zero_losses))
        for left, right in zip(base_losses, zero_losses):
            self.assertTrue(
                torch.equal(left, right), "Base loss is not bit-exact at lambda = 0"
            )
        for step_left, step_right in zip(base_grads, zero_grads):
            for left, right in zip(step_left, step_right):
                if left is None or right is None:
                    self.assertIs(left, right)
                else:
                    self.assertTrue(
                        torch.equal(left, right),
                        "gradient is not bit-exact at lambda = 0",
                    )
        for (name, left), right in zip(
            base.actor.state_dict().items(), zero.actor.state_dict().values()
        ):
            self.assertTrue(torch.equal(left, right), name)
        for left, right in zip(
            base.critic.state_dict().values(), zero.critic.state_dict().values()
        ):
            self.assertTrue(torch.equal(left, right))
        for key, value in base_metrics.items():
            same = value == zero_metrics[key] or (
                value != value and zero_metrics[key] != zero_metrics[key]
            )
            self.assertTrue(same, key)
        # The zero-KD arm adds diagnostics and nothing else; none of them is KD.
        extra = set(zero_metrics) - set(base_metrics)
        self.assertTrue(extra and all(key.startswith("guided_kd/") for key in extra))
        self.assertFalse(any(key.startswith("guided_kd/grad/kd") for key in extra))
        self.assertNotIn("guided_kd", zero.checkpoint_payload())

    def test_columns_are_refused_at_lambda_zero(self) -> None:
        zero = build(kd_config(None, lambda_=0.0))
        with self.assertRaisesRegex(RuntimeError, "guided_kd_columns"):
            zero.add_transition(
                *[torch.zeros(NUM_ENVS, 48)] * 4,
                torch.zeros(NUM_ENVS, 8),
                torch.zeros(NUM_ENVS),
                torch.zeros(NUM_ENVS, dtype=torch.bool),
                torch.zeros(NUM_ENVS, dtype=torch.bool),
                torch.zeros(NUM_ENVS),
                torch.zeros(NUM_ENVS),
                torch.zeros(NUM_ENVS, dtype=torch.long),
                guided_kd_columns={"teacher_actions": torch.zeros(NUM_ENVS, 8)},
            )

    def test_overlays_differ_only_in_lambda(self) -> None:
        kd = yaml.safe_load(KD_CONFIG.read_text())
        zero = yaml.safe_load(ZERO_CONFIG.read_text())
        self.assertEqual(kd["guided_distillation"].pop("lambda"), 0.1)
        self.assertEqual(zero["guided_distillation"].pop("lambda"), 0.0)
        self.assertEqual(kd, zero)
        base = yaml.safe_load(BASE_CONFIG.read_text())
        kd.pop("guided_distillation")
        self.assertEqual(
            kd,
            base,
            "the KD overlay must be the preregistered Base Ant-Flat run plus the block",
        )


class IsolatedTeacherRngTests(unittest.TestCase):
    def test_kd_draws_leave_the_global_stream_and_the_base_chain_alone(self) -> None:
        zero = build(kd_config(None, lambda_=0.0))
        kd = build(kd_config(None, lambda_=1.0))
        self.assertIs(type(kd.storage), GuidedKdRolloutStorage)
        fill(zero), fill(kd)
        _, zero_losses = record_steps(zero)
        _, kd_losses = record_steps(kd)
        torch.manual_seed(5)
        zero.update()
        zero_rng = torch.get_rng_state()
        torch.manual_seed(5)
        kd.update()
        kd_rng = torch.get_rng_state()
        # Same parameters and same global state -> the first Base chain is identical;
        # the KD term is added after it, from its own generator.
        self.assertTrue(zero_losses and kd_losses)
        self.assertTrue(torch.equal(zero_losses[0], kd_losses[0]))
        self.assertTrue(
            torch.equal(zero_rng, kd_rng), "KD consumed the global RNG stream"
        )

    def test_kd_stream_is_seeded_and_checkpointed(self) -> None:
        first, second = build(kd_config(None)), build(kd_config(None))
        self.assertTrue(
            torch.equal(
                first.guided_kd.generator.get_state(),
                second.guided_kd.generator.get_state(),
            )
        )
        other = build(kd_config(None, kd_seed_offset=13))
        self.assertFalse(
            torch.equal(
                first.guided_kd.generator.get_state(),
                other.guided_kd.generator.get_state(),
            )
        )
        fill(first)
        first.update()
        payload = first.checkpoint_payload()
        restored = build(kd_config(None))
        fill(restored)
        restored.load_checkpoint_payload(payload)
        self.assertTrue(
            torch.equal(
                first.guided_kd.generator.get_state(),
                restored.guided_kd.generator.get_state(),
            )
        )


class KdGradientReachesPsiTests(unittest.TestCase):
    def _kd(self, trainer, violated=None, valid=None):
        generator = torch.Generator().manual_seed(9)
        features = torch.randn(8, 48, generator=generator)
        teacher = torch.randn(8, 8, generator=generator) * 0.8
        violated = torch.zeros(8, dtype=torch.bool) if violated is None else violated
        valid = torch.ones(8, dtype=torch.bool) if valid is None else valid
        return trainer.guided_kd(trainer.actor, features, teacher, valid, violated)

    def test_gradient_reaches_score_network_only(self) -> None:
        trainer = build(kd_config(None))
        loss, _ = self._kd(trainer)
        named = list(trainer.actor.named_parameters())
        grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
        reached = {
            name
            for (name, _), grad in zip(named, grads)
            if grad is not None and bool(grad.abs().sum() > 0)
        }
        self.assertTrue(reached)
        self.assertTrue(
            all(name.startswith("forward_score.") for name in reached), reached
        )
        for name in ("raw_friction", "log_temperature", "log_lagrangian"):
            grad = dict(zip([n for n, _ in named], grads))[name]
            self.assertTrue(grad is None or bool((grad == 0).all()), name)
        critic_grads = torch.autograd.grad(
            loss, list(trainer.critic.parameters()), allow_unused=True
        )
        self.assertTrue(all(grad is None for grad in critic_grads))
        # The frozen reference cannot receive any gradient at all.
        self.assertFalse(
            any(p.requires_grad for p in trainer.reference_actor.parameters())
        )

    def test_violating_and_invalid_rows_get_no_kd(self) -> None:
        trainer = build(kd_config(None))
        full, _ = self._kd(trainer)
        trainer.guided_kd.generator.manual_seed(1)
        blocked, metrics = self._kd(trainer, violated=torch.ones(8, dtype=torch.bool))
        self.assertEqual(float(blocked.detach()), 0.0)
        self.assertEqual(metrics["guided_kd/active_fraction"], 0.0)
        trainer.guided_kd.generator.manual_seed(1)
        invalid, _ = self._kd(trainer, valid=torch.zeros(8, dtype=torch.bool))
        self.assertEqual(float(invalid.detach()), 0.0)
        self.assertGreater(float(full.detach()), 0.0)

    def test_loss_is_lambda_times_the_full_batch_mean_of_the_core(self) -> None:
        from scaldp.supervision.denoising_targets import (
            denoising_losses,
            make_denoising_targets,
            projected_teacher_latent,
        )

        trainer = build(kd_config(None, lambda_=0.25))
        kd = trainer.guided_kd
        state = kd.generator.get_state()
        violated = torch.tensor([False, True] * 4)
        loss, _ = self._kd(trainer, violated=violated)
        kd.generator.set_state(state)
        generator = torch.Generator().manual_seed(9)
        features = torch.randn(8, 48, generator=generator)
        teacher = torch.randn(8, 8, generator=generator) * 0.8
        schedule = kd.snapshot(trainer.actor)
        center, _ = projected_teacher_latent(
            teacher,
            action_center=trainer.actor.action_b,
            action_half_range=trainer.actor.action_c,
            delta=0.02,
        )
        steps = torch.randint(1, 9, (8,), generator=kd.generator)
        teacher_noise = torch.randn(center.shape, generator=kd.generator)
        diffusion_noise = torch.randn(center.shape, generator=kd.generator)
        targets = make_denoising_targets(
            center,
            schedule,
            smoothing_std=0.1,
            teacher_noise=teacher_noise,
            timesteps=steps,
            diffusion_noise=diffusion_noise,
            timestep_probabilities=torch.full((8,), 0.125),
        )
        rows = denoising_losses(
            lambda y, h, n: trainer.actor.forward_score(y, h, n),
            features,
            targets,
            schedule,
        )
        expected = 0.25 * ((~violated).float() * rows).sum() / 8
        self.assertTrue(torch.allclose(loss, expected, rtol=0, atol=1e-6))


class GateGTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.teacher = write_teacher(Path(self.tmp.name) / "teacher.pt")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _gate(self, config: dict, **overrides) -> TeacherGate:
        kwargs = dict(
            task_id="Ant-Flat",
            terrain_family="flat",
            actor_observation_dim=48,
            device="cpu",
        )
        kwargs.update(overrides)
        return TeacherGate(parse_guided_settings(config), **kwargs)

    def test_resolution_pins_sha_and_resolves_sigma_rule(self) -> None:
        config = kd_config(self.teacher)
        block = config["guided_distillation"]
        self.assertEqual(len(block["teacher"]["sha256"]), 64)
        self.assertAlmostEqual(block["smoothing_std"], 0.1, places=6)
        self.assertEqual(block["smoothing_std_source"]["rule"], "teacher_std_centre")
        stale = kd_config(self.teacher)
        stale["guided_distillation"]["teacher"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
            resolve_guided_config(stale, None)

    def test_observation_contract(self) -> None:
        config = kd_config(self.teacher)
        with self.assertRaisesRegex(TeacherGateError, "observation contract"):
            self._gate(config, actor_observation_dim=47)
        wrong = kd_config(
            write_teacher(Path(self.tmp.name) / "wide.pt", observation_dim=50)
        )
        with self.assertRaisesRegex(ValueError, "teacher contract"):
            self._gate(wrong)
        tampered = kd_config(self.teacher)
        write_teacher(self.teacher, seed=4)  # same path, new bytes
        with self.assertRaisesRegex(TeacherGateError, "sha256"):
            self._gate(tampered)

    def test_action_dimension_order_and_units(self) -> None:
        gate = self._gate(kd_config(self.teacher))

        class Term:
            def __init__(self, names, scale=1.0, offset=0.0):
                self._target_names, self.scale, self.offset = names, scale, offset

        class Manager:
            total_action_dim = 8

            def __init__(self, term):
                self.term = term

            def get_term(self, name):
                if name != "joint_effort":
                    raise KeyError(name)
                return self.term

        class Env:
            def __init__(self, term):
                self.action_manager = Manager(term)

        self.assertEqual(
            gate.validate_environment(Env(Term(list(JOINTS))))["joint_order"], JOINTS
        )
        with self.assertRaisesRegex(TeacherGateError, "joint order"):
            gate.validate_environment(Env(Term(list(reversed(JOINTS)))))
        with self.assertRaisesRegex(TeacherGateError, "scale"):
            gate.validate_environment(Env(Term(list(JOINTS), scale=2.0)))
        with self.assertRaisesRegex(TeacherGateError, "offset"):
            gate.validate_environment(Env(Term(list(JOINTS), offset=0.1)))
        env = Env(Term(list(JOINTS)))
        env.action_manager.total_action_dim = 9
        with self.assertRaisesRegex(TeacherGateError, "coordinates"):
            gate.validate_environment(env)

    def test_finite_values_and_routing_per_sample(self) -> None:
        gate = self._gate(kd_config(self.teacher))
        observation = torch.randn(5, 48)
        self.assertEqual(tuple(gate.query(observation).shape), (5, 8))
        broken = observation.clone()
        broken[2, 7] = float("nan")
        with self.assertRaisesRegex(TeacherGateError, "non-finite observation"):
            gate.query(broken)
        with self.assertRaisesRegex(TeacherGateError, "contract"):
            gate.query(torch.randn(5, 47))
        with self.assertRaisesRegex(TeacherGateError, "route"):
            gate.query(observation, route_labels=torch.tensor([0, 0, 1, 0, 0]))
        with torch.no_grad():
            gate.teacher.mlp[-1].bias[3] = float("inf")
        with self.assertRaisesRegex(TeacherGateError, "non-finite teacher"):
            gate.query(observation)

    def test_routing_family_and_config_contract(self) -> None:
        config = kd_config(self.teacher)
        with self.assertRaisesRegex(TeacherGateError, "family"):
            self._gate(config, terrain_family="stairs")
        bad = copy.deepcopy(config)
        bad["guided_distillation"]["teacher"]["joint_order"] = list(reversed(JOINTS))
        with self.assertRaisesRegex(ValueError, "joint_order disagrees"):
            parse_guided_settings(bad)
        bad = copy.deepcopy(config)
        bad["algorithm_profile"] = "forward_trajectory_kl_base"
        with self.assertRaisesRegex(
            ValueError,
            "algorithm_profile forward_trajectory_kl_base.*guided_distillation.lambda",
        ):
            parse_guided_settings(bad)
        bad = copy.deepcopy(config)
        bad["training"]["diagnostic_value_heads"] = True
        with self.assertRaisesRegex(ValueError, "diagnostic_value_heads"):
            parse_guided_settings(bad)

    @unittest.skipUnless(
        os.environ.get("SCALDP_SIM_SMOKE") == "1" and torch.cuda.is_available(),
        "simulator smoke: set SCALDP_SIM_SMOKE=1 on a CUDA host",
    )
    def test_teacher_walks_through_the_trudi_env_wrapper(self) -> None:
        teacher = os.environ["SCALDP_ANT_TEACHER"]
        output = Path(self.tmp.name) / "walks.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/candidate_a_teacher_walks.py"),
                "--teacher",
                teacher,
                "--episodes",
                "32",
                "--output",
                str(output),
            ],
            check=True,
            cwd=ROOT,
        )
        report = yaml.safe_load(output.read_text())
        self.assertTrue(report["passed"])


class SnapshotMarginTests(unittest.TestCase):
    def _run_with_friction(self, friction: float):
        trainer = build(kd_config(None))
        with torch.no_grad():
            trainer.actor.raw_friction.fill_(
                float(torch.log(torch.expm1(torch.tensor(friction))))
            )
        fill(trainer)
        return trainer

    def test_eta_above_the_a_margin_fails_closed(self) -> None:
        # eta_max = 0.125 * 0.99984 / friction must stay <= (1 - 0.5) * 6.25.
        trainer = self._run_with_friction(0.03)
        before = copy.deepcopy(trainer.actor.state_dict())
        with self.assertRaisesRegex(ValueError, "margins"):
            trainer.update()
        for key, value in before.items():
            self.assertTrue(torch.equal(value, trainer.actor.state_dict()[key]), key)

    def test_eta_below_eta_min_fails_closed(self) -> None:
        # eta_min_live = 0.125 * 0.0384 / friction must stay >= 1e-4.
        with self.assertRaisesRegex(ValueError, "margins"):
            self._run_with_friction(60.0).update()

    def test_inside_the_margins_trains(self) -> None:
        metrics = self._run_with_friction(0.2).update()
        self.assertGreaterEqual(metrics["guided_kd/a_min_live"], 0.5)


class DiagnosticsTests(unittest.TestCase):
    def test_gradient_split_rebuilds_the_applied_step(self) -> None:
        trainer = build(kd_config(None, lambda_=1.0, diagnostics_every=1))
        fill(trainer)
        metrics = trainer.update()
        shares = [
            metrics[f"guided_kd/grad/{name}_share_postclip"]
            for name in ("q", "entropy", "kl", "duals", "kd")
        ]
        self.assertAlmostEqual(sum(shares), 1.0, places=4)
        self.assertLess(metrics["guided_kd/grad/split_residual_relative"], 1e-4)
        total = metrics["guided_kd/grad/total_norm_preclip"]
        max_norm = trainer.config["training"]["max_grad_norm"]
        self.assertAlmostEqual(
            metrics["guided_kd/grad/total_norm_postclip"],
            min(total, max_norm),
            places=4,
        )
        self.assertAlmostEqual(
            metrics["guided_kd/grad/kd_norm_postclip"],
            metrics["guided_kd/grad/clip_coefficient"]
            * metrics["guided_kd/grad/kd_norm_preclip"],
            places=6,
        )
        for key in (
            "guided_kd/grad/cosine_q_kd",
            "guided_kd/grad/cancellation_ratio",
            "guided_kd/grad/clipped_fraction",
            "guided_kd/dual/log_alpha_step_abs",
            "guided_kd/dual/log_beta_step_abs",
            "guided_kd/ell_a_active_mean",
            "guided_kd/ell_a_unmasked_mean",
            "guided_kd/score_sq_error_unweighted_mean",
            "guided_kd/valid_fraction",
            "guided_kd/active_fraction",
            "guided_kd/violating_fraction",
            "guided_kd/projection_fraction",
        ):
            self.assertIn(key, metrics)
        self.assertTrue(
            any(key.startswith("guided_kd/ell_a_by_timestep/r") for key in metrics)
        )
        self.assertTrue(
            any(
                key.startswith("guided_kd/grad/layer/forward_score.") for key in metrics
            )
        )
        _, diag = split_metric_namespaces(metrics)
        self.assertTrue(
            all(key in diag for key in metrics if key.startswith("guided_kd/"))
        )

    def test_off_cadence_updates_skip_the_split(self) -> None:
        trainer = build(kd_config(None, lambda_=1.0, diagnostics_every=2))
        fill(trainer)
        trainer.update()
        fill(trainer)
        metrics = trainer.update()
        self.assertNotIn("guided_kd/grad/kd_norm_preclip", metrics)
        self.assertIn("guided_kd/ell_a_active_mean", metrics)


@unittest.skipUnless(
    os.environ.get("SCALDP_SIM_SMOKE") == "1" and torch.cuda.is_available(),
    "simulator smoke: set SCALDP_SIM_SMOKE=1 on a CUDA host",
)
class EndToEndSmokeTests(unittest.TestCase):
    def test_launcher_trains_evaluates_and_checkpoints_on_ant_flat(self) -> None:
        teacher = os.environ["SCALDP_ANT_TEACHER"]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/train_trudi_mjlab.py"),
                    "Ant-Flat",
                    "--config",
                    str(ROOT / "configs/trudi/candidate_a_ant_flat_smoke.yaml"),
                    "--teacher",
                    teacher,
                    "--num-envs",
                    "256",
                    "--run-dir",
                    str(run_dir),
                    "--no-fix-evaluation-terrain",
                    "--no-twist-metrics",
                    "--video-every-n-evaluations",
                    "0",
                ],
                check=True,
                cwd=ROOT,
            )
            reports = sorted(run_dir.glob("evaluation_*.json"))
            self.assertTrue(reports)
            report = yaml.safe_load(reports[-1].read_text())
            self.assertIn("teacher_action_distance_mean", report)
            self.assertEqual(report["sde_evaluation"]["sampler"], "sde")
            self.assertEqual(report["sampler"], "ode")
            self.assertTrue((run_dir / "model_final.pt").exists())


if __name__ == "__main__":
    unittest.main()
