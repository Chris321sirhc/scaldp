"""H-E47 eta bound (hub ADR 2026-09-30, "Candidate A: clamp eta inside the actor at a_min 0.8").

* `BoundOffTests`        -- no settings: `_coefficients` is the unbounded formula, bit for bit
* `BoundOnTests`         -- both bounds hold; the log-prob uses the clamped std
* `SnapshotGuardTests`   -- a clamped actor passes `snapshot_schedule`; an unclamped one still raises
* `WholeKdStepTests`     -- a forced large eta goes through a full KD update without the guard firing
* `ConfigTests`          -- config validation, the guard-consistency check, the shipped Go2 pair
* `CheckpointTests`      -- a checkpoint written without the keys still loads
* `TelemetryTests`       -- the `eta_bound/` keys, emitted on bounded runs only, routed to diag/
"""

from __future__ import annotations

import copy
import math
import unittest
from pathlib import Path

try:
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from torch.nn import functional as F

from scaldp.config import load_config, validate_config
from scaldp.policies.diffusion import DiffusionActor, resolve_eta_bounds
from scaldp.runs.telemetry import public_update_key
from scaldp.supervision.denoising_targets import snapshot_schedule
from scaldp.supervision.config import parse_guided_settings
from scaldp.runs.telemetry import split_metric_namespaces

from .test_trudi_candidate_a import build, fill, kd_config

ROOT = Path(__file__).resolve().parents[2]
GO2_PAIR = (
    ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml",
    ROOT / "configs/trudi/candidate_a_go2_mixed_zero_kd.yaml",
)
PRIOR = 2.5**2
FRACTION = 0.2  # 1 - a_min at a_min 0.8
ETA_MIN = 1.0e-4
UPPER = FRACTION * PRIOR  # 1.25


def actor(**kwargs) -> DiffusionActor:
    torch.manual_seed(0)
    return DiffusionActor(5, 4, width=16, layers=1, **kwargs)


def force_friction(model: DiffusionActor, values: list[float]) -> None:
    """Set softplus(raw_friction) to ``values``; small friction means large eta."""
    with torch.no_grad():
        target = torch.tensor(values, dtype=model.raw_friction.dtype)
        model.raw_friction.copy_(torch.log(torch.expm1(target)))


class BoundOffTests(unittest.TestCase):
    def test_coefficients_are_the_unbounded_formula_bit_for_bit(self) -> None:
        model = actor()
        self.assertIsNone(model.eta_bounds)
        force_friction(model, [1e-3, 0.05, 1.0, 50.0])
        for step in range(model.steps):
            eta, std = model._coefficients(step)
            expected = (
                model.base_dt * model.dt_factors[step] / F.softplus(model.raw_friction)
            )
            self.assertTrue(torch.equal(eta, expected))
            self.assertTrue(torch.equal(std, torch.sqrt(2.0 * expected)))

    def test_explicit_none_equals_the_default_and_emits_no_telemetry(self) -> None:
        default, explicit = actor(), actor(eta_max_fraction=None, eta_min=None)
        observation = torch.randn(3, 5)
        a = default.sample(observation, generator=torch.Generator().manual_seed(1))
        b = explicit.sample(observation, generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(default.eta_bound_metrics(), {})


class BoundOnTests(unittest.TestCase):
    def test_eta_stays_inside_both_bounds(self) -> None:
        model = actor(eta_max_fraction=FRACTION, eta_min=ETA_MIN)
        # Friction 1e-3 pushes eta near 125 on step 0; friction 1e4 pushes it below 1e-4.
        force_friction(model, [1e-3, 1e4, 1.0, 0.05])
        for step in range(model.steps):
            eta, std = model._coefficients(step)
            self.assertTrue(bool((eta <= UPPER).all()), step)
            self.assertTrue(bool((eta >= ETA_MIN * (1 - 1e-6)).all()), step)
            self.assertTrue(torch.equal(std, torch.sqrt(2.0 * eta)))
        eta0 = model._coefficients(0)[0].detach()
        self.assertEqual(float(eta0[0]), UPPER)
        self.assertAlmostEqual(float(eta0[1]), ETA_MIN, delta=1e-10)

    def test_log_prob_uses_the_clamped_std(self) -> None:
        model = actor(eta_max_fraction=FRACTION, eta_min=ETA_MIN)
        force_friction(model, [1e-3, 1e-3, 1e-3, 1e-3])
        latent, following, observation = (
            torch.randn(3, 4),
            torch.randn(3, 4),
            torch.randn(3, 5),
        )
        got = model.transition_log_prob(following, latent, observation, 0)
        mean = model.transition_mean(latent, observation, 0)
        clamped_std = torch.full((4,), math.sqrt(2.0 * UPPER))
        expected = (
            torch.distributions.Normal(mean, clamped_std).log_prob(following).sum(-1)
        )
        torch.testing.assert_close(got, expected)
        unclamped = model.unclamped_eta()[0]
        self.assertTrue(bool((unclamped > 100.0).all()))

    def test_one_sided_or_out_of_range_settings_are_refused(self) -> None:
        for fraction, minimum in (
            (0.2, None),
            (None, 1e-4),
            (0.0, 1e-4),
            (1.0, 1e-4),
            (0.2, 0.0),
            (0.2, 2.0),
        ):
            with self.subTest(fraction=fraction, minimum=minimum):
                with self.assertRaises(ValueError):
                    resolve_eta_bounds(fraction, minimum, 2.5)

    def test_the_friction_gradient_stops_on_clamped_entries_only(self) -> None:
        model = actor(eta_max_fraction=FRACTION, eta_min=ETA_MIN)
        force_friction(model, [1e-3, 1.0, 1.0, 1.0])
        eta, _ = model._coefficients(0)
        eta.sum().backward()
        grad = model.raw_friction.grad
        self.assertEqual(float(grad[0]), 0.0)
        self.assertTrue(bool((grad[1:] != 0).all()))


class SnapshotGuardTests(unittest.TestCase):
    def live_eta(self, model: DiffusionActor) -> torch.Tensor:
        # `GuidedKdLoss.live_eta`, without constructing the loss.
        return torch.stack(
            [model._coefficients(step)[0].detach() for step in range(model.steps)]
        )

    def test_a_clamped_actor_at_both_bounds_passes_the_guard(self) -> None:
        model = actor(eta_max_fraction=FRACTION, eta_min=ETA_MIN)
        force_friction(model, [1e-3, 1e4, 1e-3, 1e4])
        schedule = snapshot_schedule(
            self.live_eta(model), prior_variance=PRIOR, eta_min=ETA_MIN, a_min=0.8
        )
        self.assertLessEqual(float(schedule.eta.max()), UPPER)

    def test_the_guard_still_fires_on_an_unclamped_schedule(self) -> None:
        model = actor(eta_max_fraction=FRACTION, eta_min=ETA_MIN)
        force_friction(model, [1e-3, 1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "violates eta or a margins"):
            snapshot_schedule(
                model.unclamped_eta(), prior_variance=PRIOR, eta_min=ETA_MIN, a_min=0.8
            )
        # Just past the margin, beyond the float32 tolerance, still raises.
        with self.assertRaisesRegex(ValueError, "violates eta or a margins"):
            snapshot_schedule(
                torch.full((8, 4), UPPER * 1.0001),
                prior_variance=PRIOR,
                eta_min=ETA_MIN,
                a_min=0.8,
            )
        with self.assertRaisesRegex(ValueError, "violates eta or a margins"):
            snapshot_schedule(
                torch.full((8, 4), ETA_MIN * 0.999),
                prior_variance=PRIOR,
                eta_min=ETA_MIN,
                a_min=0.8,
            )


def bounded_kd_config(lambda_: float = 1.0) -> dict:
    config = kd_config(None, lambda_=lambda_, a_min=0.8, eta_min=ETA_MIN)
    config["diffusion"].update(eta_max_fraction=FRACTION, eta_min=ETA_MIN)
    return config


class WholeKdStepTests(unittest.TestCase):
    """The CPU proof that the clamp fires, in place of a longer cluster run."""

    def test_a_forced_large_eta_trains_through_the_kd_step_at_the_bound(self) -> None:
        trainer = build(bounded_kd_config())
        prior = float(trainer.config["diffusion"]["initial_std"]) ** 2
        # Friction 1e-3 is eta ~ 125 on step 0, far past the old 3.125 abort threshold.
        force_friction(trainer.actor, [1e-3] * trainer.actor.action_dim)
        fill(trainer)
        metrics = trainer.update()
        self.assertLessEqual(metrics["guided_kd/eta_max_live"], FRACTION * prior)
        self.assertGreater(metrics["eta_bound/at_max_fraction"], 0.0)
        self.assertEqual(metrics["eta_bound/eta_max"], FRACTION * prior)
        self.assertGreater(metrics["eta_bound/eta_raw_max"], FRACTION * prior)
        for key, value in metrics.items():
            if key.startswith("eta_bound/"):
                self.assertTrue(math.isfinite(value), key)

    def test_the_same_step_without_the_bound_aborts_in_the_guard(self) -> None:
        config = bounded_kd_config()
        for key in ("eta_max_fraction", "eta_min"):
            config["diffusion"].pop(key)
        trainer = build(config)
        force_friction(trainer.actor, [1e-3] * trainer.actor.action_dim)
        fill(trainer)
        with self.assertRaisesRegex(ValueError, "violates eta or a margins"):
            trainer.update()


class ConfigTests(unittest.TestCase):
    def test_a_bound_looser_than_the_guard_is_refused_at_construction(self) -> None:
        loose = bounded_kd_config()
        loose["diffusion"]["eta_max_fraction"] = 0.3  # guard allows 0.2 at a_min 0.8
        with self.assertRaisesRegex(ValueError, "a_min margin"):
            build(loose)
        low = bounded_kd_config()
        low["diffusion"]["eta_min"] = 1.0e-5
        with self.assertRaisesRegex(ValueError, "below guided_distillation.eta_min"):
            build(low)

    def test_the_no_kd_control_is_checked_against_the_same_guard(self) -> None:
        loose = bounded_kd_config(lambda_=0.0)
        loose["diffusion"]["eta_max_fraction"] = 0.3
        with self.assertRaisesRegex(ValueError, "a_min margin"):
            build(loose)

    def test_config_validation_refuses_a_one_sided_bound(self) -> None:
        config = load_config(GO2_PAIR[0])
        config["diffusion"].pop("eta_min")
        with self.assertRaisesRegex(ValueError, "set together"):
            validate_config(config)

    def test_the_go2_mixed_pair_carries_the_same_bound_on_both_arms(self) -> None:
        for path in GO2_PAIR:
            with self.subTest(config=path.name):
                config = load_config(path)
                validate_config(config)
                diffusion = config["diffusion"]
                self.assertEqual(
                    (diffusion["eta_max_fraction"], diffusion["eta_min"]),
                    (FRACTION, ETA_MIN),
                )
                settings = parse_guided_settings(config)
                self.assertEqual((settings.a_min, settings.eta_min), (0.8, ETA_MIN))
                lower, upper = resolve_eta_bounds(
                    FRACTION, ETA_MIN, float(diffusion["initial_std"])
                )
                self.assertEqual(upper, UPPER)


class CheckpointTests(unittest.TestCase):
    def test_a_checkpoint_without_the_keys_loads_unbounded_and_into_a_bounded_trainer(
        self,
    ) -> None:
        old_config = kd_config(None, lambda_=1.0)
        self.assertNotIn("eta_max_fraction", old_config["diffusion"])
        old = build(old_config)
        payload = old.checkpoint_payload()
        rebuilt = build(copy.deepcopy(payload["resolved_config"]))
        self.assertIsNone(rebuilt.actor.eta_bounds)
        rebuilt.load_checkpoint_payload(
            payload, restore_rng=False, load_training_state=True
        )
        for name, value in old.actor.state_dict().items():
            self.assertTrue(torch.equal(value, rebuilt.actor.state_dict()[name]), name)
        # The bound adds no persistent state, so a bounded trainer takes the old weights.
        bounded = build(bounded_kd_config())
        bounded.load_checkpoint_payload(
            payload, restore_rng=False, load_training_state=False
        )
        self.assertEqual(bounded.actor.eta_bounds, (ETA_MIN, UPPER))

    def test_a_bounded_checkpoint_rebuilds_bounded(self) -> None:
        payload = build(bounded_kd_config()).checkpoint_payload()
        rebuilt = build(copy.deepcopy(payload["resolved_config"]))
        self.assertEqual(rebuilt.actor.eta_bounds, (ETA_MIN, UPPER))


class TelemetryTests(unittest.TestCase):
    def test_bounded_runs_emit_the_keys_under_diag_kd_or_not(self) -> None:
        for lambda_ in (1.0, 0.0):
            with self.subTest(lambda_=lambda_):
                trainer = build(bounded_kd_config(lambda_))
                fill(trainer)
                metrics = trainer.update()
                keys = {key for key in metrics if key.startswith("eta_bound/")}
                for key in keys:
                    self.assertEqual(public_update_key(key), f"trudi/{key}")
                self.assertEqual(
                    keys,
                    {
                        "eta_bound/at_max_fraction",
                        "eta_bound/at_min_fraction",
                        "eta_bound/eta_min",
                        "eta_bound/eta_max",
                        "eta_bound/eta_raw_max",
                    },
                )
                train, diag = split_metric_namespaces(metrics)
                self.assertTrue(keys <= set(diag))
                self.assertFalse(keys & set(train))

    def test_unbounded_runs_emit_none(self) -> None:
        trainer = build(kd_config(None, lambda_=0.0))
        fill(trainer)
        self.assertFalse(any(key.startswith("eta_bound/") for key in trainer.update()))


if __name__ == "__main__":
    unittest.main()
