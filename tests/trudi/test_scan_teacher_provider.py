"""Shared input admission and cache tests; simulator verification is separate."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.envs.mjlab import MjlabAdapter
from scaldp.envs.recipe import configure_scan_teacher_input
from scaldp.envs.scan_teacher import ScanTeacherObservation
from scaldp.eval.protocols.native import NativeRuntime, config_facts
from scaldp.eval.protocols.mixed import MixedRuntime, build_mixed_config
from scaldp.inference.adapters.native import source_recipe
from scaldp.inference.contracts import freeze
from scaldp.eval.spec import load_suite
from tests.eval.test_protocols_mixed import cell_for, descriptor, PINS
from scaldp.eval.resolve import resolve_cell
from tests.trudi.test_go2_depth_adapter import FakeEnv, groups

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Rough-G1Cmd-Depth"


def recipe():
    import mjlab.tasks
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(TASK, play=False)
    configure_scan_teacher_input(cfg)
    return cfg


class ScanTeacherProviderTests(unittest.TestCase):
    def test_signature_matches_all_four_frozen_expert_source_recipes(self):
        provider = ScanTeacherObservation(recipe())
        provider.refresh({"teacher_scan": torch.zeros(2, 234)}, {},
                         batch_size=2, device=torch.device("cpu"))
        signature, _ = provider.observation()
        for family in ("Stairs", "Slopes", "Rough", "Waves"):
            ref = SimpleNamespace(observation_profile="scan", provenance={
                "training_task_id": f"Unitree-Go2-{family}-G1Cmd"})
            with self.subTest(family=family):
                # PolicyDescription freezes its recipe facts before the collector
                # compares them. Lists and tuples are intentionally not equal.
                self.assertEqual(signature, freeze(source_recipe(ref)[2]))

    def test_noise_term_order_and_sensor_drift_are_refused(self):
        for kind in ("corruption", "noise", "order", "sensor"):
            cfg = recipe()
            group = cfg.observations["teacher_scan"]
            if kind == "corruption":
                group.enable_corruption = False
            elif kind == "noise":
                group.terms["height_scan"].noise.n_max += 0.01
            elif kind == "order":
                name = next(iter(group.terms))
                group.terms[name] = group.terms.pop(name)
            else:
                sensor = next(s for s in cfg.scene.sensors if s.name == "terrain_scan")
                sensor.max_distance += 0.01
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "signature"):
                ScanTeacherObservation(cfg)

    def test_reads_are_float32_owned_copies_without_rng_draws(self):
        provider = ScanTeacherObservation(recipe())
        with self.assertRaisesRegex(RuntimeError, "refresh"):
            provider.observation()
        scan = torch.ones(2, 234, dtype=torch.float64, requires_grad=True)
        provider.refresh({}, {"observations": {"teacher_scan": scan}},
                         batch_size=2, device=torch.device("cpu"))
        state = torch.get_rng_state().clone()
        signature, first = provider.observation()
        with self.assertRaises(TypeError):
            signature["groups"]["actor"][0] = 999
        first.fill_(9)
        with torch.no_grad():
            scan.fill_(7)
        signature, second = provider.observation()
        self.assertEqual(signature["groups"], {"actor": (234,)})
        self.assertEqual(second.dtype, torch.float32)
        self.assertFalse(second.requires_grad)
        self.assertTrue(torch.equal(second, torch.ones(2, 234)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for value in (torch.zeros(1, 234), torch.full((2, 234), float("nan"))):
            with self.assertRaises(ValueError):
                provider.refresh({"teacher_scan": value}, {}, batch_size=2,
                                 device=torch.device("cpu"))
            with self.assertRaises(RuntimeError):
                provider.observation()

    def test_training_and_managed_runtime_share_reset_step_provider(self):
        env = FakeEnv()
        env.cfg = recipe()
        env.observation["teacher_scan"] = torch.ones(2, 234)
        adapter = MjlabAdapter(env, TASK)
        signature, scan = adapter.diagnostic_teacher_observation()
        self.assertTrue(torch.equal(scan, adapter.scan_teacher_observations()))
        env.observation = groups(0.25)
        env.observation["teacher_scan"] = torch.full((2, 234), 2.)
        adapter.step(torch.zeros(2, 12))
        self.assertTrue(torch.equal(adapter.diagnostic_teacher_observation()[1], torch.full((2, 234), 2.)))
        cfg = recipe()
        # A managed runtime consumes the same manager result and same provider class.
        runtime = NativeRuntime(cfg, TASK, config_facts(cfg),
                                env_type=lambda cfg, device: SimpleNamespace(
                                    cfg=cfg, num_envs=2, step_dt=.02, device=device,
                                    reset=lambda seed: (env.observation, {})), device="cpu")
        runtime.reset(0)
        self.assertEqual(signature, runtime.diagnostic_teacher_observation()[0])
        self.assertIs(type(adapter._scan_teacher), type(runtime._scan_teacher))
        self.assertTrue(torch.equal(adapter.diagnostic_teacher_observation()[1], runtime.diagnostic_teacher_observation()[1]))
        mixed = object.__new__(MixedRuntime)
        mixed.native = runtime
        self.assertTrue(torch.equal(mixed.diagnostic_teacher_observation()[1], runtime.diagnostic_teacher_observation()[1]))

    def test_final_mixed_recipe_records_provider_without_changing_actor_signature(self):
        from dataclasses import replace
        suite = load_suite(ROOT / "eval/configs/suites/go2-depth-final-v1.yaml")
        for condition in suite.conditions.values():
            cell = replace(cell_for(profile="depth"), condition=condition)
            cfg = build_mixed_config(cell)
            self.assertIn("teacher_scan", cfg.observations)
            ScanTeacherObservation(cfg)
            trial = resolve_cell(cell, descriptor(cell), PINS)
            self.assertIn("teacher_scan", trial.observation["manager"])
            self.assertEqual(trial.policy.observation["groups"], {"actor": (47,), "camera": (1, 58, 87)})

        legacy = build_mixed_config(cell_for(profile="depth"))
        self.assertNotIn("teacher_scan", legacy.observations)


if __name__ == "__main__":
    unittest.main()
