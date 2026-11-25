"""AZ WP1: every native evaluation record carries a condition_identity block.

The block is additive; the fingerprint (sha256 over the block without the episode
count and the condition name) is what makes the H-E28 pairing machine-checkable:
a Base `training_bridge` and the student's `stairs_slice` are the same protocol
when their fingerprints match, whatever names they were published under.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scaldp.training_eval.legacy_identity import (
    CONDITION_IDENTITY_FIELDS,
    REASON_NO_OBSERVATION_MODE,
    REASON_ZERO_EPISODE,
    condition_fingerprint,
    terrain_identity,
)

try:
    from scaldp.runs.action_matching_runner import ActionMatchingMjlabRunner
    from scaldp.training_eval.common import stairs_terrain_identity
    from scaldp.actions.bounds import ActionBounds
    from scaldp.envs.mjlab import (
        EVALUATION_MAX_EPISODE_STEPS,
        _resolved_evaluation_metadata,
    )
    from scaldp.runs.runner import CTrudiMjlabRunner
    from scaldp.tasks import get_task_spec
except (
    ImportError
) as error:  # Simulator dependencies are available in the sim container.
    raise unittest.SkipTest(
        "condition-identity tests run in unitree-rl-mjlab:latest"
    ) from error


TASK_ID = "Unitree-G1-Stairs"


def _fake_env(condition: str = "training_bridge", *, num_cols: int = 20):
    """A resolved-config stub with the surfaces the identity reads.

    Same shape the frozen goldens use: actor height_scan Unoise, a twist command
    with a zero lateral range, a procedural generator, a 10x20 train grid and a
    20 s / 50 Hz horizon.
    """
    grid = (10, 20) if condition == "training_bridge" else (5, 5)
    if num_cols != 20:
        grid = (grid[0], num_cols)
    generator = SimpleNamespace(
        curriculum=False,
        difficulty_range=(0.0, 1.0),
        num_rows=grid[0],
        num_cols=grid[1],
        seed=0,
        size=(8.0, 8.0),
        border_width=0.4,
        sub_terrains={
            "pyramid_stairs": SimpleNamespace(proportion=0.6),
            "pyramid_stairs_inv": SimpleNamespace(proportion=0.4),
        },
    )
    cfg = SimpleNamespace(
        observations={
            "actor": SimpleNamespace(
                enable_corruption=True,
                terms={
                    "height_scan": SimpleNamespace(
                        noise=SimpleNamespace(n_min=-0.1, n_max=0.1)
                    )
                },
            )
        },
        commands={
            "twist": SimpleNamespace(ranges=SimpleNamespace(lin_vel_y=(0.0, 0.0)))
        },
        scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=generator)),
        curriculum={},
        episode_length_s=20.0,
    )
    return SimpleNamespace(
        cfg=cfg,
        step_dt=0.02,
        env=SimpleNamespace(cfg=cfg),
        scene=SimpleNamespace(
            terrain=SimpleNamespace(terrain_origins=SimpleNamespace(shape=grid))
        ),
        close=lambda: None,
    )


def _base_runner(conditions, tmp: str):
    runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
    runner.env = SimpleNamespace(device="cpu")
    runner.config = {
        "task_id": TASK_ID,
        "evaluation": {
            "terrain_seed": 0,
            "command_seed": 0,
            "sampler": "ode",
        },
    }
    if conditions is not None:
        runner.config["evaluation"]["conditions"] = list(conditions)
    runner.log_dir = Path(tmp)
    runner.logger = SimpleNamespace(run_id=None)
    runner.trainer = SimpleNamespace(global_transitions=0)
    return runner


class BaseReportIdentityTests(unittest.TestCase):
    def test_the_bridged_zero_episode_report_carries_a_block_per_condition(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            report = _base_runner(
                ("play_headline", "training_bridge", "sde_headline"), directory
            ).evaluate(0)
        for condition in ("play_headline", "training_bridge", "sde_headline"):
            with self.subTest(condition=condition):
                block = report[f"{condition}/condition_identity"]
                for field in CONDITION_IDENTITY_FIELDS:
                    self.assertIn(field, block)
                self.assertEqual(block["task_id"], TASK_ID)
                self.assertEqual(block["condition"], condition)
                self.assertEqual(block["episodes"], 0)
                # The fallback metadata fills the declared protocol; the resolved
                # fields name their zero-episode reason instead of a value.
                self.assertEqual(
                    block["grid_shape"],
                    [10, 20] if condition == "training_bridge" else [5, 5],
                )
                self.assertEqual(block["difficulty_range"], [0.0, 1.0])
                self.assertEqual(block["observation_mode"], "bare_unoise")
                self.assertIsNone(block["terrain_sha256"])
                self.assertEqual(
                    block["terrain_sha256_unavailable_reason"], REASON_ZERO_EPISODE
                )
                self.assertIsNone(block["terrain_levels_curriculum"])
                self.assertEqual(
                    report[f"{condition}/condition_fingerprint"],
                    condition_fingerprint(block),
                )

    def test_the_flat_zero_episode_report_carries_the_block(self) -> None:
        with TemporaryDirectory() as directory:
            report = _base_runner(None, directory).evaluate(0)
        block = report["condition_identity"]
        self.assertEqual(block["condition"], "training")
        self.assertEqual(block["task_id"], TASK_ID)
        for field in CONDITION_IDENTITY_FIELDS:
            self.assertIn(field, block)

    def test_unavailable_observation_mode_carries_the_shared_reason(self) -> None:
        from scaldp.training_eval.legacy_identity import resolved_env_facts

        env = _fake_env()
        env.cfg.observations["actor"].enable_corruption = False
        facts, reasons = resolved_env_facts(env, TASK_ID)
        self.assertNotIn("observation_mode", facts)
        self.assertEqual(reasons["observation_mode"], REASON_NO_OBSERVATION_MODE)


class StandaloneSpawnIdentityTests(unittest.TestCase):
    def test_every_scored_condition_hashes_reset_rule_and_keeps_legacy_identity(self):
        from scaldp.eval.protocols.spawn import SPAWN_RULE, EVERY_RESET_SCOPE
        from scaldp.training_eval.legacy_identity import base_condition_identity
        from scaldp.training_eval.training import base_attach_condition_identity

        for condition in ("play_headline", "training_bridge", "sde_headline", *[f"row_{row}" for row in (0, 3, 6, 9)]):
            with self.subTest(condition=condition):
                runner = SimpleNamespace(config={"task_id": "Unitree-Go2-Waves-G1Cmd-FwdScan", "evaluation": {"command_seed": 0, "terrain_seed": 0}})
                kwargs = dict(condition=condition, evaluation_config="training", sampler="ode", episodes=100,
                              max_episode_steps=1000, metadata=None, env_facts={}, env_reasons={})
                legacy = {}
                base_attach_condition_identity(runner, legacy, **kwargs)
                expected = base_condition_identity(task_id=runner.config["task_id"], condition=condition, sampler="ode",
                    episodes=100, max_episode_steps=1000, metadata=None, facts={}, reasons={}, command_seed=0, terrain_seed=0)
                self.assertEqual(legacy["condition_identity"], expected)
                self.assertEqual(legacy["condition_fingerprint"], condition_fingerprint(expected))
                legacy_bytes = json.dumps(legacy, sort_keys=True)
                runner._evaluation_spawn_rule = dict(SPAWN_RULE, scope=EVERY_RESET_SCOPE)
                lifted = {}
                base_attach_condition_identity(runner, lifted, **kwargs)
                self.assertEqual(lifted["condition_identity"]["spawn_rule"], runner._evaluation_spawn_rule)
                self.assertNotEqual(lifted["condition_fingerprint"], legacy["condition_fingerprint"])
                # Reset scope is part of the protocol too, not just the rule id.
                runner._evaluation_spawn_rule = dict(SPAWN_RULE)
                scored_only = {}
                base_attach_condition_identity(runner, scored_only, **kwargs)
                self.assertNotEqual(scored_only["condition_fingerprint"], lifted["condition_fingerprint"])
                runner._evaluation_spawn_rule = None
                reproduced = {}
                base_attach_condition_identity(runner, reproduced, **kwargs)
                self.assertEqual(json.dumps(reproduced, sort_keys=True), legacy_bytes)


class StudentReportIdentityTests(unittest.TestCase):
    def _student_runner(self, tmp: str) -> ActionMatchingMjlabRunner:
        runner = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.config = {
            "task_id": "Unitree-G1-Mixed",
            "evaluation": {"terrain_seed": 0, "command_seed": 0, "sampler": "ode"},
        }
        runner.log_dir = Path(tmp)
        runner.trainer = SimpleNamespace(global_transitions=0)
        return runner

    def test_the_student_zero_episode_report_carries_own_env_identity(self) -> None:
        with TemporaryDirectory() as directory:
            report = self._student_runner(directory).evaluate(0)
        block = report["condition_identity"]
        for field in CONDITION_IDENTITY_FIELDS:
            self.assertIn(field, block)
        self.assertEqual(block["condition"], "own_env")
        self.assertEqual(block["episodes"], 0)
        self.assertEqual(block["task_id"], "Unitree-G1-Mixed")
        self.assertEqual(
            block["terrain_sha256_unavailable_reason"], REASON_ZERO_EPISODE
        )
        self.assertEqual(report["condition_fingerprint"], condition_fingerprint(block))

    def test_the_slice_report_names_the_slice_task_and_condition(self) -> None:
        slice_env = _fake_env("training_bridge")
        with TemporaryDirectory() as directory:
            runner = self._student_runner(directory)
            runner.env = SimpleNamespace(device="cpu")
            runner.stairs_slice = {
                "enabled": True,
                "task_id": TASK_ID,
                "episodes": 2,
                "interval_transitions": 1,
                "replaces_mixed": False,
            }
            runner.families = ("stairs",)
            runner.support = ActionBounds(b=(0.0,), c=(1.0,))
            runner._action_rate_half_widths = lambda: None  # type: ignore[method-assign]
            runner.evaluate = (  # type: ignore[method-assign]
                lambda episodes, eval_env=None, report_filename=None: {
                    "episodes": episodes,
                    "return_mean": 1.0,
                    "sampler": "ode",
                }
            )
            with (
                patch("scaldp.envs.mjlab.build_mjlab_env", return_value=slice_env),
                patch("scaldp.training_eval.training.release_cached_memory"),
            ):
                report = runner._evaluate_stairs_slice(None)
            on_disk = json.loads(
                (Path(directory) / "stairs_slice_0.json").read_text(encoding="utf-8")
            )
        for carried in (report, on_disk):
            block = carried["condition_identity"]
            for field in CONDITION_IDENTITY_FIELDS:
                self.assertIn(field, block)
            self.assertEqual(block["condition"], "stairs_slice")
            self.assertEqual(block["task_id"], TASK_ID)
            self.assertEqual(block["episodes"], 2)
            self.assertEqual(block["sampler"], "ode")
            # Every resolved field is present: same env, same values the Base
            # bridge metadata records for the same recipe.
            self.assertEqual(block["grid_shape"], [10, 20])
            self.assertEqual(block["difficulty_range"], [0.0, 1.0])
            self.assertEqual(block["max_episode_steps"], 1000)
            self.assertEqual(block["control_frequency_hz"], 50.0)
            self.assertEqual(block["observation_mode"], "bare_unoise")
            self.assertEqual(block["lateral_command"], [0.0, 0.0])
            self.assertFalse(block["terrain_curriculum"])
            self.assertFalse(block["terrain_levels_curriculum"])
            self.assertEqual(
                block["terrain_sha256"], carried["terrain_identity"]["sha256"]
            )
            self.assertEqual(
                carried["condition_fingerprint"], condition_fingerprint(block)
            )


class FingerprintParityTests(unittest.TestCase):
    """The WP-Q1 seam: Base bridge and student slice agree when inputs agree."""

    def _base_training_bridge_identity(self, env):
        spec = get_task_spec(TASK_ID)
        metadata = _resolved_evaluation_metadata(
            env, "training_bridge", spec=spec, expected_step_dt=0.02
        )
        from scaldp.training_eval.legacy_identity import (
            base_condition_identity,
            resolved_env_facts,
        )

        facts, reasons = resolved_env_facts(env, TASK_ID)
        return base_condition_identity(
            task_id=TASK_ID,
            condition="training_bridge",
            sampler=metadata["sampler"],
            episodes=4,
            max_episode_steps=EVALUATION_MAX_EPISODE_STEPS,
            metadata=metadata,
            facts=facts,
            reasons=reasons,
            command_seed=0,
            terrain_seed=0,
        )

    def _student_slice_identity(self, env, *, terrain_seed: int = 0):
        from scaldp.training_eval.legacy_identity import (
            resolved_env_facts,
            student_condition_identity,
        )

        facts, reasons = resolved_env_facts(env, TASK_ID)
        return student_condition_identity(
            task_id=TASK_ID,
            condition="stairs_slice",
            sampler="ode",
            episodes=100,
            facts=facts,
            reasons=reasons,
            command_seed=0,
            terrain_seed=terrain_seed,
        )

    def test_bridge_and_slice_fingerprint_equal_when_inputs_match(self) -> None:
        env = _fake_env("training_bridge")
        base_block = self._base_training_bridge_identity(env)
        slice_block = self._student_slice_identity(env)
        self.assertEqual(
            condition_fingerprint(base_block),
            condition_fingerprint(slice_block),
        )

    def test_one_differing_input_splits_the_fingerprint(self) -> None:
        env = _fake_env("training_bridge")
        base_block = self._base_training_bridge_identity(env)
        for field in ("terrain_seed",):
            differing = self._student_slice_identity(env, terrain_seed=1)
            self.assertNotEqual(
                condition_fingerprint(base_block),
                condition_fingerprint(differing),
                field,
            )
        narrower = _fake_env("training_bridge", num_cols=21)
        self.assertNotEqual(
            condition_fingerprint(base_block),
            condition_fingerprint(self._student_slice_identity(narrower)),
        )

    def test_the_condition_label_never_enters_the_fingerprint(self) -> None:
        env = _fake_env("training_bridge")
        base_block = self._base_training_bridge_identity(env)
        relabeled = dict(base_block)
        relabeled["condition"] = "some_other_name"
        self.assertEqual(
            condition_fingerprint(base_block), condition_fingerprint(relabeled)
        )


class TerrainIdentityDigestTests(unittest.TestCase):
    def test_stairs_identity_and_the_shared_builder_agree_byte_for_byte(self) -> None:
        env = _fake_env("training_bridge")
        via_stairs = stairs_terrain_identity(env, TASK_ID)
        via_shared = terrain_identity(env, TASK_ID)
        self.assertIsNotNone(via_shared)
        assert via_shared is not None
        self.assertEqual(via_shared, via_stairs)
        self.assertEqual(via_shared["families"], ["stairs"])
        self.assertEqual(via_shared["sha256"], via_stairs["sha256"])

    def test_a_generatorless_environment_yields_no_terrain_identity(self) -> None:
        env = _fake_env("training_bridge")
        env.cfg.scene.terrain.terrain_generator = None
        self.assertIsNone(terrain_identity(env, TASK_ID))


if __name__ == "__main__":
    unittest.main()
