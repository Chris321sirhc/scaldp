"""The env count is the only switch between the two ratified launch options.

Every final and H1a Go2 depth recipe fixes the minibatch size
(``training.target_minibatch_size: 4096``). Both entry points derive
``training.minibatches`` from the resolved env count -- 128 minibatches at 4096
envs, 64 at 2048 -- and refuse an env count outside {4096, 2048}
(docs/reference/go2-depth-env-count.md). The H1a selected weights ride the
launch environment, one name per arm (D7.3): ``H1A_TRUDI_KD_LAMBDA``,
``H1A_TRUDI_AM_LAMBDA``, ``H1A_GAUSSIAN_KD_LAMBDA`` and
``H1A_GAUSSIAN_AM_LAMBDA``, no defaults.

No test here trains a policy; the synthetic H1a weights are test inputs, not
campaign selections.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from scaldp.config import (
    apply_target_minibatch_size,
    enforce_scope_env_counts,
    load_config,
)
from scaldp.config_action_matching import load_action_matching_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "configs/trudi"

FINAL_RECIPES = sorted(CONFIG_ROOT.glob("final_go2_depth_*.yaml"))
H1A_RECIPES = sorted(CONFIG_ROOT.glob("h1a_go2_depth_*.yaml"))
AM_RECIPES = {
    path for path in (*FINAL_RECIPES, *H1A_RECIPES) if "_am" in path.name
}

H1A_TEST_ENV = {
    "H1A_TRUDI_KD_LAMBDA": "0.01",
    "H1A_TRUDI_AM_LAMBDA": "1.0",
    "H1A_GAUSSIAN_KD_LAMBDA": "0.005",
    "H1A_GAUSSIAN_AM_LAMBDA": "10.0",
}


def load_recipe(path: Path) -> dict:
    """Load through the entry point the campaign file names for this recipe."""
    if path in AM_RECIPES:
        return load_action_matching_config(path)
    return load_config(path)


class Go2DepthEnvCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = {name: os.environ.get(name) for name in H1A_TEST_ENV}
        os.environ.update(H1A_TEST_ENV)
        cls.configs = {path: load_recipe(path) for path in (*FINAL_RECIPES, *H1A_RECIPES)}

    @classmethod
    def tearDownClass(cls):
        for name, value in cls.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_the_38_final_and_h1a_recipes_exist(self):
        self.assertEqual(len(FINAL_RECIPES), 14)
        self.assertEqual(len(H1A_RECIPES), 24)
        self.assertEqual(len(self.configs), 38)

    def test_every_recipe_fixes_the_target_minibatch_size(self):
        for path, config in self.configs.items():
            with self.subTest(recipe=path.name):
                self.assertEqual(
                    config["training"]["target_minibatch_size"], 4096
                )
                self.assertEqual(config["training"]["rollout_steps"], 128)

    def test_every_recipe_gives_128_minibatches_at_4096_and_64_at_2048(self):
        for path, config in self.configs.items():
            for num_envs, expected in ((4096, 128), (2048, 64)):
                with self.subTest(recipe=path.name, num_envs=num_envs):
                    derived = dict(config)
                    derived["training"] = dict(config["training"])
                    self.assertEqual(
                        apply_target_minibatch_size(derived, num_envs), expected
                    )
                    self.assertEqual(derived["training"]["minibatches"], expected)
                    enforce_scope_env_counts(derived, num_envs)

    def test_every_recipe_refuses_3072_envs(self):
        for path, config in self.configs.items():
            with self.subTest(recipe=path.name):
                with self.assertRaisesRegex(ValueError, "admits num_envs"):
                    enforce_scope_env_counts(config, 3072)

    def test_am_launcher_exposes_the_target_minibatch_size_flag(self):
        from scaldp.runs.launch_action_matching import parser

        args = parser().parse_args(
            ["--target-minibatch-size", "4096", "--num-envs", "2048"]
        )
        self.assertEqual(args.target_minibatch_size, 4096)

    def test_derivation_refuses_an_iteration_that_does_not_split(self):
        config = load_recipe(FINAL_RECIPES[0])
        with self.assertRaisesRegex(ValueError, "do not divide"):
            apply_target_minibatch_size(config, 30)  # 30 x 128 = 3840 transitions


class H1aLambdaEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.saved = {
            name: os.environ.get(name)
            for name in (
                "H1A_TRUDI_KD_LAMBDA", "H1A_TRUDI_AM_LAMBDA",
                "H1A_GAUSSIAN_KD_LAMBDA", "H1A_GAUSSIAN_AM_LAMBDA",
                "SCALDP_H1A_TRUDI_KD_LAMBDA", "SCALDP_H1A_TRUDI_AM_LAMBDA",
                "SCALDP_H1A_GAUSSIAN_KD_LAMBDA", "SCALDP_H1A_GAUSSIAN_AM_LAMBDA",
            )
        }
        for name in self.saved:
            os.environ.pop(name, None)
        self.kd_recipe = CONFIG_ROOT / "h1a_go2_depth_rough_trudi_kd_selected.yaml"
        self.am_recipe = CONFIG_ROOT / "h1a_go2_depth_rough_trudi_am_selected.yaml"
        self.gaussian_kd_recipe = (
            CONFIG_ROOT / "h1a_go2_depth_rough_gaussian_kd_selected.yaml"
        )

    def tearDown(self):
        for name, value in self.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_unset_lambda_refuses_to_load(self):
        with self.assertRaisesRegex(ValueError, "selected_lambda"):
            load_config(self.kd_recipe)
        with self.assertRaisesRegex(ValueError, "selected_lambda"):
            load_action_matching_config(self.am_recipe)

    def test_the_arm_owns_its_weight_name(self):
        os.environ["H1A_TRUDI_KD_LAMBDA"] = "0.01"
        config = load_config(self.kd_recipe)
        self.assertEqual(config["guided_distillation"]["lambda"], 0.01)
        self.assertEqual(
            config["recipe_parameters"]["campaign_values"]["selected_lambda"], 0.01
        )
        # The Gaussian-KD arm reads its own name, not the TruDi one.
        with self.assertRaisesRegex(ValueError, "selected_lambda"):
            load_config(self.gaussian_kd_recipe)
        os.environ["H1A_GAUSSIAN_KD_LAMBDA"] = "0.005"
        gaussian = load_config(self.gaussian_kd_recipe)
        self.assertEqual(gaussian["guided_distillation"]["lambda"], 0.005)

    def test_forwarded_name_binds_the_selected_weight_and_wins(self):
        os.environ["H1A_TRUDI_KD_LAMBDA"] = "0.005"
        os.environ["SCALDP_H1A_TRUDI_KD_LAMBDA"] = "0.02"
        config = load_config(self.kd_recipe)
        self.assertEqual(config["guided_distillation"]["lambda"], 0.02)

    def test_a_weight_outside_the_selection_refuses_to_load(self):
        for name, value, recipe in (
            ("H1A_TRUDI_KD_LAMBDA", "0.5", self.kd_recipe),
            ("H1A_TRUDI_AM_LAMBDA", "2", self.am_recipe),
            ("H1A_GAUSSIAN_KD_LAMBDA", "not-a-number", self.gaussian_kd_recipe),
        ):
            with self.subTest(name=name, value=value):
                os.environ[name] = value
                loader = (
                    load_action_matching_config
                    if recipe is self.am_recipe
                    else load_config
                )
                with self.assertRaisesRegex(
                    ValueError, "selected_lambda|is not a number"
                ):
                    loader(recipe)


if __name__ == "__main__":
    unittest.main()
