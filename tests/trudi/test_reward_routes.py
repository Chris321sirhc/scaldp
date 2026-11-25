import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from scaldp.actions.bounds import g1_bounds, g1_joint_order
from scaldp.actions.projection import (
    config_action_support,
)
from scaldp.supervision.action_matching_config import (
    load_action_matching_config,
)
from scaldp.config import load_config, load_student_config, validate_student_config
from scaldp.rewards.specs import (
    apply_action_rate_route,
    config_action_rate_half_widths,
    tanh_action_rate_l2,
    validate_reward_routes,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "trudi"


def _env(action: torch.Tensor, previous: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(
        action_manager=SimpleNamespace(action=action, prev_action=previous)
    )


def _mjlab_action_rate_l2(action: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    # `mjlab/envs/mdp/rewards.py:58-65`, transcribed.
    return torch.sum(torch.square(action - previous), dim=1)


class RewardRouteConfigTests(unittest.TestCase):
    def test_existing_overlays_carry_no_route(self) -> None:
        for name in (
            "stairs.yaml",
            "../campaigns/2026-09-01-base100m-identity-stairs.yaml",
            "../campaigns/2026-09-06-base500m-identity-extend-stairs.yaml",
            "../campaigns/2026-08-26-base250m-bounds-stairs.yaml",
            "../campaigns/2026-09-14-box-arms-250m-ctrlrange.yaml",
            "../campaigns/2026-09-14-box-arms-250m-rom.yaml",
        ):
            config = load_config(CONFIGS / name)
            self.assertNotIn("rewards", config, name)
            self.assertIsNone(config_action_rate_half_widths(config), name)

    def test_route_overlays_divide_by_the_resolved_half_widths(self) -> None:
        for name, rule in (
            (
                "../campaigns/2026-09-14-box-arms-250m-ctrlrange-tanhrate.yaml",
                "ctrlrange",
            ),
            ("../campaigns/2026-09-14-box-arms-250m-rom-tanhrate.yaml", "rom"),
        ):
            config = load_config(CONFIGS / name)
            self.assertEqual(config["rewards"], {"action_rate_space": "tanh"}, name)
            self.assertEqual(
                config_action_rate_half_widths(config), g1_bounds(rule).c, name
            )

    def test_raw_space_is_the_mjlab_contract(self) -> None:
        config = load_config(CONFIGS / "../campaigns/2026-09-14-box-arms-250m-rom.yaml")
        config["rewards"] = {"action_rate_space": "raw"}
        validate_reward_routes(config)
        self.assertIsNone(config_action_rate_half_widths(config))

    def test_validation_refuses_unknown_routes_and_spaces(self) -> None:
        for rewards in (
            {"action_rate_space": "physical"},
            {"joint_acc_space": "tanh"},
            ["tanh"],
        ):
            with self.assertRaises(ValueError, msg=repr(rewards)):
                validate_reward_routes({"rewards": rewards})

    def test_student_lane_refuses_the_route(self) -> None:
        with self.assertRaises(ValueError):
            validate_student_config(
                {
                    "task_id": "Unitree-G1-Rough",
                    "rewards": {"action_rate_space": "tanh"},
                }
            )

    def test_student_lane_accepts_the_boxed_stairs_overlays(self) -> None:
        # W3d scoped lift: the action-matching loader accepts rewards.action_rate_space
        # beside a non-unit box, resolves the support, and the joint order is canonical.
        for name, log_det in (
            ("action_matching_stairs_kneeankle_box250m.yaml", 4.507085541303505),
            ("action_matching_stairs_hiproll_box250m.yaml", 6.0590307564472035),
        ):
            with self.subTest(config=name):
                config = load_action_matching_config(CONFIGS / name)
                self.assertEqual(config["rewards"], {"action_rate_space": "tanh"}, name)
                self.assertEqual(config["student"]["families"], ["stairs"], name)
                support = config_action_support(config)
                self.assertAlmostEqual(support.log_det, log_det, places=9, msg=name)
                self.assertEqual(support.joint_names, g1_joint_order(), name)

    def _student_overlay(self, directory: Path, rewards: object) -> Path:
        overlay = yaml.safe_load(
            (CONFIGS / "action_matching_stairs_kneeankle_box250m.yaml").read_text(
                encoding="utf-8"
            )
        )
        overlay["rewards"] = rewards
        shutil.copy(CONFIGS / "shared.yaml", directory / "shared.yaml")
        path = directory / "overlay.yaml"
        path.write_text(yaml.safe_dump(overlay), encoding="utf-8")
        return path

    def test_student_loader_refuses_other_rewards_keys_and_invalid_spaces(self) -> None:
        for rewards, fragment in (
            ({"joint_acc_space": "tanh"}, "joint_acc_space"),
            ({"action_rate_space": "physical"}, "action_rate_space"),
            (["tanh"], "mapping"),
        ):
            with (
                self.subTest(rewards=rewards),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = self._student_overlay(Path(directory), rewards)
                with self.assertRaisesRegex(ValueError, fragment):
                    load_action_matching_config(path)

    def test_retained_student_lane_scopes_the_route_the_same_way(self) -> None:
        # The multi-teacher candidate's validator lifts the same one key and nothing else.
        config = load_student_config(CONFIGS / "student.yaml")
        config["rewards"] = {"action_rate_space": "tanh"}
        validate_student_config(config)
        for rewards, fragment in (
            ({"joint_acc_space": "tanh"}, "joint_acc_space"),
            ({"action_rate_space": "physical"}, "action_rate_space"),
        ):
            with self.subTest(rewards=rewards):
                with self.assertRaisesRegex(ValueError, fragment):
                    validate_student_config(dict(config, rewards=rewards))


class TanhActionRateTests(unittest.TestCase):
    def setUp(self) -> None:
        generator = torch.Generator().manual_seed(0)
        self.latent = (
            torch.randn(64, 29, generator=generator, dtype=torch.float64) * 3.0
        )
        self.previous_latent = (
            torch.randn(64, 29, generator=generator, dtype=torch.float64) * 3.0
        )

    def test_unit_box_is_bit_identical_to_mjlab(self) -> None:
        action = torch.tanh(self.latent).float()
        previous = torch.tanh(self.previous_latent).float()
        routed = tanh_action_rate_l2(_env(action, previous), half_widths=(1.0,) * 29)
        self.assertTrue(torch.equal(routed, _mjlab_action_rate_l2(action, previous)))

    def test_offset_cancels_and_half_width_divides(self) -> None:
        bounds = g1_bounds("ctrlrange")
        b = torch.tensor(bounds.b, dtype=torch.float64)
        c = torch.tensor(bounds.c, dtype=torch.float64)
        action = b + c * torch.tanh(self.latent)
        previous = b + c * torch.tanh(self.previous_latent)
        expected = torch.sum(
            torch.square(torch.tanh(self.latent) - torch.tanh(self.previous_latent)),
            dim=1,
        )
        routed = tanh_action_rate_l2(_env(action, previous), half_widths=bounds.c)
        torch.testing.assert_close(routed, expected, rtol=1e-12, atol=1e-12)
        # And the raw mjlab term really is inflated by the box.
        self.assertTrue(bool((_mjlab_action_rate_l2(action, previous) > routed).all()))

    def test_mismatched_half_widths_refuse(self) -> None:
        action = torch.zeros(2, 29)
        with self.assertRaises(ValueError):
            tanh_action_rate_l2(_env(action, action), half_widths=(1.0,) * 28)

    def test_apply_keeps_the_weight_and_swaps_only_action_rate(self) -> None:
        mjlab_term = SimpleNamespace(
            func=_mjlab_action_rate_l2, weight=-0.05, params={}
        )
        other = SimpleNamespace(func=len, weight=-10.0, params={"x": 1})
        env_cfg = SimpleNamespace(
            rewards={"action_rate_l2": mjlab_term, "joint_pos_limits": other}
        )
        apply_action_rate_route(env_cfg, g1_bounds("rom").c)
        routed = env_cfg.rewards["action_rate_l2"]
        self.assertIs(routed.func, tanh_action_rate_l2)
        self.assertEqual(routed.weight, -0.05)
        self.assertEqual(routed.params, {"half_widths": g1_bounds("rom").c})
        self.assertIs(env_cfg.rewards["joint_pos_limits"], other)
        self.assertIs(mjlab_term.func, _mjlab_action_rate_l2)

    def test_apply_refuses_a_task_without_action_rate(self) -> None:
        with self.assertRaises(ValueError):
            apply_action_rate_route(SimpleNamespace(rewards={}), (1.0,) * 29)


if __name__ == "__main__":
    unittest.main()
