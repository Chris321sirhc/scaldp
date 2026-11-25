"""Fixed expert selection, no route queries, and family summaries through the real runner."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import torch
from tests.scripts.test_eval_routed_stratified_args import load_script, parse
from tests.trudi.test_routed_stratified import (
    FAMILIES,
    evaluate,
    make_runner,
    routed_settings,
    student_trainer,
)


class FixedExpertTests(unittest.TestCase):
    def test_fixed_expert_args_refuse_other_policies_box_and_wandb(self):
        module = load_script()
        for policy in ("student", "ppo"):
            with self.assertRaisesRegex(SystemExit, "requires --policy experts"):
                module.validate_checkpoint_args(
                    parse(module, "--policy", policy, "--fixed-expert", "waves")
                )
        for flags in (("--expert-action-mode", "box"), ("--wandb",)):
            with self.assertRaises(SystemExit):
                module.validate_checkpoint_args(
                    parse(
                        module,
                        "--policy",
                        "experts",
                        "--fixed-expert",
                        "waves",
                        "--protocol-checkpoint",
                        "/tmp/protocol.pt",
                        *flags,
                    )
                )
        module.validate_checkpoint_args(
            parse(
                module,
                "--policy",
                "experts",
                "--fixed-expert",
                "waves",
                "--protocol-checkpoint",
                "/tmp/protocol.pt",
            )
        )

    def test_only_selected_teacher_is_called_without_routing_or_clipping(self):
        module = load_script()
        teachers = {
            f: Mock(side_effect=AssertionError("off-family teacher queried"))
            for f in FAMILIES
        }
        teachers["waves"] = Mock(return_value=torch.full((8, 2), 4.0))
        router = SimpleNamespace(
            families=FAMILIES,
            teachers=teachers,
            deterministic_targets=Mock(side_effect=AssertionError("router queried")),
        )
        args = parse(module, "--policy", "experts", "--fixed-expert", "waves")
        trainer = module.expert_trainer(router, routed_settings(), None, args)
        obs = torch.arange(24).reshape(8, 3).float()
        torch.testing.assert_close(trainer.actor.sample(obs), torch.full((8, 2), 4.0))
        self.assertIs(trainer.actor_normalizer(obs), obs)
        router.deterministic_targets.assert_not_called()
        teachers["waves"].assert_called_once_with(obs)
        for f in FAMILIES[:-1]:
            teachers[f].assert_not_called()
        with self.assertRaisesRegex(SystemExit, "not in"):
            args.fixed_expert = "absent"
            module.expert_trainer(router, routed_settings(), None, args)

    def test_fixed_policy_keeps_grid_identity_and_first_episode_stamps(self):
        module = load_script()
        teachers = {f: (lambda obs: torch.full((len(obs), 2), 4.0)) for f in FAMILIES}
        router = SimpleNamespace(families=FAMILIES, teachers=teachers)
        trainer = module.expert_trainer(
            router,
            routed_settings(),
            None,
            parse(module, "--policy", "experts", "--fixed-expert", "waves"),
        )
        fixed, env = evaluate(make_runner(trainer))
        baseline, _ = evaluate(make_runner(student_trainer()))
        self.assertEqual(
            fixed["condition_fingerprint"], baseline["condition_fingerprint"]
        )
        self.assertEqual(
            fixed["episodes_detail"]["family"], baseline["episodes_detail"]["family"]
        )
        self.assertTrue(env.closed)
        for f in FAMILIES:
            self.assertEqual(fixed["by_family"][f]["episodes"], 4)
            length = 40 if f == "stairs" else 1000
            self.assertEqual(fixed["by_family"][f]["return_mean"], 9 * length)
            self.assertEqual(
                fixed["by_family"][f]["fall_rate"], 1.0 if f == "stairs" else 0.0
            )


if __name__ == "__main__":
    unittest.main()
