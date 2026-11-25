"""`--policy ppo` argument rules for the routed stratified evaluator (hub brief CQ).

Loads the real script module and drives `build_parser` plus the extracted
`validate_checkpoint_args`, so the rules the evaluator enforces before anything
loads are pinned without running a rollout.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/eval_routed_stratified.py"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "eval_routed_stratified_under_test", SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return sys.modules.get(spec.name, module)


def parse(module, *flags: str):
    return module.build_parser().parse_args(
        ["Unitree-Go2-Rough-G1Cmd", "--output", "out.json", *flags]
    )


class ArgumentParsingTests(unittest.TestCase):
    def test_ppo_parses_with_both_checkpoints_and_defaults(self):
        module = load_script()
        args = parse(
            module,
            "--policy",
            "ppo",
            "--checkpoint",
            "model_9999.pt",
            "--protocol-checkpoint",
            "protocol.pt",
        )
        self.assertEqual(args.policy, "ppo")
        self.assertEqual(args.sampler, "ode")
        self.assertEqual(args.episodes, 200)
        self.assertIsNone(args.clips)

    def test_ppo_requires_both_checkpoints(self):
        module = load_script()
        with self.assertRaisesRegex(SystemExit, "protocol-checkpoint"):
            module.validate_checkpoint_args(parse(module, "--policy", "ppo"))
        missing_policy = parse(
            module, "--policy", "ppo", "--checkpoint", "model_9999.pt"
        )
        with self.assertRaisesRegex(SystemExit, "protocol-checkpoint"):
            module.validate_checkpoint_args(missing_policy)

    def test_ppo_accepts_matched_family_clips(self):
        module = load_script()
        args = parse(
            module,
            "--policy",
            "ppo",
            "--checkpoint",
            "model_9999.pt",
            "--protocol-checkpoint",
            "protocol.pt",
            "--clips",
            "clips-dir",
            "--clip-policy",
            "ppo",
        )
        module.validate_checkpoint_args(
            args
        )  # no refusal: the recorder is actor-agnostic

    def test_student_and_experts_rules_are_unchanged(self):
        module = load_script()
        module.validate_checkpoint_args(
            parse(module, "--policy", "student", "--checkpoint", "s.pt")
        )
        module.validate_checkpoint_args(
            parse(module, "--policy", "experts", "--protocol-checkpoint", "p.pt")
        )
        with self.assertRaisesRegex(SystemExit, "student takes --checkpoint"):
            module.validate_checkpoint_args(
                parse(module, "--policy", "student", "--protocol-checkpoint", "p.pt")
            )
        with self.assertRaisesRegex(SystemExit, "experts takes --protocol-checkpoint"):
            module.validate_checkpoint_args(
                parse(module, "--policy", "experts", "--checkpoint", "s.pt")
            )


class TrainingSeedTests(unittest.TestCase):
    """The ppo arm reads its training seed from params/agent.yaml and never defaults."""

    def _run_dir(self, tmp: Path, agent_yaml: str | None) -> Path:
        run = tmp / "run"
        (run / "params").mkdir(parents=True)
        if agent_yaml is not None:
            (run / "params" / "agent.yaml").write_text(agent_yaml, encoding="utf-8")
        return run

    def test_seed_comes_from_agent_yaml(self):
        import tempfile

        module = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            run = self._run_dir(Path(tmp), "seed: 3\nnum_mini_batches: 4\n")
            self.assertEqual(module._training_seed(str(run / "model_9999.pt")), 3)

    def test_missing_agent_yaml_is_fatal(self):
        import tempfile

        module = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            run = self._run_dir(Path(tmp), None)
            with self.assertRaisesRegex(SystemExit, r"params/agent.yaml"):
                module._training_seed(str(run / "model_9999.pt"))

    def test_non_integer_seed_is_fatal(self):
        import tempfile

        module = load_script()
        for text in ("seed: none\n", "run_name: x\n", "seed: true\n"):
            with (
                tempfile.TemporaryDirectory() as tmp,
                self.assertRaisesRegex(SystemExit, "integer 'seed'"),
            ):
                run = self._run_dir(Path(tmp), text)
                module._training_seed(str(run / "model_9999.pt"))

    def test_unparseable_agent_yaml_is_fatal(self):
        import tempfile

        module = load_script()
        with tempfile.TemporaryDirectory() as tmp:
            run = self._run_dir(Path(tmp), "seed: [1, 2\n")
            with self.assertRaisesRegex(SystemExit, "could not read"):
                module._training_seed(str(run / "model_9999.pt"))


class PpoIdentityTests(unittest.TestCase):
    """A ppo record carries its own identity; the protocol's stays under protocol_*."""

    def test_arm_token_from_the_run_dir_name(self):
        module = load_script()
        self.assertEqual(
            module._ppo_arm(
                "logs/rsl_rl/go2_velocity/go2.g1cmd.ppo-mixed-uniformnoise-s0-job7436413-0/model_9999.pt"
            ),
            "mixed-ppo",
        )
        self.assertEqual(
            module._ppo_arm(
                "logs/rsl_rl/go2_velocity/go2.g1cmd.ppo-rough-uniformnoise-s0-job7353279-3/model_9999.pt"
            ),
            "rough-ppo",
        )
        self.assertEqual(
            module._ppo_arm("artifacts/go2_teachers/go2_rough_g1cmd/model_9999.pt"),
            "ppo",
        )

    def test_identity_fields_own_labels_protocol_under_protocol_keys(self):
        module = load_script()
        config = {
            "run_labels": {
                "algorithm": "trudi-base",
                "arm": "candidate-a-zero-kd",
                "kd_lambda": 0.0,
            },
            "guided_distillation": {"lambda": 0.0},
        }
        fields = module._ppo_identity(
            config,
            "run/go2.g1cmd.ppo-mixed-uniformnoise-s0-job7436413-0/model_9999.pt",
            0,
        )
        self.assertEqual(
            fields["run_labels"],
            {"algorithm": "ppo", "arm": "mixed-ppo", "training_seed": 0},
        )
        self.assertEqual(fields["protocol_run_labels"], config["run_labels"])
        self.assertEqual(fields["protocol_kd_lambda"], 0.0)
        self.assertNotIn("kd_lambda", fields)

    def test_identity_config_leaves_the_protocol_config_untouched(self):
        import copy

        module = load_script()
        config = {
            "run_labels": {"algorithm": "trudi-base", "arm": "candidate-a-zero-kd"},
            "guided_distillation": {"lambda": 0.0},
            "terrain": {"num_rows": 10},
        }
        frozen = copy.deepcopy(config)
        identity = module._ppo_identity(
            config, "run/go2.g1cmd.ppo-mixed-uniformnoise-s0-job7436413-0/m.pt", 3
        )
        logged = module._identity_config(config, identity)
        self.assertEqual(
            config, frozen
        )  # the env build and protocol digest keep the original
        self.assertEqual(logged["run_labels"]["algorithm"], "ppo")
        self.assertEqual(logged["protocol_run_labels"], frozen["run_labels"])
        self.assertEqual(logged["protocol_kd_lambda"], 0.0)
        self.assertNotIn("kd_lambda", logged)
        self.assertEqual(logged["terrain"], frozen["terrain"])


if __name__ == "__main__":
    unittest.main()
