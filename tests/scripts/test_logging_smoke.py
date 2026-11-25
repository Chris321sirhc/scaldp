"""Exercise the smoke checker with finite per-family update rows."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.logging_smoke import check_run
from scaldp.runs.logging_contract import Context, environment_keys, keys


class LoggingSmokeTests(unittest.TestCase):
    def check_family(self, family, *, omitted=(), added=(), completed=True):
        manifest = {
            "ppo": "ppo",
            "base": "l1-trudi-base",
            "student": "l2-trudi-student",
            "candidate": "l2-candidate-a",
        }[family]
        action_keys = {
            "Episode_Metrics/action_abs_mean",
            "Episode_Metrics/action_nominal_exceedance",
            "Episode_Metrics/action_saturation",
        }
        ctx = Context(
            env_keys=tuple(
                key
                for key in environment_keys("g1", support_bounded=family != "ppo")
                if not completed or key not in action_keys
            ),
            families=("stairs", "slopes", "rough", "waves")
            if family == "candidate"
            else ("stairs",),
            support_bounded=family != "ppo",
            guided_kd_enabled=False,
            episode_history=completed,
            rollout_completions=completed,
            allow_empty=(
                "actor_parameter",
                "valid_family",
                "active_family",
                "visited_family",
            ),
        )
        required, optional = keys(
            manifest, context=ctx, diagnostics=() if family == "ppo" else ("eta_bound",)
        )
        if family == "candidate":
            required |= {key for key in optional if key.startswith("trudi/eta_bound/")}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "logging.json").write_text(
                json.dumps(
                    {
                        "video": {"enabled": False},
                        "eval": {"enabled": False, "reason": "test"},
                        "checkpoint": {"resolved_interval_iterations": 1},
                    }
                )
            )
            (root / "resolved_config.yaml").write_text(
                "guided_distillation:\n  lambda: 0\n"
            )
            (root / "model_final.pt").touch()
            rows = []
            for iteration in range(2):
                row = dict.fromkeys(required - set(omitted), 1.0)
                row.update(dict.fromkeys(added, 1.0))
                row.update(iteration=iteration, transitions=iteration * 32)
                rows.append(json.dumps(row))
            # Zero-KD Candidate requires a registry evaluation even when media
            # event requirements are disabled for this bounded unit fixture.
            if family == "candidate":
                eval_keys, _ = keys(manifest, "eval_single", context=ctx)
                row = dict.fromkeys(eval_keys, 1.0)
                row.update(iteration=1, transitions=32)
                rows.append(json.dumps(row))
            (root / "metrics.jsonl").write_text("\n".join(rows))
            with patch(
                "scaldp.trainers.base.create_base_trainer",
                return_value=SimpleNamespace(
                    actor=SimpleNamespace(named_parameters=lambda: ())
                ),
            ):
                return check_run(root, family, require_events=False)

    def test_ppo_accepts_sparse_action_keys_before_completion(self):
        self.assertEqual(
            self.check_family(
                "ppo",
                completed=False,
                added=(
                    "Episode_Metrics/action_abs_mean",
                    "Episode_Metrics/action_nominal_exceedance",
                ),
            )["events"]["update"],
            2,
        )

    def test_ppo_accepts_required_applied_action_keys(self):
        self.assertEqual(self.check_family("ppo")["events"]["update"], 2)

    def test_ppo_rejects_each_missing_required_action_key(self):
        for key in ("action_abs_mean", "action_nominal_exceedance"):
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                self.check_family("ppo", omitted=("Episode_Metrics/" + key,))

    def test_unbounded_ppo_rejects_saturation(self):
        with self.assertRaisesRegex(AssertionError, "unexpected=.*action_saturation"):
            self.check_family("ppo", added=("Episode_Metrics/action_saturation",))

    def test_other_families_accept_bounded_action_keys(self):
        for family in ("base", "student", "candidate"):
            with self.subTest(family=family):
                self.assertEqual(self.check_family(family)["events"]["update"], 2)

    def test_bounded_families_require_saturation(self):
        for family in ("base", "student", "candidate"):
            with (
                self.subTest(family=family),
                self.assertRaisesRegex(AssertionError, "missing=.*action_saturation"),
            ):
                self.check_family(
                    family, omitted=("Episode_Metrics/action_saturation",)
                )
