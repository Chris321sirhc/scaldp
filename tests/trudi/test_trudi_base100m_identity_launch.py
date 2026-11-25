"""Mechanical contract checks for the 2026-09-01-base100m-identity campaign.

Plan 06-code Batch C migrated the one-off launcher
containers/kit-trudi-base100m-identity.sbatch (deleted 2026-09-21) to the campaign
convention: the campaign values now live in containers/kit/campaigns/2026-09-01-
base100m-identity.env, the overlays in configs/campaigns/, and the launch mechanics in
the shared containers/kit/train.sbatch. These tests assert the same facts the old
launcher source-grep did, against the new homes.
"""

from __future__ import annotations

import math
import re
import unittest
from pathlib import Path

from scaldp.actions.bounds import resolve_action_bounds
from scaldp.trainers.base.registry import get_base_profile

try:
    import yaml

    HAS_YAML = True
except ImportError:  # pragma: no cover - host-only test environments may omit PyYAML
    HAS_YAML = False

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / "containers/kit/campaigns/2026-09-01-base100m-identity.env"
TRAIN_SBATCH = ROOT / "containers/kit/train.sbatch"
VERIFIER = ROOT / "containers/kit-trudi-verify-100m.py"
SHARED = ROOT / "configs/trudi/shared.yaml"
SLUG = "2026-09-01-base100m-identity"
ACTION_DIM = 29
NUM_ENVS = 4096
ROLLOUT = 128
BUDGET = 100_000_000
ITERATIONS = math.ceil(BUDGET / (NUM_ENVS * ROLLOUT))
COLLECTED = ITERATIONS * NUM_ENVS * ROLLOUT

# (cell, task, family): cell 0 is the unprefixed TASK/CONFIG default, cells 1-3 ride
# CELL_<n>_<NAME> overrides -- the same closed mapping the old launcher's case block
# carried.
CELLS = (
    ("0", "Unitree-G1-Stairs", "stairs"),
    ("1", "Unitree-G1-Slopes", "slopes"),
    ("2", "Unitree-G1-RandomRough", "rough"),
    ("3", "Unitree-G1-Waves", "waves"),
)


def config_name(family: str) -> str:
    return f"configs/campaigns/{SLUG}-{family}.yaml"


def _env_vars(source: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.fullmatch(r"export ([A-Za-z_][A-Za-z0-9_]*)=\"(.*)\"", stripped)
        assert match is not None, f"malformed .env line: {line!r}"
        values[match.group(1)] = match.group(2)
    return values


def _cell_var(values: dict[str, str], cell: str, name: str) -> str:
    if cell == "0":
        return values[name]
    return values[f"CELL_{cell}_{name}"]


@unittest.skipUnless(HAS_YAML, "PyYAML is required for merged-config checks")
class Base100MIdentityConfigTests(unittest.TestCase):
    def test_all_four_overlays_pin_identity_and_exact_budget(self) -> None:
        import yaml

        from scaldp.config import load_config

        shared = yaml.safe_load(SHARED.read_text(encoding="utf-8"))
        self.assertEqual(get_base_profile("canonical_reverse_base").format_version, 3)
        for _cell, task, family in CELLS:
            with self.subTest(task=task):
                path = ROOT / config_name(family)
                overlay = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(overlay["task_id"], task)
                self.assertEqual(overlay["terrain_family"], family)
                self.assertEqual(overlay["teacher"], family)
                self.assertEqual(overlay["training"]["total_transitions"], BUDGET)
                self.assertEqual(overlay["diffusion"]["action_bounds"], 1.0)

                config = load_config(path, SHARED)
                self.assertEqual(config["algorithm_profile"], "canonical_reverse_base")
                self.assertEqual(config["seed"], 0)
                self.assertEqual(config["training"]["rollout_steps"], ROLLOUT)
                self.assertEqual(
                    config["training"]["checkpoint_interval_transitions"], 50_000_000
                )
                self.assertEqual(
                    config["training"]["evaluation_interval_transitions"], 5_000_000
                )
                self.assertEqual(
                    config["monitor_current"]["interval_transitions"], 10_000_000
                )
                self.assertEqual(config["evaluation"]["max_episode_steps"], 1000)
                self.assertEqual(config["training"]["video_every_n_evaluations"], 2)
                bounds = resolve_action_bounds(
                    config["diffusion"]["action_bounds"], ACTION_DIM
                )
                self.assertEqual(bounds.log_det, 0.0)


class Base100MIdentityCampaignEnvTests(unittest.TestCase):
    """The .env carries every campaign value the deleted launcher pinned."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = ENV.read_text(encoding="utf-8")
        cls.values = _env_vars(cls.text)

    def test_env_is_the_campaign_slug_and_pins_the_train_contract(self) -> None:
        self.assertEqual(self.values["CAMPAIGN"], SLUG)
        self.assertTrue(re.fullmatch(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$", SLUG))
        for key, expected in (
            ("ENTRY_POINT", "train_trudi_mjlab.py"),
            ("SEED", "0"),
            ("PARTITION", "gpu_h100_il"),
            ("TIME", "04:00:00"),
            ("ARRAY", "0-3"),
            ("PROFILE", "canonical_reverse_base"),
            ("NUM_ENVS", "4096"),
            ("ROLLOUT_STEPS", "128"),
            ("VIDEO_EVERY", "2"),
            ("SCALDP_ACTION_TORQUE_FRACTION", "0.25"),
            ("RUN_ALGO", "trudi-base"),
        ):
            with self.subTest(key=key):
                self.assertEqual(self.values[key], expected)

    def test_array_is_exactly_the_closed_four_cell_mapping(self) -> None:
        for cell, task, family in CELLS:
            with self.subTest(cell=cell):
                self.assertEqual(_cell_var(self.values, cell, "TASK"), task)
                self.assertEqual(
                    _cell_var(self.values, cell, "CONFIG"), config_name(family)
                )
        self.assertIn("Cells: 0 Stairs, 1 Slopes,", self.text)

    def test_args_pin_the_identity_contract_and_no_budget_override(self) -> None:
        args = self.values["ARGS"]
        for flag in (
            "--require-complete",
            "--curriculum-audit --stop-on-signal",
            "--expect-action-bounds-log-det 0.0",
        ):
            with self.subTest(flag=flag):
                self.assertIn(flag, args)
        self.assertEqual(ITERATIONS, 191)
        self.assertEqual(COLLECTED, 100_139_008)
        self.assertIn("191 whole rollouts", self.text)
        self.assertIn("100,139,008 collected", self.text)
        self.assertNotIn("--max-iterations", self.text)
        self.assertNotIn("--resume", self.text)
        # Online-first contract (Chris, 2026-09-07): no forced-offline pin.
        self.assertNotIn("export WANDB_MODE=offline", self.text)
        self.assertIn("online-first", self.text)

    def test_header_records_the_history_and_the_verifier_contract(self) -> None:
        # Provenance that survived the launcher: the 6756957 campaign, its verifier
        # false positive, the 6769015 re-check, and the retargeted verifier totals.
        for fragment in (
            "6756957",
            "6769015",
            "kit-trudi-verify-100m.py",
            "evals 20, monitors 10, clips 10",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.text)


class Base100MIdentitySharedLauncherTests(unittest.TestCase):
    """The shared launcher still enforces the mechanical half of the contract."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = TRAIN_SBATCH.read_text(encoding="utf-8")
        cls.verifier = VERIFIER.read_text(encoding="utf-8")

    def test_train_sbatch_fails_closed_and_pins_the_entry_point(self) -> None:
        self.assertIn(
            "for var in CAMPAIGN CONFIG TASK ENTRY_POINT SEED PARTITION TIME RUN_PURPOSE",
            self.source,
        )
        self.assertIn(
            "train_trudi_mjlab.py|train_trudi_action_matching.py", self.source
        )
        self.assertNotIn("--max-iterations", self.source)

    def test_run_directory_derives_from_the_campaign_slug(self) -> None:
        # The run lookup locks each campaign cell to its first §4.1 display
        # name, then uses that immutable name as the directory basename.
        self.assertIn('RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"', self.source)
        self.assertIn(
            'lookup="$(bash "$REPO/containers/kit/run-lookup.sh"', self.source
        )
        self.assertIn('"$cell_id" "$SEED" "$array_job" "$RUN_NAME")"', self.source)
        self.assertIn('run_rel="${run_dir#"$LOGS"/}"', self.source)
        self.assertIn('run_dir_container="/workspace/logs/$run_rel"', self.source)
        self.assertIn('--run-dir "$run_dir_container"', self.source)

    def test_shared_verifier_defaults_stay_the_parent_campaigns(self) -> None:
        for fragment in (
            '_int_env("VERIFY_ITERATIONS", 191)',
            '_int_env("VERIFY_TARGET", 100_000_000)',
            "TRANSITIONS_PER_ITERATION = 4096 * 128",
            'RUN_DIR / "run_complete.json"',
            '"trudi-run-complete/v1"',
            '_int_env("VERIFY_EVAL_MAX_GAP", 0)',
            '_int_env("VERIFY_MONITOR_MAX_GAP", 0)',
            '_int_env("VERIFY_CLIP_MAX_GAP", 0)',
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.verifier)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
