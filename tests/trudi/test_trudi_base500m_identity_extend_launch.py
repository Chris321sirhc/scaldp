"""Mechanical contract checks for the 2026-09-06-base500m-identity-extend campaign.

The extension continues the four 6756957 cells from their 200M-extension finals to a
500,000,000 whole-rollout budget. Plan 06-code Batch C migrated the one-off launcher
containers/kit-trudi-base500m-identity-extend.sbatch (deleted 2026-09-21) to the
campaign convention: the campaign values live in containers/kit/campaigns/
2026-09-06-base500m-identity-extend.env, the overlays in configs/campaigns/, and the
launch mechanics in the shared containers/kit/train.sbatch. Like its predecessors the
campaign is closed: cell mapping, resumed run dirs, budget, and verifier totals are
contract, not knobs -- asserted here against the .env. The per-cell curriculum seeds
stay under configs/trudi/curriculum-seed/ (shared with the 500M smoke campaign); the
.env header records the cell-to-seed mapping.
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
ENV = ROOT / "containers/kit/campaigns/2026-09-06-base500m-identity-extend.env"
PARENT_ENV = ROOT / "containers/kit/campaigns/2026-09-01-base100m-identity.env"
TRAIN_SBATCH = ROOT / "containers/kit/train.sbatch"
VERIFIER = ROOT / "containers/kit-trudi-verify-100m.py"
SHARED = ROOT / "configs/trudi/shared.yaml"
SLUG = "2026-09-06-base500m-identity-extend"
PARENT_JOB = "6756957"
ACTION_DIM = 29
NUM_ENVS = 4096
ROLLOUT = 128
BUDGET = 500_000_000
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


def resume_arg(cell: str, task: str, family: str) -> str:
    return (
        f"/workspace/logs/trudi/reverse/{task}/"
        f"base100m-identity-{family}-{PARENT_JOB}_{cell}_s0/model_final.pt"
    )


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
class Base500MIdentityConfigTests(unittest.TestCase):
    def test_all_four_overlays_pin_identity_exact_budget_and_conditions(self) -> None:
        import yaml

        from scaldp.config import load_config

        self.assertEqual(get_base_profile("canonical_reverse_base").format_version, 3)
        for _cell, task, family in CELLS:
            with self.subTest(task=task):
                path = ROOT / config_name(family)
                overlay = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(overlay["task_id"], task)
                self.assertEqual(overlay["terrain_family"], family)
                self.assertEqual(overlay["teacher"], family)
                self.assertEqual(overlay["training"]["total_transitions"], BUDGET)
                self.assertEqual(
                    overlay["evaluation"]["conditions"],
                    ["play_headline", "training_bridge"],
                )
                self.assertEqual(overlay["diffusion"]["action_bounds"], 1.0)

                config = load_config(path, SHARED)
                self.assertEqual(config["algorithm_profile"], "canonical_reverse_base")
                self.assertEqual(config["seed"], 0)
                self.assertEqual(config["training"]["rollout_steps"], ROLLOUT)
                # The extension cadence MUST equal the parent campaign's so the
                # artifact grid resumes in phase instead of re-firing old intervals.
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


class Base500MIdentityCampaignEnvTests(unittest.TestCase):
    """The .env carries every campaign value the deleted launcher pinned."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = ENV.read_text(encoding="utf-8")
        cls.values = _env_vars(cls.text)
        cls.parent_values = _env_vars(PARENT_ENV.read_text(encoding="utf-8"))

    def test_env_is_the_campaign_slug_and_pins_the_train_contract(self) -> None:
        self.assertEqual(self.values["CAMPAIGN"], SLUG)
        self.assertTrue(re.fullmatch(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$", SLUG))
        for key, expected in (
            ("ENTRY_POINT", "train_trudi_mjlab.py"),
            ("SEED", "0"),
            ("PARTITION", "gpu_h100_il"),
            ("TIME", "12:00:00"),
            ("ARRAY", "0-3"),
            ("PROFILE", "canonical_reverse_base"),
            ("NUM_ENVS", "4096"),
            ("ROLLOUT_STEPS", "128"),
            ("VIDEO_EVERY", "2"),
            ("SCALDP_ACTION_TORQUE_FRACTION", "0.25"),
            ("RUN_ALGO", "trudi-base"),
            ("RUN_PURPOSE", "resume"),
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

    def test_resume_is_pinned_to_the_6756957_parent_run_dirs(self) -> None:
        self.assertEqual(ITERATIONS, 954)
        self.assertEqual(COLLECTED, 500_170_752)
        for cell, task, family in CELLS:
            with self.subTest(cell=cell):
                # Every cell carries its own closed ARGS string; there is no
                # unprefixed default to inherit.
                args = self.values[f"CELL_{cell}_ARGS"]
                for flag in (
                    "--require-complete",
                    "--curriculum-audit --stop-on-signal",
                    "--expect-action-bounds-log-det 0.0",
                    f"--resume {resume_arg(cell, task, family)}",
                ):
                    self.assertIn(flag, args)
        # The parent campaign stays closed: the extension, not a knob on it, resumes.
        self.assertNotIn("--resume", self.parent_values.get("ARGS", ""))
        self.assertNotIn("RESUME", self.parent_values)
        self.assertNotIn("--max-iterations", self.text)

    def test_curriculum_seeds_are_recorded_per_cell_and_stay_put(self) -> None:
        for cell, _task, family in CELLS:
            with self.subTest(cell=cell):
                self.assertIn(
                    f"configs/trudi/curriculum-seed/{family}_base500m_seed.json",
                    self.text,
                )
        # Shared with the smoke campaign and pinned there by
        # tests/test_trudi_curriculum_seed.py: the files did not move.
        self.assertTrue(
            (ROOT / "configs/trudi/curriculum-seed/stairs_base500m_seed.json").is_file()
        )
        # The knob cannot ride the per-cell mechanism (env var, not a flag, and not a
        # train.sbatch cell name); the header must say so for the next operator.
        self.assertIn("cannot ride", self.text)

    def test_header_records_the_verifier_contract_and_the_accepted_gaps(self) -> None:
        # The old launcher retargeted the shared verifier via env, splitting the
        # missing-slot budget at the prior leg terminals with gap knobs 1/1/1.
        for fragment in (
            "VERIFY_ITERATIONS=954",
            "VERIFY_TARGET=500000000",
            "VERIFY_EVAL_COUNT=100",
            "VERIFY_MONITOR_COUNT=50",
            "VERIFY_CLIP_COUNT=50",
            "VERIFY_LEG_END_TRANSITIONS=",
            "100139008,200278016",
            "afterany:6769533",
            PARENT_JOB,
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.text)
        # Online-first contract (Chris, 2026-09-07): no forced-offline pin.
        self.assertNotIn("export WANDB_MODE=offline", self.text)


class Base500MIdentitySharedLauncherTests(unittest.TestCase):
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

    def test_shared_verifier_defaults_stay_the_parent_campaigns_strict(self) -> None:
        for fragment in (
            '_int_env("VERIFY_ITERATIONS", 191)',
            '_int_env("VERIFY_TARGET", 100_000_000)',
            '_int_env("VERIFY_EVAL_COUNT", 20)',
            '_int_env("VERIFY_MONITOR_COUNT", 10)',
            '_int_env("VERIFY_CLIP_COUNT", 10)',
            '_int_env("VERIFY_EVAL_MAX_GAP", 0)',
            '_int_env("VERIFY_MONITOR_MAX_GAP", 0)',
            '_int_env("VERIFY_CLIP_MAX_GAP", 0)',
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.verifier)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
