"""Contract checks for the two-leg 2026-09-27 Go2 run-identity smoke recipes."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLUGS = ("2026-09-27-run-identity-base-v2", "2026-09-27-run-identity-student-v2")
TASK = "Unitree-Go2-Stairs-G1Cmd"
TEACHER_MANIFEST = "configs/go2_teachers/artifacts.json"
TEACHER_SHA256 = "2e3ff3b9265731ce20cf450a3d44e8c26c6afdb5f4d6a7f3e6ca0541d78ceecb"


def campaign_config(slug: str, leg: str) -> Path:
    return ROOT / "configs/campaigns" / f"{slug}-{leg}.yaml"


def _env_exports(path: Path) -> dict[str, str]:
    """Read exports via Bash so this checks shell syntax and actual values."""
    result = subprocess.run(
        ["bash", "-c", 'set -euo pipefail; source "$1"; env -0', "bash", str(path)],
        check=True,
        capture_output=True,
        text=False,
    )
    values = {}
    for entry in result.stdout.split(b"\0"):
        if entry and b"=" in entry:
            key, value = entry.split(b"=", 1)
            values[key.decode()] = value.decode()
    return values


class RunIdentitySmokeResolvedConfigTests(unittest.TestCase):
    """Use the production config loaders; these tests belong in the CPU image."""

    def test_initial_and_extended_resolve_identically_except_for_budget(self) -> None:
        from scaldp.supervision.action_matching_config import (
            load_action_matching_config,
        )
        from scaldp.config import load_config

        for slug in SLUGS:
            loader = load_config if "-base-v2" in slug else load_action_matching_config
            initial = loader(campaign_config(slug, "initial"))
            extended = loader(campaign_config(slug, "extended"))
            expected_initial = copy.deepcopy(initial)
            expected_extended = copy.deepcopy(extended)
            expected_initial["training"]["total_transitions"] = 0
            expected_extended["training"]["total_transitions"] = 0
            with self.subTest(slug=slug):
                self.assertEqual(expected_initial, expected_extended)
                self.assertEqual(initial["training"]["total_transitions"], 16384)
                self.assertEqual(extended["training"]["total_transitions"], 16640)
                self.assertEqual(initial["training"]["rollout_steps"], 16)
                self.assertEqual(
                    initial["training"]["checkpoint_interval_transitions"], 128
                )
                self.assertGreater(
                    initial["training"]["evaluation_interval_transitions"], 16640
                )
                self.assertEqual(initial["training"]["minibatches"], 1)
                samples_per_update = 2 * initial["training"]["rollout_steps"]
                self.assertEqual(samples_per_update, 32)
                self.assertGreaterEqual(
                    samples_per_update, initial["training"]["minibatches"]
                )
                self.assertEqual(
                    samples_per_update % initial["training"]["minibatches"], 0
                )
                self.assertEqual(initial["evaluation"]["episodes"], 0)
                self.assertEqual(initial["training"]["video_every_n_evaluations"], 0)
                self.assertFalse(initial["monitor_current"]["enabled"])
                self.assertEqual(initial["task_id"], TASK)
                self.assertEqual(
                    initial["contract"],
                    {
                        "actor_observation_dim": 234,
                        "critic_observation_dim": 261,
                        "action_dim": 12,
                        "control_frequency_hz": 50,
                    },
                )

    def test_student_keeps_teacher_pin_and_disables_stairs_slice(self) -> None:
        from scaldp.supervision.action_matching_config import (
            load_action_matching_config,
        )
        from scaldp.supervision.manifests import load_teacher_records

        config = load_action_matching_config(campaign_config(SLUGS[1], "initial"))
        self.assertEqual(config["teacher_manifest"], TEACHER_MANIFEST)
        self.assertFalse(config["evaluation"]["stairs_slice"]["enabled"])
        manifest = json.loads((ROOT / TEACHER_MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(manifest["contract"]["actor_observation_dim"], 234)
        self.assertEqual(manifest["contract"]["critic_observation_dim"], 261)
        self.assertEqual(manifest["contract"]["action_dim"], 12)
        self.assertEqual(manifest["contract"]["control_frequency_hz"], 50)
        record = load_teacher_records(
            ROOT / TEACHER_MANIFEST, require_all_families=False
        )
        # Slopes, rough and waves joined the manifest on 2026-09-29 (H-E45); the
        # student's stairs row and its pin are unchanged.
        self.assertEqual(
            set(record),
            {
                "go2_stairs_g1cmd",
                "go2_slopes_g1cmd",
                "go2_rough_g1cmd",
                "go2_waves_g1cmd",
            },
        )
        teacher = record["go2_stairs_g1cmd"]
        self.assertEqual(teacher.relative_path, "go2_stairs_g1cmd/model_9999.pt")
        self.assertEqual(teacher.sha256, TEACHER_SHA256)
        self.assertEqual(
            (teacher.task_id, teacher.container_checkpoint),
            (TASK, "artifacts/go2_teachers/go2_stairs_g1cmd/model_9999.pt"),
        )


class RunIdentitySmokeEnvTests(unittest.TestCase):
    def test_env_files_pin_the_first_leg_values_and_valid_shell(self) -> None:
        expected = {
            "PARTITION": "gpu_h100_short",
            "TIME": "00:04:00",
            "RUN_PURPOSE": "smoke",
            "TASK": TASK,
            "SEED": "0",
            "NUM_ENVS": "2",
            "ROLLOUT_STEPS": "16",
            "VIDEO_EVERY": "0",
            "WANDB_MODE": "online",
            "ARGS": "--stop-on-signal",
        }
        for slug in SLUGS:
            path = ROOT / "containers/kit/campaigns" / f"{slug}.env"
            with self.subTest(slug=slug):
                subprocess.run(["bash", "-n", str(path)], check=True)
                exports = _env_exports(path)
                self.assertEqual(exports["CAMPAIGN"], slug)
                for key, value in expected.items():
                    self.assertEqual(exports[key], value)
                is_student = "-student-v2" in slug
                self.assertEqual(
                    exports["RUN_ALGO"],
                    "trudi-action-matching" if is_student else "trudi-base",
                )
                self.assertEqual(
                    exports["ENTRY_POINT"],
                    "train_trudi_action_matching.py"
                    if is_student
                    else "train_trudi_mjlab.py",
                )
                self.assertEqual(
                    exports["CONFIG"], f"configs/campaigns/{slug}-initial.yaml"
                )
                self.assertRegex(slug, r"^2026-09-27-run-identity-(base|student)-v2$")
                self.assertNotRegex(
                    exports["ARGS"], r"--(?:max-iterations|smoke|resume)\b"
                )
                source = path.read_text(encoding="utf-8")
                normalized_source = " ".join(source.split())
                self.assertIn(
                    "plain sbatch overriding TIME and CONFIG", normalized_source
                )
                self.assertIn("# the intentional extension", normalized_source)
                self.assertIn("Never pass --export", normalized_source)


if __name__ == "__main__":
    unittest.main()
