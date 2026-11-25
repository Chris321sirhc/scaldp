"""Run names: kit-naming.sh against the frozen convention table (brief AM).

The G1 rows were captured from `main`'s kit-naming.sh BEFORE the robot axis
edited it (commit 5794234 base); they must stay byte-identical. The two Ant rows
are the one intended change: they gain exactly the `ant.` prefix. Everything here
runs the real script in bash -- no Python reimplementation of the grammar.
"""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT_NAMING = ROOT / "containers/kit-naming.sh"


def run_naming(task: str, **overrides: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(overrides)
    return subprocess.run(
        [
            "bash",
            "-c",
            f'set -u; source "{KIT_NAMING}"; kit_run_name "$1"',
            "kit-naming",
            task,
        ],
        capture_output=True,
        text=True,
        env=env,
    )


def run_slug(task: str) -> str:
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'set -u; source "{KIT_NAMING}"; kit_terrain_slug "$1"',
            "kit-naming",
            task,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def run_fields(task: str, **overrides: str) -> subprocess.CompletedProcess:
    """kit_export_wandb_fields: the one group rule and the tag set (H-E31)."""
    env = dict(os.environ)
    env.update(overrides)
    return subprocess.run(
        [
            "bash",
            "-c",
            f'set -u; source "{KIT_NAMING}"; kit_export_wandb_fields "$1"; '
            'printf \'%s\\n%s\\n%s\\n\' "$WANDB_RUN_GROUP" "$WANDB_JOB_TYPE" "$WANDB_TAGS"',
            "kit-naming",
            task,
        ],
        capture_output=True,
        text=True,
        env=env,
    )


# Frozen from `main` before the robot-axis edit of kit-naming.sh (2026-09-24,
# base 5794234^). RUN_UID is pinned in every row because the derived uid embeds
# the pid off-cluster. Never derive these from the script: the comparison is the
# point.
FROZEN_G1_NAMES = [
    (
        "Unitree-G1-Stairs",
        {"SEED": "0", "RUN_UID": "jobX-1"},
        "ppo-stairs-uniformnoise-s0-jobX-1",
    ),
    (
        "Unitree-G1-Slopes",
        {"SEED": "1", "RUN_UID": "jobX-2"},
        "ppo-slopes-uniformnoise-s1-jobX-2",
    ),
    (
        "Unitree-G1-RandomRough",
        {"SEED": "2", "RUN_UID": "jobX-3"},
        "ppo-rough-uniformnoise-s2-jobX-3",
    ),
    (
        "Unitree-G1-Waves",
        {"SEED": "0", "RUN_UID": "jobX-4"},
        "ppo-waves-uniformnoise-s0-jobX-4",
    ),
    (
        "Unitree-G1-Rough",
        {"SEED": "0", "RUN_UID": "jobX-5"},
        "ppo-mixed-uniformnoise-s0-jobX-5",
    ),
    (
        "Unitree-G1-RoughOnly",
        {"SEED": "0", "RUN_UID": "jobX-6"},
        "ppo-rough-uniformnoise-s0-jobX-6",
    ),
    (
        "Unitree-G1-Stairs-Clean",
        {"SEED": "0", "RUN_UID": "jobX-7"},
        "ppo-stairs-nonoise-s0-jobX-7",
    ),
    (
        "Unitree-G1-Stairs-Noisy2",
        {"SEED": "0", "RUN_UID": "jobX-8"},
        "ppo-stairs-stickynoise-s0-jobX-8",
    ),
    (
        "Unitree-G1-Stairs-TeacherBox",
        {"SEED": "0", "RUN_UID": "jobX-9"},
        "ppo-stairs-teacherbox-uniformnoise-s0-jobX-9",
    ),
    (
        "Unitree-G1-Stairs",
        {
            "RUN_KIND": "eval",
            "RUN_PURPOSE": "smoke",
            "RUN_ENV": "brokenenv",
            "RUN_ALGO": "trudi-action-matching",
            "SEED": "0",
            "RUN_UID": "jobX-10",
        },
        "brokenenv.eval.smoke.trudi-action-matching-stairs-uniformnoise-s0-jobX-10",
    ),
    (
        "Unitree-G1-Stairs",
        {"RUN_TAG": "corrected-v1", "SEED": "2", "RUN_UID": "jobX-11"},
        "corrected-v1.ppo-stairs-uniformnoise-s2-jobX-11",
    ),
    (
        "Unitree-G1-Waves",
        {
            "RUN_TERRAIN": "waves",
            "RUN_MODE": "nonoise",
            "SEED": "1",
            "RUN_UID": "jobX-12",
        },
        "ppo-waves-nonoise-s1-jobX-12",
    ),
]

# The one intended change (brief AM): Ant gains exactly `ant.`. The expected
# value is the captured pre-change name with the prefix prepended, so this table
# pins both sides of the transition.
FROZEN_ANT_NAMES = [
    (
        "Ant-Flat",
        {"SEED": "0", "RUN_UID": "jobX-13"},
        "ppo-ant-flat-uniformnoise-s0-jobX-13",
        "ant.ppo-ant-flat-uniformnoise-s0-jobX-13",
    ),
    (
        "Ant-Flat",
        {"RUN_ALGO": "trudi-action-matching", "SEED": "1000", "RUN_UID": "job7060115"},
        "trudi-action-matching-ant-flat-uniformnoise-s1000-job7060115",
        "ant.trudi-action-matching-ant-flat-uniformnoise-s1000-job7060115",
    ),
]

# New in the Go2 lane (H-E27 Phase D): Go2 gains the `go2.` robot prefix and, on
# the recipe-A `-G1Cmd` task ids, the `g1cmd.` recipe prefix. Frozen rows, same
# rule as G1: never derive these from the script. The last row is the id that
# used to fail loudly in the unknown-robot test; it names correctly now.
FROZEN_GO2_NAMES = [
    (
        "Unitree-Go2-Stairs",
        {"SEED": "0", "RUN_UID": "jobX-15"},
        "go2.ppo-stairs-uniformnoise-s0-jobX-15",
    ),
    (
        "Unitree-Go2-Stairs-Clean",
        {"SEED": "0", "RUN_UID": "jobX-16"},
        "go2.ppo-stairs-nonoise-s0-jobX-16",
    ),
    (
        "Unitree-Go2-Stairs-G1Cmd",
        {"SEED": "0", "RUN_UID": "jobX-17"},
        "go2.g1cmd.ppo-stairs-uniformnoise-s0-jobX-17",
    ),
    (
        "Unitree-Go2-Stairs-G1Cmd-Clean",
        {"SEED": "0", "RUN_UID": "jobX-18"},
        "go2.g1cmd.ppo-stairs-nonoise-s0-jobX-18",
    ),
    (
        "Unitree-Go2-Rough",
        {"SEED": "0", "RUN_UID": "jobX-19"},
        "go2.ppo-mixed-uniformnoise-s0-jobX-19",
    ),
    # H-E42: recipe A on the other three families, as the expert campaign names them.
    (
        "Unitree-Go2-Slopes-G1Cmd",
        {"SEED": "0", "RUN_UID": "jobX-30"},
        "go2.g1cmd.ppo-slopes-uniformnoise-s0-jobX-30",
    ),
    (
        "Unitree-Go2-Slopes-G1Cmd-Clean",
        {"SEED": "1", "RUN_UID": "jobX-31"},
        "go2.g1cmd.ppo-slopes-nonoise-s1-jobX-31",
    ),
    (
        "Unitree-Go2-RandomRough-G1Cmd",
        {"SEED": "2", "RUN_UID": "jobX-32"},
        "go2.g1cmd.ppo-rough-uniformnoise-s2-jobX-32",
    ),
    (
        "Unitree-Go2-RandomRough-G1Cmd-Clean",
        {"SEED": "0", "RUN_UID": "jobX-33"},
        "go2.g1cmd.ppo-rough-nonoise-s0-jobX-33",
    ),
    (
        "Unitree-Go2-Waves-G1Cmd",
        {"SEED": "1", "RUN_UID": "jobX-34"},
        "go2.g1cmd.ppo-waves-uniformnoise-s1-jobX-34",
    ),
    (
        "Unitree-Go2-Waves-G1Cmd-Clean",
        {"SEED": "2", "RUN_UID": "jobX-35"},
        "go2.g1cmd.ppo-waves-nonoise-s2-jobX-35",
    ),
    (
        "Unitree-Go2-Waves-G1Cmd",
        {"RUN_PURPOSE": "smoke", "SEED": "0", "RUN_UID": "jobX-36"},
        "go2.g1cmd.smoke.ppo-waves-uniformnoise-s0-jobX-36",
    ),
    (
        # H-E32's teacherbox task through the campaign launcher: the recipe
        # prefix stays the prefix even when an action-variant suffix follows
        # -G1Cmd, and the terrain slug carries only the variant (review fix,
        # H-E31) -- the same shape as the G1 Stairs-TeacherBox row above.
        "Unitree-Go2-Stairs-G1Cmd-TeacherBox",
        {"RUN_ALGO": "trudi-base", "SEED": "0", "RUN_UID": "jobX-20"},
        "go2.g1cmd.trudi-base-stairs-teacherbox-uniformnoise-s0-jobX-20",
    ),
]

FROZEN_GO2_DEPTH_NAMES = [
    (
        "Unitree-Go2-Rough-G1Cmd-Depth",
        {"RUN_ALGO": "ppo", "SEED": "0", "RUN_UID": "jobX-43"},
        "go2-depth.g1cmd.ppo-mixed-uniformnoise-s0-jobX-43",
    ),
    (
        "Unitree-Go2-Stairs-G1Cmd-Depth",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_KIND": "eval",
            "RUN_PURPOSE": "probe",
            "SEED": "0",
            "RUN_UID": "jobX-44",
        },
        "go2-depth.g1cmd.eval.probe.trudi-base-stairs-uniformnoise-s0-jobX-44",
    ),
    # N1: the privileged-teacher routes' terrain tokens (the same rows the twin
    # matrix pins; this file runs the shell, that one compares both sides).
    (
        "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
        {"RUN_ALGO": "ppo", "RUN_PURPOSE": "smoke", "SEED": "0", "RUN_UID": "jobX-45"},
        "go2-depth.g1cmd.smoke.ppo-stairs-depth-privileged-uniformnoise-s0-jobX-45",
    ),
    (
        "Unitree-Go2-Rough-G1Cmd-Depth-Privileged",
        {"RUN_ALGO": "ppo", "SEED": "0", "RUN_UID": "jobX-46"},
        "go2-depth.g1cmd.ppo-rough-depth-privileged-uniformnoise-s0-jobX-46",
    ),
]

# Recipe A on Go2 must be marked with exactly the `g1cmd.` infix, the way the Ant
# rows pin exactly `ant.`: the expected name is the unmarked one with `go2.`
# spliced to `go2.g1cmd.` and nothing else moved.
FROZEN_GO2_RECIPE_SPLICES = [
    (
        "Unitree-Go2-Stairs-G1Cmd",
        {"SEED": "0", "RUN_UID": "jobX-17"},
        "go2.ppo-stairs-uniformnoise-s0-jobX-17",
        "go2.g1cmd.ppo-stairs-uniformnoise-s0-jobX-17",
    ),
    (
        "Unitree-Go2-Stairs-G1Cmd-Clean",
        {"SEED": "0", "RUN_UID": "jobX-18"},
        "go2.ppo-stairs-nonoise-s0-jobX-18",
        "go2.g1cmd.ppo-stairs-nonoise-s0-jobX-18",
    ),
]


class FrozenG1NameTests(unittest.TestCase):
    def test_every_frozen_g1_name_is_byte_identical(self) -> None:
        for task, overrides, expected in FROZEN_G1_NAMES:
            with self.subTest(task=task, overrides=overrides):
                result = run_naming(task, **overrides)
                self.assertEqual((result.returncode, result.stderr), (0, ""))
                self.assertEqual(result.stdout.strip(), expected)


class AntPrefixTests(unittest.TestCase):
    def test_ant_gains_exactly_the_ant_dot_prefix(self) -> None:
        for task, overrides, before, after in FROZEN_ANT_NAMES:
            with self.subTest(task=task, overrides=overrides):
                result = run_naming(task, **overrides)
                self.assertEqual((result.returncode, result.stderr), (0, ""))
                self.assertEqual(result.stdout.strip(), after)
                self.assertEqual(
                    after, f"ant.{before}", "the change must be exactly the prefix"
                )


class Go2NameTests(unittest.TestCase):
    def test_every_frozen_go2_name_matches(self) -> None:
        for task, overrides, expected in FROZEN_GO2_NAMES:
            with self.subTest(task=task, overrides=overrides):
                result = run_naming(task, **overrides)
                self.assertEqual((result.returncode, result.stderr), (0, ""))
                self.assertEqual(result.stdout.strip(), expected)

    def test_depth_go2_uses_the_depth_robot_token(self) -> None:
        for task, overrides, expected in FROZEN_GO2_DEPTH_NAMES:
            with self.subTest(task=task):
                result = run_naming(task, **overrides)
                self.assertEqual((result.returncode, result.stderr), (0, ""))
                self.assertEqual(result.stdout.strip(), expected)


class Go2RecipePrefixTests(unittest.TestCase):
    def test_recipe_a_gains_exactly_the_g1cmd_infix(self) -> None:
        for task, overrides, before, after in FROZEN_GO2_RECIPE_SPLICES:
            with self.subTest(task=task, overrides=overrides):
                result = run_naming(task, **overrides)
                self.assertEqual((result.returncode, result.stderr), (0, ""))
                self.assertEqual(result.stdout.strip(), after)
                self.assertEqual(
                    after,
                    before.replace("go2.", "go2.g1cmd.", 1),
                    "the change must be exactly the g1cmd infix",
                )


class UnknownRobotTests(unittest.TestCase):
    def test_an_unknown_robot_fails_loudly(self) -> None:
        # Unitree-Go2-Rough used to be the unknown here: it fell through to a
        # lowercased terrain slug and silently looked like an ordinary PPO run.
        # Go2 has a robot rule now, so the unknown is Unitree-H1, which has no
        # rule and must still fail loudly.
        result = run_naming("Unitree-H1-Flat", SEED="0", RUN_UID="jobX-14")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no robot prefix rule", result.stderr)
        self.assertEqual(result.stdout.strip(), "")


class TerrainSlugTests(unittest.TestCase):
    def test_the_unitree_prefix_strip_is_robot_generic(self) -> None:
        for task, expected in (
            ("Unitree-G1-Stairs", "stairs"),
            ("Unitree-G1-RandomRough-Noisy", "rough"),
            ("Unitree-G1-RoughOnly-Clean", "rough"),
            ("Unitree-G1-Rough", "mixed"),
            ("Unitree-G1-Flat", "flat"),
            ("Unitree-Go2-Stairs", "stairs"),
            ("Unitree-Go2-Stairs-G1Cmd", "stairs"),
            ("Unitree-Go2-Stairs-G1Cmd-Clean", "stairs"),
            ("Unitree-Go2-Stairs-G1Cmd-Depth", "stairs"),
            ("Unitree-Go2-Rough-G1Cmd-Depth", "mixed"),
        ):
            with self.subTest(task=task):
                self.assertEqual(run_slug(task), expected)

    def test_privileged_terrain_tokens_are_pinned_vocabulary(self) -> None:
        # N1: the privileged-teacher routes carry explicit terrain tokens (the
        # Stairs-TeacherBox treatment: family word + lowercased variant), not
        # whatever the lowercase fallback happens to produce. The 500M teacher
        # run uses stairs-depth-privileged.
        for task, expected in (
            ("Unitree-Go2-Stairs-G1Cmd-Depth-Privileged", "stairs-depth-privileged"),
            ("Unitree-Go2-Rough-G1Cmd-Depth-Privileged", "rough-depth-privileged"),
        ):
            with self.subTest(task=task):
                self.assertEqual(run_slug(task), expected)
        # The document owns the vocabulary; both tokens must be in it (§4.1
        # terrain values and the §4.2 legend).
        doc = (ROOT / "docs/reference/run-naming-convention.md").read_text(
            encoding="utf-8"
        )
        for token in ("stairs-depth-privileged", "rough-depth-privileged"):
            self.assertIn(f"`{token}`", doc)
        self.assertIn("`depth-privileged`", doc)


class WandbFieldTests(unittest.TestCase):
    """The one group rule and the tag set (H-E31).

    The group is §4.5's `[<profile>-]<algo>-<terrain>-<noise>`: without a
    profile it is byte-identical to what the already-conforming runs emit, so
    existing groups stay alive; with one, the §4.5 profile slot is emitted.
    Tags carry the axes the name does not spell out, `robot` always.
    """

    def test_group_helpers_match_the_documented_table(self) -> None:
        import re
        from unittest.mock import patch
        from scaldp.runs.naming import wandb_fields

        doc = (ROOT / "docs/reference/run-naming-convention.md").read_text()
        rows = [
            line
            for line in doc.splitlines()
            if line.startswith("| `WANDB_RUN_GROUP` |")
        ]
        self.assertEqual(len(rows), 1)
        templates = re.findall(r"`([^`]+)`", rows[0].split("|")[2])
        self.assertEqual(len(templates), 2)
        for profile in ("", "go2-depth", "canonical_reverse_base"):
            with (
                self.subTest(profile=profile),
                patch.dict(os.environ, {"PATH": os.environ["PATH"]}, clear=True),
            ):
                expected = templates[bool(profile)]
                for key, value in {
                    "algorithm": "ppo",
                    "terrain": "stairs",
                    "noise": "uniformnoise",
                    "profile": profile,
                }.items():
                    expected = expected.replace(f"<{key}>", value)
                self.assertNotIn("<", expected)
                python_group = wandb_fields(
                    "Unitree-Go2-Stairs-G1Cmd-Depth",
                    algo="ppo",
                    profile=profile,
                    terrain="stairs",
                    mode="uniformnoise",
                )["group"]
                shell = run_fields(
                    "Unitree-Go2-Stairs-G1Cmd-Depth",
                    RUN_ALGO="ppo",
                    RUN_PROFILE=profile,
                    RUN_TERRAIN="stairs",
                    RUN_MODE="uniformnoise",
                )
                self.assertEqual(shell.returncode, 0, shell.stderr)
                self.assertEqual(python_group, expected)
                self.assertEqual(shell.stdout.splitlines()[0], expected)

    def test_group_is_the_45_slug_without_a_profile(self) -> None:
        result = run_fields("Unitree-G1-Stairs-Noisy", RUN_ALGO="ppo", SEED="0")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        group, job_type, tags = result.stdout.strip().split("\n")
        self.assertEqual(group, "ppo-stairs-reconnoise")
        self.assertEqual(job_type, "ppo")
        self.assertIn("task:Unitree-G1-Stairs-Noisy", tags)
        self.assertIn("robot:g1", tags)
        self.assertIn("seed:0", tags)

    def test_profile_takes_the_45_slot_in_the_group_and_the_tags(self) -> None:
        result = run_fields(
            "Unitree-G1-Stairs",
            RUN_ALGO="trudi-base",
            RUN_PROFILE="canonical_reverse_base",
            SEED="0",
        )
        group, job_type, tags = result.stdout.strip().split("\n")
        self.assertEqual(group, "canonical_reverse_base-trudi-base-stairs-uniformnoise")
        self.assertIn("profile:canonical_reverse_base", tags)

    def test_ant_names_its_robot_in_the_tags(self) -> None:
        result = run_fields("Ant-Flat", RUN_MODE="nonoise", SEED="0")
        group, _, tags = result.stdout.strip().split("\n")
        self.assertEqual(group, "ppo-ant-flat-nonoise")
        self.assertIn("robot:ant", tags)

    def test_campaign_site_and_purpose_ride_the_tags_not_the_group(self) -> None:
        result = run_fields(
            "Unitree-Go2-Stairs-G1Cmd",
            RUN_ALGO="trudi-base",
            RUN_CAMPAIGN="2026-09-25-go2-base-smoke",
            RUN_SITE="kit",
            RUN_PURPOSE="smoke",
            SEED="0",
        )
        group, _, tags = result.stdout.strip().split("\n")
        self.assertEqual(group, "trudi-base-stairs-uniformnoise")
        self.assertIn("campaign:2026-09-25-go2-base-smoke", tags)
        self.assertIn("site:kit", tags)
        self.assertIn("purpose:smoke", tags)
        self.assertIn("recipe:g1cmd", tags)
        self.assertIn("robot:go2", tags)

    def test_an_unknown_robot_fails_loudly_here_too(self) -> None:
        result = run_fields("Unitree-H1-Flat", SEED="0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no robot prefix rule", result.stderr)

    def test_depth_robot_token_is_in_the_tags(self) -> None:
        for task, overrides, _ in FROZEN_GO2_DEPTH_NAMES:
            result = run_fields(
                task,
                RUN_PROFILE="go2-depth",
                **{k: v for k, v in overrides.items() if k != "RUN_UID"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("robot:go2-depth", result.stdout)


class RecipePrefixSlotTests(unittest.TestCase):
    """Confusion-pair rule (H-E31 review): the recipe token appears exactly
    once, always in the prefix -- never in the terrain slug, for every variant
    of a recipe-A task id."""

    def test_the_recipe_token_appears_once_and_always_in_the_prefix(self) -> None:
        rows = [
            ("Unitree-Go2-Stairs-G1Cmd", "trudi-base", {}),
            ("Unitree-Go2-Stairs-G1Cmd-Clean", "trudi-base", {"RUN_KIND": "eval"}),
            ("Unitree-Go2-Stairs-G1Cmd-TeacherBox", "trudi-base", {}),
            (
                "Unitree-Go2-Stairs-G1Cmd-TeacherBox",
                "trudi-action-matching",
                {"RUN_PURPOSE": "smoke"},
            ),
            ("Unitree-Go2-Stairs-G1Cmd", "ppo", {}),
        ]
        for task, algo, overrides in rows:
            env = {"RUN_ALGO": algo, "SEED": "0", "RUN_UID": "jobX-30", **overrides}
            result = run_naming(task, **env)
            self.assertEqual((result.returncode, result.stderr), (0, ""))
            name = result.stdout.strip()
            with self.subTest(task=task, algo=algo):
                self.assertEqual(name.count("g1cmd"), 1, name)
                self.assertEqual(name.split(".")[1], "g1cmd", name)
                self.assertNotIn("g1cmd", name.split(".")[-1], name)


class LoggingV2PpoIdentityTests(unittest.TestCase):
    def test_mixed_go2_campaign_uses_recipe_purpose_and_scheduler_uid(self):
        env = dict(os.environ)
        env.update(
            SEED="0",
            SLURM_ARRAY_JOB_ID="12345",
            SLURM_ARRAY_TASK_ID="0",
            RUN_UID="",
            RUN_KIND="",
            RUN_ENV="",
            RUN_TAG="",
            RUN_PROFILE="",
        )
        campaign = ROOT / "containers/kit/campaigns/2026-09-30-logging-v2-ppo.env"
        result = subprocess.run(
            [
                "bash",
                "-c",
                'set -eu; source "$1"; source "$2"; '
                'name="$(kit_run_name Unitree-Go2-Rough-G1Cmd)"; printf "%s\n" "$name"; '
                'kit_export_wandb_fields Unitree-Go2-Rough-G1Cmd; printf "%s\n" "$WANDB_TAGS"',
                "identity-test",
                str(campaign),
                str(KIT_NAMING),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        name, tags = result.stdout.splitlines()
        self.assertEqual(name, "go2.g1cmd.smoke.ppo-mixed-uniformnoise-s0-job12345-0")
        self.assertIn("campaign:2026-09-30-logging-v2-ppo", tags.split(","))
        self.assertIn("purpose:smoke", tags.split(","))


class LoggingV2StudentCampaignTests(unittest.TestCase):
    def test_student_campaign_does_not_pass_unsupported_profile(self):
        campaign = ROOT / "containers/kit/campaigns/2026-09-30-logging-v2-student.env"
        result = subprocess.run(
            [
                "bash",
                "-c",
                'set -eu; source "$1"; printf "%s\\n%s\\n" "$ENTRY_POINT" "$PROFILE"',
                "student-campaign-test",
                str(campaign),
            ],
            env={**os.environ, "PROFILE": "inherited-base-profile"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(), ["train_trudi_action_matching.py", ""]
        )


if __name__ == "__main__":
    unittest.main()
