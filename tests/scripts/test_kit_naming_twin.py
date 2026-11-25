"""The Python twin and the shell grammar must not drift (H-E31).

containers/kit-naming.sh owns the §4.1 grammar; trudi.runs.naming is the twin
the trainers, eval scripts, tests and the W&B audit call. This module proves
the pair agree byte for byte on the frozen name matrix, on the group/tag rule,
and that the twin's parser round-trips every conforming name it renders.

Both sides see the SAME scrubbed environment plus a row's overrides, so the
comparison can never pass because one side inherited a variable the other
missed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
KIT_NAMING = ROOT / "containers/kit-naming.sh"
sys.path.insert(0, str(ROOT))
from scaldp.runs import naming as kit_naming  # noqa: E402

# Same matrix as tests/containers/test_kit_naming.py -- by reference to the
# spirit, not an import: those tables are the frozen convention record, this
# module derives nothing. A row here that drifts from there is a bug in one of
# the two implementations.
FROZEN_ROWS = [
    # (task, env overrides, expected name)
    (
        "Unitree-G1-Stairs",
        {"SEED": "0", "RUN_UID": "jobX-1"},
        "ppo-stairs-uniformnoise-s0-jobX-1",
    ),
    (
        "Unitree-G1-Stairs-Noisy",
        {"SEED": "0", "RUN_UID": "jobX-2"},
        "ppo-stairs-reconnoise-s0-jobX-2",
    ),
    (
        "Unitree-G1-Stairs-Clean",
        {"SEED": "0", "RUN_UID": "jobX-3"},
        "ppo-stairs-nonoise-s0-jobX-3",
    ),
    (
        "Unitree-G1-Stairs-Noisy2",
        {"SEED": "0", "RUN_UID": "jobX-4"},
        "ppo-stairs-stickynoise-s0-jobX-4",
    ),
    (
        "Unitree-G1-Rough",
        {"SEED": "0", "RUN_UID": "jobX-5"},
        "ppo-mixed-uniformnoise-s0-jobX-5",
    ),
    (
        "Unitree-G1-Stairs-TeacherBox",
        {"SEED": "0", "RUN_UID": "jobX-6"},
        "ppo-stairs-teacherbox-uniformnoise-s0-jobX-6",
    ),
    (
        "Unitree-G1-Stairs",
        {
            "RUN_KIND": "eval",
            "RUN_PURPOSE": "smoke",
            "RUN_ENV": "brokenenv",
            "RUN_ALGO": "trudi-action-matching",
            "SEED": "0",
            "RUN_UID": "jobX-7",
        },
        "brokenenv.eval.smoke.trudi-action-matching-stairs-uniformnoise-s0-jobX-7",
    ),
    (
        "Unitree-G1-Stairs",
        {"RUN_TAG": "corrected-v1", "SEED": "2", "RUN_UID": "jobX-8"},
        "corrected-v1.ppo-stairs-uniformnoise-s2-jobX-8",
    ),
    (
        "Ant-Flat",
        {"SEED": "0", "RUN_UID": "jobX-9"},
        "ant.ppo-ant-flat-uniformnoise-s0-jobX-9",
    ),
    (
        "Ant-Flat",
        {"RUN_ALGO": "trudi-action-matching", "SEED": "1000", "RUN_UID": "jobX-10"},
        "ant.trudi-action-matching-ant-flat-uniformnoise-s1000-jobX-10",
    ),
    (
        "Unitree-Go2-Stairs",
        {"SEED": "0", "RUN_UID": "jobX-11"},
        "go2.ppo-stairs-uniformnoise-s0-jobX-11",
    ),
    (
        "Unitree-Go2-Stairs-G1Cmd",
        {"SEED": "0", "RUN_UID": "jobX-12"},
        "go2.g1cmd.ppo-stairs-uniformnoise-s0-jobX-12",
    ),
    (
        "Unitree-Go2-Stairs-G1Cmd-Clean",
        {"SEED": "0", "RUN_UID": "jobX-13"},
        "go2.g1cmd.ppo-stairs-nonoise-s0-jobX-13",
    ),
    # H-E42: recipe A on the other three families.
    (
        "Unitree-Go2-Slopes-G1Cmd",
        {"SEED": "0", "RUN_UID": "jobX-40"},
        "go2.g1cmd.ppo-slopes-uniformnoise-s0-jobX-40",
    ),
    (
        "Unitree-Go2-RandomRough-G1Cmd",
        {"SEED": "1", "RUN_UID": "jobX-41"},
        "go2.g1cmd.ppo-rough-uniformnoise-s1-jobX-41",
    ),
    (
        "Unitree-Go2-Waves-G1Cmd-Clean",
        {"SEED": "2", "RUN_UID": "jobX-42"},
        "go2.g1cmd.ppo-waves-nonoise-s2-jobX-42",
    ),
    (
        # Recipe prefix stays the prefix when a variant suffix follows -G1Cmd
        # (H-E31 review fix); terrain carries only the variant.
        "Unitree-Go2-Stairs-G1Cmd-TeacherBox",
        {"RUN_ALGO": "trudi-base", "SEED": "0", "RUN_UID": "jobX-14"},
        "go2.g1cmd.trudi-base-stairs-teacherbox-uniformnoise-s0-jobX-14",
    ),
    (
        "Unitree-Go2-Rough-G1Cmd-Depth",
        {"SEED": "0", "RUN_UID": "jobX-43"},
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
    # N1: the privileged-teacher terrain tokens, pinned in BOTH implementations
    # (docs/reference/run-naming-convention.md §4.1/§4.2). The stairs row is the
    # 500M teacher run's name shape; the rough twin is its vocabulary pair.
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

FIELDS_ROWS = [
    ("Unitree-G1-Stairs-Noisy", {"RUN_ALGO": "ppo", "SEED": "0"}),
    (
        "Unitree-G1-Stairs",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_PROFILE": "canonical_reverse_base",
            "SEED": "0",
        },
    ),
    ("Ant-Flat", {"RUN_MODE": "nonoise", "SEED": "0"}),
    (
        "Unitree-Go2-Stairs-G1Cmd",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_CAMPAIGN": "2026-09-25-go2-base-smoke",
            "RUN_SITE": "kit",
            "RUN_PURPOSE": "smoke",
            "SEED": "0",
        },
    ),
    (
        "Unitree-Go2-Rough-G1Cmd-Depth",
        {"RUN_ALGO": "ppo", "RUN_PROFILE": "go2-depth", "SEED": "0"},
    ),
    (
        "Unitree-Go2-Stairs-G1Cmd-Depth",
        {"RUN_ALGO": "trudi-base", "RUN_PROFILE": "go2-depth", "SEED": "0"},
    ),
]

# A clean environment: the twin and the shell must agree on the named
# overrides, not on whatever the calling shell happens to export.
BASE_ENV = {
    "PATH": "/usr/bin:/bin:/usr/local/bin",
    "HOME": "/tmp/kit-naming-test",
    "LANG": "C",
}


def _row_env(overrides: dict[str, str]) -> dict[str, str]:
    return {**BASE_ENV, **overrides}


def shell_name(task: str, overrides: dict[str, str]) -> str:
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'set -u; source "{KIT_NAMING}"; kit_run_name "$1"',
            "kit-naming",
            task,
        ],
        capture_output=True,
        text=True,
        env=_row_env(overrides),
    )
    assert (result.returncode, result.stderr) == (0, ""), result.stderr
    return result.stdout.strip()


def shell_fields(task: str, overrides: dict[str, str]) -> tuple[str, str, list[str]]:
    result = subprocess.run(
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
        env=_row_env(overrides),
    )
    assert (result.returncode, result.stderr) == (0, ""), result.stderr
    group, job_type, tags = result.stdout.strip().split("\n")
    return group, job_type, tags.split(",")


class NameParityTests(unittest.TestCase):
    def test_twin_renders_every_frozen_name_byte_identically_to_the_shell(self) -> None:
        for task, overrides, expected in FROZEN_ROWS:
            with (
                self.subTest(task=task, overrides=overrides),
                mock.patch.dict(os.environ, _row_env(overrides)),
            ):
                rendered = kit_naming.run_name(task)
                self.assertEqual(rendered, expected)
                self.assertEqual(shell_name(task, overrides), expected)

    def test_fields_agree_on_group_job_type_and_tags(self) -> None:
        for task, overrides in FIELDS_ROWS:
            with (
                self.subTest(task=task, overrides=overrides),
                mock.patch.dict(os.environ, _row_env(overrides)),
            ):
                fields = kit_naming.wandb_fields(task)
                s_group, s_job_type, s_tags = shell_fields(task, overrides)
                self.assertEqual(fields["group"], s_group)
                self.assertEqual(fields["job_type"], s_job_type)
                self.assertEqual(fields["tags"], s_tags)

    def test_an_unknown_robot_fails_loudly_in_the_twin(self) -> None:
        with mock.patch.dict(os.environ, _row_env({"SEED": "0"})):
            with self.assertRaises(kit_naming.UnknownRobotError):
                kit_naming.run_name("Unitree-H1-Flat")


class ParserTests(unittest.TestCase):
    def test_every_frozen_name_round_trips(self) -> None:
        for task, overrides, expected in FROZEN_ROWS:
            # The frozen rows pin synthetic `jobX-N` uids for byte-parity with
            # the convention table; the grammar's uid is job<digits>, so the
            # round-trip parses a numeric-uid rendering of the same name.
            parsable = expected.replace("jobX-", "job1234-")
            with self.subTest(name=parsable):
                fields = kit_naming.parse_name(parsable)
                self.assertIsNotNone(fields, parsable)
                self.assertEqual(fields["algo"], overrides.get("RUN_ALGO", "ppo"))
                if task.endswith("-Depth"):
                    self.assertEqual(fields["robot"], "go2-depth")
                body = parsable.rsplit(".", 1)[-1]
                self.assertEqual(
                    f"{fields['algo']}-{fields['terrain']}-{fields['noise']}-s{fields['seed']}-{fields['uid']}",
                    body,
                )

    def test_nonconforming_shapes_are_rejected(self) -> None:
        for bad in (
            "2026-09-25_02-41-18_go2.g1cmd.ppo-stairs-uniformnoise-s0-job7172636-3",  # timestamp prefix
            "trudi-base-2026-09-25-go2-base-smoke-Unitree-Go2-Stairs-G1Cmd-cell0-s0",  # campaign dialect
            "boxtest-a-stairs-job123-cell0-seed0-env4096",  # ad hoc
            "ppo-stairs-uniformnoise-s0",  # no uid
            "ppo-stairs-unoise-s0-job123",  # legacy mode token
            "eval-stairs-ppo_corrected-s0",  # legacy eval name
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(kit_naming.parse_name(bad), bad)

    def test_conforming_shapes_pass(self) -> None:
        for good in (
            "go2.g1cmd.ppo-stairs-uniformnoise-s0-job7172636-3",
            "smoke.ctrudi-stairs-uniformnoise-s0-pid300585",
            "eval.ppo-stairs-reconnoise-s2-job6311772-5",
            "ablation-boxarms.trudi-base-stairs-uniformnoise-s0-job6949684-7",
            "ppo-slopes-reconnoise-snone-pid42",
        ):
            with self.subTest(good=good):
                self.assertIsNotNone(kit_naming.parse_name(good), good)


class CliTests(unittest.TestCase):
    def test_cli_prints_the_name_and_the_json_fields(self) -> None:
        plain = subprocess.run(
            [sys.executable, "-m", "trudi.runs.naming", "Unitree-G1-Stairs"],
            capture_output=True,
            text=True,
            cwd=ROOT,
            env={
                **_row_env({}),
                "SEED": "0",
                "RUN_UID": "jobX-20",
                "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT),
            },
        )
        self.assertEqual((plain.returncode, plain.stderr), (0, ""), plain.stderr)
        self.assertEqual(plain.stdout.strip(), "ppo-stairs-uniformnoise-s0-jobX-20")
        as_json = subprocess.run(
            [sys.executable, "-m", "trudi.runs.naming", "Ant-Flat", "--json"],
            capture_output=True,
            text=True,
            cwd=ROOT,
            env={
                **_row_env({}),
                "SEED": "0",
                "RUN_UID": "jobX-21",
                "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT),
            },
        )
        self.assertEqual(as_json.returncode, 0, as_json.stderr)
        self.assertIn(
            '"name": "ant.ppo-ant-flat-uniformnoise-s0-jobX-21"', as_json.stdout
        )
        self.assertIn('"robot:ant"', as_json.stdout)


if __name__ == "__main__":
    unittest.main()
