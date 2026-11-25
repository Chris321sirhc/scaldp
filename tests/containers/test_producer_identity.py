"""Every producer's identity, built and grammar-checked (H-E31, brief step 5).

One row per producer from the report §1 inventory that creates a run. Each row
composes the name, group and tags through the REAL containers/kit-naming.sh in
a scrubbed environment (dry run: no network, no Slurm, no container), then
checks the name against the §4.1 grammar via trudi.runs.naming.parse_name and
the group/tags against the §4.5 rule. A producer that drifts -- its own name
dialet, a missing tag, a group outside the one rule -- fails here.

Wiring (that each producer actually CALLS the function) is pinned by the
per-launcher test modules; this module pins WHAT the function must produce for
every producer context.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
KIT_NAMING = ROOT / "containers/kit-naming.sh"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scaldp.runs import naming as kit_naming  # noqa: E402

BASE_ENV = {
    "PATH": "/usr/bin:/bin:/usr/local/bin",
    "HOME": "/tmp/kit-producer-test",
    "LANG": "C",
}

# (producer, task, env overrides, required name fields, required group,
#  required tag keys) -- required name fields are keys of parse_name().
PRODUCER_ROWS = [
    (
        "kit-train.sbatch (G1 PPO)",
        "Unitree-G1-Stairs-Noisy",
        {"RUN_ALGO": "ppo", "SEED": "0", "RUN_UID": "job7192636-0", "RUN_SITE": "kit"},
        {
            "algo": "ppo",
            "terrain": "stairs",
            "noise": "reconnoise",
            "seed": "0",
            "uid": "job7192636-0",
        },
        "ppo-stairs-reconnoise",
        {"robot": "g1", "site": "kit"},
    ),
    (
        "kit-train-ant-flat.sbatch (Ant PPO)",
        "Ant-Flat",
        {
            "RUN_ALGO": "ppo",
            "RUN_MODE": "nonoise",
            "SEED": "0",
            "RUN_UID": "job7192000-3",
            "RUN_SITE": "kit",
        },
        {"robot": "ant", "terrain": "ant-flat", "noise": "nonoise"},
        "ppo-ant-flat-nonoise",
        {"robot": "ant"},
    ),
    (
        "kit-train.sbatch (Go2 recipe A PPO)",
        "Unitree-Go2-Stairs-G1Cmd",
        {"RUN_ALGO": "ppo", "SEED": "1", "RUN_UID": "job7192001-0"},
        {"robot": "go2", "recipe": "g1cmd", "algo": "ppo", "terrain": "stairs"},
        "ppo-stairs-uniformnoise",
        {"robot": "go2", "recipe": "g1cmd"},
    ),
    (
        "kit/train.sbatch (Base TruDi campaign smoke)",
        "Unitree-G1-Stairs",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_PROFILE": "canonical_reverse_base",
            "RUN_CAMPAIGN": "2026-09-25-go2-base-smoke",
            "RUN_SITE": "kit",
            "RUN_PURPOSE": "smoke",
            "SEED": "0",
            "RUN_UID": "job7192002-0",
        },
        {
            "algo": "trudi-base",
            "purpose": "smoke",
            "terrain": "stairs",
            "noise": "uniformnoise",
        },
        "canonical_reverse_base-trudi-base-stairs-uniformnoise",
        {
            "campaign": "2026-09-25-go2-base-smoke",
            "site": "kit",
            "profile": "canonical_reverse_base",
        },
    ),
    (
        "kit/train.sbatch (Candidate A on Ant)",
        "Ant-Flat",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_CAMPAIGN": "2026-09-23-candidate-a-ant-flat",
            "RUN_SITE": "kit",
            "RUN_PURPOSE": "smoke",
            "SEED": "1000",
            "RUN_UID": "job7192003-1",
        },
        {"robot": "ant", "algo": "trudi-base", "purpose": "smoke", "seed": "1000"},
        "trudi-base-ant-flat-uniformnoise",
        {"campaign": "2026-09-23-candidate-a-ant-flat", "robot": "ant"},
    ),
    (
        "train_trudi_four.sh (C-TruDi cell, resume keeps one run)",
        "Unitree-G1-Waves",
        {
            "RUN_ALGO": "ctrudi",
            "RUN_PROFILE": "canonical_reverse_base",
            "RUN_SITE": "kit",
            "SEED": "1",
            "RUN_UID": "job7192004-2",
        },
        {"algo": "ctrudi", "terrain": "waves", "noise": "uniformnoise", "seed": "1"},
        "canonical_reverse_base-ctrudi-waves-uniformnoise",
        {"site": "kit", "profile": "canonical_reverse_base"},
    ),
    (
        "eval_trudi_mjlab.py default",
        "Unitree-G1-Stairs",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_KIND": "eval",
            "SEED": "0",
            "RUN_UID": "pid777",
        },
        {"kind": "eval", "algo": "trudi-base", "terrain": "stairs"},
        "trudi-base-stairs-uniformnoise",
        {"robot": "g1"},
    ),
    (
        "eval_ppo_reference.py default",
        "Unitree-G1-Stairs",
        {"RUN_ALGO": "ppo", "RUN_KIND": "eval", "SEED": "0", "RUN_UID": "pid778"},
        {"kind": "eval", "algo": "ppo"},
        "ppo-stairs-uniformnoise",
        {"robot": "g1"},
    ),
    (
        "benchmark_cells.py run_naming v3",
        "Unitree-G1-Stairs-Clean",
        {"RUN_ALGO": "ppo", "RUN_KIND": "eval", "SEED": "0", "RUN_UID": "job7192005-0"},
        {"kind": "eval", "algo": "ppo", "terrain": "stairs", "noise": "nonoise"},
        "ppo-stairs-nonoise",
        {"robot": "g1"},
    ),
    (
        "kit-trudi-box-arm-c-envside.sbatch",
        "Unitree-G1-Stairs-TeacherBox",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_PURPOSE": "ablation-armc",
            "RUN_SITE": "kit",
            "SEED": "0",
            "RUN_UID": "job7192006-2",
        },
        {
            "purpose": "ablation-armc",
            "algo": "trudi-base",
            "terrain": "stairs-teacherbox",
        },
        "trudi-base-stairs-teacherbox-uniformnoise",
        {"purpose": "ablation-armc"},
    ),
    (
        "kit-trudi-box-arms-extend-500m.sbatch",
        "Unitree-G1-Stairs",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_PURPOSE": "ablation-boxarms",
            "RUN_SITE": "kit",
            "SEED": "0",
            "RUN_UID": "job7192007-0",
        },
        {"purpose": "ablation-boxarms"},
        "trudi-base-stairs-uniformnoise",
        {"purpose": "ablation-boxarms"},
    ),
    (
        "kit-trudi-critic-range-test.sbatch",
        "Unitree-G1-Stairs",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_PURPOSE": "probe",
            "RUN_SITE": "kit",
            "SEED": "0",
            "RUN_UID": "job7192008-1",
        },
        {"purpose": "probe"},
        "trudi-base-stairs-uniformnoise",
        {"purpose": "probe"},
    ),
    (
        "kit-trudi-w0j-extend-500m.sbatch (full leg)",
        "Unitree-G1-Stairs",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_PURPOSE": "ablation-w0j",
            "RUN_SITE": "kit",
            "SEED": "0",
            "RUN_UID": "job7192009-3",
        },
        {"purpose": "ablation-w0j"},
        "trudi-base-stairs-uniformnoise",
        {"purpose": "ablation-w0j"},
    ),
    (
        "kit-trudi-action-matching-run.sh (smoke mode)",
        "Unitree-G1-Rough",
        {
            "RUN_ALGO": "trudi-action-matching",
            "RUN_PURPOSE": "smoke",
            "RUN_SITE": "kit",
            "SEED": "0",
            "RUN_UID": "job7192010-0",
        },
        {"purpose": "smoke", "algo": "trudi-action-matching", "terrain": "mixed"},
        "trudi-action-matching-mixed-uniformnoise",
        {"purpose": "smoke"},
    ),
    (
        "kit-trudi-action-matching-run.sh (overnight leg: no purpose token)",
        "Unitree-G1-Rough",
        {
            "RUN_ALGO": "trudi-action-matching",
            "RUN_SITE": "kit",
            "SEED": "0",
            "RUN_UID": "job7192011-0",
        },
        {"algo": "trudi-action-matching", "terrain": "mixed"},
        "trudi-action-matching-mixed-uniformnoise",
        {"robot": "g1"},
    ),
    (
        "kit/train.sbatch (Go2 TeacherBox base campaign, H-E32 producer)",
        "Unitree-Go2-Stairs-G1Cmd-TeacherBox",
        {
            "RUN_ALGO": "trudi-base",
            "RUN_CAMPAIGN": "2026-09-25-go2-teacherbox-base-smoke",
            "RUN_SITE": "kit",
            "RUN_PURPOSE": "smoke",
            "SEED": "0",
            "RUN_UID": "job7205000-0",
        },
        {
            "robot": "go2",
            "recipe": "g1cmd",
            "algo": "trudi-base",
            "terrain": "stairs-teacherbox",
            "purpose": "smoke",
        },
        "trudi-base-stairs-teacherbox-uniformnoise",
        {
            "robot": "go2",
            "recipe": "g1cmd",
            "campaign": "2026-09-25-go2-teacherbox-base-smoke",
        },
    ),
    (
        "kit/train.sbatch (Go2 TeacherBox action-matching campaign, H-E32 producer)",
        "Unitree-Go2-Stairs-G1Cmd-TeacherBox",
        {
            "RUN_ALGO": "trudi-action-matching",
            "RUN_CAMPAIGN": "2026-09-25-go2-teacherbox-student-smoke",
            "RUN_SITE": "kit",
            "RUN_PURPOSE": "smoke",
            "SEED": "1",
            "RUN_UID": "job7205001-0",
        },
        {
            "robot": "go2",
            "recipe": "g1cmd",
            "algo": "trudi-action-matching",
            "terrain": "stairs-teacherbox",
            "purpose": "smoke",
            "seed": "1",
        },
        "trudi-action-matching-stairs-teacherbox-uniformnoise",
        {
            "robot": "go2",
            "recipe": "g1cmd",
            "campaign": "2026-09-25-go2-teacherbox-student-smoke",
        },
    ),
    (
        "train_ppo_safe_rl_mjlab.py (reserved safe-rl arm)",
        "Unitree-G1-Flat-Safe",
        {"RUN_ALGO": "p3o", "SEED": "0", "RUN_UID": "pid900"},
        {"algo": "p3o", "terrain": "flat-safe"},
        "p3o-flat-safe-uniformnoise",
        {"robot": "g1"},
    ),
]


def compose(task: str, overrides: dict[str, str]) -> tuple[str, str, str, list[str]]:
    """The exact composition every rewired producer runs: kit_run_name plus
    kit_export_wandb_fields from the real kit-naming.sh, scrubbed env."""
    env = {**BASE_ENV, **overrides}
    name = subprocess.run(
        ["bash", "-c", f'set -u; source "{KIT_NAMING}"; kit_run_name "$1"', "k", task],
        capture_output=True,
        text=True,
        env=env,
    )
    fields = subprocess.run(
        [
            "bash",
            "-c",
            f'set -u; source "{KIT_NAMING}"; kit_export_wandb_fields "$1"; '
            'printf \'%s\\n%s\\n%s\\n\' "$WANDB_RUN_GROUP" "$WANDB_JOB_TYPE" "$WANDB_TAGS"',
            "k",
            task,
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert (name.returncode, name.stderr) == (0, ""), name.stderr
    assert (fields.returncode, fields.stderr) == (0, ""), fields.stderr
    group, job_type, tags = fields.stdout.strip().split("\n")
    return name.stdout.strip(), group, job_type, tags.split(",")


class ProducerIdentityTests(unittest.TestCase):
    def test_campaign_first_leg_name_is_not_a_resume_name(self) -> None:
        task = "Unitree-G1-Stairs"
        first, _, _, _ = compose(
            task,
            {
                "RUN_ALGO": "trudi-base",
                "RUN_PURPOSE": "smoke",
                "SEED": "0",
                "RUN_UID": "job101-0",
                "RUN_CAMPAIGN": "2026-09-26-test",
            },
        )
        later, _, _, _ = compose(
            task,
            {
                "RUN_ALGO": "trudi-base",
                "RUN_PURPOSE": "resume",
                "SEED": "0",
                "RUN_UID": "job202-0",
                "RUN_CAMPAIGN": "2026-09-26-test",
            },
        )
        self.assertNotEqual(first, later)
        self.assertEqual(kit_naming.parse_name(first)["uid"], "job101-0")

    def test_campaign_run_directory_contract_uses_immutable_name_basename(self) -> None:
        launcher = (ROOT / "scripts/train_trudi_four.sh").read_text(encoding="utf-8")
        self.assertIn('cell_dir="$cell_base/$run_name"', launcher)
        self.assertNotIn('"${name_args[1]}_s${seed}"', launcher)
        self.assertNotIn("RESUME:-0", launcher)

    def test_four_terrain_resume_uses_index_without_resume_environment_flag(
        self,
    ) -> None:
        driver = ROOT / "scripts/train_trudi_four.sh"
        with tempfile.TemporaryDirectory() as raw:
            work = Path(raw)
            bin_dir = work / "bin"
            bin_dir.mkdir()
            capture = work / "argv"
            fake_python = bin_dir / "python"
            fake_python.write_text(
                '#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$CAPTURE"\n'
                "while (($#)); do\n"
                '  if [[ "$1" == --run-dir ]]; then mkdir -p "$2"; break; fi\n'
                "  shift\n"
                "done\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            env = {
                **BASE_ENV,
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "CAPTURE": str(capture),
                "NAMING_SH": str(KIT_NAMING),
                "NUM_ENVS": "1",
                "TASKS": "stairs",
                "SEEDS": "7",
                "RUN_ALGO": "trudi-base",
            }
            first = subprocess.run(
                ["bash", str(driver)], cwd=work, env=env, capture_output=True, text=True
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            first_argv = capture.read_bytes().decode().rstrip("\0").split("\0")
            name = first_argv[first_argv.index("--run-name") + 1]
            run_dir = work / first_argv[first_argv.index("--run-dir") + 1]
            self.assertEqual(run_dir.name, name)
            self.assertFalse("RESUME" in env)
            (run_dir / "model_120.pt").touch()

            second = subprocess.run(
                ["bash", str(driver)], cwd=work, env=env, capture_output=True, text=True
            )
            self.assertEqual(second.returncode, 0, second.stderr)
            second_argv = capture.read_bytes().decode().rstrip("\0").split("\0")
            self.assertEqual(second_argv[second_argv.index("--run-name") + 1], name)
            self.assertEqual(
                Path(second_argv[second_argv.index("--run-dir") + 1]).name, name
            )
            self.assertEqual(
                second_argv[second_argv.index("--resume") + 1],
                first_argv[first_argv.index("--run-dir") + 1] + "/model_120.pt",
            )

    def test_every_producer_composes_a_conforming_identity(self) -> None:
        for label, task, overrides, name_fields, group, tag_keys in PRODUCER_ROWS:
            with (
                self.subTest(producer=label),
                mock.patch.dict(os.environ, {**BASE_ENV, **overrides}),
            ):
                name, composed_group, job_type, tags = compose(task, overrides)
                parsed = kit_naming.parse_name(name)
                self.assertIsNotNone(
                    parsed, f"{label}: {name!r} violates the §4.1 grammar"
                )
                for field, expected in name_fields.items():
                    self.assertEqual(
                        parsed[field], expected, f"{label}: {field} of {name}"
                    )
                # The group is the one §4.5 rule, and the twin computes the same
                # one from the same environment.
                twin_group = kit_naming.wandb_fields(task)["group"]
                self.assertEqual(composed_group, group, f"{label}: group rule")
                self.assertEqual(twin_group, group, f"{label}: twin group drift")
                for key in tag_keys:
                    self.assertIn(f"{key}:{tag_keys[key]}", tags, f"{label}: tags")
                self.assertTrue(
                    any(tag.startswith("task:") for tag in tags)
                    and any(tag.startswith("algo:") for tag in tags)
                    and any(tag.startswith("seed:") for tag in tags),
                    f"{label}: identity tags missing",
                )
                # eval producers set the job type; training producers carry the algo.
                expected_job = overrides.get("RUN_KIND", overrides["RUN_ALGO"])
                self.assertEqual(job_type, expected_job, f"{label}: job type")

    def test_the_shapes_chris_rejected_no_longer_compose(self) -> None:
        """The four drifted shapes from the control plane's audit cannot come out
        of the identity function: a producer would have to bypass it, and the
        wiring tests fail when one does."""
        for name in (
            "2026-09-25_02-41-18_go2.g1cmd.ppo-stairs-uniformnoise-s0-job7172636-3",
            "trudi-base-2026-09-25-go2-base-smoke-Unitree-Go2-Stairs-G1Cmd-cell0-s0",
            "boxtest-a-stairs-job123-cell0-seed0-env4096",
            "w3d-kd-hiproll-250m",
            "base-ctrudi-ant-flat-nonoise",
        ):
            with self.subTest(shape=name):
                self.assertIsNone(kit_naming.parse_name(name))


if __name__ == "__main__":
    unittest.main()
