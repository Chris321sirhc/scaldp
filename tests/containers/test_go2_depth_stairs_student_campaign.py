"""H-E68 package 16: the Go2 stairs depth student campaigns resolve to the intended runs.

Sources the real `.env`, applies `train.sbatch`'s own cell lookup and its RUN_PROFILE
line (read from the launcher, not copied), then names and groups each cell with the
real `kit-naming.sh`. The smoke configs must stay the production pair plus the smoke
shape, so a smoke result speaks for the 500M configuration.
"""

from __future__ import annotations

import re
import hashlib
import subprocess
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "containers/kit/campaigns"
SMOKE = CAMPAIGNS / "2026-10-09-go2-depth-stairs-student-smoke.env"
FULL = CAMPAIGNS / "2026-10-09-go2-depth-stairs-student.env"
KD, ZERO = (
    "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml",
    "configs/trudi/candidate_a_go2_depth_stairs_kd0.yaml",
)
SMOKE_KD = "configs/campaigns/2026-10-09-go2-depth-stairs-student-smoke-kd.yaml"
SMOKE_ZERO = "configs/campaigns/2026-10-09-go2-depth-stairs-student-smoke-zero-kd.yaml"
BODY = "trudi-base-stairs-uniformnoise"
GROUP = "go2-depth-trudi-base-stairs-uniformnoise"
TEACHER = "/workspace/artifacts/go2_depth_ppo/go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/model_5086.pt"
FROZEN = {
    SMOKE: [
        (0, SMOKE_KD, f"go2-depth.g1cmd.smoke.{BODY}-s0-job1-0"),
        (1, SMOKE_ZERO, f"go2-depth.g1cmd.smoke.{BODY}-s0-job1-1"),
    ],
    FULL: [
        (0, KD, f"go2-depth.g1cmd.ablation-kd0p01.{BODY}-s0-job1-0"),
        (1, ZERO, f"go2-depth.g1cmd.ablation-kd0.{BODY}-s0-job1-1"),
    ],
}
PROFILE_LINE = next(
    line
    for line in (ROOT / "containers/kit/train.sbatch").read_text().splitlines()
    if "export RUN_PROFILE=" in line
)

CELL_SCRIPT = (
    r"""
set -eu
set -a
. "$1"
set +a
cell_id="${SLURM_ARRAY_TASK_ID:-0}"
cell_val() {
  local name="$1" per_cell
  per_cell="CELL_${cell_id}_${name}"
  if [ -n "${!per_cell:-}" ]; then printf '%s\n' "${!per_cell}"; else printf '%s\n' "${!name:-}"; fi
}
CONFIG="$(cell_val CONFIG)"
SEED="$(cell_val SEED)"
ARGS="$(cell_val ARGS)"
RUN_PURPOSE="$(cell_val RUN_PURPOSE)"
PROFILE="$(cell_val PROFILE)"
. "$2/containers/kit-naming.sh"
[ "$RUN_PURPOSE" = none ] && RUN_PURPOSE=""
export SEED
export RUN_CAMPAIGN="$CAMPAIGN"
"""
    + PROFILE_LINE
    + r"""
kit_export_wandb_fields "$TASK"
printf '%s\t%s\t%s\t%s\n' "$CONFIG" "$(kit_run_name "$TASK")" "$WANDB_RUN_GROUP" "$ARGS"
"""
)


def cell(env_file: Path, idx: int) -> list[str]:
    result = subprocess.run(
        ["bash", "-c", CELL_SCRIPT, "cell", str(env_file), str(ROOT)],
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": "/home/u",
            "SLURM_ARRAY_TASK_ID": str(idx),
            "RUN_UID": f"job1-{idx}",
        },
        check=True,
    )
    return result.stdout.rstrip("\n").split("\t")


def _flat(value, prefix=""):
    if isinstance(value, dict):
        return {
            key: item
            for name, child in value.items()
            for key, item in _flat(child, f"{prefix}{name}.").items()
        }
    return {prefix.rstrip("."): value}


class StairsDepthStudentCampaignTests(unittest.TestCase):
    def test_cells_resolve_configs_names_and_the_depth_group(self) -> None:
        for env_file, frozen in FROZEN.items():
            for idx, config, name in frozen:
                with self.subTest(env=env_file.name, cell=idx):
                    got_config, got_name, group, args = cell(env_file, idx)
                    self.assertEqual(
                        (got_config, got_name, group), (config, name, GROUP)
                    )
                    self.assertTrue((ROOT / got_config).is_file())
                    self.assertIn(f"--teacher {TEACHER}", args)
                    self.assertIn(
                        "--expect-action-bounds-log-det 10.311815916045688", args
                    )
                    self.assertIn("--require-complete", args)

    def test_partitions_arrays_and_matched_arms(self) -> None:
        text = {path: path.read_text(encoding="utf-8") for path in FROZEN}
        for path, partition, time in (
            (SMOKE, "gpu_h100_short", "00:30:00"),
            (FULL, "gpu_h100_il", "40:00:00"),
        ):
            self.assertIn(f'export PARTITION="{partition}"', text[path])
            self.assertIn(f'export TIME="{time}"', text[path])
            self.assertIn('export ARRAY="0-1"', text[path])
            self.assertNotRegex(
                text[path], re.compile(r"\$HOME/scaldp\"|\{HOME\}/scaldp\"")
            )
        self.assertEqual(cell(SMOKE, 0)[3], cell(SMOKE, 1)[3])
        self.assertEqual(cell(FULL, 0)[3], cell(FULL, 1)[3])

    def test_smoke_configs_are_the_production_pair_plus_the_smoke_shape(self) -> None:
        shape = {
            "training.total_transitions": 4_718_592,
            "training.checkpoint_interval_transitions": 2_097_152,
            "training.evaluation_interval_transitions": 2_097_152,
            "training.video_every_n_evaluations": 1,
            "evaluation.episodes": 40,
            "guided_distillation.diagnostics_every": 2,
        }
        for smoke, full in ((SMOKE_KD, KD), (SMOKE_ZERO, ZERO)):
            with self.subTest(smoke=smoke):
                small = _flat(
                    yaml.safe_load((ROOT / smoke).read_text(encoding="utf-8"))
                )
                large = _flat(yaml.safe_load((ROOT / full).read_text(encoding="utf-8")))
                self.assertEqual(
                    {
                        key: value
                        for key, value in small.items()
                        if large.get(key, object()) != value
                    },
                    shape,
                )
                self.assertTrue(set(large) <= set(small))
        self.assertEqual(4_718_592 // (4096 * 128), 9)


# train.sbatch:217 before H-E68 P16: the algorithm profile always overwrote RUN_PROFILE.
OLD_PROFILE_LINE = '[ -n "$PROFILE" ] && export RUN_PROFILE="$PROFILE"'
GROUP_SCRIPT = r"""
set -u
set -a
. "$1"
set +a
. "$2/containers/kit-naming.sh"
for cell_id in $3; do
  for line in "$4" "$5"; do
    (
      per_cell="CELL_${cell_id}_PROFILE"; PROFILE="${!per_cell:-${PROFILE:-}}"
      per_cell="CELL_${cell_id}_SEED"; SEED="${!per_cell:-${SEED:-}}"
      export SEED RUN_CAMPAIGN="$CAMPAIGN"
      eval "$line"
      kit_export_wandb_fields "$TASK" 2>/dev/null && printf '%s|%s\n' "$cell_id" "$WANDB_RUN_GROUP" \
        || printf '%s|error\n' "$cell_id"
    )
  done
done
"""


class TrainProfileLineRegressionTests(unittest.TestCase):
    """The RUN_PROFILE fix changes no existing campaign's W&B group (control plane, 2026-10-10)."""

    def test_every_existing_profile_campaign_keeps_its_group(self) -> None:
        checked = 0
        for env_file in sorted(CAMPAIGNS.glob("*.env")):
            text = env_file.read_text(encoding="utf-8")
            if not re.search(r"^export (CELL_[0-9]+_)?PROFILE=", text, re.M):
                continue
            # A campaign that declares RUN_PROFILE relies on the fix (the depth student
            # campaigns, including later legs such as smoke2): its declared profile wins.
            declared = re.search(
                r'^export RUN_PROFILE=(?:"([^"\n]+)"|([^\s]+))$', text, re.M
            )
            declared_profile = (declared[1] or declared[2]) if declared else None
            array = re.search(r'^export ARRAY="([0-9]+)-([0-9]+)"', text, re.M)
            cells = (
                " ".join(map(str, range(int(array[1]), int(array[2]) + 1)))
                if array
                else "0"
            )
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    GROUP_SCRIPT,
                    "groups",
                    str(env_file),
                    str(ROOT),
                    cells,
                    OLD_PROFILE_LINE,
                    PROFILE_LINE,
                ],
                capture_output=True,
                text=True,
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": "/home/u",
                    "RUN_UID": "job1-0",
                    "FINAL_SMOKE_SIF": "/fixture/unitree-rl-mjlab-cu126.sif",
                    "FINAL_SMOKE_PRIVILEGED_TEACHER_SHA256": hashlib.sha256(
                        (
                            ROOT / "artifacts/go2_privileged_smoke/model_2.pt"
                        ).read_bytes()
                    ).hexdigest(),
                },
            )
            rows = result.stdout.splitlines()
            self.assertEqual(
                len(rows), 2 * len(cells.split()), (env_file.name, result.stderr)
            )
            for old, new in zip(rows[::2], rows[1::2]):
                with self.subTest(env=env_file.name, cell=old.split("|")[0]):
                    if declared_profile:
                        self.assertTrue(
                            new.split("|")[1].startswith(declared_profile + "-"), new
                        )
                    else:
                        self.assertEqual(new, old)
                    checked += 1
        self.assertGreaterEqual(checked, 46)
        self.assertNotEqual(PROFILE_LINE.strip(), OLD_PROFILE_LINE)


if __name__ == "__main__":
    unittest.main()
