"""H-E47 campaigns resolve their Go2 mixed-grid cells to the intended runs.

Sources the real `.env`, applies `train.sbatch`'s own cell lookup (`cell_val`) and
names each cell with the real `kit_run_name`. The expected names are frozen literals.
The campaign references the two configs and holds the budget once, as
BUDGET_TRANSITIONS, which reaches the trainer as --total-transitions.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "containers/kit/campaigns"
RERUN = CAMPAIGNS / "2026-09-30-candidate-a-go2-mixed-rerun.env"
LAMBDA_SWEEP = CAMPAIGNS / "2026-10-01-candidate-a-go2-mixed-lambda-sweep.env"
# The stairs-box smoke 7381491 ran from 2026-09-30-candidate-a-go2-mixed-rerun-smoke.env, kept as launched.
SMOKE = CAMPAIGNS / "2026-09-30-candidate-a-go2-mixed-rerun-union-smoke.env"
KD = "configs/trudi/candidate_a_go2_mixed_kd.yaml"
ZERO_KD = "configs/trudi/candidate_a_go2_mixed_zero_kd.yaml"
SMOKE_KD = "configs/campaigns/2026-09-29-candidate-a-go2-mixed-smoke-kd.yaml"
SMOKE_ZERO_KD = "configs/campaigns/2026-09-29-candidate-a-go2-mixed-smoke-zero-kd.yaml"
BODY = "trudi-base-mixed-uniformnoise"
LAMBDA_005 = "configs/trudi/candidate_a_go2_mixed_kd_lambda_0p005.yaml"
LAMBDA_02 = "configs/trudi/candidate_a_go2_mixed_kd_lambda_0p02.yaml"

FROZEN_RERUN = [
    (0, KD, "0", f"go2.g1cmd.ablation-kd0p01.{BODY}-s0-job1-0"),
    (1, KD, "1", f"go2.g1cmd.ablation-kd0p01.{BODY}-s1-job1-1"),
    (2, KD, "2", f"go2.g1cmd.ablation-kd0p01.{BODY}-s2-job1-2"),
    (3, ZERO_KD, "0", f"go2.g1cmd.ablation-kd0.{BODY}-s0-job1-3"),
    (4, ZERO_KD, "1", f"go2.g1cmd.ablation-kd0.{BODY}-s1-job1-4"),
    (5, ZERO_KD, "2", f"go2.g1cmd.ablation-kd0.{BODY}-s2-job1-5"),
]
FROZEN_LAMBDA_SWEEP = [
    (0, LAMBDA_005, "0", f"go2.g1cmd.ablation-kd0p005.{BODY}-s0-job1-0"),
    (1, LAMBDA_005, "1", f"go2.g1cmd.ablation-kd0p005.{BODY}-s1-job1-1"),
    (2, LAMBDA_005, "2", f"go2.g1cmd.ablation-kd0p005.{BODY}-s2-job1-2"),
    (3, LAMBDA_02, "0", f"go2.g1cmd.ablation-kd0p02.{BODY}-s0-job1-3"),
    (4, LAMBDA_02, "1", f"go2.g1cmd.ablation-kd0p02.{BODY}-s1-job1-4"),
    (5, LAMBDA_02, "2", f"go2.g1cmd.ablation-kd0p02.{BODY}-s2-job1-5"),
]
FROZEN_SMOKE = [
    (0, SMOKE_KD, "0", f"go2.g1cmd.smoke.{BODY}-s0-job1-0"),
    (1, SMOKE_ZERO_KD, "0", f"go2.g1cmd.smoke.{BODY}-s0-job1-1"),
]

# submit.sh's sourcing, train.sbatch's cell_val and purpose lines verbatim, then its naming call.
CELL_SCRIPT = r"""
set -eu
set -a
. "$1"
set +a
cell_id="${SLURM_ARRAY_TASK_ID:-0}"
cell_val() {
  local name="$1" per_cell
  per_cell="CELL_${cell_id}_${name}"
  if [ -n "${!per_cell:-}" ]; then
    printf '%s\n' "${!per_cell}"
  else
    printf '%s\n' "${!name:-}"
  fi
}
CONFIG="$(cell_val CONFIG)"
SEED="$(cell_val SEED)"
ARGS="$(cell_val ARGS)"
RUN_PURPOSE="$(cell_val RUN_PURPOSE)"
. "$2/containers/kit-naming.sh"
[ "$RUN_PURPOSE" = none ] && RUN_PURPOSE=""
export SEED
export RUN_CAMPAIGN="$CAMPAIGN"
printf '%s\t%s\t%s\t%s\n' "$CONFIG" "$SEED" "$(kit_run_name "$TASK")" "$ARGS"
"""


def cell(env_file: Path, idx: int) -> tuple[str, str, str, str]:
    result = subprocess.run(
        ["bash", "-c", CELL_SCRIPT, "cell", str(env_file), str(ROOT)],
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "SLURM_ARRAY_JOB_ID": "1",
            "SLURM_ARRAY_TASK_ID": str(idx),
        },
    )
    assert (result.returncode, result.stderr) == (0, ""), result.stderr
    config, seed, name, args = result.stdout.rstrip("\n").split("\t")
    return config, seed, name, args


def exports(env_file: Path) -> dict[str, str]:
    text = env_file.read_text(encoding="utf-8")
    return dict(re.findall(r'^export ([A-Z0-9_]+)="([^"]*)"$', text, flags=re.M))


class Go2MixedRerunCampaignTests(unittest.TestCase):
    def test_the_six_cells_resolve_to_the_frozen_configs_seeds_and_names(self) -> None:
        for idx, config, seed, name in FROZEN_RERUN:
            with self.subTest(cell=idx):
                self.assertEqual(cell(RERUN, idx)[:3], (config, seed, name))

    def test_lambda_sweep_cells_resolve_to_the_frozen_configs_seeds_and_names(
        self,
    ) -> None:
        from scaldp.runs.naming import parse_name

        for idx, config, seed, name in FROZEN_LAMBDA_SWEEP:
            with self.subTest(cell=idx):
                resolved = cell(LAMBDA_SWEEP, idx)
                self.assertEqual(resolved[:3], (config, seed, name))
                parsed = parse_name(resolved[2])
                self.assertIsNotNone(parsed)
                self.assertEqual(
                    parsed["purpose"],
                    "ablation-kd0p005" if idx < 3 else "ablation-kd0p02",
                )

    def test_lambda_configs_change_only_the_guided_distillation_lambda(self) -> None:
        baseline = (ROOT / KD).read_text(encoding="utf-8")
        self.assertEqual(baseline.count("  lambda: 0.01\n"), 1)
        for path, value in ((LAMBDA_005, "0.005"), (LAMBDA_02, "0.02")):
            with self.subTest(config=path):
                source = (ROOT / path).read_text(encoding="utf-8")
                header = source.splitlines()[0]
                self.assertIn(f"KD lambda {value}.", header)
                self.assertIn("only guided_distillation.lambda differs.", header)
                comparable = baseline.replace(baseline.splitlines()[0], header, 1)
                self.assertEqual(
                    source,
                    comparable.replace("  lambda: 0.01\n", f"  lambda: {value}\n", 1),
                )

    def test_the_smoke_cells_resolve_to_both_arms(self) -> None:
        for idx, config, seed, name in FROZEN_SMOKE:
            with self.subTest(cell=idx):
                self.assertEqual(cell(SMOKE, idx)[:3], (config, seed, name))

    def test_the_budget_is_one_variable_and_reaches_every_cell(self) -> None:
        for env_file, cells, budget in (
            (RERUN, range(6), "150000000"),
            (LAMBDA_SWEEP, range(6), "150000000"),
            (SMOKE, range(2), "4096"),
        ):
            with self.subTest(env=env_file.name):
                values = exports(env_file)
                self.assertEqual(values["BUDGET_TRANSITIONS"], budget)
                text = env_file.read_text(encoding="utf-8")
                self.assertEqual(
                    text.count(budget), 1, "the budget literal appears once"
                )
                self.assertFalse(
                    [
                        key
                        for key in values
                        if key.startswith("CELL_") and key.endswith("_ARGS")
                    ]
                )
                for idx in cells:
                    args = cell(env_file, idx)[3].split()
                    position = args.index("--total-transitions")
                    self.assertEqual(args[position + 1], budget)

    def test_the_rerun_shape_matches_the_brief(self) -> None:
        values = exports(RERUN)
        self.assertEqual(values["ARRAY"], "0-5")
        self.assertEqual(values["PARTITION"], "gpu_h100_il")
        self.assertEqual(values["TIME"], "12:00:00")
        self.assertEqual(values["PROFILE"], "canonical_reverse_base")
        self.assertEqual((values["NUM_ENVS"], values["ROLLOUT_STEPS"]), ("4096", "128"))
        self.assertEqual(values["VIDEO_EVERY"], "0")
        sweep = exports(LAMBDA_SWEEP)
        self.assertEqual(
            (sweep["ARRAY"], sweep["PARTITION"], sweep["TIME"]),
            ("0-5", "gpu_h100_il", "06:00:00"),
        )
        self.assertEqual((sweep["NUM_ENVS"], sweep["ROLLOUT_STEPS"]), ("4096", "128"))
        self.assertEqual(sweep["BUDGET_TRANSITIONS"], "150000000")
        smoke = exports(SMOKE)
        self.assertEqual(
            (smoke["ARRAY"], smoke["PARTITION"], smoke["VIDEO_EVERY"]),
            ("0-1", "gpu_h100_short", "0"),
        )

    def test_the_campaigns_reference_the_configs_and_copy_no_box(self) -> None:
        for env_file in (RERUN, LAMBDA_SWEEP, SMOKE):
            with self.subTest(env=env_file.name):
                text = env_file.read_text(encoding="utf-8")
                self.assertNotIn(
                    "action_bounds", text.replace("action-bounds-log-det", "")
                )
                self.assertNotIn("RUN_NAME", exports(env_file))
                for line in text.splitlines():
                    self.assertNotIn("--export", line.split("#")[0])

    def test_submit_excludes_the_bad_egl_nodes_as_an_sbatch_option(self) -> None:
        # The node list lives in containers/site-profile.sh (SITE_EXCLUDE); read
        # the scheduler options submit.sh would really pass for this campaign.
        result = subprocess.run(
            ["/bin/bash", str(ROOT / "containers/kit/submit.sh"),
             RERUN.stem, "train", "--dry-run"],
            env={"PATH": "/usr/bin:/bin", "SITE": "kit"},
            capture_output=True, text=True, check=True,
        )
        argv = shlex.split(result.stdout.splitlines()[-1])
        script = argv.index(str(ROOT / "containers/kit/train.sbatch"))
        self.assertEqual(argv[0], "sbatch")
        self.assertIn("--exclude=uc3n082,uc3n088", argv[1:script])


class BoxPinTests(unittest.TestCase):
    def test_each_cells_log_det_pin_is_its_configs_box(self) -> None:
        try:
            from scaldp.actions.bounds import resolve_action_bounds
            from scaldp.config import load_config
        except ImportError as error:  # the resolver needs the container's torch
            self.skipTest(f"trudi not importable here: {error}")
        for env_file, cells in ((RERUN, range(6)), (SMOKE, range(2))):
            for idx in cells:
                with self.subTest(env=env_file.name, cell=idx):
                    config_path, _, _, args = cell(env_file, idx)
                    words = args.split()
                    pinned = float(
                        words[words.index("--expect-action-bounds-log-det") + 1]
                    )
                    config = load_config(ROOT / config_path)
                    bounds = resolve_action_bounds(
                        config["diffusion"]["action_bounds"],
                        int(config["contract"]["action_dim"]),
                    )
                    self.assertEqual(bounds.log_det, pinned)


class BudgetOverrideTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from scaldp.runs.launch_base import apply_budget_override, parser
        except ImportError as error:  # the trainer needs the container's torch/mjlab
            self.skipTest(f"trainer not importable here: {error}")
        self.apply, self.parser = apply_budget_override, parser

    def test_the_flag_replaces_the_config_budget(self) -> None:
        args = self.parser().parse_args(
            ["Task", "--config", "c.yaml", "--total-transitions", "131072000"]
        )
        config = {"training": {"total_transitions": 262_144_000}}
        self.apply(config, args.total_transitions)
        self.assertEqual(config["training"]["total_transitions"], 131_072_000)

    def test_no_flag_leaves_the_config_alone(self) -> None:
        args = self.parser().parse_args(["Task", "--config", "c.yaml"])
        config = {"training": {"total_transitions": 262_144_000}}
        self.apply(config, args.total_transitions)
        self.assertEqual(config, {"training": {"total_transitions": 262_144_000}})

    def test_a_non_positive_budget_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            self.parser().parse_args(
                ["Task", "--config", "c.yaml", "--total-transitions", "0"]
            )


if __name__ == "__main__":
    unittest.main()
