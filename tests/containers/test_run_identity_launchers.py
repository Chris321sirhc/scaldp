"""Identity wiring for the non-campaign TruDi launchers."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
CONTAINERS = ROOT / "containers"


class RunIdentityLauncherTests(unittest.TestCase):
    def source(self, name: str) -> str:
        return (CONTAINERS / name).read_text()

    def test_ant_flat_trainers_use_name_for_new_run_dir_and_forward_fields(
        self,
    ) -> None:
        for name in (
            "kit-trudi-ant-flat-base.sbatch",
            "kit-trudi-ant-flat-action-matching.sbatch",
        ):
            with self.subTest(launcher=name):
                source = self.source(name)
                self.assertIn('run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"', source)
                self.assertIn('kit_export_wandb_fields "$TASK"', source)
                self.assertIn("${run_name}", source)
                self.assertIn('--env WANDB_RUN_GROUP="$WANDB_RUN_GROUP"', source)
                self.assertIn('--env WANDB_JOB_TYPE="$WANDB_JOB_TYPE"', source)
                self.assertIn('--env WANDB_TAGS="$WANDB_TAGS"', source)
                self.assertRegex(source, r"model_\*\.pt")
                self.assertIn('[[ "$iteration" =~ ^[0-9]+$ ]]', source)

    def test_action_matching_keeps_historical_resume_and_uses_latest_numeric_checkpoint(
        self,
    ) -> None:
        source = self.source("kit-trudi-ant-flat-action-matching.sbatch")
        self.assertIn('RESUME="${RESUME:-}"', source)
        self.assertIn('resume_args=(--resume "$RESUME")', source)
        self.assertIn(
            'resume_args=(--resume "/workspace/logs/${resume_checkpoint#', source
        )

    def test_action_matching_runner_names_fresh_dirs_and_keeps_mode_tag(self) -> None:
        source = self.source("kit-trudi-action-matching-run.sh")
        self.assertIn('output_slug="$run_slug"', source)
        self.assertIn('kit_export_wandb_fields "$am_task"', source)
        self.assertIn("mode:${MODE}", source)
        self.assertIn(
            'if [ -n "$RESUME" ]; then args+=(--resume "$RESUME"); fi', source
        )
        self.assertIn('[[ "$iteration" =~ ^[0-9]+$ ]]', source)

    def test_probe_identity_does_not_change_probe_command(self) -> None:
        source = self.source("kit-trudi-critic-range-test.sbatch")
        self.assertIn('kit_export_wandb_fields "$TASK"', source)
        self.assertIn(
            'run_dir="/workspace/logs/trudi/reverse/${TASK}/${run_name}"', source
        )
        self.assertIn("python -B -u scripts/check_trudi_box_safety.py", source)
        self.assertIn("--position-gate report --velocity-gate report", source)
        self.assertNotIn("train_trudi_mjlab.py", source)

    def test_kisski_keeps_offline_bootstrap_and_forwards_structured_fields(
        self,
    ) -> None:
        source = self.source("kisski/smoke.sbatch")
        self.assertIn('. "$REPO/containers/kisski-env.sh"', source)
        self.assertIn('RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"', source)
        self.assertIn('kit_export_wandb_fields "$TASK"', source)
        self.assertIn('--env WANDB_RUN_GROUP="$WANDB_RUN_GROUP"', source)
        self.assertIn('--env WANDB_JOB_TYPE="$WANDB_JOB_TYPE"', source)
        self.assertIn('--env WANDB_TAGS="$WANDB_TAGS"', source)
        self.assertIn("WANDB_MODE=offline", source)

    def test_extension_legs_preserve_pinned_paths_and_require_existing_name(
        self,
    ) -> None:
        box = self.source("kit-trudi-box-arms-extend-500m.sbatch")
        w0j = self.source("kit-trudi-w0j-extend-500m.sbatch")
        self.assertIn("requires RUN_NAME set to the existing W&B display name", box)
        self.assertIn("requires RUN_NAME set to the existing W&B display name", w0j)
        self.assertIn("RESUME_JOB_ID=6923947", box)
        self.assertIn("RESUME_JOB_ID=6945319", w0j)
        self.assertIn('--resume "$run_dir/$RESUME_CKPT_NAME"', box)
        self.assertIn('--resume "$run_dir/$RESUME_CKPT_NAME"', w0j)


if __name__ == "__main__":
    unittest.main()
