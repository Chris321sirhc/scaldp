"""CY: dry-run the five names/groups and the plain PPO submission route."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests.scripts.test_kit_naming_twin import shell_name, shell_fields
from scaldp.runs.naming import parse_name, run_name, wandb_fields

ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-04-go2-mixed-ppo-uniform"
CAMPAIGN = ROOT / "containers/kit/campaigns" / (SLUG + ".env")
TASK = "Unitree-Go2-Rough-G1Cmd-Mixed-Uniform"


def campaign_env():
    raw = subprocess.check_output(
        ["/bin/bash", "-c", 'source "$1"; /usr/bin/env', "cy", str(CAMPAIGN)],
        env={"PATH": os.defpath},
        text=True,
    )
    return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)


class UniformCampaignTests(unittest.TestCase):
    def test_all_seed_names_and_profile_groups(self):
        env = campaign_env()
        self.assertEqual(env["SEEDS"], "0 1 2 3 4")
        self.assertEqual(env["NUM_ENVS"], "4096")
        self.assertEqual(
            env["ARGS"], "--agent.max_iterations=1528 --agent.save-interval=25"
        )
        self.assertEqual(env["WANDB_MODE"], "online")
        for seed in range(5):
            fields = {**env, "SEED": str(seed), "RUN_UID": f"job1234-{seed}"}
            with self.subTest(seed=seed), patch.dict(os.environ, fields, clear=True):
                name = run_name(TASK)
                wb = wandb_fields(TASK)
                old = wandb_fields("Unitree-Go2-Rough-G1Cmd-Mixed", profile="")
            expected = f"go2.g1cmd.ablation-uniformalloc.ppo-mixed-uniformnoise-s{seed}-job1234-{seed}"
            self.assertEqual(name, expected)
            self.assertEqual(shell_name(TASK, fields), expected)
            self.assertEqual(parse_name(name)["purpose"], "ablation-uniformalloc")
            self.assertEqual(wb["group"], "uniformalloc-ppo-mixed-uniformnoise")
            self.assertEqual(old["group"], "ppo-mixed-uniformnoise")
            self.assertEqual(
                shell_fields(TASK, fields), (wb["group"], wb["job_type"], wb["tags"])
            )
            self.assertIn("task:" + TASK, wb["tags"])
            self.assertIn("profile:uniformalloc", wb["tags"])

    def test_submit_ppo_uses_campaign_and_plain_scheduler_options(self):
        with tempfile.TemporaryDirectory(prefix="cy-submit-") as tmp:
            stub = Path(tmp) / "sbatch"
            stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            stub.chmod(0o755)
            output = subprocess.check_output(
                ["/bin/bash", str(ROOT / "containers/kit/submit.sh"), SLUG, "ppo"],
                env={"PATH": tmp + ":" + os.defpath},
                text=True,
            ).splitlines()
        self.assertIn("--partition=gpu_h100_short", output)
        self.assertIn("--time=00:30:00", output)
        self.assertIn("--array=0-4", output)
        self.assertFalse(any(arg.startswith("--export") for arg in output))
        # The launcher is followed by the SITE SLUG REPO replay arguments that
        # kit-train.sbatch hands to scaldp_job_load, so the job re-sources this
        # campaign even where the scheduler strips submission exports.
        self.assertEqual(
            Path(output[-4]).resolve(), ROOT / "containers/kit-train.sbatch"
        )
        self.assertEqual(output[-3:], ["kit", SLUG, campaign_env()["REPO"]])

    def test_stable_cell_names_through_real_array_launcher(self):
        env = campaign_env()
        with tempfile.TemporaryDirectory(prefix="cy-legs-") as tmp:
            repo = Path(tmp)
            (repo / "containers").mkdir()
            naming = ROOT / "containers/kit-naming.sh"
            (repo / "containers/kit-naming.sh").write_text(naming.read_text())
            stub = repo / "containers/kit-run.sh"
            stub.write_text(
                '#!/bin/bash\nprintf "%s|%s|%s\\n" "$1" "$SEED" "$RUN_NAME"\n'
            )
            stub.chmod(0o755)
            for job in (1234, 5678):
                for seed in range(5):
                    fields = {
                        **env,
                        "REPO": str(repo),
                        "SLURM_ARRAY_JOB_ID": str(job),
                        "SLURM_ARRAY_TASK_COUNT": "5",
                        "SLURM_ARRAY_TASK_ID": str(seed),
                    }
                    result = subprocess.check_output(
                        ["/bin/bash", str(ROOT / "containers/kit-train.sbatch")],
                        env=fields,
                        text=True,
                    ).splitlines()[-1]
                    expected = f"{TASK}|{seed}|go2.g1cmd.ablation-uniformalloc.ppo-mixed-uniformnoise-s{seed}-job7448875-{seed}"
                    self.assertEqual(result, expected)

    def test_timeout_pending_leg_recovers_before_same_name_resume(self):
        import importlib.util

        if importlib.util.find_spec("mjlab") is None:
            self.skipTest("resolved PPO resume requires mjlab")
        import mjlab.tasks
        import src.tasks

        spec = importlib.util.spec_from_file_location(
            "cy_train", ROOT / "unitree_rl_mjlab/scripts/train.py"
        )
        train = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = train
        spec.loader.exec_module(train)
        cfg = train.TrainConfig.from_task(TASK)
        cfg = train.replace(cfg, checkpoint_interval_transitions=None)
        cfg.env.scene.num_envs = 4096
        cfg.agent.max_iterations = 1528
        cfg.agent.save_interval = 25
        cfg.agent.logger = "wandb"
        with tempfile.TemporaryDirectory(prefix="cy-timeout-") as tmp:
            run = Path(tmp)
            cfg.agent.run_name = run.name
            history = dict(
                leg=1,
                target_transitions=150208512,
                target_iterations=1528,
                start_transitions=0,
                start_iterations=0,
            )
            identity = dict(
                run_name=run.name,
                baseline_config=train._resolved_config(cfg),
                target_history=[history],
                wandb_run_id="same-wandb-run",
            )
            train._write_run_identity(run / "ppo_run_identity.json", identity)
            train._write_run_identity(
                run / "leg_pending.json",
                train._pending_leg_record(history, 4096, 24, {}),
            )
            for name in ("model_9.pt", "model_49.pt"):
                import torch

                torch.save({"infos": {}, "iter": int(name[6:-3])}, run / name)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(train, "select_gpus", return_value=(None, 1)),
                patch.object(train, "run_train") as worker,
            ):
                train._launch_training_locked(TASK, cfg, run, run.name)
                self.assertEqual(os.environ["WANDB_RUN_ID"], "same-wandb-run")
                self.assertEqual(os.environ["WANDB_RESUME"], "must")
                worker.assert_called_once()
            self.assertTrue(cfg.agent.resume)
            self.assertEqual(cfg.agent.load_checkpoint, "model_49.pt")
            self.assertEqual(cfg.agent.load_run, run.name)
            import json

            resumed = json.loads((run / "ppo_run_identity.json").read_text())[
                "target_history"
            ][-1]
            self.assertEqual(
                (
                    resumed["leg"],
                    resumed["start_iterations"],
                    resumed["target_iterations"],
                ),
                (2, 50, 1528),
            )


if __name__ == "__main__":
    unittest.main()
