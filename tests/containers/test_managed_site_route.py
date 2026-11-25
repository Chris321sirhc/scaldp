"""Behavioral CPU tests for the managed KIT/KISSKI launch route."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-16-go2-depth-stairs-smoke"
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
RUN_NAME = "ppo-go2-stairs-depth-clean-s0-smoke-fixed"
SOURCE_PIN = "a" * 40
MJLAB_PIN = "b" * 40
INPUT_PIN = "c" * 64


def _run(script: Path, args: tuple[str, ...], env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


class ManagedSiteRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        self.containers = self.repo / "containers"
        self.campaigns = self.containers / "kit" / "campaigns"
        self.campaigns.mkdir(parents=True)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.capture = self.root / "capture.json"
        self.sbatch_capture = self.root / "sbatch-args.json"
        self.ws_find_capture = self.root / "ws-find-called"
        self._write_executable(
            self.bin / "apptainer",
            "#!/bin/sh\nexit 0\n",
        )
        self._write_executable(
            self.bin / "ws_find",
            f"#!/bin/sh\nprintf 'called\\n' >> {self.ws_find_capture}\nprintf '%s\\n' {self.root / 'kit-base'}\n",
        )
        self._write_executable(
            self.bin / "sbatch",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "with open(os.environ['SBATCH_CAPTURE'], 'w') as f:\n"
            "    json.dump(sys.argv[1:], f)\n",
        )
        self._copy("containers/site-profile.sh")
        self._copy("containers/managed-ppo.sh")
        self._copy("containers/kit/train.sbatch")
        self._copy("containers/kit-train.sbatch")
        self._copy("containers/kit/submit.sh")
        self._copy("containers/kisski-env.sh")
        self._copy("containers/kit-env.sh")
        self._copy("containers/kit-naming.sh")
        self._campaign()

    def _copy(self, relative: str) -> Path:
        source = ROOT / relative
        target = self.repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return target

    @staticmethod
    def _write_executable(path: Path, text: str) -> None:
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)

    def _campaign(self, site_partition: str = "gpu_h100_short") -> None:
        self.campaigns.joinpath(f"{SLUG}.env").write_text(
            "export CAMPAIGN=" + SLUG + "\n"
            "export ENTRY_POINT=train.py\n"
            "export CONFIG=configs/trudi/managed_go2_depth_ppo_intent.yaml\n"
            f"export TASK={TASK}\n"
            "export ROBOT=go2\n"
            "export RUN_ALGO=ppo RUN_PROFILE=go2-depth RUN_PURPOSE=smoke\n"
            "export SEED=0 NUM_ENVS=4096 ROLLOUT_STEPS=24\n"
            "export TARGET_UPDATES=50 DEPTH_STAIRS_PROVENANCE=1\n"
            "export ARGS='--agent.save-interval=1'\n"
            "export WANDB_MODE=offline\n"
            "export KISSKI_GRES=gpu:H100:1 KISSKI_CPUS=24\n"
            f"export PARTITION={site_partition} TIME=00:30:00\n",
            encoding="utf-8",
        )

    def _env(self, **overrides: str) -> dict[str, str]:
        return {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.root / "home"),
            "LANG": "C",
            **overrides,
        }

    def test_site_resource_defaults_overrides_and_unknown_site(self) -> None:
        profile = self.repo / "containers/site-profile.sh"
        for site, expected in (
            ("kit", "kit|gpu:1|24||uc3n082,uc3n088"),
            ("kisski", "kisski|gpu:1|16|kisski-agxcave|"),
        ):
            with self.subTest(site=site):
                result = subprocess.run(
                    ["bash", "-c", '. "$1"; scaldp_site_resources; printf "%s|%s|%s|%s|%s\\n" "$SITE" "$SITE_GRES" "$SITE_CPUS" "$SITE_ACCOUNT" "$SITE_EXCLUDE"', "bash", str(profile)],
                    env=self._env(SITE=site),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)

        override = subprocess.run(
            ["bash", "-c", '. "$1"; scaldp_site_resources; printf "%s %s\\n" "$SITE_GRES" "$SITE_CPUS"', "bash", str(profile)],
            env=self._env(SITE="kit", GRES="gpu:a100:1", CPUS="12", ACCOUNT="acct-x", EXCLUDE="node-x"),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(override.returncode, 0, override.stderr)
        self.assertEqual(override.stdout.strip(), "gpu:a100:1 12")

        unknown = subprocess.run(
            ["bash", "-c", '. "$1"; scaldp_site_resources', "bash", str(profile)],
            env=self._env(SITE="elsewhere"),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(unknown.returncode, 2)
        self.assertIn("unknown launch site", unknown.stderr)

    def test_site_init_sets_site_and_kisski_offline_without_workspace_lookup(self) -> None:
        profile = self.repo / "containers/site-profile.sh"
        for site in ("kit", "kisski"):
            with self.subTest(site=site):
                env = self._env(
                    SITE=site,
                    REPO=str(self.repo),
                    BASE=str(self.root / "base"),
                    PROJECT=str(self.root / "project"),
                )
                result = subprocess.run(
                    ["bash", "-c", '. "$1"; scaldp_site_init; printf "%s|%s|%s\\n" "$RUN_SITE" "$WANDB_MODE" "$SITE_GRES"', "bash", str(profile)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip().split("|", 1)[0], site)
                if site == "kisski":
                    self.assertEqual(result.stdout.strip(), "kisski|offline|gpu:1")
                    self.assertFalse(self.ws_find_capture.exists())

    def test_submit_routes_scheduler_resources_and_job_arguments(self) -> None:
        self._install_job_stubs()
        submit = self.repo / "containers/kit/submit.sh"
        for site, partition, expected_gres, expected_cpus, expected_account, expected_exclude in (
            ("kit", "gpu_h100_short", "gpu:1", "24", None, "--exclude=uc3n082,uc3n088"),
            ("kisski", "kisski-h100", "gpu:H100:1", "24", "--account=kisski-agxcave", None),
        ):
            with self.subTest(site=site):
                self.sbatch_capture.unlink(missing_ok=True)
                if site == "kisski":
                    self._campaign(partition)
                    env = self._env(
                        SITE=site,
                        PROJECT=str(self.root / "project"),
                        KISSKI_GRES=expected_gres,
                        KISSKI_CPUS=expected_cpus,
                        SBATCH_CAPTURE=str(self.sbatch_capture),
                        REPO=str(self.repo),
                    )
                else:
                    self._campaign(partition)
                    env = self._env(
                        SBATCH_CAPTURE=str(self.sbatch_capture),
                        REPO=str(self.repo),
                    )
                result = _run(submit, (SLUG, "train", "--test-only"), env, self.root)
                self.assertEqual(result.returncode, 0, result.stderr)
                argv = json.loads(self.sbatch_capture.read_text(encoding="utf-8"))
                self.assertEqual(argv[0], "--test-only")
                self.assertIn(f"--partition={partition}", argv)
                self.assertIn(f"--gres={expected_gres}", argv)
                self.assertIn(f"--cpus-per-task={expected_cpus}", argv)
                self.assertIn("--time=00:30:00", argv)
                self.assertEqual(expected_account in argv if expected_account else False, expected_account is not None)
                self.assertEqual(expected_exclude in argv if expected_exclude else False, expected_exclude is not None)
                self.assertFalse(any(arg.startswith("--export") for arg in argv))
                # H-E198: off KIT the scheduler pair follows the provenance pins.
                site_snapshot = [] if site == "kit" else ["--scaldp-site-snapshot", partition, "00:30:00"]
                self.assertEqual(
                    argv[-8 - len(site_snapshot) :],
                    [site, SLUG, str(self.repo), "", "", SOURCE_PIN, MJLAB_PIN, INPUT_PIN, *site_snapshot],
                )

    def test_generic_submit_keeps_three_job_arguments_without_depth_provenance(self) -> None:
        submit = self.repo / "containers/kit/submit.sh"
        self._campaign()
        campaign = self.campaigns / f"{SLUG}.env"
        campaign.write_text(
            campaign.read_text(encoding="utf-8").replace(
                "export TARGET_UPDATES=50 DEPTH_STAIRS_PROVENANCE=1\n",
                "export TARGET_UPDATES=50\n",
            ),
            encoding="utf-8",
        )
        self.sbatch_capture.unlink(missing_ok=True)
        result = _run(
            submit,
            (SLUG, "train", "--test-only"),
            self._env(SBATCH_CAPTURE=str(self.sbatch_capture), REPO=str(self.repo)),
            self.root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(self.sbatch_capture.read_text(encoding="utf-8"))
        self.assertEqual(argv[-3:], ["kit", SLUG, str(self.repo)])

    def test_submit_provenance_drift_fails_before_native_dispatch(self) -> None:
        self._install_job_stubs()
        submit = self.repo / "containers/kit/submit.sh"
        self.sbatch_capture.unlink(missing_ok=True)
        submitted = _run(
            submit,
            (SLUG, "train", "--test-only"),
            self._env(SBATCH_CAPTURE=str(self.sbatch_capture), REPO=str(self.repo)),
            self.root,
        )
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        sbatch_argv = json.loads(self.sbatch_capture.read_text(encoding="utf-8"))
        job_args = sbatch_argv[-8:]
        self.assertEqual(
            job_args,
            ["kit", SLUG, str(self.repo), "", "", SOURCE_PIN, MJLAB_PIN, INPUT_PIN],
        )

        changed_source_pin = "d" * 40
        with (self.containers / "kit-go2-depth-stairs-common.sh").open(
            "a", encoding="utf-8"
        ) as common:
            common.write(
                "kit_go2_depth_stairs_resolve_provenance() { printf '%s %s %s\\n' "
                + changed_source_pin
                + " "
                + MJLAB_PIN
                + " "
                + INPUT_PIN
                + "; }\n"
            )
        self.capture.unlink(missing_ok=True)
        replay = _run(
            self.repo / "containers/kit/train.sbatch",
            tuple(job_args),
            self._env(
                PROJECT=str(self.root / "project"),
                CAPTURE=str(self.capture),
                WANDB_API_KEY="test-only-key",
            ),
            self.root,
        )
        self.assertNotEqual(replay.returncode, 0)
        self.assertIn("mismatched SCALDP_SOURCE_COMMIT", replay.stderr)
        self.assertFalse(self.capture.exists())

    def test_dry_run_does_not_call_scheduler_and_unknown_site_fails_closed(self) -> None:
        self._install_job_stubs()
        submit = self.repo / "containers/kit/submit.sh"
        self.sbatch_capture.unlink(missing_ok=True)
        dry = _run(
            submit,
            (SLUG, "train", "--dry-run"),
            self._env(REPO=str(self.repo)),
            self.root,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn(f"{self.repo}/containers/kit/train.sbatch", dry.stdout)
        self.assertIn(f"kit {SLUG} {self.repo}", dry.stdout)
        self.assertFalse(self.sbatch_capture.exists())

        unknown = _run(
            submit,
            (SLUG, "train", "--test-only"),
            self._env(SITE="unknown", REPO=str(self.repo), SBATCH_CAPTURE=str(self.sbatch_capture)),
            self.root,
        )
        self.assertNotEqual(unknown.returncode, 0)
        self.assertIn("unknown launch site", unknown.stderr)
        self.assertFalse(self.sbatch_capture.exists())

    def _install_job_stubs(self) -> None:
        containers = self.containers
        (self.repo / "configs/trudi").mkdir(parents=True, exist_ok=True)
        (self.repo / "configs/trudi/managed_go2_depth_ppo_intent.yaml").write_text("task_id: " + TASK + "\n")
        self._write_executable(
            containers / "kit-launch-common.sh",
            "kit_launch_init() { source \"$REPO/containers/site-profile.sh\"; scaldp_site_init; "
            "KIT_WANDB_ENV=(--env WANDB_MODE=\"$WANDB_MODE\" --env WANDB_PROJECT=\"$WANDB_PROJECT\" "
            "--env WANDB_ENTITY=\"$WANDB_ENTITY\"); "
            "if [[ $WANDB_MODE == online ]]; then KIT_WANDB_ENV+=(--env WANDB_API_KEY=\"${WANDB_API_KEY:-}\"); fi; "
            "KIT_TMP_BIND=(); }\n"
            "kit_wandb_effective_mode() { printf '%s' \"$WANDB_MODE\"; }\n"
            "kit_log_args() { KIT_LOG_ARGS=(); }\n",
        )
        shutil.copy2(
            ROOT / "containers/kit-go2-depth-stairs-common.sh",
            containers / "kit-go2-depth-stairs-common.sh",
        )
        with (containers / "kit-go2-depth-stairs-common.sh").open("a", encoding="utf-8") as common:
            common.write(
                "kit_go2_depth_stairs_resolve_provenance() { printf '%s %s %s\\n' "
                + SOURCE_PIN
                + " "
                + MJLAB_PIN
                + " "
                + INPUT_PIN
                + "; }\n"
            )
        self._write_executable(
            containers / "kit-run.sh",
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "source \"$REPO/containers/kit-launch-common.sh\"\n"
            "source \"$REPO/containers/kit-go2-depth-stairs-common.sh\"\n"
            "kit_go2_depth_stairs_init \"$TASK\" train.py mjlab.tasks src.tasks\n"
            "python3 - \"$CAPTURE\" \"$@\" <<'PY'\n"
            "import json, os, sys\n"
            "keys=('RUN_SITE','WANDB_MODE','WANDB_RUN_GROUP','WANDB_TAGS','TARGET_UPDATES','RUN_NAME','SCALDP_SOURCE_COMMIT',"
            "'SCALDP_COMMIT','SCALDP_WORKING_COMMIT','SCALDP_MJLAB_COMMIT','SCALDP_INPUT_SHA256',"
            "'SCALDP_DEPTH_SMOKE_WITNESSES','SITE_GRES','SITE_CPUS','SITE_ACCOUNT','SITE_EXCLUDE')\n"
            "with open(sys.argv[1], 'w') as f:\n"
            " json.dump({'args':sys.argv[2:],'env':{k:os.environ.get(k) for k in keys}}, f)\n"
            "PY\n",
        )

    def _install_legacy_ppo_capture(self) -> None:
        self._write_executable(
            self.containers / "kit-run.sh",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "keys=('TERRAINS','SEEDS','ARGS','SIF','RUN_SITE','ROBOT','SEED','TASK')\n"
            "with open(os.environ['CAPTURE'], 'w') as f:\n"
            "    json.dump({'args':sys.argv[1:],'env':{k:os.environ.get(k) for k in keys}}, f)\n",
        )

    def test_scrubbed_job_replay_dispatches_native_ppo_for_both_sites(self) -> None:
        self._install_job_stubs()
        train = self.repo / "containers/kit/train.sbatch"
        for site, target, witness, expected_mode in (
            ("kit", "25", "1", "online"),
            ("kit", "50", "0", "online"),
            ("kisski", "25", "1", "offline"),
            ("kisski", "50", "0", "offline"),
        ):
            with self.subTest(site=site, target=target, witness=witness):
                self.capture.unlink(missing_ok=True)
                self.ws_find_capture.unlink(missing_ok=True)
                env = self._env(
                    PROJECT=str(self.root / "project"),
                    CAPTURE=str(self.capture),
                    SCALDP_DEPTH_SMOKE_WITNESSES=witness,
                )
                if site == "kit":
                    env["WANDB_API_KEY"] = "test-only-key"
                result = _run(
                    train,
                    (site, SLUG, str(self.repo), target, RUN_NAME, SOURCE_PIN, MJLAB_PIN, INPUT_PIN),
                    env,
                    self.root,
                )
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                record = json.loads(self.capture.read_text(encoding="utf-8"))
                args = record["args"]
                self.assertEqual(args[0], TASK)
                self.assertIn("--eval-preflight", args)
                preflight = args.index("--eval-preflight")
                self.assertEqual(args[preflight + 1], "/workspace/configs/trudi/managed_go2_depth_ppo_intent.yaml")
                self.assertIn(f"--agent.max-iterations={target}", args)
                self.assertIn("--agent.num-steps-per-env=24", args)
                self.assertIn("--agent.save-interval=1", args)
                self.assertNotIn("--resume", args)
                self.assertEqual(record["env"]["RUN_NAME"], RUN_NAME)
                self.assertEqual(record["env"]["RUN_SITE"], site, record["env"])
                self.assertEqual(record["env"]["WANDB_MODE"], expected_mode)
                self.assertTrue(record["env"]["WANDB_RUN_GROUP"])
                self.assertIn("robot:go2-depth", record["env"]["WANDB_TAGS"])
                self.assertIn("profile:go2-depth", record["env"]["WANDB_TAGS"])
                self.assertIn(f"task:{TASK}", record["env"]["WANDB_TAGS"])
                self.assertEqual(record["env"]["SCALDP_SOURCE_COMMIT"], SOURCE_PIN)
                self.assertEqual(record["env"]["SCALDP_COMMIT"], SOURCE_PIN)
                self.assertEqual(record["env"]["SCALDP_WORKING_COMMIT"], SOURCE_PIN)
                self.assertEqual(record["env"]["SCALDP_MJLAB_COMMIT"], MJLAB_PIN)
                self.assertEqual(record["env"]["SCALDP_INPUT_SHA256"], INPUT_PIN)
                self.assertEqual(record["env"]["SCALDP_DEPTH_SMOKE_WITNESSES"], witness if witness == "1" else "")
                if site == "kisski":
                    self.assertFalse(self.ws_find_capture.exists(), "KISSKI replay must not query KIT ws_find")
                    self.assertEqual(record["env"]["SITE_GRES"], "gpu:H100:1")
                    self.assertEqual(record["env"]["SITE_CPUS"], "24")
                    self.assertEqual(record["env"]["SITE_ACCOUNT"], "kisski-agxcave")

    def test_kit_depth_replay_requires_online_credentials_before_dispatch(self) -> None:
        self._install_job_stubs()
        train = self.repo / "containers/kit/train.sbatch"
        env = self._env(PROJECT=str(self.root / "project"), CAPTURE=str(self.capture))
        result = _run(train, ("kit", SLUG, str(self.repo), "25", RUN_NAME), env, self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("online W&B credentials", result.stderr)
        self.assertFalse(self.capture.exists())

    def test_recipe_robot_mismatch_and_missing_task_fail_before_runtime(self) -> None:
        self._install_job_stubs()
        train = self.repo / "containers/kit/train.sbatch"
        campaign = self.campaigns / f"{SLUG}.env"
        original = campaign.read_text(encoding="utf-8")
        for body, expected in (
            (original.replace("export ROBOT=go2", "export ROBOT=g1"), "robot/task mismatch"),
            (original.replace(f"export TASK={TASK}\n", ""), "has no TASK or TERRAINS"),
        ):
            with self.subTest(expected=expected):
                campaign.write_text(body, encoding="utf-8")
                self.capture.unlink(missing_ok=True)
                result = _run(
                    train,
                    ("kisski", SLUG, str(self.repo)),
                    self._env(PROJECT=str(self.root / "project"), CAPTURE=str(self.capture)),
                    self.root,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)
                self.assertFalse(self.capture.exists())
        campaign.write_text(original, encoding="utf-8")

    def test_legacy_ppo_rejects_missing_terrains_or_seeds_before_kit_run(self) -> None:
        self._install_legacy_ppo_capture()
        train = self.repo / "containers/kit-train.sbatch"
        campaign = self.campaigns / f"{SLUG}.env"
        cases = (
            (
                "export ROBOT=go2\nexport SEEDS='3 7'\n",
                "must declare TERRAINS and SEEDS",
            ),
            (
                "export ROBOT=go2\nexport TERRAINS='Unitree-Go2-Stairs-Noisy'\n",
                "must declare TERRAINS and SEEDS",
            ),
        )
        for declarations, expected in cases:
            with self.subTest(declarations=declarations):
                campaign.write_text(
                    "export CAMPAIGN=" + SLUG + "\n" + declarations,
                    encoding="utf-8",
                )
                self.capture.unlink(missing_ok=True)
                result = _run(
                    train,
                    ("kisski", SLUG, str(self.repo)),
                    self._env(PROJECT=str(self.root / "project"), CAPTURE=str(self.capture)),
                    self.root,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)
                self.assertFalse(self.capture.exists())

    def test_scrubbed_legacy_ppo_replay_preserves_go2_campaign_values(self) -> None:
        self._install_legacy_ppo_capture()
        train = self.repo / "containers/kit-train.sbatch"
        terrains = "Unitree-Go2-Stairs-Noisy Unitree-Go2-Waves-Noisy"
        seeds = "3 7"
        args = "--agent.max-iterations=25 --agent.save-interval=2"
        sif = str(self.root / "custom-cu126.sif")
        (self.campaigns / f"{SLUG}.env").write_text(
            "export CAMPAIGN=" + SLUG + "\n"
            "export ROBOT=go2\n"
            f"export TERRAINS='{terrains}'\n"
            f"export SEEDS='{seeds}'\n"
            f"export ARGS='{args}'\n"
            f"export SIF='{sif}'\n"
            "export RUN_SITE=kisski\n",
            encoding="utf-8",
        )
        self.capture.unlink(missing_ok=True)
        result = _run(
            train,
            ("kisski", SLUG, str(self.repo)),
            self._env(
                CAPTURE=str(self.capture),
                SLURM_ARRAY_TASK_ID="3",
            ),
            self.root,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        record = json.loads(self.capture.read_text(encoding="utf-8"))
        self.assertEqual(record["args"][0], "Unitree-Go2-Waves-Noisy")
        self.assertEqual(record["args"][1:], args.split())
        self.assertEqual(record["env"]["ROBOT"], "go2")
        self.assertEqual(record["env"]["TERRAINS"], terrains)
        self.assertEqual(record["env"]["SEEDS"], seeds)
        self.assertEqual(record["env"]["ARGS"], args)
        self.assertEqual(record["env"]["SIF"], sif)
        self.assertEqual(record["env"]["RUN_SITE"], "kisski")
        self.assertEqual(record["env"]["SEED"], "7")

    def test_kisski_rejects_ws_find_campaign_before_command_or_sbatch(self) -> None:
        self._campaign()
        campaign = self.campaigns / f"{SLUG}.env"
        campaign.write_text(
            campaign.read_text(encoding="utf-8")
            + f"export BASE=\"$(ws_find 2>/dev/null)\"\n",
            encoding="utf-8",
        )
        submit = self.repo / "containers/kit/submit.sh"
        train = self.repo / "containers/kit/train.sbatch"
        for launcher, args, env in (
            (
                submit,
                (SLUG, "train", "--test-only"),
                self._env(
                    SITE="kisski",
                    PROJECT=str(self.root / "project"),
                    REPO=str(self.repo),
                    SBATCH_CAPTURE=str(self.sbatch_capture),
                ),
            ),
            (
                train,
                ("kisski", SLUG, str(self.repo)),
                self._env(PROJECT=str(self.root / "project"), CAPTURE=str(self.capture)),
            ),
        ):
            with self.subTest(launcher=launcher.name):
                self.ws_find_capture.unlink(missing_ok=True)
                self.sbatch_capture.unlink(missing_ok=True)
                self.capture.unlink(missing_ok=True)
                result = _run(launcher, args, env, self.root)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("KISSKI refuses KIT-only ws_find campaign", result.stderr)
                self.assertFalse(self.ws_find_capture.exists())
                self.assertFalse(self.sbatch_capture.exists())
                self.assertFalse(self.capture.exists())

    def _real_kit_run_env(self, secret: str, depth: str) -> tuple[Path, Path, dict[str, str]]:
        """Install the real kit-run.sh behind a capturing apptainer stub."""
        self._install_job_stubs()
        kit_run = self.containers / "kit-run.sh"
        shutil.copy2(ROOT / "containers/kit-run.sh", kit_run)
        apptainer_capture = self.root / "apptainer-args.json"
        self._write_executable(
            self.bin / "apptainer",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "with open(os.environ['APPTAINER_CAPTURE'], 'w') as f:\n"
            "    json.dump(sys.argv[1:], f)\n",
        )
        # Keep launch-common deterministic here; site-profile and kit-env stay real.
        self._write_executable(
            self.containers / "kit-launch-common.sh",
            "kit_launch_init() { "
            "source \"$REPO/containers/site-profile.sh\"; scaldp_site_init; "
            "kit_wandb_effective_mode() { printf '%s' \"$WANDB_MODE\"; }; "
            "KIT_WANDB_ENV=(--env WANDB_MODE=\"$WANDB_MODE\" --env WANDB_PROJECT=\"$WANDB_PROJECT\" "
            "--env WANDB_ENTITY=\"$WANDB_ENTITY\" --env WANDB_CONSOLE=\"$WANDB_CONSOLE\" "
            "--env WANDB_API_KEY=\"${WANDB_API_KEY:-}\"); KIT_TMP_BIND=(); }\n"
            "kit_wandb_effective_mode() { printf '%s' \"$WANDB_MODE\"; }\n"
            "kit_log_args() { KIT_LOG_ARGS=(--agent.logger=wandb --video True "
            "--video-interval=\"$VIDEO_INTERVAL\"); }\n",
        )
        tmpdir = self.root / "slurm-tmp"
        tmpdir.mkdir()
        env = self._env(
            REPO=str(self.repo),
            BASE=str(self.root / "base"),
            SIF=str(self.root / "image.sif"),
            LOGS=str(self.root / "logs"),
            CACHE=str(self.root / "cache"),
            KIT_TMPDIR=str(tmpdir),
            TMPDIR=str(tmpdir),
            APPTAINER_CAPTURE=str(apptainer_capture),
            DEPTH_STAIRS_PROVENANCE=depth,
            RUN_ALGO="ppo",
            RUN_PURPOSE="smoke",
            RUN_NAME=RUN_NAME,
            SEED="0",
            NUM_ENVS="4096",
            ROLLOUT_STEPS="24",
            WANDB_API_KEY=secret,
            SCALDP_SOURCE_COMMIT=SOURCE_PIN,
            SCALDP_COMMIT=SOURCE_PIN,
            SCALDP_WORKING_COMMIT=SOURCE_PIN,
            SCALDP_MJLAB_COMMIT=MJLAB_PIN,
            SCALDP_INPUT_SHA256=INPUT_PIN,
            SCALDP_DEPTH_SMOKE_WITNESSES="1",
            SLURM_JOB_ID="12345",
        )

        return kit_run, apptainer_capture, env

    def test_plain_ppo_kit_run_forwards_leg_provenance_to_apptainer(self) -> None:
        # The G1/Ant PPO path (no depth provenance) carries SCALDP_COMMIT and
        # SCALDP_WORKING_COMMIT through the same SCALDP_* forwarding loop.
        kit_run, apptainer_capture, env = self._real_kit_run_env("test-only-plain-key", "0")
        for name in ("SCALDP_SOURCE_COMMIT", "SCALDP_MJLAB_COMMIT", "SCALDP_INPUT_SHA256", "SCALDP_DEPTH_SMOKE_WITNESSES"):
            env.pop(name)
        result = _run(kit_run, (TASK, "--agent.max-iterations=25"), env, self.root)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        argv = json.loads(apptainer_capture.read_text(encoding="utf-8"))
        before_image = argv[: argv.index(str(self.root / "image.sif"))]
        pairs = {before_image[i + 1] for i, arg in enumerate(before_image) if arg == "--env"}
        for expected in (
            f"SCALDP_COMMIT={SOURCE_PIN}",
            f"SCALDP_WORKING_COMMIT={SOURCE_PIN}",
            "RUN_SITE=kit",
            "SLURM_JOB_ID=12345",
        ):
            with self.subTest(env=expected):
                self.assertIn(expected, pairs)

    def test_real_kit_run_transports_provenance_and_training_argv_to_apptainer(self) -> None:
        secret = "test-only-depth-api-key"
        kit_run, apptainer_capture, env = self._real_kit_run_env(secret, "1")
        tmpdir = Path(env["KIT_TMPDIR"])

        result = _run(kit_run, (TASK, "--agent.max-iterations=25"), env, self.root)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertNotIn(secret, result.stdout)
        argv = json.loads(apptainer_capture.read_text(encoding="utf-8"))
        self.assertEqual(argv[0], "exec")
        image_index = argv.index(str(self.root / "image.sif"))
        before_image = argv[:image_index]
        after_image = argv[image_index + 1 :]
        self.assertIn(f"WANDB_API_KEY={secret}", before_image)

        for name, value in (
            ("SCALDP_SOURCE_COMMIT", SOURCE_PIN),
            ("SCALDP_COMMIT", SOURCE_PIN),
            ("SCALDP_WORKING_COMMIT", SOURCE_PIN),
            ("SCALDP_MJLAB_COMMIT", MJLAB_PIN),
            ("SCALDP_INPUT_SHA256", INPUT_PIN),
            ("SCALDP_DEPTH_SMOKE_WITNESSES", "1"),
            ("PYTHONPATH", "/workspace/src:/workspace:/workspace/unitree_rl_mjlab"),
        ):
            with self.subTest(env=name):
                self.assertIn("--env", before_image)
                self.assertIn(f"{name}={value}", before_image)
        for bind in (
            f"{self.repo}:/workspace",
            f"{self.repo}/unitree_rl_mjlab:/workspace/unitree_rl_mjlab",
            f"{self.repo}/configs:/workspace/configs:ro",
            f"{self.root}/logs:/workspace/unitree_rl_mjlab/logs",
            f"{self.root}/cache:{self.root}/home/.cache",
            str(tmpdir),
        ):
            with self.subTest(bind=bind):
                self.assertIn("--bind", before_image)
                self.assertIn(bind, before_image)
        self.assertIn("--pwd", before_image)
        self.assertIn("/workspace/unitree_rl_mjlab", before_image)

        self.assertEqual(after_image[:3], ["python", "scripts/train.py", TASK])
        self.assertIn("--agent.logger=wandb", after_image)
        self.assertIn("--video", after_image)
        self.assertIn("--video-interval=50000000", after_image)
        self.assertIn("--agent.max-iterations=25", after_image)

    def test_invalid_site_slug_and_target_fail_before_native_dispatch(self) -> None:
        self._install_job_stubs()
        train = self.repo / "containers/kit/train.sbatch"
        for args, needle in (
            (("unknown", SLUG, str(self.repo), "25", RUN_NAME), "unknown launch site"),
            (("kit", "bad-slug", str(self.repo), "25", RUN_NAME), "invalid campaign slug"),
            (("kit", SLUG, str(self.repo), "5088", RUN_NAME), "1..5087 cumulative updates"),
            (("kit", SLUG, str(self.repo), "", "", "bad-source", MJLAB_PIN, INPUT_PIN), "malformed submission provenance pins"),
        ):
            with self.subTest(args=args):
                self.capture.unlink(missing_ok=True)
                result = _run(train, args, self._env(PROJECT=str(self.root / "project"), CAPTURE=str(self.capture)), self.root)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(needle, result.stderr)
                self.assertFalse(self.capture.exists())


if __name__ == "__main__":
    unittest.main()
