"""CPU-only route checks for the shared Go2 depth campaigns.

The tests render the real submit route and replay the real train.sbatch campaign
loader. A local Apptainer stub records the explicit ``--env`` arguments, so the
H1a lambda check covers the job-to-container boundary without starting Slurm.
"""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-18-go2-depth-h1a"
LAMBDAS = {
    "H1A_TRUDI_KD_LAMBDA": "0.02",
    "H1A_TRUDI_AM_LAMBDA": "10.0",
    "H1A_GAUSSIAN_KD_LAMBDA": "0.005",
    "H1A_GAUSSIAN_AM_LAMBDA": "0.1",
}
SCALDP_LAMBDAS = {f"SCALDP_{name}": value for name, value in LAMBDAS.items()}


class ShareEnvRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.capture = self.root / "apptainer.jsonl"
        self.sbatch_capture = self.root / "sbatch.json"
        self.route_capture = self.root / "route-environment.txt"
        self._copy("containers/site-profile.sh")
        self._copy("containers/kisski-env.sh")
        self._copy("containers/kit-env.sh")
        self._copy("containers/kit-naming.sh")
        self._copy("containers/kit/submit.sh")
        self._copy("containers/kit/train.sbatch")
        self._copy("containers/kit/run-lookup.sh")
        for campaign in (
            "2026-10-17-go2-depth-final-mixed",
            "2026-10-17-go2-depth-final-smoke",
            SLUG,
        ):
            self._copy(f"containers/kit/campaigns/{campaign}.env")
        (self.repo / "site.env").write_text(
            'SITE_PARTITION="ext-h100"\n'
            'SITE_ACCOUNT=""\n'
            'SITE_TIME_LIMIT="12:34:56"\n'
            'SITE_GRES="gpu:1"\n'
            'SITE_CPUS="24"\n'
            'SITE_GPU_MEM_GIB="94"\n'
            'SITE_GPU_CLASS="h100"\n'
            f'SITE_SCRATCH="{self.root / "scratch"}"\n'
            'SITE_MEM=""\nSITE_EXCLUDE=""\nSITE_SBATCH_EXTRA=""\n'
            'SITE_TMPDIR=""\nSITE_RUNTIME_SETUP=""\n'
            'WANDB_MODE="offline"\nWANDB_ENTITY="test"\nWANDB_PROJECT="test"\n',
            encoding="utf-8",
        )
        self._write_executable(
            self.bin / "apptainer",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "args = sys.argv[1:]\n"
            "env = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == '--env']\n"
            "with open(os.environ['APPTAINER_CAPTURE'], 'a') as out:\n"
            " json.dump({'env': env, 'argv': args}, out); out.write('\\n')\n",
        )
        self._write_executable(
            self.bin / "sbatch",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "with open(os.environ['SBATCH_CAPTURE'], 'w') as out:\n"
            " json.dump(sys.argv[1:], out)\n",
        )
        self._write_executable(
            self.repo / "containers/kit-launch-common.sh",
            "kit_launch_init() { LOGS=\"$TEST_LOGS\"; CACHE=\"$TEST_CACHE\"; "
            "SIF=\"${SIF:-test.sif}\"; WANDB_MODE=offline; WANDB_PROJECT=test; WANDB_ENTITY=test; "
            "RUN_SITE=\"$SITE\"; KIT_WANDB_ENV=(--env WANDB_MODE=offline); "
            "KIT_TMP_BIND=(); printf '%s|%s|%s|%s|%s|%s|%s|%s\\n' "
            "\"$NUM_ENVS\" \"$ARRAY\" \"$PARTITION\" \"$TIME\" "
            "\"${H1A_TRUDI_KD_LAMBDA:-}\" \"${H1A_TRUDI_AM_LAMBDA:-}\" "
            "\"${H1A_GAUSSIAN_KD_LAMBDA:-}\" \"${H1A_GAUSSIAN_AM_LAMBDA:-}\" > \"$TEST_ROUTE_CAPTURE\"; "
            "export LOGS CACHE SIF WANDB_MODE RUN_SITE; }\n"
            "kit_log_args() { KIT_LOG_ARGS=(); }\n",
        )
        (self.repo / ".scaldp-commit").write_text("source-pin\n", encoding="utf-8")
        (self.repo / "unitree_rl_mjlab").mkdir(parents=True, exist_ok=True)

    def _copy(self, relative: str) -> Path:
        source = ROOT / relative
        target = self.repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return target

    @staticmethod
    def _write_executable(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def _env(self, **values: str) -> dict[str, str]:
        return {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.root / "home"),
            "LANG": "C",
            "PROJECT": str(self.root / "project"),
            "REPO": str(self.repo),
            "APPTAINER_CAPTURE": str(self.capture),
            "SBATCH_CAPTURE": str(self.sbatch_capture),
            "TEST_ROUTE_CAPTURE": str(self.route_capture),
            "TEST_LOGS": str(self.root / "logs"),
            "TEST_CACHE": str(self.root / "cache"),
            **values,
        }

    def test_campaign_renders_same_env_count_array_partition_and_time_on_both_sites(self) -> None:
        for campaign in (
            "2026-10-17-go2-depth-final-mixed",
            "2026-10-17-go2-depth-final-smoke",
            SLUG,
        ):
            for site, partition, account in (
                ("kit", "gpu_h100_short", None),
                ("kisski", "kisski", "--account=kisski-agxcave"),
                ("kisski", "kisski-h100", "--account=kisski-agxcave"),
                ("external", "ext-h100", None),
            ):
                for num_envs in ("4096", "2048"):
                    for array in ("9-17", "3,7-11:2%2"):
                        with self.subTest(
                            campaign=campaign,
                            site=site,
                            partition=partition,
                            num_envs=num_envs,
                            array=array,
                        ):
                            values = {
                                "SITE": site,
                                "PARTITION": partition,
                                "TIME": "11:22:33",
                                "NUM_ENVS": num_envs,
                                "ARRAY": array,
                            }
                            if campaign == SLUG:
                                values.update(LAMBDAS)
                            result = subprocess.run(
                                [
                                    "bash",
                                    str(self.repo / "containers/kit/submit.sh"),
                                    campaign,
                                    "train",
                                    "--dry-run",
                                ],
                                cwd=self.root,
                                env=self._env(**values),
                                capture_output=True,
                                text=True,
                                timeout=20,
                            )
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertIn(f"--partition={partition}", result.stdout)
                            self.assertIn("--time=11:22:33", result.stdout)
                            rendered_command = result.stdout.replace("\\,", ",")
                            self.assertIn(f"--array={array}", rendered_command)
                            self.assertNotIn("--export", result.stdout)
                            if account is None:
                                self.assertNotIn("--account=", result.stdout)
                            else:
                                self.assertIn(account, result.stdout)

    def test_env_i_job_replay_uses_bounded_snapshot_for_container_forwarding(self) -> None:
        for site, partition in (
            ("kit", "gpu_h100_short"),
            ("kisski", "kisski"),
            ("external", "ext-h100"),
        ):
            for num_envs in ("2048", "4096"):
                with self.subTest(site=site, num_envs=num_envs):
                    self.capture.unlink(missing_ok=True)
                    self.sbatch_capture.unlink(missing_ok=True)
                    shutil.rmtree(self.root / "logs", ignore_errors=True)
                    submit_env = self._env(
                        SITE=site,
                        NUM_ENVS=num_envs,
                        ARRAY="3,7-11:2%2",
                        PARTITION=partition,
                        TIME="12:34:56",
                        SBATCH_CAPTURE=str(self.sbatch_capture),
                        **LAMBDAS,
                    )
                    submitted = subprocess.run(
                        [
                            "bash",
                            str(self.repo / "containers/kit/submit.sh"),
                            SLUG,
                            "train",
                        ],
                        cwd=self.root,
                        env=submit_env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(submitted.returncode, 0, submitted.stderr)
                    sbatch_args = json.loads(self.sbatch_capture.read_text(encoding="utf-8"))
                    self.assertFalse(any(arg.startswith("--export") for arg in sbatch_args))
                    script_index = sbatch_args.index(str(self.repo / "containers/kit/train.sbatch"))
                    job_args = sbatch_args[script_index + 1 :]

                    # Slurm's job environment contains runtime basics and array
                    # metadata, while the operator choices arrive only in argv.
                    job_env = self._env(SLURM_ARRAY_TASK_ID="3")
                    for name in (
                        "REPO",
                        "SITE",
                        "NUM_ENVS",
                        "ARRAY",
                        "PARTITION",
                        "TIME",
                        *LAMBDAS,
                    ):
                        job_env.pop(name, None)
                    replayed = subprocess.run(
                        ["bash", str(self.repo / "containers/kit/train.sbatch"), *job_args],
                        cwd=self.root,
                        env=job_env,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(replayed.returncode, 0, replayed.stderr + replayed.stdout)
                    calls = [
                        json.loads(line)
                        for line in self.capture.read_text(encoding="utf-8").splitlines()
                    ]
                    self.assertGreaterEqual(len(calls), 2, "preflight and training use the real runner path")
                    for call in calls:
                        forwarded = dict(
                            item.split("=", 1)
                            for item in call["env"]
                            if item.startswith("SCALDP_H1A_")
                        )
                        self.assertEqual(forwarded, SCALDP_LAMBDAS)
                    self.assertIn("--num-envs", calls[-1]["argv"])
                    num_env_index = calls[-1]["argv"].index("--num-envs")
                    self.assertEqual(calls[-1]["argv"][num_env_index + 1], num_envs)
                    self.assertIn(f"partition={partition}", replayed.stdout)
                    self.assertIn("time=12:34:56", replayed.stdout)
                    self.assertIn(f"num_envs={num_envs}", replayed.stdout)
                    snapshot = self.route_capture.read_text(encoding="utf-8").strip().split("|")
                    self.assertEqual(
                        snapshot,
                        [num_envs, "3,7-11:2%2", partition, "12:34:56", *LAMBDAS.values()],
                    )

    def test_final_and_smoke_snapshots_blank_incidental_h1a_values(self) -> None:
        for campaign in (
            "2026-10-17-go2-depth-final-mixed",
            "2026-10-17-go2-depth-final-smoke",
        ):
            with self.subTest(campaign=campaign):
                self.sbatch_capture.unlink(missing_ok=True)
                result = subprocess.run(
                    ["bash", str(self.repo / "containers/kit/submit.sh"), campaign, "train"],
                    cwd=self.root,
                    env=self._env(
                        SITE="kit",
                        NUM_ENVS="2048",
                        ARRAY="0-3",
                        PARTITION="gpu_h100_short",
                        TIME="00:30:00",
                        H1A_TRUDI_KD_LAMBDA="0.01",
                    ),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                argv = json.loads(self.sbatch_capture.read_text(encoding="utf-8"))
                marker_index = argv.index("--scaldp-route-snapshot")
                self.assertEqual(argv[marker_index + 5 : marker_index + 9], ["", "", "", ""])

    def test_sif_snapshot_survives_stripped_environment_and_campaign_replay(self) -> None:
        campaign = self.repo / f"containers/kit/campaigns/{SLUG}.env"
        campaign.write_text(
            campaign.read_text(encoding="utf-8")
            + 'export SIF="${SIF:-/campaign/replayed.sif}"\n',
            encoding="utf-8",
        )
        selected_sif = str(self.root / "project/scaldp/unitree-rl-mjlab-cu126-kit-884d534d.sif")
        submitted = subprocess.run(
            ["bash", str(self.repo / "containers/kit/submit.sh"), SLUG, "train"],
            cwd=self.root,
            env=self._env(
                SITE="kisski",
                SIF=selected_sif,
                NUM_ENVS="2048",
                ARRAY="0-3",
                PARTITION="kisski",
                TIME="10:05:00",
                SBATCH_CAPTURE=str(self.sbatch_capture),
                **LAMBDAS,
            ),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        sbatch_args = json.loads(self.sbatch_capture.read_text(encoding="utf-8"))
        self.assertFalse(any(arg.startswith("--export") for arg in sbatch_args))
        script_index = sbatch_args.index(str(self.repo / "containers/kit/train.sbatch"))
        job_args = sbatch_args[script_index + 1 :]
        marker_index = job_args.index("--scaldp-route-snapshot")
        self.assertEqual(job_args[marker_index + 9], selected_sif)

        stripped_env = self._env(SLURM_ARRAY_TASK_ID="0")
        for name in ("SITE", "REPO", "SIF", "NUM_ENVS", "ARRAY", "PARTITION", "TIME", *LAMBDAS):
            stripped_env.pop(name, None)
        replayed = subprocess.run(
            ["bash", str(self.repo / "containers/kit/train.sbatch"), *job_args],
            cwd=self.root,
            env=stripped_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(replayed.returncode, 0, replayed.stderr + replayed.stdout)
        calls = [json.loads(line) for line in self.capture.read_text(encoding="utf-8").splitlines()]
        self.assertGreaterEqual(len(calls), 2)
        self.assertIn(selected_sif, calls[-1]["argv"])

    def test_final_smoke_replays_grete_interactive_after_environment_strip(self) -> None:
        campaign = "2026-10-17-go2-depth-final-smoke"
        submitted = subprocess.run(
            ["bash", str(self.repo / "containers/kit/submit.sh"), campaign, "train"],
            cwd=self.root,
            env=self._env(
                SITE="kisski",
                NUM_ENVS="2048",
                ARRAY="0-3",
                PARTITION="grete:interactive",
                TIME="00:30:00",
                SBATCH_CAPTURE=str(self.sbatch_capture),
            ),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        sbatch_args = json.loads(self.sbatch_capture.read_text(encoding="utf-8"))
        self.assertFalse(any(arg.startswith("--export") for arg in sbatch_args))
        script_index = sbatch_args.index(str(self.repo / "containers/kit/train.sbatch"))
        job_args = sbatch_args[script_index + 1 :]
        marker_index = job_args.index("--scaldp-route-snapshot")
        self.assertEqual(job_args[marker_index + 3], "grete:interactive")

        stripped_env = self._env(SLURM_ARRAY_TASK_ID="0")
        for name in ("SITE", "REPO", "SIF", "NUM_ENVS", "ARRAY", "PARTITION", "TIME"):
            stripped_env.pop(name, None)
        replayed = subprocess.run(
            ["bash", str(self.repo / "containers/kit/train.sbatch"), *job_args],
            cwd=self.root,
            env=stripped_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(replayed.returncode, 0, replayed.stderr + replayed.stdout)
        self.assertIn("partition=grete:interactive", replayed.stdout)

    def test_final_campaign_dry_run_uses_kisski_resource_defaults(self) -> None:
        campaign = "2026-10-17-go2-depth-final-mixed"
        result = subprocess.run(
            [
                "bash",
                str(self.repo / "containers/kit/submit.sh"),
                campaign,
                "train",
                "--dry-run",
            ],
            cwd=self.root,
            env=self._env(
                SITE="kisski",
                BASE=str(self.root / "final-launch-kisski-preview"),
                NUM_ENVS="2048",
                KISSKI_PARTITION="kisski",
                KISSKI_TIME="10:05:00",
                ARRAY="21-41",
            ),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--partition=kisski", result.stdout)
        self.assertIn("--time=10:05:00", result.stdout)
        self.assertNotIn("--export", result.stdout)
        rendered_command = next(
            line for line in result.stdout.splitlines() if line.startswith("sbatch ")
        )
        rendered_args = shlex.split(rendered_command)
        marker_index = rendered_args.index("--scaldp-route-snapshot")
        self.assertEqual(
            rendered_args[marker_index + 1 : marker_index + 5],
            ["2048", "21-41", "kisski", "10:05:00"],
        )

    def test_empty_sif_snapshot_uses_site_default_and_relative_path_refuses(self) -> None:
        campaign = self.repo / f"containers/kit/campaigns/{SLUG}.env"
        campaign.write_text(
            campaign.read_text(encoding="utf-8")
            + 'export SIF="${SIF:-/campaign/replayed.sif}"\n',
            encoding="utf-8",
        )
        profile = str(self.repo / "containers/site-profile.sh")
        common_args = [
            "kisski", SLUG, str(self.repo), "--scaldp-route-snapshot",
            "2048", "0-3", "kisski", "10:05:00", *LAMBDAS.values(),
        ]
        defaulted = subprocess.run(
            [
                "bash", "-c",
                '. "$1"; shift; scaldp_job_load "$@"; scaldp_site_init; printf "%s\\n" "$SIF"',
                "bash", profile, *common_args, "",
            ],
            cwd=self.root,
            env=self._env(),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(defaulted.returncode, 0, defaulted.stderr)
        self.assertEqual(
            defaulted.stdout.strip().splitlines()[-1],
            f"{self.root}/project/scaldp/unitree-rl-mjlab-cu126.sif",
        )

        relative = subprocess.run(
            ["bash", "-c", '. "$1"; shift; scaldp_job_load "$@"', "bash", profile, *common_args, "relative.sif"],
            cwd=self.root,
            env=self._env(),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(relative.returncode, 2)
        self.assertIn("route snapshot SIF must be an absolute path", relative.stderr)

    def test_external_dry_run_allows_deploy_time_placeholder_but_replay_rejects_it(self) -> None:
        dry_run = subprocess.run(
            [
                "bash",
                str(self.repo / "containers/kit/submit.sh"),
                SLUG,
                "train",
                "--dry-run",
            ],
            cwd=self.root,
            env=self._env(
                SITE="external",
                NUM_ENVS="2048",
                ARRAY="3,7-11:2%2",
                PARTITION="ext-h100",
                TIME="<SITE_TIME_LIMIT>",
                **LAMBDAS,
            ),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(dry_run.returncode, 0, dry_run.stderr)
        self.assertIn("SITE_TIME_LIMIT", dry_run.stdout)

        profile = str(self.repo / "containers/site-profile.sh")
        for array, time, expected in (
            ("0-3", "<SITE_TIME_LIMIT>", "TIME is malformed"),
            ("3,7-11:0%2", "12:34:56", "ARRAY is malformed"),
        ):
            with self.subTest(array=array, time=time):
                rejected = subprocess.run(
                    [
                        "bash",
                        "-c",
                        '. "$1"; shift; scaldp_job_load "$@"',
                        "bash",
                        profile,
                        "external",
                        SLUG,
                        str(self.repo),
                        "--scaldp-route-snapshot",
                        "2048",
                        array,
                        "ext-h100",
                        time,
                        *LAMBDAS.values(),
                    ],
                    cwd=self.root,
                    env=self._env(),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(rejected.returncode, 2)
                self.assertIn(expected, rejected.stderr)


if __name__ == "__main__":
    unittest.main()
