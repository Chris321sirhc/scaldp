"""Mechanical contract checks for the parameterised kit campaign launchers.

Batch B of plan 06-code: containers/kit/{train,eval,verify}.sbatch and
submit.sh must carry zero campaign values, fail closed on a missing required
variable, and enforce the date-first campaign slug. The launchers exist from
this batch on; the campaign .env files arrive with the migration batches.
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "containers/kit"
TRAIN = KIT / "train.sbatch"
EVAL = KIT / "eval.sbatch"
VERIFY = KIT / "verify.sbatch"
SUBMIT = KIT / "submit.sh"

SLUG_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$"

# Campaign tokens no launcher may carry. The plan's acceptance grep names
# 250m / box-arms / w0g / terrain names; this is that set plus the other
# campaign families and the terrain task ids. The shared verifier's own name
# (kit-trudi-verify-100m.py) is the one sanctioned appearance of a historical
# campaign number, so "100m" is deliberately not a token.
CAMPAIGN_TOKENS = (
    "250m",
    "500m",
    "box-arms",
    "w0g",
    "w0i",
    "w0j",
    "kneeankle",
    "hiproll",
    "Unitree-G1",
    "Stairs",
    "Slopes",
    "RandomRough",
    "Waves",
)

TRAIN_REQUIRED = (
    "CAMPAIGN",
    "CONFIG",
    "TASK",
    "ENTRY_POINT",
    "SEED",
    "PARTITION",
    "TIME",
    "RUN_PURPOSE",
    "RUN_ALGO",
)
EVAL_REQUIRED = ("CAMPAIGN", "TASK", "ENTRY_POINT", "PARTITION", "TIME", "RUN_PURPOSE")
VERIFY_REQUIRED = (
    "CAMPAIGN",
    "RUN_DIR",
    "VERIFY_ITERATIONS",
    "VERIFY_COMPLETION_SOURCE",
)


def _bash_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HOME": "/HOME_PLACEHOLDER",
        "LANG": "C",
    }
    if overrides:
        env.update(overrides)
    return env


def _run(
    script: Path, overrides: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script)],
        env=_bash_env(overrides),
        capture_output=True,
        text=True,
        timeout=60,
    )


class SyntaxTests(unittest.TestCase):
    def test_all_four_shell_files_parse(self) -> None:
        for path in (TRAIN, EVAL, VERIFY, SUBMIT):
            with self.subTest(path=path.name):
                subprocess.run(["bash", "-n", str(path)], check=True)


class LauncherSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sources = {
            path: path.read_text(encoding="utf-8")
            for path in (TRAIN, EVAL, VERIFY, SUBMIT)
        }

    def test_launchers_carry_no_campaign_tokens(self) -> None:
        for path in (TRAIN, EVAL, VERIFY):
            source = self.sources[path]
            for token in CAMPAIGN_TOKENS:
                with self.subTest(path=path.name, token=token):
                    self.assertNotIn(token, source)

    def test_no_file_uses_sbatch_export(self) -> None:
        for path, source in self.sources.items():
            with self.subTest(path=path.name):
                self.assertNotIn("--export", source)

    def test_every_file_pins_the_slug_regex(self) -> None:
        for path, source in self.sources.items():
            with self.subTest(path=path.name):
                self.assertIn(SLUG_PATTERN, source)

    def test_run_identity_carries_the_algorithm(self) -> None:
        source = TRAIN.read_text(encoding="utf-8")
        # Run-naming-convention §4.1/§4.2.1: the display name is the §4.1 name,
        # composed by the ONE identity function (H-E31), and RUN_ALGO still
        # reaches the container through the explicit --env channel. The campaign
        # slug and the cell ride the campaign: tag, not the name.
        self.assertIn('source "$REPO/containers/kit-naming.sh"', source)
        self.assertIn('RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"', source)
        self.assertIn('kit_export_wandb_fields "$TASK"', source)
        self.assertIn('--env RUN_ALGO="$RUN_ALGO"', source)
        self.assertIn('--run-name "$RUN_NAME"', source)
        self.assertIn('--env WANDB_RUN_GROUP="$WANDB_RUN_GROUP"', source)
        self.assertIn('--env WANDB_TAGS="$WANDB_TAGS"', source)

    def test_launchers_route_through_kit_launch_common(self) -> None:
        for path in (TRAIN, EVAL, VERIFY):
            source = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertIn('source "$REPO/containers/kit-launch-common.sh"', source)
                self.assertIn("kit_launch_init", source)

    def test_eval_enables_python_faulthandler(self) -> None:
        self.assertIn("--env PYTHONFAULTHANDLER=1", self.sources[EVAL])


class FailClosedTests(unittest.TestCase):
    """A scrubbed environment must stop each launcher before any site setup.

    The validation blocks run before the first `source`, so these runs never
    touch kit-env.sh, the layout guard or the preflight and are deterministic
    on a workstation.
    """

    def test_train_fails_closed_naming_every_missing_variable(self) -> None:
        result = _run(TRAIN)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to launch", result.stderr)
        for var in TRAIN_REQUIRED:
            with self.subTest(var=var):
                self.assertIn(var, result.stderr)

    def test_eval_fails_closed_naming_every_missing_variable(self) -> None:
        result = _run(EVAL)
        self.assertNotEqual(result.returncode, 0)
        for var in EVAL_REQUIRED:
            with self.subTest(var=var):
                self.assertIn(var, result.stderr)

    def test_verify_fails_closed_naming_every_missing_variable(self) -> None:
        result = _run(VERIFY)
        self.assertNotEqual(result.returncode, 0)
        for var in VERIFY_REQUIRED:
            with self.subTest(var=var):
                self.assertIn(var, result.stderr)

    def test_train_names_the_one_variable_that_is_missing(self) -> None:
        for absent in TRAIN_REQUIRED:
            present: dict[str, str] = {
                var: "stub" for var in TRAIN_REQUIRED if var != absent
            }
            if "ENTRY_POINT" in present:
                present["ENTRY_POINT"] = "train_trudi_mjlab.py"
            with self.subTest(var=absent):
                result = _run(TRAIN, present)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(absent, result.stderr)

    def test_verify_slurm_out_source_requires_the_slurm_out_path(self) -> None:
        overrides: dict[str, str] = dict(
            zip(
                VERIFY_REQUIRED,
                ("2026-09-20-demo", "demo/task-1_0_s0", "477", "slurm-out"),
            )
        )
        result = _run(VERIFY, overrides)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("VERIFY_SLURM_OUT", result.stderr)

    def test_verify_rejects_an_unknown_completion_source(self) -> None:
        overrides: dict[str, str] = dict(
            zip(
                VERIFY_REQUIRED,
                ("2026-09-20-demo", "demo/task-1_0_s0", "477", "carrier-pigeon"),
            )
        )
        result = _run(VERIFY, overrides)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("VERIFY_COMPLETION_SOURCE", result.stderr)

    def test_train_rejects_an_unsupported_entry_point(self) -> None:
        overrides: dict[str, str] = dict.fromkeys(TRAIN_REQUIRED, "stub")
        overrides.update(
            {
                "CAMPAIGN": "2026-09-20-demo",
                "ENTRY_POINT": "train_something_else.py",
            }
        )
        result = _run(TRAIN, overrides)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("train_something_else.py", result.stderr)


class SlugRegexTests(unittest.TestCase):
    def test_the_shipped_pattern_accepts_date_first_and_rejects_slug_first(
        self,
    ) -> None:
        # Test the pattern the launcher actually carries, not a copy of it.
        source = TRAIN.read_text(encoding="utf-8")
        match = re.search(r"campaign_re='([^']+)'", source)
        assert match is not None, "train.sbatch must define campaign_re"
        pattern = re.compile(match.group(1))
        for good in (
            "2026-09-20-slopes-bounds",
            "2026-01-01-a",
            "2026-12-31-ppo-c1-slopes",
        ):
            with self.subTest(good=good):
                self.assertIsNotNone(pattern.fullmatch(good))
        for bad in (
            "slopes-bounds-2026-09-20",  # slug-first: the historical form
            "09-20-2026-slopes",
            "2026-9-20-slopes",
            "2026-09-2-slopes",
            "2026-09-20-Slopes",
            "2026-09-20-slopes_bounds",
            "2026-09-20 slopes",
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(pattern.fullmatch(bad), bad)

    def test_train_rejects_a_slug_first_campaign_at_runtime(self) -> None:
        overrides: dict[str, str] = dict.fromkeys(TRAIN_REQUIRED, "stub")
        overrides.update(
            {
                "CAMPAIGN": "slopes-bounds-2026-09-20",
                "ENTRY_POINT": "train_trudi_mjlab.py",
            }
        )
        result = _run(TRAIN, overrides)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CAMPAIGN", result.stderr)
        self.assertIn(SLUG_PATTERN, result.stderr)


class E157CampaignIdentityTests(unittest.TestCase):
    def test_rescore_kit_keeps_one_slug_matched_campaign_env(self) -> None:
        slug = "2026-10-23-go2-depth-final-waves-rescore-kit-e157"
        campaigns = ROOT / "containers/kit/campaigns"
        canonical_env = campaigns / f"{slug}.env"

        self.assertTrue(canonical_env.is_file())
        for suffix in ("pilot", "remaining"):
            with self.subTest(suffix=suffix):
                self.assertFalse((campaigns / f"{slug}-{suffix}.env").exists())

        source = canonical_env.read_text(encoding="utf-8")
        match = re.search(r'^export CAMPAIGN=["\']?([^"\'\n]+)', source, re.MULTILINE)
        self.assertIsNotNone(match, "the canonical campaign env must declare CAMPAIGN")
        assert match is not None
        self.assertEqual(match.group(1), slug)


class SubmitScriptTests(unittest.TestCase):
    """submit.sh is exercised from a copy in a temp dir, with a stub sbatch."""

    def _make_tree(self, tmp: Path) -> Path:
        containers = tmp / "containers"
        tree = containers / "kit"
        tree.mkdir(parents=True)
        shutil.copy2(SUBMIT, tree / "submit.sh")
        shutil.copy2(ROOT / "containers/site-profile.sh", containers / "site-profile.sh")
        (tree / "campaigns").mkdir()
        # Stub launcher targets; the stub sbatch never reads them.
        for kind in ("train", "eval", "verify"):
            (tree / f"{kind}.sbatch").write_text("#!/bin/bash\n", encoding="utf-8")
        return tree

    @staticmethod
    def _write_stub_sbatch(tmp: Path) -> Path:
        stub_bin = tmp / "bin"
        stub_bin.mkdir()
        stub = stub_bin / "sbatch"
        stub.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
        stub.chmod(0o755)
        return stub_bin

    def _run_submit(
        self, tree: Path, stub_bin: Path, *args: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(tree / "submit.sh"), *args],
            env={
                "PATH": f"{stub_bin}:/usr/bin:/bin",
                "HOME": "/HOME_PLACEHOLDER",
                "LANG": "C",
            },
            capture_output=True,
            text=True,
            timeout=60,
            cwd=tree.parent.parent,
        )

    def test_refuses_a_missing_campaign_env(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree, stub_bin = self._make_tree(Path(raw)), None
            stub_bin = self._write_stub_sbatch(tree)
            result = self._run_submit(tree, stub_bin, "2026-09-20-nope", "train")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("2026-09-20-nope", result.stderr)
            self.assertIn("no campaign env", result.stderr)

    def test_refuses_a_slug_first_slug(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._make_tree(Path(raw))
            stub_bin = self._write_stub_sbatch(tree)
            result = self._run_submit(tree, stub_bin, "demo-2026-09-20", "train")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(SLUG_PATTERN, result.stderr)

    def test_refuses_an_unknown_kind(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._make_tree(Path(raw))
            stub_bin = self._write_stub_sbatch(tree)
            result = self._run_submit(tree, stub_bin, "2026-09-20-demo", "deploy")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("usage", result.stderr)

    def test_refuses_an_env_without_partition_or_time(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._make_tree(Path(raw))
            stub_bin = self._write_stub_sbatch(tree)
            (tree / "campaigns/2026-09-20-demo.env").write_text(
                "export CAMPAIGN=2026-09-20-demo\n", encoding="utf-8"
            )
            result = self._run_submit(tree, stub_bin, "2026-09-20-demo", "train")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("PARTITION", result.stderr)

    def test_submits_plain_with_scheduler_options_from_the_env(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._make_tree(Path(raw))
            stub_bin = self._write_stub_sbatch(tree)
            (tree / "campaigns/2026-09-20-demo.env").write_text(
                "\n".join(
                    [
                        "export CAMPAIGN=2026-09-20-demo",
                        "export PARTITION=gpu_h100",
                        "export TIME=24:00:00",
                        "export ARRAY=0-3",
                        "export TASK=stub-task",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            result = self._run_submit(tree, stub_bin, "2026-09-20-demo", "train")
            self.assertEqual(result.returncode, 0, result.stderr)
            args = result.stdout.splitlines()
            self.assertIn("--job-name=train-2026-09-20-demo", args)
            self.assertIn("--partition=gpu_h100", args)
            self.assertIn("--time=24:00:00", args)
            self.assertIn("--array=0-3", args)
            # The campaign values reach the job through the sourced shell
            # environment, never through the command line.
            self.assertNotIn("CAMPAIGN=2026-09-20-demo", args)
            self.assertNotIn("TASK=stub-task", args)
            self.assertNotIn("--export", args)
            self.assertTrue(args[-4].endswith("train.sbatch"))
            self.assertEqual(args[-3:], ["kit", "2026-09-20-demo", str(tree.parent.parent)])

    def test_defaults_the_array_to_one_cell(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._make_tree(Path(raw))
            stub_bin = self._write_stub_sbatch(tree)
            (tree / "campaigns/2026-09-20-solo.env").write_text(
                "export PARTITION=gpu_h100\nexport TIME=02:00:00\n", encoding="utf-8"
            )
            result = self._run_submit(tree, stub_bin, "2026-09-20-solo", "eval")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--array=0-0", result.stdout.splitlines())

    def test_verify_is_never_submitted_as_an_array(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._make_tree(Path(raw))
            stub_bin = self._write_stub_sbatch(tree)
            (tree / "campaigns/2026-09-20-check.env").write_text(
                "export PARTITION=dev_cpu\nexport TIME=00:15:00\nexport ARRAY=0-3\n",
                encoding="utf-8",
            )
            result = self._run_submit(tree, stub_bin, "2026-09-20-check", "verify")
            self.assertEqual(result.returncode, 0, result.stderr)
            args = result.stdout.splitlines()
            self.assertIn("--job-name=verify-2026-09-20-check", args)
            self.assertNotIn("--array=0-3", args)


class TrainRunDirBindingTests(unittest.TestCase):
    """The trainer's --run-dir must live under the container side of the logs bind.

    The trainer runs inside the apptainer image, where $LOGS exists only as the
    /workspace/logs bind target (kit-env.sh resolves $LOGS on the host). A
    host-absolute --run-dir therefore writes outside the bind mount. This test
    runs the real launcher body against a stub kit-launch-common.sh and a stub
    apptainer that emulates the bind mounts, then proves the directory named by
    the container-side path exists under the host side of the logs bind.
    """

    STUB_HELPER = """\
kit_launch_init() { :; }
kit_log_args() { KIT_LOG_ARGS=(); }
LOGS="${STUB_LOGS:?}"
CACHE="${STUB_CACHE:-${TMPDIR:-/tmp}}"
SIF="${STUB_SIF:-stub.sif}"
KIT_WANDB_ENV=(--env STUB=1)
KIT_TMP_BIND=()
WANDB_MODE=disabled
"""
    # The stub acts as the container runtime: it records its argv and creates the
    # run directory through the bind it was handed, exactly as a trainer writing
    # its container-side --run-dir would appear on the host.
    STUB_APPTAINER = """\
#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$@" > "$STUB_CAPTURE"
for arg in "$@"; do
  [ "$arg" != --eval-preflight-only ] || exit 0
done
run_dir=""
binds=()
prev=""
for arg in "$@"; do
  if [ "$prev" = "--run-dir" ]; then run_dir="$arg"; fi
  if [ "$prev" = "--bind" ]; then binds+=("$arg"); fi
  prev="$arg"
done
best_cont=""
best_host=""
for b in "${binds[@]}"; do
  host="${b%%:*}"
  cont="${b#*:}"
  case "$run_dir" in
    "$cont"/*)
      if [ "${#cont}" -gt "${#best_cont}" ]; then best_cont="$cont"; best_host="$host"; fi
      ;;
  esac
done
if [ -z "$best_cont" ]; then
  echo "stub apptainer: --run-dir '$run_dir' is not under any bind mount" >&2
  exit 1
fi
rel="${run_dir#"$best_cont"/}"
mkdir -p "$best_host/$rel"
printf '%s\\n' "$best_host/$rel" > "$STUB_RESOLVED"
exit 0
"""

    def test_the_run_dir_the_container_sees_exists_under_the_logs_bind(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = Path(raw)
            helper_dir = tree / "fake_repo" / "containers"
            helper_dir.mkdir(parents=True)
            (helper_dir / "kit-launch-common.sh").write_text(
                self.STUB_HELPER, encoding="utf-8"
            )
            (helper_dir / "kit").mkdir()
            shutil.copy2(KIT / "run-lookup.sh", helper_dir / "kit" / "run-lookup.sh")
            # The launcher sources the REAL kit-naming.sh out of $REPO, so the
            # identity the stub apptainer captures is the real §4.1 composition.
            shutil.copy2(
                ROOT / "containers" / "kit-naming.sh", helper_dir / "kit-naming.sh"
            )
            stub_bin = tree / "stub_bin"
            stub_bin.mkdir()
            # The real lookup helper invokes host python3. Keep the deliberately
            # scrubbed PATH, but expose the interpreter running this test under
            # that command name rather than replacing or mocking the lookup.
            (stub_bin / "python3").symlink_to(sys.executable)
            stub = stub_bin / "apptainer"
            stub.write_text(self.STUB_APPTAINER, encoding="utf-8")
            stub.chmod(0o755)
            host_logs = tree / "host_logs"
            host_logs.mkdir()
            capture = tree / "apptainer.argv"
            resolved = tree / "resolved.path"

            result = _run(
                TRAIN,
                {
                    "PATH": f"{stub_bin}:/usr/bin:/bin:/usr/local/bin",
                    "REPO": str(tree / "fake_repo"),
                    "STUB_LOGS": str(host_logs),
                    "STUB_CACHE": str(tree / "cache"),
                    "STUB_CAPTURE": str(capture),
                    "STUB_RESOLVED": str(resolved),
                    "CAMPAIGN": "2026-09-23-run-dir-test",
                    "CONFIG": "configs/trudi/shared.yaml",
                    "TASK": "Unitree-G1-Stairs",
                    "ENTRY_POINT": "train_trudi_mjlab.py",
                    "SEED": "0",
                    "PARTITION": "gpu_h100",
                    "TIME": "00:10:00",
                    "RUN_PURPOSE": "probe",
                    "RUN_ALGO": "trudi-base",
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            argv = capture.read_text(encoding="utf-8").splitlines()

            binds = [
                argv[index + 1] for index, arg in enumerate(argv) if arg == "--bind"
            ]
            self.assertIn(f"{host_logs}:/workspace/logs", binds)
            run_dir = argv[argv.index("--run-dir") + 1]
            self.assertTrue(run_dir.startswith("/workspace/logs/"), run_dir)
            self.assertNotIn(str(host_logs), run_dir)

            # The container-side path, translated through the logs bind, is the
            # directory the stub created and the banner reports on the host side.
            host_side = resolved.read_text(encoding="utf-8").strip()
            self.assertTrue(host_side.startswith(str(host_logs)), host_side)
            self.assertTrue((Path(host_side)).is_dir(), host_side)
            self.assertEqual(
                host_side,
                str(host_logs / Path(run_dir).relative_to("/workspace/logs")),
            )
            self.assertIn(f"run_dir={host_side}", result.stdout)


class TrainSpoolLookupTests(unittest.TestCase):
    """The Slurm-spooled launcher must load the lookup helper from $REPO."""

    def test_spooled_launcher_finds_lookup_in_repo_and_resolves_identity(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = Path(raw)
            spool_dir = tree / "slurm" / "spool" / "job123"
            spool_dir.mkdir(parents=True)
            spooled_launcher = spool_dir / "train.sbatch"
            shutil.copy2(TRAIN, spooled_launcher)

            repo = tree / "fixture_repo"
            helper_dir = repo / "containers" / "kit"
            helper_dir.mkdir(parents=True)
            lookup_helper = helper_dir / "run-lookup.sh"
            shutil.copy2(KIT / "run-lookup.sh", lookup_helper)
            (repo / "containers" / "kit-launch-common.sh").write_text(
                TrainRunDirBindingTests.STUB_HELPER, encoding="utf-8"
            )
            shutil.copy2(
                ROOT / "containers" / "kit-naming.sh",
                repo / "containers" / "kit-naming.sh",
            )

            # In Slurm, BASH_SOURCE[0] is this spooled path. It is deliberately
            # distinct from the helper's location, and no helper exists beside
            # the copied launcher.
            self.assertNotEqual(spooled_launcher.resolve(), lookup_helper.resolve())
            self.assertFalse((spool_dir / "run-lookup.sh").exists())

            stub_bin = tree / "stub_bin"
            stub_bin.mkdir()
            (stub_bin / "python3").symlink_to(sys.executable)
            apptainer = stub_bin / "apptainer"
            apptainer.write_text(
                TrainRunDirBindingTests.STUB_APPTAINER, encoding="utf-8"
            )
            apptainer.chmod(0o755)
            host_logs = tree / "host_logs"
            host_logs.mkdir()
            capture = tree / "apptainer.argv"
            resolved = tree / "resolved.path"

            result = subprocess.run(
                ["bash", str(spooled_launcher)],
                env=_bash_env(
                    {
                        "PATH": f"{stub_bin}:/usr/bin:/bin:/usr/local/bin",
                        "REPO": str(repo),
                        "STUB_LOGS": str(host_logs),
                        "STUB_CACHE": str(tree / "cache"),
                        "STUB_CAPTURE": str(capture),
                        "STUB_RESOLVED": str(resolved),
                        "CAMPAIGN": "2026-09-27-spool-lookup-test",
                        "CONFIG": "configs/trudi/shared.yaml",
                        "TASK": "Unitree-G1-Stairs",
                        "ENTRY_POINT": "train_trudi_mjlab.py",
                        "SEED": "7",
                        "PARTITION": "gpu_h100",
                        "TIME": "00:10:00",
                        "RUN_PURPOSE": "smoke",
                        "RUN_ALGO": "trudi-base",
                        "SLURM_JOB_ID": "123",
                    }
                ),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            run_name = "smoke.trudi-base-stairs-uniformnoise-s7-job123"
            run_dir = host_logs / "2026-09-27-spool-lookup-test" / run_name
            self.assertTrue(run_dir.is_dir())
            self.assertIn(f"run_name={run_name}", result.stdout)
            self.assertIn(f"run_dir={run_dir}", result.stdout)
            self.assertEqual(
                (host_logs / "2026-09-27-spool-lookup-test" / "runs.tsv").read_text(
                    encoding="utf-8"
                ),
                f"cell\tseed\trun name\tfirst job\n0\t7\t{run_name}\t123\n",
            )


class TrainTaskArgumentTests(unittest.TestCase):
    """Each entry point receives the task the way its CLI takes it (S-T-KIT-AM-ENTRY).

    train_trudi_mjlab.py reads the task positionally. train_trudi_action_matching.py
    has no positional and reads the config's task_id, so the launcher passes it no
    task and refuses a TASK that disagrees with the config. These run the real
    launcher body against the stubs of TrainRunDirBindingTests and read back the
    argument vector the container would have run.
    """

    AM_OVERLAY = "configs/trudi/action_matching_ant_flat.yaml"

    def _launch(
        self, tree: Path, **overrides: str
    ) -> tuple[subprocess.CompletedProcess[str], Path]:
        repo = tree / "fake_repo"
        helper_dir = repo / "containers"
        helper_dir.mkdir(parents=True, exist_ok=True)
        (helper_dir / "kit-launch-common.sh").write_text(
            TrainRunDirBindingTests.STUB_HELPER, encoding="utf-8"
        )
        (helper_dir / "kit").mkdir(exist_ok=True)
        shutil.copy2(KIT / "run-lookup.sh", helper_dir / "kit" / "run-lookup.sh")
        # The launcher sources the REAL kit-naming.sh out of $REPO, so the argv
        # pinned below is the actual §4.1 composition, not a stub echo.
        shutil.copy2(
            ROOT / "containers" / "kit-naming.sh", helper_dir / "kit-naming.sh"
        )
        stub_bin = tree / "stub_bin"
        stub_bin.mkdir(exist_ok=True)
        # run-lookup.sh is production logic: let its python3 call reach the
        # genuine interpreter without widening the test's scrubbed PATH.
        python3 = stub_bin / "python3"
        if not python3.exists():
            python3.symlink_to(sys.executable)
        stub = stub_bin / "apptainer"
        stub.write_text(TrainRunDirBindingTests.STUB_APPTAINER, encoding="utf-8")
        stub.chmod(0o755)
        (tree / "host_logs").mkdir(exist_ok=True)
        capture = tree / "apptainer.argv"
        env = {
            "PATH": f"{stub_bin}:/usr/bin:/bin:/usr/local/bin",
            "REPO": str(repo),
            "STUB_LOGS": str(tree / "host_logs"),
            "STUB_CACHE": str(tree / "cache"),
            "STUB_CAPTURE": str(capture),
            "STUB_RESOLVED": str(tree / "resolved.path"),
            "CAMPAIGN": "2026-09-24-task-arg-test",
            "SEED": "7",
            "PARTITION": "gpu_h100_short",
            "TIME": "00:10:00",
            "RUN_PURPOSE": "smoke",
            "SLURM_JOB_ID": "4242",
        }
        env.update(overrides)
        return _run(TRAIN, env), capture

    def _write_config(self, tree: Path, rel: str, text: str) -> None:
        path = tree / "fake_repo" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    @staticmethod
    def _trainer_argv(capture: Path) -> list[str]:
        argv = capture.read_text(encoding="utf-8").splitlines()
        return argv[argv.index("stub.sif") + 1 :]

    def test_mjlab_argv_carries_the_41_identity(self) -> None:
        # The §4.1 name (with the campaign env's smoke purpose) and the exact
        # vector the launcher renders for the same inputs.
        with tempfile.TemporaryDirectory() as raw:
            tree = Path(raw)
            result, capture = self._launch(
                tree,
                ENTRY_POINT="train_trudi_mjlab.py",
                TASK="Unitree-G1-Stairs",
                CONFIG="configs/trudi/shared.yaml",
                RUN_ALGO="trudi-base",
                NUM_ENVS="64",
                ARGS="--max-iterations 2",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                self._trainer_argv(capture),
                [
                    "python",
                    "-u",
                    "scripts/train_trudi_mjlab.py",
                    "Unitree-G1-Stairs",
                    "--config",
                    "configs/trudi/shared.yaml",
                    "--device",
                    "cuda:0",
                    "--seed",
                    "7",
                    "--num-envs",
                    "64",
                    "--run-dir",
                    "/workspace/logs/2026-09-24-task-arg-test/smoke.trudi-base-stairs-uniformnoise-s7-job4242",
                    "--run-name",
                    "smoke.trudi-base-stairs-uniformnoise-s7-job4242",
                    "--max-iterations",
                    "2",
                ],
            )

    def test_purpose_none_names_a_main_run_without_a_purpose_token(self) -> None:
        # RUN_PURPOSE=none passes the fail-closed check but leaves the optional
        # §4.1 purpose slot empty; the Go2 recipe token stays in the prefix.
        with tempfile.TemporaryDirectory() as raw:
            result, capture = self._launch(
                Path(raw),
                ENTRY_POINT="train_trudi_mjlab.py",
                TASK="Unitree-Go2-Stairs-G1Cmd-TeacherBox",
                CONFIG="configs/trudi/shared.yaml",
                RUN_ALGO="trudi-base",
                RUN_PURPOSE="none",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            argv = self._trainer_argv(capture)
            self.assertEqual(
                argv[argv.index("--run-name") + 1],
                "go2.g1cmd.trudi-base-stairs-teacherbox-uniformnoise-s7-job4242",
            )

    def test_mjlab_needs_no_config_file_on_the_host(self) -> None:
        # The task_id check is the action-matching branch only; a Base launch
        # never reads its config on the host.
        with tempfile.TemporaryDirectory() as raw:
            result, _ = self._launch(
                Path(raw),
                ENTRY_POINT="train_trudi_mjlab.py",
                TASK="Unitree-G1-Stairs",
                CONFIG="configs/does-not-exist.yaml",
                RUN_ALGO="trudi-base",
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_action_matching_command_line_carries_no_task(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = Path(raw)
            # The real Ant-Flat overlay, so the check parses a shipped file,
            # trailing comment included.
            self._write_config(
                tree,
                self.AM_OVERLAY,
                (ROOT / self.AM_OVERLAY).read_text(encoding="utf-8"),
            )
            result, capture = self._launch(
                tree,
                ENTRY_POINT="train_trudi_action_matching.py",
                TASK="Ant-Flat",
                CONFIG=self.AM_OVERLAY,
                RUN_ALGO="trudi-action-matching",
                ARGS="--teacher /workspace/teacher.pt --max-iterations 2",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                self._trainer_argv(capture),
                [
                    "python",
                    "-u",
                    "scripts/train_trudi_action_matching.py",
                    "--config",
                    self.AM_OVERLAY,
                    "--device",
                    "cuda:0",
                    "--seed",
                    "7",
                    "--run-dir",
                    "/workspace/logs/2026-09-24-task-arg-test/ant.smoke.trudi-action-matching-ant-flat-uniformnoise-s7-job4242",
                    "--run-name",
                    "ant.smoke.trudi-action-matching-ant-flat-uniformnoise-s7-job4242",
                    "--teacher",
                    "/workspace/teacher.pt",
                    "--max-iterations",
                    "2",
                ],
            )

    def test_action_matching_accepts_a_quoted_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = Path(raw)
            self._write_config(
                tree,
                "configs/am.yaml",
                'task_id: "Ant-Flat"  # quoted\nteachers:\n  - task_id: other\n',
            )
            result, capture = self._launch(
                tree,
                ENTRY_POINT="train_trudi_action_matching.py",
                TASK="Ant-Flat",
                CONFIG="configs/am.yaml",
                RUN_ALGO="trudi-action-matching",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("Ant-Flat", self._trainer_argv(capture)[:4])

    def test_action_matching_refuses_a_task_that_disagrees_with_the_config(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = Path(raw)
            self._write_config(
                tree,
                self.AM_OVERLAY,
                (ROOT / self.AM_OVERLAY).read_text(encoding="utf-8"),
            )
            result, capture = self._launch(
                tree,
                ENTRY_POINT="train_trudi_action_matching.py",
                TASK="stub-other-task",
                CONFIG=self.AM_OVERLAY,
                RUN_ALGO="trudi-action-matching",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("refusing to launch", result.stderr)
            self.assertIn("'stub-other-task'", result.stderr)
            self.assertIn("'Ant-Flat'", result.stderr)
            self.assertFalse(capture.exists(), "apptainer ran despite the mismatch")

    def test_action_matching_refuses_a_config_without_a_top_level_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = Path(raw)
            # A nested task_id (a teacher record) is not the trainer's task.
            self._write_config(
                tree, "configs/am.yaml", "teachers:\n  - task_id: Ant-Flat\n"
            )
            result, capture = self._launch(
                tree,
                ENTRY_POINT="train_trudi_action_matching.py",
                TASK="Ant-Flat",
                CONFIG="configs/am.yaml",
                RUN_ALGO="trudi-action-matching",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("no top-level task_id", result.stderr)
            self.assertFalse(capture.exists())

    def test_action_matching_refuses_a_missing_config(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            result, capture = self._launch(
                Path(raw),
                ENTRY_POINT="train_trudi_action_matching.py",
                TASK="Ant-Flat",
                CONFIG="configs/missing.yaml",
                RUN_ALGO="trudi-action-matching",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not found", result.stderr)
            self.assertFalse(capture.exists())


class KisskiSiteSnapshotTests(unittest.TestCase):
    """H-E198: KISSKI strips submit exports, so PARTITION/TIME ride script args.

    The blind campaign sits outside the route-snapshot list and its .env
    defaults PARTITION and TIME to empty, which killed 16933678 and 16954050.
    """

    SLUG = "2026-10-29-go2-blind-inputs"
    SITE_SNAPSHOT_TAIL = ["--scaldp-site-snapshot", "kisski", "24:00:00"]

    def _dry_run_job_args(self, site: str, **extra: str) -> list[str]:
        result = subprocess.run(
            ["bash", str(SUBMIT), self.SLUG, "train", "--dry-run"],
            env=_bash_env({"SITE": site, "PROJECT": "/kisski-test/project", **extra}),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = shlex.split(result.stdout.splitlines()[-1])
        return argv[argv.index(str(TRAIN)) + 1 :]

    def _train_up_to_validation(self, tmp: Path) -> Path:
        # The launcher body up to the campaign checks; site setup never runs.
        body = TRAIN.read_text(encoding="utf-8")
        cut = body.index("# The two entry points take the task differently.")
        script = tmp / "train-validation.sbatch"
        script.write_text(
            body[:cut] + 'echo "validated PARTITION=$PARTITION TIME=$TIME"\n',
            encoding="utf-8",
        )
        return script

    def _job(self, script: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
        # env -i: the job sees none of the submit shell's exports.
        return subprocess.run(
            ["env", "-i", "PATH=/usr/bin:/bin", "bash", str(script), *args],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_kisski_submit_snapshots_partition_and_time(self) -> None:
        job_args = self._dry_run_job_args("kisski")
        self.assertEqual(job_args, ["kisski", self.SLUG, str(ROOT), *self.SITE_SNAPSHOT_TAIL])

    def test_submit_time_overrides_reach_the_snapshot(self) -> None:
        job_args = self._dry_run_job_args("kisski", PARTITION="kisski-h100", TIME="12:00:00")
        self.assertEqual(job_args[-3:], ["--scaldp-site-snapshot", "kisski-h100", "12:00:00"])

    def test_kit_keeps_the_plain_three_arguments(self) -> None:
        job_args = self._dry_run_job_args("kit", PARTITION="gpu_h100", TIME="24:00:00")
        self.assertEqual(job_args, ["kit", self.SLUG, str(ROOT)])

    def test_job_with_stripped_exports_passes_campaign_validation(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            script = self._train_up_to_validation(Path(raw))
            result = self._job(script, self._dry_run_job_args("kisski"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("validated PARTITION=kisski TIME=24:00:00", result.stdout)

    def test_job_without_the_snapshot_still_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            script = self._train_up_to_validation(Path(raw))
            result = self._job(script, ["kisski", self.SLUG, str(ROOT)])
            self.assertEqual(result.returncode, 1)
            self.assertIn("missing required campaign variables", result.stderr)
            self.assertIn("PARTITION", result.stderr)

    def test_malformed_site_snapshots_are_refused(self) -> None:
        base = ["kisski", self.SLUG, str(ROOT), "--scaldp-site-snapshot"]
        cases = {
            "malformed site snapshot argument count": [*base, "kisski"],
            "site snapshot PARTITION is malformed": [*base, "kisski;id", "24:00:00"],
            "site snapshot TIME is malformed": [*base, "kisski", "1 day"],
        }
        with tempfile.TemporaryDirectory() as raw:
            script = self._train_up_to_validation(Path(raw))
            for message, args in cases.items():
                with self.subTest(message):
                    result = self._job(script, args)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(message, result.stderr)

    def test_snapshot_after_provenance_pins_loads(self) -> None:
        pins = ["a" * 40, "b" * 40, "c" * 64]
        args = ["kisski", self.SLUG, str(ROOT), "", "", *pins, *self.SITE_SNAPSHOT_TAIL]
        result = subprocess.run(
            [
                "env", "-i", "PATH=/usr/bin:/bin", "bash", "-c",
                'source "$1/containers/site-profile.sh"; shift; scaldp_job_load "$@"; '
                'printf "%s %s %s\\n" "$PARTITION" "$TIME" "$SCALDP_INPUT_SHA256"',
                "job", str(ROOT), *args,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[-1].split(), ["kisski", "24:00:00", "c" * 64])

    def test_route_snapshot_campaigns_keep_their_own_form(self) -> None:
        result = subprocess.run(
            ["bash", str(SUBMIT), "2026-10-17-go2-depth-final-mixed", "train", "--dry-run"],
            env=_bash_env(
                {"SITE": "kisski", "PROJECT": "/kisski-test/project", "NUM_ENVS": "2048"}
            ),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--scaldp-route-snapshot", result.stdout)
        self.assertNotIn("--scaldp-site-snapshot", result.stdout)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
