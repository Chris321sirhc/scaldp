"""Contract checks for the KISSKI site twin (brief AO, 2026-09-24).

containers/kisski-env.sh must resolve BASE from $PROJECT without ws_find,
export every name the KIT launchers read, and stay sourceable on a
workstation. containers/kit/submit.sh selects site resources and passes the
site, campaign and repo to the job; tests exercise scheduler argv and stripped
job replay without pinning historical KIT output bytes.
containers/kisski/smoke.sbatch is the one-job site validation.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINERS = ROOT / "containers"
KISSKI_ENV = CONTAINERS / "kisski-env.sh"
KIT_ENV = CONTAINERS / "kit-env.sh"
KIT_NAMING = CONTAINERS / "kit-naming.sh"
SUBMIT = CONTAINERS / "kit" / "submit.sh"
SMOKE = CONTAINERS / "kisski" / "smoke.sbatch"
CONTAINERFILE = CONTAINERS / "Containerfile"
APPTAINER_DEF = CONTAINERS / "Apptainer.def"
KISSKI_CONTAINERFILE = CONTAINERS / "kisski" / "Containerfile.cu126"
KISSKI_MANIFEST = CONTAINERS / "kisski" / "pyproject.toml"
KISSKI_LOCK = CONTAINERS / "kisski" / "uv.lock"

# The KISSKI image the env twin points at by default (brief AQ; pin chosen by
# the control plane 2026-09-25: torch 2.12.0+cu126).
SIF_NAME = "unitree-rl-mjlab-cu126.sif"
# The torch wheel the control plane pinned, cp311/x86_64, as recorded in the
# lane report and locked in containers/kisski/uv.lock.
PINNED_TORCH_WHEEL = "torch-2.12.0%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl"
PINNED_TORCH_SHA256 = "94eb1c8fc870446adfbeb550633708529c1baa9907e2c82d3bb2e76c7dd1d644"

SLUG = "2026-09-24-kisski-smoke"

# The names containers/kit-launch-common.sh and containers/kit/*.sbatch read
# from the environment. kisski-env.sh must export every one of them so the
# unedited KIT launchers can run on KISSKI.
KIT_LAUNCHER_NAMES = (
    "BASE",
    "REPO",
    "SIF",
    "LOGS",
    "CACHE",
    "KIT_TMPDIR",
    "WANDB_MODE",
    "WANDB_PROJECT",
    "TRUDI_WANDB_PROJECT",
    "WANDB_ENTITY",
    "WANDB_CONSOLE",
    "VIDEO_INTERVAL",
    "RUN_CONTRACT",
    "RUN_ALGO",
    "RUN_PURPOSE",
    "RUN_KIND",
)

FORBIDDEN_KEY_NAMES = ("cluster_key.key", "wandb.key", "wandb-api-key")

SCRUB = {"PATH": "/usr/bin:/bin", "HOME": "/HOME_PLACEHOLDER", "LANG": "C"}


def _code_lines(source: str) -> str:
    """The source without full-line comments: prose may explain a ban, code
    may not commit one."""
    return "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith("#")
    )


def _bash_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(SCRUB)
    if overrides:
        env.update(overrides)
    return env


def _run(
    script: Path | str, args: tuple[str, ...], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _source_env(
    script: Path, overrides: dict[str, str] | None = None
) -> tuple[int, dict[str, str], str]:
    """Source a script and return (rc, env-dict, stderr)."""
    result = subprocess.run(
        ["bash", "-c", f'. "{script}"; env'],
        env=_bash_env(overrides),
        capture_output=True,
        text=True,
        timeout=60,
    )
    values: dict[str, str] = {}
    for line in result.stdout.splitlines():
        key, _, value = line.partition("=")
        values[key] = value
    return result.returncode, values, result.stderr


def _git_show(rev: str, path: str) -> str:
    result = subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        self_fail = f"git show {rev}:{path} failed: {result.stderr}"
        raise AssertionError(self_fail)
    return result.stdout


class SyntaxTests(unittest.TestCase):
    def test_kisski_shell_files_parse(self) -> None:
        for path in (KISSKI_ENV, SMOKE, SUBMIT):
            with self.subTest(path=path):
                subprocess.run(["bash", "-n", str(path)], check=True)

    def test_no_kisski_file_names_ws_find(self) -> None:
        # KISSKI has no workspace file system; ws_find is the KIT mechanism
        # that must not leak into any executable line of these files.
        for path in (KISSKI_ENV, SMOKE, SUBMIT):
            with self.subTest(path=path.name):
                self.assertNotIn(
                    "ws_find", _code_lines(path.read_text(encoding="utf-8"))
                )

    def test_no_kisski_file_names_a_key_file(self) -> None:
        for path in (KISSKI_ENV, SMOKE, SUBMIT):
            code = _code_lines(path.read_text(encoding="utf-8"))
            for token in FORBIDDEN_KEY_NAMES:
                with self.subTest(path=path.name, token=token):
                    self.assertNotIn(token, code)

    def test_kisski_env_has_no_sbatch_line(self) -> None:
        # kit-env.sh's Slurm caveat: #SBATCH headers are parsed before the body
        # runs, so the env file must not carry site constants into one.
        for line in KISSKI_ENV.read_text(encoding="utf-8").splitlines():
            self.assertFalse(line.startswith("#SBATCH"), line)


class BaseResolutionTests(unittest.TestCase):
    def test_base_defaults_to_project_scaldp(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            project = Path(raw)
            rc, values, err = _source_env(KISSKI_ENV, {"PROJECT": str(project)})
            self.assertEqual(rc, 0, err)
            base = str(project / "scaldp")
            self.assertEqual(values["BASE"], base)
            self.assertEqual(values["REPO"], base)
            self.assertEqual(values["SIF"], f"{base}/{SIF_NAME}")
            self.assertEqual(values["LOGS"], f"{base}/scaldp-logs")
            self.assertEqual(values["CACHE"], f"{base}/.cache")

    def test_explicit_base_wins_without_project(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = str(Path(raw) / "elsewhere")
            rc, values, err = _source_env(KISSKI_ENV, {"BASE": base})
            self.assertEqual(rc, 0, err)
            self.assertEqual(values["BASE"], base)
            self.assertEqual(values["SIF"], f"{base}/{SIF_NAME}")

    def test_fails_closed_without_base_and_project(self) -> None:
        result = subprocess.run(
            ["bash", "-c", f'. "{KISSKI_ENV}"'],
            env=_bash_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("BASE", result.stderr)
        self.assertIn("PROJECT", result.stderr)


class ExportedNamesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project = "/nonexistent-project-root"
        rc, values, err = _source_env(KISSKI_ENV, {"PROJECT": cls.project})
        cls.rc, cls.values, cls.err = rc, values, err

    def test_sources_clean(self) -> None:
        self.assertEqual(self.rc, 0, self.err)

    def test_every_kit_launcher_name_is_exported(self) -> None:
        for name in KIT_LAUNCHER_NAMES:
            with self.subTest(name=name):
                self.assertIn(name, self.values)

    def test_wandb_defaults_to_offline_without_a_key(self) -> None:
        self.assertEqual(self.values["WANDB_MODE"], "offline")
        self.assertNotIn("WANDB_API_KEY", self.values)
        self.assertEqual(self.values.get("WANDB_KEY_FILE", "__unset__"), "")

    def test_wandb_identity_matches_kit(self) -> None:
        # Offline KISSKI runs are synced later; they must land beside the KIT
        # runs, so the entity/project defaults stay identical.
        rc, kit_values, _ = _source_env(KIT_ENV, {"BASE": "/tmp/kit-base"})
        self.assertEqual(rc, 0)
        for name in (
            "WANDB_ENTITY",
            "WANDB_PROJECT",
            "WANDB_CONSOLE",
            "VIDEO_INTERVAL",
            "RUN_CONTRACT",
        ):
            with self.subTest(name=name):
                self.assertEqual(self.values[name], kit_values[name])

    def test_scheduler_defaults_match_the_site_facts(self) -> None:
        self.assertEqual(self.values["KISSKI_ACCOUNT"], "kisski-agxcave")
        self.assertEqual(self.values["KISSKI_PARTITION"], "kisski")
        self.assertEqual(self.values["KISSKI_ALT_PARTITION"], "kisski-h100")
        self.assertEqual(self.values["KISSKI_TIME"], "24:00:00")
        self.assertEqual(self.values["KISSKI_INET"], "0")

    def test_cuda_compat_is_opt_in_and_off_by_default(self) -> None:
        self.assertEqual(self.values.get("KISSKI_CUDA_COMPAT", "__unset__"), "")


class DualSourceTests(unittest.TestCase):
    """kisski-env.sh first, kit-env.sh second: the KISSKI values survive.

    The scrubbed PATH has no ws_find, so if the kit-env.sh re-source tried to
    resolve a workspace it would fail the run instead of silently succeeding.
    """

    SNIPPET = f'. "{KISSKI_ENV}"; . "{KIT_ENV}"; env'

    def run_dual(self, overrides: dict[str, str]) -> tuple[int, dict[str, str], str]:
        result = subprocess.run(
            ["bash", "-c", self.SNIPPET],
            env=_bash_env(overrides),
            capture_output=True,
            text=True,
            timeout=60,
        )
        values: dict[str, str] = {}
        for line in result.stdout.splitlines():
            key, _, value = line.partition("=")
            values[key] = value
        return result.returncode, values, result.stderr

    def test_kit_env_re_source_keeps_kisski_values(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = str(Path(raw) / "scaldp")
            rc, values, err = self.run_dual({"PROJECT": raw})
            self.assertEqual(rc, 0, err)
            self.assertEqual(values["BASE"], base)
            self.assertEqual(values["REPO"], base)
            self.assertEqual(values["SIF"], f"{base}/{SIF_NAME}")
            self.assertEqual(values["LOGS"], f"{base}/scaldp-logs")
            self.assertEqual(values["CACHE"], f"{base}/.cache")
            self.assertEqual(values["WANDB_MODE"], "offline")
            # kit-env.sh re-derives its own KIT key-file default on re-source
            # (`:-` substitutes on empty), but with WANDB_MODE=offline nothing
            # ever consults it and no key may materialise.
            self.assertNotIn("WANDB_API_KEY", values)

    def test_kit_env_re_source_still_supplies_its_own_kit_names(self) -> None:
        # The launcher chain depends on kit-env.sh existing side by side, not
        # on it being neutered: its KIT_* scheduler constants and the wandb
        # effective-mode helper must still be there for KIT trees.
        with tempfile.TemporaryDirectory() as raw:
            rc, values, err = self.run_dual({"PROJECT": raw})
            self.assertEqual(rc, 0, err)
            self.assertEqual(values["KIT_ACCOUNT"], "ka")
            self.assertEqual(values["KIT_PARTITION"], "gpu_h100")
            helper = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'. "{KISSKI_ENV}"; . "{KIT_ENV}"; type kit_wandb_effective_mode',
                ],
                env=_bash_env({"PROJECT": raw}),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(helper.returncode, 0, helper.stderr)
            self.assertIn("kit_wandb_effective_mode", helper.stdout)


class StubSubmitTree:
    """A temp containers/ tree with a stub sbatch that prints its argv."""

    def __init__(self, raw: str, submit_text: str) -> None:
        self.root = Path(raw)
        self.containers = self.root / "containers"
        self.kit = self.containers / "kit"
        self.kit.mkdir(parents=True)
        (self.kit / "submit.sh").write_text(submit_text, encoding="utf-8")
        (self.kit / "campaigns").mkdir()
        for kind in ("train", "eval", "verify"):
            (self.kit / f"{kind}.sbatch").write_text("#!/bin/bash\n", encoding="utf-8")
        for name in ("kisski-env.sh", "kit-naming.sh", "site-profile.sh"):
            shutil.copy2(CONTAINERS / name, self.containers / name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        stub = self.bin / "sbatch"
        stub.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
        stub.chmod(0o755)

    def add_kisski_smoke(self) -> None:
        smoke_dir = self.containers / "kisski"
        smoke_dir.mkdir(exist_ok=True)
        shutil.copy2(SMOKE, smoke_dir / "smoke.sbatch")

    def add_campaign(self, slug: str, body: str) -> None:
        (self.kit / "campaigns" / f"{slug}.env").write_text(body, encoding="utf-8")

    def run(
        self, *args: str, overrides: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": "/HOME_PLACEHOLDER",
            "LANG": "C",
        }
        if overrides:
            env.update(overrides)
        env.setdefault("REPO", str(self.root))
        return subprocess.run(
            ["bash", str(self.kit / "submit.sh"), *args],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )


# H-E44 (brief BN): KIT train and eval exclude the two known EGL-bad nodes.
RENDER_EXCLUSION = "--exclude=uc3n082,uc3n088"

class KitSubmitRoutingTests(unittest.TestCase):
    """The shared submitter keeps site options in the scheduler argv."""

    def test_kit_train_submission_never_gains_kisski_options(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = StubSubmitTree(raw, SUBMIT.read_text(encoding="utf-8"))
            tree.add_campaign(
                SLUG,
                "export PARTITION=gpu_h100\nexport TIME=24:00:00\n",
            )
            result = tree.run(SLUG, "train")
            self.assertEqual(result.returncode, 0, result.stderr)
            args = result.stdout.splitlines()
            self.assertNotIn("--account=kisski-agxcave", args)
            self.assertIn("--gres=gpu:1", args)
            self.assertIn("--cpus-per-task=24", args)
            self.assertNotIn("-C", args)
            self.assertNotIn("inet", args)
            self.assertNotIn("--export", args)
            self.assertEqual(args[-3:], ["kit", SLUG, str(tree.root)])

    def test_kit_render_jobs_exclude_the_bad_egl_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = StubSubmitTree(raw, SUBMIT.read_text(encoding="utf-8"))
            tree.add_campaign(
                SLUG, "export PARTITION=gpu_h100_short\nexport TIME=00:30:00\n"
            )
            for kind, expected in (("train", True), ("eval", True), ("verify", False)):
                with self.subTest(kind=kind):
                    result = tree.run(SLUG, kind)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(
                        RENDER_EXCLUSION in result.stdout.splitlines(), expected
                    )


class ImageDefinitionsUnchangedTests(unittest.TestCase):
    """The two shared image files stay byte-identical to main (brief AQ).

    The KISSKI cu126 image lives beside them under containers/kisski/; the KIT
    image definition and the Apptainer recipe must not drift because of it. The
    same git-less-skip contract as the submit.sh battery: an archive tree has no
    main to compare against.
    """

    CASES = (
        ("containers/Containerfile", CONTAINERFILE),
        ("containers/Apptainer.def", APPTAINER_DEF),
    )

    def test_each_image_file_matches_main_byte_for_byte(self) -> None:
        for repo_path, local_path in self.CASES:
            with self.subTest(path=repo_path):
                try:
                    main_text = _git_show("main", repo_path)
                except AssertionError:
                    self.skipTest(
                        "no git repository in this tree; the byte-identity "
                        f"check needs main's {repo_path}"
                    )
                self.assertEqual(
                    main_text,
                    local_path.read_text(encoding="utf-8"),
                    f"{repo_path} differs from main; the KISSKI image may not touch it",
                )


class KisskiCu126ImageTests(unittest.TestCase):
    """The KISSKI image definition pins what the control plane approved.

    Pin chosen by the control plane 2026-09-25: torch 2.12.0+cu126 — the same
    torch version as the KIT image, cu126 build, because torch 2.12.0 has no
    cu128 wheel and KISSKI's driver provides CUDA 12.8.
    """

    def test_lock_pins_the_recorded_cu126_torch_wheel(self) -> None:
        lock = KISSKI_LOCK.read_text(encoding="utf-8")
        self.assertIn(PINNED_TORCH_WHEEL, lock)
        self.assertIn(f'hash = "sha256:{PINNED_TORCH_SHA256}"', lock)
        self.assertIn('name = "torch"\nversion = "2.12.0+cu126"', lock)
        # No other CUDA build may leak in.
        for forbidden in ("+cu128", "+cu129", "+cu130", "nvidia-cudnn-cu13"):
            self.assertNotIn(forbidden, lock)

    def test_manifest_keeps_the_kit_versions(self) -> None:
        manifest = KISSKI_MANIFEST.read_text(encoding="utf-8")
        for pin in (
            'requires-python = "==3.11.*"',
            "mjlab==1.2.0",
            "mujoco-warp==3.5.0",
            "mujoco==3.5.0",
            "warp-lang==1.12.0",
            "torch==2.12.0",
            "torchvision==0.27.0",
        ):
            with self.subTest(pin=pin):
                self.assertIn(pin, manifest)

    def test_containerfile_cu126_mirrors_the_kit_layout(self) -> None:
        source = KISSKI_CONTAINERFILE.read_text(encoding="utf-8")
        kit = CONTAINERFILE.read_text(encoding="utf-8")
        for fragment in (
            "FROM docker.io/nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04",
            "UV_PROJECT_ENVIRONMENT=/opt/venv",
            "uv python install 3.11",
            "uv sync --locked --no-dev",
            "WORKDIR /workspace/unitree_rl_mjlab",
            "PYTHONPATH=/workspace/unitree_rl_mjlab",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, source)
                self.assertIn(fragment, kit)


class KisskiSubmitTests(unittest.TestCase):
    """The SITE=kisski branch: same contract, KISSKI site values."""

    def _tree(self, raw: str) -> StubSubmitTree:
        return StubSubmitTree(raw, SUBMIT.read_text(encoding="utf-8"))

    def test_smoke_submits_plain_with_kisski_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._tree(raw)
            tree.add_kisski_smoke()
            result = tree.run(
                SLUG,
                "smoke",
                overrides={"SITE": "kisski", "PROJECT": str(tree.root / "project")},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            args = result.stdout.splitlines()
            self.assertIn("--job-name=smoke-" + SLUG, args)
            self.assertIn("--partition=kisski", args)
            self.assertIn("--time=00:20:00", args)
            self.assertIn("--account=kisski-agxcave", args)
            self.assertNotIn("--array=0-0", args)
            self.assertNotIn("--export", args)
            self.assertTrue(args[-1].endswith("kisski/smoke.sbatch"), args[-1])

    def test_inet_switch_adds_the_constraint(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._tree(raw)
            tree.add_kisski_smoke()
            result = tree.run(
                SLUG,
                "smoke",
                overrides={
                    "SITE": "kisski",
                    "PROJECT": str(tree.root / "project"),
                    "KISSKI_INET": "1",
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("-C", result.stdout.splitlines())
            self.assertIn("inet", result.stdout.splitlines())

    def test_smoke_extra_rides_through_word_split(self) -> None:
        # The override channel for MIG slices and QoS probes: plain sbatch
        # options, word-split, no --export anywhere.
        with tempfile.TemporaryDirectory() as raw:
            tree = self._tree(raw)
            tree.add_kisski_smoke()
            result = tree.run(
                SLUG,
                "smoke",
                overrides={
                    "SITE": "kisski",
                    "PROJECT": str(tree.root / "project"),
                    "KISSKI_SMOKE_EXTRA": "--gres=gpu:3g.40gb --qos=2h",
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            args = result.stdout.splitlines()
            self.assertIn("--gres=gpu:3g.40gb", args)
            self.assertIn("--qos=2h", args)
            self.assertNotIn("--export", args)

    def test_train_partition_and_time_still_come_from_the_campaign_env(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._tree(raw)
            tree.add_campaign(
                SLUG, "export PARTITION=kisski-h100\nexport TIME=12:00:00\n"
            )
            result = tree.run(
                SLUG,
                "train",
                overrides={"SITE": "kisski", "PROJECT": str(tree.root / "project")},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            args = result.stdout.splitlines()
            self.assertIn("--partition=kisski-h100", args)
            self.assertIn("--time=12:00:00", args)
            self.assertIn("--account=kisski-agxcave", args)
            self.assertIn("--array=0-0", args)
            self.assertNotIn("-C", args)
            # H-E44: the KIT node names do not exist on KISSKI.
            self.assertNotIn(RENDER_EXCLUSION, args)
            self.assertTrue(args[-7].endswith("kit/train.sbatch"), args[-7])
            # H-E198: KISSKI strips submit exports, so the job gets the pair as args.
            self.assertEqual(
                args[-6:],
                ["kisski", SLUG, str(tree.root), "--scaldp-site-snapshot", "kisski-h100", "12:00:00"],
            )

    def test_smoke_without_a_kisski_launcher_falls_back_to_usage(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._tree(raw)
            result = tree.run(
                SLUG,
                "smoke",
                overrides={"SITE": "kisski", "PROJECT": str(tree.root / "project")},
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("usage", result.stderr)

    def test_kisski_env_failure_fails_the_submit_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = self._tree(raw)
            tree.add_kisski_smoke()
            result = tree.run(SLUG, "smoke", overrides={"SITE": "kisski"})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("BASE", result.stderr)


class SmokeLauncherTests(unittest.TestCase):
    def test_smoke_routes_through_the_kit_launch_chain(self) -> None:
        source = SMOKE.read_text(encoding="utf-8")
        self.assertIn('source "$REPO/containers/kit-launch-common.sh"', source)
        self.assertIn("kit_launch_init", source)
        self.assertIn("kit_log_args train_trudi_mjlab.py", source)
        # The site does not propagate the submission environment (probe
        # envprobe-16234751): the body must source the site twin itself.
        self.assertIn('. "$REPO/containers/kisski-env.sh"', source)

    def test_smoke_sources_the_optional_overrides_file(self) -> None:
        source = SMOKE.read_text(encoding="utf-8")
        self.assertIn("containers/kisski/smoke.env", source)
        self.assertIn('if [ -r "$REPO/containers/kisski/smoke.env" ]', source)

    def test_cuda_compat_is_gated_and_scoped(self) -> None:
        # The forward-compat bind and LD_LIBRARY_PATH injection only exist
        # behind the opt-in variable, and KIT never reads the variable.
        source = SMOKE.read_text(encoding="utf-8")
        self.assertIn('if [ -n "${KISSKI_CUDA_COMPAT:-}" ]', source)
        self.assertIn('"$KISSKI_CUDA_COMPAT:/usr/local/cuda-13.0/compat"', source)
        self.assertIn(
            'APPTAINERENV_LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat', source
        )
        self.assertNotIn(
            "KISSKI_CUDA_COMPAT",
            (CONTAINERS / "kit-env.sh").read_text(encoding="utf-8"),
        )
        self.assertNotIn(
            "KISSKI_CUDA_COMPAT",
            SUBMIT.read_text(encoding="utf-8").split('if [ "$SITE" = kisski ]')[0],
        )

    def test_smoke_prints_the_site_evidence(self) -> None:
        source = SMOKE.read_text(encoding="utf-8")
        self.assertIn("nvidia-smi", source)
        self.assertIn("--nv", source)
        self.assertIn("torch.__version__", source)
        self.assertIn("cuda-available", source)

    def test_smoke_is_bounded_and_offline(self) -> None:
        source = SMOKE.read_text(encoding="utf-8")
        self.assertIn("--max-iterations", source)
        self.assertIn("--video-every-n-evaluations 0", source)
        self.assertNotIn("WANDB_MODE=online", source)

    def test_smoke_owns_no_partition_or_time_line(self) -> None:
        # submit.sh carries both as plain CLI options; an #SBATCH line would
        # fight it and reintroduce the campaign-values-in-the-launcher smell.
        for line in SMOKE.read_text(encoding="utf-8").splitlines():
            if line.startswith("#SBATCH"):
                self.assertNotIn("--partition", line)
                self.assertNotIn("--time=", line)

    def test_smoke_never_submits_or_exports(self) -> None:
        source = SMOKE.read_text(encoding="utf-8")
        self.assertNotIn("--export", source)
        for i, line in enumerate(source.splitlines(), start=1):
            self.assertFalse(
                line.lstrip().startswith("sbatch "),
                f"{SMOKE.name}:{i} submits a job itself",
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
