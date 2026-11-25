"""The final, smoke and H1a Go2 campaign files and deploy.sh's dry run.

42 final cells = the 14 final recipes x seeds 0/1/2, each exactly once, on the
entry point and algorithm its recipe declares; the smoke has one cell per
student family; the H1a campaign has 72 cells and takes its selected weights
from the environment. NUM_ENVS has no default in any campaign: the two
ratified options (4096, 2048) come from the caller. deploy.sh --dry-run
prints every cell with its section 4.1 run name and submits nothing.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest

from scaldp.config import load_config_mapping

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "containers/kit/campaigns"
FINAL = CAMPAIGNS / "2026-10-17-go2-depth-final-mixed.env"
SMOKE = CAMPAIGNS / "2026-10-17-go2-depth-final-smoke.env"
H1A = CAMPAIGNS / "2026-10-18-go2-depth-h1a.env"
CELLS = ("zero_kd", "kd1", "kd2", "kd3", "am1", "am2", "am3")
H1A_TERRAINS = ("stairs", "slopes", "rough", "waves")
# Amendment 2026-10-18 ~21:50: fixed H1a cell order within each terrain.
H1A_SUFFIXES = ("trudi_zero", "trudi_kd_selected", "trudi_am_selected",
                "gaussian_zero", "gaussian_kd_selected", "gaussian_am_selected")
PROFILE = {"trudi": "canonical_reverse_base", "gaussian": "gaussian_reverse_base"}
TERRAIN_TASK = {"stairs": "Unitree-Go2-Stairs-G1Cmd-Depth"}

BASE_ENV = {"PATH": "/usr/bin:/bin", "NUM_ENVS": "2048"}
H1A_ENV = {
    **BASE_ENV,
    "H1A_TRUDI_KD_LAMBDA": "0.01",
    "H1A_TRUDI_AM_LAMBDA": "1.0",
    "H1A_GAUSSIAN_KD_LAMBDA": "0.005",
    "H1A_GAUSSIAN_AM_LAMBDA": "10.0",
}


def load(path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    environ = {**BASE_ENV, **(extra or {})}
    if path == H1A:
        environ = {**H1A_ENV, **(extra or {})}
    script = f'set -a; source "{path}"; set +a; env -0'
    out = subprocess.run(["bash", "-c", script], capture_output=True, check=True,
                         env=environ).stdout
    return dict(item.split("=", 1) for item in out.decode().split("\0") if "=" in item)


def cells(env: dict[str, str]) -> list[dict[str, str]]:
    last = int(env["ARRAY"].split("-")[1])
    fields = ("CONFIG", "SEED", "ENTRY_POINT", "RUN_ALGO", "PROFILE", "TASK")
    return [{f: env.get(f"CELL_{i}_{f}", env.get(f, "")) for f in fields} for i in range(last + 1)]


def deploy(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    environ = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp"), "LANG": "C"}
    if env:
        environ.update(env)
    # Operator site.env may already name a real short partition and output tree.
    # Plan fixtures own their resources; explicit caller fixtures still take priority.
    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp) / "site.env"
        site.write_text(
            'SITE_PARTITION="fixture"\nSITE_TIME_LIMIT="48:00:00"\n'
            'SITE_GPU_MEM_GIB="94"\nSITE_GPU_CLASS="h100"\n'
            f'SITE_SCRATCH="{tmp}/scratch"\nWANDB_MODE="offline"\n'
        )
        environ.setdefault("SCALDP_SITE_FILE", str(site))
        return subprocess.run(["bash", str(ROOT / "deploy.sh"), *args],
                              capture_output=True, text=True, timeout=120, env=environ)


class CampaignTests(unittest.TestCase):
    def check_cell(self, cell: dict[str, str]) -> None:
        config = load_config_mapping(ROOT / cell["CONFIG"])
        am = "action_matching" in config
        self.assertEqual(cell["RUN_ALGO"], config["run_algorithm"])
        self.assertEqual(cell["ENTRY_POINT"], "train_trudi_action_matching.py" if am else "train_trudi_mjlab.py")
        self.assertEqual(cell["PROFILE"], "" if am else config["algorithm_profile"])
        self.assertEqual(cell["TASK"] or config["task_id"], config["task_id"])
        self.assertIs(config["managed_checkpoint_grid"]["enabled"], True)

    def test_final_campaign_is_every_recipe_and_seed_once(self) -> None:
        env = load(FINAL)
        found = cells(env)
        self.assertEqual(len(found), 42)
        expected = {(f"configs/trudi/final_go2_depth_mixed_{a}_{c}.yaml", str(s))
                    for a in PROFILE for c in CELLS for s in (0, 1, 2)}
        self.assertEqual({(c["CONFIG"], c["SEED"]) for c in found}, expected)
        for cell in found:
            with self.subTest(cell=cell["CONFIG"], seed=cell["SEED"]):
                self.check_cell(cell)
                config = load_config_mapping(ROOT / cell["CONFIG"])
                self.assertEqual(config["training"]["total_transitions"], 150_000_000)
                self.assertIs(config["managed_checkpoint_grid"]["final_suite"], True)
        # The env count is the caller's choice between the two options, and a
        # sub-range of the array can split the campaign across sites.
        self.assertEqual(env["NUM_ENVS"], "2048")
        self.assertEqual(env["ARRAY"], "0-41")
        self.assertEqual(load(FINAL, {"ARRAY": "0-20"})["ARRAY"], "0-20")
        self.assertEqual(env["GRID_AFTER_TRAINING"], "1")
        self.assertEqual(env["RUN_PURPOSE"], "none")
        # The recipes disable video in YAML; only an explicit flag turns it on.
        self.assertIn("--training-video --training-video-interval 50000000 --training-video-length 200", env["ARGS"])
        self.assertNotIn("WANDB_MODE", env)  # site.env owns the W&B mode
        self.assertNotIn("ws_find", FINAL.read_text())

    def test_campaigns_refuse_to_launch_without_an_env_count(self) -> None:
        for path in (FINAL, SMOKE, H1A):
            with self.subTest(campaign=path.name):
                result = subprocess.run(
                    ["bash", "-c", f'set -a; source "{path}"; set +a; echo ok'],
                    capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"},
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("4096 or 2048", result.stderr)

    def test_smoke_covers_each_student_family_once(self) -> None:
        env = load(SMOKE)
        found = cells(env)
        self.assertEqual(
            sorted(Path(c["CONFIG"]).stem for c in found),
            sorted(f"smoke_go2_depth_mixed_{a}_{s}" for a in PROFILE for s in ("kd", "am")),
        )
        for cell in found:
            self.check_cell(cell)
        self.assertEqual(env["TIME"], "00:30:00")
        self.assertEqual(env["RUN_PURPOSE"], "smoke")
        self.assertEqual(env["NUM_ENVS"], "2048")
        # The tiny budget scales with the env count so the checkpoint grid
        # interval still covers one rollout: three updates, three grid points.
        self.assertIn("--total-transitions $((NUM_ENVS*24))", SMOKE.read_text())
        self.assertIn("--checkpoint-interval-transitions $((NUM_ENVS*8))", SMOKE.read_text())
        self.assertIn("--target-minibatch-size 4096", env["ARGS"])
        from scaldp.config import apply_target_minibatch_size
        for count, expected in ((2048, 4), (4096, 8)):
            for cell in found:
                config = load_config_mapping(ROOT / cell["CONFIG"])
                self.assertEqual(
                    apply_target_minibatch_size(config, count, cli_target=4096), expected
                )

    def test_h1a_campaign_is_every_recipe_and_seed_once(self) -> None:
        env = load(H1A)
        found = cells(env)
        self.assertEqual(len(found), 72)
        expected = {(f"configs/trudi/h1a_go2_depth_{t}_{s}.yaml", str(seed))
                    for t in H1A_TERRAINS for s in H1A_SUFFIXES for seed in (0, 1, 2)}
        self.assertEqual({(c["CONFIG"], c["SEED"]) for c in found}, expected)
        for cell in found:
            with self.subTest(cell=cell["CONFIG"], seed=cell["SEED"]):
                self.check_cell(cell)
                config = load_config_mapping(ROOT / cell["CONFIG"])
                self.assertEqual(config["training"]["total_transitions"], 150_000_000)
                terrain = re.search(r"h1a_go2_depth_(\w+?)_", cell["CONFIG"]).group(1)
                self.assertEqual(cell["TASK"] or config["task_id"],
                                 TERRAIN_TASK.get(terrain, config["task_id"]))
        self.assertEqual(env["NUM_ENVS"], "2048")
        self.assertEqual(env["ARRAY"], "0-71")
        self.assertEqual(env["RUN_PURPOSE"], "none")
        self.assertEqual(env["H1A_TRUDI_KD_LAMBDA"], "0.01")
        self.assertEqual(env["H1A_TRUDI_AM_LAMBDA"], "1.0")
        self.assertEqual(env["H1A_GAUSSIAN_KD_LAMBDA"], "0.005")
        self.assertEqual(env["H1A_GAUSSIAN_AM_LAMBDA"], "10.0")
        self.assertEqual(env["SCALDP_H1A_TRUDI_KD_LAMBDA"], "0.01")
        self.assertEqual(env["SCALDP_H1A_GAUSSIAN_AM_LAMBDA"], "10.0")
        self.assertNotIn("ws_find", H1A.read_text())

    def test_h1a_cell_order_matches_the_plan_doc(self) -> None:
        env = load(H1A)
        found = cells(env)
        expected = [
            (f"configs/trudi/h1a_go2_depth_{terrain}_{suffix}.yaml", str(seed))
            for terrain in H1A_TERRAINS
            for suffix in H1A_SUFFIXES
            for seed in (0, 1, 2)
        ]
        self.assertEqual([(c["CONFIG"], c["SEED"]) for c in found], expected)

    def test_h1a_campaign_refuses_unset_or_off_selection_weights(self) -> None:
        for extra, message in (
            ({}, "H1A_TRUDI_KD_LAMBDA"),
            ({"H1A_TRUDI_KD_LAMBDA": "0.01",
              "H1A_TRUDI_AM_LAMBDA": "1.0",
              "H1A_GAUSSIAN_KD_LAMBDA": "0.005"}, "H1A_GAUSSIAN_AM_LAMBDA"),
            ({"H1A_TRUDI_KD_LAMBDA": "0.01",
              "H1A_TRUDI_AM_LAMBDA": "1.0",
              "H1A_GAUSSIAN_KD_LAMBDA": "0.005",
              "H1A_GAUSSIAN_AM_LAMBDA": "2"}, "must be 0.1, 1.0 or 10.0"),
        ):
            with self.subTest(extra=extra):
                result = subprocess.run(
                    ["bash", "-c", f'set -a; source "{H1A}"; set +a; echo ok'],
                    capture_output=True, text=True,
                    env={**BASE_ENV, "PATH": "/usr/bin:/bin", **extra},
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_dry_run_prints_all_42_names_without_submitting(self) -> None:
        result = deploy("--dry-run", "--envs", "4096")
        self.assertEqual(result.returncode, 0, result.stderr)
        names = re.findall(r"(go2-depth\.g1cmd\.\S+)", result.stdout)
        self.assertEqual(len(names), 42)
        self.assertEqual(len(set(names)), 42)
        for name in names:
            self.assertRegex(name, r"^go2-depth\.g1cmd\.trudi-(base|action-matching)-mixed-uniformnoise-s[012]-job<jobid>-\d+$")
        self.assertIn("--array=0-41", result.stdout)
        self.assertIn("train.sbatch external 2026-10-17-go2-depth-final-mixed", result.stdout)

    def test_h1a_dry_run_prints_all_72_names(self) -> None:
        result = deploy("h1a", "--dry-run", "--envs", "2048",
                        "--trudi-kd-lambda", "0.01", "--trudi-am-lambda", "1.0",
                        "--gaussian-kd-lambda", "0.005", "--gaussian-am-lambda", "10.0")
        self.assertEqual(result.returncode, 0, result.stderr)
        names = re.findall(r"(go2-depth\.g1cmd\.\S+)", result.stdout)
        self.assertEqual(len(names), 72)
        self.assertEqual(len(set(names)), 72)
        self.assertIn("--array=0-71", result.stdout)
        self.assertIn("train.sbatch external 2026-10-18-go2-depth-h1a", result.stdout)

    def test_dry_run_names_match_the_selected_array(self) -> None:
        for array, selected in (("21-41", list(range(21, 42))),
                                ("3,7-11:2%2", [3, 7, 9, 11]),
                                ("8", [8])):
            with self.subTest(array=array):
                result = deploy("--dry-run", "--envs", "2048", env={"ARRAY": array})
                self.assertEqual(result.returncode, 0, result.stderr)
                cells = re.findall(r"^  cell\s+(\d+)\s", result.stdout, re.MULTILINE)
                self.assertEqual(list(map(int, cells)), selected)
                submission = next(line.split("sbatch ", 1)[1]
                                  for line in result.stdout.splitlines() if "sbatch " in line)
                self.assertIn(f"--array={array}", shlex.split(submission))

    def test_envs_is_required_and_admits_exactly_the_two_options(self) -> None:
        for args, message in (
            ((), "--envs 4096|2048 is required"),
            (("--envs", "3072"), "--envs 4096|2048 is required"),
            (("--dry-run", "--envs", "4096", "--smoke"), None),
        ):
            with self.subTest(args=args):
                result = deploy(*args)
                if message is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(message, result.stderr)

    def test_h1a_still_needs_all_four_weights(self) -> None:
        partial = ("--trudi-kd-lambda", "0.005", "--trudi-am-lambda", "0.1",
                   "--gaussian-kd-lambda", "0.02")
        for args in ((), ("--trudi-kd-lambda", "0.005"), partial):
            with self.subTest(args=args):
                result = deploy("h1a", "--envs", "2048", *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("needs all four selected weights", result.stderr)

    def test_gpu_memory_floors_refuse_undersized_sites_before_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site.env"
            for envs, gpu_class, floor in ((4096, "h100", 90), (2048, "a100", 60)):
                for memory, refused in ((floor - 0.01, True), (floor, False)):
                    with self.subTest(envs=envs, memory=memory):
                        site.write_text(
                            f'SITE_GPU_MEM_GIB="{memory}"\nSITE_GPU_CLASS="{gpu_class}"\n'
                            'SITE_PARTITION="test"\nSITE_TIME_LIMIT="48:00:00"\n'
                            f'SITE_SCRATCH="{tmp}"\nWANDB_MODE="offline"\n',
                            encoding="utf-8",
                        )
                        environment = {"SCALDP_SITE_FILE": str(site)}
                        dry = deploy("--dry-run", "--envs", str(envs), env=environment)
                        self.assertEqual(dry.returncode, 0, dry.stderr)
                        message = f"below the measured {floor} GiB for {envs} environments"
                        self.assertEqual(message in dry.stderr, refused)
                        if refused:
                            actual = deploy("--envs", str(envs), env=environment)
                            self.assertEqual(actual.returncode, 2, actual.stderr)
                            self.assertIn(message, actual.stderr)
                            self.assertIn("nothing submitted", actual.stderr)

    def test_resume_legs_preserve_the_required_grid_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for relative in (
                "deploy.sh", "containers/site-profile.sh", "containers/kit-naming.sh",
                "containers/kit/submit.sh", "containers/kit/train.sbatch",
                "containers/external/leg-plan.env",
                "containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env",
                "configs/go2_teachers/artifacts.json",
                "configs/go2_teachers/fwdscan/artifacts.json",
            ):
                target = repo / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / relative, target)
            (repo / "src").symlink_to(ROOT / "src", target_is_directory=True)
            plan = repo / "containers/external/leg-plan.env"
            plan.write_text(re.sub(r'^GRID_HOURS_FINAL_A100=.*$',
                                   'GRID_HOURS_FINAL_A100="16"', plan.read_text(),
                                   flags=re.MULTILINE), encoding="utf-8")
            site = repo / "site.env"
            site.write_text(
                'SITE_GPU_MEM_GIB="80"\nSITE_GPU_CLASS="a100"\n'
                'SITE_PARTITION="test"\nSITE_TIME_LIMIT="24:00:00"\n'
                f'SITE_SCRATCH="{tmp}"\nWANDB_MODE="offline"\n', encoding="utf-8",
            )
            result = subprocess.run(
                ["bash", str(repo / "deploy.sh"), "--dry-run", "--envs", "2048"],
                env={"PATH": os.environ["PATH"], "SCALDP_SITE_FILE": str(site)},
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            match = re.search(r"(\d+) leg\(s\) of (\d+):(\d+):(\d+).*grid needs (\d+)s", result.stdout)
            self.assertIsNotNone(match, result.stdout)
            legs, hours, minutes, seconds, grid = map(int, match.groups())
            leg_seconds = hours * 3600 + minutes * 60 + seconds
            self.assertEqual(legs, 3)
            self.assertGreaterEqual(leg_seconds, grid + 600)
            self.assertLessEqual(leg_seconds, 24 * 3600)


if __name__ == "__main__":
    unittest.main()
