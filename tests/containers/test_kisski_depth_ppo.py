import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SBATCH = ROOT / "containers/kisski/go2-depth-ppo.sbatch"


class KisskiDepthPpoTests(unittest.TestCase):
    def test_job_body_sets_site_without_submission_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            (repo / "containers/kit/campaigns").mkdir(parents=True)
            (repo / "containers/site-profile.sh").write_bytes(
                (ROOT / "containers/site-profile.sh").read_bytes()
            )
            (repo / "containers/kit/campaigns/2026-10-16-go2-depth-stairs-smoke.env").write_bytes(
                (ROOT / "containers/kit/campaigns/2026-10-16-go2-depth-stairs-smoke.env").read_bytes()
            )
            capture = repo / "capture.json"
            (repo / "containers/kit/train.sbatch").write_text(
                'source "$REPO/containers/site-profile.sh"\n'
                'scaldp_job_load "$@"\n'
                "python - \"$@\" <<'PY'\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "Path('capture.json').write_text(json.dumps({"
                "'args': sys.argv[1:], 'env': {key: os.environ.get(key) for key in "
                "('SITE', 'REPO', 'WANDB_MODE', 'RUN_PURPOSE', 'LOGS', 'TASK', "
                "'CONFIG', 'ENTRY_POINT', 'SEED', 'NUM_ENVS', 'ROLLOUT_STEPS', "
                "'TARGET_UPDATES', 'DEPTH_STAIRS_PROVENANCE', 'ROBOT', 'CAMPAIGN')}}))\nPY\n"
            )
            # Model KISSKI's stripped submit environment. Only PATH survives here.
            env = {"PATH": os.environ["PATH"]}
            self.assertNotIn("SITE", env)
            for target, purpose in (("2", "smoke"), ("5087", "")):
                result = subprocess.run(
                    ["bash", str(SBATCH), target],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                observed = json.loads(capture.read_text())
                self.assertEqual(
                    observed["args"],
                    ["kisski", "2026-10-16-go2-depth-stairs-smoke", str(repo), target],
                )
                self.assertEqual(
                    observed["env"],
                    {
                        "SITE": "kisski",
                        "REPO": str(repo),
                        "WANDB_MODE": "offline",
                        "RUN_PURPOSE": "none" if not purpose else purpose,
                        "LOGS": str(repo / "logs/kisski-depth"),
                        "TASK": "Unitree-Go2-Stairs-G1Cmd-Depth",
                        "CONFIG": "configs/trudi/managed_go2_depth_ppo_intent.yaml",
                        "ENTRY_POINT": "train.py",
                        "SEED": "0",
                        "NUM_ENVS": "4096",
                        "ROLLOUT_STEPS": "24",
                        "TARGET_UPDATES": target,
                        "DEPTH_STAIRS_PROVENANCE": "1",
                        "ROBOT": "go2",
                        "CAMPAIGN": "2026-10-16-go2-depth-stairs-smoke",
                    },
                )
            for args in ([], ["0"], ["5088"], ["02"], ["2", "extra"]):
                capture.unlink(missing_ok=True)
                result = subprocess.run(
                    ["bash", str(SBATCH), *args],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertFalse(capture.exists())

    def test_resources_and_no_requeue_are_explicit(self):
        text = SBATCH.read_text()
        for option in (
            "--partition=kisski-h100",
            "--account=kisski-agxcave",
            "--gres=gpu:H100:1",
            "--time=06:00:00",
            "--no-requeue",
        ):
            self.assertIn("#SBATCH " + option, text)
        self.assertNotIn("#SBATCH --gres=gpu:1", text)
        self.assertNotIn("#SBATCH --export", text)


if __name__ == "__main__":
    unittest.main()
