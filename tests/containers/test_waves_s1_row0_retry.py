"""A queued retry must replay a retained campaign after the submit shell exits."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-27-go2-fwdscan-waves-s1-sensitivity"


class RowZeroRetryTests(unittest.TestCase):
    def test_job_replays_original_campaign_after_wrapper_exits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "containers/kit/campaigns").mkdir(parents=True)
            shutil.copy(ROOT / "containers/site-profile.sh", root / "containers")
            (root / f"containers/kit/campaigns/{SLUG}.env").write_text(
                f"CAMPAIGN={SLUG}\nRUN_SITE=kit\nPARTITION=gpu_h100_short\n"
                "TIME=00:30:00\nENTRY_POINT=eval_policy.py\nARRAY=0-3\n"
                "CELL_0_TASK=Unitree-Go2-Rough-G1Cmd-FwdScan\n"
            )
            binary = root / "bin"
            binary.mkdir()
            fake = binary / "sbatch"
            fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE"\n')
            fake.chmod(0o755)
            capture = root / "submitted"
            env = {**os.environ, "PATH": f"{binary}:{os.environ['PATH']}", "CAPTURE": str(capture), "LOGS": str(root / "output")}
            subprocess.run(["bash", str(ROOT / "containers/kit/retry-waves-s1-row0.sh"), str(root)], env=env, check=True, capture_output=True)
            args = capture.read_text().splitlines()
            self.assertIn("--array=0", args)
            self.assertIn("--partition=gpu_h100_short", args)
            self.assertIn("--time=00:30:00", args)
            self.assertEqual(args[-3:], ["kit", SLUG, str(root)])
            self.assertEqual(list((root / "containers/kit/campaigns").iterdir()), [root / f"containers/kit/campaigns/{SLUG}.env"])
            # This is the real job-time lookup, in a fresh shell after submit.
            subprocess.run(["bash", "-c", 'source "$1/containers/site-profile.sh"; scaldp_job_load "$2" "$3" "$1"', "replay", str(root), args[-3], args[-2]], check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
