"""Behavioural CPU tests for the `external` site on the managed launch route."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-17-external-route-test"
TASK = "Unitree-Go2-Rough-G1Cmd-Depth"


class ExternalSiteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        self.scratch = self.root / "scratch"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.capture = self.root / "sbatch.json"
        self.ws_find_called = self.root / "ws-find-called"
        self._exe(self.bin / "ws_find", f"#!/bin/sh\ntouch {self.ws_find_called}\nexit 1\n")
        self._exe(
            self.bin / "sbatch",
            "#!/usr/bin/env python3\nimport json, os, sys\n"
            "json.dump(sys.argv[1:], open(os.environ['SBATCH_CAPTURE'], 'w'))\n",
        )
        for relative in (
            "containers/site-profile.sh",
            "containers/kit/submit.sh",
            "containers/kit/train.sbatch",
            "containers/kit-env.sh",
            "containers/kit-naming.sh",
        ):
            target = self.repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        # These fixtures must remain independent of an operator-edited site.env.
        defaults = {
            "SITE_PARTITION": "", "SITE_TIME_LIMIT": "", "SITE_SCRATCH": "",
            "SITE_GRES": "gpu:1", "SITE_CPUS": "24", "SITE_ACCOUNT": "",
            "SITE_EXCLUDE": "", "SITE_MEM": "", "SITE_SBATCH_EXTRA": "",
            "WANDB_MODE": "offline",
        }
        (self.repo / "site.env").write_text(
            "".join(f'{key}="{value}"\n' for key, value in defaults.items())
        )
        campaigns = self.repo / "containers/kit/campaigns"
        campaigns.mkdir(parents=True)
        (campaigns / f"{SLUG}.env").write_text(
            f"export CAMPAIGN={SLUG} TASK={TASK} ROBOT=go2\n"
            "export ENTRY_POINT=train_trudi_mjlab.py CONFIG=configs/trudi/x.yaml SEED=0\n"
            "export RUN_ALGO=trudi-base RUN_PURPOSE=smoke\n"
            'export PARTITION="${PARTITION:-gpu_h100}" TIME="${TIME:-00:30:00}" ARRAY=0-3\n',
            encoding="utf-8",
        )

    @staticmethod
    def _exe(path: Path, text: str) -> None:
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)

    def _site(self, **values: str) -> None:
        text = (self.repo / "site.env").read_text(encoding="utf-8")
        for key, value in values.items():
            lines = [
                f'{key}="{value}"' if line.startswith(f"{key}=") else line
                for line in text.splitlines()
            ]
            text = "\n".join(lines) + "\n"
        (self.repo / "site.env").write_text(text, encoding="utf-8")

    def _env(self, **extra: str) -> dict[str, str]:
        return {
            "PATH": f"{self.bin}:{Path(sys.executable).parent}:/usr/bin:/bin",
            "HOME": str(self.root / "home"),
            "LANG": "C",
            "SITE": "external",
            "REPO": str(self.repo),
            "SBATCH_CAPTURE": str(self.capture),
            **extra,
        }

    def _bash(self, script: str, **extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-c", script, "bash", str(self.repo / "containers/site-profile.sh")],
            env=self._env(**extra),
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_resources_come_from_site_env(self) -> None:
        self._site(SITE_PARTITION="h100", SITE_GRES="gpu:h100:1", SITE_CPUS="32",
                   SITE_ACCOUNT="proj-7", SITE_EXCLUDE="n1,n2")
        result = self._bash('. "$1"; scaldp_site_resources; '
                            'printf "%s|%s|%s|%s|%s\\n" "$SITE_GRES" "$SITE_CPUS" "$SITE_ACCOUNT" "$SITE_EXCLUDE" "$PARTITION"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "gpu:h100:1|32|proj-7|n1,n2|h100")

    def test_missing_site_file_is_refused(self) -> None:
        (self.repo / "site.env").unlink()
        result = self._bash('. "$1"; scaldp_site_resources')
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing site file", result.stderr)

    def test_init_uses_scratch_without_workspace_lookup_or_key_file(self) -> None:
        self._site(SITE_PARTITION="h100", SITE_SCRATCH=str(self.scratch))
        key_file = self.root / "home" / "wandb-api-key.key"
        key_file.parent.mkdir()
        key_file.write_text("never-read\n")
        result = self._bash('. "$1"; scaldp_site_init; '
                            'printf "%s|%s|%s|%s|%s|%s\\n" "$RUN_SITE" "$BASE" "$SIF" "$LOGS" "$WANDB_KEY_FILE" "${WANDB_API_KEY:-none}"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(),
            f"external|{self.scratch}|{self.scratch}/scaldp.sif|{self.scratch}/scaldp-logs|/dev/null|none",
        )
        self.assertFalse(self.ws_find_called.exists())
        cell = self._bash('. "$1"; scaldp_site_init; printf "%s\\n" "$CACHE"', SLURM_ARRAY_TASK_ID="7")
        self.assertEqual(cell.stdout.strip(), f"{self.scratch}/cache/cell-7")

    def test_submit_passes_site_scheduler_values(self) -> None:
        self._site(SITE_PARTITION="h100", SITE_SCRATCH=str(self.scratch), SITE_ACCOUNT="proj-7",
                   SITE_EXCLUDE="n9", SITE_MEM="120G", SITE_SBATCH_EXTRA="--qos=long -C h100")
        result = subprocess.run(
            ["bash", str(self.repo / "containers/kit/submit.sh"), SLUG, "train", "--test-only"],
            env=self._env(TIME="12:00:00"), capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(self.capture.read_text())
        for expected in ("--partition=h100", "--time=12:00:00", "--account=proj-7", "--exclude=n9",
                         "--mem=120G", "--qos=long", "-C", "--signal=B:TERM@300", "--array=0-3", "--gres=gpu:1", "--cpus-per-task=24"):
            self.assertIn(expected, argv)
        # H-E198: a site that may strip exports gets PARTITION/TIME as args.
        self.assertEqual(
            argv[-6:],
            ["external", SLUG, str(self.repo), "--scaldp-site-snapshot", "h100", "12:00:00"],
        )
        self.assertFalse(any(arg.startswith("--export") for arg in argv))

    def test_ws_find_campaign_is_refused_off_kit(self) -> None:
        self._site(SITE_PARTITION="h100", SITE_SCRATCH=str(self.scratch))
        campaign = self.repo / f"containers/kit/campaigns/{SLUG}.env"
        campaign.write_text(campaign.read_text() + 'export SIF="$(ws_find scaldp)/x.sif"\n')
        result = subprocess.run(
            ["bash", str(self.repo / "containers/kit/submit.sh"), SLUG, "train", "--test-only"],
            env=self._env(), capture_output=True, text=True, timeout=20,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refuses KIT-only ws_find campaign", result.stderr)
        self.assertFalse(self.capture.exists())


if __name__ == "__main__":
    unittest.main()
