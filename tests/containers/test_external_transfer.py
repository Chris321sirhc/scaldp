"""transfer.sh / pack.py pack exactly the campaign evidence, hashed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-17-go2-depth-final-smoke"
RUN = "go2-depth.g1cmd.smoke.trudi-base-mixed-uniformnoise-s0-job7-0"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ExternalTransferTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.repo = base / "repo"
        for relative in ("transfer.sh", "containers/site-profile.sh", "containers/external/pack.py"):
            target = self.repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        site = {
            "SITE_SCRATCH": str(base / "scratch"),
            "SIF": "${SITE_SCRATCH}/scaldp.sif",
            "LOGS": "${SITE_SCRATCH}/scaldp-logs",
            "CACHE": "${SITE_SCRATCH}/cache",
            "SITE_RUNTIME_SETUP": "", "SITE_TMPDIR": "", "WANDB_MODE": "offline",
            "TRANSFER_KIT_USER": "test-user",
            "TRANSFER_KIT_HOST": "transfer.example.com",
        }
        (self.repo / "site.env").write_text(
            "".join(f'{key}="{value}"\n' for key, value in site.items()), encoding="utf-8"
        )
        self.logs = base / "scratch/scaldp-logs"
        run = self.logs / SLUG / RUN
        (run / "videos/train").mkdir(parents=True)
        (self.logs / SLUG / "runs.tsv").write_text(f"cell\tseed\trun name\tfirst job\n0\t0\t{RUN}\t7\n")
        (run / "run_complete.json").write_text(json.dumps({"wandb_run_id": "abc123"}))
        for name in ("run_identity.json", "legs.jsonl", "resolved_config.yaml", "metrics.jsonl"):
            (run / name).write_text(name)
        (run / "videos/train/step_128.mp4").write_bytes(b"mp4")
        for step in (128, 256, 384):
            (run / f"model_{step}.pt").write_bytes(f"ckpt{step}".encode())
        (run / "model_final.pt").write_bytes(b"not scored")
        cell = run / "managed-grid/384/out/cell-a"
        cell.mkdir(parents=True)
        (cell / "summary.json").write_text("{}")
        (run / "managed-grid/grid.json").write_text(json.dumps({
            "state": "complete",
            "checkpoints": [{"transitions": s, "checkpoint_sha256": sha(run / f"model_{s}.pt"), "cells": []}
                            for s in (128, 256, 384)],
        }, indent=2))
        offline = self.logs / "wandb/offline-run-20261017_120000-abc123/files"
        offline.mkdir(parents=True)
        (offline / "output.log").write_text("x")
        (self.logs / "wandb/offline-run-20261017_120000-other99").mkdir()
        (self.logs / "wandb/offline-run-20261017_120000-other99/x").write_text("other run")
        (self.logs / "receipts").mkdir()
        (self.logs / "receipts/runtime-evidence.json").write_text("{}")
        (self.repo / "slurm-logs").mkdir()
        (self.repo / f"slurm-logs/train-{SLUG}-7_0.out").write_text("slurm")
        self.run = run

    def _transfer(self, *args: str, campaign: str = "--smoke") -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", str(self.repo / "transfer.sh"), campaign, *args],
                              capture_output=True, text=True, timeout=60,
                              env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "HOME": str(self.repo.parent / "home"), "LANG": "C"})

    def test_print_mode_lists_size_and_commands_without_network(self) -> None:
        result = self._transfer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GB to send", result.stdout)
        self.assertIn("test-user@transfer.example.com", result.stdout)
        self.assertIn(f"supervisor-runs/{SLUG}-", result.stdout)
        self.assertIn("sha256sum -c --quiet", result.stdout)

    def test_h1a_flag_selects_the_h1a_campaign(self) -> None:
        h1a = "2026-10-18-go2-depth-h1a"
        shutil.copytree(self.logs / SLUG, self.logs / h1a)
        result = self._transfer(campaign="--h1a")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"supervisor-runs/{h1a}-", result.stdout)
        self.assertNotIn("final-smoke", result.stdout)
        self.assertNotIn("final-mixed", result.stdout)
        (manifest,) = (self.logs / h1a).glob("MANIFEST-*.sha256")
        self.assertIn(f"{h1a}/{RUN}/model_128.pt", manifest.read_text())

    def test_default_campaign_is_the_final_mixed(self) -> None:
        result = self._transfer(campaign="--print")
        self.assertNotEqual(result.returncode, 0)  # unknown flag still refused
        mixed = "2026-10-17-go2-depth-final-mixed"
        shutil.copytree(self.logs / SLUG, self.logs / mixed)
        result = subprocess.run(["bash", str(self.repo / "transfer.sh")], capture_output=True, text=True, timeout=60,
                                env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "HOME": str(self.repo.parent / "home"), "LANG": "C"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"supervisor-runs/{mixed}-", result.stdout)

    def test_bundle_holds_scored_evidence_only_and_verifies(self) -> None:
        result = self._transfer("--bundle")
        self.assertEqual(result.returncode, 0, result.stderr)
        (bundle,) = (self.logs / "transfer").glob("*.tar")
        check = subprocess.run(["sha256sum", "-c", bundle.name + ".sha256"], cwd=bundle.parent, capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        out = bundle.parent / "x"
        with tarfile.open(bundle) as tar:
            names = set(tar.getnames())
            tar.extractall(out)
        prefix = f"{SLUG}/{RUN}/"
        for expected in ("model_128.pt", "model_384.pt", "managed-grid/grid.json",
                         "managed-grid/384/out/cell-a/summary.json", "videos/train/step_128.mp4",
                         "run_complete.json", "legs.jsonl"):
            self.assertIn(prefix + expected, names)
        self.assertNotIn(prefix + "model_final.pt", names)
        self.assertIn("wandb/offline-run-20261017_120000-abc123/files/output.log", names)
        self.assertFalse(any("other99" in n for n in names))
        self.assertIn(f"{SLUG}/slurm-logs/train-{SLUG}-7_0.out", names)
        self.assertIn("receipts/runtime-evidence.json", names)
        (manifest,) = [n for n in names if "/MANIFEST-" in n]
        verify = subprocess.run(["sha256sum", "-c", manifest], cwd=out, capture_output=True, text=True)
        self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)

    def test_unfinished_or_altered_campaign_is_refused(self) -> None:
        (self.run / "model_256.pt").write_bytes(b"retrained bytes")
        result = self._transfer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not the scored bytes", result.stderr)
        self.assertEqual(self._transfer("--allow-incomplete").returncode, 0)


if __name__ == "__main__":
    unittest.main()
