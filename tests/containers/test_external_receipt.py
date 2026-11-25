"""containers/external/receipt.py writes evidence the scorer's verifier accepts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from scaldp.eval.cli import verify_runtime
from scaldp.eval.interfaces import RuntimePins

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "containers/external/receipt.py"


class ExternalReceiptTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.repo = base / "repo"
        for name, text in {
            ".scaldp-commit": "a" * 40 + "\n",
            ".scaldp-mjlab-commit": "b" * 40 + "\n",
            "containers/Apptainer.def": "Bootstrap: docker\nFrom: nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04\n",
            "containers/pyproject.toml": "[project]\n",
            "containers/uv.lock": "version = 1\n",
            "scripts/eval_policy.py": "# double\n",
            "eval/configs/native-facts-v1.json": "{}\n",
            "src/scaldp/eval/cli.py": "# double\n",
            "unitree_rl_mjlab/src/x.py": "# double\n",
            "slurm-logs/job.out": "written during the run\n",
            "slurm-123.out": "sbatch --wrap output next to the checkout\n",
            "logs/deprecated/MANIFEST.md": "tracked historical log metadata\n",
            "logs/scratch/proof.json": "{}\n",
            ".scaldp-receipts/runtime-evidence.json": "old generated receipt\n",
        }.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (self.repo / "unitree_rl_mjlab/src/lib.so").symlink_to("x.py")
        self.sif = base / "scratch" / "scaldp.sif"
        self.sif.parent.mkdir()
        self.sif.write_bytes(b"SIF double")
        self.out = base / "scratch/logs/receipts"

    def _tool(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True, timeout=30)

    def _write(self) -> dict:
        common = ("--repo", str(self.repo), "--sif", str(self.sif), "--out", str(self.out))
        image = self._tool("image", *common, "--builder", "apptainer version double")
        self.assertEqual(image.returncode, 0, image.stderr)
        runtime = self._tool("runtime", *common)
        self.assertEqual(runtime.returncode, 0, runtime.stderr)
        return json.loads((self.out / "runtime-evidence.json").read_text())

    def _verify(self, evidence: dict) -> dict:
        # The receipt names the tree by its container path; point it at the fixture.
        evidence["tree"]["path"] = str(self.repo / ".scaldp-tree.sha256")
        (self.out / "runtime-evidence.json").write_text(json.dumps(evidence))
        digest = (self.out / "image-digest").read_text().strip()
        pins = RuntimePins("a" * 40, "b" * 40, digest)
        with patch.dict(os.environ, APPTAINER_CONTAINER=str(self.sif)):
            return verify_runtime(pins, self.out / "runtime-evidence.json", root=self.repo)

    def test_written_receipt_is_accepted(self) -> None:
        evidence = self._write()
        self.assertEqual(evidence["tree"]["path"], "/workspace/.scaldp-tree.sha256")
        build = json.loads((self.out / "sif-build.json").read_text())
        self.assertEqual(build["bootstrap"], "docker://nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04")
        inventory = (self.repo / ".scaldp-tree.sha256").read_text()
        self.assertNotIn("slurm-logs/", inventory)
        self.assertNotIn("slurm-123.out", inventory)
        self.assertFalse(any(line.split("  ", 1)[1].startswith("logs/")
                             for line in inventory.splitlines()))
        self.assertNotIn(".scaldp-receipts/", inventory)
        self.assertIn("containers/Apptainer.def", inventory)
        result = self._verify(evidence)
        self.assertTrue(result["verified"])
        self.assertIn("definition build", result["image_origin"])

    def test_staged_inventory_excludes_logs_and_receipt_binds_it(self) -> None:
        staged = self._tool("inventory", "--repo", str(self.repo))
        self.assertEqual(staged.returncode, 0, staged.stderr)
        inventory = self.repo / ".scaldp-tree.sha256"
        before = inventory.read_bytes()
        self.assertFalse(any(line.split("  ", 1)[1].startswith("logs/")
                             for line in before.decode().splitlines()))
        evidence = self._write()
        self.assertEqual(inventory.read_bytes(), before)
        self.assertEqual(evidence["tree"]["sha256"], hashlib.sha256(before).hexdigest())
        # Simulate the job's isolated LOGS bind hiding every historical log file.
        shutil.rmtree(self.repo / "logs")
        self.assertTrue(self._verify(evidence)["verified"])

    def test_runtime_refuses_rebuilt_image_or_edited_definition(self) -> None:
        self._write()
        self.sif.write_bytes(b"another SIF")
        refused = self._tool("runtime", "--repo", str(self.repo), "--sif", str(self.sif), "--out", str(self.out))
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("changed since build.sh", refused.stderr)

        self.sif.write_bytes(b"SIF double")
        (self.repo / "containers/uv.lock").write_text("version = 2\n")
        refused = self._tool("runtime", "--repo", str(self.repo), "--sif", str(self.sif), "--out", str(self.out))
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("changed since the image was built", refused.stderr)

    def test_runtime_refuses_missing_stamp(self) -> None:
        (self.repo / ".scaldp-commit").unlink()
        common = ("--repo", str(self.repo), "--sif", str(self.sif), "--out", str(self.out))
        self.assertEqual(self._tool("image", *common, "--builder", "x").returncode, 0)
        refused = self._tool("runtime", *common)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn(".scaldp-commit", refused.stderr)

    def test_source_edit_after_receipt_fails_the_scorer(self) -> None:
        evidence = self._write()
        (self.repo / "src/scaldp/eval/cli.py").write_text("# edited after deploy\n")
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            self._verify(evidence)


if __name__ == "__main__":
    unittest.main()
