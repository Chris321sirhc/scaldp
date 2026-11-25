"""Offline deployment receipts are explicit DOUBLES, not image/simulation proof."""

import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scaldp.eval.cli import verify_runtime, digest
from scaldp.eval.interfaces import RuntimePins
from scaldp.eval.spec import DeclarationError

DeclarationErrorOrValue = (DeclarationError, ValueError)


class RuntimeReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pins = RuntimePins("a" * 40, "b" * 40, "sha256:" + "c" * 64)
        for directory in (
            "eval/configs",
            "scripts",
            "src/trudi",
            "src/scaldp/eval",
            "unitree_rl_mjlab/src",
        ):
            (self.root / directory).mkdir(parents=True)
        for name, value in (
            (".scaldp-commit", self.pins.parent_commit),
            (".scaldp-mjlab-commit", self.pins.env_commit),
            ("scripts/eval_policy.py", "# DOUBLE"),
            ("eval/configs/native-facts-v1.json", "{}"),
            ("src/scaldp/eval/cli.py", "# DOUBLE"),
        ):
            (self.root / name).write_text(value)
        self.inventory = self.root / ".scaldp-tree.sha256"
        self.reinventory()
        self.sif = self.root / "image.sif"
        self.sif.write_bytes(b"SIF DOUBLE; no real image")
        self.inspection = self.root / "inspect.json"
        self.inspection.write_text(
            json.dumps({"Digest": self.pins.image_digest, "Id": "d" * 64})
        )
        self.conversion = self.root / "conversion.json"
        self.conversion.write_text(
            json.dumps(
                {
                    "schema": "eval-sif-conversion/v1",
                    "method": "docker-archive",
                    "oci_digest": self.pins.image_digest,
                    "archive_sha256": "e" * 64,
                    "sif_sha256": digest(self.sif),
                }
            )
        )
        self.host = self.root / "host.json"
        self.host.write_text(
            json.dumps(
                {
                    "schema": "eval-host-image-verification/v1",
                    "sif_path": str(self.sif),
                    "sif_sha256": digest(self.sif),
                    "checked_at": "2026-10-08T12:00:00Z",
                }
            )
        )
        self.receipt = self.root / "receipt.json"
        self.data = {
            "schema": "eval-runtime-evidence/v1",
            "kind": "apptainer",
            "tree": self.ref(self.inventory),
            "image": {
                "oci_inspection": self.ref(self.inspection),
                "conversion": self.ref(self.conversion),
                "sif_path": str(self.sif),
                "sif_sha256": digest(self.sif),
            },
            "host_verification": self.ref(self.host),
        }
        self.save()

    def tearDown(self):
        self.temp.cleanup()

    def ref(self, p):
        return {"path": str(p), "sha256": digest(p)}

    def reinventory(self):
        paths = sorted(
            p for p in self.root.rglob("*") if p.is_file() and p != self.inventory
        )
        self.inventory.write_text(
            "".join(f"{digest(p)}  ./{p.relative_to(self.root)}\n" for p in paths)
        )

    def save(self):
        self.receipt.write_text(json.dumps(self.data))

    def verify(self):
        with patch.dict(os.environ, APPTAINER_CONTAINER=str(self.sif)):
            return verify_runtime(self.pins, self.receipt, root=self.root)

    def test_gitless_stamps_byte_inventory_sif_provenance_double(self):
        result = self.verify()
        self.assertTrue(result["verified"])
        self.assertIn("accessible SIF bytes", result["image_check"])
        self.assertIn("stated docker-archive", result["image_origin"])

    def test_current_sif_bytes_mismatch_refused(self):
        self.sif.write_bytes(b"changed DOUBLE")
        with self.assertRaisesRegex(ValueError, "SIF bytes"):
            self.verify()

    def test_missing_stamp_inventory_or_eval_sync_refused(self):
        (self.root / ".scaldp-mjlab-commit").write_text("wrong")
        with self.assertRaisesRegex(ValueError, "stamp"):
            self.verify()
        (self.root / ".scaldp-mjlab-commit").write_text(self.pins.env_commit)
        (self.root / "src/scaldp/eval/new.py").write_text("# unsynced DOUBLE")
        with self.assertRaisesRegex(ValueError, "inventory incomplete"):
            self.verify()

        source = self.root / "src/scaldp/__init__.py"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("# canonical source DOUBLE")
        oci = {
            "schema": "eval-runtime-evidence/v1",
            "kind": "oci",
            "image": {"Digest": self.pins.image_digest, "Id": "a" * 64},
            "container": {"Image": "a" * 64, "Id": "b" * 64},
            "source_files": {
                str(p.relative_to(self.root)): digest(p)
                for directory in ("eval", "scripts", "trudi", "src", "unitree_rl_mjlab")
                for p in (self.root / directory).rglob("*")
                if p.is_file()
            },
        }
        commits = [self.pins.parent_commit, "", self.pins.env_commit, ""]
        with (
            patch.dict(os.environ, HOSTNAME="b" * 12),
            patch("subprocess.check_output", side_effect=commits * 2),
        ):
            self.receipt.write_text(json.dumps(oci))
            self.assertTrue(
                verify_runtime(self.pins, self.receipt, root=self.root)["verified"]
            )
            del oci["source_files"]["src/scaldp/__init__.py"]
            self.receipt.write_text(json.dumps(oci))
            with self.assertRaisesRegex(
                ValueError, "runtime source inventory incomplete"
            ):
                verify_runtime(self.pins, self.receipt, root=self.root)

    def test_source_byte_drift_and_corrupt_receipt_refs_refused(self):
        (self.root / "src/scaldp/eval/cli.py").write_text("changed DOUBLE")
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            self.verify()
        (self.root / "src/scaldp/eval/cli.py").write_text("# DOUBLE")
        self.inspection.write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.verify()

    def test_origin_missing_conversion_wrong_host_and_digest_hint_refused(self):
        original = copy.deepcopy(self.data)
        for mutation in (
            lambda d: d["image"].pop("conversion"),
            lambda d: d["image"].update(sif_sha256="f" * 64),
            lambda d: d.update(kind="unknown"),
        ):
            self.data = copy.deepcopy(original)
            mutation(self.data)
            self.save()
            with self.assertRaises(ValueError):
                self.verify()
        self.data = original
        self.save()
        with patch.dict(
            os.environ,
            APPTAINER_CONTAINER="wrong",
            SCALDP_EVAL_IMAGE_DIGEST=self.pins.image_digest,
        ):
            with self.assertRaisesRegex(ValueError, "SIF path"):
                verify_runtime(self.pins, self.receipt, root=self.root)

    def test_unmounted_sif_consumes_immutable_host_hash_with_explicit_boundary(self):
        self.sif.unlink()
        result = self.verify()
        self.assertIn("supplied immutable host", result["image_check"])
        self.assertIn("unavailable inside container", result["image_check"])


class DefinitionBuildReceiptTests(RuntimeReceiptTests):
    """A SIF built on site from containers/Apptainer.def (the supervisor package)."""

    def setUp(self):
        super().setUp()
        containers = self.root / "containers"
        containers.mkdir()
        for name, text in (
            ("Apptainer.def", "Bootstrap: docker\n"),
            ("pyproject.toml", "[project]\n"),
            ("uv.lock", "version = 1\n"),
        ):
            (containers / name).write_text(text)
        receipts = {self.sif, self.inspection, self.conversion, self.host, self.receipt}
        paths = sorted(
            p for p in self.root.rglob("*")
            if p.is_file() and p != self.inventory and p not in receipts
        )
        self.inventory.write_text(
            "".join(f"{digest(p)}  ./{p.relative_to(self.root)}\n" for p in paths)
        )
        self.data["tree"] = self.ref(self.inventory)
        self.pins = RuntimePins("a" * 40, "b" * 40, "sha256:" + digest(self.sif))
        self.build = self.root / "build.json"
        self.build_data = {
            "schema": "eval-sif-build/v1",
            "method": "apptainer-definition",
            "definition": "containers/Apptainer.def",
            "inputs": {
                f"containers/{name}": digest(containers / name)
                for name in ("Apptainer.def", "pyproject.toml", "uv.lock")
            },
            "bootstrap": "docker://nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04",
            "builder": "apptainer version DOUBLE",
            "built_at": "2026-10-17T12:00:00Z",
            "sif_sha256": digest(self.sif),
        }
        self.save_build()

    def save_build(self):
        self.build.write_text(json.dumps(self.build_data))
        self.data["image"] = {
            "build": self.ref(self.build),
            "sif_path": str(self.sif),
            "sif_sha256": digest(self.sif),
        }
        self.save()

    def test_gitless_stamps_byte_inventory_sif_provenance_double(self):
        result = self.verify()
        self.assertTrue(result["verified"])
        self.assertIn("definition build", result["image_origin"])
        self.assertIn("definition-build", result["kind"])

    def test_source_byte_drift_and_corrupt_receipt_refs_refused(self):
        (self.root / "src/scaldp/eval/cli.py").write_text("changed DOUBLE")
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            self.verify()

    def test_origin_missing_conversion_wrong_host_and_digest_hint_refused(self):
        self.pins = RuntimePins("a" * 40, "b" * 40, "sha256:" + "c" * 64)
        with self.assertRaisesRegex(ValueError, "build image origin"):
            self.verify()

    def test_definition_changed_after_build_refused(self):
        self.build_data["inputs"]["containers/Apptainer.def"] = "f" * 64
        self.save_build()
        with self.assertRaisesRegex(ValueError, "differs from deployment"):
            self.verify()

    def test_record_without_definition_hash_refused(self):
        del self.build_data["inputs"]["containers/Apptainer.def"]
        self.save_build()
        with self.assertRaisesRegex(ValueError, "hash its definition"):
            self.verify()

    def test_mixed_image_forms_refused(self):
        self.data["image"]["conversion"] = self.ref(self.conversion)
        self.save()
        with self.assertRaises(DeclarationErrorOrValue):
            self.verify()
