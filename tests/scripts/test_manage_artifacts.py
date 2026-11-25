import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import manage_artifacts as artifacts


def make_spec(bundle_id="test-bundle", components=None):
    return {
        "schema_version": 1,
        "bundle_id": bundle_id,
        "description": "Synthetic bundle for unit tests.",
        "thesis_critical": True,
        "run_ids": ["T1"],
        "job_ids": ["123"],
        "wandb_run_ids": ["abc123"],
        "config_references": ["configs/test.json"],
        "components": components
        or [
            {"path": "scaldp-logs/run/summary.json", "required": True},
            {"path": "scaldp-dp-outputs/run/checkpoint", "required": True},
        ],
    }


class ArtifactManagerTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.scratch = self.root / "scratch"
        self.store = self.root / "store"
        self.local = self.root / "local"
        (self.scratch / "scaldp-logs/run").mkdir(parents=True)
        (self.scratch / "scaldp-logs/run/summary.json").write_text('{"ok": true}\n')
        (self.scratch / "scaldp-dp-outputs/run/checkpoint").mkdir(parents=True)
        (self.scratch / "scaldp-dp-outputs/run/checkpoint/model.bin").write_bytes(
            b"model"
        )
        (
            self.scratch / "scaldp-dp-outputs/run/checkpoint/events.out.tfevents.1"
        ).write_bytes(b"noise")
        self.spec_path = self.root / "spec.json"
        self.write_spec(make_spec())

    def tearDown(self):
        self.tempdir.cleanup()

    def write_spec(self, spec):
        self.spec_path.write_text(json.dumps(spec))

    def promote_args(self, *, dry_run=False):
        return argparse.Namespace(
            bundle_spec=str(self.spec_path),
            scratch_root=str(self.scratch),
            project_root=None,
            store_root=str(self.store),
            dry_run=dry_run,
        )

    def restore_args(self, scratch_root):
        return argparse.Namespace(
            bundle_id="test-bundle",
            scratch_root=str(scratch_root),
            project_root=None,
            store_root=str(self.store),
            dry_run=False,
        )

    def test_spec_validation_rejects_unsafe_and_unknown_input(self):
        cases = []
        absolute = make_spec(components=[{"path": "/tmp/file", "required": True}])
        cases.append(absolute)
        traversal = make_spec(
            components=[{"path": "scaldp-logs/../file", "required": True}]
        )
        cases.append(traversal)
        unknown_version = make_spec()
        unknown_version["schema_version"] = 99
        cases.append(unknown_version)
        unknown_field = make_spec()
        unknown_field["surprise"] = True
        cases.append(unknown_field)
        duplicate = make_spec(
            components=[
                {"path": "scaldp-logs/a", "required": True},
                {"path": "scaldp-logs/a", "required": True},
            ]
        )
        cases.append(duplicate)
        absolute_config = make_spec()
        absolute_config["config_references"] = ["/configs/test.json"]
        cases.append(absolute_config)
        for spec in cases:
            with self.subTest(spec=spec), self.assertRaises(artifacts.ArtifactError):
                artifacts.validate_spec(spec)

    def test_selection_applies_includes_exclusions_and_detects_overlap(self):
        tree = self.scratch / "scaldp-logs/tree"
        tree.mkdir(parents=True)
        (tree / "root.json").write_text("root")
        (tree / "keep.csv").write_text("keep")
        (tree / "drop.bin").write_text("drop")
        (tree / "events.out.tfevents.2").write_text("events")
        (tree / "unselected-link.bin").symlink_to(self.root / "outside-link-target")
        spec = make_spec(
            components=[
                {
                    "path": "scaldp-logs/tree",
                    "required": True,
                    "include": ["**/*.json", "**/*.csv"],
                }
            ]
        )
        selected = artifacts.select_files(spec, self.scratch)
        self.assertEqual(
            [item.relative.as_posix() for item in selected],
            ["scaldp-logs/tree/keep.csv", "scaldp-logs/tree/root.json"],
        )
        (tree / "unselected-link.bin").unlink()

        overlapping = make_spec(
            components=[
                {"path": "scaldp-logs/tree", "required": True},
                {"path": "scaldp-logs/tree/root.json", "required": True},
            ]
        )
        with self.assertRaisesRegex(artifacts.ArtifactError, "duplicate destination"):
            artifacts.select_files(overlapping, self.scratch)

    def test_missing_required_component_and_empty_required_selector_fail(self):
        missing = make_spec(
            components=[{"path": "scaldp-logs/missing", "required": True}]
        )
        with self.assertRaisesRegex(
            artifacts.ArtifactError, "required component is missing"
        ):
            artifacts.select_files(missing, self.scratch)
        empty = make_spec(
            components=[
                {
                    "path": "scaldp-logs/run",
                    "required": True,
                    "include": ["*.mp4"],
                }
            ]
        )
        with self.assertRaisesRegex(artifacts.ArtifactError, "selected no files"):
            artifacts.select_files(empty, self.scratch)

    def test_component_symlink_is_materialized_only_when_target_stays_in_scratch(self):
        target = self.scratch / "scaldp-dp-outputs/run/checkpoints/000100"
        target.mkdir(parents=True)
        (target / "state.bin").write_bytes(b"state")
        alias = target.parent / "last"
        alias.symlink_to(target.name)
        spec = make_spec(
            components=[
                {
                    "path": "scaldp-dp-outputs/run/checkpoints/last",
                    "required": True,
                }
            ]
        )
        selected = artifacts.select_files(spec, self.scratch)
        self.assertEqual(
            selected[0].relative.as_posix(),
            "scaldp-dp-outputs/run/checkpoints/last/state.bin",
        )

        outside = self.root / "outside"
        outside.write_bytes(b"outside")
        escaping = self.scratch / "scaldp-logs/escaping"
        escaping.symlink_to(outside)
        bad = make_spec(components=[{"path": "scaldp-logs/escaping", "required": True}])
        with self.assertRaisesRegex(artifacts.ArtifactError, "escapes scratch"):
            artifacts.select_files(bad, self.scratch)

    def test_promote_cleans_staging_verifies_manifest_and_refuses_collision(self):
        stale = self.store / ".test-bundle.staging-interrupted"
        stale.mkdir(parents=True)
        (stale / "partial").write_text("partial")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(artifacts.promote(self.promote_args()), 0)
        bundle = self.store / "test-bundle"
        self.assertFalse(stale.exists())
        manifest = artifacts.verify_bundle_dir(bundle, expected_bundle_id="test-bundle")
        self.assertEqual(manifest["file_count"], 2)
        self.assertFalse(any("tfevents" in item["path"] for item in manifest["files"]))
        self.assertEqual(manifest["run_ids"], ["T1"])
        self.assertRegex(manifest["bundle_spec_sha256"], r"^[0-9a-f]{64}$")
        with self.assertRaisesRegex(artifacts.ArtifactError, "already exists"):
            artifacts.promote(self.promote_args())

    def test_dry_run_estimates_without_writing(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(artifacts.promote(self.promote_args(dry_run=True)), 0)
        self.assertIn("files: 2", output.getvalue())
        self.assertIn("dry-run: no files copied", output.getvalue())
        self.assertFalse(self.store.exists())

    def test_verify_detects_content_tampering_and_extra_files(self):
        with contextlib.redirect_stdout(io.StringIO()):
            artifacts.promote(self.promote_args())
        bundle = self.store / "test-bundle"
        model = bundle / "scaldp-dp-outputs/run/checkpoint/model.bin"
        model.write_bytes(b"tampered")
        with self.assertRaisesRegex(
            artifacts.ArtifactError, "size mismatch|sha256 mismatch"
        ):
            artifacts.verify_bundle_dir(bundle)
        model.write_bytes(b"model")
        (bundle / "extra.txt").write_text("extra")
        with self.assertRaisesRegex(artifacts.ArtifactError, "file-set mismatch"):
            artifacts.verify_bundle_dir(bundle)

    def test_restore_only_missing_and_rejects_all_conflicts_before_copy(self):
        with contextlib.redirect_stdout(io.StringIO()):
            artifacts.promote(self.promote_args())
        restore_root = self.root / "restore"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(artifacts.restore(self.restore_args(restore_root)), 0)
        restored_summary = restore_root / "scaldp-logs/run/summary.json"
        restored_model = restore_root / "scaldp-dp-outputs/run/checkpoint/model.bin"
        self.assertEqual(restored_model.read_bytes(), b"model")
        with contextlib.redirect_stdout(io.StringIO()):
            artifacts.restore(self.restore_args(restore_root))

        restored_summary.unlink()
        restored_model.write_bytes(b"conflict")
        with self.assertRaisesRegex(artifacts.ArtifactError, "restore refused"):
            artifacts.restore(self.restore_args(restore_root))
        self.assertFalse(
            restored_summary.exists(),
            "preflight must copy nothing when any conflict exists",
        )

    def test_sync_local_copies_and_verifies_same_manifest(self):
        with contextlib.redirect_stdout(io.StringIO()):
            artifacts.promote(self.promote_args())
        args = argparse.Namespace(
            bundle_id="test-bundle",
            local_root=str(self.local),
            remote=None,
            project_root=None,
            store_root=str(self.store),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(artifacts.sync_local(args), 0)
        local_bundle = self.local / "test-bundle"
        manifest = artifacts.verify_bundle_dir(
            local_bundle, expected_bundle_id="test-bundle"
        )
        self.assertEqual(manifest["file_count"], 2)
        with self.assertRaisesRegex(artifacts.ArtifactError, "already exists"):
            artifacts.sync_local(args)

    def test_parse_jutil_project_quota(self):
        data = [
            {
                "project": "hai_1075",
                "storage": "PROJECT",
                "project-dir": "/p/project1/hai_1075",
                "data-usage": "100KB",
                "data-hard-limit": "1000KB",
                "inode-usage": 10,
                "inode-hard-limit": 100,
            }
        ]
        quota = artifacts.parse_jutil_quota(
            data, Path("/p/project1/hai_1075/JSC_USER_PLACEHOLDER"), data_unit_bytes=1024
        )
        self.assertIsNotNone(quota)
        self.assertEqual(quota.data_remaining, 900 * 1024)
        self.assertEqual(quota.inode_remaining, 90)

    def test_query_jutil_retries_in_login_shell_when_not_on_path(self):
        payload = json.dumps(
            [
                {
                    "storage": "PROJECT",
                    "project-dir": "/p/project1/hai_1075",
                    "data-usage": 100,
                    "data-hard-limit": 1000,
                }
            ]
        )
        completed = mock.Mock(returncode=0, stdout=payload, stderr="")
        with mock.patch.object(
            artifacts.subprocess, "run", side_effect=[FileNotFoundError(), completed]
        ) as run:
            quota, error = artifacts.query_jutil_quota(
                Path("/p/project1/hai_1075/JSC_USER_PLACEHOLDER")
            )
        self.assertIsNone(error)
        self.assertEqual(quota.data_remaining, 900 * 1024)
        self.assertEqual(run.call_args_list[1].args[0][:2], ["bash", "-lc"])


if __name__ == "__main__":
    unittest.main()
