"""Managed analysis input delegates admission to P1 without deriving metrics."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scaldp.analysis.adapters import READERS, read_source
from scaldp.analysis.selector import RunRecord, SourceRef, load_manifest


class ManagedAdapterTests(unittest.TestCase):
    def test_tensorboard_cache_reexport_tracks_owner_rebinding(self) -> None:
        from scaldp.analysis import adapters
        from scaldp.analysis.adapters import tensorboard

        tensorboard._CRC32C_TABLE_CACHE = None
        self.assertIsNone(adapters._CRC32C_TABLE_CACHE)
        table = adapters._crc32c_table()
        self.assertIs(table, tensorboard._CRC32C_TABLE_CACHE)
        self.assertIs(adapters._CRC32C_TABLE_CACHE, tensorboard._CRC32C_TABLE_CACHE)

    def test_manifest_resolves_managed_attempt_and_keeps_artifact_map(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = root / "attempt"
            attempt.mkdir()
            manifest = root / "managed.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": "analysis-runs/v1",
                        "runs": [
                            {
                                "schema_version": "analysis-run/v1",
                                "id": "run",
                                "run_dir": "attempt",
                                "label": "run",
                                "env_profile": "env",
                                "policy_profile": "policy",
                                "state": "done",
                                "task_id": "task",
                                "sources": [
                                    {
                                        "id": "managed",
                                        "kind": "managed_attempt",
                                        "path": ".",
                                        "condition": None,
                                        "schema": "verified_attempt",
                                        "axis_mapping": {},
                                        "artifact_map": {"/recorded": str(root)},
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            from scaldp.analysis.selector import resolve_record

            record = load_manifest(manifest).runs[0]
            resolve_record(record, {})
            source = record.sources[0]
            self.assertEqual(source.kind, "managed_attempt")
            self.assertEqual(source.resolved_path, attempt)
            self.assertEqual(source.artifact_map, {"/recorded": str(root)})

    def test_dispatch_calls_p1_and_preserves_its_facts_as_a_typed_asset(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            attempt = Path(temp) / "attempt"
            attempt.mkdir()
            relocation = {"/recorded": temp}
            source = SourceRef(
                source_id="managed",
                kind="managed_attempt",
                declared_path="attempt",
                condition=None,
                schema="verified_attempt",
                axis_mapping={},
                run_dir=Path(temp),
                artifact_map=relocation,
                resolved_path=attempt,
            )
            run = RunRecord(
                "run", Path(temp), "run", "env", "policy", "done", "task", [source]
            )
            verified = dataclasses.make_dataclass(
                "Verified", [("summary", dict), ("records", tuple)]
            )({"actual_count": 3}, ("record-a", "record-b"))
            with patch(
                "scaldp.eval.saved_results.read_verified_attempt", return_value=verified
            ) as p1:
                result = read_source(source, run)

            self.assertIs(READERS["managed_attempt"], READERS[source.kind])
            p1.assert_called_once_with(attempt, relocation)
            self.assertEqual(result.frames, [])
            self.assertEqual(result.coverage, [])
            self.assertEqual(
                result.typed_assets["verified_attempt"],
                {"summary": {"actual_count": 3}, "records": ("record-a", "record-b")},
            )

    def test_p1_refusal_propagates_without_adapter_side_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            attempt = Path(temp) / "attempt"
            attempt.mkdir()
            source = SourceRef(
                source_id="managed",
                kind="managed_attempt",
                declared_path="attempt",
                condition=None,
                schema="verified_attempt",
                axis_mapping={},
                run_dir=Path(temp),
                resolved_path=attempt,
            )
            run = RunRecord(
                "run", Path(temp), "run", "env", "policy", "done", "task", [source]
            )
            refusal = ValueError("P1 refusal")
            with patch(
                "scaldp.eval.saved_results.read_verified_attempt", side_effect=refusal
            ):
                with self.assertRaisesRegex(ValueError, "P1 refusal") as raised:
                    read_source(source, run)
            self.assertIs(raised.exception, refusal)


if __name__ == "__main__":
    unittest.main()
