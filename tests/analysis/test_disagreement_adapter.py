from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scaldp.analysis.adapters import read_source
from scaldp.analysis.adapters.disagreement import read_disagreement_source, read_panel
from scaldp.analysis.errors import AnalysisError
from scaldp.analysis.selector import RunRecord, SourceRef
from scaldp.eval.diagnostics.disagreement_panel import PanelWriter
from scaldp.eval.results import sha256_facts


class DisagreementAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def restamp_manifest(self, path: Path, payload: dict) -> None:
        facts = {
            key: value
            for key, value in payload.items()
            if key not in ("summary", "panel_fingerprint")
        }
        payload["panel_fingerprint"] = hashlib.sha256(
            json.dumps(
                facts, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        path.write_text(json.dumps(payload), encoding="utf-8")

    def make_panel(
        self,
        *,
        family_indices: list[int] | None = None,
        state_ids: list[int] | None = None,
        episode_ids: list[int] | None = None,
        include_student_actions: bool = False,
    ) -> Path:
        if family_indices is None:
            family_indices = [0, 1, 2, 3]
        if state_ids is None:
            state_ids = list(range(len(family_indices)))
        if episode_ids is None:
            episode_ids = [0] * len(family_indices)
        actions = np.zeros((len(family_indices), 4, 12), dtype=np.float32)
        # Four expert action vectors give six pair distances: [1, 2, 3, 1, 2, 1].
        for expert in range(4):
            actions[:, expert, :] = expert
        chunk = self.root / "part-000.npz"
        arrays = dict(
            observations=np.zeros((len(family_indices), 234), dtype=np.float32),
            expert_actions=actions,
            state_id=np.asarray(state_ids, dtype=np.int64),
            episode_id=np.asarray(episode_ids, dtype=np.int64),
            episode_step=np.arange(len(family_indices), dtype=np.int64),
            env_id=np.zeros(len(family_indices), dtype=np.int64),
            family_index=np.asarray(family_indices, dtype=np.int64),
            row=np.zeros(len(family_indices), dtype=np.int64),
            column=np.zeros(len(family_indices), dtype=np.int64),
            valid=np.ones(len(family_indices), dtype=np.bool_),
        )
        if include_student_actions:
            arrays["student_actions"] = np.zeros(
                (len(family_indices), 12), dtype=np.float32
            )
        np.savez_compressed(chunk, **arrays)
        digest = hashlib.sha256(chunk.read_bytes()).hexdigest()
        manifest = {
            "schema": "expert-disagreement/v2",
            "metric_version": "pairwise-box-rms/v1",
            "panel_id": "panel-a",
            "panel_kind": "headline",
            "suite_hash": "suite-hash",
            "sources": {"teacher": "source-fingerprint"},
            "condition": {"fingerprint": "condition-fingerprint"},
            "suite": {"id": "suite-a"},
            "controller": {"checkpoint": "teacher-set"},
            "families": ["flat", "rough", "stairs", "gaps"],
            "action_center": [0.0] * 12,
            "action_half_range": [4.0] * 12,
            "projection_delta": 0.05,
            "joint_order": [f"joint-{i}" for i in range(12)],
            "chunks": [
                {"path": chunk.name, "sha256": digest, "states": len(family_indices)}
            ],
            "state": "complete",
            "summary": [],
        }
        manifest["source_fingerprint"] = sha256_facts(manifest["sources"])
        manifest["condition_fingerprint"] = sha256_facts(manifest["condition"])
        fingerprint_facts = {
            key: value for key, value in manifest.items() if key != "summary"
        }
        canonical = json.dumps(
            fingerprint_facts, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        manifest["panel_fingerprint"] = hashlib.sha256(canonical).hexdigest()
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def test_six_pair_mean_and_per_family_rows(self) -> None:
        result = read_panel(self.make_panel())
        self.assertEqual(result["panel_kind"], "headline")
        self.assertEqual(
            [row["family"] for row in result["table"]],
            ["flat", "rough", "stairs", "gaps"],
        )
        # Pair RMS distances are action deltas / 4: 1/4, 2/4, 3/4, 1/4, 2/4, 1/4.
        expected = (0.25 + 0.5 + 0.75 + 0.25 + 0.5 + 0.25) / 6
        for row in result["table"]:
            self.assertEqual(row["states"], 1)
            self.assertAlmostEqual(row["mean_pairwise_box_rms"], expected)

    def test_hash_mismatch_is_refused(self) -> None:
        manifest = self.make_panel()
        chunk = self.root / "part-000.npz"
        chunk.write_bytes(chunk.read_bytes() + b"tamper")
        with self.assertRaisesRegex(AnalysisError, "sha256 mismatch"):
            read_panel(manifest)

    def test_incompatible_schema_is_refused(self) -> None:
        manifest = self.make_panel()
        payload = json.loads(manifest.read_text())
        payload["schema"] = "expert-disagreement/v1"
        manifest.write_text(json.dumps(payload))
        with self.assertRaisesRegex(AnalysisError, "unsupported schema"):
            read_panel(manifest)

    def test_missing_family_has_no_fabricated_mean(self) -> None:
        result = read_panel(self.make_panel(family_indices=[0, 1, 1]))
        self.assertEqual([row["family"] for row in result["table"]], ["flat", "rough"])
        self.assertEqual([row["states"] for row in result["table"]], [1, 2])

    def test_expected_fingerprint_mismatch_is_refused(self) -> None:
        with self.assertRaisesRegex(
            AnalysisError, "condition_fingerprint does not match"
        ):
            read_panel(self.make_panel(), expected_condition_fingerprint="wrong")

    def test_panel_fingerprint_mismatch_is_refused(self) -> None:
        with self.assertRaisesRegex(
            AnalysisError, "panel_fingerprint does not match expected"
        ):
            read_panel(self.make_panel(), expected_panel_fingerprint="wrong")

    def test_declared_source_and_condition_fingerprints_must_match_facts(self) -> None:
        for field in ("source_fingerprint", "condition_fingerprint"):
            with self.subTest(field=field):
                manifest_path = self.make_panel()
                payload = json.loads(manifest_path.read_text())
                payload[field] = "stale-fingerprint"
                self.restamp_manifest(manifest_path, payload)
                with self.assertRaisesRegex(
                    AnalysisError, f"{field} does not match its manifest facts"
                ):
                    read_panel(manifest_path)

    def test_headline_rejects_student_actions(self) -> None:
        with self.assertRaisesRegex(
            AnalysisError, "student_actions for a headline panel"
        ):
            read_panel(self.make_panel(include_student_actions=True))

    def test_negative_state_and_episode_ids_are_refused(self) -> None:
        for kwargs, expected in (
            ({"state_ids": [-1, 0, 1, 2]}, "state_id values must be non-negative"),
            ({"episode_ids": [-1, 0, 0, 0]}, "episode_id values must be non-negative"),
        ):
            with (
                self.subTest(expected=expected),
                self.assertRaisesRegex(AnalysisError, expected),
            ):
                read_panel(self.make_panel(**kwargs))

    def test_real_panel_writer_round_trip(self) -> None:
        output = self.root / "writer-panel"
        families = ["flat", "rough", "stairs", "gaps"]
        metadata = {
            "panel_id": "writer-panel-a",
            "panel_kind": "headline",
            "families": families,
            "action_center": [0.0] * 12,
            "action_half_range": [1.0] * 12,
            "projection_delta": 0.05,
            "joint_order": [f"joint-{i}" for i in range(12)],
            "sources": {"experts": {family: f"hash-{family}" for family in families}},
            "condition": {"task": "go2-headline"},
            "suite": {"id": "suite-a"},
            "controller": {"checkpoint": None, "sha256": None},
        }
        writer = PanelWriter(output, metadata)
        actions = np.zeros((2, 4, 12), dtype=np.float32)
        for expert, value in enumerate((0.0, 0.8, 1.5, 2.0)):
            actions[:, expert, :] = value
        self.assertGreater(float(actions.max()), metadata["action_half_range"][0])
        writer.append(
            {
                "observations": np.zeros((2, 234), dtype=np.float32),
                "expert_actions": actions,
                "state_id": np.arange(2, dtype=np.int64),
                "episode_id": np.zeros(2, dtype=np.int64),
                "episode_step": np.arange(2, dtype=np.int64),
                "env_id": np.zeros(2, dtype=np.int64),
                "family_index": np.asarray([0, 1], dtype=np.int64),
                "row": np.zeros(2, dtype=np.int64),
                "column": np.zeros(2, dtype=np.int64),
                "valid": np.ones(2, dtype=np.bool_),
            }
        )
        manifest = writer.finish()
        result = read_panel(
            output,
            expected_panel_fingerprint=manifest["panel_fingerprint"],
            expected_source_fingerprint=manifest.get(
                "source_fingerprint", sha256_facts(metadata["sources"])
            ),
            expected_condition_fingerprint=manifest.get(
                "condition_fingerprint", sha256_facts(metadata["condition"])
            ),
        )
        self.assertEqual(result["panel_id"], "writer-panel-a")
        self.assertEqual(result["panel_fingerprint"], manifest["panel_fingerprint"])
        self.assertEqual([row["family"] for row in result["table"]], ["flat", "rough"])
        self.assertAlmostEqual(
            result["table"][0]["mean_pairwise_box_rms"],
            manifest["summary"][0]["mean_pairwise_box_rms"],
        )

    def test_real_student_panel_writer_round_trip(self) -> None:
        output = self.root / "writer-student-panel"
        families = ["flat", "rough", "stairs", "gaps"]
        metadata = {
            "panel_id": "student-panel-a",
            "panel_kind": "student",
            "cell_id": "cell-7",
            "seed": 7,
            "families": families,
            "action_center": [0.0] * 12,
            "action_half_range": [1.0] * 12,
            "projection_delta": 0.05,
            "joint_order": [f"joint-{i}" for i in range(12)],
            "sources": {"experts": {family: f"hash-{family}" for family in families}},
            "condition": {"task": "go2-student"},
            "suite": {"id": "suite-a"},
            "controller": {"checkpoint": "student.pt", "sha256": "checkpoint-hash"},
        }
        writer = PanelWriter(output, metadata)
        actions = np.zeros((1, 4, 12), dtype=np.float32)
        for expert, value in enumerate((0.0, 0.2, 0.4, 0.6)):
            actions[:, expert, :] = value
        writer.append(
            {
                "observations": np.zeros((1, 234), dtype=np.float32),
                "expert_actions": actions,
                "student_actions": np.full((1, 12), 1.5, dtype=np.float32),
                "state_id": np.asarray([0], dtype=np.int64),
                "episode_id": np.asarray([0], dtype=np.int64),
                "episode_step": np.asarray([0], dtype=np.int64),
                "env_id": np.asarray([0], dtype=np.int64),
                "family_index": np.asarray([2], dtype=np.int64),
                "row": np.asarray([0], dtype=np.int64),
                "column": np.asarray([0], dtype=np.int64),
                "valid": np.asarray([True], dtype=np.bool_),
            }
        )
        manifest = writer.finish()
        result = read_panel(
            output,
            expected_panel_fingerprint=manifest["panel_fingerprint"],
            expected_source_fingerprint=sha256_facts(metadata["sources"]),
            expected_condition_fingerprint=sha256_facts(metadata["condition"]),
        )
        self.assertEqual(
            (result["panel_kind"], result["cell_id"], result["seed"]),
            ("student", "cell-7", 7),
        )
        self.assertEqual(result["table"][0]["family"], "stairs")

    def test_source_adapter_returns_typed_panel_and_file_identities(self) -> None:
        self.make_panel()
        source = SourceRef(
            source_id="disagreement",
            kind="disagreement_panel",
            declared_path="panel",
            condition=None,
            schema="expert-disagreement/v2",
            axis_mapping={},
            run_dir=self.root,
            resolved_path=self.root,
        )
        run = RunRecord(
            "run-a", self.root, "run", "env", "policy", "complete", "task", [source]
        )
        result = read_source(source, run)
        self.assertEqual(result.typed_assets["panel"]["panel_id"], "panel-a")
        self.assertEqual(len(result.inputs), 2)
        self.assertEqual(result.producer["schema"], "expert-disagreement/v2")

    def test_source_adapter_rejects_wrong_declared_schema(self) -> None:
        self.make_panel()
        source = SourceRef(
            source_id="disagreement",
            kind="disagreement_panel",
            declared_path="panel",
            condition=None,
            schema="wrong-schema",
            axis_mapping={},
            run_dir=self.root,
            resolved_path=self.root,
        )
        run = RunRecord(
            "run-a", self.root, "run", "env", "policy", "complete", "task", [source]
        )
        with self.assertRaisesRegex(
            AnalysisError, "schema 'wrong-schema' does not match"
        ):
            read_disagreement_source(source, run)


if __name__ == "__main__":
    unittest.main()
