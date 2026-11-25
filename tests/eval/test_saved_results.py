"""H-E89 P1 verified saved reader: relocation, receipt binding, refusals.

Attempts are built through the real EF3 writer (`ResultWriter`,
`summarize_records`, `build_trial_identity`), so every byte the reader
verifies has the production layout. The suite stays offline and read-only:
no actor load, checkpoint deserialization, environment construction, W&B
client, network, or writes to the attempt and its references. Runtime doubles
from `test_core_runner` are deliberately not used; they pull torch and the
mjlab task registration, which the offline reader contract never touches.
"""

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, cast

from scaldp.eval.identity import build_trial_identity, canonical_json
from scaldp.eval.interfaces import EpisodeRecord, RunOutcome
from scaldp.eval.results import ResultWriter
from scaldp.eval.saved_results import (
    VerifiedAttemptRefused,
    digest,
    read_verified_attempt,
    saved_trial,
)
from scaldp.eval.spec import expand_cells, load_spec, load_suite
from .test_core_spec import ROOT, pair_data, suite_data, write_pair

CHECKPOINT_BYTES = b"CPU checkpoint DOUBLE bytes\n"


def sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class SavedResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="p1 saved reader ")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    # --- fixture construction -------------------------------------------------

    def write_fixture(self, producer_doc=None):
        """Spec pair with hash-consistent checkpoint and producer references."""
        suite = suite_data()
        suite["conditions"]["stairs"].update(
            rows=[0], episodes_per_row=2, batch_envs=2, horizon_steps=5
        )
        pair = pair_data()
        checkpoint_sha = sha_bytes(CHECKPOINT_BYTES)
        producer_doc = (
            producer_doc
            if producer_doc is not None
            else {
                "schema": "eval-producer-double/v1",
                "checkpoint_sha256": checkpoint_sha,
            }
        )
        producer_bytes = json.dumps(producer_doc).encode()
        for profile, p in pair["policies"].items():
            p["checkpoint"] = {
                "path": profile + ".checkpoint",
                "sha256": checkpoint_sha,
            }
            p["provenance"]["source"] = {
                "path": "producer-doc.json",
                "sha256": sha_bytes(producer_bytes),
            }
        write_pair(self.root, suite, pair)
        for profile in pair["policies"]:
            (self.root / (profile + ".checkpoint")).write_bytes(CHECKPOINT_BYTES)
        (self.root / "producer-doc.json").write_bytes(producer_bytes)

    def resolved_facts(self, cell):
        """The exact `resolved.json` shape the real run persists for one trial."""
        checkpoint_sha = sha_bytes(CHECKPOINT_BYTES)
        condition = {
            field.name: getattr(cell.condition, field.name)
            for field in dataclass_fields(type(cell.condition))
        }
        condition.pop("terrain", None)
        provenance = {
            "training_seed": 0,
            "transitions": 100,
            "training_task_id": cell.policy.provenance["training_task_id"],
            "checkpoint_sha256": checkpoint_sha,
            "source": {
                "path": str(self.root / "producer-doc.json"),
                "sha256": digest(self.root / "producer-doc.json"),
            },
        }
        return {
            "cell": {
                "id": cell.id,
                "spec_id": cell.spec_id,
                "suite_id": cell.suite_id,
                "policy": {
                    "id": cell.policy.id,
                    "loader": cell.policy.loader,
                    "observation_profile": cell.policy.observation_profile,
                    "checkpoint": {
                        "path": str(self.root / (cell.policy.id + ".checkpoint")),
                        "sha256": checkpoint_sha,
                    },
                    "sampling": cell.policy.sampling,
                    "provenance": dict(provenance),
                },
                "condition": condition,
                "row": cell.row,
                "episodes": cell.episodes,
                "weight": cell.weight,
            },
            "policy": {
                "policy_id": cell.policy.id,
                "robot": cell.condition.robot,
                "training_task_id": cell.policy.provenance["training_task_id"],
                "observation_profile": cell.policy.observation_profile,
                "observation": {
                    "profile": cell.policy.observation_profile,
                    "schema_version": 2,
                    "groups": {},
                    "manager": {},
                    "sensors": {},
                },
                "action": {"class": "CPU reader DOUBLE"},
                "control_hz": cell.condition.control_hz,
                "required_capabilities": (),
                "architecture": {"class": "CPU reader DOUBLE"},
                "normalizer": {},
                "sampler": cell.policy.sampling,
                "provenance": provenance,
            },
            "pins": {
                "parent_commit": "c" * 40,
                "env_commit": "d" * 40,
                "image_digest": "sha256:" + "a" * 64,
            },
            "world": {
                "scene": {
                    "terrain": {"rows": [0]},
                    "entities": {"robot": {"name": "go2 DOUBLE"}},
                },
                "events": {"reset_base": {"fields": {}}},
                "commands": {"twist": {"ranges": {}}},
                "terminations": {"fell_over": {"DOUBLE": True}},
                "episode_length_s": 0.1,
                "sim": {"dt": 0.005},
                "decimation": 4,
                "rewards": {"task": {"DOUBLE": True}},
            },
            "observation": {
                "profile": cell.policy.observation_profile,
                "schema_version": 2,
                "groups": {},
                "manager": {},
                "sensors": {},
            },
            "action": {"class": "CPU reader DOUBLE"},
            "capabilities": (
                "task_reward",
                "end_flags",
                "pre_reset_snapshot",
                "twist",
                "fall",
                "posture",
                "travel",
            ),
            "provenance": {
                "target_task_id": "CPU reader DOUBLE",
                "training_task_id": cell.policy.provenance["training_task_id"],
                "factory_profile": cell.condition.factory_profile,
                "seed_streams": "shared_env_rng",
                "batch_partition": "one_episode_per_env; final batch may be smaller",
                "physics_device": "cpu",
                "batch_seed_convention": "(role_seed + batch_index) mod 2**32",
                "source_validation_owner": "EF2",
            },
            "runtime_options": {"device": "cpu"},
            "batches": [
                {
                    "batch_index": 0,
                    "start_trial_id": 0,
                    "num_envs": cell.episodes,
                    "env_seed": cell.condition.seeds["terrain"] % 2**32,
                    "actor_seed": cell.condition.seeds["actor"] % 2**32,
                }
            ],
        }

    def episode_metrics(self):
        return {
            "task_return_v1": {"value": 2.5},
            "survival_v1": {"survived_to_horizon": 1.0, "survival_seconds": 0.1},
            "fall_v1": {"value": 0.0},
            "tracking_xy_v1": {"value": 0.25},
            "tracking_yaw_v1": {"value": 0.5},
            "travel_v1": {
                name: 1.0
                for name in (
                    "path_length",
                    "displacement",
                    "straightness",
                    "commanded_path",
                    "path_efficiency",
                    "displacement_efficiency",
                    "command_progress",
                    "command_progress_efficiency",
                )
            }
            | {"travel_episodes": 1},
        }

    def build_attempt(self, complete=True, metric_gap=False, results_name="results"):
        """One saved attempt directory with the production file set."""
        self.write_fixture()
        spec = load_spec(self.root / "pair.yaml")
        cells = expand_cells(spec, load_suite(spec.suite.path))
        cell = cells[0]
        resolved = self.resolved_facts(cell)
        identity = build_trial_identity(cast(Any, saved_trial(resolved)))
        directory = self.root / results_name / cell.id
        writer = ResultWriter(
            directory,
            requested={"schema": "eval-spec/v1", "fixture": "CPU reader DOUBLE"},
            resolved=resolved,
            policy=resolved["policy"],
            metric_ids=cell.condition.metrics,
            requested_count=cell.episodes,
            analysis_seed=0,
        )
        records = []
        for index in range(cell.episodes):
            metrics = self.episode_metrics()
            if metric_gap:  # tracking facts absent: counts fall short of the population
                metrics.pop("tracking_xy_v1")
                metrics.pop("tracking_yaw_v1")
            record = EpisodeRecord(
                cell_id=cell.id,
                trial_id=index,
                batch_index=0,
                env_id=index,
                env_seed=index,
                actor_seed=index,
                task_return=2.5,
                steps=5,
                terminated=True,
                truncated=False,
                horizon_censored=False,
                terminal={},
                metrics=metrics,
            )
            writer.episode(record)
            records.append(record)
        writer.outcome(
            RunOutcome(
                cell.id,
                "complete" if complete else "failed",
                cell.episodes,
                tuple(records) if complete else tuple(),
                tuple(),
                None if complete else "CPU DOUBLE failure",
            )
        )
        (directory / "identity.json").write_text(json.dumps(identity))
        (directory / "runtime-verification.json").write_text(
            json.dumps({"verified": False, "kind": "CPU runtime DOUBLE"})
        )
        return directory

    def write_receipt(
        self,
        attempt,
        evidence_path,
        *,
        sif="a" * 64,
        tree="b" * 64,
        image_digest=None,
        verified=True,
    ):
        evidence_path.write_text(
            json.dumps(
                {
                    "schema": "eval-runtime-evidence/v1",
                    "kind": "apptainer",
                    "image": {"sif_sha256": sif},
                    "tree": {"sha256": tree},
                }
            )
        )
        resolved = json.loads((Path(attempt) / "resolved.json").read_text())
        receipt = {
            "verified": verified,
            "kind": "apptainer receipt DOUBLE",
            "evidence_sha256": digest(evidence_path),
            "sif_sha256": sif,
            "tree_sha256": tree,
            "image_digest": image_digest
            if image_digest is not None
            else resolved["pins"]["image_digest"],
        }
        (attempt / "runtime-verification.json").write_text(json.dumps(receipt))
        return receipt

    def rehash_attempt(self, attempt, mutate_resolved=None):
        """Consistent scratch forgery: mutate resolved, rebuild identity, refresh hashes.

        Proves the reader's deeper admission runs *under* a self-consistent
        status/summary/identity shell, where only relocation and cross-binding
        checks can still refuse.
        """
        path = Path(attempt)
        resolved = json.loads((path / "resolved.json").read_text())
        if mutate_resolved:
            mutate_resolved(resolved)
        (path / "resolved.json").write_text(json.dumps(resolved))
        identity = build_trial_identity(cast(Any, saved_trial(resolved)))
        (path / "identity.json").write_text(json.dumps(identity))
        summary = json.loads((path / "summary.json").read_text())
        summary["input_hashes"]["resolved_sha256"] = digest(path / "resolved.json")
        (path / "summary.json").write_text(json.dumps(summary))
        status = json.loads((path / "status.json").read_text())
        status["input_hashes"]["resolved_sha256"] = digest(path / "resolved.json")
        status["summary_sha256"] = digest(path / "summary.json")
        (path / "status.json").write_text(json.dumps(status))

    def relocate(self, attempt, copied_name="copied-logs"):
        """Copy the declared checkpoint/producer references into a local root."""
        resolved = json.loads((Path(attempt) / "resolved.json").read_text())
        copied = self.root / copied_name
        copied.mkdir(exist_ok=True)
        for ref in (
            resolved["cell"]["policy"]["checkpoint"],
            resolved["policy"]["provenance"]["source"],
        ):
            source = Path(ref["path"])
            relative = source.relative_to(self.root)
            destination = copied / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(source, destination)
        return copied, str(self.root)

    # --- positives ------------------------------------------------------------

    def test_positive_relocated_attempt_with_bound_receipt(self):
        attempt = self.build_attempt()
        evidence = self.root / "receipt-double.json"
        self.write_receipt(attempt, evidence)
        copied, declared_prefix = self.relocate(attempt)
        result = read_verified_attempt(
            attempt, {declared_prefix: str(copied), "runtime-evidence": str(evidence)}
        )
        resolved = json.loads((Path(attempt) / "resolved.json").read_text())
        relative = Path(resolved["cell"]["policy"]["checkpoint"]["path"]).relative_to(
            self.root
        )
        self.assertEqual(result.status["state"], "complete")
        self.assertEqual(result.checkpoint["local_path"], str(copied / relative))
        self.assertEqual(
            result.producer["local_path"], str(copied / "producer-doc.json")
        )
        self.assertEqual(result.bindings["image_digest_bound"], True)
        self.assertEqual(
            result.bindings["evidence_checks"],
            {
                "evidence_sha256": "match",
                "sif_sha256": "match",
                "tree_sha256": "match",
                "image_digest_vs_oci_inspection": "unavailable",
                "oci_digest_vs_conversion": "unavailable",
            },
        )
        self.assertEqual(
            result.bindings["producer_declares_checkpoint_sha256"],
            result.checkpoint["sha256"],
        )
        self.assertEqual(len(result.records), result.summary["actual_count"])
        # Verbatim admission: the recorded locations still exist locally.
        result = read_verified_attempt(attempt, {"runtime-evidence": str(evidence)})
        self.assertEqual(
            result.checkpoint["local_path"],
            resolved["cell"]["policy"]["checkpoint"]["path"],
        )

    def test_reader_rejects_incomplete_but_saved_still_serves_summary(self):
        attempt = self.build_attempt(complete=False)
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(attempt, {})
        self.assertEqual(caught.exception.reason, "attempt_not_complete")

    # --- saved-level corruption stays plain ValueError (moved bodies unchanged) --

    def test_saved_corruption_refused_before_reader_checks(self):
        attempt = self.build_attempt()
        evidence = self.root / "receipt-double.json"
        self.write_receipt(attempt, evidence)
        cases = [
            ("resolved.json", "{}", "input hash mismatch"),
            ("policy.json", "{}", "input hash mismatch"),
            ("summary.json", '{"metrics": {}}', "summary hash mismatch"),
        ]
        for name, payload, pattern in cases:
            original = (attempt / name).read_text()
            (attempt / name).write_text(payload)
            with self.subTest(file=name):
                with self.assertRaisesRegex(ValueError, pattern):
                    read_verified_attempt(attempt, {"runtime-evidence": str(evidence)})
            (attempt / name).write_text(original)

    def test_forged_identity_hash_against_unchanged_resolved_refused(self):
        attempt = self.build_attempt()
        path = attempt / "identity.json"
        original = json.loads(path.read_text())
        for mutation in (
            lambda d: d["protocol"].update(row=9),
            lambda d: d["runtime"].update(image_digest="sha256:" + "f" * 64),
        ):
            data = copy.deepcopy(original)
            mutation(data)
            data.pop("identity_sha256")
            data["identity_sha256"] = hashlib.sha256(
                canonical_json(data).encode()
            ).hexdigest()
            path.write_text(json.dumps(data))
            with self.subTest(mutation=mutation):
                with self.assertRaisesRegex(ValueError, "identity/resolved mismatch"):
                    read_verified_attempt(attempt, {})
        path.write_text(json.dumps(original))

    def test_episode_population_mismatch_refused(self):
        attempt = self.build_attempt()
        lines = (attempt / "episodes.jsonl").read_text().splitlines()
        (attempt / "episodes.jsonl").write_text("\n".join(lines + [lines[0]]) + "\n")
        with self.assertRaisesRegex(ValueError, "episode population mismatch"):
            read_verified_attempt(attempt, {})
        (attempt / "episodes.jsonl").write_text("\n".join(lines) + "\n")
        record = json.loads(lines[0])
        record["trial_id"] = 999
        (attempt / "episodes.jsonl").write_text(
            "\n".join(lines + [json.dumps(record)]) + "\n"
        )
        with self.assertRaisesRegex(ValueError, "episode population mismatch"):
            read_verified_attempt(attempt, {})

    # --- reader admission refusals -------------------------------------------

    def test_metric_population_incomplete_refused(self):
        attempt = self.build_attempt(metric_gap=True)
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(attempt, {})
        self.assertEqual(caught.exception.reason, "metric_population_incomplete")
        self.assertIn("tracking_xy_v1", caught.exception.detail["metrics"])

    def test_missing_unverified_and_malformed_receipt_refused(self):
        attempt = self.build_attempt()
        evidence = self.root / "receipt-double.json"
        self.write_receipt(attempt, evidence)
        (attempt / "runtime-verification.json").unlink()
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(attempt, {"runtime-evidence": str(evidence)})
        self.assertEqual(caught.exception.reason, "runtime_receipt_missing")
        self.write_receipt(attempt, evidence, verified=False)
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(attempt, {"runtime-evidence": str(evidence)})
        self.assertEqual(caught.exception.reason, "runtime_receipt_unverified")
        receipt = self.write_receipt(attempt, evidence)
        for mutation, reason in (
            (lambda r: r.update(kind=""), "runtime_receipt_malformed"),
            (
                lambda r: r.update(evidence_sha256="not-a-hash"),
                "runtime_receipt_malformed",
            ),
            (
                lambda r: r.update(image_digest="sha256:" + "e" * 64),
                "receipt_image_digest_mismatch",
            ),
        ):
            data = copy.deepcopy(receipt)
            mutation(data)
            (attempt / "runtime-verification.json").write_text(json.dumps(data))
            with self.subTest(mutation=mutation):
                with self.assertRaises(VerifiedAttemptRefused) as caught:
                    read_verified_attempt(attempt, {"runtime-evidence": str(evidence)})
                self.assertEqual(caught.exception.reason, reason)

    def test_unbound_tampered_and_misbound_evidence_refused(self):
        attempt = self.build_attempt()
        evidence = self.root / "receipt-double.json"
        receipt = self.write_receipt(attempt, evidence)
        with self.assertRaises(
            VerifiedAttemptRefused
        ) as caught:  # no location supplied at all
            read_verified_attempt(attempt, {})
        self.assertEqual(caught.exception.reason, "runtime_evidence_unbound")
        missing = self.root / "not-there.json"
        with self.assertRaises(
            VerifiedAttemptRefused
        ) as caught:  # supplied location has no bytes
            read_verified_attempt(attempt, {"runtime-evidence": str(missing)})
        self.assertEqual(caught.exception.reason, "runtime_evidence_missing")
        tampered = self.root / "tampered.json"
        tampered.write_text(evidence.read_text() + " ")  # same facts, different bytes
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(attempt, {"runtime-evidence": str(tampered)})
        self.assertEqual(caught.exception.reason, "runtime_evidence_hash_mismatch")
        other = self.build_attempt(results_name="results-other")
        other_evidence = self.root / "other-receipt.json"
        self.write_receipt(
            other, other_evidence, sif="9" * 64
        )  # a different attempt's receipt bytes
        (attempt / "runtime-verification.json").write_text(json.dumps(receipt))
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(attempt, {"runtime-evidence": str(other_evidence)})
        self.assertEqual(caught.exception.reason, "runtime_evidence_hash_mismatch")
        # Hash-consistent evidence whose facts contradict the recorded receipt.
        contradictory = self.root / "contradictory.json"
        contradictory.write_text(
            json.dumps(
                {
                    "schema": "eval-runtime-evidence/v1",
                    "kind": "apptainer",
                    "image": {"sif_sha256": "d" * 64},
                    "tree": {"sha256": "b" * 64},
                }
            )
        )
        receipt = {
            "verified": True,
            "kind": "apptainer receipt DOUBLE",
            "evidence_sha256": digest(contradictory),
            "sif_sha256": "a" * 64,
            "tree_sha256": "b" * 64,
        }
        (attempt / "runtime-verification.json").write_text(json.dumps(receipt))
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(attempt, {"runtime-evidence": str(contradictory)})
        self.assertEqual(caught.exception.reason, "receipt_evidence_mismatch")

    # --- relocation negatives -------------------------------------------------

    def test_checkpoint_hash_and_declared_hash_mutations_refused(self):
        attempt = self.build_attempt()
        evidence = self.root / "receipt-double.json"
        self.write_receipt(attempt, evidence)
        copied, prefix = self.relocate(attempt)
        resolved = json.loads((attempt / "resolved.json").read_text())
        target = copied / Path(
            resolved["cell"]["policy"]["checkpoint"]["path"]
        ).relative_to(self.root)
        target.write_bytes(
            b"tampered"
        )  # declared hash no longer matches relocated bytes
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(
                attempt, {prefix: str(copied), "runtime-evidence": str(evidence)}
            )
        self.assertEqual(caught.exception.reason, "artifact_hash_mismatch")
        shutil.copy2(self.root / target.relative_to(copied), target)
        self.rehash_attempt(
            attempt, lambda d: d["cell"]["policy"]["checkpoint"].update(sha256="e" * 64)
        )
        with self.assertRaises(
            VerifiedAttemptRefused
        ) as caught:  # consistent shell, wrong declared hash
            read_verified_attempt(
                attempt, {prefix: str(copied), "runtime-evidence": str(evidence)}
            )
        self.assertEqual(caught.exception.reason, "artifact_hash_mismatch")
        self.rehash_attempt(
            attempt,
            lambda d: d["cell"]["policy"]["checkpoint"].update(
                path=str(self.root / ".." / "outside" / "escape.checkpoint")
            ),
        )
        with self.assertRaises(
            VerifiedAttemptRefused
        ) as caught:  # raw traversal refused pre-normalization
            read_verified_attempt(
                attempt, {prefix: str(copied), "runtime-evidence": str(evidence)}
            )
        self.assertEqual(caught.exception.reason, "artifact_path_escape")

    def test_symlink_escape_ambiguity_and_producer_contradiction_refused(self):
        attempt = self.build_attempt()
        evidence = self.root / "receipt-double.json"
        self.write_receipt(attempt, evidence)
        outside = self.root / "outside-tree"
        outside.mkdir()
        (outside / "link.checkpoint").write_bytes(CHECKPOINT_BYTES)
        copied, prefix = self.relocate(attempt)
        resolved = json.loads((attempt / "resolved.json").read_text())
        relative = Path(resolved["cell"]["policy"]["checkpoint"]["path"]).relative_to(
            self.root
        )
        target = copied / relative
        target.unlink()
        target.symlink_to(outside / "link.checkpoint")
        with self.assertRaises(
            VerifiedAttemptRefused
        ) as caught:  # symlink leaves the admitted root
            read_verified_attempt(
                attempt, {prefix: str(copied), "runtime-evidence": str(evidence)}
            )
        self.assertEqual(caught.exception.reason, "artifact_path_escape")
        target.unlink()
        shutil.copy2(self.root / relative, target)
        parent = str(self.root.parent)
        with self.assertRaises(
            VerifiedAttemptRefused
        ) as caught:  # two prefixes cover one declared path
            read_verified_attempt(
                attempt,
                {
                    prefix: str(copied),
                    parent: str(outside),
                    "runtime-evidence": str(evidence),
                },
            )
        self.assertEqual(caught.exception.reason, "artifact_map_ambiguous")
        # Producer declares a different checkpoint than the resolved declaration.
        forged = sha_bytes(b"producer sees another checkpoint")
        producer_doc = {
            "schema": "eval-producer-double/v1",
            "checkpoint_sha256": forged,
        }
        producer_bytes = json.dumps(producer_doc).encode()
        (self.root / "producer-doc.json").write_bytes(producer_bytes)
        self.rehash_attempt(
            attempt,
            lambda d: d["policy"]["provenance"]["source"].update(
                sha256=sha_bytes(producer_bytes)
            ),
        )
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            read_verified_attempt(attempt, {"runtime-evidence": str(evidence)})
        self.assertEqual(caught.exception.reason, "producer_checkpoint_mismatch")

    # --- correction round: evidence kinds and nested-ref containment ----------

    def test_unknown_and_absent_evidence_kind_refused(self):
        # Matching recorded evidence hash: only the kind can cause the refusal.
        attempt = self.build_attempt()
        for name, document in (
            ("unknown kind", {"schema": "eval-runtime-evidence/v1", "kind": "docker"}),
            ("absent kind", {"schema": "eval-runtime-evidence/v1"}),
        ):
            evidence = self.root / "kind-probe.json"
            evidence.write_text(json.dumps(document))
            receipt = {
                "verified": True,
                "kind": "unmanaged receipt DOUBLE",
                "evidence_sha256": digest(evidence),
            }
            (attempt / "runtime-verification.json").write_text(json.dumps(receipt))
            with self.subTest(case=name):
                with self.assertRaises(VerifiedAttemptRefused) as caught:
                    read_verified_attempt(attempt, {"runtime-evidence": str(evidence)})
                self.assertEqual(caught.exception.reason, "runtime_evidence_malformed")
                self.assertEqual(caught.exception.detail["kind"], document.get("kind"))
                self.assertEqual(
                    caught.exception.detail["supported"], ["apptainer", "oci"]
                )

    def test_nested_ref_symlink_escapes_refused(self):
        # Both escape shapes advertise an existing target whose bytes hash to
        # the recorded value: only containment can refuse, never a hash or
        # availability accident.
        attempt = self.build_attempt()
        copied, prefix = self.relocate(attempt)
        pins_digest = json.loads((attempt / "resolved.json").read_text())["pins"][
            "image_digest"
        ]
        outside = self.root / "outside-tree"
        outside.mkdir()
        inspection_bytes = json.dumps({"Digest": pins_digest}).encode()
        conversion_bytes = json.dumps({"oci_digest": pins_digest}).encode()
        (outside / "inspection.json").write_bytes(inspection_bytes)
        (outside / "conversion.json").write_bytes(conversion_bytes)
        evidence_dir = self.root / "evidence-dir"
        evidence_dir.mkdir()
        evidence = evidence_dir / "receipt-double.json"

        def bind(nested_path, nested_sha, which):
            document = {
                "schema": "eval-runtime-evidence/v1",
                "kind": "apptainer",
                "image": {"sif_sha256": "a" * 64},
                "tree": {"sha256": "b" * 64},
            }
            document["image"][which] = {"path": nested_path, "sha256": nested_sha}
            evidence.write_text(json.dumps(document))
            receipt = {
                "verified": True,
                "kind": "apptainer receipt DOUBLE",
                "evidence_sha256": digest(evidence),
                "sif_sha256": "a" * 64,
                "tree_sha256": "b" * 64,
            }
            (attempt / "runtime-verification.json").write_text(json.dumps(receipt))

        nested = copied / "nested"
        nested.mkdir()
        link = nested / "inspection.json"
        link.symlink_to(outside / "inspection.json")
        bind(
            "/recorded/nested/inspection.json",
            sha_bytes(inspection_bytes),
            "oci_inspection",
        )
        with self.assertRaises(
            VerifiedAttemptRefused
        ) as caught:  # mapped-absolute escape
            read_verified_attempt(
                attempt, {"/recorded": str(copied), "runtime-evidence": str(evidence)}
            )
        self.assertEqual(caught.exception.reason, "artifact_path_escape")
        link.unlink()
        rel_link = evidence_dir / "conversion-link.json"
        rel_link.symlink_to(outside / "conversion.json")
        bind("conversion-link.json", sha_bytes(conversion_bytes), "conversion")
        with self.assertRaises(
            VerifiedAttemptRefused
        ) as caught:  # receipt-relative escape
            read_verified_attempt(attempt, {"runtime-evidence": str(evidence)})
        self.assertEqual(caught.exception.reason, "artifact_path_escape")

    def test_nested_ref_in_root_positive_and_missing_unavailable(self):
        attempt = self.build_attempt()
        copied, prefix = self.relocate(attempt)
        pins_digest = json.loads((attempt / "resolved.json").read_text())["pins"][
            "image_digest"
        ]
        inspection_bytes = json.dumps({"Digest": pins_digest}).encode()
        conversion_bytes = json.dumps({"oci_digest": pins_digest}).encode()
        nested = copied / "nested"
        nested.mkdir()
        (nested / "inspection.json").write_bytes(inspection_bytes)
        evidence_dir = self.root / "evidence-dir"
        evidence_dir.mkdir()
        evidence = evidence_dir / "receipt-double.json"
        document = {
            "schema": "eval-runtime-evidence/v1",
            "kind": "apptainer",
            "image": {
                "sif_sha256": "a" * 64,
                "oci_inspection": {
                    "path": "/recorded/nested/inspection.json",
                    "sha256": sha_bytes(inspection_bytes),
                },
                "conversion": {
                    "path": "conversion.json",
                    "sha256": sha_bytes(conversion_bytes),
                },
            },
            "tree": {"sha256": "b" * 64},
        }
        evidence.write_text(json.dumps(document))
        (evidence_dir / "conversion.json").write_bytes(conversion_bytes)

        def bind_receipt():
            receipt = {
                "verified": True,
                "kind": "apptainer receipt DOUBLE",
                "evidence_sha256": digest(evidence),
                "sif_sha256": "a" * 64,
                "tree_sha256": "b" * 64,
                "image_digest": pins_digest,
            }
            (attempt / "runtime-verification.json").write_text(json.dumps(receipt))

        bind_receipt()
        result = read_verified_attempt(
            attempt, {"/recorded": str(copied), "runtime-evidence": str(evidence)}
        )
        self.assertEqual(
            result.bindings["evidence_checks"]["image_digest_vs_oci_inspection"],
            "match",
        )
        self.assertEqual(
            result.bindings["evidence_checks"]["oci_digest_vs_conversion"], "match"
        )
        # A symlink that stays inside the admitted root remains legitimate.
        (nested / "inspection.json").unlink()
        real = nested / "real-inspection.json"
        real.write_bytes(inspection_bytes)
        (nested / "inspection.json").symlink_to(real)
        result = read_verified_attempt(
            attempt, {"/recorded": str(copied), "runtime-evidence": str(evidence)}
        )
        self.assertEqual(
            result.bindings["evidence_checks"]["image_digest_vs_oci_inspection"],
            "match",
        )
        # Legitimate missing offline dependencies stay 'unavailable', never refusals.
        (nested / "inspection.json").unlink()
        real.unlink()
        (evidence_dir / "conversion.json").unlink()
        bind_receipt()  # evidence bytes unchanged; only the referenced bytes are gone
        result = read_verified_attempt(
            attempt, {"/recorded": str(copied), "runtime-evidence": str(evidence)}
        )
        self.assertEqual(
            result.bindings["evidence_checks"]["image_digest_vs_oci_inspection"],
            "unavailable",
        )
        self.assertEqual(
            result.bindings["evidence_checks"]["oci_digest_vs_conversion"],
            "unavailable",
        )

    # --- offline and read-only guarantees -------------------------------------

    def test_module_import_stays_offline(self):
        # Delta-based: some interpreters preload heavy modules via .pth hooks;
        # the contract is that THIS module imports none of them.
        code = (
            "import sys; before=set(sys.modules); import scaldp.eval.saved_results; new=set(sys.modules)-before; "
            'assert not any(k.split(".")[0] in {"torch","mjlab","wandb","trudi","src","requests","http","socket"} for k in new), sorted(new)[:8]'
        )
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)

    def test_reader_performs_no_writes(self):
        attempt = self.build_attempt()
        evidence = self.root / "receipt-double.json"
        self.write_receipt(attempt, evidence)
        copied, prefix = self.relocate(attempt)

        def snapshot(root):
            state = {}
            for path in Path(root).rglob("*"):
                if path.is_file():
                    stat = path.stat()
                    state[str(path)] = (stat.st_mtime_ns, stat.st_size)
            return state

        before = snapshot(attempt) | snapshot(copied)
        read_verified_attempt(
            attempt, {prefix: str(copied), "runtime-evidence": str(evidence)}
        )
        self.assertEqual(snapshot(attempt) | snapshot(copied), before)


if __name__ == "__main__":
    unittest.main()
