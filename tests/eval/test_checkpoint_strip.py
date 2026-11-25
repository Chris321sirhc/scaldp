"""CPU export/admission tests; no simulator, rollout or production mutation."""

import copy
import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scaldp.checkpoints.strip import export_checkpoint
from scaldp.checkpoints.source import read_payload, sha256
from scaldp.inference.contracts import FileRef
from scaldp.eval.interfaces import PolicyRef
from scaldp.inference.loading import base_model
from scaldp.trainers.base import (
    create_base_trainer,
    create_base_trainer_from_checkpoint,
)
from tests.trudi.test_go2_depth_checkpoint import depth_config


class StripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.payloads = {}
        for profile in ("canonical_reverse_base", "gaussian_reverse_base"):
            config = depth_config(0.0)
            config["algorithm_profile"] = profile
            if profile == "gaussian_reverse_base":
                config["diffusion"].pop("eta_max_fraction", None)
                config["diffusion"].pop("eta_min", None)
                config["network"]["depth_encoder"] = "php_small_v1"
            trainer = create_base_trainer(config, 1, "cpu")
            trainer.actor_normalizer.mean.fill_(0.123)
            trainer.actor_normalizer.var.fill_(0.456)
            trainer.actor_normalizer.count.fill_(12)
            cls.payloads[profile] = trainer.checkpoint_payload()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def export(self, profile="gaussian_reverse_base", payload=None):
        full = self.root / "model_0.pt"
        original = copy.deepcopy(payload or self.payloads[profile])
        torch.save(original, full)
        expected = sha256(full)
        manifest, receipt = export_checkpoint(
            full, expected, self.root / "model_0.inference.pt"
        )
        producer = self.root / "producer.json"
        producer.write_text(
            json.dumps(
                {
                    "checkpoint_sha256": expected,
                    "resolved_config": original["resolved_config"],
                }
            )
        )
        ref = PolicyRef(
            "student",
            "go2_depth_gaussian"
            if profile == "gaussian_reverse_base"
            else "go2_depth_trudi",
            "depth",
            FileRef(full, expected),
            "ode",
            {
                "source": FileRef(producer, sha256(producer)),
                "inference_export": FileRef(manifest, sha256(manifest)),
                "training_task_id": original["resolved_config"]["task_id"],
                "training_seed": original["resolved_config"]["seed"],
                "transitions": original["global_transitions"],
            },
        )
        return original, ref, manifest, receipt

    def test_exact_tensor_output_and_rng_parity_both_profiles(self):
        for profile in self.payloads:
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as temp:
                self.root = Path(temp)
                original, ref, _, receipt = self.export(profile)
                stripped = read_payload(ref, accept_stripped=True)
                for key in ("actor", "actor_normalizer"):
                    self.assertEqual(set(original[key]), set(stripped[key]))
                    for name, value in original[key].items():
                        self.assertTrue(torch.equal(value, stripped[key][name]), name)
                full_actor, full_norm, *_ = base_model(original, "cpu")
                small_actor, small_norm, *_ = base_model(stripped, "cpu")
                observations = torch.full((2, 5093), 0.2)
                self.assertTrue(
                    torch.equal(full_norm(observations), small_norm(observations))
                )
                for sampler in ("ode", "sde"):
                    left, right = [torch.Generator().manual_seed(71) for _ in range(2)]
                    with torch.inference_mode():
                        a = full_actor.sample(
                            full_norm(observations), sampler=sampler, generator=left
                        )
                        b = small_actor.sample(
                            small_norm(observations), sampler=sampler, generator=right
                        )
                    self.assertTrue(torch.equal(a, b))
                    self.assertTrue(torch.equal(left.get_state(), right.get_state()))
                self.assertEqual(sha256(ref.checkpoint.path), ref.checkpoint.sha256)
                self.assertLess(
                    receipt["artifact"]["bytes"], receipt["source"]["bytes"]
                )

    def test_export_preserves_global_rng(self):
        full = self.root / "full.pt"
        torch.save(self.payloads["canonical_reverse_base"], full)
        python_rng, numpy_rng, cpu_rng = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
        )
        export_checkpoint(full, sha256(full), self.root / "inference.pt")
        self.assertEqual(python_rng, random.getstate())
        self.assertTrue(np.array_equal(numpy_rng[1], np.random.get_state()[1]))
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))

    def test_default_refusal_and_original_default_unchanged(self):
        original, ref, manifest, receipt = self.export()
        with self.assertRaisesRegex(ValueError, "accept-stripped"):
            read_payload(ref)
        full_ref = replace(
            ref,
            provenance={
                k: v for k, v in ref.provenance.items() if k != "inference_export"
            },
        )
        self.assertEqual(read_payload(full_ref)["profile"], original["profile"])
        artifact = manifest.parent / receipt["artifact"]["path"]
        with self.assertRaisesRegex(ValueError, "pinned export manifest"):
            read_payload(
                replace(full_ref, checkpoint=FileRef(artifact, sha256(artifact))),
                accept_stripped=True,
            )

    def test_training_refuses_before_assembly_and_io_refuses(self):
        from scaldp.checkpoints.io import load_checkpoint

        _, ref, manifest, receipt = self.export()
        payload = read_payload(ref, accept_stripped=True)
        with patch(
            "scaldp.trainers.base.registry.create_base_trainer",
            side_effect=AssertionError("must reject before assembly"),
        ):
            with self.assertRaisesRegex(ValueError, "non-resumable"):
                create_base_trainer_from_checkpoint(payload, 1, "cpu")
        with self.assertRaisesRegex(ValueError, "non-resumable"):
            load_checkpoint(manifest.parent / receipt["artifact"]["path"])

    def test_manifest_payload_source_and_producer_tampering(self):
        _, ref, manifest, receipt = self.export()
        with self.assertRaisesRegex(ValueError, "source identity"):
            read_payload(
                replace(ref, checkpoint=FileRef(ref.checkpoint.path, "f" * 64)),
                accept_stripped=True,
            )
        with self.assertRaisesRegex(ValueError, "transitions"):
            read_payload(
                replace(ref, provenance={**ref.provenance, "transitions": 999}),
                accept_stripped=True,
            )
        source = ref.provenance["source"].path
        producer = json.loads(source.read_text())
        producer["resolved_config"]["seed"] += 1
        source.write_text(json.dumps(producer))
        bad_ref = replace(
            ref,
            provenance={**ref.provenance, "source": FileRef(source, sha256(source))},
        )
        with self.assertRaisesRegex(ValueError, "source/config"):
            read_payload(bad_ref, accept_stripped=True)
        artifact = manifest.parent / receipt["artifact"]["path"]
        artifact.write_bytes(artifact.read_bytes() + b"tampered")
        with patch(
            "torch.load", side_effect=AssertionError("must verify before decode")
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_payload(ref, accept_stripped=True)
        manifest.write_text(manifest.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_payload(ref, accept_stripped=True)

    def test_bad_metadata_or_normalizer_refuses_even_with_rehashed_artifact(self):
        _, ref, manifest, receipt = self.export()
        artifact = manifest.parent / receipt["artifact"]["path"]
        baseline = torch.load(artifact, weights_only=True)
        for case in (
            "profile",
            "config",
            "transitions",
            "normalizer",
            "discriminator",
            "bare",
        ):
            with self.subTest(case=case):
                payload = copy.deepcopy(baseline)
                if case == "profile":
                    payload["profile"] = "unsupported"
                if case == "config":
                    payload["resolved_config"]["contract"]["action_dim"] = 3
                if case == "transitions":
                    payload["global_transitions"] += 1
                if case == "normalizer":
                    payload["actor_normalizer"]["var"].fill_(-1)
                if case == "discriminator":
                    payload["inference_only"]["format"] = "future/v9"
                if case == "bare":
                    payload = payload["actor"]
                torch.save(payload, artifact)
                receipt["artifact"].update(
                    sha256=sha256(artifact), bytes=artifact.stat().st_size
                )
                manifest.write_text(json.dumps(receipt))
                with self.assertRaises((ValueError, KeyError)):
                    read_payload(
                        replace(
                            ref,
                            provenance={
                                **ref.provenance,
                                "inference_export": FileRef(manifest, sha256(manifest)),
                            },
                        ),
                        accept_stripped=True,
                    )

    def test_no_overwrite_atomic_failure_unsupported_and_bad_hash(self):
        _, ref, manifest, _ = self.export()
        with self.assertRaises(FileExistsError):
            export_checkpoint(
                ref.checkpoint.path, ref.checkpoint.sha256, ref.checkpoint.path
            )
        with self.assertRaises(FileExistsError):
            export_checkpoint(
                ref.checkpoint.path, ref.checkpoint.sha256, manifest.with_suffix("")
            )
        output = self.root / "new.pt"
        with patch("torch.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                export_checkpoint(ref.checkpoint.path, ref.checkpoint.sha256, output)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".new.pt.*")))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            export_checkpoint(ref.checkpoint.path, "0" * 64, output)
        full = self.root / "unsupported.pt"
        torch.save({"format_version": 1}, full)
        with self.assertRaises(ValueError):
            export_checkpoint(full, sha256(full), output)

    def test_managed_description_uses_source_identity_and_records_artifact(self):
        from scaldp.eval.adapters import describe_policy
        from tests.eval.test_adapters import guards

        for profile in self.payloads:
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                _, ref, _, receipt = self.export(profile)
                with guards():
                    with self.assertRaisesRegex(ValueError, "accept-stripped"):
                        describe_policy(ref)
                    described = describe_policy(ref, accept_stripped=True)
                self.assertEqual(
                    described.provenance["checkpoint_sha256"], ref.checkpoint.sha256
                )
                self.assertEqual(
                    described.provenance["inference_artifact"]["sha256"],
                    receipt["artifact"]["sha256"],
                )
                self.assertNotEqual(
                    described.provenance["checkpoint_sha256"],
                    receipt["artifact"]["sha256"],
                )

    def test_grid_spec_pins_source_separately_from_export_and_preserves_cells(self):
        from scaldp.config import load_config
        from scaldp.eval.checkpoint_grid import prepare_checkpoint
        from scaldp.eval.spec import load_spec

        root = Path(__file__).resolve().parents[2]
        config = load_config(root / "configs/trudi/smoke_go2_depth_mixed_trudi_kd.yaml")
        config["resolved_num_envs"] = 16
        config["network"]["critic_support"] = tuple(config["network"]["critic_support"])
        config["guided_distillation"]["lambda"] = 0.0
        config["network"].update(
            actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4
        )
        trainer = create_base_trainer(config, 1, "cpu")
        trainer.global_transitions = 384
        original = trainer.checkpoint_payload()
        full = self.root / "model_384.pt"
        torch.save(original, full)
        source_sha = sha256(full)
        manifest, receipt = export_checkpoint(
            full, source_sha, self.root / "model_384.inference.pt"
        )
        pins = {
            "parent_commit": "a" * 40,
            "env_commit": "b" * 40,
            "image_digest": "sha256:" + "c" * 64,
        }
        full_path, full_cells = prepare_checkpoint(
            full, self.root / "full-grid", root=root, pins=pins
        )
        with self.assertRaisesRegex(ValueError, "accept-stripped"):
            prepare_checkpoint(
                full,
                self.root / "refused",
                root=root,
                pins=pins,
                inference_manifest=manifest,
                source_sha256=source_sha,
            )
        path, cells = prepare_checkpoint(
            full,
            self.root / "export-grid",
            root=root,
            pins=pins,
            inference_manifest=manifest,
            source_sha256=source_sha,
            accept_stripped=True,
        )
        policy = load_spec(path).policies["student"]
        self.assertEqual(policy.checkpoint.sha256, source_sha)
        self.assertEqual([c.id for c in cells], [c.id for c in full_cells])
        self.assertEqual(
            read_payload(policy, accept_stripped=True)["global_transitions"], 384
        )
        self.assertEqual(policy.provenance["inference_export"].sha256, sha256(manifest))
        self.assertNotEqual(policy.checkpoint.sha256, receipt["artifact"]["sha256"])
        # Full bytes need not be present on the consuming site.
        full.unlink()
        from scaldp.eval.spec import DeclarationError

        with self.assertRaisesRegex(DeclarationError, "missing required reference"):
            load_spec(full_path)
        # A fresh parse of the export spec preserves its independent source identity.
        policy = load_spec(path).policies["student"]
        self.assertEqual(
            read_payload(policy, accept_stripped=True)["profile"], original["profile"]
        )
        # The re-score record must join the original grid even without full files.
        import yaml
        from scaldp.eval.checkpoint_grid import rescore_checkpoints

        (self.root / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        (self.root / "managed-grid").mkdir()
        (self.root / "managed-grid/grid.json").write_text(
            json.dumps(
                {"checkpoints": [{"transitions": 384, "checkpoint_sha256": source_sha}]}
            )
        )
        with patch("scaldp.eval.checkpoint_grid._score_rescore") as score:
            record, selected = rescore_checkpoints(
                self.root,
                root=root,
                pins=pins,
                stripped_directory=self.root,
                accept_stripped=True,
                runtime_evidence="fixture-only.json",
            )
        self.assertTrue(score.call_args.kwargs["accept_stripped"])
        self.assertEqual(record["checkpoints"][0]["checkpoint_sha256"], source_sha)
        self.assertEqual({c.condition.id for c in selected}, {"mixed", "waves"})

    def test_guided_training_state_drops_but_sampling_configuration_survives(self):
        payload = create_base_trainer(depth_config(0.01), 1, "cpu").checkpoint_payload()
        original, ref, _, receipt = self.export(
            "canonical_reverse_base", payload=payload
        )
        exported = read_payload(ref, accept_stripped=True)
        self.assertIn("guided_kd", receipt["dropped_fields"])
        self.assertEqual(
            exported["resolved_config"]["guided_distillation"],
            original["resolved_config"]["guided_distillation"],
        )
