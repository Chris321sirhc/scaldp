"""Historical depth AM retains float32 action-manager reward identity."""

import copy
from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path

import torch

from scaldp.actions.projection import action_contract_digest
from scaldp.config_action_matching import (
    load_action_matching_config,
    shaping_contract_digest,
)
from scaldp.eval.interfaces import FileRef, PolicyRef
from scaldp.supervision.manifests import sha256 as digest
from scaldp.inference.adapters.depth import construct
from scaldp.runs.action_matching_checkpoint import action_matching_metadata
from scaldp.trainers.action_matching import ActionMatchingTrainer

ROOT = Path(__file__).resolve().parents[2]


class DepthAmSourceTests(unittest.TestCase):
    def test_float32_offsets_load_and_real_offset_drift_is_refused(self):
        config = load_action_matching_config(
            ROOT / "configs/trudi/smoke_go2_depth_mixed_gaussian_am.yaml"
        )
        # This compatibility roundtrip uses the historical selected teachers.
        # The forward campaign has no bundle yet and must refuse metadata writes.
        config["contract"].update(teacher_kind="scan_actor", teacher_observation_dim=234)
        config["teacher_manifest"] = "configs/go2_teachers/artifacts.json"
        config["action_matching"]["teacher"].update(
            manifest="configs/go2_teachers/artifacts.json", observation_dim=234)
        config["network"].update(
            actor_width=8,
            actor_layers=1,
            critic_width=8,
            critic_atoms=5,
            auxiliary_feature_dim=4,
        )
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        teacher = config["action_matching"]["teacher"]
        action = {
            "coordinate": "post_tanh_pre_action_scale",
            "dimension": 12,
            "scale": torch.tensor(
                teacher["action_scale"], dtype=torch.float32
            ).tolist(),
            "offset": torch.tensor(
                teacher["action_offset"], dtype=torch.float32
            ).tolist(),
            "joint_order": teacher["joint_order"],
        }
        action["sha256"] = action_contract_digest(action)
        trainer = ActionMatchingTrainer(config, 1, "cpu")
        metadata = action_matching_metadata(
            config, ROOT, action_contract=action, families=teacher["families"]
        )
        payload = trainer.checkpoint_payload(metadata)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, source = root / "model.pt", root / "producer.json"
            torch.save(payload, checkpoint)
            source.write_text(json.dumps({"resolved_config": config, "checkpoint_sha256": digest(checkpoint)}))
            ref = PolicyRef(
                "student",
                "go2_depth_gaussian",
                "depth",
                FileRef(checkpoint, digest(checkpoint)),
                "ode",
                {
                    "training_task_id": config["task_id"],
                    "training_seed": config["seed"],
                    "transitions": 0,
                    "source": FileRef(source, digest(source)),
                },
            )
            described, _, _, predict = construct(ref, payload, "cpu")
            self.assertEqual(described.architecture["training_mode"], "action_matching")
            with torch.inference_mode():
                result = predict(
                    {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
                    None,
                    torch.Generator().manual_seed(0),
                )
            self.assertEqual(tuple(result.shape), (1, 12))
            self.assertTrue(torch.isfinite(result).all())
            from scaldp.checkpoints.strip import export_checkpoint
            from scaldp.checkpoints.source import read_payload
            manifest, _ = export_checkpoint(checkpoint, digest(checkpoint), root / "am.inference.pt")
            exported_ref = replace(ref, provenance={**ref.provenance, "inference_export": FileRef(manifest, digest(manifest))})
            exported = read_payload(exported_ref, accept_stripped=True)
            export_description, _, _, export_predict = construct(exported_ref, exported, "cpu")
            self.assertEqual(export_description.architecture["training_mode"], "action_matching")
            with torch.inference_mode():
                export_result = export_predict(
                    {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
                    None, torch.Generator().manual_seed(0),
                )
            self.assertTrue(torch.equal(result, export_result))

            bad = copy.deepcopy(payload)
            contract = bad["metadata"]["shaping_contract"]
            contract["action_scaling"]["offset"][0] += 0.01
            contract["action_scaling"]["sha256"] = action_contract_digest(
                contract["action_scaling"]
            )
            bad["metadata"]["shaping_contract_sha256"] = shaping_contract_digest(
                contract
            )
            with self.assertRaisesRegex(ValueError, "source action offset mismatch"):
                construct(ref, bad, "cpu")
