"""Scientific migration equivalence and deliberate provenance-corruption checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.check_go2_action_boxes import (
    check_campaign,
    check_record,
    recipe_inventory,
)
from scaldp.config import load_config_mapping
from scaldp.config_action_boxes import resolve_action_box_reference

ROOT = Path(__file__).resolve().parents[2]


class Go2ActionBoxLineageTests(unittest.TestCase):
    def test_all_42_effective_configs_preserve_other_pre_migration_science(self):
        frozen = json.loads(
            (ROOT / "tests/fixtures/go2_campaign_config_sha256.json").read_text()
        )
        self.assertEqual(set(recipe_inventory()), set(frozen["configs"]))
        for name, digest in frozen["configs"].items():
            with self.subTest(recipe=name):
                merged = load_config_mapping(ROOT / name)
                resolved = resolve_action_box_reference(
                    merged, config_root=ROOT / "configs"
                )
                source = resolved.pop("action_bounds_source")
                self.assertEqual(source["record"], "configs/action-boxes/go2-fwdscan-v1.json")
                # Restore only the approved measured-input replacement before
                # comparing all other settings with the frozen legacy contract.
                historical = json.loads(
                    (ROOT / "configs/action-boxes/go2-standard-scan-v1.json").read_text()
                )
                resolved["diffusion"]["action_bounds"] = historical["action_bounds"]
                positive = False
                for key in ("guided_distillation", "action_matching"):
                    teacher = (resolved.get(key) or {}).get("teacher")
                    if teacher:
                        positive = True
                        self.assertEqual(teacher["manifest"], "configs/go2_teachers/fwdscan/artifacts.json")
                        self.assertEqual(teacher["observation_dim"], 388)
                        teacher.update(manifest="configs/go2_teachers/artifacts.json", observation_dim=234)
                if positive:
                    self.assertEqual(resolved["contract"]["teacher_kind"], "fwdscan_actor")
                    self.assertEqual(resolved["contract"]["teacher_observation_dim"], 388)
                    resolved["contract"].update(teacher_kind="scan_actor", teacher_observation_dim=234)
                    if resolved.get("teacher_manifest"):
                        self.assertEqual(resolved["teacher_manifest"], "configs/go2_teachers/fwdscan/artifacts.json")
                        resolved["teacher_manifest"] = "configs/go2_teachers/artifacts.json"
                # #6 intentionally adds a fixed sample target to final/H1a.
                # Tiny mechanics smokes explicitly opt out of that inheritance.
                target = resolved["training"].pop("target_minibatch_size")
                self.assertEqual(target, None if "/smoke_" in name else 4096)
                actual = hashlib.sha256(
                    json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                self.assertEqual(actual, digest)

    def test_complete_campaign_passes_without_weights_or_selected_h1a_lambda(self):
        self.assertEqual(check_campaign(ROOT), 42)

    def test_referenced_teacher_manifest_mutations_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "configs", root / "configs")
            path = root / "configs/go2_teachers/fwdscan/artifacts.json"
            original = json.loads(path.read_text())
            import copy
            for defect in ("state", "width", "checkpoint", "routing", "recipe_width"):
                pending = copy.deepcopy(original)
                if defect == "state":
                    pending["status"]["state"] = "pending_selection"
                elif defect == "width":
                    pending["contract"]["actor_observation_dim"] = 234
                elif defect == "checkpoint":
                    pending["specialists"]["stairs"] = {"checkpoint": "unselected"}
                path.write_text(json.dumps(pending))
                base = root / "configs/trudi/go2_depth_kd.yaml"
                original_base = base.read_text()
                try:
                    if defect == "routing":
                        base.write_text(original_base.replace("fwdscan/artifacts.json", "other.json"))
                    elif defect == "recipe_width":
                        base.write_text(original_base.replace("observation_dim: 388", "observation_dim: 234"))
                    with self.subTest(defect=defect), self.assertRaises(ValueError):
                        check_campaign(root)
                finally:
                    base.write_text(original_base)

    def test_both_zero_policy_checkpoints_keep_vectors_and_lineage_without_artifact_io(
        self,
    ):
        from scaldp.config import load_config
        from scaldp.trainers.base import create_base_trainer
        from scaldp.inference.loading import base_model

        for actor in ("trudi", "gaussian"):
            with self.subTest(actor=actor):
                config = load_config(
                    ROOT / f"configs/trudi/final_go2_depth_mixed_{actor}_zero_kd.yaml"
                )
                config["network"].update(
                    actor_width=8,
                    critic_width=8,
                    critic_atoms=5,
                    auxiliary_feature_dim=4,
                )
                config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
                trainer = create_base_trainer(config, 1, "cpu")
                payload = trainer.checkpoint_payload()
                self.assertEqual(
                    payload["action_bounds"], config["diffusion"]["action_bounds"]
                )
                self.assertEqual(
                    payload["resolved_config"]["action_bounds_source"],
                    config["action_bounds_source"],
                )
                with patch(
                    "scaldp.config_action_boxes.resolve_action_box_reference",
                    side_effect=AssertionError(
                        "artifact IO on checkpoint reconstruction"
                    ),
                ):
                    model, _, _, _ = base_model(payload, "cpu")
                self.assertEqual(
                    model.action_bounds.to_config(), payload["action_bounds"]
                )

    def test_new_record_builder_reproduces_current_box_without_rewriting_recipes(self):
        from scripts.derive_go2_action_box_record import build_record

        current = json.loads(
            (ROOT / "configs/action-boxes/go2-standard-scan-v1.json").read_text()
        )
        cap = SimpleNamespace(
            lower=current["ctrlrange"]["lower"], upper=current["ctrlrange"]["upper"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            reports = []
            for index, name in enumerate(current["measurement_archive"]):
                archived = json.loads((ROOT / name).read_text())
                archived["action_statistics"] = {"per_joint": archived.pop("per_joint")}
                path = Path(tmp) / f"{index}.json"
                path.write_text(json.dumps(archived))
                reports.append(path)
            with (
                patch(
                    "scripts.derive_go2_action_box_record.robot_bounds",
                    return_value=cap,
                ),
                patch("scaldp.tooling.teacher_box.robot_bounds", return_value=cap),
                patch(
                    "scaldp.tooling.teacher_box.robot_joint_order",
                    return_value=tuple(current["action_bounds"]["joints"]),
                ),
                patch(
                    "scripts.derive_go2_action_box_record.subprocess.check_output",
                    return_value="a" * 40 + "\n",
                ),
            ):
                record, files = build_record(
                    ROOT,
                    ROOT / "configs/go2_teachers/artifacts.json",
                    reports,
                    "fixture-new-set",
                )
            self.assertEqual(record["action_bounds"], current["action_bounds"])
            self.assertEqual(record["log_det"], current["log_det"])
            self.assertEqual(len(files), 8)
            self.assertTrue(all(not path.exists() for path in files))

    def test_archive_byte_change_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(
                ROOT / "configs/action-boxes", root / "configs/action-boxes"
            )
            shutil.copytree(
                ROOT / "configs/go2_teachers", root / "configs/go2_teachers"
            )
            record = json.loads(
                (root / "configs/action-boxes/go2-standard-scan-v1.json").read_text()
            )
            name = next(iter(record["measurement_archive"]))
            (root / name).write_text("{}")
            with self.assertRaisesRegex(ValueError, "provenance hash mismatch"):
                check_record(root, record)

    def test_wrong_teacher_identity_is_refused(self):
        record = json.loads(
            (ROOT / "configs/action-boxes/go2-standard-scan-v1.json").read_text()
        )
        record["experts"]["stairs"]["checkpoint"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "manifest expert differs"):
            check_record(ROOT, record)

    def test_forged_box_cannot_pass_rederivation(self):
        record = json.loads(
            (ROOT / "configs/action-boxes/go2-standard-scan-v1.json").read_text()
        )
        record["action_bounds"]["b"][0] += 0.1
        with self.assertRaisesRegex(ValueError, "does not rederive"):
            check_record(ROOT, record)


if __name__ == "__main__":
    unittest.main()
