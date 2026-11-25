from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from scaldp.config import load_config, load_config_mapping, load_config_sources, validate_config
from scaldp.config_action_boxes import (
    action_box_config_root,
    resolve_action_box_reference,
)
from scaldp.tasks import get_robot_spec


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
LEAF = CONFIGS / "trudi/h1a_go2_depth_stairs_trudi_zero.yaml"


class ConfigActionBoxRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "configs"
        (self.root / "trudi").mkdir(parents=True)
        (self.root / "trudi/shared.yaml").write_bytes(
            (CONFIGS / "trudi/shared.yaml").read_bytes()
        )
        self.overlay = load_config_mapping(LEAF)
        self.joints = list(get_robot_spec("go2").leg_joints)
        self.artifact = {
            "schema_version": 1,
            "robot": "go2",
            "id": "cpu-test-box",
            "action_bounds": {
                "b": [0.1] * 12,
                "c": [1.25] * 12,
                "joints": self.joints,
            },
            "log_det": 12 * math.log(1.25),
            "demand": {"fixture": [0.0, 1.0]},
            "rule": {"fixture": "record metadata remains available"},
            "source_record": {"path": "configs/source.json", "sha256": "a" * 64},
            "teacher_manifest": {"path": "configs/teachers.json", "sha256": "b" * 64},
            "experts": {"stairs": {"task_id": "Unitree-Go2-Stairs-G1Cmd"}},
            "measurements": {"logs/report.json": "c" * 64},
            "measurement_archive": {"configs/action-boxes/measurement.json": "d" * 64},
            "protocol": {"episodes_per_condition": 100},
        }
        self.record_path = self.root / "action-boxes/go2-standard-scan-v1.json"
        self.record_path.parent.mkdir(parents=True)
        self._write_artifact()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write_artifact(self, artifact=None) -> str:
        payload = json.dumps(
            self.artifact if artifact is None else artifact,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        self.record_path.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    def _leaf(self, name="leaf.yaml", *, reference=None, parent=None) -> Path:
        overlay = copy.deepcopy(self.overlay)
        overlay["diffusion"]["action_bounds"] = reference or {
            "record": "configs/action-boxes/go2-standard-scan-v1.json",
            "sha256": self._write_artifact(),
        }
        if parent is not None:
            overlay["extends"] = parent
        path = self.root / "trudi" / name
        path.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")
        return path

    def _load(self, path: Path):
        return load_config(
            path,
            self.root / "trudi/shared.yaml",
            config_root=self.root,
        )

    def test_reference_materializes_vectors_and_embeds_full_scientific_provenance(self):
        config = self._load(self._leaf())

        self.assertEqual(
            config["diffusion"]["action_bounds"], self.artifact["action_bounds"]
        )
        self.assertNotIn("extends", config)
        source = config["action_bounds_source"]
        self.assertEqual(
            source["record"], "configs/action-boxes/go2-standard-scan-v1.json"
        )
        self.assertEqual(source["sha256"], self._write_artifact())
        self.assertEqual(
            source["provenance"]["teacher_manifest"], self.artifact["teacher_manifest"]
        )
        self.assertEqual(source["provenance"]["experts"], self.artifact["experts"])
        self.assertEqual(
            source["provenance"]["measurement_archive"],
            self.artifact["measurement_archive"],
        )
        self.assertEqual(source["provenance"]["protocol"], self.artifact["protocol"])

    def test_reference_resolver_mutates_and_returns_the_supplied_mapping(self):
        mapping = load_config_mapping(self._leaf(), self.root / "trudi/shared.yaml")

        resolved = resolve_action_box_reference(mapping, config_root=self.root)

        self.assertIs(resolved, mapping)
        self.assertEqual(mapping["diffusion"]["action_bounds"]["joints"], self.joints)

    def test_config_root_selection_preserves_explicit_and_environment_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            env_root = Path(directory) / "env-configs"
            env_root.mkdir()
            source_path = self.root / "trudi/leaf.yaml"
            with patch.dict(os.environ, {"SCALDP_CONFIG_ROOT": str(env_root)}):
                self.assertEqual(action_box_config_root(source_path), env_root)
                self.assertEqual(
                    action_box_config_root(source_path, self.root), self.root
                )

    def test_non_reference_config_skips_artifact_root_selection(self):
        from scaldp.config_action_matching import load_action_matching_config

        leaf = self._leaf(reference=1.0)

        with patch(
            "scaldp.config.action_box_config_root",
            side_effect=AssertionError("non-reference configs need no artifact root"),
        ):
            config = self._load(leaf)
        with patch(
            "scaldp.config_action_matching.action_box_config_root",
            side_effect=AssertionError(
                "non-reference AM configs need no artifact root"
            ),
        ):
            am_config = load_action_matching_config(
                CONFIGS / "trudi/action_matching_student.yaml"
            )

        self.assertEqual(config["diffusion"]["action_bounds"], 1.0)
        self.assertIn("action_matching", am_config)

    def test_action_matching_loader_inherits_and_resolves_artifact_without_base_admission(
        self,
    ):
        from scaldp.config_action_matching import load_action_matching_config

        _, source = load_config_sources(
            CONFIGS / "trudi/h1a_go2_depth_stairs_trudi_am_selected.yaml"
        )
        source["recipe_parameters"]["campaign_values"]["selected_lambda"] = 0.1
        source["action_matching"]["lambda"] = 0.1
        source["evaluation"]["episodes"] = 3
        source["diffusion"]["action_bounds"] = {
            "record": "configs/action-boxes/go2-standard-scan-v1.json",
            "sha256": self._write_artifact(),
        }
        parent = self.root / "trudi/am-parent.yaml"
        parent.write_text(yaml.safe_dump(source, sort_keys=False))
        leaf = self.root / "trudi/am-leaf.yaml"
        leaf.write_text("extends: am-parent.yaml\n")

        config = load_action_matching_config(leaf, config_root=self.root)

        self.assertEqual(
            config["diffusion"]["action_bounds"], self.artifact["action_bounds"]
        )
        self.assertEqual(
            config["action_bounds_source"]["sha256"], self._write_artifact()
        )
        self.assertEqual(config["logging"]["eval"]["episodes"], 3)

    def test_base_profile_loader_reads_parent_profile_and_materialized_artifact(self):
        from scaldp.runs.launch_base import CANONICAL_PROFILE, load_profile_config

        parent = copy.deepcopy(self.overlay)
        parent["algorithm_profile"] = CANONICAL_PROFILE
        parent["diffusion"]["action_bounds"] = {
            "record": "configs/action-boxes/go2-standard-scan-v1.json",
            "sha256": self._write_artifact(),
        }
        parent_path = self.root / "trudi/base-parent.yaml"
        parent_path.write_text(yaml.safe_dump(parent, sort_keys=False))
        leaf = self.root / "trudi/base-leaf.yaml"
        leaf.write_text("extends: base-parent.yaml\n")

        with patch.dict(os.environ, {"SCALDP_CONFIG_ROOT": str(self.root)}):
            config = load_profile_config(leaf, CANONICAL_PROFILE)

        self.assertEqual(
            config["diffusion"]["action_bounds"], self.artifact["action_bounds"]
        )
        self.assertEqual(
            config["action_bounds_source"]["sha256"], self._write_artifact()
        )

    def test_extends_chain_merges_parent_then_leaf_and_removes_source_key(self):
        parent = self._leaf("campaign.yaml", reference=1.0)
        leaf = self._leaf("cell.yaml", parent="campaign.yaml")
        overlay = yaml.safe_load(leaf.read_text())
        overlay["training"]["seed"] = 91
        leaf.write_text(yaml.safe_dump(overlay, sort_keys=False))

        config = self._load(leaf)

        self.assertEqual(config["training"]["seed"], 91)
        self.assertEqual(config["diffusion"]["action_bounds"]["joints"], self.joints)
        self.assertNotIn("extends", config)

    def test_mapping_helper_leaves_h1a_parameters_unresolved_and_does_no_artifact_io(
        self,
    ):
        leaf = self._leaf()
        self.record_path.unlink()
        mapping = load_config_mapping(leaf, self.root / "trudi/shared.yaml")

        self.assertEqual(
            mapping["diffusion"]["action_bounds"]["record"],
            "configs/action-boxes/go2-standard-scan-v1.json",
        )
        self.assertEqual(mapping["recipe_parameters"]["scope"], "h1a")
        self.assertNotIn(
            "selected_lambda", mapping["recipe_parameters"]["campaign_values"]
        )

    def test_extends_rejects_cycle_missing_parent_and_malformed_value(self):
        a = self.root / "trudi/a.yaml"
        b = self.root / "trudi/b.yaml"
        a.write_text("extends: b.yaml\n")
        b.write_text("extends: a.yaml\n")
        with self.assertRaisesRegex(ValueError, "cycle"):
            self._load(a)

        a.write_text("extends: absent.yaml\n")
        with self.assertRaisesRegex(FileNotFoundError, "extends parent"):
            self._load(a)

        a.write_text("extends: [b.yaml]\n")
        with self.assertRaisesRegex(ValueError, "extends must"):
            self._load(a)

    def test_hash_path_and_mixed_reference_fail_closed(self):
        leaf = self._leaf()
        bad_hash = {
            "record": "configs/action-boxes/go2-standard-scan-v1.json",
            "sha256": "0" * 64,
        }
        with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
            self._load(self._leaf("bad-hash.yaml", reference=bad_hash))

        malformed_hash = {
            "record": "configs/action-boxes/go2-standard-scan-v1.json",
            "sha256": "xyz",
        }
        with self.assertRaisesRegex(ValueError, "64 lowercase hexadecimal"):
            self._load(self._leaf("malformed-hash.yaml", reference=malformed_hash))

        escaped = {"record": "configs/../outside.json", "sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "inside the configs root"):
            self._load(self._leaf("escaped.yaml", reference=escaped))

        missing = {
            "record": "configs/action-boxes/missing.json",
            "sha256": "0" * 64,
        }
        with self.assertRaisesRegex(FileNotFoundError, "record does not exist"):
            self._load(self._leaf("missing.yaml", reference=missing))

        mixed = {
            "record": "configs/action-boxes/go2-standard-scan-v1.json",
            "sha256": "0" * 64,
            "b": [0] * 12,
        }
        with self.assertRaisesRegex(ValueError, "do not mix"):
            self._load(self._leaf("mixed.yaml", reference=mixed))

    def test_bad_robot_joint_order_coefficients_and_log_det_are_rejected(self):
        cases = (
            ({**self.artifact, "robot": "g1"}, "robot"),
            (
                {
                    **self.artifact,
                    "action_bounds": {
                        **self.artifact["action_bounds"],
                        "joints": list(reversed(self.joints)),
                    },
                },
                "joints",
            ),
            (
                {
                    **self.artifact,
                    "action_bounds": {
                        **self.artifact["action_bounds"],
                        "c": [0.0] + [1.25] * 11,
                    },
                },
                "coefficients",
            ),
            (
                {
                    **self.artifact,
                    "action_bounds": {
                        **self.artifact["action_bounds"],
                        "b": [float("nan")] + [0.1] * 11,
                    },
                },
                "coefficients",
            ),
            ({**self.artifact, "log_det": 0.0}, "log_det disagrees"),
        )
        for index, (artifact, message) in enumerate(cases):
            with self.subTest(case=index):
                digest = self._write_artifact(artifact)
                ref = {
                    "record": "configs/action-boxes/go2-standard-scan-v1.json",
                    "sha256": digest,
                }
                with self.assertRaisesRegex(ValueError, message):
                    self._load(self._leaf(f"bad-{index}.yaml", reference=ref))

    def test_materialized_validation_does_not_read_the_artifact(self):
        config = self._load(self._leaf())
        self.record_path.unlink()

        with patch(
            "scaldp.config.resolve_action_box_reference",
            side_effect=AssertionError("validate_config must not resolve source files"),
        ):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
