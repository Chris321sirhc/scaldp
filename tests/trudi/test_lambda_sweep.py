"""CPU contracts for strict λ-sweep manifests and immutable campaign packages."""

from __future__ import annotations

import ast
import json
import copy
import yaml
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scaldp.config import load_config, validate_config
from scaldp.runs.lambda_sweep import (
    ManifestError,
    REPO_ROOT,
    build_package,
    equivalence_signature,
    load_manifest,
    resolve_points,
    validate_manifest,
)
from scaldp.runs.launch_base import GAUSSIAN_PROFILE
from scaldp.supervision.action_matching_config import load_action_matching_config


CAMPAIGNS = {
    "trudi_kd": REPO_ROOT / "configs/campaigns/go2_depth_trudi_kd_sweep.yaml",
    "gaussian_kd": REPO_ROOT / "configs/campaigns/go2_depth_gaussian_kd_sweep.yaml",
    "trudi_am": REPO_ROOT / "configs/campaigns/go2_depth_trudi_am_sweep.yaml",
}
SHARED = REPO_ROOT / "configs/trudi/shared.yaml"
TEACHER_SHA = "425152c99492f05247e9dc09b94aba4755c2e844147badb5e4beaec4cd1d7ac0"


class LambdaSweepManifestTests(unittest.TestCase):
    def test_manifests_are_closed_proposals_with_exact_decimal_axes(self) -> None:
        expected = {
            "trudi_kd": ["0", "0.001", "0.005", "0.01", "0.02", "0.1"],
            "gaussian_kd": ["0", "0.001", "0.005", "0.01", "0.02", "0.1"],
            "trudi_am": ["0", "0.1", "1", "10", "20"],
        }
        for arm, path in CAMPAIGNS.items():
            with self.subTest(arm=arm):
                manifest = load_manifest(path)
                self.assertEqual(manifest["status"], "proposed")
                self.assertEqual(manifest["lambda"]["values"], expected[arm])
                self.assertEqual(manifest["task_id"], "Unitree-Go2-Stairs-G1Cmd-Depth")
                self.assertEqual(manifest["teacher_source"]["sha256"], TEACHER_SHA)
                self.assertEqual(manifest["teacher_source"]["observation_dim"], 1222)
                self.assertLessEqual(len(manifest["campaign"]["slug"]), 55)
                self.assertLessEqual(len(manifest["campaign"]["tag"]), 64)
                self.assertTrue(manifest["campaign"]["tag"].startswith("campaign:"))

    def test_unknown_keys_bad_decimals_and_bad_budget_arithmetic_are_refused(
        self,
    ) -> None:
        source = load_manifest(CAMPAIGNS["trudi_kd"])
        unknown = dict(source, surprise=True)
        with self.assertRaisesRegex(ManifestError, "unknown keys"):
            validate_manifest(unknown)

        nested_unknown = {**source, "budget": {**source["budget"], "cuda_graphs": True}}
        with self.assertRaisesRegex(ManifestError, "unknown keys"):
            validate_manifest(nested_unknown)

        for invalid in ("-0.1", "1e-3", "NaN", 0.001):
            malformed = {**source, "lambda": {**source["lambda"], "values": [invalid]}}
            with self.subTest(value=invalid), self.assertRaises(ManifestError):
                validate_manifest(malformed)

        bad_budget = {**source, "budget": {**source["budget"], "updates": 953}}
        with self.assertRaises(ManifestError):
            validate_manifest(bad_budget)
        bad_interval = {
            **source,
            "checkpoint": {**source["checkpoint"], "transition_interval": 1},
        }
        with self.assertRaisesRegex(ManifestError, "transition_interval"):
            validate_manifest(bad_interval)

    def test_every_point_records_exact_identity_and_source_hash(self) -> None:
        for arm, path in CAMPAIGNS.items():
            points = resolve_points(path)
            manifest = load_manifest(path)
            self.assertEqual(
                len(points), len(manifest["lambda"]["values"]) * len(manifest["seeds"])
            )
            for point in points:
                record = point.record
                self.assertEqual(record["lambda_decimal"], point.lambda_value)
                self.assertEqual(record["seed"], point.seed)
                self.assertEqual(record["task_id"], manifest["task_id"])
                self.assertEqual(record["teacher_source_sha256"], TEACHER_SHA)
                self.assertEqual(len(record["base_config_sha256"]), 64)
                if point.lambda_value == "0":
                    self.assertFalse(record["teacher_required"])
                    self.assertNotIn(
                        "guided_distillation", point.effective_config or {}
                    )
                    self.assertNotIn("teacher_source", point.effective_config or {})
                elif arm == "trudi_am":
                    self.assertFalse(record["launchable"])
                    self.assertTrue(record["blocked_reason"])

    def test_profile_derived_groups_do_not_split_by_lambda(self) -> None:
        groups = set()
        for path in CAMPAIGNS.values():
            manifest = load_manifest(path)
            groups.add(manifest["campaign"]["group"])
            self.assertEqual(
                manifest["campaign"]["group"],
                f"go2-depth-{manifest['campaign']['run_algorithm']}-stairs-uniformnoise",
            )
        self.assertEqual(len(groups), 2)  # one Base KD group and one AM method group
        self.assertEqual(
            load_manifest(CAMPAIGNS["gaussian_kd"])["profile"], GAUSSIAN_PROFILE
        )


class LambdaSweepResolutionTests(unittest.TestCase):
    def test_am_zero_matches_t_kd_zero_on_full_effective_config_and_identity_surfaces(
        self,
    ) -> None:
        control = [
            p for p in resolve_points(CAMPAIGNS["trudi_kd"]) if p.lambda_value == "0"
        ]
        alias = [
            p for p in resolve_points(CAMPAIGNS["trudi_am"]) if p.lambda_value == "0"
        ]
        self.assertEqual(len(alias), len(control))
        for am_point, kd_point in zip(alias, control, strict=True):
            self.assertEqual(am_point.seed, kd_point.seed)
            self.assertEqual(am_point.effective_config, kd_point.effective_config)
            self.assertEqual(
                equivalence_signature(am_point.effective_config),
                equivalence_signature(kd_point.effective_config),
            )
            self.assertFalse(am_point.record["billable"])
            self.assertEqual(
                am_point.record["zero_control_resolved_config_sha256"],
                kd_point.record["resolved_config_sha256"],
            )

    def test_package_records_all_points_and_campaign_env_only_bills_real_cells(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            package_root = Path(temporary)
            package = build_package(
                CAMPAIGNS["trudi_kd"],
                package_root,
                container_root="configs/campaigns/lambda_sweep_packages",
            )
            campaign_env = (package / "campaign.env").read_text(encoding="utf-8")
            self.assertIn("CELL_0_CONFIG=", campaign_env)
            self.assertIn("--eval-preflight", campaign_env)
            self.assertIn("--require-complete", campaign_env)
            self.assertIn(
                "--teacher /workspace/artifacts/go2_privileged_smoke/model_2.pt",
                campaign_env,
            )
            self.assertIn("RUN_PROFILE='go2-depth'", campaign_env)

            manifest = load_manifest(CAMPAIGNS["trudi_kd"])
            points = resolve_points(CAMPAIGNS["trudi_kd"])
            for index, point in enumerate(points):
                config_path = package / f"cells/cell-{index:03d}.yaml"
                loaded = load_config(config_path)
                validate_config(loaded)
                self.assertEqual(loaded, point.effective_config)
                record = json.loads(
                    (package / f"records/cell-{index:03d}.json").read_text()
                )
                self.assertEqual(
                    record["resolved_config_sha256"],
                    point.record["resolved_config_sha256"],
                )
                self.assertEqual(
                    loaded["logging"]["checkpoint"]["interval_transitions"],
                    manifest["checkpoint"]["transition_interval"],
                )
                self.assertTrue(loaded["logging"]["checkpoint"]["keep_final"])
                self.assertEqual(
                    loaded["logging"]["eval"]["interval_transitions"],
                    manifest["checkpoint"]["transition_interval"],
                )

    def test_am_package_keeps_candidate_configs_but_has_no_array_cells(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            package = build_package(
                CAMPAIGNS["trudi_am"],
                Path(temporary),
                container_root="configs/campaigns/lambda_sweep_packages",
            )
            campaign_env = (package / "campaign.env").read_text(encoding="utf-8")
            self.assertIn("LAMBDA_SWEEP_LAUNCHABLE='false'", campaign_env)
            self.assertNotIn("CELL_0_CONFIG=", campaign_env)
            points = resolve_points(CAMPAIGNS["trudi_am"])
            self.assertEqual(
                len(list((package / "cells").glob("cell-*.yaml"))), len(points)
            )
            for index, point in enumerate(points):
                self.assertTrue((package / f"intents/cell-{index:03d}.json").is_file())
                record = json.loads(
                    (package / f"records/cell-{index:03d}.json").read_text()
                )
                self.assertEqual(record["resolution"], point.record["resolution"])
            positive = next(i for i, p in enumerate(points) if p.lambda_value != "0")
            candidate = package / f"cells/cell-{positive:03d}.yaml"
            with patch(
                "scaldp.config.default_shared_path",
                return_value=SHARED,
            ):
                # Stairs depth is admitted for action matching (Chris, 2026-10-17,
                # Q2 option A): candidates load, and the package stays unlaunchable.
                loaded = load_action_matching_config(candidate)
            self.assertEqual(loaded["task_id"], "Unitree-Go2-Stairs-G1Cmd-Depth")
            self.assertIn("LAMBDA_SWEEP_LAUNCHABLE='false'", campaign_env)
            self.assertNotIn("CELL_", campaign_env)


class LambdaSweepRefusalTests(unittest.TestCase):
    def test_immutable_package_rejects_mutated_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            package = build_package(
                CAMPAIGNS["trudi_kd"],
                directory,
                container_root="configs/campaigns/lambda_sweep_packages",
            )
            self.assertEqual(
                package,
                build_package(
                    CAMPAIGNS["trudi_kd"],
                    directory,
                    container_root="configs/campaigns/lambda_sweep_packages",
                ),
            )
            (package / "cells/cell-000.yaml").write_text("seed: 99\n")
            with self.assertRaisesRegex(ManifestError, "immutable package"):
                build_package(
                    CAMPAIGNS["trudi_kd"],
                    directory,
                    container_root="configs/campaigns/lambda_sweep_packages",
                )

    def test_am_alias_refuses_actor_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = copy.deepcopy(load_manifest(CAMPAIGNS["trudi_am"]))
            base = yaml.safe_load((REPO_ROOT / manifest["base_config"]).read_text())
            base["network"]["actor_width"] = 256
            (root / "base.yaml").write_text(yaml.safe_dump(base))
            (root / "shared.yaml").write_bytes(SHARED.read_bytes())
            manifest["base_config"] = str(root / "base.yaml")
            source = root / "am.yaml"
            source.write_text(yaml.safe_dump(manifest))
            with self.assertRaisesRegex(ManifestError, "zero-cell reuse is refused"):
                resolve_points(source)

    def test_wrong_guidance_path_duplicate_keys_and_overflow_are_refused(self):
        manifest = copy.deepcopy(load_manifest(CAMPAIGNS["trudi_kd"]))
        manifest["lambda"]["config_path"] = "training.learning_rate"
        with self.assertRaisesRegex(ManifestError, "lambda.config_path"):
            validate_manifest(manifest)
        manifest = copy.deepcopy(load_manifest(CAMPAIGNS["trudi_kd"]))
        manifest["lambda"]["values"] = ["9" * 400]
        with self.assertRaises(ManifestError):
            validate_manifest(manifest)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "duplicate.yaml"
            source.write_text("schema_version: 1\nschema_version: 1\n")
            with self.assertRaisesRegex(ManifestError, "duplicate YAML key"):
                load_manifest(source)

    def test_conditional_gaussian_am_format_uses_its_own_control(self):
        manifest = copy.deepcopy(load_manifest(CAMPAIGNS["trudi_am"]))
        gaussian = load_manifest(CAMPAIGNS["gaussian_kd"])
        manifest.update(
            arm="gaussian_am",
            profile=gaussian["profile"],
            base_config=gaussian["base_config"],
            eval_preflight=gaussian["eval_preflight"],
        )
        manifest["zero_control"].update(
            control_campaign=gaussian["campaign"]["slug"],
            control_manifest=str(CAMPAIGNS["gaussian_kd"]),
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "conditional.yaml"
            source.write_text(yaml.safe_dump(manifest))
            points = resolve_points(source)
            self.assertTrue(all(not point.record["launchable"] for point in points))
            for point in points:
                if point.record["resolution"] == "alias":
                    self.assertEqual(
                        point.record["overrides"]["control_alias"], "gaussian_kd:0"
                    )
            self.assertEqual(
                len(
                    [point for point in points if point.record["resolution"] == "alias"]
                ),
                len(manifest["seeds"]),
            )


class LambdaSweepTaskRegistryProvenanceTests(unittest.TestCase):
    """Ruling 2 (2026-10-14): `task_registry_sha256` receipts hash the implementation.

    R3b `03d1034` left the receipts reading `trudi/tasks.py`, which that move
    turned into a forwarder over `scaldp.tasks`, so they stopped covering the
    task definitions. The hashed path is now `src/scaldp/tasks.py`.
    """

    def test_receipt_path_is_the_task_implementation(self) -> None:
        resolver = REPO_ROOT / "src/scaldp/runs/lambda_sweep.py"
        receipt_values = [
            value
            for node in ast.walk(ast.parse(resolver.read_text()))
            if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value == "task_registry_sha256"
        ]
        self.assertTrue(receipt_values, "missing task registry receipts")
        expected = ast.parse(
            '_sha256_bytes((REPO_ROOT / "src/scaldp/tasks.py").read_bytes())',
            mode="eval",
        ).body
        for value in receipt_values:
            self.assertEqual(ast.dump(value), ast.dump(expected))

    def test_hashed_file_defines_the_registry_not_a_forwarder(self) -> None:
        implementation = REPO_ROOT / "src/scaldp/tasks.py"
        tree = ast.parse(implementation.read_text())
        classes = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
        }
        assigned = {
            target.id
            for node in ast.walk(tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            for target in (
                node.targets if isinstance(node, ast.Assign) else (node.target,)
            )
            if isinstance(target, ast.Name)
        }
        self.assertIn("TaskSpec", classes)
        self.assertIn("TASK_SPECS", assigned)
        reexported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        self.assertNotIn("TaskSpec", reexported)
        self.assertNotIn("TASK_SPECS", reexported)


if __name__ == "__main__":
    unittest.main()
