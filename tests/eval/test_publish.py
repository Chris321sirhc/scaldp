"""Publication/naming joins use logger doubles; no W&B writes."""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import yaml
from scaldp.eval.publish import _condition_terrain, naming, policy_family, native_join, publish
from scaldp.eval.cli import export_campaign
from scaldp.eval.spec import load_spec, load_suite, expand_cells
from scaldp.eval.interfaces import PolicyDescription
from scaldp.runs.naming import parse_name, transitions_token
from .test_core_spec import write_pair


class PublishTests(unittest.TestCase):
    def test_smoke_naming_carries_launcher_identity(self):
        with tempfile.TemporaryDirectory() as td:
            s = load_spec(write_pair(td))
            c = expand_cells(s, load_suite(s.suite.path))[0]
        env = {
            "RUN_CAMPAIGN": "2026-10-09-eval-smoke",
            "RUN_SITE": "kit",
            "RUN_PURPOSE": "smoke",
        }
        with patch.dict(os.environ, env, clear=True):
            n = naming(c, uid="job123-0")
        self.assertEqual(n["campaign"], "2026-10-09-eval-smoke")
        self.assertEqual(n["site"], "kit")
        self.assertEqual(n["purpose"], "smoke")
        self.assertEqual(n["uid"], "job123-0-t100-r0")
        self.assertIn("eval.smoke.", n["name"])
        self.assertTrue(n["name"].endswith("-s0-job123-0-t100-r0"), n["name"])
        for tag in ("campaign:2026-10-09-eval-smoke", "site:kit", "purpose:smoke"):
            self.assertIn(tag, n["tags"])

    def test_run_identity_precedence_and_kisski_site(self):
        with tempfile.TemporaryDirectory() as td:
            s = load_spec(write_pair(td))
            c = expand_cells(s, load_suite(s.suite.path))[0]
        env = {
            "RUN_CAMPAIGN": "run-campaign",
            "CAMPAIGN": "legacy-campaign",
            "RUN_SITE": "kisski",
            "SITE": "kit",
            "RUN_PURPOSE": "probe",
        }
        with patch.dict(os.environ, env, clear=True):
            n = naming(c, uid="job123-0")
        self.assertEqual(
            (n["campaign"], n["site"], n["purpose"]),
            ("run-campaign", "kisski", "probe"),
        )
        self.assertIn("campaign:run-campaign", n["tags"])
        self.assertIn("site:kisski", n["tags"])
        self.assertNotIn("campaign:legacy-campaign", n["tags"])

    def test_empty_identity_ignores_launcher_selectors(self):
        with tempfile.TemporaryDirectory() as td:
            s = load_spec(write_pair(td))
            c = expand_cells(s, load_suite(s.suite.path))[0]
        with patch.dict(
            os.environ,
            {
                "CAMPAIGN": "legacy-campaign",
                "SITE": "kisski",
                "RUN_CAMPAIGN": "",
                "RUN_SITE": "",
                "RUN_PURPOSE": "",
            },
            clear=True,
        ):
            n = naming(c, uid="job123-0")
        self.assertEqual((n["campaign"], n["site"], n["purpose"]), ("", "", ""))
        self.assertFalse(
            any(tag.startswith(("campaign:", "site:", "purpose:")) for tag in n["tags"])
        )

    def test_production_naming_stays_byte_identical_without_purpose(self):
        with tempfile.TemporaryDirectory() as td:
            s = load_spec(write_pair(td))
            c = expand_cells(s, load_suite(s.suite.path))[0]
        with patch.dict(os.environ, {}, clear=True):
            n = naming(c, uid="job123-0")
        # The purpose-less production shape is unchanged; the uid carries the
        # cell's checkpoint point and stratified row (EF7 run-naming fix).
        self.assertEqual(
            n["name"],
            "go2-depth.g1cmd.eval.ppo-stairs-uniformnoise-s0-job123-0-t100-r0",
        )
        self.assertEqual(n["campaign"], "")
        self.assertEqual(n["site"], "")
        self.assertEqual(n["purpose"], "")
        self.assertFalse(
            any(tag.startswith(("campaign:", "site:", "purpose:")) for tag in n["tags"])
        )

    def test_campaign_export_forwards_naming_environment(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_pair(td)
            s = load_spec(path)
            cells = expand_cells(s, load_suite(s.suite.path))[:1]
            exported = export_campaign(
                s,
                cells,
                campaign="2026-10-09-eval-smoke",
                purpose="smoke",
                spec_path=str(path),
                output=str(Path(td) / "out"),
                device="cpu",
                runtime_evidence=str(Path(td) / "runtime.json"),
            )
        self.assertIn("export RUN_CAMPAIGN=2026-10-09-eval-smoke", exported)
        self.assertIn("export RUN_PURPOSE=smoke", exported)
        self.assertIn('export RUN_SITE="${RUN_SITE:-${SITE:-kit}}"', exported)

    def test_campaign_export_takes_the_callers_purpose_and_refuses_a_missing_one(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            path = write_pair(td)
            s = load_spec(path)
            cells = expand_cells(s, load_suite(s.suite.path))[:1]
            common = dict(
                spec_path=str(path),
                output=str(Path(td) / "out"),
                device="cpu",
                runtime_evidence=str(Path(td) / "runtime.json"),
            )
            exported = export_campaign(
                s,
                cells,
                campaign="2026-10-16-depth-final",
                purpose="final",
                **common,
            )
            self.assertIn("export RUN_PURPOSE=final", exported)
            self.assertNotIn("RUN_PURPOSE=smoke", exported)
            with self.assertRaisesRegex(ValueError, "explicit purpose"):
                export_campaign(
                    s, cells, campaign="2026-10-16-depth-final", purpose="", **common
                )

    def test_new_base_profile_group_and_action_matching_family(self):
        with tempfile.TemporaryDirectory() as td:
            s = load_spec(write_pair(td))
            c = expand_cells(s, load_suite(s.suite.path))[-1]
        c = replace(c, policy=replace(c.policy, loader="ctrudi"))
        p = PolicyDescription(
            c.policy.id,
            "go2",
            c.policy.provenance["training_task_id"],
            "scan",
            {},
            {},
            50,
            (),
            {"profile": "canonical_reverse_base", "training_mode": None},
            {},
            "ode",
            {},
        )
        n = naming(c, p, uid="job123-0")
        self.assertIn("eval.trudi-base-", n["name"])
        self.assertNotIn("ctrudi", n["name"])
        self.assertEqual(
            n["group"], "canonical_reverse_base-trudi-base-stairs-uniformnoise"
        )
        self.assertEqual(n["job_type"], "eval")
        p = replace(
            p,
            architecture={
                "profile": "canonical_reverse_base",
                "training_mode": "action_matching",
            },
        )
        self.assertEqual(naming(c, p)["algorithm"], "trudi-action-matching")
        self.assertIsNone(naming(c)["algorithm"])

    def test_family_uses_loaded_markers_refuses_unknown(self):
        self.assertEqual(policy_family("go2_depth_dagger", {}), "dagger")
        with self.assertRaises(ValueError):
            policy_family("ctrudi", {})
        with self.assertRaises(ValueError):
            policy_family(
                "ctrudi",
                {"training_mode": "unknown", "profile": "canonical_reverse_base"},
            )


def write_grid_pair(root):
    """A final-suite-shaped pair: mixed and stairs conditions of one task id.

    Modeled on eval/configs/suites/go2-depth-final-v1.yaml, so the suite's
    terrain recipes (families) differ while every observation profile keeps the
    one mixed training task id -- exactly the grid the EF7 review flagged.
    """
    root = Path(root)
    suite = {
        "schema": "eval-suite/v1",
        "id": "grid-naming-test-v1",
        "conditions": {
            name: {
                "robot": "go2",
                "factory_profile": "go2-g1cmd-mixed-v1",
                "observation_profiles": {
                    "depth": {
                        "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
                        "schema": 2,
                    }
                },
                "protocol": "mixed_grid_v1" if name == "mixed" else "terrain_subset_v1",
                "terrain": {
                    "families": ["stairs", "slopes", "rough", "waves"]
                    if name == "mixed"
                    else [name],
                    "num_rows": 10,
                    "num_cols": 20,
                    "difficulty_range": [0.0, 1.0],
                    "family_allocation": "uniform",
                    "restrict_to_teacher_subterrains": True,
                }
                if name == "mixed"
                else {"families": [name]},
                "rows": [0, 3, 6, 9],
                "episodes_per_row": 2,
                "batch_envs": 2,
                "control_hz": 50,
                "horizon_steps": 10,
                "scoring_reward": "native_go2_g1cmd_v1",
                "level_promotion": False,
                "terrain_seed": 0,
                "command_seed": 0,
                "sensor_seed": 0,
                "actor_seed": 0,
                "inclusion": "all_episodes",
                "row_weights": "equal",
                "metrics": ["task_return_v1", "survival_v1"],
            }
            for name in ("mixed", "stairs")
        },
        "comparison_rules": {},
    }
    (root / "suite.yaml").write_text(yaml.safe_dump(suite))
    (root / "evidence.json").write_text("{}")
    (root / "depth.empty").write_bytes(b"")
    spec = {
        "schema": "eval-spec/v1",
        "id": "grid-naming-test",
        "suite": {
            "path": "suite.yaml",
            "sha256": hashlib.sha256((root / "suite.yaml").read_bytes()).hexdigest(),
        },
        "policies": {
            "student": {
                "loader": "go2_depth_trudi",
                "observation_profile": "depth",
                "checkpoint": {"path": "depth.empty", "sha256": "1" * 64},
                "sampling": "ode",
                "provenance": {
                    "training_task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
                    "training_seed": 0,
                    "transitions": 150_000_000,
                    "source": {
                        "path": "evidence.json",
                        "sha256": hashlib.sha256(b"{}").hexdigest(),
                    },
                },
            }
        },
        "cells": [{"policies": ["student"], "conditions": ["mixed", "stairs"]}],
        "comparisons": [],
        "runtime": {
            "parent_commit": "0" * 40,
            "env_commit": "0" * 40,
            "image_digest": "sha256:" + "0" * 64,
        },
        "publication": {"mode": "disk_only"},
    }
    (root / "pair.yaml").write_text(yaml.safe_dump(spec))
    return root / "pair.yaml"


def grid_cells_and_description():
    """One loaded final-suite-shaped grid: its cells and a depth description.

    The caller owns the returned temporary directory and must keep it alive
    while the cells are in use.
    """
    td = tempfile.TemporaryDirectory()
    s = load_spec(write_grid_pair(td.name))
    cells = expand_cells(s, load_suite(s.suite.path))
    description = PolicyDescription(
        "student",
        "go2",
        "Unitree-Go2-Rough-G1Cmd-Depth",
        "depth",
        {},
        {},
        50,
        (),
        {"profile": "canonical_reverse_base"},
        {},
        "ode",
        {},
    )
    return cells, description, td


class GridNamingTests(unittest.TestCase):
    """EF7 run-naming fix: real condition terrain, checkpoint-proof uid."""

    def _grid(self):
        cells, description, td = grid_cells_and_description()
        self.addCleanup(td.cleanup)
        return cells, description

    def test_terrain_token_is_the_cells_real_condition_not_the_training_world(self):
        cells, description = self._grid()
        terrain_by_condition = {}
        with patch.dict(os.environ, {}, clear=True):
            for cell in cells:
                n = naming(cell, description, uid="job7783281")
                terrain_by_condition.setdefault(cell.condition.id, n["name"])
        self.assertEqual(
            terrain_by_condition["mixed"],
            "go2-depth.g1cmd.eval.trudi-base-mixed-uniformnoise-s0"
            "-job7783281-t150M-r0",
        )
        self.assertEqual(
            terrain_by_condition["stairs"],
            "go2-depth.g1cmd.eval.trudi-base-stairs-uniformnoise-s0"
            "-job7783281-t150M-r0",
        )

    def test_every_cell_of_one_grid_gets_a_distinct_conforming_name(self):
        cells, description = self._grid()
        with patch.dict(os.environ, {}, clear=True):
            names = [naming(c, description, uid="job7783281")["name"] for c in cells]
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertIsNotNone(parse_name(name), name)

    def test_checkpoint_uid_tokens_and_idempotent_reuse(self):
        self.assertEqual(transitions_token(128), "128")
        self.assertEqual(transitions_token(150_000_000), "150M")
        self.assertEqual(transitions_token(1_000_000), "1M")
        with self.assertRaises(ValueError):
            transitions_token(0)
        cells, description = self._grid()
        with patch.dict(os.environ, {}, clear=True):
            once = naming(cells[0], description, uid="job7783281")
            twice = naming(cells[0], description, uid=once["uid"])
        self.assertEqual(once["name"], twice["name"])
        self.assertEqual(once, twice)

    def test_non_smoke_purpose_refuses_an_empty_campaign(self):
        cells, description = self._grid()
        with patch.dict(
            os.environ, {"RUN_PURPOSE": "final", "RUN_CAMPAIGN": ""}, clear=True
        ):
            with self.assertRaisesRegex(ValueError, "requires a campaign"):
                naming(cells[0], description, uid="job7783281")
        with patch.dict(
            os.environ,
            {"RUN_PURPOSE": "final", "RUN_CAMPAIGN": "2026-10-16-depth-final"},
            clear=True,
        ):
            n = naming(cells[0], description, uid="job7783281")
        self.assertEqual(n["purpose"], "final")
        self.assertIn("campaign:2026-10-16-depth-final", n["tags"])
        # Smoke stays the one exempt purpose: no campaign, no refusal.
        with patch.dict(os.environ, {"RUN_PURPOSE": "smoke"}, clear=True):
            self.assertEqual(
                naming(cells[0], description, uid="job7783281")["purpose"], "smoke"
            )

    def test_native_frozen_join_preserves_actual_eval_id(self):
        report = native_join({"step": 100, "seed": 0}, "actual-eval-id", "source-id")
        self.assertEqual(report["wandb_run"], report["wandb_run_id"])
        self.assertEqual(report["evaluation_wandb_run_id"], "actual-eval-id")
        self.assertEqual(report["source_wandb_run_id"], "source-id")

    def test_cross_fingerprint_and_incomplete_refused_before_logger_use(self):
        logger = Mock()
        r = {
            "state": "complete",
            "episodes": 2,
            "requested_count": 2,
            "condition_fingerprint": "same",
            "return_mean": 1,
        }
        for kwargs in (
            {"comparison_fingerprints": ["scan", "depth"]},
            {"comparison_fingerprints": [None, None]},
        ):
            with self.assertRaisesRegex(ValueError, "cross-fingerprint"):
                publish(r, logger, namespace="stratified/row_0", step=100, **kwargs)
        with self.assertRaises(ValueError):
            publish(
                {**r, "state": "failed"}, logger, namespace="stratified/row_0", step=100
            )
        self.assertEqual(logger.mock_calls, [])

    def test_explicit_publication_reuses_existing_row_prefix_and_metadata(self):
        logger = Mock()
        logger.run_id = "eval-id"
        r = {
            "state": "complete",
            "episodes": 2,
            "requested_count": 2,
            "condition_fingerprint": "same",
            "return_mean": 1.0,
            "return_std": 0.0,
            "episode_length_mean": 2.0,
            "terminated_fraction": 0.0,
            "velocity_tracking_error_mean": None,
            "velocity_tracking_error_yaw_mean": None,
            "fall_rate": None,
            "transitions": 100,
            "condition_identity": {"condition": "stratified"},
        }
        result = publish(
            r,
            logger,
            namespace="stratified/row_0",
            step=100,
            comparison_fingerprints=["same", "same"],
        )
        self.assertEqual(result["wandb_run"], "eval-id")
        self.assertEqual(logger.log.call_args.kwargs["prefix"], "eval/stratified/row_0")
        self.assertEqual(
            logger.note.call_args.args[0], "evaluation_conditions/stratified/row_0"
        )

    def test_depth_naming_profile_separate_from_loaded_algorithm_profile(self):
        with tempfile.TemporaryDirectory() as td:
            s = load_spec(write_pair(td))
            c = expand_cells(s, load_suite(s.suite.path))[0]
        self.assertEqual(naming(c)["group"], "go2-depth-ppo-stairs-uniformnoise")
        self.assertIn("profile:go2-depth", naming(c)["tags"])
        p = PolicyDescription(
            c.policy.id,
            "go2",
            c.policy.provenance["training_task_id"],
            "depth",
            {},
            {},
            50,
            (),
            {"class": "CNNModel"},
            {},
            "deterministic_mean",
            {},
        )
        self.assertEqual(naming(c, p)["group"], "go2-depth-ppo-stairs-uniformnoise")
        c = replace(c, policy=replace(c.policy, loader="go2_depth_trudi"))
        p = replace(p, architecture={"profile": "canonical_reverse_base"})
        n = naming(c, p)
        self.assertEqual(n["group"], "go2-depth-trudi-base-stairs-uniformnoise")
        self.assertEqual(n["algorithm_profile"], "canonical_reverse_base")
        self.assertEqual(n["profile"], "go2-depth")
        self.assertIn("profile:go2-depth", n["tags"])


class NoslopesTerrainTokenTests(unittest.TestCase):
    """H-R3: the mixed grid without slopes names mixed-noslopes; the rest refuse."""

    def _condition(self, families):
        return Mock(terrain={} if families is None else {"families": families})

    def test_token_map_over_the_mixed_grid(self):
        self.assertEqual(_condition_terrain("Unitree-Go2-Rough-G1Cmd-Depth", self._condition(None)), "mixed")
        self.assertEqual(
            _condition_terrain("t", self._condition(["stairs", "slopes", "rough", "waves"])),
            "mixed",
        )
        self.assertEqual(
            _condition_terrain("t", self._condition(["stairs", "rough", "waves"])),
            "mixed-noslopes",
        )
        self.assertEqual(_condition_terrain("t", self._condition(["waves"])), "waves")

    def test_every_other_subset_still_fails_loudly(self):
        for subset in (["stairs", "slopes"], ["rough", "waves"], ["slopes", "rough", "waves"]):
            with self.subTest(subset=subset), self.assertRaisesRegex(
                ValueError, "no terrain token"
            ):
                _condition_terrain("t", self._condition(subset))

    def test_noslopes_cell_renders_a_conforming_grid_name(self):
        cells, description, td = grid_cells_and_description()
        self.addCleanup(td.cleanup)
        noslopes = replace(
            cells[0],
            condition=replace(
                cells[0].condition,
                id="mixed-noslopes",
                terrain={"families": ["stairs", "rough", "waves"]},
            ),
        )
        with patch.dict(os.environ, {}, clear=True):
            n = naming(noslopes, description, uid="job7783281")
        self.assertEqual(
            n["name"],
            "go2-depth.g1cmd.eval.trudi-base-mixed-noslopes-uniformnoise-s0"
            "-job7783281-t150M-r0",
        )
        self.assertEqual(n["group"], "go2-depth-trudi-base-mixed-noslopes-uniformnoise")
        self.assertIsNotNone(parse_name(n["name"]), n["name"])
