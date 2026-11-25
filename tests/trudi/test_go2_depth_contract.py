"""Depth analysis profile resolution must use its full observation identity."""

from __future__ import annotations

import tempfile
import json
import unittest
import io
import os
import sys
import shlex
import subprocess
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from scaldp.analysis.manifest_helper import (
    _env_profile_from_config,
    _parse_resolved_config,
)
from scaldp.analysis.registry import ENVIRONMENT_PROFILES
from scaldp.config import (
    NON_G1_TASKS,
    NON_G1_TASK_CONTRACTS,
    ROUTED_MIXED_TASKS,
    EXPLICIT_MIXED_TASKS,
    _validate_shared_blocks,
    load_config,
    validate_config,
)
from scaldp.tasks import TASK_SPECS


TASK_ID = "Unitree-Go2-Rough-G1Cmd-Depth"
ROOT = Path(__file__).resolve().parents[2]
DEPTH_CONTRACT = {
    "task_id": TASK_ID,
    "actor_observation_dim": 47,
    "critic_observation_dim": 1222,
    "action_dim": 12,
    "observation_schema_version": 2,
    "camera_shape": [1, 58, 87],
    "teacher_observation_dim": 5093,
    "teacher_kind": "actor_camera",
    "forward_scan_rays": 961,
}


class DepthAnalysisProfileTests(unittest.TestCase):
    def test_historical_profile_is_retained_and_v2_profile_has_exact_values(self):
        historical = ENVIRONMENT_PROFILES["go2_depth_velocity"]
        self.assertEqual(
            (
                historical.action_dim,
                historical.actor_obs_dim,
                historical.critic_obs_dim,
                historical.terrain_grid,
                historical.terrain_families,
                historical.control_dt,
                historical.observation_contract,
            ),
            (
                12,
                47,
                261,
                (10, 20),
                ("stairs", "slopes", "rough", "waves"),
                0.02,
                "proprio47_depth1x58x87_priv261",
            ),
        )
        profile = ENVIRONMENT_PROFILES["go2_depth_velocity_v2"]
        self.assertEqual(
            (
                profile.action_dim,
                profile.actor_obs_dim,
                profile.critic_obs_dim,
                profile.terrain_grid,
                profile.terrain_families,
                profile.control_dt,
                profile.observation_contract,
            ),
            (
                12,
                47,
                1222,
                (10, 20),
                ("stairs", "slopes", "rough", "waves"),
                0.02,
                "proprio47_depth1x58x87_priv1222_schema2",
            ),
        )

    def test_dims_only_and_incomplete_camera_metadata_fail_closed(self):
        self.assertIsNone(
            _env_profile_from_config(
                {
                    key: DEPTH_CONTRACT[key]
                    for key in (
                        "actor_observation_dim",
                        "critic_observation_dim",
                        "action_dim",
                    )
                }
            )
        )
        for field, value in (
            ("camera_shape", [1, 58, 86]),
            ("teacher_observation_dim", 5094),
            ("critic_observation_dim", 261),
            ("observation_schema_version", 1),
            ("observation_schema_version", True),
        ):
            with self.subTest(field=field):
                config = dict(DEPTH_CONTRACT)
                config[field] = value
                self.assertIsNone(_env_profile_from_config(config))

    def test_resolved_config_preserves_and_resolves_camera_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            (run_dir / "resolved_config.yaml").write_text(
                "task_id: Unitree-Go2-Rough-G1Cmd-Depth\n"
                "contract:\n"
                "  actor_observation_dim: 47\n"
                "  critic_observation_dim: 1222\n"
                "  action_dim: 12\n"
                "  observation_schema_version: 2\n"
                "  camera_shape: [1, 58, 87]\n"
                "  teacher_observation_dim: 5093\n"
                "  teacher_kind: actor_camera\n"
                "  forward_scan_rays: 961\n",
                encoding="utf-8",
            )
            config = _parse_resolved_config(run_dir)
        self.assertEqual(config["camera_shape"], [1, 58, 87])
        self.assertEqual(_env_profile_from_config(config), "go2_depth_velocity_v2")

    def test_schema_2_profile_admits_each_ratified_teacher_input(self):
        base = {
            "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
            "actor_observation_dim": 47,
            "critic_observation_dim": 1222,
            "action_dim": 12,
            "observation_schema_version": 2,
            "camera_shape": [1, 58, 87],
        }
        for teacher_dim in (5093, 388, 234):
            config = {**base, "teacher_observation_dim": teacher_dim}
            self.assertEqual(_env_profile_from_config(config), "go2_depth_velocity_v2", teacher_dim)
        self.assertIsNone(_env_profile_from_config({**base, "teacher_observation_dim": 261}))


class DepthContractTests(unittest.TestCase):
    def _config(self):
        config = load_config(ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml")
        config["task_id"] = TASK_ID
        config["contract"].update(
            {key: value for key, value in DEPTH_CONTRACT.items() if key != "task_id"}
        )
        config["contract"]["control_frequency_hz"] = 50
        config["perception"] = {
            "sensor": "front_depth",
            "near": 0.3,
            "far": 3.0,
            "fovy": 58.0,
            "latency_steps": 7,
            "parent_body": "robot/base_link",
            "pos": [0.350, 0.0, 0.100],
            "quat": [0.6472, 0.2848, -0.2848, -0.6472],
            "storage_dtype": "float32",
            "camera_noise": {
                "kind": "gaussian",
                "units": "normalized",
                "mean": 0.0,
                "std": 0.0115470054,
            },
            "camera_clip": [-0.5, 0.5],
        }
        return config

    def test_exact_task_row_and_additive_views(self):
        spec = TASK_SPECS[TASK_ID]
        self.assertEqual(
            (spec.robot, spec.family, spec.mode, spec.contract),
            ("go2", "mixed", "", (47, 1222, 12)),
        )
        self.assertEqual(
            (
                spec.control_frequency_hz,
                spec.analysis_profile,
                spec.camera_shape,
                spec.teacher_obs_dim,
                spec.actor_transport_dim,
                spec.observation_schema_version,
                spec.teacher_kind,
            ),
            (50, "go2_depth_velocity_v2", (1, 58, 87), 5093, 5093, 2, "actor_camera"),
        )
        self.assertEqual(
            (
                spec.action_term,
                spec.has_terrain_grid,
                spec.has_twist_command,
                spec.eval_lateral_command,
                spec.eval_actor_scan_unoise,
                spec.play_grid,
                spec.train_grid,
            ),
            ("joint_pos", True, True, (0.0, 0.0), None, (5, 5), (10, 20)),
        )
        self.assertEqual(
            {
                key
                for key, row in TASK_SPECS.items()
                if row.camera_shape is not None or row.teacher_obs_dim is not None
            },
            {
                TASK_ID,
                "Unitree-Go2-Stairs-G1Cmd-Depth",
                "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
            },
        )
        self.assertFalse(spec.campaign_task or spec.supports_bridged_eval)
        self.assertTrue(spec.action_matching)
        self.assertNotIn(TASK_ID, NON_G1_TASKS)
        self.assertEqual(NON_G1_TASK_CONTRACTS[TASK_ID], (47, 1222, 12, 50))
        self.assertEqual(
            ROUTED_MIXED_TASKS, ("Unitree-G1-Rough", "Unitree-Go2-Rough-G1Cmd")
        )
        self.assertEqual(EXPLICIT_MIXED_TASKS, (TASK_ID,))

    def test_depth_contract_requires_exact_fields_and_metadata(self):
        _validate_shared_blocks(self._config())
        cases = (
            ("camera_shape", [1, 58, 86]),
            ("teacher_observation_dim", 5094),
            ("actor_observation_dim", 234),
            ("critic_observation_dim", 300),
            ("control_frequency_hz", 49),
            ("observation_schema_version", True),
            ("observation_schema_version", 1),
            ("teacher_kind", "scan"),
            ("forward_scan_rays", 960),
        )
        for key, value in cases:
            with self.subTest(key=key):
                config = self._config()
                config["contract"][key] = value
                with self.assertRaises(ValueError):
                    _validate_shared_blocks(config)
        config = self._config()
        del config["contract"]["camera_shape"]
        with self.assertRaisesRegex(ValueError, "camera_shape"):
            _validate_shared_blocks(config)
        config = self._config()
        config["perception"]["latency_steps"] = 6
        with self.assertRaisesRegex(ValueError, "latency_steps"):
            _validate_shared_blocks(config)
        for key, value in (
            (
                "camera_noise",
                {
                    "kind": "uniform",
                    "units": "normalized",
                    "mean": 0.0,
                    "std": 0.0115470054,
                },
            ),
            (
                "camera_noise",
                {
                    "kind": "gaussian",
                    "units": "metres",
                    "mean": 0.0,
                    "std": 0.0115470054,
                },
            ),
            ("camera_clip", [-0.4, 0.5]),
        ):
            with self.subTest(key=key, value=value):
                config = self._config()
                config["perception"][key] = value
                with self.assertRaises(ValueError):
                    _validate_shared_blocks(config)
        config = self._config()
        config["task_id"] = "Unitree-Go2-Rough-G1Cmd"
        with self.assertRaises(ValueError):
            _validate_shared_blocks(config)


class DepthOverlayTests(unittest.TestCase):
    def test_candidate_overlay_pins_contract_kd_box_and_smoke_budget(self):
        from scaldp.runs.launch_base import (
            CANONICAL_PROFILE,
            depth_smoke_transition_counts,
            load_profile_config,
        )

        # Both historical smoke identities remain unchanged and refused for
        # fresh training; new recipes declare geometry and a separate scan input.
        for name in (
            "candidate_a_go2_depth_smoke.yaml",
            "candidate_a_go2_depth_smoke_schema2.yaml",
        ):
            with (
                self.subTest(historical=name),
                self.assertRaisesRegex(ValueError, "terrain.families"),
            ):
                load_profile_config(ROOT / "configs/trudi" / name, CANONICAL_PROFILE)
        config = load_profile_config(
            ROOT / "configs/trudi/smoke_go2_depth_mixed_trudi_kd.yaml",
            CANONICAL_PROFILE,
        )
        self.assertEqual(config["contract"]["camera_shape"], [1, 58, 87])
        self.assertEqual(
            (
                config["contract"]["actor_observation_dim"],
                config["contract"]["teacher_observation_dim"],
                config["contract"]["observation_schema_version"],
                config["contract"]["teacher_kind"],
            ),
            (47, 388, 2, "fwdscan_actor"),
        )
        self.assertEqual(
            (
                config["perception"]["storage_dtype"],
                config["terrain"]["family_allocation"],
            ),
            ("float32", "uniform"),
        )
        record = json.loads(
            (ROOT / "configs/action-boxes/go2-fwdscan-v1.json").read_text()
        )
        self.assertEqual(config["diffusion"]["action_bounds"], record["action_bounds"])
        self.assertEqual(
            depth_smoke_transition_counts(config, [16], None),
            {16: 384},
        )
        config["training"]["total_transitions"] = 100_000_000
        with self.assertRaises(SystemExit):
            depth_smoke_transition_counts(config, [16], None)


class DepthLauncherFormatTests(unittest.TestCase):
    def test_real_smoke_campaign_overrides_checkpoint_cadence_before_preflight(self):
        from scaldp.runs import launch_base as launcher

        campaign = ROOT / "containers/kit/campaigns/2026-10-17-go2-depth-final-smoke.env"
        fields = subprocess.check_output(
            ["bash", "-c", 'source "$1"; printf "%s\\n" "$TASK" "$ARGS" "$CELL_0_CONFIG" "$CELL_0_PROFILE" "$CELL_1_CONFIG" "$CELL_1_PROFILE"', "campaign", str(campaign)],
            env={**os.environ, "NUM_ENVS": "2048", "PARTITION": "gpu_h100_short", "TIME": "00:30:00"},
            text=True,
        ).splitlines()

        class CapturedPreflight(Exception):
            pass

        for index in (2, 4):
            captured = {}
            def capture(config, **kwargs):
                captured.update(config["training"])
                raise CapturedPreflight
            args = ["train_trudi_mjlab.py", fields[0], "--config", str(ROOT / fields[index]),
                    "--profile", fields[index + 1], "--num-envs", "2048", "--dry-run", *shlex.split(fields[1])]
            with self.subTest(profile=fields[index + 1]), patch.object(sys, "argv", args), patch.object(
                launcher, "prepare_trudi", side_effect=capture
            ), patch.object(launcher, "install_stop_handler"), patch.object(
                launcher, "build_training_env", side_effect=AssertionError("simulation started")
            ), self.assertRaises(CapturedPreflight):
                launcher.main()
            self.assertEqual(captured["total_transitions"], 2048 * 24)
            self.assertEqual(captured["checkpoint_interval_transitions"], 2048 * 8)
            self.assertEqual(captured["evaluation_interval_transitions"], 2048 * 8)

    def test_checkpoint_override_requires_a_positive_transition_count(self):
        from scaldp.runs.launch_base import parser
        for value in ("0", "-1"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                parser().parse_args([TASK_ID, "--checkpoint-interval-transitions", value])

    def test_config_format_dispatch_and_depth_dry_run_are_side_effect_free(self):
        from scaldp.runs import launch_base as launcher

        depth = launcher.load_profile_config(
            ROOT / "configs/trudi/smoke_go2_depth_mixed_trudi_kd.yaml",
            launcher.CANONICAL_PROFILE,
        )
        flat = launcher.load_profile_config(
            ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml",
            launcher.CANONICAL_PROFILE,
        )
        forward = {**flat, "algorithm_profile": launcher.FORWARD_PROFILE}
        self.assertEqual(
            [launcher.checkpoint_format_for_config(c) for c in (depth, flat, forward)],
            [5, 3, 4],
        )
        # Preserve the dry-run proof with explicitly historical selected weights.
        # The live forward recipe must refuse until its separate bundle exists.
        depth["contract"].update(teacher_kind="scan_actor", teacher_observation_dim=234)
        depth["guided_distillation"]["teacher"].update(
            manifest="configs/go2_teachers/artifacts.json", observation_dim=234)
        with tempfile.TemporaryDirectory() as tmp:
            historical_source = Path(tmp) / "historical.yaml"
            (Path(tmp) / "shared.yaml").write_bytes((ROOT / "configs/trudi/shared.yaml").read_bytes())
            historical_source.write_text(yaml.safe_dump(depth))
            args = [
                "train_trudi_mjlab.py",
                TASK_ID,
                "--config",
                str(historical_source),
                "--dry-run",
                "--num-envs",
                "1024",
                "--run-dir",
                "/tmp/cw23-dry-run",
            ]
            output = io.StringIO()
            with (
                patch.dict(os.environ),
                patch.object(sys, "argv", args),
                patch.object(
                    launcher,
                    "build_training_env",
                    side_effect=AssertionError("simulation started"),
                ),
                redirect_stdout(output),
            ):
                os.environ.pop("RUN_ALGO", None)
                launcher.main()
            document = yaml.safe_load(output.getvalue().split("\n", 1)[1])
            self.assertIn("trudi-base", document["run_name"])
            self.assertNotIn("ctrudi", document["run_name"])
            self.assertEqual(
                (
                    document["checkpoint_format"],
                    document["task"],
                    document["camera_shape"],
                    document["teacher_observation_dim"],
                    document["requested_transitions"],
                ),
                (5, TASK_ID, [1, 58, 87], 234, 384),
            )
            self.assertEqual(document["represented_transitions"], {1024: 8192})
            self.assertTrue(
                all(
                    Path(row["path"]).is_absolute()
                    for row in document["teacher_experts"].values()
                )
            )

    def test_pending_forward_dry_run_refuses_before_environment_construction(self):
        from scaldp.runs import launch_base as launcher
        from scaldp.supervision.manifests import ManifestError
        args = ["train_trudi_mjlab.py", TASK_ID, "--config",
                str(ROOT / "configs/trudi/smoke_go2_depth_mixed_trudi_kd.yaml"),
                "--dry-run", "--num-envs", "16"]
        config = launcher.load_profile_config(args[3], launcher.CANONICAL_PROFILE)
        with tempfile.TemporaryDirectory() as directory:
            pending = json.loads(
                (ROOT / "configs/go2_teachers/fwdscan/artifacts.json").read_text()
            )
            pending["status"]["state"] = "pending_selection"
            pending["specialists"] = {}
            manifest = Path(directory) / "pending.json"
            manifest.write_text(json.dumps(pending))
            config["guided_distillation"]["teacher"]["manifest"] = str(manifest)
            config["teacher_manifest"] = str(manifest)
            with patch.object(sys, "argv", args), patch.object(
                launcher, "load_profile_config", return_value=config
            ), patch.object(
                launcher, "build_training_env", side_effect=AssertionError("simulation started")
            ), self.assertRaisesRegex(ManifestError, "selection pending"):
                launcher.main()



if __name__ == "__main__":
    unittest.main()
