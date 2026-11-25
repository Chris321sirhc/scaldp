"""Pinned control protocol derivation and camera-aware depth row identities."""

import copy
import tempfile
import unittest
import yaml

from tests.scripts.test_eval_routed_stratified_args import load_script
from scaldp.config import load_config
from scaldp.training_eval.legacy_identity import condition_fingerprint
from scaldp.supervision.guided_kd import resolve_guided_config


class DepthProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_script()
        cls.source = load_config(
            cls.m.REPO_ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml"
        )
        resolve_guided_config(cls.source, None, cls.m.REPO_ROOT)
        cls.source["evaluation"] = {
            "episodes": 100,
            "max_episode_steps": 1000,
            "command_seed": 0,
            "terrain_seed": 0,
            "sampler": "ode",
            "fail_on_non_finite": True,
            "conditions": [],
        }
        from scaldp.training_eval.depth_adapters import (
            load_historical_depth_eval_config,
        )

        cls.depth_path = (
            cls.m.REPO_ROOT / "configs/trudi/candidate_a_go2_depth_smoke.yaml"
        )
        cls.depth = load_historical_depth_eval_config(cls.depth_path)
        cls.stairs_depth = load_config(
            cls.m.REPO_ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml"
        )
        cls.stairs_depth.update(
            task_id=cls.m.STAIRS_DEPTH_TASK, terrain_family="stairs"
        )

    def test_historical_reader_preserves_identity_and_training_stays_schema2(self):
        from scaldp.runs.launch_base import CANONICAL_PROFILE, load_profile_config
        from scaldp.training_eval.depth_adapters import (
            depth_policy_schema,
            load_historical_depth_eval_config,
        )

        loaded = load_historical_depth_eval_config(self.depth_path)
        self.assertEqual(
            (
                loaded["contract"]["observation_schema_version"],
                loaded["contract"]["critic_observation_dim"],
            ),
            (1, 261),
        )
        self.assertEqual(loaded["contract"], self.depth["contract"])
        self.assertEqual(loaded["perception"], self.depth["perception"])
        self.assertEqual(depth_policy_schema(loaded), depth_policy_schema(self.depth))
        for reader in (
            load_config,
            lambda path: load_profile_config(path, CANONICAL_PROFILE),
        ):
            with self.assertRaises(ValueError):
                reader(self.depth_path)
        schema2 = load_config(
            self.m.REPO_ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml"
        )
        self.assertEqual(schema2["contract"]["observation_schema_version"], 2)

    def test_historical_reader_and_derivation_reject_mutation_table(self):
        from scaldp.training_eval.depth_adapters import validate_depth_eval_config

        def delete(block, field):
            return lambda c: c[block].pop(field)

        changes = (
            ("missing task", lambda c: c.pop("task_id")),
            ("wrong task", lambda c: c.update(task_id="wrong")),
            (
                "stairs relabel",
                lambda c: c.update(task_id="Unitree-Go2-Stairs-G1Cmd-Depth"),
            ),
            ("missing schema", delete("contract", "observation_schema_version")),
            (
                "boolean schema",
                lambda c: c["contract"].update(observation_schema_version=True),
            ),
            ("schema2", lambda c: c["contract"].update(observation_schema_version=2)),
            (
                "unknown schema",
                lambda c: c["contract"].update(observation_schema_version=3),
            ),
            ("critic", lambda c: c["contract"].update(critic_observation_dim=1222)),
            (
                "teacher width",
                lambda c: c["contract"].update(teacher_observation_dim=5093),
            ),
            ("camera shape", lambda c: c["contract"].update(camera_shape=[1, 58, 86])),
            ("perception omission", delete("perception", "pos")),
            ("latency", lambda c: c["perception"].update(latency_steps=8)),
            (
                "teacher kind",
                lambda c: c["contract"].update(teacher_kind="actor_camera"),
            ),
            ("forward rays", lambda c: c["contract"].update(forward_scan_rays=961)),
            ("camera noise", lambda c: c["perception"].update(camera_noise={})),
            ("camera clip", lambda c: c["perception"].update(camera_clip=[-0.5, 0.5])),
            (
                "joint permutation",
                lambda c: c["guided_distillation"]["teacher"].update(
                    joint_order=list(
                        reversed(c["guided_distillation"]["teacher"]["joint_order"])
                    )
                ),
            ),
            (
                "action scale",
                lambda c: c["guided_distillation"]["teacher"][
                    "action_scale"
                ].__setitem__(0, 2.0),
            ),
            (
                "action offset",
                lambda c: c["guided_distillation"]["teacher"][
                    "action_offset"
                ].__setitem__(0, 2.0),
            ),
            (
                "action term",
                lambda c: c["guided_distillation"]["teacher"].update(
                    action_term="wrong"
                ),
            ),
            ("scalar bounds", lambda c: c["diffusion"].update(action_bounds=1.0)),
            ("bounds width", lambda c: c["diffusion"]["action_bounds"]["c"].pop()),
            (
                "nonpositive width",
                lambda c: c["diffusion"]["action_bounds"]["c"].__setitem__(0, 0.0),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = __import__("pathlib").Path(directory) / "invalid.yaml"
            for label, change in changes:
                invalid = copy.deepcopy(self.depth)
                change(invalid)
                with self.subTest(change=label), self.assertRaises(ValueError):
                    validate_depth_eval_config(invalid)
                with self.subTest(derive=label), self.assertRaises(ValueError):
                    self.derive(depth=invalid)
                path.write_text(yaml.safe_dump(invalid), encoding="utf-8")
                with self.subTest(reader=label), self.assertRaises(ValueError):
                    from scaldp.training_eval.depth_adapters import (
                        load_historical_depth_eval_config,
                    )

                    load_historical_depth_eval_config(
                        path, self.m.REPO_ROOT / "configs/trudi/shared.yaml"
                    )

    def derive(self, **overrides):
        args = dict(
            source=self.source,
            source_sha256=self.m.DEPTH_PROTOCOL_SOURCE_SHA256,
            task=self.m.DEPTH_TASK,
            depth=self.depth,
        )
        return self.m.derive_depth_protocol(**(args | overrides))

    def derive_stairs(self, **overrides):
        args = dict(
            source=self.source,
            source_sha256=self.m.DEPTH_PROTOCOL_SOURCE_SHA256,
            task=self.m.STAIRS_DEPTH_TASK,
            depth=self.stairs_depth,
        )
        return self.m.derive_depth_protocol(**(args | overrides))

    def test_stairs_materializes_single_family_schema2_without_teacher_identity(self):
        source, depth = copy.deepcopy(self.source), copy.deepcopy(self.stairs_depth)
        config = self.derive_stairs()
        self.assertEqual(
            (config["task_id"], config["terrain_family"]),
            (self.m.STAIRS_DEPTH_TASK, "stairs"),
        )
        self.assertEqual(
            (
                config["contract"]["critic_observation_dim"],
                config["contract"]["observation_schema_version"],
                config["contract"]["forward_scan_rays"],
            ),
            (1222, 2, 961),
        )
        self.assertEqual(config["perception"]["camera_noise"]["std"], 0.0115470054)
        self.assertEqual(config["perception"]["camera_clip"], [-0.5, 0.5])
        self.assertEqual(
            (
                config["terrain"]["family"],
                config["terrain"]["num_rows"],
                config["terrain"]["num_cols"],
            ),
            ("stairs", 10, 20),
        )
        self.assertEqual(
            config["stratified_protocol"],
            {"rows": [0, 3, 6, 9], "episodes_per_row": 200, "sampler": "ode"},
        )
        self.assertEqual(
            config["depth_protocol_source"],
            {"checkpoint_sha256": self.m.DEPTH_PROTOCOL_SOURCE_SHA256},
        )
        self.assertNotIn("families", config["guided_distillation"]["teacher"])
        self.assertNotIn("experts", config["guided_distillation"]["teacher"])
        digest = self.m.protocol_digest(config)
        self.assertEqual(len(digest), 64)
        self.assertEqual(self.source, source)
        self.assertEqual(self.stairs_depth, depth)
        config["terrain"]["num_rows"] = 99
        config["perception"]["pos"][0] = 99
        self.assertEqual(self.derive_stairs()["terrain"]["num_rows"], 10)
        self.assertEqual(self.stairs_depth["perception"]["pos"], [0.35, 0.0, 0.1])

    def test_stairs_identity_binds_source_task_noise_scan_and_scoring_protocol_only(
        self,
    ):
        config = self.derive_stairs()
        report = {
            "condition_identity": {
                "task_id": self.m.STAIRS_DEPTH_TASK,
                "sampler": "ode",
                "episodes": 200,
                "condition": "stairs_stratified_v2",
            }
        }
        base = self.m.stamp_depth_condition(report, config)["condition_fingerprint"]
        rough_report = {
            "condition_identity": {
                "task_id": self.m.DEPTH_TASK,
                "sampler": "ode",
                "episodes": 200,
                "condition": "routed_stratified_v2",
            }
        }
        self.assertNotEqual(
            self.m.stamp_depth_condition(rough_report, self.derive())[
                "condition_fingerprint"
            ],
            base,
        )
        for change in (
            lambda c: c["perception"].update(camera_noise={"std": 0.0}),
            lambda c: c["contract"].update(forward_scan_rays=960),
            lambda c: c["depth_protocol_source"].update(checkpoint_sha256="f" * 64),
            lambda c: c["evaluation"].update(command_seed=9),
            lambda c: c["stratified_protocol"].update(rows=[0, 9]),
            lambda c: c["depth_action"]["joint_order"].reverse(),
        ):
            variant = copy.deepcopy(config)
            change(variant)
            self.assertNotEqual(
                self.m.stamp_depth_condition(report, variant)["condition_fingerprint"],
                base,
            )
        variant = copy.deepcopy(config)
        variant["guided_distillation"]["lambda"] = 0.9
        variant["guided_distillation"]["teacher"]["families"] = ["waves"]
        variant["guided_distillation"]["teacher"]["experts"] = {
            "waves": {"sha256": "a" * 64}
        }
        self.assertEqual(
            self.m.protocol_digest(variant), self.m.protocol_digest(config)
        )
        self.assertEqual(
            self.m.stamp_depth_condition(report, variant)["condition_fingerprint"], base
        )

    def test_stairs_rejects_schema1_or_incomplete_protocol_metadata(self):
        from scaldp.training_eval.depth_adapters import validate_depth_eval_config

        for change in (
            lambda c: c["contract"].update(observation_schema_version=1),
            lambda c: c["contract"].pop("forward_scan_rays"),
            lambda c: c["perception"].pop("camera_noise"),
        ):
            invalid = copy.deepcopy(self.stairs_depth)
            change(invalid)
            with self.assertRaises(ValueError):
                validate_depth_eval_config(invalid)
            with self.assertRaises(ValueError):
                self.derive_stairs(depth=invalid)
        invalid = copy.deepcopy(self.stairs_depth)
        invalid["terrain_family"] = "mixed"
        with self.assertRaises(ValueError):
            self.derive_stairs(depth=invalid)

    def test_pinned_digests_preservation_and_independent_copies(self):
        before = copy.deepcopy(self.source)
        config = self.derive()
        self.assertEqual(
            self.m.protocol_digest(self.source), self.m.STATE_PROTOCOL_DIGEST
        )
        self.assertEqual(
            self.m.protocol_digest(config),
            "89a61911e147534b5f44d97a27ea6aae07bec985abae4d672ad0afa95f86196a",
        )
        for key in (
            "terrain",
            "evaluation",
            "rewards",
            "diffusion",
            "guided_distillation",
        ):
            self.assertEqual(config[key], before[key])
        self.assertEqual(
            config["depth_protocol_source"]["checkpoint_sha256"],
            self.m.DEPTH_PROTOCOL_SOURCE_SHA256,
        )
        args = self.m.build_parser().parse_args(
            [self.m.DEPTH_TASK, "--policy", "ppo", "--output", "out.json"]
        )
        self.assertEqual(
            (args.rows, args.episodes, args.sampler), ([0, 3, 6, 9], 200, "ode")
        )
        config["terrain"]["num_rows"] = 99
        config["perception"]["pos"][0] = 99
        self.assertEqual(self.source, before)
        self.assertEqual(self.depth["perception"]["pos"], [0.35, 0.0, 0.1])

    def test_arm_independence_and_camera_sensitive_row_fingerprints(self):
        config = self.derive()
        report = {
            "condition_identity": {
                "task_id": self.m.DEPTH_TASK,
                "sampler": "ode",
                "episodes": 200,
                "condition": "routed_stratified_v2",
            }
        }
        before = copy.deepcopy(report)
        stamped = self.m.stamp_depth_condition(report, config)
        fingerprints = []
        for arm in ("ppo", "dagger", "trudi-base"):
            variant = copy.deepcopy(config)
            variant.update(run_algorithm=arm, seed=3, run_labels={"arm": arm})
            variant["guided_distillation"]["lambda"] = 0.2
            self.assertEqual(
                self.m.protocol_digest(variant), self.m.protocol_digest(config)
            )
            fingerprints.append(
                self.m.stamp_depth_condition(report, variant)["condition_fingerprint"]
            )
        self.assertEqual(len(set(fingerprints)), 1)
        self.assertEqual(report, before)
        self.assertEqual(
            stamped["condition_fingerprint"],
            condition_fingerprint(stamped["condition_identity"]),
        )
        for field, value in (
            ("pos", [0.35, 0, 0.14]),
            ("latency_steps", 8),
            ("fovy", 59.0),
        ):
            variant = copy.deepcopy(config)
            variant["perception"][field] = value
            self.assertNotEqual(
                self.m.protocol_digest(variant), self.m.protocol_digest(config)
            )
            self.assertNotEqual(
                self.m.stamp_depth_condition(report, variant)["condition_fingerprint"],
                fingerprints[0],
            )
        state = copy.deepcopy(report["condition_identity"])
        state["task_id"] = self.source["task_id"]
        self.assertNotEqual(condition_fingerprint(state), fingerprints[0])

    def test_source_task_and_schema_omissions_rejected(self):
        for overrides in (
            {"source_sha256": "0" * 64},
            {"source_sha256": None},
            {"task": "wrong"},
            {"source": self.depth},
            {"depth": self.source},
        ):
            with (
                self.subTest(overrides=overrides.keys()),
                self.assertRaises(ValueError),
            ):
                self.derive(**overrides)
        source = copy.deepcopy(self.source)
        source["evaluation"]["command_seed"] = 1
        with self.assertRaisesRegex(ValueError, "source config"):
            self.derive(source=source)
        for block, field in (
            ("contract", "camera_shape"),
            ("contract", "teacher_observation_dim"),
            ("perception", "pos"),
            ("perception", "latency_steps"),
        ):
            depth = copy.deepcopy(self.depth)
            del depth[block][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.derive(depth=depth)
            config = self.derive()
            del config[block][field]
            with self.assertRaises(ValueError):
                self.m.protocol_digest(config)
        for identity in (
            {},
            {"task_id": "wrong", "sampler": "ode"},
            {"task_id": self.m.DEPTH_TASK, "sampler": "sde"},
        ):
            with self.assertRaises(ValueError):
                self.m.stamp_depth_condition(
                    {"condition_identity": identity}, self.derive()
                )

    def test_depth_rsl_registry_dispatch(self):
        from unittest.mock import patch
        from scaldp.training_eval.depth_adapters import depth_policy_schema
        from scaldp.training_eval.policy_adapters import load_policy

        act = lambda groups: groups["actor"]
        for algorithm in ("go2_depth_ppo", "go2_depth_dagger"):
            spec = {
                "loader": algorithm,
                "task_id": self.m.DEPTH_TASK,
                "depth_schema": depth_policy_schema(),
                "checkpoint": "/tmp/registry-test.pt",
                "sha256": "a" * 64,
                "control_frequency_hz": 50,
            }
            with patch(
                "scaldp.training_eval.depth_adapters.load_depth_model",
                return_value=(act, "a" * 64, {}),
            ) as load:
                policy = load_policy(algorithm, spec, device="cpu")
            self.assertEqual(load.call_args.args[3], algorithm)
            self.assertIs(policy.act_groups, act)
            with self.assertRaisesRegex(RuntimeError, "grouped"):
                policy.act(None)

    def test_inherited_depth_loop_refresh_masks_stamps_and_no_training_allocation(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from tests.trudi.test_routed_stratified import FakeRoutedEnv
        from scaldp.training_eval.depth_adapters import make_depth_eval_runner
        from scaldp.runs.runner import CTrudiMjlabRunner

        class DepthEnv(FakeRoutedEnv):
            def packed(self):
                return torch.cat(
                    (
                        torch.full((8, 47), float(self.steps)),
                        torch.full((8, 58 * 87), self.steps * 0.25),
                    ),
                    dim=1,
                )

            def reset(self):
                super().reset()
                return self.packed(), torch.zeros(8, 261)

            def step(self, action):
                _, critic, reward, _, _, info = super().step(action)
                return (
                    self.packed(),
                    critic,
                    reward,
                    torch.arange(8) == 0,
                    torch.full((8,), self.steps >= 2),
                    info,
                )

        frames = []

        def act(groups):
            self.assertEqual(set(groups), {"actor", "camera"})
            self.assertEqual(groups["actor"].shape, (8, 47))
            self.assertEqual(groups["camera"].shape, (8, 1, 58, 87))
            frames.append({k: v.clone() for k, v in groups.items()})
            return groups["camera"][:, 0, 0, 0].unsqueeze(1).repeat(1, 12)

        policy = SimpleNamespace(
            act_groups=act, actor_obs_dim=47, action_dim=12, control_hz=50, metadata={}
        )
        config = self.derive()
        self.assertEqual(
            (
                config["contract"]["critic_observation_dim"],
                config["contract"]["observation_schema_version"],
            ),
            (261, 1),
        )
        fake = DepthEnv(8)
        with (
            patch.object(
                CTrudiMjlabRunner,
                "__init__",
                side_effect=AssertionError("training constructor"),
            ),
            patch(
                "scaldp.runs.runner.create_base_trainer",
                side_effect=AssertionError("trainer allocation"),
            ),
            patch(
                "scaldp.supervision.guided_kd.TeacherGate",
                side_effect=AssertionError("teacher allocation"),
            ),
            patch(
                "scaldp.runs.environments.build_routed_mixed_env", return_value=fake
            ) as build,
        ):
            runner = make_depth_eval_runner(policy, config, "cpu")
            self.assertEqual(runner._expected_contract, (47, 261, 12))
            self.assertEqual(runner._expected_step_dt, 0.02)
            self.assertIs(
                runner._evaluate_single.__func__, CTrudiMjlabRunner._evaluate_single
            )
            report = runner._evaluate_single(
                8, play_env=False, sampler_override="ode", routed_row=3
            )
            self.assertEqual(
                build.call_args.args[0]["contract"]["critic_observation_dim"], 261
            )
        self.assertFalse(runner.trainer.guided_settings.active)
        self.assertFalse(build.call_args.kwargs["terrain_levels_curriculum"])
        self.assertTrue(build.call_args.kwargs["capture_twist_snapshot"])
        self.assertEqual(len(frames), 2)
        self.assertTrue(torch.equal(frames[0]["camera"], torch.zeros(8, 1, 58, 87)))
        self.assertTrue(
            torch.equal(frames[1]["camera"], torch.full((8, 1, 58, 87), 0.25))
        )
        self.assertTrue(torch.equal(frames[1]["actor"], torch.ones(8, 47)))
        self.assertEqual(report["episodes_detail"]["return"], [1.0] + [5.0] * 7)
        self.assertEqual(report["episodes_detail"]["length"], [1.0] + [2.0] * 7)
        self.assertEqual(report["episodes_detail"]["terminated"], [1] + [0] * 7)
        self.assertEqual(report["episodes_detail"]["truncated"], [0] + [1] * 7)
        self.assertEqual(report["episodes_detail"]["terrain_row"], [3] * 8)
        self.assertEqual(report["episodes_detail"]["terrain_column"], list(range(8)))
        self.assertEqual(
            report["episodes_detail"]["family"], [e.family for e in fake.column_map]
        )
        self.assertIn(
            "teacher not constructed",
            report["teacher_action_distance_unavailable_reason"],
        )
        self.assertTrue(fake.closed)
        with self.assertRaisesRegex(ValueError, "ODE"):
            runner.trainer.actor.sample(fake.packed(), sampler="sde")
        with self.assertRaisesRegex(ValueError, "packed"):
            runner.trainer.actor.sample(torch.zeros(8, 47))
        for overrides in ({"act_groups": None}, {"control_hz": 49}):
            bad = SimpleNamespace(**(vars(policy) | overrides))
            with self.assertRaises(ValueError):
                make_depth_eval_runner(bad, config, "cpu")
        with self.assertRaises(ValueError):
            make_depth_eval_runner(policy, self.source, "cpu")

    def test_depth_cli_dispatch_reports_and_provenance(self):
        import json, tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        fingerprints = []
        for arm, loader in self.m.DEPTH_POLICIES.items():
            with tempfile.TemporaryDirectory() as temp:
                output = Path(temp) / "eval.json"
                flags = [
                    "eval",
                    self.m.DEPTH_TASK,
                    "--policy",
                    arm,
                    "--checkpoint",
                    "/tmp/policy.pt",
                    "--protocol-checkpoint",
                    "/tmp/protocol.pt",
                    "--device",
                    "cpu",
                    "--output",
                    str(output),
                    "--wandb",
                ]
                if arm == "depth-dagger":
                    flags += ["--rows", "0", "--episodes", "20"]
                row = {
                    "condition_identity": {
                        "task_id": self.m.DEPTH_TASK,
                        "sampler": "ode",
                    },
                    "return_mean": 1.0,
                }
                runner = SimpleNamespace(
                    trainer=SimpleNamespace(), _evaluate_single=Mock(return_value=row)
                )
                policy = SimpleNamespace(
                    metadata={"loader": loader},
                    sampler="ode" if arm == "depth-trudi" else None,
                )
                logger = SimpleNamespace(run_id="eval", finish=Mock(), note=Mock())
                own = {
                    "resolved_config": {**self.depth, "seed": 7},
                    "clocks": {"transitions": 123},
                }
                with (
                    patch.object(
                        self.m,
                        "sha256",
                        side_effect=[self.m.DEPTH_PROTOCOL_SOURCE_SHA256, "a" * 64],
                    ),
                    patch.object(
                        self.m.torch,
                        "load",
                        side_effect=[{"resolved_config": self.source}, own],
                    ),
                    patch.object(self.m, "_training_seed", return_value=7),
                    patch(
                        "scaldp.training_eval.policy_adapters.load_policy",
                        return_value=policy,
                    ) as load,
                    patch(
                        "scaldp.training_eval.depth_adapters.make_depth_eval_runner",
                        return_value=runner,
                    ),
                    patch.object(self.m, "RunLogger", return_value=logger),
                    patch.object(
                        self.m, "run_provenance", return_value={"test": True}
                    ) as provenance,
                    patch.object(self.m, "publish_stratified_condition") as publish,
                    patch("sys.argv", flags),
                ):
                    self.m.main()
                report = json.loads(output.read_text())
                self.assertEqual(load.call_args.args[1]["loader"], loader)
                self.assertEqual(report["checkpoint_sha256"], "a" * 64)
                self.assertEqual(
                    report["protocol_checkpoint_sha256"],
                    self.m.DEPTH_PROTOCOL_SOURCE_SHA256,
                )
                self.assertEqual(
                    (report["training_seed"], report["transitions"]), (7, 123)
                )
                self.assertEqual(report["run_labels"]["arm"], arm)
                self.assertNotIn("kd_lambda", report)
                self.assertEqual(report["evaluation_complete"], arm != "depth-dagger")
                self.assertEqual(
                    runner._evaluate_single.call_count,
                    1 if arm == "depth-dagger" else 4,
                )
                fingerprints.append(
                    report["routed_stratified_v2/row_0/condition_fingerprint"]
                )
                self.assertTrue(output.with_name("eval.provenance.json").is_file())
                self.assertEqual(
                    provenance.call_args.kwargs["resolved_config"]["run_labels"],
                    report["run_labels"],
                )
                publish.assert_called_once()
                logger.finish.assert_called_once()
        self.assertEqual(len(set(fingerprints)), 1)

    def test_stairs_ppo_missing_clock_reaches_rows_and_publisher(self):
        import json
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "ppo_run_identity.json").write_text(
                json.dumps(
                    {
                        "baseline_config": {
                            "env": {"scene": {"num_envs": 4096}},
                            "agent": {"num_steps_per_env": 24},
                        }
                    }
                )
            )
            args = self.m.build_parser().parse_args(
                [
                    self.m.STAIRS_DEPTH_TASK,
                    "--policy",
                    "depth-ppo",
                    "--checkpoint",
                    str(run / "model_5086.pt"),
                    "--protocol-checkpoint",
                    "source.pt",
                    "--device",
                    "cpu",
                    "--output",
                    str(run / "eval.json"),
                    "--wandb",
                ]
            )
            row = {
                "condition_identity": {
                    "task_id": self.m.STAIRS_DEPTH_TASK,
                    "condition": "stratified_v2",
                    "sampler": "ode",
                    "episodes": 200,
                },
                "return_mean": 1.0,
            }
            runner = SimpleNamespace(
                trainer=SimpleNamespace(), _evaluate_single=Mock(return_value=row)
            )
            policy = SimpleNamespace(metadata={"loader": "go2_depth_ppo"}, sampler=None)
            logger = SimpleNamespace(run_id="eval", finish=Mock(), note=Mock())
            with (
                patch.object(
                    self.m,
                    "sha256",
                    side_effect=[self.m.DEPTH_PROTOCOL_SOURCE_SHA256, "a" * 64],
                ),
                patch.object(
                    self.m.torch,
                    "load",
                    side_effect=[{"resolved_config": self.source}, {"iter": 5086}],
                ),
                patch.object(self.m, "_training_seed", return_value=0),
                patch(
                    "scaldp.config.load_config",
                    return_value=copy.deepcopy(self.stairs_depth),
                ),
                patch(
                    "scaldp.training_eval.policy_adapters.load_policy",
                    return_value=policy,
                ),
                patch(
                    "scaldp.training_eval.depth_adapters.make_depth_eval_runner",
                    return_value=runner,
                ),
                patch.object(self.m, "RunLogger", return_value=logger) as open_logger,
                patch.object(self.m, "run_provenance", return_value={"test": True}),
                patch.object(self.m, "publish_stratified_condition") as publish,
            ):
                report = self.m.evaluate_depth(args, [0, 3, 6, 9])
            self.assertEqual(report["transitions"], 500072448)
            self.assertIsNone(report["transitions_unavailable_reason"])
            self.assertIn(
                "zero-based checkpoint iter", report["depth_ppo_transition_convention"]
            )
            self.assertEqual(report["depth_ppo_transition_factors"]["num_envs"], 4096)
            self.assertEqual(runner.trainer.global_transitions, 500072448)
            self.assertEqual(
                open_logger.call_args.kwargs["config"]["transitions"], 500072448
            )
            for row in (0, 3, 6, 9):
                self.assertEqual(
                    report[f"stratified_v2/row_{row}/transitions"], 500072448
                )
                self.assertEqual(
                    publish.call_args.args[3][f"row_{row}/transitions"], 500072448
                )
            self.assertEqual(publish.call_args.kwargs["step"], 500072448)
            self.assertEqual(
                json.loads((run / "eval.json").read_text())["transitions"], 500072448
            )
            logger.finish.assert_called_once()

    def test_depth_clock_preserves_explicit_and_missing_clocks(self):
        for payload, policy, expected in (
            ({"global_transitions": 17, "iter": 5086}, "depth-ppo", 17),
            ({"global_transitions": 0, "iter": 5086}, "depth-ppo", 0),
            (
                {"global_transitions": None, "clocks": {"transitions": 23}},
                "depth-ppo",
                23,
            ),
            ({}, "depth-ppo", None),
            ({"iter": 5086}, "depth-dagger", None),
            ({"iter": 5086}, "depth-trudi", None),
        ):
            with self.subTest(payload=payload, policy=policy):
                self.assertEqual(
                    self.m._depth_transitions(payload, policy, "missing/model.pt"),
                    (expected, {}),
                )

    def test_depth_clock_uses_yaml_factors_and_rejects_invalid_metadata(self):
        import json
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            checkpoint = str(run / "model.pt")
            with self.assertRaisesRegex(ValueError, "adjacent"):
                self.m._depth_transitions({"iter": 1}, "depth-ppo", checkpoint)
            (run / "params").mkdir()
            (run / "params/agent.yaml").write_text("num_steps_per_env: 7\n")
            (run / "params/env.yaml").write_text("scene:\n  num_envs: 11\n")
            transitions, fields = self.m._depth_transitions(
                {"iter": 1}, "depth-ppo", checkpoint
            )
            self.assertEqual(transitions, 154)  # proves the multiplier is not 98304
            self.assertEqual(len(fields["depth_ppo_transition_factors"]["sources"]), 2)
            for iteration in (-1, True, 1.5):
                with (
                    self.subTest(iteration=iteration),
                    self.assertRaisesRegex(ValueError, "iter"),
                ):
                    self.m._depth_transitions(
                        {"iter": iteration}, "depth-ppo", checkpoint
                    )
            for factor in (0, -2, True, 4.5):
                (run / "ppo_run_identity.json").write_text(
                    json.dumps(
                        {
                            "baseline_config": {
                                "env": {"scene": {"num_envs": factor}},
                                "agent": {"num_steps_per_env": 7},
                            }
                        }
                    )
                )
                with (
                    self.subTest(factor=factor),
                    self.assertRaisesRegex(ValueError, "positive integers"),
                ):
                    self.m._depth_transitions({"iter": 1}, "depth-ppo", checkpoint)

    def test_depth_cli_rejects_unsafe_modes_and_unverified_source_before_loading(self):
        from unittest.mock import patch

        flags = [
            self.m.DEPTH_TASK,
            "--policy",
            "depth-ppo",
            "--checkpoint",
            "p",
            "--protocol-checkpoint",
            "s",
            "--output",
            "o",
        ]
        for extra in (["--sampler", "sde"], ["--episodes", "2"], ["--clips", "clips"]):
            with self.assertRaises(SystemExit):
                self.m.validate_checkpoint_args(
                    self.m.build_parser().parse_args(flags + extra)
                )
        wrong = self.m.build_parser().parse_args(["wrong", *flags[1:]])
        with self.assertRaisesRegex(SystemExit, "task mismatch"):
            self.m.validate_checkpoint_args(wrong)
        args = self.m.build_parser().parse_args(flags)
        with (
            patch.object(self.m, "sha256", return_value="bad"),
            patch.object(self.m.torch, "load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.m.evaluate_depth(args, [0])
            load.assert_not_called()

    def test_stairs_ppo_dispatch_uses_native_rows_and_retains_smoke_episodes(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        flags = [
            self.m.STAIRS_DEPTH_TASK,
            "--policy",
            "depth-ppo",
            "--checkpoint",
            "p",
            "--protocol-checkpoint",
            "s",
            "--episodes",
            "20",
            "--device",
            "cpu",
            "--output",
            "o",
        ]
        args = self.m.build_parser().parse_args(flags)
        self.m.validate_checkpoint_args(args)
        for policy_name in ("depth-dagger", "depth-trudi"):
            rejected_flags = list(flags)
            rejected_flags[2] = policy_name
            rejected = self.m.build_parser().parse_args(rejected_flags)
            with self.assertRaisesRegex(SystemExit, "depth-ppo only"):
                self.m.validate_checkpoint_args(rejected)
        details = {
            "return": [1.0] * 20,
            "length": [2.0] * 20,
            "terrain_row": [0] * 20,
            "terrain_column": list(range(20)),
        }
        row = {
            "condition_identity": {
                "task_id": self.m.STAIRS_DEPTH_TASK,
                "condition": "stratified_v2",
                "sampler": "ode",
                "episodes": 20,
            },
            "episodes_detail": details,
            "episodes": 20,
            "return_mean": 1.0,
        }

        def run_row(*_args, **kwargs):
            result = copy.deepcopy(row)
            result["episodes_detail"]["terrain_row"] = [kwargs["terrain_row"]] * 20
            return result

        runner = SimpleNamespace(
            trainer=SimpleNamespace(), _evaluate_single=Mock(side_effect=run_row)
        )
        policy = SimpleNamespace(metadata={"loader": "go2_depth_ppo"}, sampler=None)
        own = {
            "resolved_config": {**self.stairs_depth, "seed": 7},
            "clocks": {"transitions": 321},
        }
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "eval.json"
            args.output = str(output)
            with (
                patch.object(
                    self.m,
                    "sha256",
                    side_effect=[self.m.DEPTH_PROTOCOL_SOURCE_SHA256, "a" * 64],
                ),
                patch.object(
                    self.m.torch,
                    "load",
                    side_effect=[{"resolved_config": self.source}, own],
                ),
                patch.object(self.m, "_training_seed", return_value=7),
                patch(
                    "scaldp.config.load_config",
                    return_value=copy.deepcopy(self.stairs_depth),
                ),
                patch(
                    "scaldp.training_eval.policy_adapters.load_policy",
                    return_value=policy,
                ) as load,
                patch(
                    "scaldp.training_eval.depth_adapters.make_depth_eval_runner",
                    return_value=runner,
                ) as make,
                patch.object(self.m, "run_provenance", return_value={"test": True}),
                patch("sys.argv", flags),
            ):
                report = self.m.evaluate_depth(args, [0, 3, 6, 9])
            config = make.call_args.args[1]
            settings = __import__(
                "scaldp.supervision.config", fromlist=["parse_guided_settings"]
            ).parse_guided_settings(config)
            self.assertFalse(settings.active)
            self.assertEqual(
                (settings.teacher.family, settings.teacher.observation_dim),
                ("stairs", self.stairs_depth["contract"]["teacher_observation_dim"]),
            )
            self.assertIsNone(settings.teacher.path)
            self.assertNotIn("experts", config["guided_distillation"]["teacher"])
            self.assertEqual(load.call_args.args[1]["loader"], "go2_depth_ppo")
            self.assertEqual(report["evaluation_config"], "stratified_v2")
            self.assertFalse(report["evaluation_complete"])
            self.assertEqual(
                report["evaluation_incomplete_reason"],
                "diagnostic: full protocol requires rows 0/3/6/9, 200 episodes each",
            )
            self.assertEqual(report["stratified_v2/rows"], [0, 3, 6, 9])
            self.assertNotIn("routed_stratified_v2/rows", report)
            self.assertEqual(
                sum(
                    len(report[f"stratified_v2/row_{row}/episodes_detail"]["return"])
                    for row in (0, 3, 6, 9)
                ),
                80,
            )
            for index, terrain_row in enumerate((0, 3, 6, 9)):
                call = runner._evaluate_single.call_args_list[index]
                self.assertEqual(call.args, (20,))
                self.assertEqual(
                    call.kwargs,
                    {
                        "play_env": True,
                        "condition": "stratified_v2",
                        "terrain_row": terrain_row,
                    },
                )
                retained = report[f"stratified_v2/row_{terrain_row}/episodes_detail"]
                self.assertEqual(len(retained["return"]), 20)
                self.assertEqual(retained["terrain_row"], [terrain_row] * 20)
            self.assertEqual(
                report["protocol_checkpoint_sha256"],
                self.m.DEPTH_PROTOCOL_SOURCE_SHA256,
            )
            self.assertEqual(report["checkpoint_sha256"], "a" * 64)
            self.assertEqual(report["depth_schema"]["observation"]["schema_version"], 2)
            self.assertEqual(report["protocol_digest"], self.m.protocol_digest(config))
            self.assertTrue(output.is_file())
