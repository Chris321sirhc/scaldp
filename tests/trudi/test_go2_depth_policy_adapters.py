"""Strict standalone loaders for the Go2 depth PPO and DAgger actors."""

import copy, tempfile, unittest
from pathlib import Path
import torch
from scaldp.config import load_config
from scaldp.training_eval.depth_adapters import (
    depth_policy_schema,
    native_depth_checkpoint_stamp,
)
from scaldp.training_eval.policy_adapters import load_go2_depth_policy, load_policy

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Rough-G1Cmd-Depth"


def _spec(path, algorithm, schema):
    from scaldp.training_eval.policy_adapters import sha256

    return {
        "loader": algorithm,
        "task_id": schema["task_id"],
        "depth_schema": schema,
        "control_frequency_hz": 50,
        "checkpoint": {"path": str(path), "sha256": sha256(path)},
    }


class DepthRslLoaderTests(unittest.TestCase):
    def test_cnn_mean_schema_groups_hash_and_strict_architecture(self):
        from tensordict import TensorDict
        from rsl_rl.models import CNNModel
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            schema, cfg = depth_policy_schema(task_id=TASK), unitree_go2_depth_ppo_runner_cfg()
            obs = TensorDict(
                {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
                batch_size=[1],
            )
            model = CNNModel(
                obs,
                {"actor": ["actor", "camera"]},
                "actor",
                12,
                hidden_dims=cfg.actor.hidden_dims,
                activation=cfg.actor.activation,
                obs_normalization=True,
                distribution_cfg=cfg.actor.distribution_cfg,
                cnn_cfg=cfg.actor.cnn_cfg,
            ).eval()
            path = root / "ppo.pt"
            torch.save(
                {
                    "model_state_dict": {
                        "actor." + k: v for k, v in model.state_dict().items()
                    },
                    "infos": {"depth_schema": native_depth_checkpoint_stamp(TASK)},
                },
                path,
            )
            spec = _spec(path, "go2_depth_ppo", schema)
            policy = load_go2_depth_policy(
                "ppo_depth", spec, device="cpu", algorithm="go2_depth_ppo"
            )
            groups = {
                "actor": torch.randn(2, 47),
                "camera": torch.rand(2, 1, 58, 87) - 0.5,
            }
            self.assertTrue(
                torch.equal(
                    policy.act_groups(groups), model(TensorDict(groups, batch_size=[2]))
                )
            )
            self.assertTrue(
                torch.equal(policy.act_groups(groups), policy.act_groups(groups))
            )
            with self.assertRaisesRegex(ValueError, "requires actor and camera"):
                policy.act_groups({"actor": groups["actor"]})
            with self.assertRaisesRegex(ValueError, "groups must be"):
                policy.act_groups(
                    {"actor": groups["camera"], "camera": groups["actor"]}
                )
            bad = copy.deepcopy(spec)
            bad["depth_schema"]["observation"]["camera"][1] = 57
            with self.assertRaisesRegex(ValueError, "complete Go2 depth"):
                load_go2_depth_policy(
                    "ppo_depth", bad, device="cpu", algorithm="go2_depth_ppo"
                )
            bad = copy.deepcopy(spec)
            bad["checkpoint"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_go2_depth_policy(
                    "ppo_depth", bad, device="cpu", algorithm="go2_depth_ppo"
                )
            torch.save({"actor_state_dict": model.state_dict()}, path)
            missing = _spec(path, "go2_depth_ppo", schema)
            with self.assertRaisesRegex(ValueError, "checkpoint stamp mismatch"):
                load_go2_depth_policy(
                    "ppo_depth", missing, device="cpu", algorithm="go2_depth_ppo"
                )
            bad_stamp = native_depth_checkpoint_stamp(TASK)
            bad_stamp["observation"]["forward_scan_rays"] = 960
            torch.save(
                {
                    "actor_state_dict": model.state_dict(),
                    "infos": {"depth_schema": bad_stamp},
                },
                path,
            )
            with self.assertRaisesRegex(ValueError, "checkpoint stamp mismatch"):
                load_go2_depth_policy(
                    "ppo_depth",
                    _spec(path, "go2_depth_ppo", schema),
                    device="cpu",
                    algorithm="go2_depth_ppo",
                )
            broken = {"actor." + k: v for k, v in model.state_dict().items()}
            broken["actor.mlp.0.weight"] = torch.zeros(1, 1)
            torch.save(
                {
                    "model_state_dict": broken,
                    "infos": {"depth_schema": native_depth_checkpoint_stamp(TASK)},
                },
                path,
            )
            bad = _spec(path, "go2_depth_ppo", schema)
            with self.assertRaisesRegex(ValueError, "architecture mismatch"):
                load_go2_depth_policy(
                    "ppo_depth", bad, device="cpu", algorithm="go2_depth_ppo"
                )

    def test_stairs_task_uses_its_own_strict_ppo_schema(self):
        from tensordict import TensorDict
        from rsl_rl.models import CNNModel
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )

        with tempfile.TemporaryDirectory() as temp:
            cfg = unitree_go2_depth_ppo_runner_cfg()
            obs = TensorDict(
                {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
                batch_size=[1],
            )
            model = CNNModel(
                obs,
                {"actor": ["actor", "camera"]},
                "actor",
                12,
                hidden_dims=cfg.actor.hidden_dims,
                activation=cfg.actor.activation,
                obs_normalization=True,
                distribution_cfg=cfg.actor.distribution_cfg,
                cnn_cfg=cfg.actor.cnn_cfg,
            )
            task = "Unitree-Go2-Stairs-G1Cmd-Depth"
            path = Path(temp) / "ppo.pt"
            torch.save(
                {
                    "actor_state_dict": model.state_dict(),
                    "infos": {"depth_schema": native_depth_checkpoint_stamp(task)},
                },
                path,
            )
            schema = depth_policy_schema(task_id=task)
            policy = load_go2_depth_policy(
                "stairs",
                _spec(path, "go2_depth_ppo", schema),
                device="cpu",
                algorithm="go2_depth_ppo",
            )
            groups = {"actor": torch.randn(2, 47), "camera": torch.zeros(2, 1, 58, 87)}
            self.assertTrue(
                torch.equal(policy.act_groups(groups), policy.act_groups(groups))
            )
            changed = {**groups, "camera": torch.full_like(groups["camera"], 0.4)}
            self.assertFalse(
                torch.allclose(policy.act_groups(groups), policy.act_groups(changed))
            )
            bad = _spec(path, "go2_depth_ppo", schema)
            bad["depth_schema"] = depth_policy_schema()
            with self.assertRaisesRegex(ValueError, "complete Go2 depth"):
                load_go2_depth_policy(
                    "stairs", bad, device="cpu", algorithm="go2_depth_ppo"
                )
            old_path = Path(temp) / "old-ppo.pt"
            torch.save({"actor_state_dict": model.state_dict()}, old_path)
            old = depth_policy_schema(task_id=task, schema_version=1)
            historical = load_go2_depth_policy(
                "stairs",
                _spec(old_path, "go2_depth_ppo", old),
                device="cpu",
                algorithm="go2_depth_ppo",
            )
            self.assertEqual(historical.action_dim, 12)


class DepthDaggerLoaderTests(unittest.TestCase):
    def test_checkpoint_reconstructs_student_without_teacher_or_critic_groups(self):
        from tensordict import TensorDict
        from scaldp.trainers.depth_dagger import (
            DepthDaggerRunner,
        )
        from scaldp.supervision.guided_kd import resolve_guided_config
        from scaldp.supervision.manifests import CANONICAL_FAMILIES, sha256
        from tests.trudi.test_go2_depth_dagger import _fixture, dagger_fixture_config

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _fixture(root)
            config = dagger_fixture_config()
            config["guided_distillation"]["teacher"]["manifest"] = "configs/fake.json"
            resolve_guided_config(config, None, root)
            teacher = config["guided_distillation"]["teacher"]
            records = [
                {"family": family, **teacher["experts"][family]}
                for family in CANONICAL_FAMILIES
            ]
            provenance = {
                "manifest": teacher["manifest"],
                "manifest_sha256": sha256(root / teacher["manifest"]),
                "experts": records,
            }
            obs = TensorDict(
                {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
                batch_size=[1],
            )
            model = DepthDaggerRunner._make_student(obs, "cpu")
            payload = {
                "format_version": 1,
                "algorithm": "routed_depth_dagger",
                "student": model.state_dict(),
                "optimizer": {},
                "rng": {},
                "clocks": {
                    "completed_cycles": 0,
                    "optimizer_steps": 0,
                    "transitions": 0,
                },
                "resolved_config": config,
                "schemas": DepthDaggerRunner._schemas(config, provenance),
                "storage": {"cursor": 0},
            }
            path = root / "dagger.pt"
            torch.save(payload, path)
            schema = depth_policy_schema(config)
            policy = load_go2_depth_policy(
                "dagger_depth",
                _spec(path, "go2_depth_dagger", schema),
                device="cpu",
                algorithm="go2_depth_dagger",
            )
            groups = {"actor": torch.ones(2, 47), "camera": torch.zeros(2, 1, 58, 87)}
            self.assertTrue(
                torch.equal(
                    policy.act_groups(groups), model(TensorDict(groups, batch_size=[2]))
                )
            )
            self.assertEqual(
                policy.metadata["observation_groups"],
                {"actor": [47], "camera": [1, 58, 87]},
            )
            malformed = copy.deepcopy(payload)
            malformed["schemas"]["observation"]["camera"]["fovy"] = 57
            torch.save(malformed, path)
            bad = _spec(path, "go2_depth_dagger", schema)
            with self.assertRaisesRegex(ValueError, "schemas disagree"):
                load_go2_depth_policy(
                    "dagger_depth", bad, device="cpu", algorithm="go2_depth_dagger"
                )


class DepthGuidedLoaderTests(unittest.TestCase):
    def test_canonical_dispatch_loads_ode_actor_normalizer_and_union_box(self):
        from scaldp.trainers.base import create_base_trainer
        from scaldp.training_eval.policy_adapters import sha256
        from tests.trudi.test_go2_depth_guided import depth_config

        with tempfile.TemporaryDirectory() as temp:
            config = depth_config()
            trainer = create_base_trainer(config, 1, "cpu")
            with torch.no_grad():
                trainer.actor.forward_score.net[-1].weight.fill_(0.05)
            payload = trainer.checkpoint_payload()
            path = Path(temp) / "guided.pt"
            torch.save(payload, path)
            generator = torch.Generator(device="cpu").manual_seed(31)
            spec = _spec(path, "ctrudi", depth_policy_schema(trainer.config))
            spec["action_bounds"] = payload["action_bounds"]
            policy = load_policy("depth_trudi", spec, device="cpu", generator=generator)
            groups = {
                "actor": torch.randn(2, 47),
                "camera": torch.rand(2, 1, 58, 87) - 0.5,
            }
            packed = torch.cat((groups["actor"], groups["camera"].flatten(1)), dim=1)
            expected = trainer.actor.sample(
                trainer.actor_normalizer(packed),
                sampler="ode",
                generator=torch.Generator().manual_seed(31),
            )
            self.assertTrue(torch.equal(policy.act_groups(groups), expected))
            self.assertEqual(policy.sampler, "ode")
            self.assertEqual(policy.metadata["action_bounds"], payload["action_bounds"])
            generator.manual_seed(47)
            first = policy.act_groups(groups)
            changed = {**groups, "camera": torch.full_like(groups["camera"], 0.4)}
            generator.manual_seed(47)
            second = policy.act_groups(changed)
            self.assertFalse(torch.allclose(first, second))
            bad = copy.deepcopy(spec)
            bad["depth_schema"]["observation"]["camera"][1] = 57
            with self.assertRaisesRegex(ValueError, "complete Go2 depth"):
                load_policy("depth_trudi", bad, device="cpu")
            bad = copy.deepcopy(spec)
            bad["action_bounds"] = 1.0
            with self.assertRaisesRegex(ValueError, "action bounds differ"):
                load_policy("depth_trudi", bad, device="cpu")
            bad = copy.deepcopy(payload)
            bad["score_architecture"]["depth_encoder"]["latent_dim"] = 32
            torch.save(bad, path)
            bad_spec = _spec(path, "ctrudi", depth_policy_schema(trainer.config))
            with self.assertRaisesRegex(ValueError, "depth score architecture"):
                load_policy("depth_trudi", bad_spec, device="cpu")

    def test_stairs_guided_schema_is_task_specific_and_camera_sensitive(self):
        from scaldp.trainers.base import create_base_trainer
        from tests.trudi.test_go2_depth_guided import depth_config

        with tempfile.TemporaryDirectory() as temp:
            config = depth_config()
            config.update(
                task_id="Unitree-Go2-Stairs-G1Cmd-Depth", terrain_family="stairs"
            )
            config["guided_distillation"]["teacher"]["family"] = "stairs"
            trainer = create_base_trainer(config, 1, "cpu")
            with torch.no_grad():
                trainer.actor.forward_score.net[-1].weight.fill_(0.05)
            path = Path(temp) / "model.pt"
            torch.save(trainer.checkpoint_payload(), path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            spec = _spec(path, "ctrudi", depth_policy_schema(trainer.config))
            spec["action_bounds"] = payload["action_bounds"]
            policy = load_policy(
                "stairs", spec, device="cpu", generator=torch.Generator().manual_seed(4)
            )
            groups = {"actor": torch.randn(1, 47), "camera": torch.zeros(1, 1, 58, 87)}
            first = policy.act_groups(groups)
            changed = {**groups, "camera": torch.full_like(groups["camera"], 0.4)}
            second = policy.act_groups(changed)
            self.assertFalse(torch.allclose(first, second))
            with self.assertRaisesRegex(ValueError, "guided depth checkpoint schema"):
                load_policy(
                    "wrong-task",
                    _spec(path, "ctrudi", depth_policy_schema()),
                    device="cpu",
                )

    def test_stairs_stateless_eval_accepts_single_teacher_without_building_it(self):
        from types import SimpleNamespace
        from scaldp.training_eval.depth_adapters import make_depth_eval_runner

        config = load_config(ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml")
        policy = SimpleNamespace(
            act_groups=lambda groups: torch.zeros(len(groups["actor"]), 12),
            actor_obs_dim=47,
            action_dim=12,
            control_hz=50,
            metadata={},
        )
        runner = make_depth_eval_runner(policy, config, "cpu")
        self.assertIsNone(runner.trainer.guided_settings.routing)
        self.assertEqual(runner._expected_contract, (47, 1222, 12))
        self.assertEqual(
            tuple(runner.trainer.actor.sample(torch.zeros(2, 5093)).shape), (2, 12)
        )
