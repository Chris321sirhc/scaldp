"""PF2: privileged-critic PPO teacher — contract, loader, gate wiring, preflight."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.supervision.config import parse_guided_settings
from scaldp.training_eval.policy_adapters import sha256

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
KD001 = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
PRIVILEGED_KD001 = (
    ROOT / "configs/trudi/candidate_a_go2_depth_stairs_privileged_kd001.yaml"
)
DIGEST = "0" * 64
# kd001.yaml:74-76: the Go2 depth action units and joint order.
JOINT_ORDER = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]
ACTION_SCALE = [0.25] * 12
ACTION_OFFSET = [-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8]


def privileged_config(temp, *, lambda_=0.01, checkpoint=None, sha=None, overrides=None):
    """Load the real privileged YAML through load_config with no post-load edits.

    Every variation (lambda, teacher path/sha, fixture budget overrides) is written
    into a temp copy of the YAML on disk first, so the object under test is always
    load_config's validated output.
    """
    import yaml
    from scaldp.config import default_shared_path, load_config

    with PRIVILEGED_KD001.open(encoding="utf-8") as stream:
        tree = yaml.safe_load(stream)
    tree["guided_distillation"]["lambda"] = lambda_
    teacher = tree["guided_distillation"]["teacher"]
    if checkpoint is not None:
        teacher["path"] = str(checkpoint)
    if sha is not None:
        teacher["sha256"] = sha
    for section, values in (overrides or {}).items():
        tree.setdefault(section, {}).update(values)
    copy = Path(temp) / "privileged_kd001.yaml"
    with copy.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(tree, stream, sort_keys=True)
    return load_config(copy, shared=default_shared_path(PRIVILEGED_KD001))


def build_actor(observation_dim=1222, action_dim=12, hidden_dims=None):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    from scaldp.supervision.privileged_teacher import PRIVILEGED_ACTOR_HIDDEN_DIMS

    obs = TensorDict({"critic": torch.zeros(2, observation_dim)}, batch_size=[2])
    return MLPModel(
        obs,
        {"actor": ("critic",)},
        "actor",
        action_dim,
        hidden_dims=hidden_dims or PRIVILEGED_ACTOR_HIDDEN_DIMS,
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    )


def write_checkpoint(
    directory,
    *,
    observation_dim=1222,
    action_dim=12,
    history_steps=1,
    kind="privileged_critic",
    hidden_dims=None,
    state_observation_dim=None,
    with_stamp=True,
    with_state=True,
    joint_order=None,
    action_scale=None,
    action_offset=None,
    seed=0,
):
    from scaldp.supervision.privileged_teacher import STAMP_KEY

    torch.manual_seed(seed)
    model = build_actor(observation_dim, action_dim, hidden_dims)
    with torch.no_grad():
        model.obs_normalizer.update(torch.randn(64, observation_dim) * 3.0 + 5.0)
    state = model.state_dict()
    if state_observation_dim is not None:
        state = build_actor(state_observation_dim, action_dim, hidden_dims).state_dict()
    if not with_state:
        state = {}
    stamp = {
        "kind": kind,
        "observation_dim": observation_dim,
        "action_dim": action_dim,
        "joint_order": joint_order or JOINT_ORDER,
        "action_scale": action_scale or ACTION_SCALE,
        "action_offset": action_offset or ACTION_OFFSET,
        "history_steps": history_steps,
    }
    path = Path(directory) / "model_0.pt"
    torch.save(
        {
            "actor_state_dict": state,
            "optimizer_state_dict": {},
            "iter": 0,
            "infos": {STAMP_KEY: stamp} if with_stamp else {},
        },
        path,
    )
    return path, sha256(path), model


class LoaderRoundTripTests(unittest.TestCase):
    def test_round_trip_matches_reference_and_freezes_normalization(self):
        from scaldp.supervision.privileged_teacher import (
            PrivilegedPpoTeacher,
            load_privileged_ppo_teacher,
        )
        from tensordict import TensorDict

        with tempfile.TemporaryDirectory() as temp:
            path, digest, model = write_checkpoint(temp)
            teacher = load_privileged_ppo_teacher(
                path, digest, task_id=TASK, device="cpu"
            )
            self.assertIsInstance(teacher, PrivilegedPpoTeacher)
            self.assertEqual(teacher.digest, digest)
            self.assertEqual(teacher.contract.kind, "privileged_critic")
            self.assertEqual(teacher.contract.observation_dim, 1222)
            self.assertEqual(teacher.contract.action_dim, 12)
            self.assertEqual(teacher.contract.joint_order, tuple(JOINT_ORDER))
            self.assertEqual(teacher.contract.action_scale, tuple(ACTION_SCALE))
            self.assertEqual(teacher.contract.action_offset, tuple(ACTION_OFFSET))
            self.assertFalse(
                any(parameter.requires_grad for parameter in teacher.parameters())
            )
            torch.manual_seed(73)
            rows = torch.randn(5, 1222)
            first = teacher(rows)
            self.assertEqual(tuple(first.shape), (5, 12))
            self.assertTrue(torch.isfinite(first).all())
            with torch.no_grad():
                reference = model(TensorDict({"critic": rows}, batch_size=[5]))
            self.assertTrue(torch.equal(first, reference))
            buffers = {
                key: value.clone()
                for key, value in teacher.model.obs_normalizer.named_buffers()
            }
            teacher(torch.randn(2, 1222))
            self.assertTrue(torch.equal(first, teacher(rows)))
            for key, value in teacher.model.obs_normalizer.named_buffers():
                self.assertTrue(torch.equal(buffers[key], value), key)
            self.assertEqual(teacher.normalization["groups"], ["critic"])
            self.assertFalse(teacher.normalization["updates_enabled"])

    def test_sha_pin_and_missing_file_refuse(self):
        from scaldp.supervision.privileged_teacher import load_privileged_ppo_teacher

        with tempfile.TemporaryDirectory() as temp:
            path, digest, _ = write_checkpoint(temp)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_privileged_ppo_teacher(path, "1" * 64, task_id=TASK)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_privileged_ppo_teacher(path, None, task_id=TASK)
            with self.assertRaises(FileNotFoundError):
                load_privileged_ppo_teacher(
                    Path(temp) / "absent.pt", digest, task_id=TASK
                )

    def test_width_action_and_stamp_refusals(self):
        from scaldp.supervision.privileged_teacher import load_privileged_ppo_teacher

        with tempfile.TemporaryDirectory() as temp:
            path, digest, _ = write_checkpoint(temp)
            teacher = load_privileged_ppo_teacher(path, digest, task_id=TASK)
            with self.assertRaisesRegex(ValueError, r"critic observations \(B,1222\)"):
                teacher(torch.zeros(2, 1221))
            with self.assertRaisesRegex(ValueError, r"critic observations \(B,1222\)"):
                teacher(torch.zeros(1222))

            for name, kwargs, pattern in (
                ("stamp width", dict(observation_dim=2444), "input width"),
                ("stamp action dim", dict(action_dim=10), "action_dim must be 12"),
                ("stamp kind", dict(kind="actor_camera"), "kind privileged_critic"),
                ("no stamp", dict(with_stamp=False), "stamp"),
                ("history 2", dict(history_steps=2), "memoryless"),
                (
                    "architecture",
                    dict(state_observation_dim=2444),
                    "architecture mismatch",
                ),
                ("no state", dict(with_state=False), "lacks actor MLPModel state"),
            ):
                with self.subTest(case=name):
                    bad_path, bad_digest, _ = write_checkpoint(temp, seed=2, **kwargs)
                    with self.assertRaisesRegex(ValueError, pattern):
                        load_privileged_ppo_teacher(bad_path, bad_digest, task_id=TASK)
            with self.assertRaisesRegex(ValueError, "Go2 depth task"):
                load_privileged_ppo_teacher(
                    path, digest, task_id="Unitree-Go2-Stairs-G1Cmd"
                )


class GuidedConfigBranchTests(unittest.TestCase):
    def test_real_privileged_yaml_loads_through_load_config(self):
        from scaldp.config import load_config, validate_config

        config = load_config(PRIVILEGED_KD001)
        self.assertEqual(config["contract"]["teacher_kind"], "privileged_critic")
        self.assertEqual(config["contract"]["teacher_observation_dim"], 1222)
        self.assertEqual(config["contract"]["critic_observation_dim"], 1222)
        teacher = config["guided_distillation"]["teacher"]
        self.assertEqual(teacher["loader"], "privileged_ppo")
        self.assertEqual(teacher["observation_dim"], 1222)
        self.assertIsNone(teacher["sha256"])
        validate_config(config)
        settings = parse_guided_settings(config)
        self.assertEqual(settings.teacher.loader, "privileged_ppo")
        self.assertEqual(settings.teacher.observation_dim, 1222)
        self.assertTrue(settings.active)

    def test_privileged_block_parses(self):
        with tempfile.TemporaryDirectory() as temp:
            zero = privileged_config(temp, lambda_=0.0)
        settings = parse_guided_settings(zero)
        self.assertEqual(settings.teacher.loader, "privileged_ppo")
        self.assertFalse(settings.active)

    def test_privileged_block_refusals(self):
        from scaldp.config import load_config

        baseline = load_config(PRIVILEGED_KD001)
        cases = (
            (
                "wrong teacher kind",
                lambda c: c["contract"].update(teacher_kind="actor_camera"),
            ),
            (
                "observation dim drift",
                lambda c: c["guided_distillation"]["teacher"].update(
                    observation_dim=5093
                ),
            ),
            (
                "critic dim drift",
                lambda c: c["contract"].update(critic_observation_dim=1223),
            ),
            ("non-depth task", lambda c: c.update(task_id="Unitree-Go2-Stairs-G1Cmd")),
            ("schema 1", lambda c: c["contract"].update(observation_schema_version=1)),
            (
                "routed block",
                lambda c: c["guided_distillation"]["teacher"].update(
                    manifest="x", families=["stairs", "rough"]
                ),
            ),
            (
                "unknown loader",
                lambda c: c["guided_distillation"]["teacher"].update(loader="go2_ppo"),
            ),
        )
        for name, mutate in cases:
            with self.subTest(case=name):
                config = load_config(PRIVILEGED_KD001)
                mutate(config)
                with self.assertRaises(ValueError):
                    parse_guided_settings(config)

    def test_old_actor_camera_path_still_refuses_a_1222_teacher(self):
        from scaldp.supervision.depth_teacher import DepthPpoTeacher

        with tempfile.TemporaryDirectory() as temp:
            config = privileged_config(temp)
        config["guided_distillation"]["teacher"].update(loader="go2_depth_ppo")
        with self.assertRaisesRegex(
            ValueError, "requires contract.teacher_kind actor_camera"
        ):
            parse_guided_settings(config)
        config["contract"]["teacher_kind"] = "actor_camera"
        with self.assertRaisesRegex(ValueError, "go2_depth_ppo"):
            parse_guided_settings(config)

        class CaptureModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.obs_normalizer = torch.nn.Module()
                self.obs_normalizer.eps = 0.01

            def forward(self, obs):
                return obs["actor"].new_zeros((len(obs["actor"]), 12))

        with self.assertRaisesRegex(ValueError, "packed observations"):
            DepthPpoTeacher(CaptureModel(), "digest")(torch.zeros(2, 1222))


class GateAndRunnerTests(unittest.TestCase):
    def _gate(self, checkpoint, digest, lambda_=0.01):
        from scaldp.supervision.guided_kd import TeacherGate

        with tempfile.TemporaryDirectory() as temp:
            settings = parse_guided_settings(
                privileged_config(
                    temp, lambda_=lambda_, checkpoint=checkpoint, sha=digest
                )
            )
        gate = TeacherGate(
            settings,
            task_id=TASK,
            terrain_family="stairs",
            teacher_observation_dim=1222,
            device="cpu",
        )
        return gate, settings

    def test_gate_builds_privileged_teacher_and_queries_critic_rows(self):
        from scaldp.supervision.privileged_teacher import (
            PrivilegedPpoTeacher,
            load_privileged_ppo_teacher,
        )

        with tempfile.TemporaryDirectory() as temp:
            path, digest, _ = write_checkpoint(temp)
            standalone = load_privileged_ppo_teacher(
                path, digest, task_id=TASK, device="cpu"
            )
            gate, settings = self._gate(path, digest)
            self.assertIsInstance(gate.teacher, PrivilegedPpoTeacher)
            self.assertEqual(gate.teacher_normalization, standalone.normalization)
            torch.manual_seed(11)
            rows = torch.randn(4, 1222)
            self.assertTrue(torch.equal(gate.query(rows), standalone(rows)))
            self.assertTrue(settings.active)
            from scaldp.supervision.guided_kd import TeacherGateError

            with self.assertRaisesRegex(TeacherGateError, "1222-d contract"):
                gate.query(torch.zeros(4, 5093))

    def test_gate_dispatches_the_privileged_loader(self):
        from unittest.mock import patch

        from scaldp.supervision.guided_kd import TeacherGate

        teacher = torch.nn.Identity()
        teacher.normalization = {"kind": "privileged"}
        teacher.contract = SimpleNamespace(
            observation_dim=1222,
            action_dim=12,
            joint_order=tuple(JOINT_ORDER),
            action_scale=tuple(ACTION_SCALE),
            action_offset=tuple(ACTION_OFFSET),
        )
        teacher.model = SimpleNamespace(
            obs_normalizer=SimpleNamespace(
                mean=torch.zeros(1222), count=torch.tensor(1)
            )
        )
        with tempfile.TemporaryDirectory() as temp:
            config = privileged_config(temp, checkpoint="synthetic.pt", sha=DIGEST)
        settings = parse_guided_settings(config)
        with (
            patch("scaldp.supervision.guided_kd.sha256", return_value=DIGEST),
            patch(
                "scaldp.supervision.privileged_teacher.load_privileged_ppo_teacher",
                return_value=teacher,
            ) as privileged_loader,
            patch(
                "scaldp.supervision.depth_teacher.load_depth_ppo_teacher"
            ) as depth_loader,
            patch("scaldp.supervision.ppo.load_ppo_teacher") as mlp_loader,
        ):
            gate = TeacherGate(
                settings,
                task_id=TASK,
                terrain_family="stairs",
                teacher_observation_dim=1222,
                device="cpu",
            )
        privileged_loader.assert_called_once_with(
            "synthetic.pt", DIGEST, task_id=TASK, device=torch.device("cpu")
        )
        depth_loader.assert_not_called()
        mlp_loader.assert_not_called()
        self.assertIs(gate.teacher, teacher)

    def _runner(self, gate, stats):
        from scaldp.runs.runner import CTrudiMjlabRunner

        critic_rows = torch.full((2, 1222), 3.0)
        packed = torch.full((2, 5093), 7.0)

        class Env:
            device = "cpu"
            episode_length_buf = torch.zeros(2)
            stepped = False

            def teacher_observations(self):
                return packed

            def critic_observations(self):
                self.read_critic_before_step = not self.stepped
                return critic_rows

            def step(self, action):
                self.stepped = True
                return (
                    torch.zeros(2, 5093),
                    torch.zeros(2, 1222),
                    torch.zeros(2),
                    torch.zeros(2, dtype=torch.bool),
                    torch.zeros(2, dtype=torch.bool),
                    {},
                )

        class Trainer:
            actor = SimpleNamespace(action_b=torch.zeros(12), action_c=torch.ones(12))
            columns = None

            def normalize_collection(self, actor, critic):
                return actor, critic

            def action_and_value(self, actor, critic, sampler):
                return torch.zeros(2, 12), torch.zeros(2)

            def add_transition(self, *args, guided_kd_columns=None, **kwargs):
                self.columns = guided_kd_columns

            def update(self):
                return {}

        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env, runner.trainer = Env(), Trainer()
        runner.config = {
            "task_id": TASK,
            "terrain_family": "stairs",
            "training": {"rollout_steps": 1},
            "contract": {
                "actor_observation_dim": 47,
                "critic_observation_dim": 1222,
                "teacher_observation_dim": 1222,
                "teacher_kind": "privileged_critic",
            },
        }
        runner.actor_raw, runner.critic_raw = packed.clone(), critic_rows.clone()
        runner.actor_obs, runner.critic_obs = runner.actor_raw, runner.critic_raw
        runner.episode_return, runner.episode_length = torch.zeros(2), torch.zeros(2)
        runner.curriculum_audit, runner._double_normalizer_update = None, False
        runner._guided_gate, runner._guided_collection_stats = gate, stats
        return runner, critic_rows, packed

    def test_collection_queries_the_critic_group_row(self):
        class Gate:
            routing = None

            def query(self, observation):
                self.observation = observation.clone()
                return torch.full((observation.shape[0], 12), 0.5)

        stats = SimpleNamespace(observe=lambda *args: None, drain=lambda: {})
        runner, critic_rows, packed = self._runner(Gate(), stats)
        runner.collect_and_update()
        self.assertTrue(runner.env.read_critic_before_step)
        self.assertTrue(torch.equal(runner._guided_gate.observation, critic_rows))
        self.assertFalse(torch.equal(runner._guided_gate.observation, packed))
        self.assertTrue(
            torch.equal(
                runner.trainer.columns["teacher_actions"], torch.full((2, 12), 0.5)
            )
        )
        self.assertTrue(bool(runner.trainer.columns["teacher_valid"].all()))

    def test_zero_lambda_privileged_kind_never_queries_during_collection(self):
        from unittest import mock

        built = []

        class Gate:
            routing = None

            def __init__(self, settings, **kwargs):
                self.kwargs, self.queries = kwargs, 0
                built.append(self)

            def validate_environment(self, env):
                return {}

            def query(self, *args):
                self.queries += 1
                raise AssertionError("lambda 0 queried the teacher during collection")

        runner, _, _ = self._runner(None, None)
        runner.trainer.guided_settings = SimpleNamespace(
            active=False,
            teacher_action_distance=True,
            routing=None,
            teacher=SimpleNamespace(
                observation_dim=runner.config["contract"]["critic_observation_dim"]
            ),
        )
        with mock.patch("scaldp.supervision.guided_kd.TeacherGate", Gate):
            runner._setup_guided_teacher(runner.env)
        self.assertEqual(len(built), 1)
        # Blocker 2: the dim comes from contract.critic_observation_dim, not from a
        # hard-coded literal; the assertion reads the config so the real plumbing runs.
        self.assertEqual(
            built[0].kwargs["teacher_observation_dim"],
            runner.config["contract"]["critic_observation_dim"],
        )
        self.assertIsNone(runner._guided_collection_stats)
        runner.collect_and_update()
        self.assertEqual(built[0].queries, 0)
        self.assertIsNone(runner.trainer.columns)

    def test_setup_guided_teacher_refuses_spec_critic_dim_mismatch(self):
        from dataclasses import replace as dataclass_replace

        from scaldp.supervision.config import parse_guided_settings

        with tempfile.TemporaryDirectory() as temp:
            settings = parse_guided_settings(privileged_config(temp))
        drifted = dataclass_replace(
            settings,
            teacher=dataclass_replace(
                settings.teacher, observation_dim=settings.teacher.observation_dim + 1
            ),
        )
        runner, _, _ = self._runner(None, None)
        runner.trainer.guided_settings = drifted
        with self.assertRaisesRegex(
            ValueError, "observation_dim 1223 .*critic_observation_dim 1222"
        ):
            runner._setup_guided_teacher(runner.env)

    def test_teacher_input_privileged_route_and_legacy_routes(self):
        from scaldp.runs.runner import CTrudiMjlabRunner

        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.config = {
            "contract": {
                "actor_observation_dim": 47,
                "teacher_observation_dim": 1222,
                "teacher_kind": "privileged_critic",
            }
        }
        with self.assertRaisesRegex(RuntimeError, "cached critic observations"):
            runner._teacher_input(object(), torch.zeros(2, 47))
        critic_rows = torch.zeros(2, 1222)
        env = SimpleNamespace(
            critic_observations=lambda: critic_rows,
            teacher_observations=lambda: torch.zeros(2, 5093),
        )
        self.assertIs(runner._teacher_input(env, torch.zeros(2, 47)), critic_rows)
        runner.config = {
            "contract": {"actor_observation_dim": 47, "teacher_observation_dim": 5093}
        }
        packed = runner._teacher_input(env, torch.zeros(2, 47))
        self.assertEqual(tuple(packed.shape), (2, 5093))
        runner.config = {"contract": {"actor_observation_dim": 47}}
        actor_raw = torch.zeros(2, 47)
        self.assertIs(runner._teacher_input(env, actor_raw), actor_raw)


class StampVerificationTests(unittest.TestCase):
    """Gap 3: the checkpoint stamp must agree with the run's TeacherSpec."""

    def _gate(self, temp, **stamp_overrides):
        from scaldp.supervision.guided_kd import TeacherGate

        path, digest, _ = write_checkpoint(temp, seed=5, **stamp_overrides)
        settings = parse_guided_settings(
            privileged_config(temp, checkpoint=path, sha=digest)
        )
        gate = TeacherGate(
            settings,
            task_id=TASK,
            terrain_family="stairs",
            teacher_observation_dim=1222,
            device="cpu",
        )
        return gate

    def test_good_stamp_passes_and_joint_order_mismatch_refuses(self):
        from scaldp.supervision.guided_kd import TeacherGateError

        with tempfile.TemporaryDirectory() as temp:
            gate = self._gate(temp)
            gate._verify_privileged_stamp(gate.spec)  # the aligned stamp verifies
            swapped = list(JOINT_ORDER)
            swapped[0], swapped[1] = swapped[1], swapped[0]
            with self.assertRaisesRegex(TeacherGateError, "joint order"):
                self._gate(temp, joint_order=swapped)

    def test_action_scale_mismatch_refuses(self):
        from scaldp.supervision.guided_kd import TeacherGateError

        with tempfile.TemporaryDirectory() as temp:
            scale = list(ACTION_SCALE)
            scale[3] = 0.5
            with self.assertRaisesRegex(TeacherGateError, "action_scale"):
                self._gate(temp, action_scale=scale)

    def test_action_offset_mismatch_refuses(self):
        from scaldp.supervision.guided_kd import TeacherGateError

        with tempfile.TemporaryDirectory() as temp:
            offset = list(ACTION_OFFSET)
            offset[7] = offset[7] + 0.01
            with self.assertRaisesRegex(TeacherGateError, "action_offset"):
                self._gate(temp, action_offset=offset)

    def test_spec_action_dim_mismatch_refuses(self):
        from dataclasses import replace as dataclass_replace

        from scaldp.supervision.guided_kd import TeacherGate, TeacherGateError
        from scaldp.supervision.config import parse_guided_settings

        with tempfile.TemporaryDirectory() as temp:
            path, digest, _ = write_checkpoint(temp, seed=6)
            settings = parse_guided_settings(
                privileged_config(temp, checkpoint=path, sha=digest)
            )
            drifted = dataclass_replace(
                settings, teacher=dataclass_replace(settings.teacher, action_dim=13)
            )
            with self.assertRaisesRegex(
                TeacherGateError, "action_dim 12 != teacher spec 13"
            ):
                TeacherGate(
                    drifted,
                    task_id=TASK,
                    terrain_family="stairs",
                    teacher_observation_dim=1222,
                    device="cpu",
                )

    def test_spec_observation_dim_mismatch_refuses(self):
        from dataclasses import replace as dataclass_replace

        from scaldp.supervision.guided_kd import TeacherGate, TeacherGateError
        from scaldp.supervision.config import parse_guided_settings

        with tempfile.TemporaryDirectory() as temp:
            path, digest, _ = write_checkpoint(temp, seed=7)
            settings = parse_guided_settings(
                privileged_config(temp, checkpoint=path, sha=digest)
            )
            drifted = dataclass_replace(
                settings,
                teacher=dataclass_replace(settings.teacher, observation_dim=5093),
            )
            with self.assertRaisesRegex(
                TeacherGateError, "observation_dim 1222 != teacher spec 5093"
            ):
                TeacherGate(
                    drifted,
                    task_id=TASK,
                    terrain_family="stairs",
                    teacher_observation_dim=5093,
                    device="cpu",
                )

    def test_normalizer_stats_must_exist_at_contract_width(self):
        from scaldp.supervision.guided_kd import TeacherGateError

        with tempfile.TemporaryDirectory() as temp:
            gate = self._gate(temp)
            gate._verify_privileged_stamp(gate.spec)
            gate.teacher.model.obs_normalizer.count.fill_(0)
            with self.assertRaisesRegex(TeacherGateError, "normalizer stats"):
                gate._verify_privileged_stamp(gate.spec)
            gate.teacher.model.obs_normalizer = torch.nn.Identity()
            with self.assertRaisesRegex(TeacherGateError, "normalizer stats"):
                gate._verify_privileged_stamp(gate.spec)


class AdapterCriticCacheTests(unittest.TestCase):
    def test_adapter_caches_the_critic_group_separately(self):
        from scaldp.envs.mjlab import MjlabAdapter
        from scaldp.tasks import get_task_spec

        adapter = MjlabAdapter.__new__(MjlabAdapter)
        adapter.task_id, adapter.task_spec = TASK, get_task_spec(TASK)
        adapter._teacher_observation = None
        adapter._critic_observation = None
        with self.assertRaisesRegex(RuntimeError, "no cached critic observation"):
            adapter.critic_observations()
        generator = torch.Generator().manual_seed(0)
        groups = {
            "actor": torch.randn(3, 47, generator=generator),
            "camera": torch.rand(3, 1, 58, 87, generator=generator) - 0.5,
            "critic": torch.randn(3, 1222, generator=generator),
        }
        actor, critic = adapter.refresh_observations(groups)
        self.assertTrue(torch.equal(critic, groups["critic"]))
        cached = adapter.critic_observations()
        self.assertTrue(torch.equal(cached, groups["critic"]))
        self.assertNotEqual(cached.data_ptr(), groups["critic"].data_ptr())
        teacher_before = adapter.teacher_observations()
        adapter.refresh_observations(groups | {"critic": groups["critic"] + 1.0})
        self.assertTrue(
            torch.equal(adapter.critic_observations(), groups["critic"] + 1.0)
        )
        self.assertTrue(torch.equal(adapter.teacher_observations(), teacher_before))
        self.assertEqual(tuple(actor.shape), (3, 5093))


class KdUpdateTests(unittest.TestCase):
    def test_kd_update_runs_with_the_privileged_gate(self):
        from scaldp.trainers.base import create_base_trainer
        from scaldp.observations.depth_transport import PROPRIO_DIM, TRANSPORT_DIM
        from scaldp.supervision.guided_kd import TeacherGate
        from scaldp.supervision.privileged_teacher import load_privileged_ppo_teacher

        with tempfile.TemporaryDirectory() as temp:
            path, digest, _ = write_checkpoint(temp)
            teacher = load_privileged_ppo_teacher(
                path, digest, task_id=TASK, device="cpu"
            )

            class Gate:
                routing = None

                def __init__(self):
                    self.teacher = teacher

                def validate_environment(self, env):
                    return {}

                @torch.no_grad()
                def query(self, observation):
                    return self.teacher(observation)

            gate = Gate()
            with tempfile.TemporaryDirectory() as temp:
                config = privileged_config(
                    temp,
                    overrides={
                        "guided_distillation": {"smoothing_std": 0.1},
                        "training": {"rollout_steps": 2, "epochs": 1, "minibatches": 1},
                        "network": {
                            "actor_width": 8,
                            "critic_width": 8,
                            "auxiliary_feature_dim": 4,
                            "critic_atoms": 5,
                        },
                    },
                )
            trainer = create_base_trainer(config, 4, "cpu")
            self.assertTrue(trainer.guided_settings.active)
            self.assertEqual(trainer.guided_settings.teacher.loader, "privileged_ppo")

            rows = 4
            critic_rows = (
                torch.arange(rows * 1222, dtype=torch.float32).view(rows, 1222) / 1000
            )
            targets = gate.query(critic_rows)
            self.assertEqual(tuple(targets.shape), (rows, 12))
            valid = torch.ones(rows, dtype=torch.bool)
            for step in range(2):
                actor = torch.zeros(rows, TRANSPORT_DIM)
                actor[:, :PROPRIO_DIM] = torch.arange(rows).view(-1, 1) / 10 + step
                actor[:, PROPRIO_DIM:] = torch.tensor([0.125, 0.25, 0.5, 0.75])[:, None]
                next_actor = actor.clone()
                next_actor[:, PROPRIO_DIM:] += 0.03125
                actor_obs, critic_obs = trainer.normalize_collection(actor, critic_rows)
                next_actor_obs, next_critic_obs = trainer.normalize_collection(
                    next_actor, critic_rows.clone()
                )
                trainer.add_transition(
                    actor_obs,
                    critic_obs,
                    next_actor_obs,
                    next_critic_obs,
                    torch.zeros(rows, 12),
                    torch.tensor([1.0, 0.5, 1.5, 0.75]),
                    torch.zeros(rows, dtype=torch.bool),
                    torch.zeros(rows, dtype=torch.bool),
                    torch.zeros(rows),
                    torch.zeros(rows),
                    torch.full((rows,), step, dtype=torch.long),
                    guided_kd_columns={
                        "teacher_actions": targets,
                        "teacher_valid": valid.clone(),
                    },
                )
            metrics = trainer.update()
            self.assertTrue(torch.equal(trainer.storage.teacher_actions[0], targets))
            self.assertEqual(metrics["guided_kd/active_fraction"], 1.0)
            self.assertTrue(math.isfinite(metrics["guided_kd/loss_weighted"]))
            self.assertTrue(math.isfinite(metrics["actor_loss"]))
            self.assertTrue(math.isfinite(metrics["critic_loss"]))


class PreflightMetadataTests(unittest.TestCase):
    def test_teacher_metadata_only_when_privileged_is_set(self):
        from scaldp.eval.preflight import prepare_trudi
        from scaldp.config import load_config

        record = prepare_trudi(load_config(KD001))
        self.assertNotIn("teacher_kind", record)
        self.assertNotIn("teacher_loader", record)
        privileged_record = prepare_trudi(load_config(PRIVILEGED_KD001))
        self.assertEqual(privileged_record["teacher_kind"], "privileged_critic")
        self.assertEqual(privileged_record["teacher_loader"], "privileged_ppo")
        stripped = {
            key: value
            for key, value in privileged_record.items()
            if key not in ("teacher_kind", "teacher_loader")
        }
        self.assertEqual(stripped, record)

    def test_resume_comparison_covers_teacher_metadata(self):
        from scaldp.eval.preflight import PreflightError, prepare_trudi
        from scaldp.config import load_config

        privileged = load_config(PRIVILEGED_KD001)
        privileged_record = prepare_trudi(privileged)
        record = prepare_trudi(load_config(KD001))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model_10.pt"
            torch.save({"metadata": {"eval_preflight": privileged_record}}, path)
            again = prepare_trudi(privileged, resume=str(path))
            self.assertEqual(again["teacher_loader"], "privileged_ppo")
            torch.save({"metadata": {"eval_preflight": record}}, path)
            with self.assertRaisesRegex(PreflightError, "resume teacher_kind"):
                prepare_trudi(privileged, resume=str(path))


if __name__ == "__main__":
    unittest.main()
