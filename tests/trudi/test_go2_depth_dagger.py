"""Target routing and gate tests for Go2 depth DAgger."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.config import load_config, load_config_mapping, validate_config
from scaldp.supervision.guided_kd import TeacherGateError, resolve_guided_config
from scaldp.supervision.config import parse_guided_settings
from scaldp.supervision.manifests import CANONICAL_FAMILIES, sha256
from scaldp.trainers.depth_dagger import (
    DepthDaggerRunner,
    RoutedDepthTargets,
)

ROOT = Path(__file__).resolve().parents[2]
TASKS = tuple(
    f"Unitree-Go2-{name}-G1Cmd" for name in ("Stairs", "Slopes", "RandomRough", "Waves")
)
JOINTS = tuple(
    f"{leg}_{joint}_joint"
    for leg in ("FL", "FR", "RL", "RR")
    for joint in ("hip", "thigh", "calf")
)


def _fixture(root: Path):
    specialists = {}
    for index, (family, task) in enumerate(zip(CANONICAL_FAMILIES, TASKS, strict=True)):
        path = root / f"artifacts/{family}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        first = torch.zeros(16, 234)
        first[0, 0] = 1.0
        last = torch.zeros(12, 16)
        last[:, 0] = 1.0
        torch.save(
            {
                "actor_state_dict": {
                    "mlp.0.weight": first,
                    "mlp.0.bias": torch.zeros(16),
                    "mlp.2.weight": last,
                    "mlp.2.bias": torch.full((12,), float(index + 2)),
                    "obs_normalizer._mean": torch.full((1, 234), float(index)),
                    "obs_normalizer._var": torch.ones(1, 234),
                    "obs_normalizer._std": torch.ones(1, 234),
                    "obs_normalizer.count": torch.tensor(10.0),
                    "distribution.std_param": torch.full((12,), 0.1),
                }
            },
            path,
        )
        specialists[family] = {
            "terrain_family": family,
            "task_id_as_trained": task,
            "checkpoint": {"path": f"{family}.pt", "sha256": sha256(path)},
        }
    manifest = root / "configs/fake.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps({"artifact_root": "artifacts", "specialists": specialists})
    )
    config = load_config(ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml")
    config["guided_distillation"]["teacher"]["manifest"] = "configs/fake.json"
    resolve_guided_config(config, None, root)
    return parse_guided_settings(config), root / "artifacts/rough.pt"


def dagger_fixture_config():
    """Admit the test's routed scan teachers without changing the historical producer YAML."""
    config = load_config_mapping(ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml")
    config["terrain"]["families"] = list(CANONICAL_FAMILIES)
    config["contract"].update(teacher_kind="scan_actor", teacher_observation_dim=234)
    validate_config(config)
    return config


def _env(*, bad_joint: bool = False, bad_scale: bool = False):
    names = list(JOINTS[::-1] if bad_joint else JOINTS)
    scale = torch.full((12,), 0.5 if bad_scale else 0.25)
    offset = torch.tensor([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8] * 2)
    term = SimpleNamespace(_target_names=names, scale=scale, offset=offset)
    return SimpleNamespace(
        action_manager=SimpleNamespace(total_action_dim=12, get_term=lambda _: term)
    )


class RoutedTargetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings, self.rough_path = _fixture(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def _targets(self, **kwargs):
        return RoutedDepthTargets(
            self.settings,
            env=kwargs.pop("env", _env()),
            oracle_families=kwargs.pop("families", CANONICAL_FAMILIES),
            device="cpu",
        )

    def test_four_experts_route_raw_means_and_preserve_validity_without_gradients(self):
        routed = self._targets()
        raw = torch.zeros(4, 234)
        raw[:, 0] = 10.0
        targets, valid = routed.query(
            raw, torch.arange(4), torch.tensor([True, True, True, False])
        )
        self.assertEqual(targets.shape, (4, 12))
        self.assertTrue(torch.isfinite(targets).all())
        self.assertTrue((targets > 1.0).all())
        self.assertEqual(valid.tolist(), [True, True, True, False])
        for index, expert in enumerate(routed.gate.experts):
            self.assertTrue(
                torch.equal(targets[index], expert(raw[index : index + 1])[0])
            )
            self.assertTrue(
                all(parameter.grad is None for parameter in expert.parameters())
            )
        self.assertFalse(targets.requires_grad)

    def test_bad_routes_contract_units_and_shapes_fail_closed(self):
        with self.assertRaises(TeacherGateError):
            self._targets(families=CANONICAL_FAMILIES[::-1])
        for env in (_env(bad_joint=True), _env(bad_scale=True)):
            with self.subTest(env=env), self.assertRaises(TeacherGateError):
                self._targets(env=env)
        routed = self._targets()
        with self.assertRaises(TeacherGateError):
            routed.query(
                torch.zeros(2, 233),
                torch.zeros(2, dtype=torch.long),
                torch.ones(2, dtype=torch.bool),
            )

    def test_changed_checkpoint_digest_is_refused(self):
        self.rough_path.write_bytes(self.rough_path.read_bytes() + b"tamper")
        with self.assertRaises(TeacherGateError):
            self._targets()


class OnlineCollectionTests(unittest.TestCase):
    def test_student_actions_keep_pre_step_groups_targets_and_masks_aligned(self):
        class Raw:
            def __init__(self):
                self.frame, self.actions = 0, []

            def result(self):
                n, x = 2, self.frame
                return {
                    "actor": torch.full((n, 47), float(x)),
                    "camera": torch.full((n, 1, 58, 87), -0.4 + x / 100),
                    "critic": torch.zeros(n, 1222),
                }, {}

            def reset(self):
                self.frame = 0
                return self.result()

            def step(self, action):
                self.actions.append(action.clone())
                self.frame += 1
                reset = self.frame == 8
                if reset:
                    self.frame = 0
                obs, info = self.result()
                return (
                    obs,
                    torch.zeros(2),
                    torch.zeros(2, dtype=torch.bool),
                    torch.full((2,), reset, dtype=torch.bool),
                    {"log": {"Episode_Reward/progress": 0.5}} if reset else info,
                )

        class Env:
            device, num_envs = torch.device("cpu"), 2

            def __init__(self):
                self.env, self.teacher = Raw(), None

            def refresh_observations(self, obs, info):
                self.teacher = torch.full((2, 234), float(self.env.frame))

            def teacher_observations(self):
                return self.teacher

            def terrain_labels(self):
                return SimpleNamespace(
                    labels=torch.full((2,), self.env.frame % 4),
                    valid=torch.full((2,), self.env.frame != 3, dtype=torch.bool),
                )

        class Targets:
            def query(self, raw, labels, valid):
                return labels.float()[:, None].expand(-1, 12) + 2, valid

        class Student(torch.nn.Module):
            def forward(self, obs):
                return torch.full((2, 12), 0.125)

        env = Env()
        runner = DepthDaggerRunner(env, None, targets=Targets())
        runner.student = Student()
        summary = runner.collect_rollout()
        self.assertEqual(summary["transitions"], 48)
        self.assertEqual(summary["dagger/oracle/invalid_rows"], 6)
        self.assertAlmostEqual(summary["dagger/oracle/valid_fraction"], 42 / 48)
        self.assertEqual(
            sum(
                summary[f"dagger/oracle/count_{family}"]
                for family in CANONICAL_FAMILIES
            ),
            42,
        )
        self.assertEqual(
            summary["dagger/oracle/share_stairs"]
            + summary["dagger/oracle/share_slopes"]
            + summary["dagger/oracle/share_rough"]
            + summary["dagger/oracle/share_waves"],
            1.0,
        )
        self.assertEqual(summary["Train/mean_episode_length"], 8.0)
        self.assertEqual(summary["Episode_Reward/progress"], 0.5)
        self.assertTrue(
            all(
                torch.equal(action, torch.full((2, 12), 0.125))
                for action in env.env.actions
            )
        )
        expected = [2 + float(i % 4) for i in range(8)] + [
            2 + float(i % 4) for i in range(16)
        ]
        self.assertEqual(runner.storage.privileged_actions[:, 0, 0].tolist(), expected)
        self.assertEqual(runner.valid[3].tolist(), [False, False])
        self.assertTrue(runner.storage.dones[7].bool().all())
        self.assertEqual(
            runner.storage.observations[8]["actor"][:, 0].tolist(), [0.0, 0.0]
        )
        self.assertEqual(
            runner.storage.observations[7]["actor"][:, 0].tolist(), [7.0, 7.0]
        )
        self.assertTrue(
            torch.allclose(
                runner.storage.observations[7]["camera"][:, 0, 0, 0],
                torch.tensor([-0.33, -0.33]),
            )
        )


class MaskedUpdateTests(unittest.TestCase):
    def setUp(self):
        from tensordict import TensorDict
        from rsl_rl.models import CNNModel
        from rsl_rl.storage import RolloutStorage

        torch.manual_seed(13)
        self.runner = object.__new__(DepthDaggerRunner)
        r = self.runner
        r.device, r.steps, r.env = torch.device("cpu"), 24, SimpleNamespace(num_envs=2)
        r.obs = TensorDict(
            {"actor": torch.zeros(2, 47), "camera": torch.zeros(2, 1, 58, 87)},
            batch_size=[2],
        )
        r.groups = {"student": ["actor", "camera"]}
        r.student = CNNModel(
            r.obs,
            r.groups,
            "student",
            12,
            hidden_dims=(16,),
            obs_normalization=True,
            distribution_cfg=None,
            cnn_cfg={
                "output_channels": [4, 8, 8],
                "kernel_size": [5, 3, 3],
                "stride": [2, 2, 2],
                "padding": "zeros",
                "activation": "elu",
                "max_pool": [False] * 3,
                "global_pool": "avg",
            },
        )
        r.storage = RolloutStorage("distillation", 2, 24, r.obs, [12], device="cpu")
        r.valid = torch.zeros(24, 2, dtype=torch.bool)
        r.optimizer, r.max_grad_norm = (
            torch.optim.Adam(r.student.parameters(), lr=1e-3),
            1.0,
        )
        r.optimizer_steps = r.completed_cycles = r.transitions = 0
        self.rows = []
        for _ in range(24):
            actor = torch.randn(2, 47)
            actor[1].fill_(100)
            camera = torch.rand(2, 1, 58, 87) - 0.5
            self.rows.append((actor, camera, None))
        r.student.update_normalization(
            TensorDict(
                {"actor": torch.cat([row[0] for row in self.rows])}, batch_size=[48]
            )
        )
        for index, (actor, camera, _) in enumerate(self.rows):
            obs = TensorDict({"actor": actor, "camera": camera}, batch_size=[2])
            with torch.no_grad():
                target = r.student(obs)[0].clone() + 0.5
            self.rows[index] = (actor, camera, target)

    def fill(self, valid=True):
        r = self.runner
        r.storage.clear()
        r.valid.zero_()
        for t, (actor, camera, target) in enumerate(self.rows):
            r.storage.observations[t]["actor"].copy_(actor)
            r.storage.observations[t]["camera"].copy_(camera)
            r.storage.privileged_actions[t, 0].copy_(target)
            r.storage.privileged_actions[t, 1].fill_(1e6)
            r.valid[t, 0] = valid
        r.storage.step = 24

    def test_valid_rows_only_drive_one_clipped_cnn_update_and_loss_falls(self):
        r = self.runner
        self.fill()
        seen, calls = [], []

        def record(_module, args):
            seen.append(args[0].batch_size[0])
            calls.append(args[0]["camera"].clone())

        hook = r.student.register_forward_pre_hook(record)
        first = r.update()
        hook.remove()
        self.assertEqual(seen, [1] * 24)
        self.assertTrue(
            all(
                torch.equal(image, r.storage.observations[t]["camera"][:1])
                for t, image in enumerate(calls)
            )
        )
        self.assertEqual(first["valid"], 24)
        self.assertFalse(first["skipped"])
        self.assertEqual(r.student.obs_normalizer._mean.shape[-1], 47)
        self.assertTrue(
            all(int(state["step"]) == 1 for state in r.optimizer.state.values())
        )
        self.assertTrue(
            all(
                p.grad is None or torch.isfinite(p.grad).all()
                for p in r.student.parameters()
            )
        )
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in r.student.cnns.parameters()
            )
        )
        self.assertFalse(r.storage.privileged_actions.requires_grad)
        self.fill()
        second = r.update()
        self.assertLess(second["loss"], first["loss"])
        self.assertEqual(r.storage.step, 0)

    def test_zero_valid_rows_clear_without_forward_or_optimizer_drift(self):
        r = self.runner
        self.fill()
        r.update()
        self.fill(valid=False)
        weights = [p.detach().clone() for p in r.student.parameters()]
        state = [
            {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in row.items()}
            for row in r.optimizer.state.values()
        ]
        calls = []
        hook = r.student.register_forward_pre_hook(lambda *_: calls.append(1))
        result = r.update()
        hook.remove()
        self.assertEqual(result, {"loss": None, "valid": 0, "skipped": True})
        self.assertEqual(calls, [])
        self.assertEqual(r.storage.step, 0)
        self.assertTrue(
            all(torch.equal(a, b) for a, b in zip(weights, r.student.parameters()))
        )
        self.assertEqual(len(state), len(r.optimizer.state))
        for saved, current in zip(state, r.optimizer.state.values()):
            self.assertTrue(
                all(
                    torch.equal(v, current[k])
                    if isinstance(v, torch.Tensor)
                    else v == current[k]
                    for k, v in saved.items()
                )
            )


class DaggerCheckpointSchemaTests(unittest.TestCase):
    def setUp(self):
        self._configure(dagger_fixture_config())

    def _configure(self, config):
        from tensordict import TensorDict

        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        settings, _ = _fixture(root)
        self.config = config
        self.config["guided_distillation"]["teacher"]["manifest"] = "configs/fake.json"
        resolve_guided_config(self.config, None, root)
        r = self.runner = object.__new__(DepthDaggerRunner)
        r.device, r.groups = torch.device("cpu"), {"student": ["actor", "camera"]}
        r.obs = TensorDict(
            {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
            batch_size=[1],
        )
        r.student = DepthDaggerRunner._make_student(r.obs, r.device)
        r.optimizer = torch.optim.Adam(r.student.parameters(), lr=1e-3)
        r.resolved_config, r.repo_root = self.config, root
        r.targets = SimpleNamespace(gate=SimpleNamespace(routing=settings.routing))
        r.storage, r.valid = (
            SimpleNamespace(step=0),
            torch.zeros(24, 1, dtype=torch.bool),
        )
        r.completed_cycles, r.optimizer_steps, r.transitions = 3, 2, 48

    def tearDown(self):
        self.tmp.cleanup()

    def test_eval_roundtrip_strict_schema_and_no_expert_dependency(self):
        r = self.runner
        payload = r.checkpoint_payload()
        obs = {"actor": torch.randn(2, 47), "camera": torch.rand(2, 1, 58, 87) - 0.5}
        restored = DepthDaggerRunner.from_checkpoint(payload)
        self.assertFalse(hasattr(restored, "targets"))
        self.assertTrue(torch.equal(r.act(obs), restored.act(obs)))
        self.assertEqual(
            payload["schemas"]["observation"]["camera"]["normalized_range"], [-0.5, 0.5]
        )
        bad = copy.deepcopy(payload)
        bad["resolved_config"]["task_id"] = "state-student"
        with self.assertRaises(ValueError):
            DepthDaggerRunner.from_checkpoint(bad)
        bad = copy.deepcopy(payload)
        bad["schemas"]["observation"]["camera"]["fovy"] = 57
        with self.assertRaises(ValueError):
            DepthDaggerRunner.from_checkpoint(bad)
        r = self.runner
        r.storage.step = 1
        with self.assertRaises(RuntimeError):
            r.checkpoint_payload()
        r.storage.step = 0
        payload = r.checkpoint_payload()
        del payload["schemas"]["action"]
        with self.assertRaises(ValueError):
            DepthDaggerRunner.from_checkpoint(payload)


class DaggerCheckpointCliTests(unittest.TestCase):
    def test_smoke_caps_cover_exact_budget_and_resumed_clocks(self):
        from scaldp.runs.launch_depth_dagger import smoke_budget, stamp_resolved_budget

        self.assertEqual(smoke_budget(4096, 50), 4_915_200)
        config = {"training": {"rollout_steps": 128, "total_transitions": 4_718_592}}
        stamp_resolved_budget(config, 4096, 50)
        self.assertEqual(
            (
                config["resolved_num_envs"],
                config["training"]["rollout_steps"],
                config["training"]["total_transitions"],
            ),
            (4096, 24, 4_915_200),
        )
        stamp_resolved_budget(config, 4096, 30, completed_cycles=20)
        self.assertEqual(config["training"]["total_transitions"], 4_915_200)
        for args in ((4096, 51), (5000, 42)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                smoke_budget(*args)
        with self.assertRaises(ValueError):
            smoke_budget(1, 1, completed_cycles=50)
        with self.assertRaises(ValueError):
            smoke_budget(1, 1, prior_transitions=5_000_000)

    def test_dry_run_resolves_absolute_paths_without_constructing_environment(self):
        import contextlib
        import io
        from unittest.mock import patch
        from scaldp.runs import launch_depth_dagger as cli

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_path = root / "config.yaml"
            config_path.touch()
            manifest = root / "manifest.json"
            manifest.touch()
            output = root / "run"
            config = {
                "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
                "algorithm_profile": "canonical_reverse_base",
                "logging": {"eval": {}},
                "training": {"rollout_steps": 128, "total_transitions": 4_718_592},
                "guided_distillation": {"teacher": {"manifest": str(manifest)}},
            }
            stdout = io.StringIO()
            with (
                patch("scaldp.config.load_config", return_value=config),
                patch("scaldp.supervision.guided_kd.resolve_guided_config"),
                patch("scaldp.supervision.config.parse_guided_settings"),
                patch.object(cli, "_seed"),
                patch.object(DepthDaggerRunner, "from_config") as build,
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(
                    cli.main(
                        [
                            "--config",
                            str(config_path),
                            "--output",
                            str(output),
                            "--num-envs",
                            "4096",
                            "--updates",
                            "50",
                            "--dry-run",
                        ]
                    ),
                    0,
                )
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["transitions"], 4_915_200)
            self.assertEqual(
                (
                    config["resolved_num_envs"],
                    config["training"]["rollout_steps"],
                    config["training"]["total_transitions"],
                ),
                (4096, 24, 4_915_200),
            )
            self.assertEqual(result["manifest"], str(manifest))
            self.assertFalse(output.exists())
            build.assert_not_called()

    def test_cli_rejects_relative_output(self):
        from scaldp.runs.launch_depth_dagger import main

        with self.assertRaisesRegex(ValueError, "output path must be absolute"):
            main(["--output", "relative-run", "--dry-run"])


class DaggerIntegrationTests(unittest.TestCase):
    def test_collect_update_checkpoint_and_eval_preserve_routing_clocks(self):
        class Raw:
            def __init__(self):
                self.frame, self.actions = 0, []
                self.action_manager = _env().action_manager

            def result(self):
                n, frame = 2, self.frame
                return {
                    "actor": torch.full((n, 47), float(frame)),
                    "camera": torch.full((n, 1, 58, 87), -0.4 + frame / 100),
                    "critic": torch.zeros(n, 1222),
                }, {}

            def reset(self):
                self.frame = 0
                return self.result()

            def step(self, action):
                self.actions.append(action.clone())
                self.frame += 1
                done = self.frame == 8
                if done:
                    self.frame = 0
                return (
                    self.result()[0],
                    torch.zeros(2),
                    torch.zeros(2, dtype=torch.bool),
                    torch.full((2,), done),
                    {},
                )

        class Env:
            device, num_envs = torch.device("cpu"), 2

            def __init__(self):
                self.env, self.teacher = Raw(), None
                self.raw_rows, self.labels = [], []

            def refresh_observations(self, obs, _info):
                self.teacher = torch.stack(
                    [torch.full((234,), self.env.frame + i + 1.0) for i in range(2)]
                )

            def teacher_observations(self):
                self.raw_rows.append(self.teacher.clone())
                return self.teacher

            def terrain_labels(self):
                frame = self.env.frame
                labels = torch.tensor([frame % 4, (frame + 1) % 4])
                valid = torch.tensor([True, frame % 3 != 0])
                self.labels.append((labels, valid))
                return SimpleNamespace(labels=labels, valid=valid)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _fixture(root)
            config = dagger_fixture_config()
            config["guided_distillation"]["teacher"]["manifest"] = "configs/fake.json"
            resolve_guided_config(config, None, root)
            settings = parse_guided_settings(config)
            env = Env()
            runner = DepthDaggerRunner(
                env, settings, resolved_config=config, repo_root=root
            )
            cnn_before = [p.detach().clone() for p in runner.student.cnns.parameters()]
            teachers_before = [
                p.detach().clone() for p in runner.targets.gate.experts.parameters()
            ]
            collected = runner.collect_rollout()
            expected = [
                runner.targets.query(raw, labels, valid)[0]
                for raw, (labels, valid) in zip(env.raw_rows, env.labels, strict=True)
            ]
            torch.testing.assert_close(
                runner.storage.privileged_actions,
                torch.stack(expected),
                rtol=0,
                atol=1e-6,
            )
            self.assertEqual(int(runner.valid.sum()), 39)
            self.assertTrue(
                torch.equal(
                    runner.storage.observations[8]["actor"][:, 0], torch.zeros(2)
                )
            )
            self.assertTrue(bool(runner.storage.dones[[7, 15, 23]].bool().all()))
            update = runner.update()
            self.assertEqual(
                (
                    collected["transitions"],
                    update["valid"],
                    runner.transitions,
                    runner.completed_cycles,
                    runner.optimizer_steps,
                ),
                (48, 39, 48, 1, 1),
            )
            self.assertTrue(torch.isfinite(torch.tensor(update["loss"])))
            self.assertTrue(
                any(
                    not torch.equal(old, new)
                    for old, new in zip(cnn_before, runner.student.cnns.parameters())
                )
            )
            self.assertTrue(
                all(
                    torch.equal(old, new)
                    for old, new in zip(
                        teachers_before, runner.targets.gate.experts.parameters()
                    )
                )
            )
            probe = {"actor": torch.ones(2, 47), "camera": torch.zeros(2, 1, 58, 87)}
            action = runner.act(probe)
            restored = DepthDaggerRunner.from_checkpoint(runner.checkpoint_payload())
            self.assertTrue(torch.equal(action, restored.act(probe)))
            self.assertEqual(restored.completed_cycles, 0)
