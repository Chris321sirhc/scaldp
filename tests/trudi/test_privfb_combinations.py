"""PF4c (ruling item 6): the four-combination build test.

{actor_camera teacher, privileged teacher} x {no history, window}. Each
combination loads its committed config, builds the trainer, collects + updates
on CPU with a small env count, saves a checkpoint, reloads it (window
combinations through the eval load path), and queries the actions.

Stubbed vs real: the teachers are fixture checkpoints -- the privileged ones
through the PF2b stamp builder (``tests/trudi/test_privileged_train_task``,
which needs no staged artifacts), the actor_camera one a native rsl_rl
CNNModel checkpoint carrying the schema-2 stamp
(``tests/trudi/test_go2_depth_policy_adapters`` pattern); the real depth PPO
model_5086 is not staged in this worktree. The privileged x window combination
runs its collect + update on a REAL mjlab CPU environment through the real
``CTrudiMjlabRunner``; the other three drive the same runner collect loop over
a stub env (the ``tests/trudi/test_depth_window_storage.py`` RunnerOrder
shape). Trainer, gate, storage, update, save and reload are real in all four.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from tests.trudi.test_observation_specs import (
    KD001_RESOLVED_SHA,
    KD0_RESOLVED_SHA,
    _resolved_sha,
)

# Reached through the module object: importing the StampRoundTripTests class
# name would make this module's unittest discovery collect the PF2b suite too.
from tests.trudi import test_privileged_train_task as pf2b_fixture

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
KD001 = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
KD0 = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd0.yaml"
WINDOW = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_window_kd001.yaml"
PRIV = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_privileged_kd001.yaml"
PRIV_WINDOW = (
    ROOT / "configs/trudi/candidate_a_go2_depth_stairs_privileged_window_kd001.yaml"
)
N_ENVS = 2
ROLLOUT_STEPS = 4


# --------------------------------------------------------------------------------------
# Row builders (the stub env's observation stream; camera inside the sensor range)
# --------------------------------------------------------------------------------------


def proprio_row(step: int, env: int) -> torch.Tensor:
    return torch.full((47,), float(step)) + float(env) * 100.0


def camera_row(step: int, env: int) -> torch.Tensor:
    # (1, 58, 87): the shape _groups enforces for the camera group.
    return torch.full((1, 58, 87), (step * 0.01 + env * 0.002) - 0.3)


def packed_row(step: int, env: int) -> torch.Tensor:
    return torch.cat((proprio_row(step, env), camera_row(step, env).reshape(-1)))


def critic_row(step: int, env: int) -> torch.Tensor:
    return torch.full((1222,), float(step) + float(env) * 10.0)


def groups_batch() -> dict[str, torch.Tensor]:
    return {
        "actor": torch.stack([proprio_row(3, e) for e in range(N_ENVS)]),
        "camera": torch.stack([camera_row(3, e) for e in range(N_ENVS)]),
    }


# --------------------------------------------------------------------------------------
# Fixture teachers
# --------------------------------------------------------------------------------------


def write_privileged_teacher(directory: Path) -> tuple[Path, str]:
    """A privileged PPO checkpoint stamped by the PF2b builder (train.py)."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = pf2b_fixture.train_module()._privileged_teacher_stamp(
        pf2b_fixture.STAIRS_PRIV,
        pf2b_fixture.FakeEnv(),
        {"obs_groups": {"actor": ("critic",), "critic": ("critic",)}},
    )
    return pf2b_fixture.StampRoundTripTests()._write_checkpoint(str(directory), stamp)


def write_camera_teacher(directory: Path) -> tuple[Path, str]:
    """A native depth PPO checkpoint (CNNModel + the schema-2 stamp)."""
    from rsl_rl.models import CNNModel
    from src.tasks.velocity.config.go2.depth_rl_cfg import (
        unitree_go2_depth_ppo_runner_cfg,
    )
    from tensordict import TensorDict

    from scaldp.training_eval.depth_adapters import native_depth_checkpoint_stamp
    from scaldp.training_eval.policy_adapters import sha256

    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    cfg = unitree_go2_depth_ppo_runner_cfg()
    obs = TensorDict(
        {"actor": torch.zeros(2, 47), "camera": torch.zeros(2, 1, 58, 87)},
        batch_size=[2],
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
    with torch.no_grad():
        model.obs_normalizer.update(torch.randn(64, 47) * 0.1)
    path = Path(directory) / "camera_teacher.pt"
    torch.save(
        {
            "actor_state_dict": model.state_dict(),
            "infos": {"depth_schema": native_depth_checkpoint_stamp(TASK)},
        },
        path,
    )
    return path, sha256(path)


def pinned_config(
    base: Path, teacher: tuple[Path, str], directory: Path, **training
) -> dict:
    """The committed overlay with a fixture teacher pinned and its std rule resolved."""
    import yaml

    from scaldp.config import default_shared_path, load_config
    from scaldp.supervision.guided_kd import resolve_guided_config

    tree = yaml.safe_load(base.read_text(encoding="utf-8"))
    path, digest = teacher
    tree["guided_distillation"]["teacher"]["path"] = str(path)
    tree["guided_distillation"]["teacher"]["sha256"] = digest
    directory.mkdir(parents=True, exist_ok=True)
    copy = Path(directory) / base.name
    copy.write_text(yaml.safe_dump(tree, sort_keys=True), encoding="utf-8")
    config = load_config(copy, shared=default_shared_path(base))
    resolve_guided_config(config, None)
    # The run shape is a test knob, not a config-file change: 4-step rollouts of
    # 2 envs, one epoch over one minibatch (tests/trudi/test_go2_depth_guided.py
    # shrinks the same three knobs).
    config["training"].update(rollout_steps=ROLLOUT_STEPS, epochs=1, minibatches=1)
    config["training"].update(training)
    return config


# --------------------------------------------------------------------------------------
# Stub env: the MjlabAdapter surface collect_and_update touches
# --------------------------------------------------------------------------------------


class StubEnv:
    def __init__(self) -> None:
        self.num_envs = N_ENVS
        self.device = torch.device("cpu")
        self.episode_length_buf = torch.zeros(N_ENVS, dtype=torch.int64)
        self.action_manager = SimpleNamespace(
            get_term=lambda name: pf2b_fixture.FakeActionTerm(), total_action_dim=12
        )
        self.step_count = 0
        self._packed = torch.stack([packed_row(0, e) for e in range(N_ENVS)])
        self._critic = torch.stack([critic_row(0, e) for e in range(N_ENVS)])

    def reset(self):
        self.step_count = 0
        self._packed = torch.stack([packed_row(0, e) for e in range(N_ENVS)])
        self._critic = torch.stack([critic_row(0, e) for e in range(N_ENVS)])
        return self._packed.clone(), self._critic.clone()

    def teacher_observations(self) -> torch.Tensor:
        return self._packed

    def critic_observations(self) -> torch.Tensor:
        return self._critic

    def step(self, action):
        self.step_count += 1
        self._packed = torch.stack(
            [packed_row(self.step_count, e) for e in range(N_ENVS)]
        )
        self._critic = torch.stack(
            [critic_row(self.step_count, e) for e in range(N_ENVS)]
        )
        terminated = torch.zeros(N_ENVS, dtype=torch.bool)
        truncated = torch.zeros(N_ENVS, dtype=torch.bool)
        if self.step_count == 2:  # one episode end so the done path runs
            terminated[0] = True
        self.episode_length_buf = torch.where(
            terminated | truncated,
            torch.zeros_like(self.episode_length_buf),
            self.episode_length_buf + 1,
        )
        return (
            self._packed.clone(),
            self._critic.clone(),
            torch.ones(N_ENVS),
            terminated,
            truncated,
            {},
        )


def wire_stub(config: dict):
    """Real trainer + real gate over the stub env; no collection yet."""
    from scaldp.trainers.base import create_base_trainer
    from scaldp.runs.runner import CTrudiMjlabRunner

    torch.manual_seed(0)
    trainer = create_base_trainer(config, N_ENVS, "cpu")
    env = StubEnv()
    runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
    runner.env, runner.config, runner.trainer = env, config, trainer
    runner._double_normalizer_update = False
    runner.curriculum_audit = None
    runner._guided_gate, runner._guided_collection_stats = None, None
    runner._setup_guided_teacher(env)
    runner.actor_raw, runner.critic_raw = env.reset()
    runner.actor_obs, runner.critic_obs = trainer.normalize_collection(
        runner.actor_raw, runner.critic_raw
    )
    runner.episode_return = torch.zeros(N_ENVS)
    runner.episode_length = torch.zeros(N_ENVS)
    return trainer, runner, env


def stub_run(config: dict):
    """Real trainer + real gate + real collect_and_update over the stub env."""
    trainer, runner, _ = wire_stub(config)
    metrics = runner.collect_and_update()
    return trainer, runner, metrics


def real_run(config: dict, log_dir: Path):
    """Real mjlab CPU env + the real runner constructor + collect_and_update."""
    from scaldp.envs.mjlab import build_mjlab_env
    from scaldp.runs.runner import CTrudiMjlabRunner

    torch.manual_seed(0)
    env = build_mjlab_env(TASK, N_ENVS, "cpu", 0, trudi_config=config)
    runner = CTrudiMjlabRunner(env, config, log_dir, ROOT)
    metrics = runner.collect_and_update()
    return runner.trainer, runner, metrics


def query_reloaded(config: dict, saved: Path, window: bool) -> torch.Tensor:
    """Reload the saved checkpoint and query actions from the reloaded policy."""
    from scaldp.training_eval.depth_adapters import (
        depth_policy_schema,
        load_depth_model,
    )
    from scaldp.training_eval.policy_adapters import sha256

    if window:
        act, _, _, _ = load_depth_model(
            saved,
            sha256(saved),
            depth_policy_schema(config),
            "go2_depth_trudi",
            "cpu",
            return_model=True,
        )
        return act(groups_batch())
    from scaldp.trainers.base import create_base_trainer_from_checkpoint

    restored, _ = create_base_trainer_from_checkpoint(
        torch.load(saved, map_location="cpu", weights_only=False), N_ENVS, "cpu"
    )
    actor = torch.stack([packed_row(3, e) for e in range(N_ENVS)])
    critic = torch.stack([critic_row(3, e) for e in range(N_ENVS)])
    actor, critic = restored.normalize_collection(actor, critic)
    actions, _ = restored.action_and_value(actor, critic, sampler="ode")
    return actions


class ConfigIdentityTests(unittest.TestCase):
    def test_committed_kd001_and_kd0_resolve_byte_identically(self) -> None:
        from scaldp.config import load_config

        self.assertEqual(_resolved_sha(load_config(KD001)), KD001_RESOLVED_SHA)
        self.assertEqual(_resolved_sha(load_config(KD0)), KD0_RESOLVED_SHA)

    def test_privileged_window_is_privileged_kd001_plus_the_observations_block(
        self,
    ) -> None:
        import yaml

        from scaldp.config import load_config

        privileged, windowed = load_config(PRIV), load_config(PRIV_WINDOW)
        self.assertNotIn("observations", privileged)
        self.assertIn("observations", windowed)
        self.assertEqual(set(windowed), set(privileged) | {"observations"})
        self.assertEqual(
            {key: value for key, value in windowed.items() if key != "observations"},
            {key: value for key, value in privileged.items() if key != "observations"},
        )
        # The block itself is the one candidate_a_go2_depth_stairs_window_kd001.yaml
        # carries: the window axis is the same for both teacher kinds.
        raw_window = yaml.safe_load(WINDOW.read_text(encoding="utf-8"))
        raw_priv_window = yaml.safe_load(PRIV_WINDOW.read_text(encoding="utf-8"))
        self.assertEqual(raw_priv_window["observations"], raw_window["observations"])


class FourCombinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._temp.name)
        cls.camera_teacher = write_camera_teacher(cls.tmp / "camera")
        cls.privileged_teacher = write_privileged_teacher(cls.tmp / "privileged")

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    # ---- actor_camera x no history -------------------------------------------------

    def test_actor_camera_no_history_builds_collects_updates_saves_reloads(
        self,
    ) -> None:
        config = pinned_config(KD001, self.camera_teacher, self.tmp / "a1")
        self.assertIsNone(config.get("observations"))
        trainer, runner, metrics = stub_run(config)
        self.assertIsNone(trainer.window_layout)
        self.assertIsNotNone(trainer.guided_kd)
        self.assertTrue(hasattr(trainer.storage, "teacher_actions"))
        self.assertTrue(
            any(key.startswith("guided_kd") for key in metrics), sorted(metrics)[:8]
        )
        # Query the teacher actions through the real gate (the collect loop did).
        packed = torch.stack([packed_row(1, e) for e in range(N_ENVS)])
        actions = runner._guided_gate.query(packed)
        self.assertEqual(tuple(actions.shape), (N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())
        saved = self.tmp / "a1" / "model.pt"
        torch.save(trainer.checkpoint_payload(), saved)
        actions = query_reloaded(config, saved, window=False)
        self.assertEqual(tuple(actions.shape), (N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())

    # ---- actor_camera x window -----------------------------------------------------

    def test_actor_camera_window_builds_collects_updates_saves_reloads(self) -> None:
        from scaldp.training_eval.depth_adapters import (
            depth_policy_schema,
            load_depth_model,
        )
        from scaldp.observations.temporal import WindowLayout
        from scaldp.training_eval.policy_adapters import sha256

        config = pinned_config(WINDOW, self.camera_teacher, self.tmp / "a2")
        trainer, runner, metrics = stub_run(config)
        self.assertEqual(
            trainer.window_layout,
            WindowLayout(
                n_frames=20, stride=5, history_storage="embeddings", temporal="tconv"
            ),
        )
        self.assertTrue(any(key.startswith("guided_kd") for key in metrics))
        saved = self.tmp / "a2" / "model.pt"
        torch.save(trainer.checkpoint_payload(), saved)
        actions = query_reloaded(config, saved, window=True)
        self.assertEqual(tuple(actions.shape), (N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())
        # The eval load path builds the window actor from the stamp.
        _, _, _, model = load_depth_model(
            saved,
            sha256(saved),
            depth_policy_schema(config),
            "go2_depth_trudi",
            "cpu",
            return_model=True,
        )
        self.assertEqual((model.window.n_frames, model.window.stride), (20, 5))

    # ---- privileged x no history ---------------------------------------------------

    def test_privileged_no_history_builds_collects_updates_saves_reloads(self) -> None:
        config = pinned_config(PRIV, self.privileged_teacher, self.tmp / "p1")
        self.assertIsNone(config.get("observations"))
        self.assertEqual(config["contract"]["teacher_kind"], "privileged_critic")
        trainer, runner, metrics = stub_run(config)
        self.assertIsNone(trainer.window_layout)
        self.assertTrue(any(key.startswith("guided_kd") for key in metrics))
        critic = torch.stack([critic_row(1, e) for e in range(N_ENVS)])
        actions = runner._guided_gate.query(critic)
        self.assertEqual(tuple(actions.shape), (N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())
        saved = self.tmp / "p1" / "model.pt"
        torch.save(trainer.checkpoint_payload(), saved)
        actions = query_reloaded(config, saved, window=False)
        self.assertEqual(tuple(actions.shape), (N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())

    # ---- privileged x window (REAL mjlab CPU env) ----------------------------------

    def test_privileged_window_builds_collects_updates_saves_reloads_on_a_real_env(
        self,
    ) -> None:
        from scaldp.training_eval.depth_adapters import (
            depth_policy_schema,
            load_depth_model,
        )
        from scaldp.observations.temporal import WindowLayout
        from scaldp.training_eval.policy_adapters import sha256

        config = pinned_config(PRIV_WINDOW, self.privileged_teacher, self.tmp / "p2")
        log_dir = self.tmp / "p2-run"
        log_dir.mkdir(parents=True, exist_ok=True)
        trainer, runner, metrics = real_run(config, log_dir)
        self.assertEqual(
            trainer.window_layout,
            WindowLayout(
                n_frames=20, stride=5, history_storage="embeddings", temporal="tconv"
            ),
        )
        self.assertTrue(any(key.startswith("guided_kd") for key in metrics))
        # The gate was built against the REAL action manager and the fixture
        # privileged teacher; query it on the live cached critic rows.
        actions = runner._guided_gate.query(runner.env.critic_observations())
        self.assertEqual(tuple(actions.shape), (N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())
        saved = runner.save()
        self.assertTrue(saved.is_file())
        reloaded = query_reloaded(config, saved, window=True)
        self.assertEqual(tuple(reloaded.shape), (N_ENVS, 12))
        self.assertTrue(torch.isfinite(reloaded).all())
        _, _, _, model = load_depth_model(
            saved,
            sha256(saved),
            depth_policy_schema(config),
            "go2_depth_trudi",
            "cpu",
            return_model=True,
        )
        self.assertEqual((model.window.n_frames, model.window.stride), (20, 5))

    # ---- lambda = 0: zero teacher queries ------------------------------------------

    def test_lambda0_privileged_window_makes_zero_teacher_queries(self) -> None:
        config = pinned_config(PRIV_WINDOW, self.privileged_teacher, self.tmp / "p3")
        config["guided_distillation"]["lambda"] = 0.0
        trainer, runner, env = wire_stub(config)
        # lambda 0 is Base TruDi: no KD loss, no teacher columns.
        self.assertIsNone(trainer.guided_kd)
        self.assertFalse(hasattr(trainer.storage, "teacher_actions"))
        # The evaluation-time teacher distance still loads the gate (kd0's
        # contract), but collection must never query it.
        self.assertIsNotNone(runner._guided_gate)
        self.assertIsNone(runner._guided_collection_stats)
        queries: list[object] = []
        real_query = runner._guided_gate.query

        def counting_query(*args, **kwargs):
            queries.append(args)
            return real_query(*args, **kwargs)

        runner._guided_gate.query = counting_query
        runner.collect_and_update()
        self.assertEqual(queries, [])


if __name__ == "__main__":
    unittest.main()
