"""Candidate A over several experts (hub H-E41, docs/plans/candidate-a-routing.md).

* `RoutedConfigTests`        -- the routed block parses, the single-expert block is unchanged
* `RoutedResolutionTests`    -- experts come from the manifest, sha256-pinned, one sigma_E each
* `RoutedGateTests`          -- gate G per expert: per-row target, label range, label order
* `PerRowSigmaTests`         -- sigma_E per row in the core and in the KD term
* `RoutedTrainerTests`       -- the label column reaches the update; single-expert storage stays
* `LabelPlumbingTests`       -- collection hands the oracle's labels and validity to storage
* `RoutedTelemetryTests`     -- per-family route counts and evaluation teacher distance
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.trainers.base import create_base_trainer
from scaldp.config import load_config
from scaldp.supervision.guided_kd import (
    EvaluationTeacherDistance,
    TeacherCollectionStats,
    TeacherGate,
    TeacherGateError,
    resolve_guided_config,
)
from scaldp.supervision.config import parse_guided_settings
from scaldp.supervision.manifests import sha256
from scaldp.supervision.oracle import OracleLabelBatch
from scaldp.runs.runner import CTrudiMjlabRunner
from scaldp.trainers.storage.rollout import (
    GuidedKdRolloutStorage,
    RoutedGuidedKdRolloutStorage,
)
from scaldp.runs.telemetry import split_metric_namespaces

ROOT = Path(__file__).resolve().parents[2]
G1_MIXED = ROOT / "configs/trudi/candidate_a_g1_mixed_kd.yaml"
ANT_KD = ROOT / "configs/trudi/candidate_a_ant_flat_kd.yaml"
SINGLE_EXPERT_CONFIGS = sorted(
    (ROOT / "configs/trudi").glob("candidate_a_*.yaml")
) + sorted((ROOT / "configs/campaigns").glob("*candidate-a*.yaml"))
FAMILIES = ["stairs", "slopes", "rough", "waves"]
TASKS = {
    "stairs": "Unitree-G1-Stairs",
    "slopes": "Unitree-G1-Slopes",
    "rough": "Unitree-G1-RandomRough",
    "waves": "Unitree-G1-Waves",
}
NUM_ENVS = 8
STEPS = 4


def write_expert(
    path: Path,
    *,
    seed: int,
    std: float,
    observation_dim: int = 285,
    action_dim: int = 29,
) -> Path:
    """A tiny rsl_rl-layout PPO actor with its own weights and learned std."""
    generator = torch.Generator().manual_seed(seed)
    state = {
        "mlp.0.weight": torch.randn(16, observation_dim, generator=generator) * 0.2,
        "mlp.0.bias": torch.zeros(16),
        "mlp.2.weight": torch.randn(action_dim, 16, generator=generator) * 0.2,
        "mlp.2.bias": torch.zeros(action_dim),
        "distribution.std_param": torch.full((action_dim,), std),
    }
    torch.save({"actor_state_dict": state, "iter": 1}, path)
    return path


def write_manifest(root: Path, families=FAMILIES) -> Path:
    """A `specialists`-schema manifest over fake experts, under repo root ``root``."""
    artifacts = root / "artifacts/fake"
    specialists = {}
    for index, family in enumerate(families):
        folder = artifacts / family
        folder.mkdir(parents=True, exist_ok=True)
        path = write_expert(folder / "model.pt", seed=10 + index, std=0.1 * (index + 1))
        specialists[family] = {
            "terrain_family": family,
            "task_id_as_trained": TASKS[family],
            "checkpoint": {"path": f"{family}/model.pt", "sha256": sha256(path)},
        }
    manifest = root / "configs/fake_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps({"artifact_root": "artifacts/fake", "specialists": specialists})
    )
    return manifest


def g1_config(root: Path | None = None) -> dict:
    config = load_config(G1_MIXED)
    if root is not None:
        write_manifest(root)
        config["guided_distillation"]["teacher"]["manifest"] = (
            "configs/fake_manifest.json"
        )
    return config


def routed_trainer_config(lambda_: float = 1.0) -> dict:
    """Ant-Flat's small trainer shape with a routed block and resolved sigma_E per family.

    The trainer never reads the manifest (the runner does), so the fixture sets the
    resolved fields directly, as `test_trudi_candidate_a.kd_config(None)` does.
    """
    config = copy.deepcopy(load_config(ANT_KD))
    config["training"].update(rollout_steps=STEPS, epochs=2, minibatches=2)
    config["network"].update(actor_width=32, critic_width=32, auxiliary_feature_dim=16)
    config["seed"] = 11
    config["terrain_family"] = "mixed"
    block = config["guided_distillation"]
    block["lambda"] = lambda_
    teacher = block["teacher"]
    for key in ("path", "sha256", "family"):
        teacher.pop(key, None)
    teacher["manifest"] = "configs/fake_manifest.json"
    teacher["families"] = ["stairs", "slopes"]
    block["smoothing_std"] = {"stairs": 0.05, "slopes": 0.3}
    block["evaluation"]["teacher_action_distance"] = False
    parse_guided_settings(config)
    return config


class RoutedConfigTests(unittest.TestCase):
    def test_g1_mixed_config_loads_as_a_routed_block(self) -> None:
        config = load_config(G1_MIXED)
        settings = parse_guided_settings(config)
        self.assertIsNotNone(settings.routing)
        self.assertEqual(settings.routing.families, tuple(FAMILIES))
        self.assertEqual(
            settings.routing.manifest, "configs/karam_specialists/artifacts.json"
        )
        self.assertEqual(settings.routing.experts, ())
        self.assertIsNone(settings.teacher.path)
        self.assertEqual(config["task_id"], "Unitree-G1-Rough")

    def test_every_single_expert_config_keeps_no_routing(self) -> None:
        self.assertTrue(SINGLE_EXPERT_CONFIGS)
        for path in SINGLE_EXPERT_CONFIGS:
            # The routed mixed-grid configs: G1 (H-E41) and Go2 (H-E47).
            if "_mixed" in path.name or "-mixed" in path.name:
                continue
            # Depth smokes are routed manifest configs on the depth task and
            # have their own admission tests (CW-46-09); the schema-1 copy is
            # additionally refused for fresh training (CW-46-03).
            if "depth" in path.name:
                continue
            with self.subTest(config=path.name):
                settings = parse_guided_settings(load_config(path))
                self.assertIsNone(settings.routing)
                self.assertNotEqual(settings.teacher.family, "routed")

    def test_smoke_overlay_differs_from_the_config_only_in_smoke_shape(self) -> None:
        smoke = load_config(
            ROOT / "configs/campaigns/2026-09-28-candidate-a-g1-mixed-smoke-kd.yaml"
        )
        full = load_config(G1_MIXED)
        self.assertEqual(smoke["guided_distillation"], full["guided_distillation"])
        self.assertEqual(smoke["terrain"], full["terrain"])
        for cfg in (smoke, full):
            for section, keys in (
                ("checkpoint", ("interval_transitions",)),
                ("clip", ("every_n_evaluations",)),
                ("eval", ("interval_transitions", "episodes", "conditions")),
            ):
                for key in keys:
                    cfg["logging"][section].pop(key)
        for block in ("training", "evaluation"):
            smoke.pop(block)
            full.pop(block)
        self.assertEqual(smoke, full)

    def test_routed_block_refuses_single_expert_fields_and_bad_orders(self) -> None:
        base = load_config(G1_MIXED)
        cases = {
            "path": lambda t: t.update(path="/x.pt"),
            "family": lambda t: t.update(family="stairs"),
            "order": lambda t: t.update(families=["slopes", "stairs"]),
            "one family": lambda t: t.update(families=["stairs"]),
            "no manifest": lambda t: t.pop("manifest"),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                config = copy.deepcopy(base)
                mutate(config["guided_distillation"]["teacher"])
                with self.assertRaises(ValueError):
                    parse_guided_settings(config)

    def test_sigma_per_family_must_match_the_families(self) -> None:
        config = copy.deepcopy(load_config(G1_MIXED))
        config["guided_distillation"]["smoothing_std"] = {"stairs": 0.1, "slopes": 0.1}
        with self.assertRaises(ValueError):
            parse_guided_settings(config)
        single = load_config(ANT_KD)
        single["guided_distillation"]["smoothing_std"] = {"flat": 0.1}
        with self.assertRaises(ValueError):
            parse_guided_settings(single)

    def test_mixed_task_needs_a_routed_block_and_no_per_task_envs(self) -> None:
        from scaldp.config import validate_config

        config = copy.deepcopy(load_config(G1_MIXED))
        for name, mutate in {
            "no block": lambda c: c.pop("guided_distillation"),
            "conditions": lambda c: c["evaluation"].update(
                conditions=["play_headline"]
            ),
            "monitor": lambda c: c["monitor_current"].update(enabled=True),
            "terrain": lambda c: c.pop("terrain"),
        }.items():
            with self.subTest(case=name):
                broken = copy.deepcopy(config)
                mutate(broken)
                with self.assertRaises(ValueError):
                    validate_config(broken)
        # A per-family campaign task still refuses terrain_family "mixed".
        wrong = copy.deepcopy(load_config(ANT_KD))
        wrong["terrain_family"] = "mixed"
        with self.assertRaises(ValueError):
            validate_config(wrong)


class RoutedResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_experts_are_pinned_in_label_order_with_one_sigma_each(self) -> None:
        config = g1_config(self.root)
        record = resolve_guided_config(config, None, self.root)
        block = config["guided_distillation"]
        experts = block["teacher"]["experts"]
        self.assertEqual(list(experts), FAMILIES)
        for index, family in enumerate(FAMILIES):
            self.assertEqual(experts[family]["sha256"], sha256(experts[family]["path"]))
            self.assertEqual(experts[family]["task_id"], TASKS[family])
            # Default box c = 1, so sigma_E is the expert's own std.
            self.assertAlmostEqual(
                block["smoothing_std"][family], 0.1 * (index + 1), places=6
            )
        self.assertEqual(list(record["smoothing_std"]), FAMILIES)
        settings = parse_guided_settings(config)
        self.assertEqual(
            tuple(e.family for e in settings.routing.experts), tuple(FAMILIES)
        )
        self.assertEqual(len(settings.routing.smoothing_stds), 4)
        # Resolving the resolved config again is a no-op, not a refusal.
        resolve_guided_config(config, None, self.root)

    def test_teacher_flag_missing_family_and_tampered_file_are_refused(self) -> None:
        config = g1_config(self.root)
        with self.assertRaises(ValueError):
            resolve_guided_config(copy.deepcopy(config), self.root / "x.pt", self.root)
        write_manifest(self.root, families=["stairs", "slopes"])
        with self.assertRaises(ValueError):
            resolve_guided_config(copy.deepcopy(config), None, self.root)
        write_manifest(self.root)
        (self.root / "artifacts/fake/waves/model.pt").write_bytes(b"tampered")
        with self.assertRaises(Exception):
            resolve_guided_config(copy.deepcopy(config), None, self.root)


class RoutedGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = g1_config(self.root)
        resolve_guided_config(self.config, None, self.root)
        self.settings = parse_guided_settings(self.config)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _gate(self, **overrides) -> TeacherGate:
        arguments = dict(
            task_id="Unitree-G1-Rough",
            terrain_family="mixed",
            actor_observation_dim=285,
            device="cpu",
        )
        arguments.update(overrides)
        return TeacherGate(self.settings, **arguments)

    def test_each_row_gets_its_own_familys_expert(self) -> None:
        from scaldp.supervision.ppo import load_ppo_teacher

        gate = self._gate()
        obs = torch.randn(12, 285, generator=torch.Generator().manual_seed(1))
        labels = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0, 0, 0, 2, 1])
        actions = gate.query(obs, labels)
        for index, family in enumerate(FAMILIES):
            expert = load_ppo_teacher(
                self.config["guided_distillation"]["teacher"]["experts"][family][
                    "path"
                ],
                "cpu",
                expected_contract=(285, 29),
            )
            rows = labels == index
            self.assertTrue(torch.equal(actions[rows], expert(obs[rows])), family)
        # The experts really differ, so a mis-route would show.
        self.assertFalse(
            torch.allclose(gate.experts[0](obs[:1]), gate.experts[1](obs[:1]))
        )

    def test_labels_are_required_in_range_and_integer(self) -> None:
        gate = self._gate()
        obs = torch.randn(3, 285)
        for labels in (
            None,
            torch.tensor([0, 1, 4]),
            torch.tensor([0, -1, 1]),
            torch.tensor([0.0, 1.0, 1.0]),
            torch.tensor([0, 1]),
        ):
            with self.subTest(labels=labels):
                with self.assertRaises(TeacherGateError):
                    gate.query(obs, labels)

    def test_label_order_must_equal_the_oracles(self) -> None:
        gate = self._gate()
        gate.validate_routing(FAMILIES)
        with self.assertRaises(TeacherGateError):
            gate.validate_routing(["stairs", "slopes", "waves", "rough"])

    def test_contract_and_pins_fail_closed(self) -> None:
        with self.assertRaises(TeacherGateError):
            self._gate(actor_observation_dim=300)
        path = Path(self.settings.routing.experts[2].path)
        path.write_bytes(path.read_bytes() + b"x")
        with self.assertRaises(TeacherGateError):
            self._gate()

    def test_unresolved_experts_are_refused(self) -> None:
        with self.assertRaises(TeacherGateError):
            TeacherGate(
                parse_guided_settings(load_config(G1_MIXED)),
                task_id="Unitree-G1-Rough",
                terrain_family="mixed",
                actor_observation_dim=285,
                device="cpu",
            )


class PerRowSigmaTests(unittest.TestCase):
    def _targets(self, smoothing):
        from scaldp.supervision.denoising_targets import (
            make_denoising_targets,
            snapshot_schedule,
        )

        eta = torch.full((8, 3), 0.05)
        schedule = snapshot_schedule(eta, prior_variance=6.25, eta_min=1e-4, a_min=0.5)
        generator = torch.Generator().manual_seed(4)
        center = torch.randn(5, 3, generator=generator) * 0.3
        return make_denoising_targets(
            center,
            schedule,
            smoothing_std=smoothing,
            teacher_noise=torch.randn(5, 3, generator=generator),
            timesteps=torch.tensor([1, 3, 5, 7, 8]),
            diffusion_noise=torch.randn(5, 3, generator=generator),
            timestep_probabilities=torch.full((8,), 0.125),
        )

    def test_a_uniform_tensor_equals_the_float_bit_for_bit(self) -> None:
        by_float = self._targets(0.2)
        by_rows = self._targets(torch.full((5,), 0.2))
        self.assertTrue(torch.equal(by_float.noisy, by_rows.noisy))
        self.assertTrue(torch.equal(by_float.target_score, by_rows.target_score))

    def test_each_row_uses_its_own_sigma(self) -> None:
        sigmas = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
        mixed = self._targets(sigmas)
        for row, sigma in enumerate(sigmas.tolist()):
            single = self._targets(sigma)
            self.assertTrue(torch.equal(mixed.noisy[row], single.noisy[row]))

    def test_bad_sigma_rows_are_refused(self) -> None:
        for bad in (
            torch.tensor([0.1, 0.2]),
            torch.tensor([0.1, 0.2, 0.0, 0.1, 0.1]),
            torch.full((5,), 0.1, dtype=torch.float64),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self._targets(bad)


class RoutedTrainerTests(unittest.TestCase):
    def _fill(self, trainer, labels: torch.Tensor, valid: torch.Tensor) -> None:
        generator = torch.Generator().manual_seed(5)
        for step in range(STEPS):
            obs = torch.randn(NUM_ENVS, 48, generator=generator)
            nxt = torch.randn(NUM_ENVS, 48, generator=generator)
            trainer.add_transition(
                obs,
                obs,
                nxt,
                nxt,
                torch.rand(NUM_ENVS, 8, generator=generator) * 2 - 1,
                torch.randn(NUM_ENVS, generator=generator),
                torch.zeros(NUM_ENVS, dtype=torch.bool),
                torch.tensor([step == STEPS - 1] * NUM_ENVS),
                torch.zeros(NUM_ENVS),
                torch.zeros(NUM_ENVS),
                torch.full((NUM_ENVS,), step, dtype=torch.long),
                guided_kd_columns={
                    "teacher_actions": torch.randn(NUM_ENVS, 8, generator=generator)
                    * 0.8,
                    "teacher_valid": valid,
                    "teacher_labels": labels,
                },
            )

    def test_routed_update_reads_labels_and_logs_per_family(self) -> None:
        torch.manual_seed(101)
        trainer = create_base_trainer(routed_trainer_config(), NUM_ENVS, "cpu")
        self.assertIsInstance(trainer.storage, RoutedGuidedKdRolloutStorage)
        labels = torch.tensor([0, 1] * (NUM_ENVS // 2))
        valid = torch.tensor([True] * (NUM_ENVS - 1) + [False])
        self._fill(trainer, labels, valid)
        metrics = trainer.update()
        for family in ("stairs", "slopes"):
            self.assertIn(f"guided_kd/ell_a_active_mean/{family}", metrics)
            self.assertGreater(metrics[f"guided_kd/active_rows/{family}"], 0.0)
        # Base's own violated-branch cosines are NaN when no row violates; the new keys are finite.
        routed_keys = [
            key for key in metrics if key.split("/")[-1] in ("stairs", "slopes")
        ]
        self.assertEqual(len(routed_keys), 4)
        self.assertTrue(
            all(torch.isfinite(torch.tensor(metrics[key])) for key in routed_keys)
        )
        diag, _ = split_metric_namespaces(
            {k: v for k, v in metrics.items() if k.startswith("guided_kd/")}
        )
        self.assertTrue(all(key.startswith("guided_kd/") for key in diag))

    def test_routed_kd_term_uses_each_rows_sigma(self) -> None:
        from scaldp.supervision.denoising_targets import (
            denoising_losses,
            make_denoising_targets,
            projected_teacher_latent,
        )

        torch.manual_seed(101)
        trainer = create_base_trainer(
            routed_trainer_config(lambda_=0.5), NUM_ENVS, "cpu"
        )
        kd = trainer.guided_kd
        generator = torch.Generator().manual_seed(9)
        features = torch.randn(6, 48, generator=generator)
        teacher = torch.randn(6, 8, generator=generator) * 0.8
        labels = torch.tensor([0, 1, 1, 0, 1, 0])
        valid = torch.ones(6, dtype=torch.bool)
        violated = torch.zeros(6, dtype=torch.bool)
        state = kd.generator.get_state()
        loss, _ = kd(
            trainer.actor, features, teacher, valid, violated, teacher_labels=labels
        )
        kd.generator.set_state(state)
        schedule = kd.snapshot(trainer.actor)
        center, _ = projected_teacher_latent(
            teacher,
            action_center=trainer.actor.action_b,
            action_half_range=trainer.actor.action_c,
            delta=0.02,
        )
        steps = torch.randint(1, 9, (6,), generator=kd.generator)
        teacher_noise = torch.randn(center.shape, generator=kd.generator)
        diffusion_noise = torch.randn(center.shape, generator=kd.generator)
        sigma = torch.tensor([0.05, 0.3])[labels]
        targets = make_denoising_targets(
            center,
            schedule,
            smoothing_std=sigma,
            teacher_noise=teacher_noise,
            timesteps=steps,
            diffusion_noise=diffusion_noise,
            timestep_probabilities=torch.full((8,), 0.125),
        )
        rows = denoising_losses(
            lambda y, h, n: trainer.actor.forward_score(y, h, n),
            features,
            targets,
            schedule,
        )
        self.assertTrue(torch.allclose(loss, 0.5 * rows.sum() / 6, rtol=0, atol=1e-6))
        with self.assertRaises(ValueError):
            kd(trainer.actor, features, teacher, valid, violated)

    def test_single_expert_trainer_keeps_its_storage_and_refuses_labels(self) -> None:
        config = copy.deepcopy(load_config(ANT_KD))
        config["training"].update(rollout_steps=STEPS, epochs=2, minibatches=2)
        config["network"].update(
            actor_width=32, critic_width=32, auxiliary_feature_dim=16
        )
        config["guided_distillation"]["smoothing_std"] = 0.1
        torch.manual_seed(101)
        trainer = create_base_trainer(config, NUM_ENVS, "cpu")
        self.assertIs(type(trainer.storage), GuidedKdRolloutStorage)
        features = torch.randn(4, 48)
        with self.assertRaises(ValueError):
            trainer.guided_kd(
                trainer.actor,
                features,
                torch.zeros(4, 8),
                torch.ones(4, dtype=torch.bool),
                torch.zeros(4, dtype=torch.bool),
                teacher_labels=torch.zeros(4, dtype=torch.long),
            )


class FakeOracleEnv:
    """Two robots on stairs, one on waves, one off the grid (clamped to waves)."""

    num_envs = 4
    episode_length_buf = torch.zeros(4)

    def __init__(self) -> None:
        self.labels = torch.tensor([0, 0, 3, 3])
        self.valid = torch.tensor([True, True, True, False])

    def terrain_labels(self) -> OracleLabelBatch:
        return OracleLabelBatch(
            labels=self.labels,
            columns=self.labels,
            rows=torch.zeros(4, dtype=torch.long),
            column_in_range=self.valid,
            row_in_range=torch.ones(4, dtype=torch.bool),
        )

    def step(self, action):
        zeros = torch.zeros(4)
        return torch.zeros(4, 285), zeros, zeros, zeros.bool(), zeros.bool(), {}


class RecordingTrainer:
    def __init__(self) -> None:
        self.columns: list[dict[str, torch.Tensor]] = []
        self.actor = type(
            "Actor", (), {"action_b": torch.zeros(29), "action_c": torch.ones(29)}
        )()

    def action_and_value(self, actor_obs, critic_obs, *, sampler):
        return torch.zeros(4, 29), torch.zeros(4)

    def normalize_collection(self, actor_raw, critic_raw):
        return actor_raw, critic_raw

    def add_transition(self, *args, guided_kd_columns=None, **kwargs):
        self.columns.append(guided_kd_columns)

    def update(self):
        return {}


class LabelPlumbingTests(unittest.TestCase):
    def test_collection_stores_the_oracles_labels_validity_and_routed_targets(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = g1_config(root)
            resolve_guided_config(config, None, root)
            settings = parse_guided_settings(config)
            gate = TeacherGate(
                settings,
                task_id="Unitree-G1-Rough",
                terrain_family="mixed",
                actor_observation_dim=285,
                device="cpu",
            )
            runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
            runner.config = {"training": {"rollout_steps": 2}}
            runner.env = FakeOracleEnv()
            runner.trainer = RecordingTrainer()
            runner.actor_raw = torch.randn(
                4, 285, generator=torch.Generator().manual_seed(2)
            )
            runner.critic_raw = torch.zeros(4, 300)
            runner.actor_obs, runner.critic_obs = runner.actor_raw, runner.critic_raw
            runner.episode_return = torch.zeros(4)
            runner.episode_length = torch.zeros(4)
            runner.curriculum_audit = None
            runner._guided_gate = gate
            runner._guided_collection_stats = TeacherCollectionStats(
                settings.teacher.joint_order, settings.delta, families=FAMILIES
            )
            first_obs = runner.actor_raw.clone()
            metrics = runner.collect_and_update()
        first = runner.trainer.columns[0]
        self.assertTrue(
            torch.equal(first["teacher_labels"], torch.tensor([0, 0, 3, 3]))
        )
        self.assertTrue(
            torch.equal(first["teacher_valid"], torch.tensor([True, True, True, False]))
        )
        self.assertTrue(
            torch.equal(first["teacher_actions"][:2], gate.experts[0](first_obs[:2]))
        )
        self.assertTrue(
            torch.equal(first["teacher_actions"][2:], gate.experts[3](first_obs[2:]))
        )
        self.assertEqual(metrics["guided_kd/route/count/stairs"], 4.0)
        self.assertEqual(metrics["guided_kd/route/count/waves"], 2.0)
        self.assertEqual(metrics["guided_kd/route/count/slopes"], 0.0)
        self.assertEqual(metrics["guided_kd/route/invalid_rows"], 2.0)
        self.assertAlmostEqual(metrics["guided_kd/route/valid_fraction"], 6 / 8)


class RoutedTelemetryTests(unittest.TestCase):
    def test_evaluation_distance_splits_by_the_steps_family(self) -> None:
        class StubGate:
            families = ("stairs", "slopes")
            routing = type("R", (), {"experts": ()})()
            spec = type("S", (), {"sha256": None})()

            def query(self, obs, labels=None):
                return torch.where(
                    labels.unsqueeze(1) == 0,
                    torch.zeros(obs.shape[0], 2),
                    torch.ones(obs.shape[0], 2),
                )

        support = torch.ones(2)
        from scaldp.actions.bounds import resolve_action_bounds

        distance = EvaluationTeacherDistance(
            StubGate(), resolve_action_bounds(None, 2), 0.25
        )
        distance.begin(3, torch.device("cpu"))
        action = torch.zeros(3, 2)
        pending = torch.ones(3, dtype=torch.bool)
        distance.observe(
            torch.zeros(3, 4),
            action,
            pending,
            torch.tensor([0, 1, 1]),
            torch.tensor([True, True, False]),
        )
        distance.observe(
            torch.zeros(3, 4),
            action,
            pending,
            torch.tensor([0, 1, 0]),
            torch.tensor([True, True, False]),
        )
        report = distance.report()
        self.assertEqual(report["teacher_action_distance_mean/stairs"], 0.0)
        self.assertGreater(report["teacher_action_distance_mean/slopes"], 0.0)
        self.assertEqual(report["teacher_action_distance_steps/stairs"], 2.0)
        self.assertEqual(report["teacher_action_distance_steps/slopes"], 2.0)
        # The third robot never had an in-grid label: it drops out, it does not score zero.
        self.assertEqual(len(report["teacher_action_distance_per_episode"]), 2)
        with self.assertRaises(TeacherGateError):
            distance.observe(torch.zeros(3, 4), action, pending)
        del support

    def test_routed_evaluation_keys_land_in_diag(self) -> None:
        from scaldp.training_eval.common import (
            _guided_evaluation_diagnostics,
            _is_guided_evaluation_key,
        )

        report = {
            "return_mean": 1.0,
            "teacher_action_distance_mean/stairs": 0.2,
            "teacher_action_distance_steps/stairs": 5.0,
        }
        diag = _guided_evaluation_diagnostics(report)
        self.assertEqual(
            diag["guided_kd/eval_ode/teacher_action_distance_mean/stairs"], 0.2
        )
        self.assertTrue(
            _is_guided_evaluation_key("teacher_action_distance_mean/stairs")
        )
        self.assertFalse(_is_guided_evaluation_key("return_mean"))


if __name__ == "__main__":
    unittest.main()
