"""The Ant-Flat action-matching contract (H-E8-A3 / S-T-ANT-AM-CONTRACT).

Four things under test, per the lane brief:

1. the G1 lock still refuses every task that is not in the per-task table, and
   still pins the G1 row's own dims and dt;
2. the Ant-Flat contract loads, from the shipped overlay;
3. a 48->8 teacher loads under the Ant contract and routes as the single family;
4. the contract machinery (support, distance, shaping-contract validation,
   gridless refusals, label adapter) accepts the Ant shapes.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from scaldp.supervision.action_matching_config import (
    ACTION_MATCHING_TASK_CONTRACTS,
    action_contract_digest,
    load_action_matching_config,
    shaping_contract,
    shaping_contract_digest,
    validate_shaping_contract,
)
from scaldp.actions.projection import (
    config_action_support,
)
from scaldp.rewards.action_matching import (
    normalized_action_distance,
)
from scaldp.envs.mjlab import MjlabAdapter
from scaldp.envs.oracle import with_constant_family
from scaldp.runs.action_matching_runner import (
    refuse_gridless_g1_machinery,
)
from scaldp.supervision.ppo import TeacherRouter, load_ppo_teacher

ROOT = Path(__file__).resolve().parents[2]
ANT_OVERLAY = ROOT / "configs/trudi/action_matching_ant_flat.yaml"
G1_OVERLAY = ROOT / "configs/trudi/action_matching_student.yaml"

ANT_JOINTS = (
    "hip_1",
    "ankle_1",
    "hip_2",
    "ankle_2",
    "hip_3",
    "ankle_3",
    "hip_4",
    "ankle_4",
)


def _write_config(directory: Path, overlay_updates: dict) -> Path:
    """One action-matching overlay = the shipped Ant overlay with keys overridden.

    Built from the real overlay rather than from scratch, so a future overlay key
    cannot silently bypass these tests. The loader reads `shared.yaml` from the
    overlay's directory, so that file ships along. ``None`` deletes a key.
    """
    overlay = yaml.safe_load(ANT_OVERLAY.read_text(encoding="utf-8"))
    for key, value in overlay_updates.items():
        if value is None:
            overlay.pop(key, None)
        else:
            overlay[key] = value
    path = directory / "overlay.yaml"
    path.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")
    (directory / "shared.yaml").write_text(
        (ROOT / "configs/trudi/shared.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return path


class TaskTableTests(unittest.TestCase):
    def test_the_g1_row_is_unchanged(self) -> None:
        row = ACTION_MATCHING_TASK_CONTRACTS["Unitree-G1-Rough"]
        self.assertEqual(
            (row.actor_obs_dim, row.critic_obs_dim, row.action_dim), (285, 300, 29)
        )
        self.assertEqual((row.control_frequency_hz, row.dt), (50, 0.02))
        self.assertEqual(row.action_term, "joint_pos")
        self.assertFalse(row.gridless)

    def test_the_ant_row_carries_the_task_contract(self) -> None:
        row = ACTION_MATCHING_TASK_CONTRACTS["Ant-Flat"]
        self.assertEqual(
            (row.actor_obs_dim, row.critic_obs_dim, row.action_dim), (48, 48, 8)
        )
        self.assertEqual((row.control_frequency_hz, row.dt), (60, 1.0 / 60.0))
        self.assertEqual(row.action_term, "joint_effort")
        self.assertTrue(row.gridless)


class LockTests(unittest.TestCase):
    """The table is the lock: nothing outside it loads, and rows stay pinned."""

    def _assert_refused(self, updates: dict) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = _write_config(Path(directory), updates)
            with self.assertRaises(ValueError):
                load_action_matching_config(path)

    def test_every_non_table_task_is_refused(self) -> None:
        for task_id in (
            "Unitree-G1-Stairs",
            "Unitree-G1-Slopes",
            "Unitree-G1-RoughOnly",
            "Ant-Rough",
            "Ant-Ramp",
            "Ant-Gravity",
            "Humanoid-Flat",
            "Not-A-Task",
        ):
            with self.subTest(task_id=task_id):
                self._assert_refused({"task_id": task_id})

    def test_the_g1_dims_stay_locked(self) -> None:
        self._assert_refused(
            {
                "task_id": "Unitree-G1-Rough",
                "contract": {
                    "actor_observation_dim": 48,
                    "critic_observation_dim": 48,
                    "action_dim": 8,
                    "control_frequency_hz": 50,
                },
            }
        )

    def test_the_g1_dt_stay_locked_at_002(self) -> None:
        self._assert_refused(
            {
                "task_id": "Unitree-G1-Rough",
                "action_matching": {"dt": 1.0 / 60.0},
            }
        )

    def test_an_ant_row_with_g1_dims_is_refused(self) -> None:
        self._assert_refused(
            {
                "contract": {
                    "actor_observation_dim": 285,
                    "critic_observation_dim": 300,
                    "action_dim": 29,
                    "control_frequency_hz": 60,
                },
            }
        )

    def test_the_ant_dt_is_locked_at_one_sixtieth(self) -> None:
        self._assert_refused({"action_matching": {"dt": 0.02}})

    def test_a_gridless_task_takes_exactly_one_family(self) -> None:
        self._assert_refused({"student": {"families": ["flat", "rough"]}})
        self._assert_refused({"student": {"families": []}})

    def test_the_g1_overlay_still_loads(self) -> None:
        config = load_action_matching_config(G1_OVERLAY)
        self.assertEqual(config["task_id"], "Unitree-G1-Rough")
        self.assertEqual(config["contract"]["action_dim"], 29)


class AntConfigTests(unittest.TestCase):
    def test_the_shipped_ant_overlay_loads(self) -> None:
        config = load_action_matching_config(ANT_OVERLAY)
        self.assertEqual(config["task_id"], "Ant-Flat")
        self.assertEqual(config["contract"]["action_dim"], 8)
        self.assertEqual(float(config["action_matching"]["dt"]), 1.0 / 60.0)
        self.assertEqual(tuple(config["student"]["families"]), ("flat",))
        self.assertIsNone(config.get("teacher_manifest"))
        self.assertNotIn("terrain", config)

    def test_the_ant_support_resolves_to_the_identity_box(self) -> None:
        config = load_action_matching_config(ANT_OVERLAY)
        support = config_action_support(config)
        self.assertEqual(support.action_dim, 8)
        self.assertTrue(support.is_identity)
        self.assertEqual(support.joint_names, ANT_JOINTS)


def _save_ant_teacher(path: Path, hidden: int = 32) -> None:
    """A minimal RSL-RL-shaped 48->8 actor checkpoint (`model_state_dict` layout)."""
    torch.manual_seed(0)
    state = {
        "actor.mlp.0.weight": torch.randn(hidden, 48),
        "actor.mlp.0.bias": torch.randn(hidden),
        "actor.mlp.2.weight": torch.randn(8, hidden),
        "actor.mlp.2.bias": torch.randn(8),
        "actor_obs_normalizer._mean": torch.zeros(1, 48),
        "actor_obs_normalizer._var": torch.ones(1, 48),
        "actor_obs_normalizer._std": torch.ones(1, 48),
        "actor_obs_normalizer.count": torch.tensor(0.0),
    }
    torch.save({"model_state_dict": state}, path)


class AntTeacherTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self.teacher_path = self.directory / "model_final.pt"
        _save_ant_teacher(self.teacher_path)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_a_48_to_8_teacher_loads_under_the_ant_contract(self) -> None:
        teacher = load_ppo_teacher(
            self.teacher_path, device="cpu", expected_contract=(48, 8)
        )
        self.assertEqual(teacher.observation_dim, 48)
        self.assertEqual(teacher.action_dim, 8)
        targets = teacher(torch.randn(5, 48))
        self.assertEqual(tuple(targets.shape), (5, 8))
        self.assertTrue(torch.isfinite(targets).all())

    def test_the_default_g1_contract_still_refuses_it(self) -> None:
        with self.assertRaises(ValueError):
            load_ppo_teacher(self.teacher_path, device="cpu")

    def test_the_single_teacher_routes_as_one_family(self) -> None:
        teacher = load_ppo_teacher(
            self.teacher_path, device="cpu", expected_contract=(48, 8)
        )
        router = TeacherRouter({"flat": teacher}, ("flat",))
        self.assertEqual(tuple(router.families), ("flat",))
        labels = torch.zeros(4, dtype=torch.long)
        targets = router.deterministic_targets(torch.randn(4, 48), labels)
        self.assertEqual(tuple(targets.shape), (4, 8))
        self.assertTrue(torch.isfinite(targets).all())

    def test_the_ant_distance_is_bounded_under_the_ant_support(self) -> None:
        config = load_action_matching_config(ANT_OVERLAY)
        support = config_action_support(config)
        student = torch.tanh(torch.randn(6, 8))
        raw_teacher = torch.randn(6, 8) * 3.0
        distance = normalized_action_distance(student, raw_teacher, support=support)
        self.assertEqual(tuple(distance.shape), (6,))
        self.assertTrue(bool(((distance >= 0.0) & (distance <= 1.0)).all()))


class AntContractMetadataTests(unittest.TestCase):
    def test_the_shaping_contract_validates_at_8_coordinates(self) -> None:
        config = load_action_matching_config(ANT_OVERLAY)
        action_contract = {
            "coordinate": "post_tanh_pre_action_scale",
            "dimension": 8,
            "scale": [1.0] * 8,
            "offset": [0.0] * 8,
            "joint_order": list(ANT_JOINTS),
        }
        action_contract["sha256"] = action_contract_digest(action_contract)
        contract = shaping_contract(
            config,
            action_contract=action_contract,
            families=("flat",),
            teacher_hashes={"flat": "0" * 64},
        )
        metadata = {
            "shaping_contract": contract,
            "shaping_contract_sha256": shaping_contract_digest(contract),
        }
        validate_shaping_contract(metadata, config)

        wrong_dim: dict = dict(action_contract, dimension=29)
        wrong_dim["sha256"] = action_contract_digest(wrong_dim)
        swapped = shaping_contract(
            config,
            action_contract=wrong_dim,
            families=("flat",),
            teacher_hashes={"flat": "0" * 64},
        )
        swapped_metadata = {
            "shaping_contract": swapped,
            "shaping_contract_sha256": shaping_contract_digest(swapped),
        }
        with self.assertRaises(ValueError):
            validate_shaping_contract(swapped_metadata, config)


class GridlessRefusalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = ACTION_MATCHING_TASK_CONTRACTS["Ant-Flat"]

    def test_an_enabled_stairs_slice_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            refuse_gridless_g1_machinery(
                self.task, {}, {"enabled": True, "task_id": "Unitree-G1-Stairs"}
            )

    def test_an_enabled_monitor_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            refuse_gridless_g1_machinery(
                self.task, {"monitor_current": {"enabled": True}}, {"enabled": False}
            )

    def test_a_clean_gridless_config_passes(self) -> None:
        refuse_gridless_g1_machinery(
            self.task, {"monitor_current": {"enabled": False}}, {"enabled": False}
        )

    def test_g1_rows_are_never_refused_by_this_guard(self) -> None:
        task = ACTION_MATCHING_TASK_CONTRACTS["Unitree-G1-Rough"]
        refuse_gridless_g1_machinery(
            task, {"monitor_current": {"enabled": True}}, {"enabled": True}
        )


class _StubAntEnv:
    """Just enough mjlab for `MjlabAdapter.__init__` at the Ant contract."""

    def __init__(self, num_envs: int = 3) -> None:
        self.device = "cpu"
        self.num_envs = num_envs
        self.step_dt = 1.0 / 60.0
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)

        class _Manager:
            total_action_dim = 8

            def get_term(self, name: str):
                assert name == "joint_effort", name
                return SimpleTerm()

        class SimpleTerm:
            _target_names = list(ANT_JOINTS)
            scale = torch.ones(8)
            offset = torch.zeros(8)

        self.action_manager = _Manager()

    def reset(self):
        observation = {
            "actor": torch.zeros(self.num_envs, 48),
            "critic": torch.zeros(self.num_envs, 48),
        }
        return observation, {}

    def close(self) -> None:
        pass


class FlatTaskEnvTests(unittest.TestCase):
    def test_the_flat_adapter_carries_constant_valid_labels(self) -> None:
        env = with_constant_family(
            MjlabAdapter(
                _StubAntEnv(num_envs=3),
                "Ant-Flat",
                expected=(48, 48, 8),
                expected_step_dt=1.0 / 60.0,
            ),
            "flat",
        )
        self.assertEqual(env.family, "flat")
        batch = env.terrain_labels()
        self.assertEqual(batch.labels.tolist(), [0, 0, 0])
        self.assertTrue(bool(batch.valid.all()))
        self.assertEqual(batch.valid_fraction, 1.0)
        counts = batch.family_counts(1)
        self.assertEqual(counts.tolist(), [3])

    def test_the_adapter_gates_the_declared_contract(self) -> None:
        with self.assertRaises(ValueError):
            MjlabAdapter(
                _StubAntEnv(),
                "Ant-Flat",
                expected=(285, 300, 29),
                expected_step_dt=0.02,
            )


class LauncherShellTests(unittest.TestCase):
    def test_the_ant_am_launcher_is_wired_for_the_teacher_path(self) -> None:
        import subprocess

        launcher = ROOT / "containers/kit-trudi-ant-flat-action-matching.sbatch"
        self.assertTrue(launcher.is_file(), launcher)
        subprocess.run(["bash", "-n", str(launcher)], check=True)
        text = launcher.read_text(encoding="utf-8")
        self.assertIn("TEACHER_PATH", text)
        self.assertIn("${TEACHER_PATH:?", text)
        self.assertIn('--teacher "$TEACHER_PATH"', text)
        # Comments may NAME the --export ban; no executed line may carry one. The
        # site's user-env retrieval requeue-holds any job submitted with --export.
        executed = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        )
        self.assertNotIn("--export", executed)
        # The AM entry point has no G1 eval flags; the flat behaviour is table-derived.
        self.assertNotIn("--no-fix-evaluation-terrain", executed)
        self.assertNotIn("--no-twist-metrics", executed)
        self.assertIn("configs/trudi/action_matching_ant_flat.yaml", text)
        self.assertIn("train_trudi_action_matching.py", text)


if __name__ == "__main__":
    unittest.main()
