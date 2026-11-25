"""H-E27 Phase D: the Go2 Stairs envs, and the G1 path the subset factory left.

Two things are pinned here. First, the robot-generic terrain-subset factor-out
keeps the resolved G1 Stairs cfg byte-identical: the golden JSON was captured
from the pre-factor-out submodule pin (80442039) in the image, and the test
recomputes the same serialization and demands the same bytes. Second, the four
Go2 Stairs ids register with the recipe settings the brief fixes: recipe C
upstream everywhere except the terrain mix, recipe A equal to the G1 family
command/curriculum values, Go2 rewards and termination kept, both `-Clean`
modes scan-noise-free. The registry side (four TaskSpec rows, the go2 robot
row, recipe C's bridged-eval refusal) is pinned in the same file, because the
measured contract is the fact that joins the two repos.

Cfg-level tests only: env builds run as the lane's gate smokes, not in the
suite. mjlab is required for the cfg reads (the registry tests run anywhere).
"""

from __future__ import annotations

import dataclasses
import json
import unittest
from pathlib import Path
from types import FunctionType, BuiltinFunctionType, MethodType

try:
    import mjlab  # noqa: F401  -- availability probe only

    HAS_MJLAB = True
except ImportError:  # pragma: no cover - exercised by the host-side run
    HAS_MJLAB = False

if HAS_MJLAB:
    # Registering the tasks is import-triggered; without these two imports the
    # registry is empty and every load_env_cfg below raises KeyError.
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401

from scaldp.config import TASKS
from scaldp.supervision.manifests import (
    GO2_TEACHER_MANIFEST,
    canonical_family,
    load_teacher_records_for_robot,
    sha256,
)
from scaldp.envs.mjlab import build_mjlab_env
from scaldp.tasks import (
    ROBOT_SPECS,
    TASK_SPECS,
    get_robot_spec,
    get_task_spec,
    teacher_contract_for_task,
)


ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = ROOT / "tests/goldens/g1_stairs_env_cfg.json"

GO2_STAIRS_IDS = (
    "Unitree-Go2-Stairs",
    "Unitree-Go2-Stairs-Clean",
    "Unitree-Go2-Stairs-G1Cmd",
    "Unitree-Go2-Stairs-G1Cmd-Clean",
)


# The serializer the golden was captured with. Keep the two in step: a change
# here invalidates the golden, and the fix is to RECAPTURE it from a
# pre-factor-out tree, never to regenerate the golden in place.
def _walk(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _walk(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_walk(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_walk(v) for v in obj)
    if isinstance(obj, (FunctionType, BuiltinFunctionType, MethodType)):
        return f"<func {obj.__module__}.{obj.__qualname__}>"
    if isinstance(obj, type):
        return f"<class {obj.__module__}.{obj.__qualname__}>"
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            "__dataclass__": f"{type(obj).__module__}.{type(obj).__qualname__}",
            **{f.name: _walk(getattr(obj, f.name)) for f in dataclasses.fields(obj)},
        }
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        return {
            "__type__": f"{type(obj).__module__}.{type(obj).__qualname__}",
            **{k: _walk(v) for k, v in d.items()},
        }
    return repr(obj)


def _without_logging_v2_metrics(resolved):
    """Keep the frozen simulation golden; P3 tests cover the three added metrics."""
    projected = dict(resolved)
    projected["metrics"] = {
        name: term
        for name, term in resolved["metrics"].items()
        if name
        not in {"action_abs_mean", "action_nominal_exceedance", "action_saturation"}
    }
    return projected


class G1StairsGoldenTests(unittest.TestCase):
    """Pin the G1 simulation config, excluding P3's tested logging-only additions."""

    @unittest.skipUnless(HAS_MJLAB, "reading the registered stairs task needs mjlab")
    def test_the_resolved_g1_stairs_cfgs_equal_the_prefactorout_golden(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        for key, play in (("train", False), ("play", True)):
            with self.subTest(variant=key):
                resolved = _without_logging_v2_metrics(
                    _walk(load_env_cfg("Unitree-G1-Stairs", play=play))
                )
                self.assertEqual(resolved, golden[key])
        # Strict byte identity on top of structural equality: the dump must
        # reproduce the golden file's exact bytes (insertion-ordered dicts, so
        # this also pins the sub-terrain order the generator iterates).
        text = json.dumps(
            {
                "capture": golden["capture"],
                "train": _without_logging_v2_metrics(
                    _walk(load_env_cfg("Unitree-G1-Stairs", play=False))
                ),
                "play": _without_logging_v2_metrics(
                    _walk(load_env_cfg("Unitree-G1-Stairs", play=True))
                ),
            },
            indent=1,
            sort_keys=False,
        )
        self.assertEqual(text + "\n", GOLDEN_PATH.read_text(encoding="utf-8"))


def _command_ranges(cfg):
    r = cfg.commands["twist"].ranges
    return (tuple(r.lin_vel_x), tuple(r.lin_vel_y), tuple(r.ang_vel_z))


@unittest.skipUnless(HAS_MJLAB, "reading the registered go2 tasks needs mjlab")
class Go2StairsCfgTests(unittest.TestCase):
    """The recipe settings the brief fixes, read off the registered cfgs."""

    def test_the_four_go2_ids_are_registered(self) -> None:
        from mjlab.tasks.registry import list_tasks

        for task_id in GO2_STAIRS_IDS:
            with self.subTest(task_id=task_id):
                self.assertIn(task_id, list_tasks())

    def test_recipe_c_stays_upstream_except_the_terrain_mix(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        cfg = load_env_cfg("Unitree-Go2-Stairs", play=False)
        self.assertEqual(_command_ranges(cfg), ((-1.0, 2.0), (-1.0, 1.0), (-1.0, 1.0)))
        self.assertIn("command_vel", cfg.curriculum)
        self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 5)
        generator = cfg.scene.terrain.terrain_generator
        self.assertEqual(tuple(generator.difficulty_range), (0.0, 1.0))
        self.assertEqual(
            set(generator.sub_terrains), {"pyramid_stairs", "pyramid_stairs_inv"}
        )
        self.assertEqual(cfg.sim.nconmax, 140)
        scan = cfg.observations["actor"].terms["height_scan"].noise
        self.assertEqual((scan.n_min, scan.n_max), (-0.1, 0.1))
        # Go2 keeps its own gait and contact handling in both recipes.
        self.assertEqual(
            cfg.rewards["foot_gait"].params["offset"], [0.0, 0.5, 0.5, 0.0]
        )
        self.assertEqual(
            cfg.terminations["illegal_contact"].params["sensor_name"],
            "nonfoot_ground_touch",
        )

    def test_recipe_a_command_and_curriculum_equal_the_g1_family_values(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        g1 = load_env_cfg("Unitree-G1-Stairs", play=False)
        go2 = load_env_cfg("Unitree-Go2-Stairs-G1Cmd", play=False)
        self.assertEqual(_command_ranges(go2), _command_ranges(g1))
        self.assertEqual(
            ("command_vel" in go2.curriculum), ("command_vel" in g1.curriculum)
        )
        self.assertEqual(
            go2.scene.terrain.max_init_terrain_level,
            g1.scene.terrain.max_init_terrain_level,
        )
        self.assertEqual(_command_ranges(go2), ((0.0, 1.0), (0.0, 0.0), (-1.0, 1.0)))
        self.assertNotIn("command_vel", go2.curriculum)
        self.assertEqual(go2.scene.terrain.max_init_terrain_level, 2)
        # The comparison is commands/curriculum only: Go2 keeps its own rewards.
        self.assertEqual(
            go2.rewards["foot_gait"].params["offset"], [0.0, 0.5, 0.5, 0.0]
        )

    def test_clean_strips_the_actor_scan_noise(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        for task_id in ("Unitree-Go2-Stairs-Clean", "Unitree-Go2-Stairs-G1Cmd-Clean"):
            with self.subTest(task_id=task_id):
                cfg = load_env_cfg(task_id, play=False)
                self.assertIsNone(cfg.observations["actor"].terms["height_scan"].noise)

    def test_the_play_cfgs_follow_the_g1_family_shape(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        for task_id in GO2_STAIRS_IDS:
            cfg = load_env_cfg(task_id, play=True)
            generator = cfg.scene.terrain.terrain_generator
            with self.subTest(task_id=task_id):
                self.assertEqual(cfg.curriculum, {})
                self.assertEqual((generator.num_rows, generator.num_cols), (5, 5))
                self.assertFalse(generator.curriculum)
        # Recipe A pins lateral 0 in play; Go2's play overrides never widen it.
        g1cmd_play = load_env_cfg("Unitree-Go2-Stairs-G1Cmd", play=True)
        self.assertEqual(_command_ranges(g1cmd_play)[1], (0.0, 0.0))


# Frozen literal copies of the four rows, from the brief and the measured
# contract. Never derive these from TASK_SPECS: the comparison is the point.
FROZEN_GO2_STAIRS_ROWS = {
    "Unitree-Go2-Stairs": {
        "robot": "go2",
        "family": "stairs",
        "mode": "",
        "actor_obs_dim": 234,
        "critic_obs_dim": 261,
        "action_dim": 12,
        "control_frequency_hz": 50,
        "action_term": "joint_pos",
        "has_terrain_grid": True,
        "has_twist_command": True,
        "analysis_profile": "go2_velocity",
        "campaign_task": True,
        "action_matching": False,
        "supports_bridged_eval": False,
        "eval_lateral_command": None,
        "eval_actor_scan_unoise": (-0.1, 0.1),
        "play_grid": (5, 5),
        "train_grid": (10, 20),
    },
    "Unitree-Go2-Stairs-Clean": {
        "robot": "go2",
        "family": "stairs",
        "mode": "-Clean",
        "actor_obs_dim": 234,
        "critic_obs_dim": 261,
        "action_dim": 12,
        "control_frequency_hz": 50,
        "action_term": "joint_pos",
        "has_terrain_grid": True,
        "has_twist_command": True,
        "analysis_profile": "go2_velocity",
        "campaign_task": True,
        "action_matching": False,
        "supports_bridged_eval": False,
        "eval_lateral_command": None,
        "eval_actor_scan_unoise": None,
        "play_grid": (5, 5),
        "train_grid": (10, 20),
    },
    "Unitree-Go2-Stairs-G1Cmd": {
        "robot": "go2",
        "family": "stairs",
        "mode": "",
        "actor_obs_dim": 234,
        "critic_obs_dim": 261,
        "action_dim": 12,
        "control_frequency_hz": 50,
        "action_term": "joint_pos",
        "has_terrain_grid": True,
        "has_twist_command": True,
        "analysis_profile": "go2_velocity",
        "campaign_task": True,
        "action_matching": True,  # S-T-GO2-STUDENT-AM: the Go2 action-matching task
        "supports_bridged_eval": True,
        "eval_lateral_command": (0.0, 0.0),
        "eval_actor_scan_unoise": (-0.1, 0.1),
        "play_grid": (5, 5),
        "train_grid": (10, 20),
    },
    "Unitree-Go2-Stairs-G1Cmd-Clean": {
        "robot": "go2",
        "family": "stairs",
        "mode": "-Clean",
        "actor_obs_dim": 234,
        "critic_obs_dim": 261,
        "action_dim": 12,
        "control_frequency_hz": 50,
        "action_term": "joint_pos",
        "has_terrain_grid": True,
        "has_twist_command": True,
        "analysis_profile": "go2_velocity",
        "campaign_task": True,
        "action_matching": False,
        "supports_bridged_eval": True,
        "eval_lateral_command": (0.0, 0.0),
        "eval_actor_scan_unoise": None,
        "play_grid": (5, 5),
        "train_grid": (10, 20),
    },
}

BRIDGED_LOCK_MESSAGE = (
    "bridged evaluation profiles are locked to the G1 contract and 50 Hz"
)


class Go2RegistryTests(unittest.TestCase):
    def test_the_four_rows_equal_the_frozen_literals(self) -> None:
        for task_id, expected in FROZEN_GO2_STAIRS_ROWS.items():
            with self.subTest(task_id=task_id):
                spec = get_task_spec(task_id)
                self.assertEqual(
                    {name: getattr(spec, name) for name in expected}, expected
                )
                self.assertTrue(TASKS[task_id] == "stairs")

    def test_the_go2_robot_row_carries_the_measured_contract_and_asset_names(
        self,
    ) -> None:
        spec = get_robot_spec("go2")
        self.assertEqual(spec.teacher_contract, (234, 12))
        self.assertEqual(spec.teacher_manifest, GO2_TEACHER_MANIFEST)
        self.assertEqual(spec.mixed_task_id, "Unitree-Go2-Rough")
        self.assertEqual(spec.foot_bodies, ("FL_calf", "FR_calf", "RL_calf", "RR_calf"))
        self.assertEqual(len(spec.leg_joints), 12)
        self.assertEqual(ROBOT_SPECS["go2"].name_prefix, "go2")

    def test_the_teacher_contract_resolves_through_go2(self) -> None:
        self.assertEqual(
            teacher_contract_for_task("Unitree-Go2-Stairs-G1Cmd"), (234, 12)
        )

    def test_recipe_c_refuses_a_bridged_profile_with_the_lock_message(self) -> None:
        # The lock fires before any mjlab machinery runs, so the numeric
        # arguments below are never used.
        with self.assertRaises(ValueError) as raised:
            build_mjlab_env(
                "Unitree-Go2-Stairs", 2, "cpu", 0, evaluation_profile="play_headline"
            )
        self.assertEqual(str(raised.exception), BRIDGED_LOCK_MESSAGE)

    def test_recipe_c_clean_refuses_a_bridged_profile_too(self) -> None:
        with self.assertRaises(ValueError) as raised:
            build_mjlab_env(
                "Unitree-Go2-Stairs-Clean",
                2,
                "cpu",
                0,
                evaluation_profile="training_bridge",
            )
        self.assertEqual(str(raised.exception), BRIDGED_LOCK_MESSAGE)

    def test_recipe_a_declares_the_bridged_contract(self) -> None:
        for task_id in ("Unitree-Go2-Stairs-G1Cmd", "Unitree-Go2-Stairs-G1Cmd-Clean"):
            spec = get_task_spec(task_id)
            with self.subTest(task_id=task_id):
                self.assertTrue(spec.supports_bridged_eval)
                self.assertEqual(spec.eval_lateral_command, (0.0, 0.0))

    def test_the_mixed_go2_grid_carries_its_measured_row(self) -> None:
        # S-T-GO2-STUDENT-AM added the row, measured in the image on 2026-09-25
        # (build, reset, 3 steps on CPU). Recipe C commands (lateral -1..1), so
        # no bridged evaluation; neither a campaign nor an action-matching task.
        spec = TASK_SPECS["Unitree-Go2-Rough"]
        self.assertEqual(
            (
                spec.robot,
                spec.family,
                spec.contract,
                spec.control_frequency_hz,
                spec.action_term,
            ),
            ("go2", "mixed", (234, 261, 12), 50, "joint_pos"),
        )
        self.assertEqual((spec.play_grid, spec.train_grid), ((5, 5), (10, 20)))
        self.assertEqual(spec.eval_actor_scan_unoise, (-0.1, 0.1))
        self.assertFalse(spec.supports_bridged_eval)
        self.assertIsNone(spec.eval_lateral_command)
        self.assertFalse(spec.campaign_task)
        self.assertFalse(spec.action_matching)


class Go2TeacherManifestTests(unittest.TestCase):
    """H-E29: the Go2 teacher manifest, wired the way G1's is.

    The row is RATIFIED -- Chris ratified the cell 4 / seed 1 row on 2026-09-25,
    after the control plane's rule (highest clipped eval/return_mean over the
    three recipe A seeds) selected it -- and the pins below are what makes that
    visible and resolvable everywhere G1's manifest is: the evaluator and the ppo
    viewer resolve it without --checkpoint.
    """

    def test_the_manifest_row_and_contract_are_the_measured_go2_facts(self) -> None:
        manifest = json.loads((ROOT / GO2_TEACHER_MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(manifest["artifact_root"], "artifacts/go2_teachers")
        self.assertEqual(
            {
                key: manifest["contract"][key]
                for key in (
                    "actor_observation_dim",
                    "critic_observation_dim",
                    "action_dim",
                    "control_frequency_hz",
                )
            },
            {
                "actor_observation_dim": 234,
                "critic_observation_dim": 261,
                "action_dim": 12,
                "control_frequency_hz": 50,
            },
        )
        rows = manifest["specialists"]
        # Slopes, rough and waves joined on 2026-09-29 (H-E45); pinned in
        # tests/trudi/test_trudi_candidate_a_go2_routing.py.
        self.assertEqual(
            set(rows),
            {
                "go2_stairs_g1cmd",
                "go2_slopes_g1cmd",
                "go2_rough_g1cmd",
                "go2_waves_g1cmd",
            },
        )
        row = rows["go2_stairs_g1cmd"]
        self.assertEqual(row["terrain_family"], "go2_stairs_g1cmd")
        self.assertEqual(row["task_id_as_trained"], "Unitree-Go2-Stairs-G1Cmd")
        self.assertEqual(row["checkpoint"]["path"], "go2_stairs_g1cmd/model_9999.pt")
        self.assertRegex(row["checkpoint"]["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(manifest["status"]["state"], "ratified")
        self.assertIn("Ratified by Chris on 2026-09-25", manifest["status"]["note"])
        self.assertIn("cell 4 / seed 1", manifest["status"]["note"])

    def test_the_records_resolve_for_the_go2_robot_without_a_checkpoint(self) -> None:
        records = load_teacher_records_for_robot("go2", ROOT)
        record = records[canonical_family("go2_stairs_g1cmd")]
        self.assertEqual(record.task_id, "Unitree-Go2-Stairs-G1Cmd")
        self.assertEqual(
            record.container_checkpoint,
            "artifacts/go2_teachers/go2_stairs_g1cmd/model_9999.pt",
        )
        self.assertEqual(teacher_contract_for_task(record.task_id), (234, 12))

    def test_the_recorded_hash_matches_the_copied_checkpoint(self) -> None:
        record = load_teacher_records_for_robot("go2", ROOT)["go2_stairs_g1cmd"]
        path = record.resolve(ROOT)
        self.assertTrue(path.is_file(), f"missing copied teacher artifact: {path}")
        self.assertEqual(sha256(path), record.sha256)
        # Frozen: cell 4's model_9999.pt (the clipped-rule pick), agreeing with the
        # H-E24 provenance table.
        self.assertEqual(
            record.sha256,
            "2e3ff3b9265731ce20cf450a3d44e8c26c6afdb5f4d6a7f3e6ca0541d78ceecb",
        )

    def test_the_ppo_viewer_resolves_the_go2_teacher_without_a_checkpoint(self) -> None:
        import argparse

        from scripts.viewers.ppo import _resolve_checkpoint

        args = argparse.Namespace(ckpt=None, task="Unitree-Go2-Stairs-G1Cmd")
        resolved = _resolve_checkpoint(args, None)
        self.assertEqual(
            resolved, ROOT / "artifacts/go2_teachers/go2_stairs_g1cmd/model_9999.pt"
        )
        self.assertEqual(args.task, "Unitree-Go2-Stairs-G1Cmd")

    def test_the_evaluator_takes_the_go2_teacher_off_its_refusal_list(self) -> None:
        try:
            from scripts import eval_ppo_reference
        except ImportError:  # pragma: no cover - exercised by the host-side run
            self.skipTest("torch is not importable here")
        self.assertEqual(
            eval_ppo_reference.NO_INHERITED_TEACHER_TERRAINS,
            ("ant_flat", "go2_stairs_upstream"),
        )


if __name__ == "__main__":
    unittest.main()
