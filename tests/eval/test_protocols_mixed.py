"""CPU recipes and labelled runtime doubles; no physics or performance proof."""

import copy
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

from scaldp.eval.interfaces import (
    EvalCell,
    FileRef,
    PolicyDescription,
    PolicyRef,
    RuntimePins,
    StepSnapshot,
)
from scaldp.eval.protocols.native import (
    actor_observation_signature,
    build_native_config,
    config_facts,
    describe_config,
)
from scaldp.eval.protocols.mixed import MixedRuntime, build_mixed_config, exposure_facts
from scaldp.eval.resolve import resolve_cell, EXPECTED_PIN
from scaldp.eval.spec import load_suite, DeclarationError

ROOT = Path(__file__).resolve().parents[2]
PINS = RuntimePins("f" * 40, EXPECTED_PIN, "sha256:" + "0" * 64)


def cell_for(name="mixed", profile="scan", robot="go2"):
    suite = load_suite(
        ROOT
        / (
            "eval/configs/suites/go2-terrain-transfer-v1.yaml"
            if robot == "go2"
            else "eval/configs/suites/g1-mixed-v1.yaml"
        )
    )
    condition = suite.conditions[name]
    source_task = (
        ("Unitree-Go2-Stairs-G1Cmd" + ("-Depth" if profile == "depth" else ""))
        if robot == "go2"
        else "Unitree-G1-Stairs"
    )
    ref = PolicyRef(
        "actor",
        "go2_depth_ppo" if profile == "depth" else "ppo_rsl_rl",
        profile,
        FileRef(Path("/unopened"), "0" * 64),
        "deterministic_mean",
        {"training_task_id": source_task},
    )
    return EvalCell(
        "test", "test", suite.id, ref, condition, 0, condition.episodes, 0.25
    )


def descriptor(cell, oracle=False):
    cfg = (
        build_mixed_config(cell)
        if cell.condition.terrain
        else build_native_config(cell)
    )
    _, observation, action = describe_config(cfg, cell)
    return PolicyDescription(
        cell.policy.id,
        cell.condition.robot,
        cell.policy.provenance["training_task_id"],
        cell.policy.observation_profile,
        actor_observation_signature(observation),
        action,
        50,
        ("oracle_labels",) if oracle else (),
        {"families": ["waves", "rough", "slopes", "stairs"]} if oracle else {},
        {},
        cell.policy.sampling,
        {},
    )


class MixedProtocolsTests(unittest.TestCase):
    def test_go2_scan_depth_and_g1_resolve_without_checkpoint_or_env(self):
        with patch(
            "mjlab.envs.ManagerBasedRlEnv", side_effect=AssertionError("no physics")
        ):
            for robot, profile in (("go2", "scan"), ("go2", "depth"), ("g1", "scan")):
                cell = cell_for(robot=robot, profile=profile)
                trial = resolve_cell(cell, descriptor(cell), PINS)
                exposure = trial.world["scene"]["terrain"]["evaluation_exposure"]
                self.assertEqual(
                    exposure["family_trial_counts"],
                    dict.fromkeys(("stairs", "slopes", "rough", "waves"), 50),
                )
                self.assertEqual(
                    exposure["family_trial_weights"],
                    dict.fromkeys(("stairs", "slopes", "rough", "waves"), 0.25),
                )
                self.assertEqual(sum(exposure["column_trial_counts"].values()), 200)
                self.assertAlmostEqual(
                    sum(exposure["column_trial_weights"].values()), 1.0
                )
                self.assertEqual(
                    trial.provenance["training_task_id"],
                    cell.policy.provenance["training_task_id"],
                )
                self.assertEqual(
                    trial.action["dimension"], 12 if robot == "go2" else 29
                )

    def test_slopes_rebuild_reuses_depth_interface_and_has_no_hidden_stairs(self):
        stairs, slopes = cell_for("stairs", "depth"), cell_for("slopes", "depth")
        source = descriptor(stairs)
        trial = resolve_cell(slopes, source, PINS)
        exposure = trial.provenance["terrain_exposure"]
        self.assertEqual(exposure["semantics"], "rebuilt_terrain_subset")
        self.assertEqual(exposure["column_family_counts"], {"slopes": 5})
        self.assertTrue(
            all(
                "slope" in name
                for name in exposure["generator"]["fields"]["sub_terrains"]
            )
        )
        self.assertEqual(exposure["family_trial_counts"], {"slopes": 200})
        self.assertEqual(trial.policy.observation, source.observation)
        self.assertEqual(trial.action, source.action)
        self.assertEqual(
            trial.provenance["target_task_id"], "Unitree-Go2-Rough-G1Cmd-Depth"
        )
        self.assertIn("unknown", exposure["held_out_status"])
        self.assertNotIn("randomize_terrain", trial.world["events"])
        self.assertEqual(tuple(exposure["starts"]["terrain_row"]), (0,) * 200)

    def test_start_slice_keeps_full_world_and_global_assignment_across_partial_batches(
        self,
    ):
        cell = cell_for("stairs-starts")
        cell = replace(
            cell, episodes=13, condition=replace(cell.condition, batch_envs=4)
        )
        cfg = build_mixed_config(cell)
        exposure = exposure_facts(cfg, cell)
        self.assertEqual(exposure["semantics"], "mixed_grid_start_subset")
        self.assertEqual(len(exposure["column_map"]), 20)
        self.assertEqual(
            exposure["family_trial_counts"],
            {"stairs": 13, "slopes": 0, "rough": 0, "waves": 0},
        )
        self.assertEqual(
            [len(b["starts"]["family"]) for b in exposure["batches"]], [4, 4, 4, 1]
        )
        self.assertEqual(
            [c for b in exposure["batches"] for c in b["starts"]["terrain_column"]],
            exposure["starts"]["terrain_column"],
        )
        self.assertEqual(
            exposure["starts"]["terrain_column"],
            [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2],
        )

    def test_columns_must_receive_trials(self):
        cell = replace(cell_for(), episodes=19)
        with self.assertRaisesRegex(ValueError, "cannot cover"):
            exposure_facts(build_mixed_config(cell), cell)

    def test_subset_reordering_and_offgrid_labels_keep_family_meaning(self):
        from scaldp.supervision.oracle import OracleTerrainLabels
        from scaldp.envs.terrain import build_column_map

        cell = cell_for()
        cell = replace(
            cell,
            condition=replace(
                cell.condition,
                terrain={
                    **cell.condition.terrain,
                    "families": ["waves", "slopes"],
                    "num_cols": 8,
                },
            ),
        )
        cfg = build_mixed_config(cell)
        generator = cfg.scene.terrain.terrain_generator
        oracle = OracleTerrainLabels(
            build_column_map(generator.sub_terrains, 8),
            families=["waves", "slopes"],
            num_rows=10,
            num_cols=8,
            size_x=generator.size[0],
            size_y=generator.size[1],
        )
        labels = oracle.labels(
            torch.tensor([[0.0, -1000.0], [0.0, 1000.0], [1000.0, 0.0]])
        )
        self.assertFalse(labels.valid[0])
        self.assertFalse(labels.valid[1])
        self.assertTrue(labels.valid[2])
        self.assertEqual(
            [oracle.families[i] for i in labels.labels[:2]], ["slopes", "waves"]
        )
        self.assertTrue(torch.all(labels.labels >= 0))
        self.assertTrue(torch.all(labels.labels < 2))

    def test_oracle_capability_requires_expert_coverage(self):
        cell = cell_for()
        p = descriptor(cell, oracle=True)
        trial = resolve_cell(cell, p, PINS)
        self.assertEqual(trial.provenance["actor_capabilities"], ("oracle_labels",))
        with self.assertRaisesRegex(ValueError, "cover target"):
            resolve_cell(cell, replace(p, architecture={"families": ["stairs"]}), PINS)
        with self.assertRaisesRegex(ValueError, "unavailable actor capability"):
            resolve_cell(
                cell, replace(p, required_capabilities=("future_capability",)), PINS
            )

    def test_changed_camera_actions_robot_and_world_are_refused(self):
        cell = cell_for("slopes", "depth")
        p = descriptor(cell)
        for changed in (
            replace(p, robot="g1"),
            replace(
                p,
                observation={
                    **p.observation,
                    "groups": {"actor": [45], "camera": [1, 10, 10]},
                },
            ),
            replace(p, action={**p.action, "dimension": 29}),
        ):
            with self.assertRaises(ValueError):
                resolve_cell(cell, changed, PINS)
        cfg = build_mixed_config(cell)
        next(iter(cfg.rewards.values())).weight = 99.0
        with patch("scaldp.eval.protocols.mixed.build_mixed_config", return_value=cfg):
            with self.assertRaisesRegex(ValueError, "mixed factory recipe"):
                resolve_cell(cell, p, PINS)

    def test_strict_declarations_reject_invalid_recipes(self):
        data = yaml.safe_load(
            (ROOT / "eval/configs/suites/go2-terrain-transfer-v1.yaml").read_text()
        )
        changes = (
            lambda c: c["terrain"].update(difficulty_range=[0.0, 1.1]),
            lambda c: c["terrain"].update(families=["stairs", "stairs"]),
            lambda c: c["terrain"].update(start_family="unknown"),
            lambda c: c.update(factory_profile="go2-g1cmd-native-stairs-v1"),
            lambda c: c["terrain"].update(num_cols=2),
            lambda c: c["terrain"].update(reporting_filter="stairs"),
            lambda c: c["terrain"].update(restrict_to_teacher_subterrains="yes"),
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "suite.yaml"
            for change in changes:
                d = copy.deepcopy(data)
                change(d["conditions"]["mixed"])
                path.write_text(yaml.safe_dump(d))
                with self.assertRaises(DeclarationError):
                    load_suite(path)

    def test_mixed_runtime_double_pins_and_retains_start_stamps(self):
        cell = replace(
            cell_for(),
            episodes=23,
            condition=replace(cell_for().condition, batch_envs=7),
        )
        cfg = build_mixed_config(cell)
        exposure = exposure_facts(cfg, cell)
        batch = exposure["batches"][3]
        n = 2
        cfg.scene.num_envs = n

        class EnvDouble:
            def __init__(self, cfg, device):
                self.cfg = cfg
                self.num_envs = n
                self.step_dt = 0.02
                self.device = device
                self.closed = False
                terrain = SimpleNamespace(
                    terrain_origins=torch.arange(10 * 20 * 3)
                    .reshape(10, 20, 3)
                    .float(),
                    terrain_levels=torch.zeros(n, dtype=torch.long),
                    terrain_types=torch.zeros(n, dtype=torch.long),
                    env_origins=torch.zeros(n, 3),
                )
                self.scene = {
                    "robot": SimpleNamespace(
                        data=SimpleNamespace(root_link_pos_w=torch.zeros(n, 3))
                    )
                }
                self.scene = SceneDouble(self.scene, terrain)

            def reset(self, seed):
                return None, {}

            def close(self):
                self.closed = True

        class SceneDouble(dict):
            def __init__(self, entities, terrain):
                super().__init__(entities)
                self.terrain = terrain

        runtime = MixedRuntime(
            cfg,
            "Unitree-Go2-Rough-G1Cmd",
            config_facts(cfg),
            env_type=EnvDouble,
            device="cpu",
            exposure=exposure,
            batch_starts=batch["starts"],
        )
        with patch.object(
            runtime.native, "_observations", return_value="double observations"
        ):
            self.assertEqual(runtime.reset(3), "double observations")
        self.assertEqual(runtime.env.scene.terrain.terrain_types.tolist(), [1, 2])
        with patch(
            "scaldp.eval.protocols.native.NativeRuntime.snapshot",
            return_value=StepSnapshot({}),
        ):
            stamp = runtime.snapshot().values
            self.assertEqual(stamp["start_terrain_column"], (1, 2))
            self.assertEqual(stamp["start_family"], ("stairs", "stairs"))
            self.assertIn("start_root_x", stamp)
            # Stairs-only batch: the waves spawn rule is recorded and lifts nothing.
            self.assertEqual(exposure["spawn_rule"]["id"], "waves_surface_lift_v1")
            self.assertEqual(stamp["start_spawn_lift_m"], (0.0, 0.0))
        labels = runtime.actor_inputs(("oracle_labels",))["oracle_labels"]
        self.assertEqual(labels["families"], runtime.oracle.families)
        self.assertEqual(tuple(labels["labels"].shape), (2,))
        runtime.close()
        self.assertTrue(runtime.env.closed)

        class BadGridDouble(EnvDouble):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.scene.terrain.terrain_origins = torch.zeros(9, 20, 3)

        with self.assertRaisesRegex(ValueError, "planned geometry"):
            MixedRuntime(
                cfg,
                "Unitree-Go2-Rough-G1Cmd",
                config_facts(cfg),
                env_type=BadGridDouble,
                device="cpu",
                exposure=exposure,
                batch_starts=batch["starts"],
            )

    def test_all_protocols_have_distinct_full_identity(self):
        from scaldp.eval.identity import build_trial_identity

        digests = []
        for name in ("stairs", "slopes", "mixed", "stairs-starts"):
            cell = cell_for(name)
            trial = resolve_cell(cell, descriptor(cell), PINS)
            digests.append(build_trial_identity(trial)["identity_sha256"])
        self.assertEqual(len(set(digests)), 4)

    @unittest.skipUnless(
        (ROOT / "artifacts/go2_teachers/go2_stairs_g1cmd/model_9999.pt").is_file(),
        "requires dispatch artifact mount",
    )
    def test_dispatched_scan_depth_and_base_load_on_real_subset_and_mixed_recipes(self):
        from .test_adapters_real import real_ref
        from .test_adapters import batch, guards
        from scaldp.eval.adapters import describe_policy, load_actor
        from scaldp.eval.interfaces import ActorContext

        for name in ("scan", "depth", "base"):
            ref = real_ref(name)
            with guards():
                p = describe_policy(ref)
                for target in ("slopes", "mixed"):
                    cell = cell_for(target, ref.observation_profile)
                    cell = replace(
                        cell,
                        policy=ref,
                        condition=replace(cell.condition, batch_envs=2),
                    )
                    trial = resolve_cell(cell, p, PINS)
                    actor = load_actor(ref, trial, "cpu")
                    obs = batch(depth=name == "depth")
                    actor.reset((0, 1))
                    actions = actor.act(obs, ActorContext(cell.id, (0, 1), 0, {}))
                    self.assertEqual(tuple(actions.shape), (2, 12))
                    self.assertTrue(torch.isfinite(actions).all())
                    self.assertEqual(
                        trial.policy.training_task_id,
                        ref.provenance["training_task_id"],
                    )
                    actor.close()

    def test_generated_oracle_loads_on_reordered_subset_without_kd_protocol(self):
        from . import test_adapters as adapters
        from scaldp.eval.adapters import describe_policy, load_actor
        from scaldp.eval.interfaces import ActorContext

        fixture = adapters.OracleTests()
        fixture.setUp()
        try:
            ref = fixture.oracle_ref()
            cell = cell_for()
            cell = replace(
                cell,
                policy=ref,
                condition=replace(
                    cell.condition,
                    batch_envs=2,
                    terrain={
                        **cell.condition.terrain,
                        "families": ["slopes", "stairs"],
                        "num_cols": 8,
                    },
                ),
            )
            with adapters.guards():
                p = describe_policy(ref)
                trial = resolve_cell(cell, p, PINS)
                actor = load_actor(ref, trial, "cpu")
                actor.reset((0, 1))
                obs = adapters.batch()
                result = actor.act(
                    obs,
                    ActorContext(
                        cell.id,
                        (0, 1),
                        0,
                        {
                            "oracle_labels": {
                                "families": ("slopes", "stairs"),
                                "labels": torch.tensor([0, 1]),
                            }
                        },
                    ),
                )
                for i, family in enumerate(("slopes", "stairs")):
                    expected = actor.model.teachers[family](
                        obs.groups["actor"][i : i + 1]
                    )[0]
                    torch.testing.assert_close(result[i], expected)
                actor.close()
        finally:
            fixture.tearDown()

    def test_cli_preview_one_depth_policy_on_stairs_and_slopes(self):
        import json
        import subprocess
        import sys
        from .test_core_spec import pair_data, write_pair

        suite = yaml.safe_load(
            (ROOT / "eval/configs/suites/go2-terrain-transfer-v1.yaml").read_text()
        )
        data = pair_data()
        data["policies"].pop("scan")
        data["cells"] = [{"policies": ["depth"], "conditions": ["stairs", "slopes"]}]
        data["comparisons"] = []
        with tempfile.TemporaryDirectory() as td:
            path = write_pair(td, suite=suite, pair=data)
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/eval_policy.py",
                    "--operation",
                    "preview",
                    "--spec",
                    str(path),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
        preview = json.loads(result.stdout)
        self.assertEqual(
            (preview["cell_count"], preview["episodes_requested"]), (8, 1600)
        )
        self.assertEqual({entry["policy"] for entry in preview["cells"]}, {"depth"})
        self.assertEqual(
            {entry["task_id"] for entry in preview["cells"]},
            {"Unitree-Go2-Stairs-G1Cmd-Depth", "Unitree-Go2-Rough-G1Cmd-Depth"},
        )
