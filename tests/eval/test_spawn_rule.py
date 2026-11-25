"""Evaluator waves spawn rule (H-E157): heightfield lookup, lift, verifier refusal."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from scaldp.eval.protocols.spawn import (
    EVERY_RESET_SCOPE,
    SPAWN_RULE,
    EveryResetWavesSpawnLift,
    HeightfieldSurface,
    WavesSpawnLift,
    footprint_offsets,
    spawn_lifts,
)
from scaldp.eval.saved_results import VerifiedAttemptRefused, _refuse_spawn_faults

# One 2 m x 2 m heightfield, 0.2 m tall, centred at (3, 0, -0.1) like mjlab's
# wave tile (geom at -max_height/2). Elevation rises linearly along +x.
NODES = 21
MJCF = f"""
<mujoco>
  <asset>
    <hfield name="wave" nrow="{NODES}" ncol="{NODES}" size="1 1 0.2 0.05"/>
  </asset>
  <worldbody>
    <body name="terrain" pos="3 0 0">
      <geom type="hfield" hfield="wave" pos="0 0 -0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def ramp_model():
    model = mujoco.MjModel.from_xml_string(MJCF)
    ramp = np.tile(np.linspace(0.0, 1.0, NODES), (NODES, 1))  # columns run along x
    model.hfield_data[:] = ramp.reshape(-1)
    return model


class SurfaceTests(unittest.TestCase):
    def test_footprint_covers_centre_and_two_rings(self):
        offsets = footprint_offsets(0.25)
        self.assertEqual(len(offsets), 25)
        self.assertEqual(offsets[0], (0.0, 0.0))
        radii = sorted({round(math.hypot(*xy), 6) for xy in offsets})
        self.assertEqual(radii, [0.0, 0.125, 0.25])

    def test_height_follows_the_hfield_in_world_frame(self):
        surface = HeightfieldSurface(ramp_model())
        # x = 2 is the low edge (z = -0.1), x = 4 the high edge (z = +0.1).
        self.assertAlmostEqual(surface.height(2.0, 0.0), -0.1, places=6)
        self.assertAlmostEqual(surface.height(3.0, 0.5), 0.0, places=6)
        self.assertAlmostEqual(surface.height(4.0, -0.9), 0.1, places=6)
        self.assertAlmostEqual(surface.height(3.55, 0.0), 0.055, places=5)
        self.assertIsNone(surface.height(5.5, 0.0))

    def test_lift_reaches_the_highest_footprint_point_and_never_lowers(self):
        surface = HeightfieldSurface(ramp_model())
        lifts = spawn_lifts(surface, [(3.5, 0.0), (2.3, 0.0)], [0.0, 0.0], radius=0.25)
        # Highest footprint point of the first spawn is at x = 3.75: z = 0.075.
        self.assertAlmostEqual(lifts[0], 0.075, places=6)
        # The second footprint stays below the origin: no lift, no drop.
        self.assertEqual(lifts[1], 0.0)
        with self.assertRaisesRegex(ValueError, "off every heightfield"):
            spawn_lifts(surface, [(9.0, 9.0)], [0.0])


class LiftTests(unittest.TestCase):
    def env_double(self, families, roots):
        n = len(families)
        qpos = torch.zeros(n, 7)
        qpos[:, :3] = torch.tensor(roots)
        qpos[:, 3] = 1.0
        written = {}

        def write_root_link_pose_to_sim(pose, env_ids):
            written["ids"] = env_ids.tolist()
            qpos[env_ids] = pose

        robot = SimpleNamespace(
            data=SimpleNamespace(data=SimpleNamespace(qpos=qpos)),
            indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7)),
            write_root_link_pose_to_sim=write_root_link_pose_to_sim,
        )
        scene = {"robot": robot}
        scene_type = type(
            "Scene", (dict,), {"terrain": SimpleNamespace(env_origins=torch.zeros(n, 3))}
        )
        env = SimpleNamespace(
            device="cpu", sim=SimpleNamespace(mj_model=ramp_model()), scene=scene_type(scene)
        )
        return env, qpos, written

    def test_only_waves_envs_move_and_by_the_footprint_lift(self):
        env, qpos, written = self.env_double(
            ["stairs", "waves", "waves"], [(3.5, 0.0, 0.32)] * 3
        )
        lift = WavesSpawnLift(env, ["stairs", "waves", "waves"])
        lift.apply()
        self.assertEqual(written["ids"], [1, 2])
        self.assertAlmostEqual(qpos[0, 2].item(), 0.32, places=6)
        self.assertAlmostEqual(qpos[1, 2].item(), 0.395, places=5)
        self.assertEqual(lift.lifts[0], 0.0)
        self.assertAlmostEqual(lift.lifts[2], 0.075, places=5)
        # Orientation and xy are written back unchanged.
        self.assertEqual(qpos[1, :2].tolist(), [3.5, 0.0])
        self.assertEqual(qpos[1, 3:].tolist(), [1.0, 0.0, 0.0, 0.0])

    def test_batch_without_waves_builds_nothing_and_writes_nothing(self):
        env, _, written = self.env_double(["stairs"], [(3.5, 0.0, 0.32)])
        lift = WavesSpawnLift(env, ["stairs"])
        self.assertIsNone(lift.surface)
        lift.apply()
        self.assertEqual(written, {})


class EveryResetTests(unittest.TestCase):
    """The reference evaluator's hook (H-E158): every reset, pre-reset origins."""

    def env_double(self, roots, origins_z):
        n = len(roots)
        qpos = torch.zeros(n, 7)
        qpos[:, 3] = 1.0
        origins = torch.zeros(n, 3)
        origins[:, 2] = torch.tensor(origins_z)
        robot = SimpleNamespace(
            data=SimpleNamespace(data=SimpleNamespace(qpos=qpos)),
            indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7)),
        )

        def write_root_link_pose_to_sim(pose, env_ids):
            qpos[env_ids] = pose

        robot.write_root_link_pose_to_sim = write_root_link_pose_to_sim
        terrain = SimpleNamespace(env_origins=origins)
        scene_type = type("Scene", (dict,), {"terrain": terrain})
        env = SimpleNamespace(
            device="cpu",
            num_envs=n,
            sim=SimpleNamespace(mj_model=ramp_model()),
            scene=scene_type({"robot": robot}),
        )
        native_calls = []

        def native_reset_idx(env_ids=None):
            # reset_base: root over the CURRENT origin, 0.32 m up.
            ids = env_ids.tolist()
            native_calls.append(ids)
            for i in ids:
                qpos[i, :2] = torch.tensor(roots[i])
                qpos[i, 2] = origins[i, 2] + 0.32
            # randomize_terrain: the origin now names the next tile.
            origins[env_ids, 2] = 5.0

        env._reset_idx = native_reset_idx
        return env, qpos, native_calls

    def test_lift_uses_the_origin_the_reset_placed_the_root_on(self):
        env, qpos, calls = self.env_double([(3.5, 0.0), (2.3, 0.0)], [0.0, 0.0])
        lift = EveryResetWavesSpawnLift(env)
        lift.install()
        env._reset_idx(None)
        self.assertEqual(calls, [[0, 1]])
        # A post-reset origin (z = 5) would have lowered nothing and lifted nothing.
        self.assertAlmostEqual(qpos[0, 2].item(), 0.395, places=5)
        self.assertAlmostEqual(qpos[1, 2].item(), 0.32, places=6)
        self.assertEqual((lift.resets, lift.lifted), (2, 1))
        self.assertAlmostEqual(lift.max_lift_m, 0.075, places=5)

    def test_auto_reset_lifts_only_the_reset_envs(self):
        env, qpos, calls = self.env_double([(3.5, 0.0), (3.5, 0.0)], [0.0, 0.0])
        lift = EveryResetWavesSpawnLift(env)
        lift.install()
        qpos[0, 2] = 1.234  # env 0 is mid-episode and must not move
        env._reset_idx(torch.tensor([1]))
        self.assertEqual(calls, [[1]])
        self.assertAlmostEqual(qpos[0, 2].item(), 1.234, places=6)
        self.assertAlmostEqual(qpos[1, 2].item(), 0.395, places=5)
        self.assertEqual((lift.resets, lift.lifted), (1, 1))

    def test_record_names_the_rule_and_its_every_reset_scope(self):
        env, _, _ = self.env_double([(3.5, 0.0)], [0.0])
        rule = EveryResetWavesSpawnLift(env).record()["rule"]
        self.assertEqual(rule["id"], SPAWN_RULE["id"])
        self.assertEqual(rule["scope"], EVERY_RESET_SCOPE)
        self.assertEqual(
            {k: v for k, v in rule.items() if k != "scope"},
            {k: v for k, v in SPAWN_RULE.items() if k != "scope"},
        )


def record(trial_id, steps, terminated):
    return SimpleNamespace(trial_id=trial_id, steps=steps, terminated=terminated)


class VerifierTests(unittest.TestCase):
    def resolved(self, rule):
        exposure = {"starts": {}}
        if rule is not None:
            exposure["spawn_rule"] = rule
        return {"provenance": {"terrain_exposure": exposure}}

    def test_step1_termination_under_the_rule_is_refused(self):
        records = [record(0, 1000, False), record(1, 1, True), record(2, 1, True)]
        with self.assertRaises(VerifiedAttemptRefused) as caught:
            _refuse_spawn_faults(self.resolved(SPAWN_RULE), records)
        self.assertEqual(caught.exception.reason, "spawn_fault_step1")
        self.assertEqual(caught.exception.detail["step1_terminations"], 2)
        self.assertEqual(caught.exception.detail["trial_ids"], [1, 2])

    def test_clean_cells_and_pre_rule_records_pass(self):
        clean = [record(0, 1000, False), record(1, 5, True), record(2, 1, False)]
        _refuse_spawn_faults(self.resolved(SPAWN_RULE), clean)
        # Records resolved before the rule keep their old reading.
        faulty = [record(0, 1, True)]
        _refuse_spawn_faults(self.resolved(None), faulty)
        _refuse_spawn_faults({"provenance": {}}, faulty)


if __name__ == "__main__":
    unittest.main()
