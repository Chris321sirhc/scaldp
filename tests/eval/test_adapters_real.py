"""Parity on the three DISPATCHED real checkpoints. CPU inference, no rollout."""

import copy
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from scaldp.eval.adapters import describe_policy, load_actor
from scaldp.eval.adapters.common import read_payload, admit, source_recipe
from scaldp.eval.adapters.flat import base_model
from scaldp.eval.interfaces import PolicyRef, FileRef, ActorContext
from scaldp.eval.protocols.native import actor_observation_signature, describe_config
from scaldp.training_eval.policy_adapters import sha256
from .test_adapters import ROOT, PINS, batch, make_cell, trial_from_description, guards
from scaldp.eval.resolve import resolve_cell

SCAN = "artifacts/go2_teachers/go2_stairs_g1cmd/model_9999.pt"
DEPTH = "artifacts/go2_depth_ppo/go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/model_5086.pt"
BASE = "artifacts/kit-eval-protocol/model_144179200.pt"


def real_ref(name):
    if name == "scan":
        (
            path,
            digest,
            source,
            source_digest,
            loader,
            profile,
            task,
            seed,
            transitions,
        ) = (
            SCAN,
            "2e3ff3b9265731ce20cf450a3d44e8c26c6afdb5f4d6a7f3e6ca0541d78ceecb",
            "configs/go2_teachers/artifacts.json",
            sha256(ROOT / "configs/go2_teachers/artifacts.json"),
            "ppo_rsl_rl",
            "scan",
            "Unitree-Go2-Stairs-G1Cmd",
            1,
            983040000,
        )
    elif name == "depth":
        (
            path,
            digest,
            source,
            source_digest,
            loader,
            profile,
            task,
            seed,
            transitions,
        ) = (
            DEPTH,
            "cc6ec8a777603785596b1c055283385bf781e3e663306c15aa863821d99b3cd2",
            str(Path(DEPTH).parent / "ppo_run_identity.json"),
            "e525c6e77c43f71aca85c6dc6e1357d9094b401b17ae5cf53d56cba773d2c462",
            "go2_depth_ppo",
            "depth",
            "Unitree-Go2-Stairs-G1Cmd-Depth",
            0,
            500072448,
        )
    else:
        (
            path,
            digest,
            source,
            source_digest,
            loader,
            profile,
            task,
            seed,
            transitions,
        ) = (
            BASE,
            "21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce",
            "configs/go2_teachers/artifacts.json",
            sha256(ROOT / "configs/go2_teachers/artifacts.json"),
            "ctrudi",
            "scan",
            "Unitree-Go2-Rough-G1Cmd",
            0,
            144179200,
        )
    return PolicyRef(
        name,
        loader,
        profile,
        FileRef(ROOT / path, digest),
        "ode" if name == "base" else "deterministic_mean",
        {
            "training_task_id": task,
            "training_seed": seed,
            "transitions": transitions,
            "source": FileRef(ROOT / source, source_digest),
        },
    )


@unittest.skipUnless(
    all((ROOT / p).is_file() for p in (SCAN, DEPTH, BASE)),
    "requires dispatch read-only artifact mount",
)
class RealCheckpointTests(unittest.TestCase):
    def test_scan_real_producer_parity_and_frozen_normalizer(self):
        from .test_flat_normalizer import producer_actor

        ref = real_ref("scan")
        with guards():
            desc = describe_policy(ref)
            trial = resolve_cell(make_cell(ref), desc, PINS)
            actor = load_actor(ref, trial, "cpu")
        old = producer_actor(
            torch.load(ref.checkpoint.path, map_location="cpu", weights_only=False)
        )
        before = {k: v.clone() for k, v in actor.model.state_dict().items()}
        for seed, n in ((0, 2), (1, 2), (2, 1)):
            obs = batch(n)
            actor.reset(tuple(range(n)))
            for _ in range(2):
                actual = actor.act(obs, ActorContext("scan", tuple(range(n)), seed, {}))
                with torch.inference_mode():
                    expected = old.mlp(old.obs_normalizer(obs.groups["actor"]))
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(
                    actor.model.obs_normalizer(obs.groups["actor"]),
                    old.obs_normalizer(obs.groups["actor"]),
                    atol=0,
                    rtol=0,
                )
                print(
                    "REAL scan seed",
                    seed,
                    "n",
                    n,
                    "max_abs_diff",
                    float((actual - expected).abs().max()),
                    flush=True,
                )
        self.assertTrue(
            all(torch.equal(before[k], v) for k, v in actor.model.state_dict().items())
        )
        self.assertTrue(
            all(
                not p.requires_grad and p.grad is None for p in actor.model.parameters()
            )
        )
        actor.close()

    def test_depth_real_load_old_loader_parity_freezing_and_clock(self):
        from scaldp.training_eval.depth_adapters import (
            load_depth_model,
            depth_policy_schema,
        )

        ref = real_ref("depth")
        with guards():
            desc = describe_policy(ref)
            trial = resolve_cell(make_cell(ref), desc, PINS)
            actor = load_actor(ref, trial, "cpu")
        self.assertEqual(desc.provenance["transitions"], 500072448)
        old, _, _ = load_depth_model(
            ref.checkpoint.path,
            ref.checkpoint.sha256,
            depth_policy_schema(task_id=ref.provenance["training_task_id"]),
            "go2_depth_ppo",
            torch.device("cpu"),
        )
        before = {k: v.clone() for k, v in actor.model.state_dict().items()}
        for seed, n in ((0, 2), (1, 2), (2, 1)):
            obs = batch(n, depth=True)
            actor.reset(tuple(range(n)))
            for _ in range(2):
                actual = actor.act(
                    obs, ActorContext("depth", tuple(range(n)), seed, {})
                )
                expected = old(obs.groups)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                print(
                    "REAL depth seed",
                    seed,
                    "n",
                    n,
                    "max_abs_diff",
                    float((actual - expected).abs().max()),
                    flush=True,
                )
        self.assertTrue(
            all(torch.equal(before[k], v) for k, v in actor.model.state_dict().items())
        )
        self.assertTrue(
            all(
                not p.requires_grad and p.grad is None for p in actor.model.parameters()
            )
        )
        actor.close()

    def test_depth_source_stamp_is_not_relabelled_for_compatible_terrain_transfer(self):
        import mjlab.tasks, src.tasks
        from mjlab.tasks.registry import load_env_cfg
        from types import SimpleNamespace

        ref = real_ref("depth")
        desc = describe_policy(ref)
        trial = trial_from_description(ref, desc)
        cfg = load_env_cfg("Unitree-Go2-Rough-G1Cmd-Depth", play=True)
        cell = replace(
            trial.cell,
            condition=replace(
                trial.cell.condition,
                observation_profiles={
                    "depth": {"task_id": "Unitree-Go2-Rough-G1Cmd-Depth", "schema": 2}
                },
            ),
        )
        # Double for the future subset owner's target: the existing mixed factory
        # supplies the same actor interface. No terrain subset/rollout is claimed.
        world, obs, action = describe_config(cfg, cell)
        transfer = replace(
            trial,
            cell=cell,
            world=world,
            observation=obs,
            action=action,
            provenance={
                "target_task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
                "training_task_id": desc.training_task_id,
            },
        )
        actor = load_actor(ref, transfer, "cpu")
        self.assertEqual(
            actor.trial.policy.training_task_id, "Unitree-Go2-Stairs-G1Cmd-Depth"
        )
        actor.act(batch(depth=True), ActorContext("depth", (0, 1), 0, {}))
        actor.close()
        obs = copy.deepcopy(dict(transfer.observation))
        obs["schema_version"] = 1
        with self.assertRaises(ValueError):
            admit(ref, replace(transfer, observation=obs), desc)
        for key in ("manager", "sensors"):
            obs = copy.deepcopy(dict(transfer.observation))
            obs[key] = {} if key == "manager" else ()
            with self.assertRaises((ValueError, KeyError)):
                admit(ref, replace(transfer, observation=obs), desc)

    def test_depth_conflicting_source_stamp_and_producer_inputs_are_refused(self):
        from scaldp.eval.adapters.depth import ppo_model, validate_ppo_source
        from .test_adapters import guards

        ref = real_ref("depth")
        payload = read_payload(ref)
        bad = dict(payload)
        bad["infos"] = {"depth_schema": copy.deepcopy(payload["infos"]["depth_schema"])}
        bad["infos"]["depth_schema"]["task_id"] = "Unitree-Go2-Rough-G1Cmd-Depth"
        with self.assertRaisesRegex(ValueError, "source checkpoint stamp"):
            ppo_model(bad, ref.provenance["training_task_id"], "cpu")
        bad["infos"]["depth_schema"] = None
        with self.assertRaises(ValueError):
            ppo_model(bad, ref.provenance["training_task_id"], "cpu")
        bad["infos"]["depth_schema"] = copy.deepcopy(payload["infos"]["depth_schema"])
        bad["infos"]["depth_schema"]["observation"]["perception"]["latency_steps"] = 6
        with self.assertRaises(ValueError):
            ppo_model(bad, ref.provenance["training_task_id"], "cpu")
        from scaldp.eval.adapters.common import read_source

        model, cfg = ppo_model(payload, ref.provenance["training_task_id"], "cpu")
        source = read_source(ref)
        paths = (
            ("observations", "actor", "history_length"),
            ("actions", "joint_pos", "scale"),
            ("decimation",),
        )
        for path in paths:
            changed = copy.deepcopy(source)
            owner = changed["baseline_config"]["env"]
            for key in path[:-1]:
                owner = owner[key]
            owner[path[-1]] = 99
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_ppo_source(ref, payload, changed, cfg)

    def test_protocol_real_model_parity_and_public_admission_inference(self):
        from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint

        ref = real_ref("base")
        payload = read_payload(ref)
        self.assertEqual(payload["format_version"], 3)
        self.assertEqual(payload["profile"], "canonical_reverse_base")
        self.assertEqual(payload["global_transitions"], 144179200)
        with guards():
            model, normalizer, _, _ = base_model(payload, "cpu")
        # Baseline legacy loader allocates a trainer. Only the NEW route is under
        # non-construction guards; this test does not perform a training update.
        old, _ = load_ctrudi_checkpoint(ref.checkpoint.path, "cpu", num_envs=1)
        before = {k: v.clone() for k, v in normalizer.state_dict().items()}
        for sampler in ("ode", "sde"):
            for seed in (0, 17):
                rng = torch.Generator().manual_seed(seed)
                old_rng = torch.Generator().manual_seed(seed)
                for _ in range(2):
                    obs = batch().groups["actor"]
                    with torch.inference_mode():
                        actual = model.sample(
                            normalizer(obs), sampler=sampler, generator=rng
                        )
                        expected = old.actor.sample(
                            old.actor_normalizer(obs),
                            sampler=sampler,
                            generator=old_rng,
                        )
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    print(
                        "REAL protocol",
                        sampler,
                        "seed",
                        seed,
                        "max_abs_diff",
                        float((actual - expected).abs().max()),
                        flush=True,
                    )
        torch.testing.assert_close(
            normalizer(obs), old.actor_normalizer(obs), atol=0, rtol=0
        )
        self.assertTrue(
            all(torch.equal(before[k], v) for k, v in normalizer.state_dict().items())
        )
        # This checkpoint's physical leg-major order now agrees with the native
        # descriptor. Exercise the public source admission, target resolution,
        # actor admission and fixed-input path under the no-training guards.
        with guards():
            description = describe_policy(ref)
            trial = resolve_cell(make_cell(ref), description, PINS)
            actor = load_actor(ref, trial, "cpu")
        self.assertEqual(
            list(description.action["joint_order"]),
            [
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
            ],
        )
        actor.reset(tuple(range(trial.batches[0].num_envs)))
        fixed_input = batch(trial.batches[0].num_envs)
        prediction = actor.act(
            fixed_input,
            ActorContext(
                trial.cell.id, fixed_input.env_ids, trial.batches[0].actor_seed, {}
            ),
        )
        self.assertEqual(tuple(prediction.shape), (trial.batches[0].num_envs, 12))
        self.assertTrue(torch.isfinite(prediction).all())
        print(
            "REAL protocol public admission PASS; fixed_input_shape",
            tuple(fixed_input.groups["actor"].shape),
            "action_shape",
            tuple(prediction.shape),
            "finite",
            bool(torch.isfinite(prediction).all()),
            flush=True,
        )
        actor.close()
