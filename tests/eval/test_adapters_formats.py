"""Generated produced-format witnesses. These are not real checkpoint parity."""

import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from scaldp.eval.adapters import describe_policy, load_actor
from scaldp.eval.adapters.common import source_recipe
from scaldp.eval.adapters.depth import dagger_model
from scaldp.eval.interfaces import FileRef, PolicyRef, ActorContext
from scaldp.training_eval.policy_adapters import sha256
from .test_adapters import ROOT, guards, batch, trial_from_description
from . import test_adapters as fixtures


class GeneratedFormatsTests(unittest.TestCase):
    def test_marked_single_action_matching_public_actor_and_marker_gates(self):
        from scaldp.supervision.action_matching_config import (
            ACTION_MATCHING_MODE,
            ACTION_MATCHING_OBJECTIVE,
            shaping_contract,
            shaping_contract_digest,
            action_contract_digest,
        )

        old, payload = fixtures.BaseConstructorTests().fixture()
        config = payload["resolved_config"]
        provisional = PolicyRef(
            "student",
            "trudi_student",
            "scan",
            FileRef(Path("/unused"), "0" * 64),
            "sde",
            {
                "training_task_id": config["task_id"],
                "training_seed": config["seed"],
                "transitions": 0,
            },
        )
        spec, _, obs, action = source_recipe(provisional)
        # Synthetic source declares the approved action order, rather than copying
        # any real artifact with the known source/action conflict.
        config["guided_distillation"]["teacher"].update(
            joint_order=action["joint_order"],
            action_scale=action["resolved_scale"],
            action_offset=action["resolved_offset"],
        )
        config["diffusion"]["action_bounds"]["joints"] = action["joint_order"]
        payload["action_bounds"]["joints"] = action["joint_order"]
        scaling = {
            "coordinate": "post_tanh_pre_action_scale",
            "dimension": 12,
            "scale": action["resolved_scale"],
            "offset": action["resolved_offset"],
            "joint_order": action["joint_order"],
        }
        scaling["sha256"] = action_contract_digest(scaling)
        shape = shaping_contract(
            config,
            action_contract=scaling,
            families=["stairs"],
            teacher_hashes={"stairs": "a" * 64},
        )
        payload.update(
            training_mode=ACTION_MATCHING_MODE, objective=ACTION_MATCHING_OBJECTIVE
        )
        payload["metadata"] = {
            "training_mode": ACTION_MATCHING_MODE,
            "objective": ACTION_MATCHING_OBJECTIVE,
            "shaping_contract": shape,
            "shaping_contract_sha256": shaping_contract_digest(shape),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "student.pt"
            torch.save(payload, path)
            source = root / "source.json"
            source.write_text(json.dumps({"generated": True}))
            ref = replace(
                provisional,
                checkpoint=FileRef(path, sha256(path)),
                provenance={
                    **provisional.provenance,
                    "source": FileRef(source, sha256(source)),
                },
            )
            with guards():
                desc = describe_policy(ref)
                actor = load_actor(ref, trial_from_description(ref, desc), "cpu")
            self.assertEqual(desc.required_capabilities, ())
            groups = batch()
            actual = actor.act(groups, ActorContext("student", (0, 1), 0, {}))
            with torch.inference_mode():
                expected = old.actor.sample(
                    old.actor_normalizer(groups.groups["actor"]),
                    sampler="sde",
                    generator=torch.Generator().manual_seed(0),
                )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            actor.close()
            for key in ("training_mode", "objective"):
                bad = copy.deepcopy(payload)
                bad[key] = "unknown"
                with patch("scaldp.eval.adapters.read_payload", return_value=bad):
                    with self.assertRaises(ValueError):
                        describe_policy(ref)
            bad = copy.deepcopy(payload)
            bad["metadata"]["objective"] = "unknown"
            with patch("scaldp.eval.adapters.read_payload", return_value=bad):
                with self.assertRaises(ValueError):
                    describe_policy(ref)

    def test_generated_dagger_actor_only_model_parity_and_schema_normalizer_refusals(
        self,
    ):
        from scaldp.trainers.depth_dagger import (
            DepthDaggerRunner,
        )
        from scaldp.training_eval.depth_adapters import _groups
        from scaldp.config import load_config_mapping, validate_config
        from scaldp.supervision.guided_kd import resolve_guided_config
        from scaldp.supervision.manifests import CANONICAL_FAMILIES
        from tests.trudi.test_go2_depth_dagger import _fixture

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture(root)
            config = load_config_mapping(
                ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml"
            )
            # This actor-only checkpoint uses the fixture's routed scan teachers.
            # Admit that contract without migrating the historical smoke recipe.
            config["terrain"]["families"] = list(CANONICAL_FAMILIES)
            config["contract"].update(
                teacher_kind="scan_actor", teacher_observation_dim=234
            )
            validate_config(config)
            config["guided_distillation"]["teacher"]["manifest"] = "configs/fake.json"
            resolve_guided_config(config, None, root)
            teacher = config["guided_distillation"]["teacher"]
            provenance = {
                "manifest": teacher["manifest"],
                "manifest_sha256": sha256(root / teacher["manifest"]),
                "experts": [
                    {"family": f, **teacher["experts"][f]} for f in CANONICAL_FAMILIES
                ],
            }
            groups = batch(depth=True).groups
            old = DepthDaggerRunner._make_student(_groups(groups), "cpu").eval()
            old.obs_normalizer._mean.fill_(0.1)
            old.obs_normalizer._std.fill_(0.7)
            old.obs_normalizer._var.fill_(0.49)
            payload = {
                "format_version": 1,
                "algorithm": "routed_depth_dagger",
                "student": old.state_dict(),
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
            with (
                guards(),
                patch(
                    "scaldp.trainers.depth_dagger.DepthDaggerRunner.__init__",
                    side_effect=AssertionError("no runner"),
                ),
                patch(
                    "rsl_rl.storage.RolloutStorage.__init__",
                    side_effect=AssertionError("no rsl storage"),
                ),
            ):
                model, _, _ = dagger_model(payload, "cpu")
            with torch.inference_mode():
                actual = model(_groups(groups))
                expected = old(_groups(groups))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            bad = copy.deepcopy(payload)
            bad["schemas"]["observation"]["camera"]["latency_steps"] = 6
            with self.assertRaises(ValueError):
                dagger_model(bad, "cpu")
            bad = copy.deepcopy(payload)
            bad["student"]["obs_normalizer._mean"] = torch.zeros(1, 46)
            with self.assertRaises(ValueError):
                dagger_model(bad, "cpu")

    def test_current_routed_kd_actor_has_no_deployment_teacher_or_privileged_context(
        self,
    ):
        from scaldp.tasks import get_task_spec
        from scaldp.eval.adapters.flat import construct

        old, payload = fixtures.BaseConstructorTests().fixture()
        config = payload["resolved_config"]
        provisional = PolicyRef(
            "kd",
            "ctrudi",
            "scan",
            FileRef(Path("/unused"), "0" * 64),
            "sde",
            {
                "training_task_id": config["task_id"],
                "training_seed": config["seed"],
                "transitions": 0,
            },
        )
        spec, _, _, action = source_recipe(provisional)
        config["guided_distillation"]["lambda"] = 0.02
        config["guided_distillation"]["teacher"].update(
            joint_order=action["joint_order"],
            action_scale=action["resolved_scale"],
            action_offset=action["resolved_offset"],
        )
        config["diffusion"]["action_bounds"]["joints"] = action["joint_order"]
        payload["action_bounds"]["joints"] = action["joint_order"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "kd.pt"
            torch.save(payload, path)
            source = root / "source.json"
            source.write_text(json.dumps({"generated": True}))
            ref = replace(
                provisional,
                checkpoint=FileRef(path, sha256(path)),
                provenance={
                    **provisional.provenance,
                    "source": FileRef(source, sha256(source)),
                },
            )
            with (
                guards(),
                patch(
                    "scaldp.supervision.ppo.load_teacher_manifest",
                    side_effect=AssertionError("no teacher"),
                ),
                patch(
                    "scaldp.supervision.guided_kd.GuidedKdLoss.__init__",
                    side_effect=AssertionError("no training KD"),
                ),
            ):
                desc = describe_policy(ref)
                actor = load_actor(ref, trial_from_description(ref, desc), "cpu")
            self.assertEqual(desc.required_capabilities, ())
            self.assertEqual(desc.architecture["guided_kd"], 0.02)
            actual = actor.act(batch(), ActorContext("kd", (0, 1), 0, {}))
            with torch.inference_mode():
                expected = old.actor.sample(
                    old.actor_normalizer(batch().groups["actor"]),
                    sampler="sde",
                    generator=torch.Generator().manual_seed(0),
                )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            actor.close()
