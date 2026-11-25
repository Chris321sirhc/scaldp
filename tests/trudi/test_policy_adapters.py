"""W4 item E2 tests: the downstream-policy loader registry (trudi/policy_adapters.py).

All checkpoints are synthetic payloads written to tmp_path; nothing here touches a
real artifact, the network, or a simulator. The draft contract is an in-memory dict
on purpose -- the spec hold forbids an unratified contract in configs/.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except (
    ImportError
) as error:  # Host is intentionally torch-free; run this suite in the sim image.
    raise unittest.SkipTest("PyTorch tests run in unitree-rl-mjlab:latest") from error

from scaldp.training_eval.policy_adapters import (
    LOADERS,
    LoadedPolicy,
    load_policy,
    refuse_unrouted_act,
)

ROOT = Path(__file__).resolve().parents[2]

# protocol.contract exactly as drafted in W4-measurement S4.2 (UNRATIFIED, in-memory
# only): the gate's three keys are actor_obs / action / control_hz.
DRAFT_CONTRACT = {
    "protocol": {
        "contract": {
            "actor_obs": 285,
            "critic_obs": 300,
            "action": 29,
            "control_hz": 50,
        }
    },
}

REGISTERED_LOADERS = (
    "ppo_rsl_rl",
    "ctrudi",
    "trudi_gaussian",
    "trudi_student",
    "moe_teacher",
    "dppo",
    "lerobot_bc",
    "go2_depth_ppo",
    "go2_depth_dagger",
)


def _bare_ppo_checkpoint(directory: Path, hidden: int = 8) -> Path:
    """Smallest state dict load_ppo_teacher accepts: bare actor_state_dict, mlp keys."""
    first = torch.nn.Linear(285, hidden)
    second = torch.nn.Linear(hidden, 29)
    state = {
        "mlp.0.weight": first.weight,
        "mlp.0.bias": first.bias,
        "mlp.2.weight": second.weight,
        "mlp.2.bias": second.bias,
    }
    path = directory / "teacher_bare.pt"
    torch.save({"actor_state_dict": state}, path)
    return path


def _supervisor_ppo_checkpoint(directory: Path, hidden: int = 8) -> Path:
    """The karam artifacts.json layout: model_state_dict with actor.network. keys.

    Mirrors configs/karam_specialists/artifacts.json's `loading` block: state_dict_key
    model_state_dict, actor_prefix actor.network., normalizer actor_obs_normalizer.
    """
    state = {
        "actor.network.0.weight": torch.randn(hidden, 285),
        "actor.network.0.bias": torch.zeros(hidden),
        "actor.network.2.weight": torch.randn(29, hidden),
        "actor.network.2.bias": torch.zeros(29),
        "actor_obs_normalizer._mean": torch.zeros(1, 285),
        "actor_obs_normalizer._var": torch.ones(1, 285),
        "actor_obs_normalizer._std": torch.ones(1, 285),
        "actor_obs_normalizer.count": torch.zeros(()),
    }
    path = directory / "teacher_supervisor.pt"
    torch.save({"model_state_dict": state}, path)
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RegistryTests(unittest.TestCase):
    def test_registry_covers_the_contract_depth_and_gaussian_loader_names(self) -> None:
        # Pin the state contract, the Go2 depth additions and the H-E70 Gaussian
        # arm; retain the exact-set gate: the registry is the code half of the
        # non-foreclosure acceptance test.
        self.assertEqual(set(LOADERS), set(REGISTERED_LOADERS))

    def test_unknown_loader_fails_closed_listing_every_registered_name(self) -> None:
        with self.assertRaises(ValueError) as raised:
            load_policy("phantom_arm", {"loader": "does_not_exist"}, device="cpu")
        for name in REGISTERED_LOADERS:
            self.assertIn(name, str(raised.exception))

    def test_missing_loader_key_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not name a loader"):
            load_policy("phantom_arm", {"checkpoint": "/nowhere.pt"}, device="cpu")


class ContractGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.checkpoint = _bare_ppo_checkpoint(Path(self._temporary.name))
        self.spec = {"loader": "ppo_rsl_rl", "checkpoint": str(self.checkpoint)}

    def _contract(self, **overrides: int) -> dict:
        declared = dict(DRAFT_CONTRACT["protocol"]["contract"])
        declared.update(overrides)
        return {"protocol": {"contract": declared}}

    def test_gate_passes_on_the_draft_contract(self) -> None:
        policy = load_policy(
            "ppo_rsl_rl", self.spec, device="cpu", contract=DRAFT_CONTRACT
        )
        self.assertIsInstance(policy, LoadedPolicy)
        self.assertEqual(
            (policy.actor_obs_dim, policy.action_dim, policy.control_hz), (285, 29, 50)
        )

    def test_gate_refuses_action_width_mismatch(self) -> None:
        # A right-width wrong-mean action still passes (that is the declared task's
        # job); a wrong WIDTH can never be fed to this env and must refuse.
        with self.assertRaisesRegex(ValueError, "action_dim 29 != contract action 21"):
            load_policy(
                "ppo_rsl_rl",
                self.spec,
                device="cpu",
                contract=self._contract(action=21),
            )

    def test_gate_refuses_actor_obs_mismatch(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "actor_obs_dim 285 != contract actor_obs 284"
        ):
            load_policy(
                "ppo_rsl_rl",
                self.spec,
                device="cpu",
                contract=self._contract(actor_obs=284),
            )

    def test_gate_refuses_control_hz_mismatch(self) -> None:
        spec = {**self.spec, "control_hz": 200}
        with self.assertRaisesRegex(
            ValueError, "control_hz 200 != contract control_hz 50"
        ):
            load_policy("ppo_rsl_rl", spec, device="cpu", contract=DRAFT_CONTRACT)

    def test_contract_without_protocol_block_is_refused(self) -> None:
        # A contract that gates nothing must not silently pass as a gate.
        with self.assertRaisesRegex(ValueError, "no protocol.contract block"):
            load_policy(
                "ppo_rsl_rl", self.spec, device="cpu", contract={"protocol": {}}
            )


class PpoRslRlLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.directory = Path(self._temporary.name)

    def test_bare_state_dict_loads_acts_and_records_hash(self) -> None:
        checkpoint = _bare_ppo_checkpoint(self.directory)
        spec = {
            "loader": "ppo_rsl_rl",
            "checkpoint": str(checkpoint),
            "budget": {"unit": "iterations", "value": 2000},
        }
        policy = load_policy("ppo_rsl_rl", spec, device="cpu", contract=DRAFT_CONTRACT)
        self.assertEqual(policy.arm, "ppo_rsl_rl")
        self.assertEqual(policy.checkpoint_path, str(checkpoint))
        self.assertEqual(policy.checkpoint_sha256, _digest(checkpoint))
        self.assertIsNone(policy.sampler)
        self.assertIsNone(policy.denoising_steps)
        self.assertEqual(policy.budget, {"unit": "iterations", "value": 2000})
        # Default rate is the 50 Hz contract value, and metadata says it was defaulted.
        self.assertEqual(policy.control_hz, 50)
        self.assertIn("default", policy.metadata["control_hz_source"])
        observation = torch.randn(4, 285)
        action = policy.act(observation)
        self.assertEqual(action.shape, (4, 29))
        self.assertTrue(torch.isfinite(action).all())
        # Deterministic: the frozen MLP mean action has no noise source.
        self.assertTrue(torch.equal(action, policy.act(observation)))

    def test_control_hz_from_spec_beats_the_default(self) -> None:
        checkpoint = _bare_ppo_checkpoint(self.directory)
        spec = {
            "loader": "ppo_rsl_rl",
            "checkpoint": str(checkpoint),
            "control_frequency_hz": 50,
        }
        policy = load_policy("ppo_safe_rl_runner_supervisor", spec, device="cpu")
        self.assertEqual(policy.control_hz, 50)
        self.assertEqual(
            policy.metadata["control_hz_source"], "spec.control_frequency_hz"
        )

    def test_supervisor_layout_model_state_dict_loads(self) -> None:
        # The karam checkpoints (artifacts.json `loading` block) use model_state_dict
        # with actor.network. keys plus an actor_obs_normalizer -- the draft contract
        # gives the supervisor arm this same loader.
        checkpoint = _supervisor_ppo_checkpoint(self.directory)
        spec = {
            "loader": "ppo_rsl_rl",
            "checkpoint": {"path": str(checkpoint), "sha256": _digest(checkpoint)},
            "task_id_as_trained": "Unitree-G1-Stairs",
        }
        policy = load_policy(
            "ppo_safe_rl_runner_supervisor", spec, device="cpu", contract=DRAFT_CONTRACT
        )
        self.assertEqual((policy.actor_obs_dim, policy.action_dim), (285, 29))
        self.assertEqual(policy.metadata["task_id_as_trained"], "Unitree-G1-Stairs")
        action = policy.act(torch.zeros(2, 285))
        self.assertEqual(action.shape, (2, 29))
        self.assertTrue(torch.isfinite(action).all())

    def test_wrong_hash_manifest_entry_is_refused(self) -> None:
        # The artifacts.json specialist-entry shape with a hash that does not match
        # the bytes on disk: refuse rather than load (trudi/manifests.py precedent).
        checkpoint = _bare_ppo_checkpoint(self.directory)
        spec = {
            "loader": "ppo_rsl_rl",
            "checkpoint": {"path": str(checkpoint), "sha256": "0" * 64},
        }
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_policy("ppo_rsl_rl", spec, device="cpu")

    def test_missing_checkpoint_file_is_refused(self) -> None:
        spec = {"loader": "ppo_rsl_rl", "checkpoint": str(self.directory / "absent.pt")}
        with self.assertRaises(FileNotFoundError):
            load_policy("ppo_rsl_rl", spec, device="cpu")

    def test_unrecognizable_checkpoint_field_is_refused(self) -> None:
        # The draft contract's policies: entries carry `checkpoint: final` -- a
        # checkpoint POLICY, not a path. Treated as a path it names no file, and the
        # loader refuses rather than guessing one; a checkpoint mapping without a
        # path is refused as a shape error up front.
        spec = {"loader": "ppo_rsl_rl", "checkpoint": "final"}
        with self.assertRaisesRegex(FileNotFoundError, "no checkpoint at final"):
            load_policy("ppo_rsl_rl", spec, device="cpu")
        spec = {"loader": "ppo_rsl_rl", "checkpoint": {"sha256": "0" * 64}}
        with self.assertRaisesRegex(ValueError, "must be a path string"):
            load_policy("ppo_rsl_rl", spec, device="cpu")


class AntFlatContractTests(unittest.TestCase):
    """The teacher gate parameterizes; the G1 default stays exactly as it was."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.directory = Path(self._temporary.name)

    @staticmethod
    def _ant_ppo_checkpoint(directory: Path, hidden: int = 8) -> Path:
        """The Ant-Flat actor: 48 observation inputs, 8 torque outputs."""
        first = torch.nn.Linear(48, hidden)
        second = torch.nn.Linear(hidden, 8)
        state = {
            "mlp.0.weight": first.weight,
            "mlp.0.bias": first.bias,
            "mlp.2.weight": second.weight,
            "mlp.2.bias": second.bias,
        }
        path = directory / "teacher_ant.pt"
        torch.save({"actor_state_dict": state}, path)
        return path

    def test_load_ppo_teacher_accepts_an_ant_checkpoint_under_the_explicit_contract(
        self,
    ) -> None:
        from scaldp.supervision.ppo import load_ppo_teacher

        teacher = load_ppo_teacher(
            self._ant_ppo_checkpoint(self.directory), expected_contract=(48, 8)
        )
        self.assertEqual((teacher.observation_dim, teacher.action_dim), (48, 8))
        action = teacher(torch.zeros(3, 48))
        self.assertEqual(action.shape, (3, 8))

    def test_load_ppo_teacher_still_defaults_to_g1(self) -> None:
        from scaldp.supervision.ppo import load_ppo_teacher

        teacher = load_ppo_teacher(_bare_ppo_checkpoint(self.directory))
        self.assertEqual((teacher.observation_dim, teacher.action_dim), (285, 29))

    def test_load_ppo_teacher_refusal_names_both_dims(self) -> None:
        from scaldp.supervision.ppo import load_ppo_teacher

        with self.assertRaisesRegex(ValueError, "48->8, expected 285->29"):
            load_ppo_teacher(self._ant_ppo_checkpoint(self.directory))

    def test_load_ppo_teacher_refusal_names_the_declared_contract(self) -> None:
        from scaldp.supervision.ppo import load_ppo_teacher

        with self.assertRaisesRegex(ValueError, "285->29, expected 48->8"):
            load_ppo_teacher(
                _bare_ppo_checkpoint(self.directory), expected_contract=(48, 8)
            )

    def test_loader_passes_the_spec_declared_contract_through(self) -> None:
        checkpoint = self._ant_ppo_checkpoint(self.directory)
        spec = {
            "loader": "ppo_rsl_rl",
            "checkpoint": str(checkpoint),
            "expected_contract": [48, 8],
        }
        policy = load_policy("ant_flat_base", spec, device="cpu")
        self.assertEqual((policy.actor_obs_dim, policy.action_dim), (48, 8))
        action = policy.act(torch.zeros(2, 48))
        self.assertEqual(action.shape, (2, 8))

    def test_loader_without_a_declared_contract_keeps_the_g1_gate(self) -> None:
        # An Ant checkpoint through a spec that names no contract: the teacher's
        # own 285->29 default refuses, exactly as it did before the parameter.
        spec = {
            "loader": "ppo_rsl_rl",
            "checkpoint": str(self._ant_ppo_checkpoint(self.directory)),
        }
        with self.assertRaisesRegex(ValueError, "expected 285->29"):
            load_policy("ant_flat_base", spec, device="cpu")

    def test_loader_refuses_a_malformed_contract_declaration(self) -> None:
        checkpoint = self._ant_ppo_checkpoint(self.directory)
        for declared in ([48], [48, 8, 0], "48->8"):
            with self.subTest(declared=declared):
                spec = {
                    "loader": "ppo_rsl_rl",
                    "checkpoint": str(checkpoint),
                    "expected_contract": declared,
                }
                with self.assertRaisesRegex(ValueError, "expected_contract"):
                    load_policy("ant_flat_base", spec, device="cpu")


class CTrudiLoaderTests(unittest.TestCase):
    def test_synthetic_checkpoint_loads_acts_and_gates(self) -> None:
        from scaldp.trainers.base.reverse import (
            ReverseBaseTrainer as CTrudiTrainer,
        )
        from scaldp.checkpoints.io import (
            save_checkpoint,
        )
        from scaldp.config import load_config

        # A tiny synthetic C-TruDi checkpoint: the same recipe tests/test_trudi.py's
        # tiny_config() uses, saved through the real checkpoint round-trip.
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(rollout_steps=2, epochs=2, minibatches=2)
        config["network"].update(
            actor_width=32,
            actor_layers=1,
            critic_width=32,
            critic_atoms=11,
            critic_support=[-10.0, 10.0],
            auxiliary_feature_dim=16,
        )
        config["diffusion"].update(steps=2, initial_std=1.0)
        trainer = CTrudiTrainer(config, 1, "cpu")
        payload = trainer.checkpoint_payload({"task_id": config["task_id"]})
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "ctrudi.pt"
            save_checkpoint(checkpoint, payload)
            first = load_policy(
                "ctrudi",
                {"loader": "ctrudi", "checkpoint": str(checkpoint)},
                device="cpu",
                contract=DRAFT_CONTRACT,
            )
            second = load_policy(
                "ctrudi",
                {"loader": "ctrudi", "checkpoint": str(checkpoint)},
                device="cpu",
            )
            digest = _digest(checkpoint)
        self.assertEqual(
            (first.actor_obs_dim, first.action_dim, first.control_hz), (285, 29, 50)
        )
        self.assertEqual(first.checkpoint_sha256, digest)
        self.assertEqual(second.checkpoint_sha256, digest)
        # Sampler/steps come from the checkpoint's own resolved config (ode, 2 steps).
        self.assertEqual(first.sampler, "ode")
        self.assertEqual(first.denoising_steps, 2)
        self.assertEqual(first.metadata["training_task_id"], "Unitree-G1-Stairs")
        self.assertEqual(first.metadata["requested_task_id"], None)
        self.assertEqual(first.metadata["profile"], "canonical_reverse_base")
        self.assertEqual(first.metadata["checkpoint_format"], 3)
        self.assertEqual(first.metadata["checkpoint_sha256"], digest)
        self.assertEqual(first.metadata["sampler"], "ode")
        self.assertFalse(first.metadata["evaluation_only"])
        # W-0f 5.5: the loader records the bound the checkpoint trains under, and an
        # unscaled checkpoint defaults to 1.0.
        self.assertEqual(first.metadata["action_bounds"], 1.0)
        observation = torch.randn(3, 285)
        action = first.act(observation)
        self.assertEqual(action.shape, (3, 29))
        self.assertTrue(torch.isfinite(action).all())
        # Deterministic under the declared sampler + the deployment-seed generator:
        # two independently loaded policies produce the identical first action.
        self.assertTrue(torch.equal(action, second.act(observation)))

    def _scaled_checkpoint(self, directory: Path) -> Path:
        """A synthetic W-0f s=3.5 checkpoint: the same tiny recipe, one extra key."""
        from scaldp.trainers.base.reverse import (
            ReverseBaseTrainer as CTrudiTrainer,
        )
        from scaldp.checkpoints.io import (
            save_checkpoint,
        )
        from scaldp.config import load_config

        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(rollout_steps=2, epochs=2, minibatches=2)
        config["network"].update(
            actor_width=32,
            actor_layers=1,
            critic_width=32,
            critic_atoms=11,
            critic_support=[-10.0, 10.0],
            auxiliary_feature_dim=16,
        )
        config["diffusion"].update(steps=2, initial_std=1.0, action_bounds=3.5)
        trainer = CTrudiTrainer(config, 1, "cpu")
        path = directory / "ctrudi_s35.pt"
        save_checkpoint(
            path, trainer.checkpoint_payload({"task_id": config["task_id"]})
        )
        return path

    def test_scaled_checkpoint_refuses_a_silent_spec_and_loads_an_explicit_one(
        self,
    ) -> None:
        # W-0f 5.5: a benchmark cell that says nothing about bounds refuses a scaled
        # policy, so a scaled result can never be silently tabulated on the canonical
        # axis; a spec that declares the bound loads it and records it in metadata.
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = self._scaled_checkpoint(Path(directory))
            with self.assertRaisesRegex(ValueError, "arm spec declares"):
                load_policy(
                    "ctrudi",
                    {"loader": "ctrudi", "checkpoint": str(checkpoint)},
                    device="cpu",
                )
            policy = load_policy(
                "ctrudi",
                {
                    "loader": "ctrudi",
                    "checkpoint": str(checkpoint),
                    "action_bounds": 3.5,
                },
                device="cpu",
                contract=DRAFT_CONTRACT,
            )
        self.assertEqual(policy.metadata["action_bounds"], 3.5)
        action = policy.act(torch.zeros(2, 285))
        self.assertEqual(action.shape, (2, 29))
        self.assertTrue(torch.isfinite(action).all())
        self.assertLessEqual(float(action.abs().max()), 3.5)


class StubLoaderTests(unittest.TestCase):
    def test_every_stub_is_registered_and_refuses_at_load(self) -> None:
        # Registered names refuse at LOAD time, not at lookup. DPPO and LeRobot
        # retain their established blocker identifiers; the two TruDi messages
        # describe their settled compatibility/future semantics below.
        blockers = {
            "dppo": "I8",
            "lerobot_bc": "I9",
        }
        for arm, item in blockers.items():
            with self.subTest(arm=arm):
                with self.assertRaisesRegex(NotImplementedError, item):
                    load_policy(
                        arm, {"loader": arm}, device="cpu", contract=DRAFT_CONTRACT
                    )

    def test_student_stub_names_the_settled_future_semantics(self) -> None:
        with self.assertRaises(NotImplementedError) as raised:
            load_policy("trudi_student", {"loader": "trudi_student"}, device="cpu")
        message = str(raised.exception)
        self.assertIn("future single-policy action-matching student", message)
        self.assertIn("no artifact exists yet", message)
        self.assertIn("loader/evaluator is not implemented", message)
        self.assertIn("no per-teacher heads/KD", message)
        self.assertIn("terrain labels at deployment", message)

    def test_moe_stub_names_the_legacy_oracle_teacher_semantics(self) -> None:
        with self.assertRaises(NotImplementedError) as raised:
            load_policy("moe_teacher", {"loader": "moe_teacher"}, device="cpu")
        message = str(raised.exception)
        self.assertIn("legacy compatibility label", message)
        self.assertIn("oracle-routed PPO teacher comparison arm", message)
        self.assertIn("not a learned MoE", message)
        self.assertIn(
            "teacher-side context may be needed during both training and evaluation",
            message,
        )

    def test_lerobot_stub_names_the_open_observation_contract(self) -> None:
        with self.assertRaises(NotImplementedError) as raised:
            load_policy("lerobot_bc", {"loader": "lerobot_bc"}, device="cpu")
        self.assertIn("D7", str(raised.exception))


class RoutingContextTests(unittest.TestCase):
    """D28: the act-time routing context, and the proof it foreclosed nothing.

    Under T21 (oracle routing) a routed arm must know each environment's terrain family
    when it acts. The answer is a declared ``act_with_context`` rather than a widened
    ``act``; these tests pin both halves -- that a routed arm routes, and that every
    arm which does not route is byte-for-byte the caller it was before.
    """

    FAMILIES = ("stairs", "slopes", "random_rough", "waves")

    @staticmethod
    def _routing_act(action_dim: int = 29):
        """A stand-in routed policy: every action row is its own env's head index.

        Enough to prove the labels arrived, per environment and in order, without
        standing up a real multi-head model.
        """

        def act_with_context(
            observation: "torch.Tensor", terrain_labels: "torch.Tensor"
        ):
            if terrain_labels.shape != (observation.shape[0],):
                raise ValueError(
                    "terrain_labels must contain one label per environment"
                )
            return terrain_labels.reshape(-1, 1).to(torch.float32).repeat(1, action_dim)

        return act_with_context

    def _routed_policy(self, *, families=None, **overrides) -> LoadedPolicy:
        families = self.FAMILIES if families is None else families
        fields = {
            "act": refuse_unrouted_act("trudi_student"),
            "actor_obs_dim": 285,
            "action_dim": 29,
            "control_hz": 50,
            "arm": "trudi_student",
            "checkpoint_path": "/synthetic/student.pt",
            "checkpoint_sha256": "0" * 64,
            "sampler": "sde",
            "denoising_steps": 8,
            "budget": {},
            "metadata": {},
            "act_with_context": self._routing_act(),
            "routed_families": families,
        }
        fields.update(overrides)
        return LoadedPolicy(**fields)

    def test_existing_arms_declare_no_routing_and_their_act_is_unchanged(self) -> None:
        # The non-foreclosure test: an arm that does not route is exactly what it was,
        # and its act still takes one argument and only one.
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _bare_ppo_checkpoint(Path(directory))
            spec = {"loader": "ppo_rsl_rl", "checkpoint": str(checkpoint)}
            policy = load_policy(
                "ppo_rsl_rl", spec, device="cpu", contract=DRAFT_CONTRACT
            )
        self.assertIsNone(policy.act_with_context)
        self.assertIsNone(policy.routed_families)
        self.assertFalse(policy.routes_by_terrain_family)
        observation = torch.randn(4, 285)
        self.assertEqual(policy.act(observation).shape, (4, 29))
        # Handing labels to an unrouted arm must fail, not be silently ignored: a
        # dropped label is the mis-route this whole design exists to prevent.
        with self.assertRaises(TypeError):
            policy.act(observation, torch.zeros(4, dtype=torch.long))
        # And label_of has no meaning on an arm with no heads to index.
        with self.assertRaisesRegex(ValueError, "does not route"):
            policy.label_of("stairs")

    def test_a_routed_arm_declares_both_and_routes_per_environment(self) -> None:
        policy = self._routed_policy()
        self.assertTrue(policy.routes_by_terrain_family)
        self.assertEqual(policy.routed_families, self.FAMILIES)
        labels = torch.tensor([3, 0, 2, 1])
        action = policy.act_with_context(torch.randn(4, 285), labels)
        self.assertEqual(action.shape, (4, 29))
        self.assertTrue(torch.equal(action[:, 0].long(), labels))

    def test_a_routed_arms_bare_act_refuses_instead_of_routing_to_family_zero(
        self,
    ) -> None:
        # The alternative -- act() quietly routing every env to head 0 -- returns a
        # plausible number for a caller that ignored the declaration.
        policy = self._routed_policy()
        with self.assertRaises(RuntimeError) as raised:
            policy.act(torch.randn(2, 285))
        message = str(raised.exception)
        self.assertIn("trudi_student", message)
        self.assertIn("act_with_context", message)

    def test_label_of_translates_the_callers_family_order_into_the_arms(self) -> None:
        policy = self._routed_policy(families=("waves", "stairs"))
        self.assertEqual(policy.label_of("waves"), 0)
        self.assertEqual(policy.label_of("stairs"), 1)
        with self.assertRaisesRegex(ValueError, "no head for family 'slopes'"):
            policy.label_of("slopes")

    def test_declaring_one_half_of_the_context_fails_closed(self) -> None:
        # A routing entry point with no declared label order routes on integers whose
        # meaning nothing records; a declared order with no entry point is a claim the
        # arm cannot honour. Both refuse.
        with self.assertRaisesRegex(ValueError, "both set or both None"):
            self._routed_policy(routed_families=None)
        with self.assertRaisesRegex(ValueError, "both set or both None"):
            self._routed_policy(act_with_context=None)

    def test_routed_families_must_be_a_unique_non_empty_name_sequence(self) -> None:
        for families, pattern in (
            ((), "at least one family"),
            (("stairs", "stairs"), "duplicate"),
            (("stairs", ""), "non-empty strings"),
            (("stairs", 2), "non-empty strings"),
            ("stairs", "sequence of family names"),
        ):
            with self.subTest(families=families):
                with self.assertRaisesRegex(ValueError, pattern):
                    self._routed_policy(families=families)

    def test_a_list_of_families_is_normalized_to_a_tuple(self) -> None:
        # Loaders resolve families through ordered_families (a tuple) but a spec-driven
        # one may hand over a list; the declaration must not depend on which.
        policy = self._routed_policy(families=["stairs", "waves"])
        self.assertEqual(policy.routed_families, ("stairs", "waves"))

    def test_oracle_labels_drive_a_routed_arm_through_the_declared_order(self) -> None:
        """The crux: the evaluator's family order is not the arm's, and must not have to be.

        The oracle labels by its terrain grid, over the locked four; an arm labels by the
        heads it actually has. A student that serves two families gives ``waves`` head 1
        where the oracle calls it label 3, so an untranslated label routes ``waves`` into
        the ``slopes`` head and still returns an action of the right shape. That is the
        silent mis-route ``routed_families`` and ``label_of`` exist to make impossible.
        """
        from scaldp.supervision.manifests import CANONICAL_FAMILIES
        from scaldp.supervision.oracle import OracleTerrainLabels
        from scaldp.policies.multihead import (
            MultiTeacherStudent,
        )
        from scaldp.envs.terrain import build_column_map

        grid = {"num_rows": 5, "num_cols": 10, "size_x": 8.0, "size_y": 8.0}
        # Half the columns stairs, half waves -- the shape restrict_to_teacher_subterrains
        # produces when only some families have a teacher (trudi/oracle_env.py).
        sub_terrains = {
            "pyramid_stairs": SimpleNamespace(proportion=0.2),
            "wave_terrain": SimpleNamespace(proportion=0.2),
        }
        oracle = OracleTerrainLabels(
            build_column_map(sub_terrains, grid["num_cols"]),
            families=CANONICAL_FAMILIES,
            **grid,
        )
        student = MultiTeacherStudent(
            observation_dim=8, action_dim=3, encoded_dim=8, families=("stairs", "waves")
        )
        self.assertEqual(oracle.families_served(), student.families)
        self.assertNotEqual(oracle.families, student.families)
        policy = self._routed_policy(
            families=student.families,
            actor_obs_dim=8,
            action_dim=3,
            act_with_context=lambda observation, labels: student.sample(
                observation, labels
            ),
        )

        # The one line every caller of a routed arm writes: the oracle's label order
        # gathered into the arm's. -1 for a family this arm has no head for, so an
        # unserved column is caught here rather than inside the arm.
        into_arm = torch.full((len(oracle.families),), -1, dtype=torch.long)
        for family in oracle.families_served():
            into_arm[oracle.label_of(family)] = policy.label_of(family)

        positions = torch.tensor([(0.0, -36.0), (0.0, 36.0), (0.0, -4.0), (0.0, 4.0)])
        batch = oracle.labels(positions)
        arm_labels = into_arm[batch.labels]
        self.assertTrue(bool(batch.valid.all()))
        self.assertTrue(bool((arm_labels >= 0).all()))
        # waves is oracle label 3 and arm label 1: the translation is doing work here.
        self.assertEqual(batch.labels.tolist(), [0, 3, 0, 3])
        self.assertEqual(arm_labels.tolist(), [0, 1, 0, 1])
        for oracle_label, arm_label in zip(batch.labels.tolist(), arm_labels.tolist()):
            self.assertEqual(
                oracle.families[oracle_label], policy.routed_families[arm_label]
            )

        action = policy.act_with_context(torch.randn(4, 8), arm_labels)
        self.assertEqual(action.shape, (4, 3))
        self.assertTrue(torch.isfinite(action).all())
        # The untranslated labels would index a head this student does not have --
        # MultiTeacherStudent._check_labels refuses rather than returning torch.empty.
        with self.assertRaisesRegex(ValueError, "terrain label outside"):
            policy.act_with_context(torch.randn(4, 8), batch.labels)


class ImportIsolationTests(unittest.TestCase):
    def test_module_stays_importable_without_yaml_or_trudi_config(self) -> None:
        # The manifests.py rule: host-side tooling imports this module without the
        # sim container's dependencies, so it must never pull trudi.config (yaml).
        code = (
            "import sys; import scaldp.training_eval.policy_adapters; "
            "assert 'scaldp.config' not in sys.modules, 'policy_adapters pulled scaldp.config'; "
            "assert 'yaml' not in sys.modules, 'policy_adapters pulled yaml'"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
