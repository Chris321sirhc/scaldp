"""Capture existing contracts for RS P0, independently of the new family resolver.

Goldens were captured at parent 25fd239 / environment 63905a6. Regeneration is
an explicit review decision; tests never rewrite them. No training-result claim.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from scaldp.trainers.base.registry import (
    get_base_profile,
)
from scaldp.checkpoints.contracts import (
    validate_base_checkpoint_payload,
)
from scaldp.training_eval.legacy_identity import (
    condition_fingerprint,
    condition_identity,
)
from scaldp.runs.naming import run_name, wandb_fields
from scaldp.tasks import ROBOT_SPECS, TASK_SPECS

ROOT = Path(__file__).resolve().parents[2]


def json_value(value):
    return json.loads(json.dumps(value, sort_keys=True))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def contracts():
    profiles = (
        "canonical_reverse_base",
        "forward_trajectory_kl_base",
        "gaussian_reverse_base",
    )
    payloads = {"legacy_v1": {}, "legacy_v2": {"format_version": 2}}
    for version, profile in ((3, profiles[0]), (4, profiles[1]), (5, profiles[2])):
        payloads[profile] = {
            "format_version": version,
            "profile": profile,
            "resolved_config": {"algorithm_profile": profile},
        }
    naming = {}
    for task, algo, profile in (
        ("Unitree-G1-Stairs", "trudi-base", ""),
        ("Unitree-G1-Stairs-Clean", "ppo", ""),
        ("Unitree-G1-Stairs-Noisy2", "ppo", ""),
        ("Unitree-G1-Stairs-TeacherBox", "trudi-base", ""),
        ("Unitree-Go2-Stairs-G1Cmd", "ppo", ""),
        ("Unitree-Go2-Stairs-G1Cmd-Depth", "trudi-base", "go2-depth"),
        ("Ant-Flat", "trudi-action-matching", ""),
    ):
        common = dict(
            algo=algo, mode=None, terrain=None, seed=0, purpose="smoke", kind="", env=""
        )
        naming[task] = {
            "name": run_name(task, uid="jobRS-0", tag="", **common),
            "wandb": wandb_fields(
                task,
                profile=profile,
                campaign="rs-baseline",
                site="local",
                group=None,
                extra_tags=[],
                **common,
            ),
        }
    identities = {}
    for condition, grid in (("play_headline", [5, 5]), ("training_bridge", [10, 20])):
        block = condition_identity(
            {
                "task_id": "Unitree-G1-Stairs",
                "condition": condition,
                "sampler": "ode",
                "episodes": 2,
                "episode_rule": "one_episode_per_env",
                "max_episode_steps": 1000,
                "difficulty_range": [0.0, 1.0],
                "grid_shape": grid,
                "observation_mode": "bare_unoise",
                "lateral_command": [0.0, 0.0],
                "command_seed": 0,
                "terrain_seed": 0,
                "terrain_curriculum": False,
                "terrain_levels_curriculum": False,
                "terrain_sha256": "0" * 64,
                "control_frequency_hz": 50,
            }
        )
        identities[condition] = {
            "block": block,
            "fingerprint": condition_fingerprint(block),
        }
    return json_value(
        {
            "tasks": {k: dataclasses.asdict(v) for k, v in sorted(TASK_SPECS.items())},
            "robots": {
                k: dataclasses.asdict(v) for k, v in sorted(ROBOT_SPECS.items())
            },
            "profiles": {
                name: {
                    "version": get_base_profile(name).format_version,
                    "factory": get_base_profile(name).trainer_factory.__qualname__,
                }
                for name in profiles
            },
            "checkpoint_dispatch": {
                key: dataclasses.asdict(validate_base_checkpoint_payload(value))
                | {"trainer_factory": None, "config_validator": None}
                for key, value in payloads.items()
            },
            "naming": naming,
            "legacy_condition_identity": identities,
        }
    )


def environment_recipes(normalize=None):
    """Full preconstruction recipe hashes, not postconstructor mutable cfgs."""
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
    from scaldp.eval.protocols.native import config_facts, facts

    registered = set(list_tasks())
    records = {}
    for task, spec in sorted(TASK_SPECS.items()):
        if task not in registered:
            if not spec.legacy:
                raise AssertionError(f"non-legacy TaskSpec is not registered: {task}")
            records[task] = {"registered": False, "legacy": True}
            continue
        modes = {}
        for play in (False, True):
            cfg = load_env_cfg(task, play=play)
            if normalize is not None:
                normalize(task, play, cfg)
            complete = config_facts(cfg)
            fields = complete["fields"]
            modes["play" if play else "train"] = {
                "recipe_sha256": digest(complete),
                "observations": fields["observations"],
                "actions": fields["actions"],
                "rewards": fields["rewards"],
                "control_dt": cfg.sim.mujoco.timestep * cfg.decimation,
            }
        records[task] = {
            "registered": True,
            "modes": modes,
            "ppo": facts(load_rl_cfg(task)),
        }
    return json_value(records)


def checkpoint_recipes():
    """Initialized CPU fixtures, not fabricated historical training artifacts.

    Reuse the established tiny fixtures; independently freeze state shapes/bytes
    and both sampler outputs before any implementation moves.
    """
    import torch
    from scaldp.trainers.base import (
        create_base_trainer,
        create_base_trainer_from_checkpoint,
    )
    from tests.trudi.test_trudi_base_registry import (
        BaseRegistryTests,
        tiny_base_config,
        tiny_forward_config,
    )
    from tests.trudi.test_gaussian_arm import TrainerTests
    from tests.trudi.test_go2_depth_guided import depth_config as depth_v1
    from tests.trudi.test_go2_depth_checkpoint import depth_config as depth_v2
    from tests.trudi.test_action_matching import ActionMatchingTrainerTests
    from tests.trudi.test_go2_depth_dagger import DaggerCheckpointSchemaTests
    from scaldp.trainers.action_matching import (
        ActionMatchingTrainer,
    )

    configs = {
        "canonical_v3": tiny_base_config(),
        "forward_v4": tiny_forward_config(),
        "gaussian_v5": TrainerTests().gaussian_config(lambda_=0.0),
        "depth_schema1_v5": depth_v1(0.0),
        "depth_schema2_v5": depth_v2(0.0),
    }
    payloads = {}
    for name, config in configs.items():
        torch.manual_seed(41)
        payloads[name] = create_base_trainer(config, 1, "cpu").checkpoint_payload()
    for version in (1, 2):
        payloads[f"legacy_v{version}"] = BaseRegistryTests()._legacy_payload(version)
    torch.manual_seed(41)
    payloads["action_matching_v3"] = ActionMatchingTrainer(
        ActionMatchingTrainerTests()._config(), 1, "cpu"
    ).checkpoint_payload()
    records = {}
    for name, payload in payloads.items():
        trainer, _ = create_base_trainer_from_checkpoint(payload, 1, "cpu")
        width = 5093 if name.startswith("depth_") else trainer.actor.observation_dim
        observation = torch.arange(width, dtype=torch.float32).reshape(1, width) / max(
            width, 1
        )
        if name.startswith("depth_"):
            observation[:, 47:] = 0.0
        actions = {}
        with torch.no_grad():
            for sampler in ("ode", "sde"):
                value = trainer.actor.sample(
                    observation,
                    sampler=sampler,
                    generator=torch.Generator().manual_seed(17),
                )
                actions[sampler] = value.tolist()
        state = trainer.actor.state_dict()
        records[name] = {
            "provenance": "seeded_initialized_fixture",
            "seed": 123 if name.startswith("legacy_") else 41,
            "format_version": payload["format_version"],
            "profile": payload.get("profile"),
            "training_mode": payload.get("training_mode"),
            "objective": payload.get("objective"),
            "payload_keys": sorted(payload),
            "actor_state": {
                key: {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "sha256": hashlib.sha256(
                        value.detach().cpu().contiguous().numpy().tobytes()
                    ).hexdigest(),
                }
                for key, value in sorted(state.items())
            },
            "actions": actions,
        }
    # This fixture exercises DAgger serialization/inference only. Its mocked
    # routed scan teacher is not evidence of current schema-2 training support.
    from scaldp.checkpoints.depth import _depth_reference_config
    from scaldp.inference.adapters.depth import dagger_model
    from scaldp.inference.inputs import _groups

    torch.manual_seed(41)
    case = DaggerCheckpointSchemaTests()
    case._configure(_depth_reference_config())
    try:
        payload = case.runner.checkpoint_payload()
        restored, _, _ = dagger_model(payload, "cpu")
        state = restored.state_dict()
        groups = {
            "actor": torch.arange(47, dtype=torch.float32).reshape(1, 47) / 47,
            "camera": torch.zeros(1, 1, 58, 87),
        }
        records["depth_dagger_v1"] = {
            "provenance": "seeded_initialized_fixture_with_mocked_teacher",
            "seed": 41,
            "format_version": payload["format_version"],
            "algorithm": payload["algorithm"],
            "payload_keys": sorted(payload),
            "observation_schema": payload["schemas"]["observation"],
            "student_state": {
                key: {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "sha256": hashlib.sha256(
                        value.detach().cpu().contiguous().numpy().tobytes()
                    ).hexdigest(),
                }
                for key, value in sorted(state.items())
            },
            "action": restored(_groups(groups)).tolist(),
        }
    finally:
        case.tearDown()
    return json_value(records)
