"""Suite-owned configuration and target admission, independent of training defaults."""

from __future__ import annotations
import copy
import json
from pathlib import Path
from typing import Any
from .interfaces import (
    EvalCell,
    PolicyDescription,
    ResolvedTrial,
    RuntimePins,
    RuntimeOptions,
    plan_batches,
)
from .protocols.native import (
    NativeRuntime,
    build_native_config,
    config_facts,
    describe_config,
    actor_observation_signature,
    facts,
    policy_observation_signature,
)

# External suite data stays at the inventoried checkout anchor.
from scaldp.resources import eval_root


def __getattr__(name):
    if name == "EVAL_DATA_ROOT":
        return eval_root()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


EXPECTED_PIN = "4513b535650b8fc9ab1f33806708bcc80afaea37"
# 63905a6 changes only scripts/train.py (EF5 launch enforcement). Its entire
# environment/algorithm tree is byte-identical to the original reviewed pin.
# Keep historical admission and recipe facts unchanged; admit this exact pin too.
# P8: e1d5183 adds a privileged PPO producer and launch handling.
# All existing registered train/play/PPO facts match 63905a6 exactly (p8/pin-compatibility.json).
REVIEWED_ENV_PINS = frozenset(
    (
        EXPECTED_PIN,
        "63905a61e8ea2346f4b39a590ac5b7bd3288f4a5",
        "e1d51830985c626fb58e2ea1df2a25623397b95e",
        # Four new FwdScan registrations; prior train/play/PPO factories audited unchanged.
        "e220d92b26d74d3d7b7ea4aae6d7858235b93134",
        # Published PR1 merge; its whole tree equals reviewed e220d92 (f8b81f7).
        "5a44d26bd288d61a62e639821fbebb80450d4137",
        # Slopes progress-curriculum merge (PR #2 there). Audited factory by
        # factory against 5a44d26 (docs/reports/2026-10-29-pin-89fb593/):
        # only the three Go2 slopes factories differ, train view only
        # (terrain_levels_progress curriculum + command_progress_deficit
        # reward + command_progress_rate metric); every other registered
        # train/play/PPO factory is identical. scripts/train.py gains only
        # the opt-in --curriculum-audit flag.
        "89fb59398e3a01cc1d47bd70be469acf993ea973",
    )
)


def verify_facts(actual: Any, expected: Any, label: str = "resolved") -> None:
    if facts(actual) != facts(expected):
        raise ValueError(f"{label} facts mismatch")


def resolve_cell(
    cell: EvalCell,
    policy_description: PolicyDescription,
    runtime_pins: RuntimePins,
    *,
    runtime_options: RuntimeOptions = RuntimeOptions(),
) -> ResolvedTrial:
    if runtime_pins.env_commit not in REVIEWED_ENV_PINS:
        raise ValueError("native profile requires reviewed environment pin")
    if not isinstance(runtime_options.device, str) or not runtime_options.device:
        raise ValueError("runtime device must be explicit")
    p, c = policy_description, cell.condition
    if (
        p.policy_id != cell.policy.id
        or p.robot != c.robot
        or p.control_hz != c.control_hz
        or p.observation_profile != cell.policy.observation_profile
        or p.sampler != cell.policy.sampling
    ):
        raise ValueError("policy identity/robot/rate/profile/sampler mismatch")
    if p.training_task_id != cell.policy.provenance.get("training_task_id"):
        raise ValueError("policy source task differs from pinned declaration")
    # Source checkpoint/task validation belongs to EF2. Target admission does not
    # rewrite or require equality with training_task_id (explicit terrain transfers).
    from .protocols.mixed import (
        PROTOCOLS as MIXED_PROTOCOLS,
        build_mixed_config,
        apply_terrain_recipe,
        exposure_facts,
        MixedRuntime,
    )
    from dataclasses import replace

    mixed = c.protocol in MIXED_PROTOCOLS
    cfg = build_mixed_config(cell) if mixed else build_native_config(cell)
    world, observation, action = describe_config(cfg, cell)
    baseline = json.loads(
        (eval_root() / "configs" / (
            "fwdscan-factory-facts-v1.json"
            if c.factory_profile.startswith("go2-g1cmd-fwdscan-")
            else "native-facts-v1.json"
        )).read_text()
    )
    key = c.factory_profile + "/" + cell.policy.observation_profile
    exposure = None
    if mixed:
        # Pin the untouched registered recipe first, then permit only the finite
        # terrain intervention. Never bless a changed reward/sensor/action map.
        baseline = json.loads(
            (
                eval_root() / "configs" / "suites" / "mixed-factory-facts-v1.json"
            ).read_text()
        )
        # Reuse the already reviewed native forward-scan Rough factory facts.
        # Depth keeps its existing mixed factory; only its diagnostic input changes.
        if c.factory_profile == "go2-g1cmd-fwdscan-mixed-v1":
            if cell.policy.observation_profile == "scan":
                baseline = json.loads(
                    (eval_root() / "configs" / "fwdscan-factory-facts-v1.json").read_text()
                )
                key = "go2-g1cmd-fwdscan-rough-v1/scan"
                # Specialist facts record row zero. The mixed base is the
                # full registered play span before the suite selects its grid.
                baseline[key]["fields"]["scene"]["fields"]["terrain"]["fields"][
                    "terrain_generator"
                ]["fields"]["difficulty_range"] = [0.0, 1.0]
            else:
                key = "go2-g1cmd-mixed-v1/depth"
        base_cell = replace(
            cell,
            condition=replace(c, protocol="plain_episode_v1", terrain=None),
            row=None,
        )
        reference = build_native_config(base_cell)
        verify_facts(
            config_facts(reference),
            _expected_config(baseline[key], reference, base_cell),
            "mixed base factory recipe",
        )
        apply_terrain_recipe(reference, cell)
        verify_facts(config_facts(cfg), config_facts(reference), "mixed factory recipe")
        exposure = exposure_facts(cfg, cell)
        world["scene"]["terrain"]["evaluation_exposure"] = exposure
    else:
        verify_facts(
            config_facts(cfg),
            _expected_config(baseline[key], cfg, cell),
            "native factory recipe",
        )
    observation = policy_observation_signature(observation, cell.policy.loader)
    verify_facts(
        p.observation, actor_observation_signature(observation), "actor observation"
    )
    verify_facts(p.action, action, "actor action execution")
    capabilities = ("task_reward", "end_flags", "pre_reset_snapshot") + (
        ("twist", "fall", "posture", "travel") if cfg.commands.get("twist") else ()
    )
    actor_capabilities = ("oracle_labels",) if mixed else ()
    if set(p.required_capabilities) - set(actor_capabilities):
        raise ValueError("unavailable actor capability")
    if mixed and "oracle_labels" in p.required_capabilities:
        if set(exposure["oracle_families"]) - set(p.architecture.get("families", ())):
            raise ValueError("oracle experts do not cover target terrain families")
    frozen = copy.deepcopy(config_facts(cfg))
    frozen_cfg = copy.deepcopy(cfg)
    task_id = c.observation_profiles[cell.policy.observation_profile]["task_id"]

    def runtime_factory(num_envs: int, seed: int) -> NativeRuntime:
        # CPU resolve never enters this function. EF8 owns simulator execution.
        from mjlab.envs import ManagerBasedRlEnv
        from scaldp.envs.instrumentation import make_e3_snapshot_env_class

        actual_cfg = copy.deepcopy(frozen_cfg)
        actual_cfg.scene.num_envs = num_envs
        actual_cfg.seed = seed
        expected = copy.deepcopy(frozen)
        expected["fields"]["scene"]["fields"]["num_envs"] = num_envs
        expected["fields"]["seed"] = seed
        env_type = (
            make_e3_snapshot_env_class(ManagerBasedRlEnv)
            if actual_cfg.commands.get("twist")
            else ManagerBasedRlEnv
        )
        if mixed:
            batch_index = (seed - c.seeds["terrain"]) % 2**32
            batches = exposure["batches"]
            if batch_index >= len(batches) or num_envs != len(
                batches[batch_index]["starts"]["family"]
            ):
                raise ValueError("runtime batch differs from pinned terrain starts")
            return MixedRuntime(
                actual_cfg,
                task_id,
                expected,
                env_type=env_type,
                device=runtime_options.device,
                exposure=exposure,
                batch_starts=batches[batch_index]["starts"],
            )
        return NativeRuntime(
            actual_cfg,
            task_id,
            expected,
            env_type=env_type,
            device=runtime_options.device,
            privileged=cell.policy.loader == "go2_depth_privileged_ppo",
        )

    return ResolvedTrial(
        cell,
        p,
        runtime_pins,
        copy.deepcopy(world),
        copy.deepcopy(observation),
        copy.deepcopy(action),
        capabilities,
        {
            "target_task_id": task_id,
            "training_task_id": p.training_task_id,
            "factory_profile": c.factory_profile,
            "seed_streams": "shared_env_rng",
            "batch_partition": "one_episode_per_env; final batch may be smaller",
            "physics_device": runtime_options.device,
            "batch_seed_convention": "(role_seed + batch_index) mod 2**32",
            "source_validation_owner": "EF2",
            **(
                {"terrain_exposure": exposure, "actor_capabilities": actor_capabilities}
                if mixed
                else {}
            ),
        },
        runtime_options,
        plan_batches(cell),
        runtime_factory,
    )


def _expected_config(baseline: dict, cfg: Any, cell: EvalCell) -> dict:
    """Only suite knobs can vary; all remaining factory settings must match."""
    expected = copy.deepcopy(baseline)
    fields = expected["fields"]
    fields["scene"]["fields"]["num_envs"] = min(
        cell.episodes, cell.condition.batch_envs
    )
    fields["seed"] = cell.condition.seeds["terrain"]
    fields["episode_length_s"] = (
        cell.condition.horizon_steps / cell.condition.control_hz
    )
    if cell.row is not None:
        from scaldp.envs.stratified import stratified_difficulty_band

        fields["scene"]["fields"]["terrain"]["fields"]["terrain_generator"]["fields"][
            "difficulty_range"
        ] = list(stratified_difficulty_band(cell.row, (0.0, 1.0)))
    return expected
