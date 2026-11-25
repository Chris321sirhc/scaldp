#!/usr/bin/env python
"""Scope: evaluation.eval_routed_stratified; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

`stratified_v2` on a routed run's mixed grid, post hoc: one policy, one sampler.

H-E51 / H-E55, hub brief BV (2026-10-01). Three policy kinds go through one runner path:

  student  a routed Candidate-A checkpoint (`--checkpoint`), under `--sampler ode|sde`
  experts  the oracle router over the run's frozen PPO experts (`--protocol-checkpoint`
           supplies the run config; the experts are its `guided_distillation.teacher.experts`,
           sha256-checked), under `--expert-action-mode unclipped|box`
           `--fixed-expert <family>` selects one pinned expert for every tile,
           without routing; supports unclipped actions and disk-only records.
  ppo      ONE frozen PPO checkpoint (`--checkpoint`) on the protocol a routed
           checkpoint supplies (`--protocol-checkpoint`): same grid, row pinning,
           seeds and output schema as the other two arms, but no routing in the
           policy -- the mixed PPO arm is one policy for every family (brief CQ,
           2026-10-03). The PPO checkpoint carries no resolved config, which is why
           the protocol comes from `--protocol-checkpoint`.

Per row (default 0 3 6 9) the evaluator pins every environment to that row of the grid
the run trained on, columns round-robin, and records each episode's row, column, family
and sub-terrain. The report carries the per-row `stratified_v2` metrics, a `by_family`
block per row, the condition identity and fingerprint, and the per-episode record.
`--clips DIR` adds the matched family x row comparison clips (brief BV, Amendment 1).

Training is untouched: a training runner never opens the routed row path, and routed
configs keep refusing `evaluation.conditions` (trudi/config.py).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
CLI_DESCRIPTION = (
    "`stratified_v2` on a routed run's mixed grid, post hoc: one policy, one sampler."
)

import torch  # noqa: E402

from scaldp.runs import naming as kit_naming  # noqa: E402
from scaldp.actions.bounds import resolve_action_bounds  # noqa: E402
from scaldp.training_eval.publish import publish_stratified_condition  # noqa: E402
from scaldp.config_guided import parse_guided_settings  # noqa: E402
from scaldp.supervision.manifests import sha256  # noqa: E402
from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint  # noqa: E402
from scaldp.training_eval.routed_stratified import (  # noqa: E402
    EXPERT_ACTION_MODES,
    POSTHOC_ATTRIBUTE,
    ROUTED_STRATIFIED_PROFILE,
    OracleRouterActor,
    OracleRouterTrainer,
    SinglePpoActor,
    SinglePpoTrainer,
    json_safe,
    record_matched_clips,
)
from scaldp.envs.builders import build_routed_mixed_env
from scaldp.runs.runner import CTrudiMjlabRunner
from scaldp.envs.stratified import DEFAULT_STRATIFIED_ROWS, validate_stratified_rows  # noqa: E402
from scaldp.runs.telemetry import RunLogger, run_provenance, write_provenance  # noqa: E402

# The config blocks that define the protocol. Two runs whose digests over these agree
# are scored on the same grid, seeds, horizon, action box and experts.
PROTOCOL_BLOCKS = ("task_id", "terrain", "evaluation", "contract", "rewards")
DEPTH_TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
STAIRS_DEPTH_TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
DEPTH_PROTOCOL_SOURCE_SHA256 = (
    "21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce"
)
STATE_PROTOCOL_DIGEST = (
    "d85bca7e53d9d8b323402ef68f268d319c6b47c34d8ad2f53bc8c87d648ad0dc"
)
DEPTH_POLICIES = {
    "depth-ppo": "go2_depth_ppo",
    "depth-dagger": "go2_depth_dagger",
    "depth-trudi": "ctrudi",
}


def _depth_schema(config: dict[str, Any]) -> dict[str, Any]:
    from scaldp.training_eval.depth_adapters import depth_policy_schema

    fields = (
        "sensor",
        "near",
        "far",
        "fovy",
        "latency_steps",
        "parent_body",
        "pos",
        "quat",
        "storage_dtype",
    )
    if (
        config.get("task_id") not in {DEPTH_TASK, STAIRS_DEPTH_TASK}
        or not set(fields) <= (config.get("perception") or {}).keys()
    ):
        raise ValueError(
            "depth protocol requires its task and complete perception metadata"
        )
    fields = (
        "actor_observation_dim",
        "critic_observation_dim",
        "action_dim",
        "control_frequency_hz",
        "observation_schema_version",
        "teacher_observation_dim",
        "camera_shape",
    )
    if not set(fields) <= (config.get("contract") or {}).keys():
        raise ValueError(
            "depth protocol requires complete observation contract metadata"
        )
    try:
        return depth_policy_schema(config)
    except (KeyError, TypeError) as error:
        raise ValueError(
            "depth protocol requires a complete observation/action schema"
        ) from error


def derive_depth_protocol(
    source: dict[str, Any], source_sha256: str, task: str, depth: dict[str, Any]
) -> dict[str, Any]:
    """Derive from an already hash-verified control payload, without mutating it."""
    from scaldp.training_eval.depth_adapters import validate_depth_eval_config

    if source_sha256 != DEPTH_PROTOCOL_SOURCE_SHA256:
        raise ValueError("depth protocol source SHA-256 mismatch")
    if (
        task not in {DEPTH_TASK, STAIRS_DEPTH_TASK}
        or depth.get("task_id") != task
        or source.get("task_id") != "Unitree-Go2-Rough-G1Cmd"
    ):
        raise ValueError("depth protocol task mismatch")
    if protocol_digest(source) != STATE_PROTOCOL_DIGEST:
        raise ValueError("depth protocol source config differs from the pinned control")
    validate_depth_eval_config(depth)
    if task == STAIRS_DEPTH_TASK:
        if (
            depth.get("terrain_family") != "stairs"
            or depth["contract"].get("observation_schema_version") != 2
        ):
            raise ValueError(
                "stairs depth protocol requires the stairs family and schema 2"
            )
        config = deepcopy(source)
        config["task_id"], config["terrain_family"] = task, "stairs"
        config["contract"] = deepcopy(depth["contract"])
        config["perception"] = deepcopy(depth["perception"])
        teacher = (depth.get("guided_distillation") or {}).get("teacher") or {}
        config["depth_action"] = {
            key: deepcopy(teacher[key])
            for key in ("action_term", "action_scale", "action_offset", "joint_order")
        }
        config["guided_distillation"] = {"teacher": deepcopy(config["depth_action"])}
        from scaldp.envs.stratified import DEFAULT_STRATIFIED_ROWS
        from scaldp.tasks import get_task_spec

        rows, columns = get_task_spec(task).train_grid
        source_terrain = source["terrain"]
        config["terrain"] = {
            "family": "stairs",
            "num_rows": rows,
            "num_cols": columns,
            "difficulty_range": deepcopy(source_terrain["difficulty_range"]),
        }
        config["stratified_protocol"] = {
            "rows": list(DEFAULT_STRATIFIED_ROWS),
            "episodes_per_row": 200,
            "sampler": "ode",
        }
        config["depth_protocol_source"] = {"checkpoint_sha256": source_sha256}
        return config
    if task != DEPTH_TASK:
        raise ValueError("unsupported depth protocol task")
    config = deepcopy(source)
    for field in ("task_id", "contract", "perception"):
        config[field] = deepcopy(depth[field])
    config["depth_protocol_source"] = {
        "checkpoint_sha256": source_sha256,
        "protocol_digest": STATE_PROTOCOL_DIGEST,
    }
    return config


def stamp_depth_condition(
    report: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    """Return a camera-aware row identity shared by deterministic depth arms."""
    from scaldp.training_eval.legacy_identity import condition_fingerprint

    schema = _depth_schema(config)
    result = deepcopy(report)
    identity = result.get("condition_identity") or {}
    if (
        identity.get("task_id") != config.get("task_id")
        or identity.get("sampler") != "ode"
    ):
        raise ValueError(
            "depth condition requires the matching task and ODE protocol tag"
        )
    identity["depth_schema"] = schema
    if config.get("task_id") == STAIRS_DEPTH_TASK:
        identity["protocol_digest"] = protocol_digest(config)
        identity["depth_protocol_source"] = deepcopy(config["depth_protocol_source"])
    result["condition_identity"] = identity
    result["condition_fingerprint"] = condition_fingerprint(identity)
    return result


def protocol_digest(config: dict[str, Any]) -> str:
    if config.get("task_id") == STAIRS_DEPTH_TASK:
        payload = {
            "task_id": config["task_id"],
            "terrain_family": config["terrain_family"],
            "terrain": config.get("terrain"),
            "evaluation": config.get("evaluation"),
            "rewards": config.get("rewards"),
            "action_bounds": (config.get("diffusion") or {}).get("action_bounds"),
            "depth_schema": _depth_schema(config),
            "depth_action": config.get("depth_action"),
            "depth_protocol_source": config.get("depth_protocol_source"),
            "stratified_protocol": config.get("stratified_protocol"),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    teacher = (config.get("guided_distillation") or {}).get("teacher") or {}
    payload = {
        **{key: config.get(key) for key in PROTOCOL_BLOCKS},
        "action_bounds": (config.get("diffusion") or {}).get("action_bounds"),
        "experts": {
            family: entry.get("sha256")
            for family, entry in (teacher.get("experts") or {}).items()
        },
        "families": teacher.get("families"),
    }
    if config.get("task_id") == DEPTH_TASK:
        payload["depth_schema"] = _depth_schema(config)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_router(config: dict[str, Any], device: str) -> Any:
    """The KD trainer's own experts, from the run config, sha256-checked."""
    from scaldp.tasks import teacher_contract_for_task
    from scaldp.supervision.ppo import TeacherRouter, load_ppo_teacher

    teacher = config["guided_distillation"]["teacher"]
    families = list(teacher["families"])
    experts = {}
    for family in families:
        entry = teacher["experts"][family]
        path = Path(entry["path"])
        digest = sha256(path)
        if digest != entry["sha256"]:
            raise SystemExit(
                f"{family} expert {path} has sha256 {digest}, the run pins {entry['sha256']}"
            )
        experts[family] = load_ppo_teacher(
            path, device, expected_contract=teacher_contract_for_task(entry["task_id"])
        )
    return TeacherRouter(experts, families)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=CLI_DESCRIPTION)
    parser.add_argument("task")
    parser.add_argument(
        "--policy",
        choices=("student", "experts", "ppo", *DEPTH_POLICIES),
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        help="student checkpoint (--policy student); PPO model_*.pt (--policy ppo)",
    )
    parser.add_argument(
        "--protocol-checkpoint",
        help=(
            "a routed checkpoint whose resolved config defines the protocol "
            "(--policy experts, --policy ppo)"
        ),
    )
    parser.add_argument("--sampler", choices=("ode", "sde"), default="ode")
    parser.add_argument(
        "--expert-action-mode", choices=EXPERT_ACTION_MODES, default="unclipped"
    )
    parser.add_argument(
        "--fixed-expert",
        help="with --policy experts, use only this pinned family expert on every tile",
    )
    parser.add_argument(
        "--fixed-expert-checkpoint",
        help="explicit intermediate checkpoint for the selected expert",
    )
    parser.add_argument(
        "--fixed-expert-sha256",
        help="required sha256 pin for --fixed-expert-checkpoint",
    )
    parser.add_argument(
        "--fixed-expert-iteration",
        type=int,
        help="expected zero-based PPO iteration in the override checkpoint",
    )
    parser.add_argument(
        "--rows", nargs="+", type=int, default=list(DEFAULT_STRATIFIED_ROWS)
    )
    parser.add_argument("--episodes", type=int, default=200, help="episodes per row")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--clips", help="record the matched comparison clips into this directory"
    )
    parser.add_argument(
        "--clip-policy",
        help="policy token in the clip names (e.g. kd, control, expert)",
    )
    parser.add_argument("--clip-seconds", type=float, default=10.0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument(
        "--wandb-project", default=os.environ.get("WANDB_PROJECT", "mjlab")
    )
    return parser


def validate_checkpoint_args(args: argparse.Namespace) -> None:
    """The per-arm checkpoint rules, enforced before anything loads."""
    if args.policy in DEPTH_POLICIES:
        if not args.checkpoint or not args.protocol_checkpoint:
            raise SystemExit(
                "depth policies require --checkpoint and --protocol-checkpoint"
            )
        if args.task not in {DEPTH_TASK, STAIRS_DEPTH_TASK}:
            raise SystemExit("depth policy task mismatch")
        if args.task == STAIRS_DEPTH_TASK and args.policy != "depth-ppo":
            raise SystemExit(
                "stairs depth evaluation currently supports --policy depth-ppo only"
            )
        if (
            args.sampler != "ode"
            or args.clips
            or args.clip_policy
            or args.episodes < 20
        ):
            raise SystemExit(
                "depth evaluation requires ODE, at least 20 episodes for column coverage, and no clips"
            )
    if bool(args.fixed_expert_checkpoint) != bool(args.fixed_expert_sha256):
        raise SystemExit(
            "--fixed-expert-checkpoint and --fixed-expert-sha256 must be supplied together"
        )
    if (
        args.fixed_expert_checkpoint or args.fixed_expert_iteration is not None
    ) and not args.fixed_expert:
        raise SystemExit("an intermediate checkpoint requires --fixed-expert")
    if args.fixed_expert_iteration is not None and not args.fixed_expert_checkpoint:
        raise SystemExit("--fixed-expert-iteration requires --fixed-expert-checkpoint")
    if args.fixed_expert:
        if args.policy != "experts":
            raise SystemExit("--fixed-expert requires --policy experts")
        if args.expert_action_mode != "unclipped":
            raise SystemExit(
                "--fixed-expert supports --expert-action-mode unclipped only"
            )
        if args.wandb:
            raise SystemExit(
                "--fixed-expert currently runs without --wandb to avoid generic oracle eval identity collisions"
            )
    if args.policy == "student":
        if not args.checkpoint or args.protocol_checkpoint:
            raise SystemExit(
                "--policy student takes --checkpoint and no --protocol-checkpoint"
            )
    elif args.policy == "experts":
        if not args.protocol_checkpoint or args.checkpoint:
            raise SystemExit(
                "--policy experts takes --protocol-checkpoint and no --checkpoint"
            )
    else:
        if not args.checkpoint or not args.protocol_checkpoint:
            raise SystemExit(
                "--policy ppo takes --checkpoint (the PPO model_*.pt) and "
                "--protocol-checkpoint (the routed checkpoint whose resolved config "
                "defines the grid, seeds and contract); an RSL-RL checkpoint records "
                "neither, so the protocol cannot come from it"
            )


def expert_trainer(
    router: Any,
    settings: Any,
    support: Any,
    args: argparse.Namespace,
    teacher_override: Any = None,
) -> Any:
    """Select one frozen expert, or retain the existing per-step oracle router."""
    if args.fixed_expert:
        if args.fixed_expert not in router.families:
            raise SystemExit(
                f"fixed expert {args.fixed_expert!r} is not in {list(router.families)}"
            )
        # This actor retains only the selected teacher and never queries labels.
        teacher = (
            router.teachers[args.fixed_expert]
            if teacher_override is None
            else teacher_override
        )
        return SinglePpoTrainer(SinglePpoActor(teacher), settings)
    actor = OracleRouterActor(
        router,
        mode=args.expert_action_mode,
        lower=torch.as_tensor(support.lower, dtype=torch.float32, device=args.device),
        upper=torch.as_tensor(support.upper, dtype=torch.float32, device=args.device),
    )
    return OracleRouterTrainer(actor, settings)


def load_fixed_override(
    config: dict[str, Any], args: argparse.Namespace
) -> tuple[Any, dict[str, Any]]:
    """Verify the explicit pin and iteration without changing the environment protocol."""
    from scaldp.tasks import teacher_contract_for_task
    from scaldp.supervision.ppo import load_ppo_teacher

    if not args.fixed_expert_checkpoint:
        return None, {}
    if config["task_id"] != "Unitree-Go2-Rough-G1Cmd":
        raise SystemExit(
            "intermediate fixed-expert overrides currently require the Go2 G1Cmd mixed protocol"
        )
    entries = config["guided_distillation"]["teacher"]["experts"]
    if args.fixed_expert not in entries:
        raise SystemExit(f"fixed expert {args.fixed_expert!r} is not in the protocol")
    path = Path(args.fixed_expert_checkpoint).resolve()
    digest = sha256(path)
    if digest != args.fixed_expert_sha256:
        raise SystemExit(
            f"fixed expert checkpoint {path} sha256 {digest} != pin {args.fixed_expert_sha256}"
        )
    saved = torch.load(path, map_location="cpu", weights_only=False)
    iteration = saved.get("iter")
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise SystemExit("fixed expert checkpoint carries no nonnegative integer iter")
    if (
        args.fixed_expert_iteration is not None
        and iteration != args.fixed_expert_iteration
    ):
        raise SystemExit(
            f"fixed expert checkpoint iter {iteration} != expected {args.fixed_expert_iteration}"
        )
    teacher = load_ppo_teacher(
        path,
        args.device,
        expected_contract=teacher_contract_for_task(
            entries[args.fixed_expert]["task_id"]
        ),
    )
    return teacher, {
        "fixed_expert_checkpoint": str(path),
        "fixed_expert_checkpoint_sha256": digest,
        "fixed_expert_iteration": iteration,
        "fixed_expert_transitions": (iteration + 1) * 98304,
        "fixed_expert_transition_convention": "(zero-based checkpoint iter + 1) * 98304",
    }


def _training_seed(checkpoint: str) -> int:
    """The PPO run's training seed, from the only file that records it.

    `params/agent.yaml` sits beside the model in the run directory (the H-E62
    rule); the checkpoint itself records nothing and the run-directory name is
    not authoritative. Missing is fatal here, not defaulted: an unnamed seed
    renders as `snone` in the W&B identity and five seeds would collapse into
    one indistinguishable arm.
    """
    agent_params = Path(checkpoint).parent / "params" / "agent.yaml"
    if not agent_params.is_file():
        raise SystemExit(
            f"--policy ppo needs {agent_params} with an integer 'seed': the "
            "checkpoint records no seed and the W&B identity must not render "
            "snone for a real seed"
        )
    import yaml

    try:
        loaded = yaml.unsafe_load(agent_params.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - the file is ours; any parse failure is fatal
        raise SystemExit(f"could not read {agent_params}: {error}") from error
    seed = loaded.get("seed") if isinstance(loaded, dict) else None
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SystemExit(f"{agent_params} carries no integer 'seed' (got {seed!r})")
    return seed


_PPO_RUN_DIR_RE = re.compile(r"(?:^|\.)ppo-([a-z0-9]+)-")


def _ppo_arm(checkpoint: str) -> str:
    """The ppo arm's own label, from the run-directory name's terrain slot.

    kit-naming bodies read `<algo>-<terrain>-<mode>-s<seed>-…`, so the mixed
    arm's checkpoint sits in `…ppo-mixed-uniformnoise-s0-job7436413-0/` and a
    family expert's in `…ppo-rough-uniformnoise-…`. The token names the arm
    (`mixed-ppo`, `rough-ppo`); anything unrecognized stays plainly `ppo`
    rather than guessing.
    """
    match = _PPO_RUN_DIR_RE.search(Path(checkpoint).parent.name)
    return f"{match.group(1)}-ppo" if match else "ppo"


def _ppo_identity(config: dict[str, Any], checkpoint: str, seed: int) -> dict[str, Any]:
    """Identity fields for a `--policy ppo` record and its W&B config.

    The protocol checkpoint is a student run: its `run_labels`
    (trudi-base / candidate-a-*) and `kd_lambda` describe the KD arm, not this
    policy. The record carries its own labels and keeps the protocol's
    identity strictly under `protocol_*` keys; no top-level `kd_lambda`.
    """
    return {
        "run_labels": {
            "algorithm": "ppo",
            "arm": _ppo_arm(checkpoint),
            "training_seed": seed,
        },
        "protocol_run_labels": config.get("run_labels"),
        "protocol_kd_lambda": float(config["guided_distillation"]["lambda"]),
    }


def _identity_config(
    config: dict[str, Any], identity: dict[str, Any]
) -> dict[str, Any]:
    """A shallow copy of the protocol config carrying the record's identity.

    Feeds the W&B config and the provenance file; the original `config` keeps
    driving the env build and the protocol digest untouched.
    """
    copied = dict(config)
    copied.update(identity)
    copied.pop("kd_lambda", None)
    return copied


def _depth_transitions(
    payload: dict[str, Any], policy: str, checkpoint: str
) -> tuple[int | None, dict[str, Any]]:
    """Recover the native PPO clock from its zero-based iteration and run metadata."""
    transitions = payload.get("global_transitions")
    if transitions is None:
        transitions = (payload.get("clocks") or {}).get("transitions")
    if transitions is not None or policy != "depth-ppo" or payload.get("iter") is None:
        return transitions, {}
    iteration = payload["iter"]
    if type(iteration) is not int or iteration < 0:
        raise ValueError("depth PPO checkpoint iter must be a nonnegative integer")
    run = Path(checkpoint).resolve().parent
    identity = run / "ppo_run_identity.json"
    if identity.is_file():
        baseline = json.loads(identity.read_text(encoding="utf-8"))["baseline_config"]
        num_envs = baseline["env"]["scene"]["num_envs"]
        steps = baseline["agent"]["num_steps_per_env"]
        sources = [str(identity)]
    else:
        import yaml

        agent_path, env_path = run / "params/agent.yaml", run / "params/env.yaml"
        if not agent_path.is_file() or not env_path.is_file():
            raise ValueError(
                "depth PPO transition derivation needs adjacent ppo_run_identity.json or params/agent.yaml and env.yaml"
            )
        agent = yaml.unsafe_load(agent_path.read_text(encoding="utf-8"))
        env = yaml.unsafe_load(env_path.read_text(encoding="utf-8"))
        num_envs, steps = env["scene"]["num_envs"], agent["num_steps_per_env"]
        sources = [str(agent_path), str(env_path)]
    if any(type(value) is not int or value <= 0 for value in (num_envs, steps)):
        raise ValueError("depth PPO transition factors must be positive integers")
    return (iteration + 1) * num_envs * steps, {
        "depth_ppo_transition_convention": "(zero-based checkpoint iter + 1) * num_envs * num_steps_per_env",
        "depth_ppo_transition_factors": {
            "iter": iteration,
            "num_envs": num_envs,
            "num_steps_per_env": steps,
            "sources": sources,
        },
    }


def evaluate_depth(args, rows):
    """Explicit grouped depth branch; the state evaluator keeps its existing path."""
    roots = [
        str(REPO_ROOT / "src"),
        str(REPO_ROOT),
        str(REPO_ROOT / "unitree_rl_mjlab"),
    ]
    sys.path[:0] = [p for p in roots if p not in sys.path]
    os.environ.setdefault("MUJOCO_GL", "egl")
    from scaldp.training_eval.depth_adapters import (
        load_historical_depth_eval_config,
        make_depth_eval_runner,
    )
    from scaldp.config import load_config
    from scaldp.training_eval.policy_adapters import load_policy
    from scaldp.envs.stratified import STRATIFIED_EVALUATION_PROFILE

    source_hash = sha256(args.protocol_checkpoint)
    if source_hash != DEPTH_PROTOCOL_SOURCE_SHA256:
        raise ValueError("depth protocol source SHA-256 mismatch")
    source = torch.load(
        args.protocol_checkpoint, map_location="cpu", weights_only=False
    )
    depth = (
        load_config(
            REPO_ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml"
        )
        if args.task == STAIRS_DEPTH_TASK
        else load_historical_depth_eval_config(
            REPO_ROOT / "configs/trudi/candidate_a_go2_depth_smoke.yaml"
        )
    )
    if args.task == STAIRS_DEPTH_TASK:
        depth.update(task_id=args.task, terrain_family="stairs")
    config = derive_depth_protocol(
        source["resolved_config"], source_hash, args.task, depth
    )
    native_stairs = args.task == STAIRS_DEPTH_TASK
    if native_stairs:
        action = config["depth_action"]
        config["algorithm_profile"] = "canonical_reverse_base"
        config["guided_distillation"] = {
            "lambda": 0.0,
            "timestep_distribution": "uniform",
            "delta": 0.02,
            "smoothing_std": "teacher_std_centre",
            "eta_min": 0.0001,
            "a_min": 0.8,
            "teacher": {
                **action,
                "family": "stairs",
                "observation_dim": config["contract"]["teacher_observation_dim"],
                "action_dim": config["contract"]["action_dim"],
            },
            "evaluation": {"sde_pass": False, "teacher_action_distance": False},
        }
    digest = sha256(args.checkpoint)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    own = payload.get("resolved_config") or {}
    seed = (
        _training_seed(args.checkpoint)
        if args.policy == "depth-ppo"
        else own.get("seed")
    )
    if type(seed) is not int:
        raise ValueError("depth checkpoint records no integer training seed")
    generator = torch.Generator(device=args.device).manual_seed(
        config["evaluation"]["command_seed"]
    )
    policy = load_policy(
        args.policy,
        {
            "loader": DEPTH_POLICIES[args.policy],
            "task_id": args.task,
            "checkpoint": {"path": args.checkpoint, "sha256": digest},
            "depth_schema": _depth_schema(config),
            "control_frequency_hz": 50,
            "action_bounds": config["diffusion"]["action_bounds"],
        },
        device=args.device,
        generator=generator,
    )
    transitions, transition_fields = _depth_transitions(
        payload, args.policy, args.checkpoint
    )
    algo = {"depth-ppo": "ppo", "depth-dagger": "dagger", "depth-trudi": "trudi-base"}[
        args.policy
    ]
    profile = (
        STRATIFIED_EVALUATION_PROFILE if native_stairs else ROUTED_STRATIFIED_PROFILE
    )
    report = {
        "evaluation_config": profile,
        "policy": args.policy,
        "task_id": args.task,
        "sampler": "ode",
        "policy_sampler": policy.sampler or "deterministic_mean",
        "training_seed": seed,
        "rows": list(rows),
        "episodes_per_row": args.episodes,
        "transitions": transitions,
        **transition_fields,
        "transitions_unavailable_reason": "checkpoint carries no transition clock"
        if transitions is None
        else None,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": digest,
        "protocol_checkpoint": str(Path(args.protocol_checkpoint).resolve()),
        "protocol_checkpoint_sha256": source_hash,
        "protocol_digest": protocol_digest(config),
        "protocol_run_labels": config.get("run_labels"),
        "protocol_kd_lambda": config["guided_distillation"]["lambda"],
        "depth_schema": _depth_schema(config),
        "run_labels": {"algorithm": algo, "arm": args.policy, "training_seed": seed},
        "policy_metadata": policy.metadata,
        "algorithm_profile": payload.get("profile")
        or payload.get("algorithm")
        or "ppo",
        "protocol_terrain_seed": config["evaluation"]["terrain_seed"],
        "protocol_command_seed": config["evaluation"]["command_seed"],
        "evaluation_complete": list(rows) == list(DEFAULT_STRATIFIED_ROWS)
        and args.episodes == 200,
        "source_wandb_run_id": (payload.get("metadata") or {}).get("wandb_run_id"),
        "campaign": os.environ.get("CAMPAIGN"),
    }
    if not report["evaluation_complete"]:
        report["evaluation_incomplete_reason"] = (
            "diagnostic: full protocol requires rows 0/3/6/9, 200 episodes each"
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    identity_config = {**own, **report, "protocol_config": config}
    logger = None
    if args.wandb:
        fields = kit_naming.wandb_fields(
            args.task,
            algo=algo,
            kind="eval",
            seed=seed,
            extra_tags=[f"policy:{args.policy}", "observation:depth"],
        )
        logger = RunLogger(
            True,
            project=args.wandb_project,
            run_name=kit_naming.run_name(args.task, algo=algo, kind="eval", seed=seed),
            group=fields["group"],
            job_type=fields["job_type"],
            tags=fields["tags"],
            config=identity_config,
            log_root=output.parent / "wandb",
        )
    try:
        runner = make_depth_eval_runner(policy, config, args.device, logger)
        # R9 retained: runner.trainer.global_transitions only in evaluate_depth. Populate only the
        # legacy checkpoint clocks used by the existing clip/evaluation protocol. Never claim a
        # resumed training clock or managed-attempt identity, import offline analysis, or alter the
        # learner state.
        runner.trainer.global_transitions = transitions or 0
        stratified = {"rows": list(rows), "evaluation_config": profile}
        for row in rows:
            generator.manual_seed(config["evaluation"]["command_seed"])
            values = runner._evaluate_single(
                args.episodes,
                play_env=native_stairs,
                **(
                    {"condition": profile, "terrain_row": row}
                    if native_stairs
                    else {"sampler_override": "ode", "routed_row": row}
                ),
            )
            values = stamp_depth_condition(values, config)
            values["transitions"] = transitions
            if transitions is None:
                values["transitions_unavailable_reason"] = report[
                    "transitions_unavailable_reason"
                ]
            stratified.update(
                {f"row_{row}/{key}": value for key, value in values.items()}
            )
        report.update({f"{profile}/{key}": value for key, value in stratified.items()})
        report["wandb_run_id"] = logger.run_id if logger else None
        if logger is None:
            report["wandb_run_id_unavailable_reason"] = (
                "--wandb was not given (smoke or local run)"
            )
        output.write_text(
            json.dumps(json_safe(report), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        write_provenance(
            output.with_name(f"{output.stem}.provenance.json"),
            run_provenance(output.parent, None, resolved_config=identity_config),
        )
        if logger:
            publish_stratified_condition(
                logger,
                logger.note,
                "stratified",
                json_safe(stratified),
                step=transitions or 0,
            )
    finally:
        if logger:
            logger.finish()
    return report


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    rows = validate_stratified_rows(list(args.rows))
    if args.clips and not args.clip_policy:
        raise SystemExit("--clips needs --clip-policy")
    validate_checkpoint_args(args)
    roots = [
        str(REPO_ROOT / "src"),
        str(REPO_ROOT),
        str(REPO_ROOT / "unitree_rl_mjlab"),
    ]
    sys.path[:0] = [p for p in roots if p not in sys.path]
    os.environ.setdefault("MUJOCO_GL", "egl")
    if args.policy in DEPTH_POLICIES:
        return evaluate_depth(args, rows)

    started = time.monotonic()
    payload: dict[str, Any]
    if args.policy == "student":
        trainer, payload = load_ctrudi_checkpoint(args.checkpoint, args.device)
        source = args.checkpoint
    elif args.policy == "experts":
        from scaldp.checkpoints.io import (
            load_checkpoint,
        )

        payload = load_checkpoint(args.protocol_checkpoint, map_location="cpu")
        source = args.protocol_checkpoint
    else:
        from scaldp.checkpoints.io import (
            load_checkpoint,
        )

        payload = load_checkpoint(args.protocol_checkpoint, map_location="cpu")
        source = args.checkpoint
        ppo_seed = _training_seed(args.checkpoint)
    config = payload["resolved_config"]
    if config["task_id"] != args.task:
        raise SystemExit(
            f"checkpoint task {config['task_id']!r} != requested task {args.task!r}"
        )
    teacher_override, override_fields = load_fixed_override(config, args)
    settings = parse_guided_settings(config)
    if settings is None or settings.routing is None:
        raise SystemExit("this evaluator scores routed Candidate-A runs only")
    contract = config["contract"]
    expected_contract = (
        int(contract["actor_observation_dim"]),
        int(contract["critic_observation_dim"]),
        int(contract["action_dim"]),
    )
    expected_step_dt = 1.0 / int(contract["control_frequency_hz"])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source_digest = sha256(source)
    protocol_digest_value = (
        None if args.policy == "student" else sha256(args.protocol_checkpoint)
    )
    if args.policy == "student":
        seed: int | str = config["seed"]
    elif args.policy == "experts":
        seed = "none"
    else:
        seed = ppo_seed
    algo = config.get("run_algorithm") if args.policy == "student" else "ppo"
    policy_tag = {
        "student": "student",
        "experts": "oracle-router",
        "ppo": "single-ppo",
    }[args.policy]
    if args.policy == "student":
        arm_tag = f"sampler:{args.sampler}"
    elif args.policy == "experts":
        arm_tag = f"expert_action:{args.expert_action_mode}"
    else:
        arm_tag = "actions:deterministic_mean"
    extra_tags = [
        f"policy:{policy_tag}",
        arm_tag,
        f"condition:{ROUTED_STRATIFIED_PROFILE}",
    ]
    eval_logger: RunLogger | None = None
    identity_fields: dict[str, Any] = (
        _ppo_identity(config, args.checkpoint, ppo_seed) if args.policy == "ppo" else {}
    )
    if args.fixed_expert:
        identity_fields = {
            "run_labels": {
                "algorithm": "ppo",
                "arm": f"fixed-{args.fixed_expert}-expert",
            },
            "protocol_run_labels": config.get("run_labels"),
            "protocol_kd_lambda": float(config["guided_distillation"]["lambda"]),
        }
    identity_config = (
        _identity_config(config, identity_fields)
        if args.policy == "ppo" or args.fixed_expert
        else config
    )
    if args.wandb:
        os.environ.setdefault("WANDB_MODE", "online")
        fields = kit_naming.wandb_fields(
            config["task_id"], algo=algo, kind="eval", seed=seed, extra_tags=extra_tags
        )
        eval_logger = RunLogger(
            True,
            project=args.wandb_project,
            run_name=kit_naming.run_name(
                config["task_id"], algo=algo, kind="eval", seed=seed
            ),
            group=fields["group"],
            job_type=fields["job_type"],
            tags=fields["tags"],
            config=identity_config,
            log_root=output.parent / "wandb",
        )

    env = build_routed_mixed_env(
        config, 1, args.device, int(config["evaluation"]["terrain_seed"])
    )
    expert_stats: dict[str, Any] = {}
    ppo_stats: dict[str, Any] = {}
    try:
        runner = CTrudiMjlabRunner(
            env,
            config,
            output.parent,
            REPO_ROOT,
            logger=eval_logger,
            expected_contract=expected_contract,
            expected_step_dt=expected_step_dt,
        )
        setattr(runner, POSTHOC_ATTRIBUTE, True)
        if args.policy == "student":
            runner.trainer = trainer
        elif args.policy == "experts":
            support = resolve_action_bounds(
                config["diffusion"].get("action_bounds"), int(contract["action_dim"])
            )
            runner.trainer = expert_trainer(
                _load_router(config, args.device),
                settings,
                support,
                args,
                teacher_override=teacher_override,
            )
            # The teacher distance compares a student with the experts; for the experts
            # themselves it is zero by construction and would read like a measurement.
            runner._guided_gate = None
        else:
            from scaldp.supervision.ppo import load_ppo_teacher

            teacher = load_ppo_teacher(
                args.checkpoint,
                args.device,
                expected_contract=(expected_contract[0], expected_contract[2]),
            )
            runner.trainer = SinglePpoTrainer(SinglePpoActor(teacher), settings)
            # The teacher distance compares a student with its experts; a single PPO
            # policy is neither and it would read like a measurement.
            runner._guided_gate = None
        stratified: dict[str, Any] = {
            "rows": list(rows),
            "evaluation_config": ROUTED_STRATIFIED_PROFILE,
        }
        row_seconds: dict[str, float] = {}
        for row in rows:
            row_started = time.monotonic()
            if args.policy in ("experts", "ppo"):
                runner.trainer.actor.reset_stats()
            values = runner._evaluate_single(
                args.episodes,
                play_env=False,
                sampler_override=args.sampler,
                routed_row=row,
            )
            if args.policy == "experts":
                stats_key = (
                    "fixed_expert_actor" if args.fixed_expert else "expert_router"
                )
                values[stats_key] = runner.trainer.actor.stats()
                expert_stats[f"row_{row}"] = values[stats_key]
            elif args.policy == "ppo":
                values["ppo_actor"] = runner.trainer.actor.stats()
                ppo_stats[f"row_{row}"] = values["ppo_actor"]
            row_seconds[f"row_{row}"] = round(time.monotonic() - row_started, 1)
            print(
                f"[routed-stratified] row {row}: return {values['return_mean']:.2f} "
                f"fall {values['fall_rate']} cpe {values.get('command_progress_efficiency_mean')} "
                f"({row_seconds[f'row_{row}']} s)",
                flush=True,
            )
            stratified.update(
                {f"row_{row}/{key}": value for key, value in values.items()}
            )
    finally:
        env.close()

    transitions = (
        int(payload.get("global_transitions", 0)) if args.policy == "student" else 0
    )
    checkpoint_fields: dict[str, Any] = {}
    if args.policy in ("student", "ppo"):
        checkpoint_fields["checkpoint"] = str(Path(source).resolve())
        checkpoint_fields["checkpoint_sha256"] = source_digest
    if args.policy in ("experts", "ppo"):
        checkpoint_fields["protocol_checkpoint"] = str(
            Path(args.protocol_checkpoint).resolve()
        )
        checkpoint_fields["protocol_checkpoint_sha256"] = protocol_digest_value
    report: dict[str, Any] = {
        "evaluation_config": ROUTED_STRATIFIED_PROFILE,
        "policy": "fixed_expert"
        if args.fixed_expert
        else {"student": "student", "experts": "oracle_router_experts", "ppo": "ppo"}[
            args.policy
        ],
        "policy_sampler": args.sampler
        if args.policy == "student"
        else "deterministic_mlp",
        "expert_action_mode": args.expert_action_mode
        if args.policy == "experts"
        else None,
        "sampler": args.sampler,
        "task_id": config["task_id"],
        "rows": list(rows),
        "episodes_per_row": args.episodes,
        **checkpoint_fields,
        "transitions": transitions,
        "training_seed": int(config["seed"])
        if args.policy == "student"
        else (ppo_seed if args.policy == "ppo" else None),
        # student/experts keep the published schema (the protocol's own labels);
        # a ppo record carries its own identity and the protocol's under protocol_*.
        **(
            {
                "kd_lambda": float(config["guided_distillation"]["lambda"]),
                "run_labels": config.get("run_labels"),
            }
            if args.policy != "ppo"
            else identity_fields
        ),
        "expert_sha256": {
            family: entry["sha256"]
            for family, entry in config["guided_distillation"]["teacher"][
                "experts"
            ].items()
        },
        "protocol_digest": protocol_digest(config),
        "protocol_terrain_seed": int(config["evaluation"]["terrain_seed"]),
        "protocol_command_seed": int(config["evaluation"]["command_seed"]),
        "source_wandb_run_id": (payload.get("metadata") or {}).get("wandb_run_id"),
        "wandb_run_id": eval_logger.run_id if eval_logger is not None else None,
        "row_seconds": row_seconds,
        "campaign": os.environ.get("CAMPAIGN"),
        **(
            {
                "fixed_expert_actor"
                if args.fixed_expert
                else "expert_router": expert_stats
            }
            if expert_stats
            else {}
        ),
        **({"ppo_actor": ppo_stats} if ppo_stats else {}),
        **{
            f"{ROUTED_STRATIFIED_PROFILE}/{key}": value
            for key, value in stratified.items()
        },
    }
    if args.fixed_expert:
        expert_entry = config["guided_distillation"]["teacher"]["experts"][
            args.fixed_expert
        ]
        report.update(
            {
                "fixed_expert": args.fixed_expert,
                "fixed_expert_checkpoint": expert_entry["path"],
                "fixed_expert_checkpoint_sha256": expert_entry["sha256"],
                **identity_fields,
                **override_fields,
            }
        )
        report.pop("kd_lambda", None)
    if eval_logger is None:
        report["wandb_run_id_unavailable_reason"] = (
            "fixed-expert diagnostic: generic oracle eval identity collision; disk-only by design"
            if args.fixed_expert
            else "--wandb was not given (smoke or local run)"
        )
    output.write_text(
        json.dumps(json_safe(report), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # One provenance file per record: every cell of a campaign writes into one directory.
    write_provenance(
        output.with_name(f"{output.stem}.provenance.json"),
        run_provenance(output.parent, None, resolved_config=identity_config),
    )
    print(
        f"[routed-stratified] wrote {output} after {time.monotonic() - started:.0f} s",
        flush=True,
    )

    if eval_logger is not None:
        try:
            publish_stratified_condition(
                eval_logger,
                eval_logger.note,
                "stratified",
                json_safe(stratified),
                step=transitions,
            )
        finally:
            if not args.clips:
                eval_logger.finish()

    clip_failure: str | None = None
    if args.clips:
        clip_started = time.monotonic()
        try:
            records = record_matched_clips(
                runner.trainer,
                config,
                args.device,
                Path(args.clips),
                policy=args.clip_policy,
                rows=rows,
                sampler="ode",
                seconds=args.clip_seconds,
            )
            if eval_logger is not None:
                for record in records:
                    eval_logger.log_video(
                        Path(args.clips) / record["path"],
                        step=transitions,
                        key=f"media/clips/{record['family']}_row{record['terrain_row']}",
                    )
            status = {"status": "ok", "clips": [record["path"] for record in records]}
        except Exception as error:  # noqa: BLE001 - the evaluation record is already durable
            clip_failure = f"{type(error).__name__}: {error}"
            status = {"status": "error", "error": clip_failure}
        status["seconds"] = round(time.monotonic() - clip_started, 1)
        Path(args.clips).mkdir(parents=True, exist_ok=True)
        (Path(args.clips) / f"clip-status-{args.clip_policy}.json").write_text(
            json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"[routed-stratified] clips: {status}", flush=True)
        if eval_logger is not None:
            eval_logger.finish()
    if clip_failure is not None:
        raise SystemExit(f"clip recording failed: {clip_failure}")


if __name__ == "__main__":
    main()

__all__ = [
    "Any",
    "CTrudiMjlabRunner",
    "DEFAULT_STRATIFIED_ROWS",
    "DEPTH_POLICIES",
    "DEPTH_PROTOCOL_SOURCE_SHA256",
    "DEPTH_TASK",
    "EXPERT_ACTION_MODES",
    "OracleRouterActor",
    "OracleRouterTrainer",
    "POSTHOC_ATTRIBUTE",
    "PROTOCOL_BLOCKS",
    "Path",
    "REPO_ROOT",
    "ROUTED_STRATIFIED_PROFILE",
    "RunLogger",
    "STAIRS_DEPTH_TASK",
    "STATE_PROTOCOL_DIGEST",
    "SinglePpoActor",
    "SinglePpoTrainer",
    "_depth_schema",
    "_depth_transitions",
    "_identity_config",
    "_load_router",
    "_ppo_arm",
    "_ppo_identity",
    "_training_seed",
    "annotations",
    "argparse",
    "build_parser",
    "build_routed_mixed_env",
    "deepcopy",
    "derive_depth_protocol",
    "evaluate_depth",
    "expert_trainer",
    "hashlib",
    "json",
    "json_safe",
    "kit_naming",
    "load_ctrudi_checkpoint",
    "load_fixed_override",
    "main",
    "os",
    "parse_guided_settings",
    "protocol_digest",
    "publish_stratified_condition",
    "re",
    "record_matched_clips",
    "resolve_action_bounds",
    "run_provenance",
    "sha256",
    "stamp_depth_condition",
    "sys",
    "time",
    "torch",
    "validate_checkpoint_args",
    "validate_stratified_rows",
    "write_provenance",
]
