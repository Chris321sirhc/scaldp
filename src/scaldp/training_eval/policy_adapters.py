"""Scope: evaluation.policy_adapters; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

W4 item E2: the general downstream-policy evaluator loader (W4-measurement S7.5).

Every evaluator and recorder consumes :class:`LoadedPolicy` instead of binding to one
checkpoint layout. The registry is keyed by the contract's ``policies[arm].loader``
value -- never by an ``if/elif`` over arm names -- which is the non-foreclosure
property: a new arm is added by ONE ``policies:`` entry per the contract's admission
rule plus one loader registered here, and touches nothing else. Two loaders are real
(``ppo_rsl_rl`` wraps ``trudi.supervision.ppo.load_ppo_teacher`` and also serves the
supervisor arm; ``ctrudi`` wraps the checkpoint path ``scripts/eval_trudi_mjlab.py``
has always used); the rest are registered, fail-closed stubs that name the item that
blocks them, so a contract resolves the name and the refusal happens at load time
with the blocker stated.

Terminology boundary (Phase 1, 2026-08-23): the real ``ctrudi`` loader is a checkpoint-
family compatibility entry across legacy/current/future profiles; it is not restricted to
the canonical reverse profile. The canonical/current objective is the repaired
paper-aligned reverse-trajectory-KL profile with the seven ranked parity repairs landed 2026-08-24. The
forward-trajectory-KL profile is implemented and locally smoke-verified from the
hash-pinned archive launcher path, but has not been trained/evaluated as a campaign; it
reproduces the separately old-sampled, mean-only ``forward_kl_surrogate`` archive-forward-
cost calculation, not full mathematical forward KL, with no reported upstream-run
provenance. ``trudi_student`` loads the marked single-policy action-matching student; it
uses an oracle-routed PPO teacher action-distance reward during training, no heads/KD,
and does not require evaluator terrain labels at deployment. ``moe_teacher`` is a legacy
compatibility label for the oracle-routed PPO teacher comparison arm, not a learned MoE;
its teacher-side context may be needed during both training and evaluation.

Like ``trudi/manifests.py``, this module duplicates its ``sha256`` helper rather than
importing it from ``trudi.config`` (yaml-dependent) and keeps every ``trudi`` import
lazy, so host-side tooling can import it without the sim container's dependencies.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from torch import Tensor, device as torch_device

from scaldp.actions.bounds import normalized_action_bounds
from scaldp.checkpoints.source import sha256

# Source hashing lives in checkpoints.source; keep this export for existing callers.


@dataclass(frozen=True)
class LoadedPolicy:
    """One evaluation-ready policy, per the W4 S7.5 sketch.

    ``act`` maps ``(N, actor_obs_dim) -> (N, action_dim)`` and is deterministic under
    the declared sampler and generator. ``budget`` and ``metadata`` are carried for
    the report columns; callers never reach into ``metadata`` for control flow.

    **D28, the act-time routing context (2026-08-22).** Teacher-side oracle routing may
    need terrain-family context during both training and evaluation of the routed PPO
    comparison arm. The future action-matching student does not require terrain labels
    at deployment. The additive context fields describe this orchestration boundary; they
    do not turn the student into a deployment-time routed policy.

    Two consequences worth stating, because both are failure modes this shape removes:

    - ``act`` keeps its declared ``Callable[[Tensor], Tensor]`` type, so no existing
      caller changes and no caller has to introspect a signature to find out whether an
      arm routes. The presence of ``act_with_context`` IS that declaration.
    - A routed arm's ``act`` is :func:`refuse_unrouted_act`, not a silent route to family
      0. A mis-route produces a plausible number rather than an error, which is exactly
      what the fail-closed contract gate exists to stop.

    Only those two things are carried for teacher-side routing during training/evaluation:
    the labels, and what the labels mean. Positions,
    the terrain grid and the oracle's ``valid`` mask stay with the trainer -- ``valid``
    gates *learning*, while acting must always produce an action, which is why
    ``OracleLabelBatch.labels`` is always a real head index (``trudi/oracle.py``).
    """

    act: Callable[[Tensor], Tensor]
    actor_obs_dim: int
    action_dim: int
    control_hz: int
    arm: str  # the contract's policies: key
    checkpoint_path: str
    checkpoint_sha256: str
    sampler: str | None  # None for non-diffusion arms
    denoising_steps: int | None
    budget: dict
    metadata: dict
    # D28. Both or neither: labels without their family order are bare integers.
    act_with_context: Callable[[Tensor, Tensor], Tensor] | None = None
    """``(observation, terrain_labels) -> action``, for an arm that routes per family.

    ``terrain_labels`` is ``(num_envs,)`` long, one head index per environment, in
    ``routed_families`` order -- the same tensor ``MultiTeacherStudent.sample`` and
    ``TeacherRouter.deterministic_targets`` already take. ``None`` on an arm that does
    not route.
    """
    routed_families: tuple[str, ...] | None = None
    """What the integers in ``terrain_labels`` index, in label order.

    Required with ``act_with_context`` because the caller's family order is not the
    arm's: an evaluator's oracle orders families by its terrain grid and an arm orders
    them by its heads, so a subset or a reorder mis-routes silently without this.
    :meth:`label_of` is the translation.
    """
    act_groups: Callable[[Mapping[str, Tensor]], Tensor] | None = None

    def __post_init__(self) -> None:
        if (self.act_with_context is None) != (self.routed_families is None):
            raise ValueError(
                f"arm {self.arm!r}: act_with_context and routed_families are both set or "
                "both None -- a routing entry point without a declared label order routes "
                "on integers whose meaning nothing records"
            )
        if self.act_with_context is None:
            return
        if not callable(self.act_with_context):
            raise ValueError(f"arm {self.arm!r}: act_with_context must be callable")
        families = self.routed_families
        if isinstance(families, str) or not isinstance(families, (tuple, list)):
            raise ValueError(
                f"arm {self.arm!r}: routed_families must be a sequence of family names, "
                f"got {families!r}"
            )
        families = tuple(families)
        if not families:
            raise ValueError(
                f"arm {self.arm!r}: routed_families must name at least one family"
            )
        if not all(isinstance(family, str) and family for family in families):
            raise ValueError(
                f"arm {self.arm!r}: routed_families must be non-empty strings"
            )
        if len(set(families)) != len(families):
            # A duplicate makes label_of ambiguous, so two families would share one head.
            raise ValueError(
                f"arm {self.arm!r}: routed_families contains a duplicate: {families}"
            )
        object.__setattr__(self, "routed_families", families)

    @property
    def routes_by_terrain_family(self) -> bool:
        """Whether this arm needs teacher-side training/evaluation family labels."""
        return self.act_with_context is not None

    def label_of(self, family: str) -> int:
        """This arm's head index for a family name -- the caller's order to the arm's.

        Same method, same meaning, as on ``OracleTerrainLabels``, ``TeacherRouter`` and
        ``MultiTeacherStudent``. A family this arm has no head for raises rather than
        resolving to some other family's head.
        """
        if self.routed_families is None:
            raise ValueError(f"arm {self.arm!r} does not route by terrain family")
        if family not in self.routed_families:
            raise ValueError(
                f"arm {self.arm!r} has no head for family {family!r}; "
                f"it routes {list(self.routed_families)}"
            )
        return self.routed_families.index(family)


def refuse_unrouted_act(arm: str) -> Callable[[Tensor], Tensor]:
    """The ``act`` a routed arm carries: refuse, rather than guess a terrain family.

    The routed PPO comparison arm may use teacher-side oracle labels during training and
    evaluation; the future action-matching student's deployment remains label-free.

    A routed arm still has to fill ``act`` -- it is a required field and callers hold it
    as a plain callable. Filling it with "route everything to head 0" would turn a caller
    that ignored ``routes_by_terrain_family`` into a wrong number instead of an error, so
    it is filled with this instead.
    """

    def act(observation: Tensor) -> Tensor:
        del observation
        raise RuntimeError(
            f"arm {arm!r} routes by terrain family: call act_with_context(observation, "
            "terrain_labels) instead of act(observation). Its per-environment family "
            "labels come from the evaluator's oracle (trudi/oracle.py), mapped into this "
            "arm's order with label_of()"
        )

    return act


# A registered loader: (arm, spec, *, device, generator) -> LoadedPolicy.
PolicyLoader = Callable[..., LoadedPolicy]

LOADERS: dict[str, PolicyLoader] = {}


def register_loader(name: str) -> Callable[[PolicyLoader], PolicyLoader]:
    def decorate(function: PolicyLoader) -> PolicyLoader:
        if name in LOADERS:
            raise RuntimeError(f"loader {name!r} is already registered")
        LOADERS[name] = function
        return function

    return decorate


def _resolve_checkpoint(arm: str, spec: Mapping[str, Any]) -> tuple[Path, str | None]:
    """Checkpoint path and declared hash from a spec, accepting both live shapes.

    Either a path string (the draft contract's ``policies:`` shape) or the
    ``artifacts.json`` specialist-entry shape ``{"checkpoint": {"path": ..., "sha256": ...}}``.
    Anything else is refused rather than guessed at.
    """
    checkpoint = spec.get("checkpoint")
    if isinstance(checkpoint, Mapping):
        path_value = checkpoint.get("path")
        expected = checkpoint.get("sha256")
    else:
        path_value = checkpoint
        expected = spec.get("sha256")
    if not isinstance(path_value, str) or not path_value:
        raise ValueError(
            f"arm {arm!r}: spec['checkpoint'] must be a path string or a mapping with "
            f"'path' (the artifacts.json specialist-entry shape); got {checkpoint!r}"
        )
    return Path(path_value), expected if isinstance(expected, str) else None


def _verified_checkpoint(arm: str, spec: Mapping[str, Any]) -> tuple[Path, str]:
    """Existence + optional declared-hash verification, manifest-style: refuse, don't guess."""
    path, expected = _resolve_checkpoint(arm, spec)
    if not path.is_file():
        raise FileNotFoundError(f"arm {arm!r}: no checkpoint at {path}")
    digest = sha256(path)
    if expected is not None and expected != digest:
        raise ValueError(
            f"arm {arm!r}: SHA-256 mismatch for {path}: {digest} (expected {expected})"
        )
    return path, digest


def _spec_control_hz(spec: Mapping[str, Any], metadata: dict[str, Any]) -> int:
    """Control rate from the spec when declared, else the 50 Hz contract default.

    artifacts.json carries it as ``control_frequency_hz``; the value actually used is
    always recorded in metadata so a report can say where it came from.
    """
    for key in ("control_hz", "control_frequency_hz"):
        if key in spec:
            metadata["control_hz_source"] = f"spec.{key}"
            return int(spec[key])
    metadata["control_hz_source"] = (
        "default 50 (artifacts.json contract.control_frequency_hz)"
    )
    return 50


def _gate_against_contract(
    arm: str, policy: LoadedPolicy, contract: Mapping[str, Any]
) -> None:
    """The general S7.5 rule: assert dims and rate against ``protocol.contract``.

    Fail closed: a contract without a ``protocol.contract`` block does not gate
    anything and is therefore refused. The teachers' own 285 -> 29 check is one
    instance of this rule, kept where it is; this gate is what every arm passes.
    """
    protocol = contract.get("protocol") if isinstance(contract, Mapping) else None
    declared = protocol.get("contract") if isinstance(protocol, Mapping) else None
    if not isinstance(declared, Mapping):
        raise ValueError(
            f"arm {arm!r}: contract carries no protocol.contract block, so the gate "
            "cannot run; refusing to load ungated"
        )
    mismatches = []
    for field_name, key in (
        ("actor_obs_dim", "actor_obs"),
        ("action_dim", "action"),
        ("control_hz", "control_hz"),
    ):
        # R9 retained: getattr only in _gate_against_contract. Read only the finite actor contract
        # attribute roster for this fail-closed gate. Never guess an unknown source contract, start
        # training, or import offline analysis.
        actual = getattr(policy, field_name)
        if key not in declared:
            mismatches.append(f"contract is missing {key}")
            continue
        expected = int(declared[key])
        if int(actual) != expected:
            mismatches.append(f"{field_name} {actual} != contract {key} {expected}")
    if mismatches:
        raise ValueError(
            f"arm {arm!r} violates protocol.contract: " + "; ".join(mismatches)
        )


def load_policy(
    arm: str,
    spec: Mapping[str, Any],
    *,
    device: str | torch_device,
    generator: Any = None,
    contract: Mapping[str, Any] | None = None,
) -> LoadedPolicy:
    """Resolve ``spec['loader']`` through the registry and return a gated LoadedPolicy.

    An unknown or missing loader name is a ValueError listing the registered names --
    fail closed. When ``contract`` is passed (the draft eval contract dict), the
    loaded policy's ``actor_obs_dim``/``action_dim``/``control_hz`` are gated against
    ``contract['protocol']['contract']`` before it is returned.
    """
    loader_name = spec.get("loader") if isinstance(spec, Mapping) else None
    if not isinstance(loader_name, str) or not loader_name:
        raise ValueError(
            f"arm {arm!r} does not name a loader (spec['loader']); "
            f"registered loaders: {sorted(LOADERS)}"
        )
    if loader_name not in LOADERS:
        raise ValueError(
            f"arm {arm!r} names unknown loader {loader_name!r}; "
            f"registered loaders: {sorted(LOADERS)}"
        )
    policy = LOADERS[loader_name](arm, spec, device=device, generator=generator)
    if contract is not None:
        _gate_against_contract(arm, policy, contract)
    return policy


@register_loader("go2_depth_ppo")
@register_loader("go2_depth_dagger")
def _load_depth_rsl(arm, spec, *, device, generator=None):
    return load_go2_depth_policy(
        arm, spec, device=device, algorithm=spec["loader"], generator=generator
    )


def load_go2_depth_policy(arm, spec, *, device, algorithm, generator=None):
    """Build the grouped LoadedPolicy used by depth arms in the registry."""
    from scaldp.checkpoints.depth import depth_policy_schema
    from scaldp.inference.adapters.depth import load_depth_model

    path, expected = _resolve_checkpoint(arm, spec)
    task_id = spec.get("task_id")
    from scaldp.checkpoints.depth import depth_policy_schema_version

    if (
        task_id
        not in {"Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"}
        or depth_policy_schema_version(spec.get("depth_schema"), task_id) is None
    ):
        raise ValueError(
            f"arm {arm!r} has no complete Go2 depth observation/action schema"
        )
    if (
        type(spec.get("control_frequency_hz")) is not int
        or spec["control_frequency_hz"] != 50
    ):
        raise ValueError(f"arm {arm!r} requires the pinned 50 Hz depth control rate")
    act, digest, metadata = load_depth_model(
        path, expected, spec["depth_schema"], algorithm, torch_device(device), generator
    )
    import logging

    logging.getLogger("scaldp.training_eval.depth_adapters").info(
        "loaded %s observation groups actor=(N,47) camera=(N,1,58,87)", algorithm
    )
    if algorithm == "go2_depth_trudi":
        from scaldp.actions.bounds import normalized_action_bounds

        if "action_bounds" not in spec or normalized_action_bounds(
            spec["action_bounds"]
        ) != normalized_action_bounds(metadata["action_bounds"]):
            raise ValueError(
                f"arm {arm!r} action bounds differ from the guided depth checkpoint"
            )

    def flat_act(_observation):
        raise RuntimeError(
            f"arm {arm!r} requires grouped actor and camera observations"
        )

    return LoadedPolicy(
        flat_act,
        47,
        12,
        50,
        arm,
        str(path),
        digest,
        metadata.get("sampler"),
        metadata.get("denoising_steps"),
        dict(spec.get("budget") or {}),
        metadata,
        act_groups=act,
    )


def load_ctrudi_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch_device,
    *,
    num_envs: int = 1,
) -> tuple[Any, dict[str, Any]]:
    """Load a legacy-``ctrudi`` Base TruDi checkpoint payload into an evaluation-ready trainer.

    This is the loading path ``scripts/eval_trudi_mjlab.py`` has always used, extracted
    (W4 E2) so the script and the registry's ``ctrudi`` loader share one
    implementation: no optimizer/storage state is restored and the checkpoint's
    captured RNG is not, so evaluation is reproducible from the protocol seeds rather
    than the training-time state.
    """
    from scaldp.trainers.base import create_base_trainer_from_checkpoint
    from scaldp.checkpoints.io import (
        load_checkpoint,
    )

    payload = load_checkpoint(checkpoint_path, map_location=device)
    trainer, payload = create_base_trainer_from_checkpoint(
        payload, num_envs, device, restore_rng=False, load_training_state=False
    )
    return trainer, payload


@register_loader("ppo_rsl_rl")
def _load_ppo_rsl_rl(
    arm: str,
    spec: Mapping[str, Any],
    *,
    device: str | torch_device,
    generator: Any = None,
) -> LoadedPolicy:
    """RSL-RL / bare state dict / safe_rl PPO actor via trudi.supervision.ppo.load_ppo_teacher.

    Also serves the supervisor arm: the draft contract gives both arms
    ``loader: ppo_rsl_rl`` (verified in artifacts.json's ``loading`` block).
    """
    import torch

    from scaldp.supervision.ppo import load_ppo_teacher
    from scaldp.tasks import teacher_contract_for_task

    resolved_device = torch_device(device)
    path, digest = _verified_checkpoint(arm, spec)
    task_id = spec.get("task_id_as_trained") or spec.get("task_id")
    # The teacher's own gate. An explicit `expected_contract` wins, as it always
    # did. Otherwise the task id's robot decides (H-E27 Phase C):
    # `get_robot_spec(get_task_spec(task_id).robot).teacher_contract`, via
    # trudi.tasks.teacher_contract_for_task -- Ant-Flat is 48->8. A spec that
    # names no task id keeps today's G1 default (285->29). A malformed
    # declaration refuses here rather than loading ungated.
    declared = spec.get("expected_contract")
    if declared is None:
        expected_contract = (
            teacher_contract_for_task(str(task_id)) if task_id is not None else None
        )
    else:
        try:
            expected_contract = tuple(int(value) for value in declared)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"arm {arm!r}: expected_contract must be an (observation_dim, "
                f"action_dim) pair of integers; got {declared!r}"
            ) from error
        if len(expected_contract) != 2:
            raise ValueError(
                f"arm {arm!r}: expected_contract must be an (observation_dim, "
                f"action_dim) pair of integers; got {declared!r}"
            )
    teacher = load_ppo_teacher(
        path, device=str(resolved_device), expected_contract=expected_contract
    )
    metadata: dict[str, Any] = {"loader": "ppo_rsl_rl"}
    control_hz = _spec_control_hz(spec, metadata)
    if task_id is not None:
        metadata["task_id_as_trained"] = str(task_id)

    def act(observation: Tensor) -> Tensor:
        # The frozen teacher's forward IS the deterministic mean action; the generator
        # has nothing to sample for this arm.
        with torch.no_grad():
            return teacher(observation)

    return LoadedPolicy(
        act=act,
        actor_obs_dim=int(teacher.observation_dim),
        action_dim=int(teacher.action_dim),
        control_hz=control_hz,
        arm=arm,
        checkpoint_path=str(path),
        checkpoint_sha256=digest,
        sampler=None,
        denoising_steps=None,
        budget=dict(spec.get("budget") or {}),
        metadata=metadata,
    )


@register_loader("ctrudi")
def _load_ctrudi(
    arm: str,
    spec: Mapping[str, Any],
    *,
    device: str | torch_device,
    generator: Any = None,
) -> LoadedPolicy:
    """Legacy-``ctrudi`` Base TruDi checkpoint via the extracted loading path."""
    if spec.get("task_id") in {
        "Unitree-Go2-Rough-G1Cmd-Depth",
        "Unitree-Go2-Stairs-G1Cmd-Depth",
    }:
        return load_go2_depth_policy(
            arm, spec, device=device, algorithm="go2_depth_trudi", generator=generator
        )
    import torch

    resolved_device = torch_device(device)
    path, digest = _verified_checkpoint(arm, spec)
    from scaldp.inference.loading import load_base_checkpoint

    trainer, payload = load_base_checkpoint(path, resolved_device, historical=True)
    config = payload["resolved_config"]
    contract = config.get("contract") or {}
    if "control_frequency_hz" not in contract:
        raise ValueError(
            f"arm {arm!r}: C-TruDi checkpoint config carries no "
            "contract.control_frequency_hz, so the control rate cannot be gated"
        )
    sampler = spec.get("sampler") or config.get("evaluation", {}).get("sampler", "ode")
    steps = config.get("diffusion", {}).get("steps")
    if generator is None:
        # Same default the script uses: the checkpoint's own deployment seed, so the
        # sampler's noise source is reproducible without the caller supplying one.
        generator = torch.Generator(device=resolved_device).manual_seed(
            int(config.get("diffusion", {}).get("deployment_seed", 0))
        )
    metadata: dict[str, Any] = {
        "loader": "ctrudi",
        "training_task_id": str(config.get("task_id")),
        "requested_task_id": str(spec.get("task_id"))
        if spec.get("task_id") is not None
        else None,
        "global_transitions": int(payload.get("global_transitions", 0)),
        "control_hz_source": "resolved_config.contract.control_frequency_hz",
    }
    format_version = int(payload.get("format_version", 1))
    metadata.update(
        {
            "profile": str(
                payload.get("profile") or f"legacy_reverse_v{format_version}"
            ),
            "checkpoint_format": format_version,
            "checkpoint_sha256": digest,
            "evaluation_only": format_version in {1, 2},
            "sampler": str(sampler),
        }
    )
    # W-0f 5.5 -- the guard that closes the "scaled checkpoint tabulated as canonical
    # v3" hazard. `validate_base_checkpoint_payload` keys on the profile string and
    # can never distinguish them, so the eval arm opts in explicitly here: a benchmark
    # cell that says nothing about bounds refuses a scaled policy, and a scaled result
    # can never be silently tabulated on the canonical axis. `act` needs no change --
    # `sample()` already returns the scaled action.
    # W-0g: either shape compares through the same normaliser, so an arm spec that
    # says nothing still refuses a per-joint policy exactly as it refuses a scaled one.
    bounds = (config.get("diffusion") or {}).get("action_bounds", 1.0)
    expected = spec.get("action_bounds", 1.0)
    if normalized_action_bounds(bounds) != normalized_action_bounds(expected):
        raise ValueError(
            f"arm {arm!r}: checkpoint action_bounds {bounds} but arm spec declares {expected}"
        )
    metadata["action_bounds"] = (
        dict(bounds) if isinstance(bounds, Mapping) else float(bounds)
    )

    def act(observation: Tensor) -> Tensor:
        with torch.no_grad():
            return trainer.actor.sample(
                trainer.actor_normalizer(observation),
                sampler=sampler,
                generator=generator,
            )

    return LoadedPolicy(
        act=act,
        actor_obs_dim=int(contract["actor_observation_dim"]),
        action_dim=int(contract["action_dim"]),
        control_hz=int(contract["control_frequency_hz"]),
        arm=arm,
        checkpoint_path=str(path),
        checkpoint_sha256=digest,
        sampler=str(sampler),
        denoising_steps=int(steps) if steps is not None else None,
        budget=dict(spec.get("budget") or {}),
        metadata=metadata,
    )


@register_loader("trudi_gaussian")
def _load_trudi_gaussian(
    arm: str,
    spec: Mapping[str, Any],
    *,
    device: str | torch_device,
    generator: Any = None,
) -> LoadedPolicy:
    """Gaussian student checkpoint (profile ``gaussian_reverse_base``) via the same
    actor-only loading path, whose actor samples the tanh-Gaussian policy.

    The ctrudi loader's guards apply here one for one -- contract gate, bounds
    agreement, resolved-config provenance -- minus the denoising-step metadata,
    which has no meaning for this policy class (H-E70).
    """
    import torch

    resolved_device = torch_device(device)
    path, digest = _verified_checkpoint(arm, spec)
    from scaldp.inference.loading import load_base_checkpoint

    trainer, payload = load_base_checkpoint(path, resolved_device, historical=True)
    config = payload["resolved_config"]
    if config.get("algorithm_profile") != "gaussian_reverse_base":
        raise ValueError(
            f"arm {arm!r}: loader trudi_gaussian refuses profile "
            f"{config.get('algorithm_profile')!r}"
        )
    contract = config.get("contract") or {}
    if "control_frequency_hz" not in contract:
        raise ValueError(
            f"arm {arm!r}: Gaussian checkpoint config carries no "
            "contract.control_frequency_hz, so the control rate cannot be gated"
        )
    sampler = spec.get("sampler") or config.get("evaluation", {}).get("sampler", "ode")
    if generator is None:
        generator = torch.Generator(device=resolved_device).manual_seed(
            int(config.get("diffusion", {}).get("deployment_seed", 0))
        )
    metadata: dict[str, Any] = {
        "loader": "trudi_gaussian",
        "training_task_id": str(config.get("task_id")),
        "requested_task_id": str(spec.get("task_id"))
        if spec.get("task_id") is not None
        else None,
        "global_transitions": int(payload.get("global_transitions", 0)),
        "control_hz_source": "resolved_config.contract.control_frequency_hz",
    }
    format_version = int(payload.get("format_version", 5))
    metadata.update(
        {
            "profile": str(payload.get("profile")),
            "checkpoint_format": format_version,
            "checkpoint_sha256": digest,
            "evaluation_only": False,
            "sampler": str(sampler),
        }
    )
    bounds = (config.get("diffusion") or {}).get("action_bounds", 1.0)
    expected = spec.get("action_bounds", 1.0)
    if normalized_action_bounds(bounds) != normalized_action_bounds(expected):
        raise ValueError(
            f"arm {arm!r}: checkpoint action_bounds {bounds} but arm spec declares {expected}"
        )
    metadata["action_bounds"] = (
        dict(bounds) if isinstance(bounds, Mapping) else float(bounds)
    )

    def act(observation: Tensor) -> Tensor:
        with torch.no_grad():
            return trainer.actor.sample(
                trainer.actor_normalizer(observation),
                sampler=sampler,
                generator=generator,
            )

    return LoadedPolicy(
        act=act,
        actor_obs_dim=int(contract["actor_observation_dim"]),
        action_dim=int(contract["action_dim"]),
        control_hz=int(contract["control_frequency_hz"]),
        arm=arm,
        checkpoint_path=str(path),
        checkpoint_sha256=digest,
        sampler=str(sampler),
        denoising_steps=None,
        budget=dict(spec.get("budget") or {}),
        metadata=metadata,
    )


@register_loader("trudi_student")
def _load_trudi_student(
    arm: str,
    spec: Mapping[str, Any],
    *,
    device: str | torch_device,
    generator: Any = None,
) -> LoadedPolicy:
    # Keep the old no-artifact diagnostic for callers that only probe the registry. A
    # supplied checkpoint takes the real, fail-closed marked loading path below.
    if "checkpoint" not in spec:
        raise NotImplementedError(
            f"arm {arm!r} (trudi_student): reserved for the future single-policy "
            "action-matching student; no artifact exists yet and its loader/evaluator is not "
            "implemented. The design uses a training-time oracle-routed PPO teacher "
            "action-distance reward, no per-teacher heads/KD, and does not require evaluator "
            "terrain labels at deployment"
        )
    import torch

    from scaldp.inference.loading import load_action_matching_actor_checkpoint

    resolved_device = torch_device(device)
    path, digest = _verified_checkpoint(arm, spec)
    trainer, payload = load_action_matching_actor_checkpoint(path, resolved_device)
    config = payload["resolved_config"]
    contract = config.get("contract") or {}
    if "control_frequency_hz" not in contract:
        raise ValueError(
            f"arm {arm!r}: action-matching checkpoint has no control frequency"
        )
    sampler = str(
        spec.get("sampler") or config.get("evaluation", {}).get("sampler", "ode")
    )
    steps = int(config.get("diffusion", {}).get("steps", 0))
    if generator is None:
        generator = torch.Generator(device=resolved_device).manual_seed(
            int(config.get("diffusion", {}).get("deployment_seed", 0))
        )
    metadata = dict(payload.get("metadata") or {})
    metadata.update(
        {
            "loader": "trudi_student",
            "checkpoint_sha256": digest,
            "checkpoint_format": int(payload.get("format_version", 0)),
            "profile": str(payload.get("profile")),
            "training_mode": payload.get("training_mode"),
            "objective": payload.get("objective"),
            "evaluation_labels_required": False,
            "sampler": sampler,
        }
    )

    def act(observation: Tensor) -> Tensor:
        with torch.no_grad():
            return trainer.actor.sample(
                trainer.actor_normalizer(observation),
                sampler=sampler,
                generator=generator,
            )

    return LoadedPolicy(
        act=act,
        actor_obs_dim=int(contract["actor_observation_dim"]),
        action_dim=int(contract["action_dim"]),
        control_hz=int(contract["control_frequency_hz"]),
        arm=arm,
        checkpoint_path=str(path),
        checkpoint_sha256=digest,
        sampler=sampler,
        denoising_steps=steps,
        budget=dict(spec.get("budget") or {}),
        metadata=metadata,
    )


@register_loader("moe_teacher")
def _load_moe_teacher(
    arm: str,
    spec: Mapping[str, Any],
    *,
    device: str | torch_device,
    generator: Any = None,
) -> LoadedPolicy:
    raise NotImplementedError(
        f"arm {arm!r} (moe_teacher): legacy compatibility label for the oracle-routed PPO "
        "teacher comparison arm, not a learned MoE. Its teacher-side context may be needed "
        "during both training and evaluation; the loader/evaluator body is not implemented"
    )


@register_loader("dppo")
def _load_dppo(
    arm: str,
    spec: Mapping[str, Any],
    *,
    device: str | torch_device,
    generator: Any = None,
) -> LoadedPolicy:
    raise NotImplementedError(
        f"arm {arm!r} (dppo): blocked by W1 item I8 -- trudi/trainers/dppo.py is a correctness "
        "smoke only; no D-PPO production trainer or checkpoint format exists"
    )


@register_loader("lerobot_bc")
def _load_lerobot_bc(
    arm: str,
    spec: Mapping[str, Any],
    *,
    device: str | torch_device,
    generator: Any = None,
) -> LoadedPolicy:
    raise NotImplementedError(
        f"arm {arm!r} (lerobot_bc): blocked by W1 item I9 and D7 -- the BC arm's "
        "observation contract is undecided (D7) and the two-container torch-pin "
        "bridge is not pinned, so no checkpoint format can be declared loadable"
    )


__all__ = [
    "Any",
    "Callable",
    "LOADERS",
    "LoadedPolicy",
    "Mapping",
    "Path",
    "PolicyLoader",
    "Tensor",
    "_gate_against_contract",
    "_load_ctrudi",
    "_load_depth_rsl",
    "_load_dppo",
    "_load_lerobot_bc",
    "_load_moe_teacher",
    "_load_ppo_rsl_rl",
    "_load_trudi_gaussian",
    "_load_trudi_student",
    "_resolve_checkpoint",
    "_spec_control_hz",
    "_verified_checkpoint",
    "dataclass",
    "hashlib",
    "load_ctrudi_checkpoint",
    "load_go2_depth_policy",
    "load_policy",
    "normalized_action_bounds",
    "refuse_unrouted_act",
    "register_loader",
    "sha256",
    "torch_device",
]
