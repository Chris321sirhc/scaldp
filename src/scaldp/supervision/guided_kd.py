"""Scope: Teacher admission, resolved smoothing and Candidate A KD integration.
Inherits: config supplies immutable settings; denoising_targets owns target algebra; actors own schedule and score; PPO/depth loaders own teacher reconstruction.
Non-goals: No trainer orchestration, environment/reward identity definitions or logging lifecycle.
Shapes: Features (B,O), teacher means (B,A), validity/violation (B,) to scalar loss and metrics.
Dtype/device: Tensor math retains input dtype/device; loaders honor their requested device.
RNG: KD owns a separately seeded generator; lambda-zero constructs none and makes no collection queries.
Gradients: Teacher targets and validity gates stay stopped; score/student loss remains differentiable.
State identity: File relocation adds no registered modules, buffers or parameter nesting.
Configuration: Existing validated options and refusal behavior remain; no RS-F1 support.

Candidate A (H-E21): noisy-time expert distillation inside the Base TruDi update.

The reviewed pure core is `trudi.supervision.denoising_targets` (hub maths plan section 12.3,
A1-A5). This module wires it to the Base trainer and runner, exactly as the five
2026-09-23 ADRs define it:

* The schedule stays live. Each update snapshots the per-step, per-dimension ``eta``
  from the current actor and detaches it, so the KD gradient reaches the score
  network ``psi`` only (never ``raw_friction`` or the two duals). ``snapshot_schedule``
  fails closed when learned friction leaves the A1 margins.
* The teacher target passes gate G (`TeacherGate`) before any target arithmetic:
  observation contract, action dimension with joint order and units, finite values,
  and routing to the correct terrain teacher.
* ``p_r`` is uniform, ``ell_A`` is averaged per sample over the full minibatch, and the
  KD term enters only the non-violating branch of Eq. 19 (U4), gated by the stopped
  trust-region mask of the same chain (U1).
* KD randomness (timestep, teacher smoothing, forward-chain noise) comes from its own
  generator. It never draws from the global stream the Base chain, the minibatch
  permutation and the soft target use.

``lambda == 0`` builds no `GuidedKdLoss` and no teacher columns: Base TruDi bit for bit.
The zero-KD arm still gets the non-KD diagnostics and the evaluation-time teacher
distance, neither of which touches training numerics or the training RNG.

"""

from __future__ import annotations


import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from scaldp.supervision.denoising_targets import (
    DenoisingSchedule,
    denoising_losses,
    make_denoising_targets,
    projected_teacher_latent,
    snapshot_schedule,
)
from scaldp.config_guided import (
    BLOCK,
    GuidedKdSettings,
    TeacherSpec,
    parse_guided_settings,
)
from scaldp.supervision.manifests import sha256


def resolve_depth_am_config(config, repo_root):
    """Pin AM experts before run identity is persisted, so resume sees the same config."""
    from scaldp.config_guided import parse_depth_am_teacher_settings
    from scaldp.supervision.manifests import (
        load_teacher_records,
        student_family_records,
        verify_record,
    )

    settings = parse_depth_am_teacher_settings(config)
    root = Path(repo_root)
    records = student_family_records(
        load_teacher_records(
            root / settings.routing.manifest, require_all_families=False
        )
    )
    experts = {
        family: {
            "path": str(verify_record(records[family], root).resolve()),
            "sha256": records[family].sha256,
            "task_id": records[family].task_id,
        }
        for family in settings.routing.families
    }
    teacher = config["action_matching"]["teacher"]
    if teacher.get("experts") is not None and teacher["experts"] != experts:
        raise ValueError("action-matching experts disagree with the teacher manifest")
    teacher["experts"] = experts
    return experts


def load_depth_am_gate(config, repo_root, *, device):
    """Load the pinned AM experts through the same input/action gate as KD."""
    from scaldp.config_guided import parse_depth_am_teacher_settings

    resolve_depth_am_config(config, repo_root)
    settings = parse_depth_am_teacher_settings(config)
    return TeacherGate(
        settings,
        task_id=config["task_id"],
        terrain_family="mixed",
        teacher_observation_dim=int(config["contract"]["teacher_observation_dim"]),
        device=device,
    )


class TeacherGateError(RuntimeError):
    """Gate G refused a teacher target. Training stops: G fails closed (CA2)."""


# --------------------------------------------------------------------------------------
# Teacher loading and config resolution (launcher side)
# --------------------------------------------------------------------------------------


def teacher_action_std(path: str | Path) -> list[float]:
    """The PPO teacher's learned per-joint action std, read from the checkpoint.

    rsl_rl stores either ``std`` / ``distribution.std_param`` (scalar std type) or a
    ``log_std`` parameter. Anything else refuses: sigma_E's heuristic needs the real
    learned value, not a default.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = saved.get("actor_state_dict") or saved.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError(f"unknown PPO checkpoint layout: {sorted(saved)}")
    for key in ("distribution.std_param", "std", "actor.std"):
        if key in state:
            values = state[key].detach().float().reshape(-1)
            break
    else:
        for key in ("distribution.log_std_param", "log_std", "actor.log_std"):
            if key in state:
                values = state[key].detach().float().reshape(-1).exp()
                break
        else:
            raise ValueError("PPO checkpoint carries no learned action std")
    if not bool(torch.isfinite(values).all()) or bool((values <= 0).any()):
        raise ValueError("PPO teacher std must be finite and positive")
    return [float(value) for value in values.tolist()]


def _teacher_std_centre(
    path: str | Path,
    action_dim: int,
    config: Mapping[str, Any],
    rule: str,
    *,
    stds: list[float] | None = None,
) -> dict[str, Any]:
    """sigma_E's heuristic for one teacher: mean_j std_j / c_j (ADR 2026-09-23)."""
    stds = teacher_action_std(path) if stds is None else stds
    if len(stds) != action_dim:
        raise ValueError("teacher std width differs from the action dimension")
    bounds = (config.get("diffusion") or {}).get("action_bounds")
    half = (
        list(bounds["c"])
        if isinstance(bounds, Mapping) and "c" in bounds
        else [1.0] * len(stds)
    )
    value = sum(std / float(c) for std, c in zip(stds, half, strict=True)) / len(stds)
    return {
        "value": float(value),
        "rule": rule,
        "label": "heuristic, not the teacher's stochastic law (ADR 2026-09-23)",
        "teacher_std": stds,
        "action_half_range": [float(c) for c in half],
    }


def _resolve_routed(
    config: dict[str, Any], settings: GuidedKdSettings, repo_root: str | Path | None
) -> dict[str, Any]:
    """Resolve a routed block: one manifest record per family, sha256-verified (H-E41).

    Writes ``teacher.experts`` (path, sha256, task id per family, in label order) and,
    for the ``teacher_std_centre`` rule, one sigma_E per family, into the block. On the
    Gaussian profile (H-E70) it additionally writes ``teacher.teacher_sigma_latent``:
    per-family per-joint teacher action std in latent units, sigma^x_j = sigma_E,k,j /
    c_j, read from each expert checkpoint by `teacher_action_std` -- the teacher's
    actual per-joint law, NOT the smoothing heuristic (package-1 review D2). The
    diffusion arm's block stays untouched.
    """
    from scaldp.supervision.manifests import (
        load_teacher_records,
        student_family_records,
        verify_record,
    )

    routing = settings.routing
    assert routing is not None
    root = Path(repo_root) if repo_root is not None else Path.cwd()
    records = student_family_records(
        load_teacher_records(root / routing.manifest, require_all_families=False)
    )
    missing = [family for family in routing.families if family not in records]
    if missing:
        raise ValueError(
            f"teacher manifest {routing.manifest} has no expert for {missing}"
        )
    block = config[BLOCK]
    teacher = block["teacher"]
    experts: dict[str, dict[str, str]] = {}
    for family in routing.families:
        record = records[family]
        path = verify_record(
            record, root
        )  # refuses a missing file or a sha256 mismatch
        experts[family] = {
            "path": str(path.resolve()),
            "sha256": record.sha256,
            "task_id": record.task_id,
        }
    given = teacher.get("experts")
    if (
        given is not None
        and {name: dict(entry) for name, entry in given.items()} != experts
    ):
        raise ValueError("teacher.experts disagrees with the teacher manifest")
    teacher["experts"] = experts
    record: dict[str, Any] = {
        "teacher": {"manifest": routing.manifest, "experts": experts}
    }
    teacher_stds = {}

    def resolved_stds(family):
        # Resolution-local cache preserves admission/error order and reads each
        # checkpoint's std once even when Gaussian KD also needs its joint law.
        if family not in teacher_stds:
            teacher_stds[family] = teacher_action_std(experts[family]["path"])
        return list(teacher_stds[family])

    if settings.smoothing_rule is not None:
        sources = {
            family: _teacher_std_centre(
                experts[family]["path"],
                settings.teacher.action_dim,
                config,
                settings.smoothing_rule,
                stds=resolved_stds(family),
            )
            for family in routing.families
        }
        block["smoothing_std"] = {
            family: source["value"] for family, source in sources.items()
        }
        block["smoothing_std_source"] = {
            "rule": settings.smoothing_rule,
            "label": "heuristic, not the teacher's stochastic law (ADR 2026-09-23); one value per expert",
            "per_family": {
                family: {
                    key: value
                    for key, value in source.items()
                    if key not in ("value", "rule", "label")
                }
                for family, source in sources.items()
            },
        }
        record["smoothing_std"] = dict(block["smoothing_std"])
    if config.get("algorithm_profile") == "gaussian_reverse_base":
        # The consumed sigma table: per joint from the checkpoint, mapped once
        # into latent units by the action box's half range.
        bounds = (config.get("diffusion") or {}).get("action_bounds")
        half = (
            [float(value) for value in bounds["c"]]
            if isinstance(bounds, Mapping) and "c" in bounds
            else [1.0] * settings.teacher.action_dim
        )
        if len(half) != settings.teacher.action_dim:
            raise ValueError(
                "diffusion.action_bounds.c width differs from the action dimension"
            )
        latent_table: dict[str, list[float]] = {}
        source: dict[str, dict[str, list[float]]] = {}
        for family in routing.families:
            stds = resolved_stds(family)
            if len(stds) != settings.teacher.action_dim:
                raise ValueError("teacher std width differs from the action dimension")
            source[family] = {"teacher_std": stds, "action_half_range": half}
            latent_table[family] = [
                value / float(c) for value, c in zip(stds, half, strict=True)
            ]
        teacher["teacher_sigma_latent"] = latent_table
        teacher["teacher_sigma_latent_source"] = {
            "rule": "teacher_action_std / c (H-E70: the teacher's actual per-joint law, "
            "not the smoothing heuristic)",
            "per_family": source,
        }
        record["teacher_sigma_latent"] = dict(latent_table)
    parse_guided_settings(config)
    return record


def resolve_guided_config(
    config: dict[str, Any],
    teacher_path: str | Path | None,
    repo_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Pin the teacher file and resolve sigma_E's rule into a number, in place.

    Called by the launcher before the trainer exists. Writes the teacher's resolved
    path and sha256 into the block (a given sha256 must match the file), and replaces
    ``smoothing_std: teacher_std_centre`` with its value, recording the rule and the
    per-joint std it came from under ``smoothing_std_source``. Returns the resolution
    record, or None when the run has no guided block.

    A routed block (H-E41) resolves every expert from its manifest under ``repo_root``
    instead, and refuses ``--teacher``.
    """
    settings = parse_guided_settings(config)
    if settings is None:
        if teacher_path is not None:
            raise ValueError(f"--teacher needs a {BLOCK} block in the config")
        return None
    # Inactive, teacher-free runs keep a declared but unused block out of every
    # teacher path. In particular, do not resolve a routed manifest or stat/hash
    # an optional checkpoint for a zero-KD mixed geometry run.
    teacher_free_mixed = (
        config.get("task_id") == "Unitree-Go2-Rough-G1Cmd-Depth"
        and "families" in (config.get("terrain") or {})
        and (config.get("contract") or {}).get("teacher_kind") not in {"scan_actor", "fwdscan_actor"}
    )
    if teacher_free_mixed:
        if settings.active:
            raise ValueError(
                "teacher-free mixed depth does not support active guided_distillation"
            )
        if (
            settings.teacher_action_distance
            or settings.smoothing_rule is not None
            or settings.smoothing_std is not None
        ):
            raise ValueError(
                "teacher-free mixed depth cannot resolve teacher diagnostics or smoothing"
            )
        if teacher_path is not None:
            raise ValueError(
                "--teacher is unsupported when guided distillation is inactive"
            )
        return {"teacher": None}
    if settings.routing is not None:
        if teacher_path is not None:
            raise ValueError(
                "--teacher names one expert; a routed block reads its experts from teacher.manifest"
            )
        return _resolve_routed(config, settings, repo_root)
    block = config[BLOCK]
    teacher = block["teacher"]
    if teacher_path is not None:
        if teacher.get("path") not in (None, str(Path(teacher_path).resolve())):
            raise ValueError("--teacher disagrees with the config's teacher.path")
        teacher["path"] = str(Path(teacher_path).resolve())
    path = teacher.get("path")
    needs_teacher = (
        settings.active
        or settings.teacher_action_distance
        or settings.smoothing_rule is not None
    )
    if path is None:
        if needs_teacher:
            raise ValueError(f"{BLOCK} needs a teacher checkpoint (pass --teacher)")
        return {"teacher": None}
    if not Path(path).is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {path}")
    digest = sha256(path)
    if teacher.get("sha256") not in (None, digest):
        raise ValueError(
            f"teacher sha256 mismatch: config {teacher['sha256']}, file {digest}"
        )
    teacher["sha256"] = digest
    record: dict[str, Any] = {"teacher": {"path": path, "sha256": digest}}
    if settings.smoothing_rule is not None:
        source = _teacher_std_centre(
            path, settings.teacher.action_dim, config, settings.smoothing_rule
        )
        block["smoothing_std"] = source["value"]
        block["smoothing_std_source"] = {
            key: value for key, value in source.items() if key != "value"
        }
        record["smoothing_std"] = block["smoothing_std_source"] | {
            "value": source["value"]
        }
    parse_guided_settings(config)
    return record


# --------------------------------------------------------------------------------------
# Gate G and the teacher query (runner side)
# --------------------------------------------------------------------------------------


class TeacherGate:
    """Gate G: four fail-closed checks before any target arithmetic (ADR 2026-09-23).

    1. observation contract: the teacher consumes the run's raw actor observation of
       the declared width, trained on the same task, pinned by sha256;
    2. action dimension, joint order and units: the live env action term must match
       the recorded joint order, scale and offset the teacher was trained under;
    3. finite values: every observation row and every teacher output row;
    4. routing: every sample routes to the teacher of its terrain family.

    Contract checks run once at construction and ``validate_environment``; the value
    and routing checks run on every sample of every query. Any failure raises
    `TeacherGateError`; nothing is masked silently.
    """

    def __init__(
        self,
        settings: GuidedKdSettings,
        *,
        task_id: str,
        terrain_family: str,
        actor_observation_dim: int | None = None,
        teacher_observation_dim: int | None = None,
        device: str | torch.device,
    ) -> None:
        spec = settings.teacher
        observation_dim = teacher_observation_dim
        if observation_dim is None:
            observation_dim = actor_observation_dim
        elif (
            actor_observation_dim is not None
            and actor_observation_dim != observation_dim
        ):
            raise TeacherGateError("gate G: conflicting teacher observation dimensions")
        if observation_dim is None:
            raise TeacherGateError(
                "gate G: teacher observation dimension is undeclared"
            )
        self.routing = settings.routing
        if self.routing is not None:
            self._init_routed(
                settings,
                actor_observation_dim=observation_dim,
                task_id=task_id,
                device=device,
            )
            return
        if spec.path is None:
            raise TeacherGateError("gate G: no teacher checkpoint")
        if spec.sha256 is None or sha256(spec.path) != spec.sha256:
            raise TeacherGateError(
                "gate G: teacher file does not match its pinned sha256"
            )
        if spec.observation_dim != observation_dim:
            raise TeacherGateError(
                f"gate G: teacher observation contract {spec.observation_dim} "
                f"!= declared raw teacher observation {observation_dim}"
            )
        if spec.family != terrain_family:
            raise TeacherGateError(
                f"gate G: teacher family {spec.family!r} does not route {terrain_family!r}"
            )
        self.settings = settings
        self.spec = spec
        self.task_id = task_id
        self.family_index = 0  # one family, one teacher (Ant-Flat)
        self.families: tuple[str, ...] = (spec.family,)
        self.device = torch.device(device)
        if spec.loader == "privileged_ppo":
            from scaldp.supervision.privileged_teacher import (
                load_privileged_ppo_teacher,
            )

            self.teacher = load_privileged_ppo_teacher(
                spec.path, spec.sha256, task_id=task_id, device=self.device
            )
            self._verify_privileged_stamp(spec)
        elif spec.loader == "go2_depth_ppo":
            from scaldp.supervision.depth_teacher import load_depth_ppo_teacher

            self.teacher = load_depth_ppo_teacher(
                spec.path, spec.sha256, task_id=task_id, device=self.device
            )
        else:
            from scaldp.supervision.ppo import load_ppo_teacher

            # load_ppo_teacher refuses a checkpoint whose own weight shapes disagree.
            self.teacher = load_ppo_teacher(
                spec.path,
                str(self.device),
                expected_contract=(spec.observation_dim, spec.action_dim),
            )
        self.teacher_normalization = getattr(self.teacher, "normalization", None)
        self.environment_contract: dict[str, Any] | None = None

    def _init_routed(
        self,
        settings: GuidedKdSettings,
        *,
        actor_observation_dim: int,
        task_id: str,
        device: str | torch.device,
    ) -> None:
        """Check 1 per expert: pinned file, and a contract equal to the run's (H-E41)."""
        from scaldp.tasks import teacher_contract_for_task
        from scaldp.supervision.ppo import load_ppo_teacher

        spec = settings.teacher
        routing = settings.routing
        assert routing is not None
        if not routing.experts:
            raise TeacherGateError(
                "gate G: routed experts are unresolved; resolve_guided_config must run first"
            )
        if tuple(expert.family for expert in routing.experts) != routing.families:
            raise TeacherGateError("gate G: routed experts are not in the label order")
        if spec.observation_dim != actor_observation_dim:
            raise TeacherGateError(
                f"gate G: teacher observation contract {spec.observation_dim} "
                f"!= actor raw observation {actor_observation_dim}"
            )
        self.settings = settings
        self.spec = spec
        self.task_id = task_id
        self.families = routing.families
        self.device = torch.device(device)
        experts = []
        for expert in routing.experts:
            if sha256(expert.path) != expert.sha256:
                raise TeacherGateError(
                    f"gate G: {expert.family} expert does not match its pinned sha256"
                )
            contract = teacher_contract_for_task(expert.task_id)
            if tuple(contract) != (spec.observation_dim, spec.action_dim):
                raise TeacherGateError(
                    f"gate G: {expert.family} expert task {expert.task_id} has contract {tuple(contract)}, "
                    f"the run declares {(spec.observation_dim, spec.action_dim)}"
                )
            experts.append(
                load_ppo_teacher(
                    expert.path,
                    str(self.device),
                    expected_contract=(spec.observation_dim, spec.action_dim),
                )
            )
        self.experts = nn.ModuleList(experts)
        self.environment_contract = None

    def validate_routing(self, oracle_families: Sequence[str]) -> None:
        """Check 4's mapping: label i must mean the same family to the oracle and the gate."""
        if tuple(oracle_families) != tuple(self.families):
            raise TeacherGateError(
                f"gate G: the oracle labels families {list(oracle_families)}, "
                f"the experts are loaded as {list(self.families)}"
            )

    def validate_environment(self, env: Any) -> dict[str, Any]:
        """Check 2 against the live action manager: order, width and units."""
        from scaldp.actions.projection import (
            resolve_action_contract,
        )

        try:
            contract = resolve_action_contract(
                env,
                expected_dim=self.spec.action_dim,
                action_term=self.spec.action_term,
            )
        except RuntimeError as error:
            raise TeacherGateError(f"gate G: {error}") from error
        if tuple(contract["joint_order"]) != self.spec.joint_order:
            raise TeacherGateError(
                f"gate G: env joint order {contract['joint_order']} != teacher {list(self.spec.joint_order)}"
            )
        for name, live, expected in (
            ("scale", contract["scale"], self.spec.action_scale),
            ("offset", contract["offset"], self.spec.action_offset),
        ):
            if len(live) != len(expected) or any(
                abs(a - b) > 1e-6 for a, b in zip(live, expected)
            ):
                raise TeacherGateError(
                    f"gate G: env action {name} {live} != teacher units {list(expected)}"
                )
        self.environment_contract = contract
        return contract

    @torch.no_grad()
    def query(
        self, raw_observation: torch.Tensor, route_labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Teacher mean actions for one batch, after checks 1, 3 and 4 per sample."""
        if (
            raw_observation.ndim != 2
            or raw_observation.shape[1] != self.spec.observation_dim
        ):
            raise TeacherGateError(
                f"gate G: observation batch {tuple(raw_observation.shape)} breaks the "
                f"{self.spec.observation_dim}-d contract"
            )
        bad_obs = ~torch.isfinite(raw_observation).all(dim=1)
        if bool(bad_obs.any()):
            raise TeacherGateError(
                f"gate G: {int(bad_obs.sum())} non-finite observation rows"
            )
        if self.routing is not None:
            actions = self._routed_actions(raw_observation, route_labels)
        else:
            if route_labels is not None:
                if route_labels.shape != (raw_observation.shape[0],):
                    raise TeacherGateError("gate G: one route label per sample")
                misrouted = route_labels != self.family_index
                if bool(misrouted.any()):
                    raise TeacherGateError(
                        f"gate G: {int(misrouted.sum())} samples route to no loaded teacher"
                    )
            actions = self.teacher(raw_observation)
        if actions.shape != (raw_observation.shape[0], self.spec.action_dim):
            raise TeacherGateError(
                f"gate G: teacher output {tuple(actions.shape)} breaks the action contract"
            )
        bad_actions = ~torch.isfinite(actions).all(dim=1)
        if bool(bad_actions.any()):
            raise TeacherGateError(
                f"gate G: {int(bad_actions.sum())} non-finite teacher rows"
            )
        return actions

    def _routed_actions(
        self, raw_observation: torch.Tensor, route_labels: torch.Tensor | None
    ) -> torch.Tensor:
        """Row i from expert ``route_labels[i]`` (check 4 on every sample)."""
        if route_labels is None:
            raise TeacherGateError(
                "gate G: a routed teacher needs one route label per sample"
            )
        if (
            route_labels.shape != (raw_observation.shape[0],)
            or route_labels.dtype != torch.long
        ):
            raise TeacherGateError("gate G: one integer route label per sample")
        misrouted = (route_labels < 0) | (route_labels >= len(self.families))
        if bool(misrouted.any()):
            raise TeacherGateError(
                f"gate G: {int(misrouted.sum())} samples route to no loaded teacher"
            )
        # NaN-filled, so a row no expert wrote fails check 3 below instead of passing garbage.
        actions = torch.full(
            (raw_observation.shape[0], self.spec.action_dim),
            float("nan"),
            device=raw_observation.device,
            dtype=raw_observation.dtype,
        )
        for label, expert in enumerate(self.experts):
            selected = route_labels == label
            if bool(selected.any()):
                actions[selected] = expert(raw_observation[selected]).to(actions.dtype)
        return actions

    def _verify_privileged_stamp(self, spec: TeacherSpec) -> None:
        """Check 1 for the privileged teacher: the checkpoint stamp must agree with
        the run's TeacherSpec, and the normalizer statistics must exist at the
        contract width. The loader parses the stamp; this gate refuses a checkpoint
        whose stamped identity disagrees with what the config declares."""
        contract = getattr(self.teacher, "contract", None)
        if contract is None:
            raise TeacherGateError(
                "gate G: privileged teacher carries no stamped contract"
            )
        if contract.observation_dim != spec.observation_dim:
            raise TeacherGateError(
                f"gate G: privileged stamp observation_dim {contract.observation_dim} != "
                f"teacher spec {spec.observation_dim}"
            )
        if contract.action_dim != spec.action_dim:
            raise TeacherGateError(
                f"gate G: privileged stamp action_dim {contract.action_dim} != teacher spec {spec.action_dim}"
            )
        if tuple(contract.joint_order) != tuple(spec.joint_order):
            raise TeacherGateError(
                f"gate G: privileged stamp joint order {list(contract.joint_order)} != "
                f"teacher spec {list(spec.joint_order)}"
            )
        for name, stamped, declared in (
            ("action_scale", contract.action_scale, spec.action_scale),
            ("action_offset", contract.action_offset, spec.action_offset),
        ):
            # The stamp comes from the live action term, whose per-joint offset is a
            # float32 tensor (mjlab default_joint_pos); the spec's values are the
            # float64 ideals. 1e-6 matches gate G's env-vs-spec tolerance above.
            if len(stamped) != len(declared) or any(
                abs(a - b) > 1e-6 for a, b in zip(stamped, declared)
            ):
                raise TeacherGateError(
                    f"gate G: privileged stamp {name} {list(stamped)} != teacher spec {list(declared)}"
                )
        normalizer = getattr(
            getattr(self.teacher, "model", None), "obs_normalizer", None
        )
        stats = getattr(normalizer, "mean", None)
        count = getattr(normalizer, "count", None)
        if (
            not torch.is_tensor(stats)
            or tuple(stats.shape) != (spec.observation_dim,)
            or not torch.is_tensor(count)
            or int(count) <= 0
        ):
            raise TeacherGateError(
                f"gate G: privileged teacher normalizer stats must exist with width {spec.observation_dim}"
            )


class TeacherCollectionStats:
    """Legacy per-joint support telemetry and optional raw PPO action statistics."""

    def __init__(
        self,
        joint_order: Sequence[str],
        delta: float,
        families: Sequence[str] | None = None,
        *,
        teacher_families: Sequence[str] | None = None,
    ) -> None:
        self.joint_order = tuple(joint_order)
        self.delta = float(delta)
        # Routed runs (H-E41): per-family route counts and box telemetry beside the pooled ones.
        self.families = tuple(families) if families is not None else None
        from scaldp.supervision.teacher_stats import TeacherActionStats

        action_families = (
            teacher_families if teacher_families is not None else self.families
        )
        self.action_stats = (
            TeacherActionStats(action_families) if action_families is not None else None
        )
        if (
            self.families is not None
            and self.action_stats is not None
            and self.action_stats.families != self.families
        ):
            raise ValueError("teacher action family order must match oracle routing")
        if (
            self.families is None
            and self.action_stats is not None
            and len(self.action_stats.families) != 1
        ):
            raise ValueError(
                "single-teacher collection requires one action-stat family"
            )
        self.reset()

    def reset(self) -> None:
        if self.action_stats is not None:
            self.action_stats.reset()
        self.rows = 0
        self.projected: torch.Tensor | None = None
        self.outside: torch.Tensor | None = None
        self.abs_ratio_sum: torch.Tensor | None = None
        if self.families is not None:
            count = len(self.families)
            self.route_rows = [0] * count
            self.route_valid = [0] * count
            self.route_invalid = 0
            self.family_projected = [0.0] * count
            self.family_outside = [0.0] * count

    @torch.no_grad()
    def observe_routes(
        self,
        teacher_actions: torch.Tensor,
        center: torch.Tensor,
        half_range: torch.Tensor,
        labels: torch.Tensor,
        valid: torch.Tensor,
    ) -> None:
        """Per-family counts and box rates, over the valid rows of one collection step."""
        assert self.families is not None
        assert self.action_stats is not None
        self.action_stats.observe(teacher_actions, labels, valid)
        ratio = ((teacher_actions - center) / half_range).abs()
        projected = (ratio > 1.0 - self.delta).float().mean(dim=1)
        outside = (ratio > 1.0).float().mean(dim=1)
        self.route_invalid += int((~valid).sum())
        for index in range(len(self.families)):
            selected = labels == index
            chosen = selected & valid
            self.route_rows[index] += int(selected.sum())
            self.route_valid[index] += int(chosen.sum())
            if bool(chosen.any()):
                self.family_projected[index] += float(projected[chosen].sum())
                self.family_outside[index] += float(outside[chosen].sum())

    @torch.no_grad()
    def observe(
        self,
        teacher_actions: torch.Tensor,
        center: torch.Tensor,
        half_range: torch.Tensor,
    ) -> None:
        if self.families is None and self.action_stats is not None:
            self.action_stats.observe(teacher_actions)
        ratio = (teacher_actions - center) / half_range
        projected = (ratio.abs() > 1.0 - self.delta).float().sum(dim=0)
        outside = (ratio.abs() > 1.0).float().sum(dim=0)
        magnitude = ratio.abs().sum(dim=0)
        if self.projected is None:
            self.projected, self.outside, self.abs_ratio_sum = (
                projected,
                outside,
                magnitude,
            )
        else:
            self.projected += projected
            self.outside += outside
            self.abs_ratio_sum += magnitude
        self.rows += int(teacher_actions.shape[0])

    def drain(self) -> dict[str, float]:
        if not self.rows or self.projected is None:
            self.reset()
            return {}
        rows = float(self.rows)
        metrics = {
            "guided_kd/teacher_projection_rate": float(self.projected.sum())
            / (rows * len(self.joint_order)),
            "guided_kd/teacher_outside_box_rate": float(self.outside.sum())
            / (rows * len(self.joint_order)),
        }
        for index, joint in enumerate(self.joint_order):
            metrics[f"guided_kd/teacher_projection_rate/{joint}"] = (
                float(self.projected[index]) / rows
            )
            metrics[f"guided_kd/teacher_outside_box_rate/{joint}"] = (
                float(self.outside[index]) / rows
            )
            metrics[f"guided_kd/teacher_abs_ratio_mean/{joint}"] = (
                float(self.abs_ratio_sum[index]) / rows
            )
        if self.families is not None:
            valid_total = sum(self.route_valid)
            metrics["guided_kd/route/valid_fraction"] = valid_total / rows
            metrics["guided_kd/route/invalid_rows"] = float(self.route_invalid)
            for index, family in enumerate(self.families):
                valid_rows = self.route_valid[index]
                metrics[f"guided_kd/route/count/{family}"] = float(valid_rows)
                metrics[f"guided_kd/route/share/{family}"] = (
                    valid_rows / valid_total if valid_total else 0.0
                )
                if valid_rows:
                    # Joint-averaged rates, over this family's valid rows only.
                    metrics[f"guided_kd/teacher_projection_rate/family/{family}"] = (
                        self.family_projected[index] / valid_rows
                    )
                    metrics[f"guided_kd/teacher_outside_box_rate/family/{family}"] = (
                        self.family_outside[index] / valid_rows
                    )
        if self.action_stats is not None:
            metrics.update(self.action_stats.drain())
        self.reset()
        return metrics


# --------------------------------------------------------------------------------------
# The KD term (trainer side)
# --------------------------------------------------------------------------------------


class GuidedKdLoss:
    """``lambda * mean_batch[(1 - m) * v * ell_A]`` for one minibatch (U4, A5)."""

    def __init__(
        self,
        settings: GuidedKdSettings,
        *,
        steps: int,
        action_dim: int,
        initial_std: float,
        seed: int,
        device: torch.device,
    ) -> None:
        if not settings.active:
            raise ValueError(
                "GuidedKdLoss is built only for lambda > 0; lambda = 0 is a runtime skip"
            )
        routing = settings.routing
        if routing is None and settings.smoothing_std is None:
            raise ValueError(
                f"{BLOCK}.smoothing_std is an unresolved rule; resolve_guided_config must run first"
            )
        if routing is not None and routing.smoothing_stds is None:
            raise ValueError(
                f"{BLOCK}.smoothing_std per family is an unresolved rule; resolve_guided_config must run first"
            )
        self.settings = settings
        # Routed runs (H-E41): sigma_E of expert k at index k, gathered per row by label.
        self.families = routing.families if routing is not None else None
        self.smoothing_table = (
            torch.tensor(routing.smoothing_stds, device=device, dtype=torch.float32)
            if routing is not None
            else None
        )
        self.steps = int(steps)
        self.action_dim = int(action_dim)
        self.prior_variance = float(initial_std) ** 2
        self.device = torch.device(device)
        # Own stream: the Base chain, minibatch permutation and soft target keep the
        # global one to themselves (isolated teacher RNG gate).
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed) + settings.kd_seed_offset)
        self.timestep_probabilities = torch.full(
            (self.steps,), 1.0 / self.steps, device=self.device
        )

    # The schedule the actor would sample with right now, per code step n (row n is
    # sampler step n), detached. `snapshot_schedule` reverses it into r-indexing.
    @torch.no_grad()
    def live_eta(self, actor: nn.Module) -> torch.Tensor:
        return actor.schedule_snapshot().eta

    def snapshot(self, actor: nn.Module) -> DenoisingSchedule:
        # Fails closed (ValueError) when learned friction pushes eta outside A1.
        live = actor.schedule_snapshot()
        if live.ordering != "sampler_step":
            raise ValueError("KD requires a sampler_step schedule snapshot")
        return snapshot_schedule(
            live.eta,
            prior_variance=live.prior_variance,
            eta_min=self.settings.eta_min,
            a_min=self.settings.a_min,
        )

    def __call__(
        self,
        actor: nn.Module,
        features: torch.Tensor,
        teacher_actions: torch.Tensor,
        valid: torch.Tensor,
        violated: torch.Tensor,
        *,
        diagnostics: bool = False,
        teacher_labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        batch = features.shape[0]
        if (teacher_labels is None) != (self.smoothing_table is None):
            raise ValueError(
                "teacher_labels are required for a routed KD term and refused otherwise"
            )
        schedule = self.snapshot(actor)
        latent_center, projection_mask = projected_teacher_latent(
            teacher_actions.detach(),
            action_center=actor.action_b.to(dtype=teacher_actions.dtype),
            action_half_range=actor.action_c.to(dtype=teacher_actions.dtype),
            delta=self.settings.delta,
        )
        generator = self.generator
        timesteps = torch.randint(
            1, self.steps + 1, (batch,), device=self.device, generator=generator
        )
        teacher_noise = torch.randn(
            latent_center.shape,
            device=self.device,
            dtype=latent_center.dtype,
            generator=generator,
        )
        diffusion_noise = torch.randn(
            latent_center.shape,
            device=self.device,
            dtype=latent_center.dtype,
            generator=generator,
        )
        targets = make_denoising_targets(
            latent_center,
            schedule,
            smoothing_std=(
                float(self.settings.smoothing_std)
                if self.smoothing_table is None
                else self.smoothing_table.to(dtype=latent_center.dtype)[teacher_labels]
            ),
            teacher_noise=teacher_noise,
            timesteps=timesteps,
            diffusion_noise=diffusion_noise,
            timestep_probabilities=self.timestep_probabilities.to(
                dtype=latent_center.dtype
            ),
        )

        def score_fn(
            noisy: torch.Tensor, observation: torch.Tensor, code: int
        ) -> torch.Tensor:
            return actor.denoising_score(noisy, observation, code)

        per_row = denoising_losses(score_fn, features, targets, schedule)
        stopped_gate = (~violated.detach()).to(per_row.dtype)
        validity = valid.detach().to(per_row.dtype)
        active = stopped_gate * validity
        loss = self.settings.lambda_ * (active * per_row).sum() / batch
        with torch.no_grad():
            active_count = float(active.sum())
            metrics = {
                "guided_kd/lambda": self.settings.lambda_,
                "guided_kd/loss_weighted": float(loss.detach()),
                # ell_A itself (no lambda), over the KD-active rows and over every row.
                "guided_kd/ell_a_active_mean": float(
                    (active * per_row).sum() / max(active_count, 1.0)
                ),
                "guided_kd/ell_a_unmasked_mean": float(per_row.mean()),
                "guided_kd/valid_fraction": float(validity.mean()),
                "guided_kd/active_fraction": active_count / batch,
                "guided_kd/violating_fraction": float(violated.float().mean()),
                "guided_kd/projection_fraction": float(projection_mask.float().mean()),
                "guided_kd/eta_min_live": float(schedule.eta.min()),
                "guided_kd/eta_max_live": float(schedule.eta.max()),
                "guided_kd/a_min_live": float(schedule.a.min()),
            }
            if self.families is not None:
                for index, family in enumerate(self.families):
                    rows = (teacher_labels == index).to(per_row.dtype) * active
                    count = float(rows.sum())
                    metrics[f"guided_kd/active_rows/{family}"] = count
                    if count > 0:
                        metrics[f"guided_kd/ell_a_active_mean/{family}"] = float(
                            (rows * per_row).sum() / count
                        )
            if diagnostics:
                metrics.update(
                    self._diagnostics(
                        actor, features, targets, schedule, per_row, timesteps
                    )
                )
        return loss, metrics

    @torch.no_grad()
    def _diagnostics(
        self, actor, features, targets, schedule, per_row, timesteps
    ) -> dict[str, float]:
        """Unweighted term and per-timestep error (maths plan section 12.7)."""
        unweighted_targets = replace(
            targets, importance_weight=torch.ones_like(targets.importance_weight)
        )

        def score_fn(noisy, observation, code):
            return actor.denoising_score(noisy, observation, code)

        unweighted = denoising_losses(score_fn, features, unweighted_targets, schedule)
        metrics = {"guided_kd/score_sq_error_unweighted_mean": float(unweighted.mean())}
        for r in range(1, self.steps + 1):
            rows = timesteps == r
            if bool(rows.any()):
                metrics[f"guided_kd/ell_a_by_timestep/r{r}"] = float(
                    per_row[rows].mean()
                )
                metrics[f"guided_kd/score_sq_error_by_timestep/r{r}"] = float(
                    unweighted[rows].mean()
                )
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.generator.set_state(state["generator"].cpu())


# --------------------------------------------------------------------------------------
# Gradient diagnostics: g_Q, g_H, g_KL, g_duals, g_KD before and after clipping
# --------------------------------------------------------------------------------------


def gradient_share_diagnostics(
    terms: Mapping[str, torch.Tensor],
    named_parameters: Sequence[tuple[str, nn.Parameter]],
    max_norm: float,
    *,
    layer_terms: Sequence[str] = ("q", "kd"),
) -> tuple[dict[str, float], torch.Tensor]:
    """Per-term gradients of the actor loss, their norms, dots and post-clip shares.

    ``terms`` must sum to the loss the optimizer differentiates. Every gradient is
    taken with ``retain_graph=True`` and never touches ``.grad`` or the optimizer, so
    the caller's own backward and step are unchanged. ``clip_grad_norm_`` scales the
    summed gradient by ``c = min(1, max_norm / (|g| + 1e-6))``, so each term's
    post-clip contribution is ``c * g_i``. The share of term i is its projection on the
    step direction, ``<g_i, g> / |g|^2``; shares sum to one and are the same before
    and after the clip, while the post-clip norms carry the clip.

    Returns the metrics and the predicted post-clip gradient ``c * sum_i g_i``; the
    caller compares it with the gradient `clip_grad_norm_` actually leaves behind.
    """
    names = [name for name, _ in named_parameters]
    params = [parameter for _, parameter in named_parameters]

    def flat(term: torch.Tensor) -> list[torch.Tensor]:
        if not term.requires_grad:
            return [torch.zeros_like(parameter) for parameter in params]
        grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        return [
            torch.zeros_like(p) if g is None else g.detach()
            for g, p in zip(grads, params)
        ]

    per_term = {name: flat(term) for name, term in terms.items()}
    vectors = {
        name: torch.cat([g.reshape(-1) for g in grads])
        for name, grads in per_term.items()
    }
    total = torch.stack(list(vectors.values()), dim=0).sum(dim=0)
    total_norm = float(total.norm())
    clip = min(1.0, float(max_norm) / (total_norm + 1e-6))
    total_sq = total_norm**2
    metrics: dict[str, float] = {
        "guided_kd/grad/total_norm_preclip": total_norm,
        "guided_kd/grad/total_norm_postclip": clip * total_norm,
        "guided_kd/grad/clip_coefficient": clip,
    }
    norm_sum = 0.0
    for name, vector in vectors.items():
        norm = float(vector.norm())
        norm_sum += norm
        metrics[f"guided_kd/grad/{name}_norm_preclip"] = norm
        metrics[f"guided_kd/grad/{name}_norm_postclip"] = clip * norm
        metrics[f"guided_kd/grad/{name}_share_postclip"] = (
            float(vector.dot(total)) / total_sq if total_sq > 0 else float("nan")
        )
        metrics[f"guided_kd/grad/{name}_cosine_total"] = (
            float(vector.dot(total)) / (norm * total_norm)
            if norm > 0 and total_norm > 0
            else float("nan")
        )
    # Cancellation: 1 when every term points the same way, toward 0 when they cancel.
    metrics["guided_kd/grad/cancellation_ratio"] = (
        total_norm / norm_sum if norm_sum > 0 else float("nan")
    )
    ordered = list(vectors)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            a, b = vectors[left], vectors[right]
            denominator = float(a.norm() * b.norm())
            metrics[f"guided_kd/grad/dot_{left}_{right}"] = float(a.dot(b))
            metrics[f"guided_kd/grad/cosine_{left}_{right}"] = (
                float(a.dot(b)) / denominator if denominator > 0 else float("nan")
            )
    for name in layer_terms:
        if name not in per_term:
            continue
        for parameter_name, gradient in zip(names, per_term[name]):
            metrics[f"guided_kd/grad/layer/{parameter_name}/{name}_norm_postclip"] = (
                clip * float(gradient.norm())
            )
    return metrics, clip * total


def grad_vector(parameters: Sequence[nn.Parameter]) -> torch.Tensor:
    return torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).detach().reshape(-1)
            for p in parameters
        ]
    )


# --------------------------------------------------------------------------------------
# Evaluation: student-to-teacher action distance (ADR "Ratify Candidate A")
# --------------------------------------------------------------------------------------


class EvaluationTeacherDistance:
    """Accumulates ``normalized_action_distance`` over evaluation rollouts.

    The teacher is queried on the evaluation env's raw observation, the student's
    evaluation action is compared in the post-tanh, pre-action-scale coordinate, and
    only environments whose first episode is still running count (`pending`). Per
    episode the distance is averaged over its steps; the report gives the mean and
    percentiles over episodes. Deterministic teacher, no generator: the evaluation's
    own sampler stream is untouched.
    """

    def __init__(self, gate: TeacherGate, support: Any, huber_delta: float) -> None:
        self.gate = gate
        self.support = support
        self.huber_delta = float(huber_delta)
        self.sums: torch.Tensor | None = None
        self.steps: torch.Tensor | None = None

    def begin(self, num_envs: int, device: torch.device) -> None:
        self.sums = torch.zeros(num_envs, device=device)
        self.steps = torch.zeros(num_envs, device=device)
        # Routed runs (H-E41): step sums per family over pending, valid-label steps. A
        # robot can walk into another column, so a step, not an episode, owns a family.
        families = getattr(self.gate, "families", ())
        self.routed = getattr(self.gate, "routing", None) is not None
        self.family_sums = torch.zeros(
            len(families), device=device, dtype=torch.float64
        )
        self.family_steps = torch.zeros(
            len(families), device=device, dtype=torch.float64
        )

    @torch.no_grad()
    def observe(
        self,
        raw_observation: torch.Tensor,
        action: torch.Tensor,
        pending: torch.Tensor,
        labels: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> None:
        from scaldp.rewards.action_matching import (
            normalized_action_distance,
        )

        assert self.sums is not None and self.steps is not None
        if self.routed and (labels is None or valid is None):
            raise TeacherGateError(
                "gate G: a routed evaluation needs the oracle labels of every step"
            )
        teacher = (
            self.gate.query(raw_observation, labels)
            if self.routed
            else self.gate.query(raw_observation)
        )
        distance = normalized_action_distance(
            action,
            teacher,
            delta=self.huber_delta,
            distance="huber",
            support=self.support,
        )
        if self.routed:
            # An out-of-grid label is a clamped guess: it neither scores nor counts.
            counted = pending & valid
            self.sums += torch.where(counted, distance, torch.zeros_like(distance))
            self.steps += counted.to(self.steps.dtype)
            for index in range(self.family_sums.shape[0]):
                chosen = counted & (labels == index)
                self.family_sums[index] += distance[chosen].double().sum()
                self.family_steps[index] += float(chosen.sum())
            return
        self.sums += torch.where(pending, distance, torch.zeros_like(distance))
        self.steps += pending.to(self.steps.dtype)

    def report(self) -> dict[str, Any]:
        assert self.sums is not None and self.steps is not None
        per_episode = (self.sums / self.steps.clamp_min(1.0)).tolist()
        if self.routed:
            # An episode with no in-grid step has no distance, not a distance of zero.
            per_episode = [
                value
                for value, steps in zip(per_episode, self.steps.tolist())
                if steps > 0
            ] or [float("nan")]
        ordered = sorted(per_episode)

        def pct(fraction: float) -> float:
            return ordered[
                min(
                    len(ordered) - 1,
                    max(0, int(math.ceil(fraction * len(ordered))) - 1),
                )
            ]

        report = {
            "teacher_action_distance_mean": float(sum(per_episode) / len(per_episode)),
            "teacher_action_distance_p50": pct(0.5),
            "teacher_action_distance_p95": pct(0.95),
            "teacher_action_distance_definition": (
                "trudi.action_matching.normalized_action_distance, Huber delta "
                f"{self.huber_delta}, per-episode step mean over the student's evaluation "
                f"actions against teacher sha256 {self.gate.spec.sha256}"
            ),
            "teacher_action_distance_per_episode": per_episode,
        }
        if self.routed:
            report["teacher_action_distance_definition"] = (
                "trudi.action_matching.normalized_action_distance, Huber delta "
                f"{self.huber_delta}, per-episode step mean over pending steps with an "
                "in-grid oracle label, each step against that label's expert "
                f"({', '.join(f'{e.family} {e.sha256}' for e in self.gate.routing.experts)}); "
                "per family: step mean over that family's steps"
            )
            for index, family in enumerate(self.gate.families):
                steps = float(self.family_steps[index])
                report[f"teacher_action_distance_steps/{family}"] = steps
                if steps > 0:
                    report[f"teacher_action_distance_mean/{family}"] = (
                        float(self.family_sums[index]) / steps
                    )
        return report


__all__ = [
    "EvaluationTeacherDistance",
    "GuidedKdLoss",
    "TeacherCollectionStats",
    "TeacherGate",
    "TeacherGateError",
    "grad_vector",
    "gradient_share_diagnostics",
    "resolve_guided_config",
    "teacher_action_std",
]
