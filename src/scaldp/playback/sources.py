"""Run-owned playback sources. No simulator, registry mutation or W&B writes."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

from scaldp.tasks import get_task_spec


@dataclass
class Source:
    checkpoint: Path
    task_id: str
    loader: str
    config: dict
    payload: dict = field(repr=False)
    sha256: str = ""
    run_id: str | None = None
    records: dict = field(default_factory=dict, repr=False)
    registry: dict = field(default_factory=dict)

    def describe(self):
        spec = get_task_spec(self.task_id)
        contract = self.config.get("contract", {})
        infos = self.payload.get("infos") or {}
        stamp = infos.get("depth_schema") or {}
        from scaldp.observations.history import history_stamp

        history = (
            history_stamp(self.config) if self.config.get("observations") else None
        )
        normalization = (infos.get("eval_preflight") or {}).get("normalization")
        if normalization is None and self.loader == "ppo_rsl_rl":
            actor_config = (
                self.records.get("ppo_run_identity.json", {})
                .get("baseline_config", {})
                .get("agent", {})
                .get("actor", {})
            )
            normalization = (
                {"kind": "Identity", "eps": None}
                if actor_config.get("obs_normalization") is False
                else {
                    "kind": "EmpiricalNormalization",
                    "eps": 0.01,
                    "source": "rsl_rl/safe_rl producer default; not a state-dict buffer",
                }
            )
        return dict(
            checkpoint=str(self.checkpoint),
            sha256=self.sha256,
            task_id=self.task_id,
            robot=spec.robot,
            loader=self.loader,
            profile=self.payload.get("profile"),
            format_version=self.payload.get("format_version"),
            run_id=self.run_id,
            registry=self.registry,
            history=history,
            observation_schema=contract.get(
                "observation_schema_version",
                stamp.get("observation", {}).get("schema_version"),
            ),
            observation_contract=contract
            or stamp.get("observation")
            or infos.get("privileged_teacher"),
            action_bounds=self.payload.get("action_bounds"),
            objective=self.payload.get("objective"),
            normalization=normalization,
            actor_groups=["critic"]
            if self.loader == "go2_depth_privileged_ppo"
            else ["actor", "camera"]
            if contract.get("actor_reads_camera", bool(spec.camera_shape))
            else ["actor"],
            action_dim=spec.action_dim,
            control_hz=spec.control_frequency_hz,
            terrain_controls=spec.has_terrain_grid,
            command_controls=spec.has_twist_command,
        )


def _json(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected record mapping: {path}")
    return value


def _records(directory):
    result = {}
    for name in ("run_identity.json", "ppo_run_identity.json", "run_complete.json"):
        path = directory / name
        if path.is_file():
            result[name] = _json(path)
    path = directory / "resolved_config.yaml"
    if path.is_file():
        import yaml

        result[path.name] = yaml.safe_load(path.read_text())
    return result


def _invariant(value, key, action_dim):
    if key == "diffusion" and isinstance(value, dict) and "action_bounds" in value:
        from scaldp.actions.bounds import resolve_action_bounds

        # The producer serializes a uniform explicit box as its scalar. Compare
        # those exact coefficients rather than rejecting equivalent exports.
        value = dict(value)
        value["action_bounds"] = resolve_action_bounds(
            value["action_bounds"], action_dim
        ).to_config()
    return json.dumps(value, sort_keys=True)


def completion_checkpoint_name(marker, *, native_ppo=False):
    """Decode the two producers' completion records without guessing from names."""
    name = marker.get("final_checkpoint")
    if isinstance(name, str) and name:
        return name
    keys = {
        "end_iterations",
        "end_transitions",
        "target_iterations",
        "target_transitions",
    }
    if (
        native_ppo
        and set(marker) == keys
        and all(type(marker[k]) is int and marker[k] > 0 for k in keys)
    ):
        if (
            marker["end_iterations"] >= marker["target_iterations"]
            and marker["end_transitions"] >= marker["target_transitions"]
        ):
            return f"model_{marker['end_iterations'] - 1}.pt"
    raise ValueError("completion record lacks a valid final checkpoint identity")


def _select(directory):
    complete = directory / "run_complete.json"
    if complete.exists():
        name = completion_checkpoint_name(
            _json(complete), native_ppo=(directory / "ppo_run_identity.json").is_file()
        )
        # Runs are transferred from cluster/container log roots. The selected
        # directory owns the bytes; a recorded absolute path must never redirect
        # playback into another (possibly still mounted) run directory.
        path = directory / Path(name).name
        if not path.is_file():
            raise FileNotFoundError(f"completion checkpoint missing: {path}")
        return path
    candidates = [
        (int(m[1]), p)
        for p in directory.glob("model_*.pt")
        if (m := re.fullmatch(r"model_(\d+)\.pt", p.name)) and p.is_file()
    ]
    if not candidates:
        # Historical exports may retain only the final alias and resolved config.
        # Loading it still passes the same payload/identity/contract gates below;
        # its filename does not establish successful training completion.
        final = directory / "model_final.pt"
        if final.is_file():
            return final
        raise FileNotFoundError(f"no numbered checkpoint in {directory}")
    return max(candidates, key=lambda row: row[0])[1]


def _wandb_directory(identity, roots):
    parts = identity.split("/")
    if len(parts) not in (1, 3) or not all(parts):
        raise ValueError("W&B identity must be id or entity/project/id")
    matches = set()
    for root in roots:
        for name in ("run_identity.json", "ppo_run_identity.json", "run_complete.json"):
            for path in Path(root).rglob(name):
                d = _json(path)
                if d.get("wandb_run_id") != parts[-1]:
                    continue
                if len(parts) == 3:
                    entity = d.get("wandb_entity", d.get("entity"))
                    project = d.get("wandb_project", d.get("project"))
                    # Completion and identity records may split these facts.
                    config = d.get("baseline_config", {})
                    logging = config.get("logging", {})
                    entity = (
                        entity or logging.get("entity") or logging.get("wandb_entity")
                    )
                    project = (
                        project
                        or logging.get("project")
                        or logging.get("wandb_project")
                    )
                    if (entity, project) != tuple(parts[:2]):
                        continue
                matches.add(path.parent.resolve())
    if len(matches) != 1:
        raise ValueError(
            f"W&B identity has {len(matches)} local matches; supply a run directory or full identity with recorded entity/project"
        )
    return matches.pop()


def resolve_source(
    *, run=None, checkpoint=None, wandb_run=None, run_roots=(), task=None
):
    if sum(value is not None for value in (run, checkpoint, wandb_run)) != 1:
        raise ValueError("choose exactly one run, checkpoint or wandb_run source")
    if wandb_run is not None:
        run = _wandb_directory(wandb_run, run_roots)
    path = _select(Path(run)) if run is not None else Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    from scaldp.checkpoints.source import sha256
    from scaldp.checkpoints.io import load_checkpoint

    digest = sha256(path)
    payload = load_checkpoint(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a mapping")
    records = _records(path.parent)
    config = payload.get("resolved_config") or {}
    if not isinstance(config, dict):
        raise ValueError("resolved_config must be a mapping")
    infos = payload.get("infos") or {}
    tasks = [
        task,
        config.get("task_id"),
        payload.get("task_id"),
        (infos.get("depth_schema") or {}).get("task_id"),
        (infos.get("eval_preflight") or {}).get("task_id"),
        (infos.get("eval_preflight") or {}).get("training_task_id"),
    ]
    for d in records.values():
        if isinstance(d, dict):
            tasks.extend(
                [
                    d.get("task_id"),
                    d.get("task"),
                    (d.get("baseline_config") or {}).get("task_id"),
                ]
            )
    known = {t for t in tasks if t is not None}
    if len(known) != 1:
        raise ValueError(
            f"missing or conflicting task identity: {sorted(known)}; provide pinned source records or --task"
        )
    task_id = known.pop()
    spec = get_task_spec(task_id)
    for d in records.values():
        baseline = d.get("baseline_config", d) if isinstance(d, dict) else {}
        if config and baseline.get("task_id") and baseline["task_id"] != task_id:
            raise ValueError("sidecar task conflicts with checkpoint")
        for key in (
            "contract",
            "observations",
            "perception",
            "diffusion",
            "network",
            "terrain",
            "rewards",
            "action_matching",
        ):
            if (
                key in config
                and key in baseline
                and _invariant(config[key], key, spec.action_dim)
                != _invariant(baseline[key], key, spec.action_dim)
            ):
                raise ValueError(f"sidecar {key} conflicts with checkpoint")
    mode = str(payload.get("algorithm", "")) + str(payload.get("training_mode", ""))
    if any(
        x in mode.lower()
        for x in ("dppo", "multihead", "multi_head", "lerobot", "navigation")
    ):
        raise ValueError(
            "unsupported retained multi-head/DPPO or legacy DP/nav policy; no substitution"
        )
    if infos.get("privileged_teacher") is not None:
        loader = "go2_depth_privileged_ppo"
    elif infos.get("depth_schema") is not None:
        loader = "go2_depth_ppo"
    elif "student" in payload and "schemas" in payload:
        loader = "go2_depth_dagger"
    elif config and "actor" in payload:
        if payload.get("training_mode") == "action_matching":
            loader = "trudi_student"
        elif payload.get("profile") == "gaussian_reverse_base":
            loader = "go2_depth_gaussian" if spec.camera_shape else "trudi_gaussian"
        else:
            loader = "go2_depth_trudi" if spec.camera_shape else "ctrudi"
    elif "model_state_dict" in payload or "actor_state_dict" in payload:
        loader = "ppo_rsl_rl"
    else:
        raise ValueError(
            "unsupported checkpoint layout; multi-head/DPPO and legacy DP/nav are not substituted"
        )
    run_ids = {
        d.get("wandb_run_id")
        for d in records.values()
        if isinstance(d, dict) and d.get("wandb_run_id")
    }
    checkpoint_id = (payload.get("metadata") or {}).get("wandb_run_id")
    if checkpoint_id:
        run_ids.add(checkpoint_id)
    if len(run_ids) > 1:
        raise ValueError("conflicting W&B run ids")
    return Source(
        path.resolve(),
        task_id,
        loader,
        config,
        payload,
        digest,
        next(iter(run_ids), None),
        records,
    )
