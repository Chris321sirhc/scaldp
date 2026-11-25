"""Fail-closed native acceptance gate for staged Go2 depth stairs smoke packages (P20a native/reload, P20b learning proof, P21P receipt/diagnostic/media/online)."""

import argparse, hashlib, json, math, os, re, sys
from pathlib import Path
from scaldp.tooling.go2_depth_smoke_evidence import _json, _sha, _stairs_pins
from scaldp.checkpoints.io import (
    load_checkpoint,
)
from scaldp.training_eval.depth_adapters import native_depth_checkpoint_stamp

TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
CHECKPOINT = "run/model_49.pt"
RECEIPT_SCHEMA = "go2-depth-stairs-smoke-complete/v1"
PINS = ("source_commit", "mjlab_commit", "input_sha256", "wandb_run_id")
# Provisional P21P receipt names, consumed verbatim: schema_version, the four PINS, checkpoint, checkpoint_sha256.
# P21P also gates producer evidence online_mode/wandb_run_id/run_name/url/entity/project/group/tags and
# train_config{experiment_name,run_name,seed,max_iterations}; local JSON cannot establish server publication.
BUDGET = {
    "task": TASK,
    "seed": 0,
    "num_envs": 4096,
    "rollout_steps": 24,
    "updates": 50,
    "transitions": 4915200,
}
PROFILE = "stratified_v2"
EXPERIMENT_NAME = "go2_depth_velocity"
PROTOCOL_SOURCE_SHA256 = (
    "21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce"
)
PROTOCOL_DIGEST = "8076502f3841896464d6f4af71ed80a6561e9039e8cedd72be16686a013d555c"
SEAL_MARKER = "evidence_sealed="
TRANSITION_CLOCK_REASON = "checkpoint carries no transition clock"
CONFORMANCE = {
    "naming": "run-naming-convention/4.1",
    "logging_authority": "v2",
    "logging_manifest": "ppo",
}
# Lifecycle contract: every stable evidence file is sealed (sampler stopped) before the receipt hashes it.
# launch.txt is the acceptance audit trail — receipt/check exit codes append after sealing — so it is recorded
# as unhashed instead of being hashed into its own audit output (no circular or silently stale receipt).
AUDIT_TRAIL = {
    "launch.txt": {
        "hashed": False,
        "role": "acceptance_audit",
        "reason": "receipt/check exit codes append after sealing; a hashed live audit trail would be stale or circular",
    }
}
# Recovery mode (job 7464617): both training legs and the producer online evidence completed, but the
# original chain's stage step died on a then-broken actor-state predicate, so no diagnostic, preview,
# or seal ever ran. The recovery stages the untouched native run again, runs diagnostic and preview
# fresh under a new H100-short job, and seals a recovery receipt that names the failed attempt
# explicitly instead of pretending the original one-job chain passed. The v1 schema above stays
# untouched for a genuine single-job chain. run/logging.json is absent from the preserved native
# evidence and is not fabricated here; the preserved attempt audit stays read-only under attempt/.
RECOVERY_SCHEMA = "go2-depth-stairs-smoke-recovery/v1"
RECOVERY_RECIPE = "kit-go2-depth-stairs-smoke-recover.sbatch"
RECOVERY_ATTEMPT_FILES = {
    "attempt_launch": "attempt/launch.txt",
    "training_gpu_trace": "attempt/gpu-memory.csv",
    "training_gpu_trace_stderr": "attempt/gpu-memory.stderr",
    "attempt_input_hashes": "attempt/input-hashes.sha256",
    "attempt_slurm_output": "attempt/slurm-output.log",
}
RECOVERY_POSTPROCESS_FILES = {
    "postprocess_gpu_trace": "gpu-memory-postprocess.csv",
    "postprocess_gpu_trace_stderr": "gpu-memory-postprocess.stderr",
    "input_hashes": "input-hashes.sha256",
}
RECOVERY_STABLE_ARTIFACTS = {
    "ppo_identity": "run/ppo_run_identity.json",
    "native_complete": "run/run_complete.json",
    "legs": "run/legs.jsonl",
    "params_agent": "run/params/agent.yaml",
    "params_env": "run/params/env.yaml",
    "checkpoint_24": "run/model_24.pt",
    "checkpoint": CHECKPOINT,
    "depth_encoder_init": "run/depth_encoder_init.pt",
    "producer_online": "run/online.json",
    "online": "online.json",
    "metrics": "run/metrics.jsonl",
    **RECOVERY_ATTEMPT_FILES,
    **RECOVERY_POSTPROCESS_FILES,
    "stage_result": "stage-result.json",
    "diagnostic": "diagnostic.json",
    "diagnostic_provenance": "diagnostic.provenance.json",
    "final_media": "final.mp4",
    "capture": "final.capture.json",
    "camera_witness": "final.camera.png",
}
RECOVERY_ALLOWED_EMPTY = ("training_gpu_trace_stderr", "postprocess_gpu_trace_stderr")
RECOVERY_AUDIT_TRAIL = {
    "recovery-launch.txt": {
        "hashed": False,
        "role": "acceptance_audit",
        "reason": "receipt/check exit codes append after sealing; a hashed live audit trail would be stale or circular",
    },
    "attempt/launch.txt": {
        "hashed": True,
        "role": "preserved_failed_attempt_audit",
        "reason": "closed audit of the original failed job; hashed for tamper evidence and never appended",
    },
}
STABLE_ARTIFACTS = {
    "ppo_identity": "run/ppo_run_identity.json",
    "native_complete": "run/run_complete.json",
    "legs": "run/legs.jsonl",
    "params_agent": "run/params/agent.yaml",
    "params_env": "run/params/env.yaml",
    "checkpoint_24": "run/model_24.pt",
    "checkpoint": CHECKPOINT,
    "depth_encoder_init": "run/depth_encoder_init.pt",
    "producer_online": "run/online.json",
    "online": "online.json",
    "logging": "run/logging.json",
    "metrics": "run/metrics.jsonl",
    "gpu_memory": "gpu-memory.csv",
    "gpu_memory_stderr": "gpu-memory.stderr",
    "input_hashes": "input-hashes.sha256",
    "slurm_output": "slurm-output.log",
    "stage_result": "stage-result.json",
    "diagnostic": "diagnostic.json",
    "diagnostic_provenance": "diagnostic.provenance.json",
    "final_media": "final.mp4",
    "capture": "final.capture.json",
    "camera_witness": "final.camera.png",
}
ALLOWED_EMPTY = ("gpu_memory_stderr",)
REPO_ROOT = Path(__file__).resolve().parents[3]


def _safe(root, rel):
    if (root / rel).is_symlink() and not (root / rel).exists():
        raise ValueError(f"stairs: broken package symlink: {rel!r}")
    if (
        Path(rel).is_absolute()
        or ".." in Path(rel).parts
        or not (root / rel).resolve().is_relative_to(root.resolve())
    ):
        raise ValueError(
            f"stairs: package path is absolute, traversal, or escaping: {rel!r}"
        )
    return (root / rel).resolve()


def _native(root):
    import torch

    run = _safe(root, "run")
    identity, legs_path, marker_path = (
        _safe(root, "run/ppo_run_identity.json"),
        _safe(root, "run/legs.jsonl"),
        _safe(root, "run/run_complete.json"),
    )
    if _safe(root, "run/leg_pending.json").exists() or not legs_path.is_file():
        raise ValueError("stairs: native pending leg present or terminal legs missing")
    ident = _json(identity)
    cfg = ident.get("baseline_config", {})
    if (
        re.fullmatch(
            r"go2-depth\.g1cmd\.smoke\.ppo-stairs-uniformnoise-s0-(job[0-9]+(?:-[0-9]+)?|pid[0-9]+)",
            ident.get("run_name", ""),
        )
        is None
        or not ident.get("wandb_run_id")
        or (
            cfg.get("env", {}).get("scene", {}).get("num_envs"),
            cfg.get("agent", {}).get("num_steps_per_env"),
            cfg.get("agent", {}).get("seed"),
        )
        != (4096, 24, 0)
    ):
        raise ValueError(
            "stairs: native run/W&B/envs/rollout/seed producer identity mismatch"
        )
    pins, legs = _stairs_pins(ident, run)
    if len(legs) != 2 or any(leg.get("ended") != "complete" for leg in legs):
        raise ValueError("stairs: exactly two complete terminal legs are required")
    history = ident.get("target_history")
    if (
        not isinstance(history, list)
        or len(history) != 2
        or any(
            any(
                row.get(key) != leg.get(key)
                for key in (
                    "leg",
                    "ended",
                    "start_transitions",
                    "start_iterations",
                    "target_transitions",
                    "target_iterations",
                    "end_transitions",
                    "end_iterations",
                )
            )
            for row, leg in zip(history, legs)
        )
    ):
        raise ValueError("stairs: native terminal leg history drift")
    for leg, number, start, updates, total in zip(
        legs, (1, 2), (0, 25), (25, 50), (2457600, 4915200)
    ):
        if (
            leg.get("leg") != number
            or (leg.get("start_transitions"), leg.get("start_iterations"))
            != (start * 98304, start)
            or (leg.get("target_iterations"), leg.get("target_transitions"))
            != (updates, total)
            or (leg.get("end_iterations"), leg.get("end_transitions"))
            != (updates, total)
        ):
            raise ValueError(
                f"stairs: native leg {leg.get('leg')} index/start/target/end clocks differ from the smoke budget"
            )
    marker = _json(marker_path)
    if [
        marker.get(key)
        for key in (
            "target_iterations",
            "end_iterations",
            "target_transitions",
            "end_transitions",
        )
    ] != [50, 50, 4915200, 4915200]:
        raise ValueError("stairs: native completion marker clocks mismatch")
    for rel, index in (("run/model_24.pt", 24), (CHECKPOINT, 49)):
        path = _safe(root, rel)
        payload = (
            load_checkpoint(path, map_location="cpu")
            if path.is_file() and path.stat().st_size
            else None
        )
        state = payload and payload.get("actor_state_dict")
        if (
            not isinstance(payload, dict)
            or payload.get("iter") != index
            or not isinstance(state, dict)
            or not state
            or (payload.get("infos") or {}).get("depth_schema")
            != native_depth_checkpoint_stamp(TASK)
            or not all(
                not torch.is_tensor(value)
                or not value.is_floating_point()
                or torch.isfinite(value).all()
                for value in state.values()
            )
        ):
            raise ValueError(
                f"stairs: native checkpoint {rel} filename/iter/state/stamp invalid"
            )
    return {
        "run_name": ident["run_name"],
        "pins": {**pins, "wandb_run_id": ident["wandb_run_id"]},
        "checkpoints": ["run/model_24.pt", CHECKPOINT],
    }


def _receipt(root, pins, launch=None):
    path = _safe(root, "receipt.json")
    if not path.is_file():
        raise ValueError("stairs: completion receipt missing; refusing closed")
    receipt = _json(path)
    if receipt.get("schema_version") != RECEIPT_SCHEMA or any(
        receipt.get(key) != pins.get(key) for key in PINS
    ):
        raise ValueError("stairs: receipt schema/pins differ from the native pins")
    if receipt.get("checkpoint") != CHECKPOINT or receipt.get(
        "checkpoint_sha256"
    ) != _sha(_safe(root, CHECKPOINT)):
        raise ValueError(
            "stairs: receipt checkpoint path/SHA differs from the native bytes"
        )
    native = _native(root)
    launch = launch or _launch_facts(root, native["run_name"])
    if {key: receipt.get(key) for key in BUDGET} != BUDGET:
        raise ValueError(
            "stairs: receipt budget identity differs from the fixed smoke budget"
        )
    uid = re.fullmatch(
        r"go2-depth\.g1cmd\.smoke\.ppo-stairs-uniformnoise-s0-(job[0-9]+(?:-[0-9]+)?|pid[0-9]+)",
        native["run_name"],
    ).group(1)
    if (receipt.get("run_name"), receipt.get("kit_run_uid")) != (
        native["run_name"],
        uid,
    ):
        raise ValueError("stairs: receipt run identity/uid differs from the native run")
    if (receipt.get("group"), receipt.get("job_type"), receipt.get("tags")) != (
        launch["group"],
        launch["job_type"],
        launch["tags"],
    ):
        raise ValueError("stairs: receipt W&B identity differs from the launch stamps")
    if receipt.get("checkpoints") != {
        "run/model_24.pt": _sha(_safe(root, "run/model_24.pt")),
        CHECKPOINT: receipt["checkpoint_sha256"],
    }:
        raise ValueError(
            "stairs: receipt checkpoint map differs from the sealed checkpoint bytes"
        )
    if receipt.get("legs") != [
        json.loads(line)
        for line in (_safe(root, "run/legs.jsonl")).read_text().splitlines()
        if line.strip()
    ]:
        raise ValueError(
            "stairs: receipt leg records differ from the native terminal legs"
        )
    if receipt.get("stage") != _stage(root, native):
        raise ValueError(
            "stairs: receipt stage record differs from the sealed stage result"
        )
    if receipt.get("stage_exit_codes") != launch["stage_exit_codes"]:
        raise ValueError(
            "stairs: receipt stage exit codes differ from the launch record"
        )
    online = _json(_real(root, "run/online.json"))
    if receipt.get("online") != {
        "path": "online.json",
        "producer_path": "run/online.json",
        "online_mode": online["online_mode"],
        "wandb_run_id": online["wandb_run_id"],
        "run_name": online["run_name"],
        "group": launch["group"],
    }:
        raise ValueError(
            "stairs: receipt online block differs from the producer evidence"
        )
    if receipt.get("sampler") != {
        "selector": launch["gpu_selector"],
        "scope": "whole_chain",
        "started_and_stamped": True,
        "stopped_before_seal": True,
        "sealed": True,
    }:
        raise ValueError(
            "stairs: receipt sampler lifecycle differs from the sealed launch evidence"
        )
    if receipt.get("conformance") != CONFORMANCE:
        raise ValueError(
            "stairs: receipt conformance claims differ from the local gates"
        )
    if receipt.get("audit_trail") != AUDIT_TRAIL:
        raise ValueError(
            "stairs: receipt audit-trail contract differs; launch.txt must stay an unhashed audit trail"
        )
    if receipt.get("artifacts") != _artifact_hashes(root):
        raise ValueError(
            "stairs: receipt artifact hashes differ from the sealed package bytes (post-seal mutation or drift)"
        )
    return {
        "schema_version": RECEIPT_SCHEMA,
        "checkpoint": CHECKPOINT,
        "kit_run_uid": uid,
        "artifacts": len(receipt["artifacts"]),
    }


def _reload(root):
    import torch
    from scaldp.training_eval.depth_adapters import depth_policy_schema
    from scaldp.training_eval.policy_adapters import load_policy

    spec = {
        "loader": "go2_depth_ppo",
        "task_id": TASK,
        "depth_schema": depth_policy_schema(task_id=TASK),
        "control_frequency_hz": 50,
        "checkpoint": {
            "path": str(checkpoint := _safe(root, CHECKPOINT)),
            "sha256": _sha(checkpoint),
        },
    }
    policy = load_policy(
        "stairs-ppo",
        spec,
        device="cpu",
        generator=torch.Generator(device="cpu").manual_seed(2718),
    )
    groups = {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)}
    infer = lambda camera: policy.act_groups({**groups, "camera": camera})
    first, repeat, changed = (
        infer(groups["camera"]),
        infer(groups["camera"]),
        infer(torch.full_like(groups["camera"], 0.25)),
    )
    if not torch.isfinite(first).all() or not torch.equal(first, repeat):
        raise ValueError("stairs: saved policy inference is not finite and repeatable")
    if not torch.isfinite(changed).all() or torch.allclose(
        first, changed, rtol=1e-6, atol=1e-7
    ):
        raise ValueError(
            "stairs: saved policy camera response is non-finite or insensitive to camera input"
        )
    return {
        "loader": "go2_depth_ppo",
        "device": "cpu",
        "schema_version": 2,
        "repeatable": True,
        "camera_sensitive": True,
    }


def _finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _real(root, rel, allow_empty=False):
    if (root / rel).is_symlink():
        raise ValueError(f"stairs: stable artifact is a symlink: {rel}")
    path = _safe(root, rel)
    if not path.is_file() or (not allow_empty and not path.stat().st_size):
        raise ValueError(f"stairs: stable artifact missing or empty: {rel}")
    return path


def _artifact_hashes(root):
    return {
        key: _sha(_real(root, rel, allow_empty=key in ALLOWED_EMPTY))
        for key, rel in STABLE_ARTIFACTS.items()
    }


def _learning(root, trace_rel="gpu-memory.csv"):
    """P20b: init→final encoder movement, real critic-pair movement, GPU trace, honest Torch-peak absence.

    trace_rel names the sampled whole-device GPU trace of the training command. The one-job
    chain writes it at the package root; the postprocess-only recovery reads the preserved
    original attempt's trace under attempt/ (the recovery receipt records that provenance).
    """
    import torch
    from scaldp.tooling.check_go2_depth_smoke import _smoke_readout

    for rel in (trace_rel, "run/depth_encoder_init.pt", "run/metrics.jsonl"):
        if (root / rel).is_symlink():
            raise ValueError(f"stairs: learning input is a symlink: {rel}")
    readout = _smoke_readout(
        "b",
        root,
        load_checkpoint(_safe(root, CHECKPOINT), map_location="cpu"),
        _safe(root, "run/metrics.jsonl"),
        trace_path=trace_rel,
    )
    readout = {
        **readout,
        "torch_allocated_peak_unavailable_reason": "PPO does not record a Torch allocation peak",
    }
    init = load_checkpoint(_safe(root, "run/model_24.pt"), map_location="cpu").get(
        "critic_state_dict"
    )
    final = load_checkpoint(_safe(root, CHECKPOINT), map_location="cpu").get(
        "critic_state_dict"
    )
    if (
        not isinstance(init, dict)
        or not isinstance(final, dict)
        or not init
        or set(init) != set(final)
    ):
        raise ValueError(
            "stairs: critic state across model_24.pt/model_49.pt is missing or has unmatched keys"
        )
    cfg = (
        _json(_safe(root, "run/ppo_run_identity.json"))
        .get("baseline_config", {})
        .get("agent", {})
        .get("critic", {})
    )
    if cfg.get("class_name") != "MLPModel":
        raise ValueError(
            "stairs: recorded critic class differs from the native MLPModel producer config"
        )
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    width = native_depth_checkpoint_stamp(TASK)["observation"]["critic"][0]
    module = MLPModel(
        TensorDict({"critic": torch.zeros(1, width)}, batch_size=[1]),
        {"critic": ["critic"]},
        "critic",
        1,
        hidden_dims=tuple(cfg.get("hidden_dims") or ()),
        activation=cfg.get("activation"),
        obs_normalization=bool(cfg.get("obs_normalization")),
    )
    trainable = set(dict(module.named_parameters()))
    if not trainable <= set(init):
        raise ValueError("stairs: critic state misses native trainable parameters")
    moved = buffers = 0
    for key, before in init.items():
        after = final[key]
        if (
            not isinstance(before, torch.Tensor)
            or not isinstance(after, torch.Tensor)
            or before.shape != after.shape
            or before.dtype != after.dtype
        ):
            raise ValueError(f"stairs: critic state shape/dtype drift: {key}")
        if before.is_floating_point():
            if not torch.isfinite(before).all() or not torch.isfinite(after).all():
                raise ValueError(f"stairs: non-finite critic tensor: {key}")
        elif not bool((after >= 0).all()):
            raise ValueError(f"stairs: negative critic buffer: {key}")
        if key in trainable:
            change = float(
                torch.linalg.vector_norm((after.double() - before.double()).reshape(-1))
            )
            if not math.isfinite(change) or change <= 0:
                raise ValueError(
                    f"stairs: trainable critic parameter did not move finitely: {key}"
                )
            moved += 1
        else:
            buffers += (
                1  # normalizer counters/buffers must be finite, not necessarily moved
            )
    return {
        "encoder": readout,
        "critic": {
            "trainable_parameters_moved": moved,
            "normalizer_buffers_finite": buffers,
        },
    }


def _launch_facts(root, run_name):
    """Parse the pre-seal launch record and enforce the sealed-chain ordering contract."""
    if (root / "launch.txt").is_symlink():
        raise ValueError("stairs: launch.txt is a symlink")
    lines = (_safe(root, "launch.txt")).read_text().splitlines()

    def one(prefix):
        hits = [line for line in lines if line.startswith(prefix)]
        if len(hits) != 1:
            raise ValueError(
                f"stairs: launch.txt {prefix.rstrip('=')} stamp missing or ambiguous"
            )
        return hits[0]

    def index(prefix):
        hits = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        return hits[0] if len(hits) == 1 else None

    recipe = re.fullmatch(
        r"robot=Unitree Go2 task=(\S+) arm=b seed=(\d+) envs=(\d+) rollout=(\d+) updates=(\d+) leg1_target=25 leg1_final=model_24\.pt leg1_transitions=2457600 dtype=fp32",
        one("robot=Unitree Go2 "),
    )
    if recipe is None or (
        recipe.group(1),
        *[int(recipe.group(index)) for index in range(2, 6)],
    ) != (TASK, 0, 4096, 24, 50):
        raise ValueError("stairs: launch recipe differs from the fixed smoke budget")
    identity = re.fullmatch(
        r"identity=(\S+) group=(\S+) job_type=(\S+) tags=(\S+)", one("identity=")
    )
    if identity is None:
        raise ValueError("stairs: launch identity stamp is malformed")
    name, group, job_type, tags = identity.groups()
    if name != run_name:
        raise ValueError("stairs: launch run name differs from the native identity")
    if not one("native_log_root=").endswith(f"/rsl_rl/{EXPERIMENT_NAME}/{run_name}"):
        raise ValueError("stairs: launch native log root differs from the run identity")
    job_stamp = one("slurm_job_id=").split("=", 1)[1]
    if not job_stamp.isdigit():
        raise ValueError("stairs: launch slurm job stamp is missing or not a job id")
    job_form = re.fullmatch(
        r"go2-depth\.g1cmd\.smoke\.ppo-stairs-uniformnoise-s0-job([0-9]+)(?:-[0-9]+)?",
        run_name,
    )
    if job_form is not None and job_stamp != job_form.group(1):
        raise ValueError(
            "stairs: launch slurm job stamp differs from the job-form run uid"
        )
    codes = {}
    for stage in ("leg1", "leg2", "stage", "diagnostic", "preview"):
        stamp = one(f"{stage}_exit_code=")
        value = stamp.split("=", 1)[1]
        if not value.isdigit() or int(value) != 0:
            raise ValueError(f"stairs: launch stage {stage} did not succeed: {stamp}")
        codes[f"{stage}_exit_code"] = 0
    leg_ids = [
        one(f"leg{leg}_verified_wandb_run_id=").split("=", 1)[1] for leg in (1, 2)
    ]
    if not leg_ids[0] or leg_ids[0] != leg_ids[1]:
        raise ValueError("stairs: verified W&B id drifted across legs")
    entity = re.fullmatch(
        r"wandb_entity=(\S+) wandb_project=(\S+)", one("wandb_entity=")
    )
    if entity is None:
        raise ValueError("stairs: launch W&B entity/project stamp is malformed")
    if one("gpu_memory_scope=") != "gpu_memory_scope=whole_chain":
        raise ValueError(
            "stairs: GPU capture scope stamp differs from the whole-chain sampler"
        )
    selector = one("gpu_memory_selector=").split("=", 1)[1]
    if not selector or not any(
        line.startswith("gpu_memory_sampler ") and f" -i {selector} -l 1" in line
        for line in lines
    ):
        raise ValueError(
            "stairs: GPU sampler command/selector evidence is missing or inconsistent"
        )
    order = [
        "slurm_job_id=",
        "gpu_memory_start_utc=",
        "leg1 ",
        "leg1_exit_code=",
        "leg2_exit_code=",
        "stage_exit_code=",
        "diagnostic_exit_code=",
        "preview_exit_code=",
        "evidence_handoff=",
        "slurm_output_copy=",
        "wandb_entity=",
        "online_evidence_copy=",
        "gpu_memory_end_utc=",
        SEAL_MARKER,
    ]
    positions = [index(prefix) for prefix in order]
    if any(position is None for position in positions) or positions != sorted(
        positions
    ):
        raise ValueError(
            "stairs: launch evidence ordering broke the sealed-chain lifecycle (trace must span both legs through preview, then stop, then seal)"
        )
    for tail in ("receipt_exit_code=", "check_exit_code=", "chain_state="):
        position = index(tail)
        if position is not None and position < positions[-1]:
            raise ValueError(
                f"stairs: post-seal audit line precedes the seal marker: {tail}"
            )
    copied = re.fullmatch(
        r"online_evidence_copy=producer_to_package bytes=(\d+)",
        one("online_evidence_copy="),
    )
    if copied is None or int(copied.group(1)) <= 0:
        raise ValueError("stairs: online evidence copy stamp is missing or empty")
    return {
        "run_name": name,
        "group": group,
        "job_type": job_type,
        "tags": tags.split(","),
        "wandb_mode": one("container_wandb_mode=").split("=", 1)[1],
        "wandb_run_id": leg_ids[0],
        "wandb_entity": entity.group(1),
        "wandb_project": entity.group(2),
        "gpu_selector": selector,
        "stage_exit_codes": codes,
        "slurm_job_id": job_stamp,
    }


def _stage(root, native):
    stage = _json(_real(root, "stage-result.json"))
    if (stage.get("run_name"), stage.get("wandb_run_id")) != (
        native["run_name"],
        native["pins"]["wandb_run_id"],
    ) or any(
        stage.get(key) != native["pins"][key]
        for key in ("source_commit", "mjlab_commit", "input_sha256")
    ):
        raise ValueError(
            "stairs: stage result identity/pins differ from the native gate"
        )
    if stage.get("checkpoint") != CHECKPOINT or stage.get("checkpoint_sha256") != _sha(
        _safe(root, CHECKPOINT)
    ):
        raise ValueError(
            "stairs: stage result checkpoint path/SHA differs from the sealed bytes"
        )
    artifacts = stage.get("artifacts")
    if (
        not isinstance(artifacts, list)
        or not artifacts
        or any(
            not isinstance(item, str) or not _safe(root, item).is_file()
            for item in artifacts
        )
    ):
        raise ValueError(
            "stairs: stage result artifact list is malformed or missing files"
        )
    return stage


def _stairs_protocol(report):
    """Re-materialize the actual schema2 stairs protocol through the accepted PE14 evaluator resolver."""
    import torch
    from scaldp.training_eval.eval_routed_stratified import (
        DEPTH_PROTOCOL_SOURCE_SHA256,
        _depth_schema,
        derive_depth_protocol,
        protocol_digest,
    )
    from scaldp.config import load_config

    if DEPTH_PROTOCOL_SOURCE_SHA256 != PROTOCOL_SOURCE_SHA256:
        raise ValueError("stairs: evaluator protocol pin differs from the stairs pin")
    path = Path(str(report.get("protocol_checkpoint") or ""))
    if (
        not path.is_absolute()
        or not path.is_file()
        or _sha(path) != PROTOCOL_SOURCE_SHA256
    ):
        raise ValueError(
            "stairs: pinned stairs protocol checkpoint is missing, relative, or changed"
        )
    source = torch.load(path, map_location="cpu", weights_only=False)
    depth = load_config(
        REPO_ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml"
    )
    depth.update(task_id=TASK, terrain_family="stairs")
    config = derive_depth_protocol(
        source["resolved_config"], PROTOCOL_SOURCE_SHA256, TASK, depth
    )
    digest = protocol_digest(config)
    if digest != PROTOCOL_DIGEST:
        raise ValueError(
            "stairs: re-materialized stairs protocol digest drifted from the PE14 pin"
        )
    return config, _depth_schema(config), digest


def _diagnostic(root, receipt, launch=None, expected_source_commit=None):
    """Stairs mirror of the historical diagnostic gate: PROFILE rows x20, explicit incompleteness, materialized protocol pins.

    expected_source_commit names the consumer tree the diagnostic actually ran under. It defaults to
    the receipt's producer source pin (the original one-job chain: evaluator and producer share the
    frozen source); the postprocess-only recovery passes its own consumer commit, because the
    recovery evaluator runs under the changed consumer tree while the producer pins stay untouched.
    """
    from scaldp.training_eval.legacy_identity import condition_fingerprint
    from scaldp.envs.stratified import stratified_difficulty_band

    report = _json(_real(root, "diagnostic.json"))
    config, schema, digest = _stairs_protocol(report)
    if (
        report.get("policy"),
        report.get("task_id"),
        report.get("training_seed"),
        report.get("sampler"),
    ) != ("depth-ppo", TASK, 0, "ode"):
        raise ValueError("stairs: diagnostic policy/task/seed/sampler mismatch")
    if (
        report.get("evaluation_config") != PROFILE
        or report.get("evaluation_complete") is not False
        or not report.get("evaluation_incomplete_reason")
    ):
        raise ValueError(
            "stairs: diagnostic must be an explicitly incomplete mechanics slice"
        )
    if (
        report.get("rows") != [0, 3, 6, 9]
        or report.get(f"{PROFILE}/rows") != [0, 3, 6, 9]
        or report.get("episodes_per_row") != 20
        or report.get(f"{PROFILE}/evaluation_config") != PROFILE
    ):
        raise ValueError("stairs: diagnostic row/episode contract mismatch")
    if (
        report.get("checkpoint") != str(_safe(root, CHECKPOINT))
        or report.get("checkpoint_sha256") != receipt["checkpoint_sha256"]
    ):
        raise ValueError(
            "stairs: diagnostic checkpoint identity differs from the sealed checkpoint"
        )
    if (
        report.get("protocol_checkpoint_sha256") != PROTOCOL_SOURCE_SHA256
        or report.get("protocol_digest") != digest
        or report.get("depth_schema") != schema
    ):
        raise ValueError(
            "stairs: diagnostic protocol/camera schema differs from the re-materialized stairs protocol"
        )
    if (
        report.get("transitions") is not None
        or report.get("transitions_unavailable_reason") != TRANSITION_CLOCK_REASON
    ):
        raise ValueError(
            "stairs: PPO diagnostic transition clock must stay null with its reason"
        )
    prov = _json(_real(root, "diagnostic.provenance.json"))
    if (prov.get("entry_point"), prov.get("site")) != (
        "eval_routed_stratified.py",
        "kit",
    ) or Path(str(prov.get("run_dir"))) != Path(root):
        raise ValueError(
            "stairs: diagnostic provenance identity differs from the package"
        )
    expected_consumer = (
        receipt["source_commit"]
        if expected_source_commit is None
        else expected_source_commit
    )
    if prov.get("source_commit") != expected_consumer or not re.fullmatch(
        r"[0-9a-f]{64}", str(prov.get("resolved_config_sha256"))
    ):
        raise ValueError("stairs: diagnostic provenance pins malformed")
    stamp = (
        str(launch["slurm_job_id"])
        if launch
        else _launch_facts(root, receipt["run_name"])["slurm_job_id"]
    )
    if prov.get("slurm_job_id") != stamp:
        raise ValueError(
            "stairs: diagnostic provenance job differs from the actual launch slurm job stamp"
        )
    uid = str(receipt.get("kit_run_uid") or "")
    job = re.fullmatch(r"job([0-9]+)(?:-[0-9]+)?", uid)
    if job is not None:
        if stamp != job.group(1):
            raise ValueError(
                "stairs: launch slurm job stamp differs from the job-form run uid"
            )
    elif re.fullmatch(r"pid[0-9]+", uid) is None:
        raise ValueError("stairs: run uid is neither a job nor a pid identity")
    terrain = config["terrain"]
    hashes = set()
    for row in (0, 3, 6, 9):
        p = f"{PROFILE}/row_{row}/"
        ident = report.get(p + "condition_identity") or {}
        details = report.get(p + "episodes_detail") or {}
        metadata = report.get(p + "condition_metadata") or {}
        band = list(
            stratified_difficulty_band(
                row, tuple(terrain["difficulty_range"]), terrain["num_rows"]
            )
        )
        if (
            report.get(p + "condition_fingerprint") != condition_fingerprint(ident)
            or ident.get("depth_schema") != schema
            or ident.get("protocol_digest") != digest
            or ident.get("depth_protocol_source")
            != {"checkpoint_sha256": PROTOCOL_SOURCE_SHA256}
        ):
            raise ValueError(
                f"stairs: row {row} condition fingerprint/protocol stamp mismatch"
            )
        if (
            ident.get("condition"),
            ident.get("task_id"),
            ident.get("sampler"),
            ident.get("episodes"),
            ident.get("episode_rule"),
            ident.get("max_episode_steps"),
            ident.get("grid_shape"),
            ident.get("terrain_curriculum"),
            ident.get("terrain_levels_curriculum"),
            ident.get("lateral_command"),
            ident.get("control_frequency_hz"),
        ) != (
            PROFILE,
            TASK,
            "ode",
            20,
            "one_episode_per_env",
            1000,
            [terrain["num_rows"], terrain["num_cols"]],
            False,
            False,
            [0.0, 0.0],
            50.0,
        ):
            raise ValueError(f"stairs: row {row} protocol condition mismatch")
        if (
            (ident.get("command_seed"), ident.get("terrain_seed"))
            != (
                config["evaluation"]["command_seed"],
                config["evaluation"]["terrain_seed"],
            )
            or ident.get("difficulty_range") != band
            or not re.fullmatch(r"[0-9a-f]{64}", str(ident.get("terrain_sha256")))
        ):
            raise ValueError(f"stairs: row {row} seeds/band/terrain identity mismatch")
        hashes.add(ident["terrain_sha256"])
        if (
            report.get(p + "episodes"),
            report.get(p + "max_episode_steps"),
            (report.get(p + "episode_sampling") or {}).get("rule"),
            report.get(p + "terrain_row"),
        ) != (20, 1000, "one_episode_per_env", row):
            raise ValueError(f"stairs: row {row} sampling/row stamp mismatch")
        if (
            (
                metadata.get("terrain_row"),
                metadata.get("terrain_grid_rows"),
                metadata.get("difficulty_source"),
                metadata.get("difficulty_sampling"),
                metadata.get("terrain_difficulty_axis"),
            )
            != (
                row,
                terrain["num_rows"],
                "terrain_row",
                "uniform_per_tile_within_band",
                [0.0, 1.0],
            )
            or not isinstance(metadata.get("sub_terrains"), dict)
            or not metadata["sub_terrains"]
        ):
            raise ValueError(
                f"stairs: row {row} condition metadata disagrees with the stratified row contract"
            )
        if metadata.get("difficulty_range") != band or metadata.get("grid_shape") != [
            terrain["num_rows"],
            terrain["num_cols"],
        ]:
            raise ValueError(
                f"stairs: row {row} metadata band/grid differs from the materialized protocol"
            )
        required = (
            "return_mean",
            "return_std",
            "episode_length_mean",
            "episode_length_max",
            "terminated_fraction",
            "fall_rate",
            "velocity_tracking_error_mean",
            "velocity_tracking_error_yaw_mean",
        )
        values = [report.get(p + key) for key in required]
        if not all(_finite(value) for value in values) or any(
            values[index] < 0 for index in range(1, 8)
        ):
            raise ValueError(
                f"stairs: row {row} required aggregate is nonfinite or negative"
            )
        ratios = (
            "command_progress_efficiency_mean",
            "displacement_efficiency_mean",
            "path_efficiency_mean",
            "straightness_mean",
        )
        if not all(
            report.get(p + key) is None or _finite(report.get(p + key))
            for key in ratios
        ):
            raise ValueError(
                f"stairs: row {row} efficiency ratio is neither finite nor undefined"
            )
        if any(
            len(details.get(key) or []) != 20
            for key in (
                "return",
                "length",
                "terminated",
                "truncated",
                "env_id",
                "path_length",
                "displacement",
            )
        ):
            raise ValueError(f"stairs: row {row} episode details incomplete")
        if details.get("env_id") != list(range(20)):
            raise ValueError(
                f"stairs: row {row} per-env episode records are not one completed episode per environment"
            )
        if not all(
            type(a) is int and type(b) is int and a + b == 1
            for a, b in zip(details["terminated"], details["truncated"])
        ):
            raise ValueError(
                f"stairs: row {row} episodes are not completed terminated/truncated records"
            )
        if not all(_finite(value) and value >= 0 for value in details["length"]):
            raise ValueError(
                f"stairs: row {row} episode lengths are nonfinite or negative"
            )
        if not all(_finite(value) for value in details["return"]):
            raise ValueError(
                f"stairs: row {row} episode returns are nonfinite (finite negative returns are valid mechanics outcomes)"
            )
        if (
            report.get(p + "transitions") is not None
            or report.get(p + "transitions_unavailable_reason")
            != TRANSITION_CLOCK_REASON
        ):
            raise ValueError(
                f"stairs: row {row} transition clock must stay null with its reason"
            )
    if (
        len(hashes) != 1
        or report.get("wandb_run_id") is not None
        or not report.get("wandb_run_id_unavailable_reason")
    ):
        raise ValueError("stairs: diagnostic terrain/W&B provenance mismatch")
    return {"profile": PROFILE, "episodes": 80, "protocol_digest": digest}


def _metrics(root):
    from scaldp.tooling.check_go2_depth_smoke import check_metrics

    return check_metrics("b", _real(root, "run/metrics.jsonl"))


def _media(root, receipt, config, schema, digest):
    from scaldp.tooling.render_go2_depth_smoke_preview import _decode

    clip = _real(root, "final.mp4")
    witness = _real(root, "final.camera.png")
    decoded = _decode(clip, 30)
    side = _json(_real(root, "final.capture.json"))
    expected = {
        "schema_version": "go2-depth-smoke-preview/v2",
        "arm": "b",
        "task_id": TASK,
        "iteration": 49,
        "transitions": BUDGET["transitions"],
        "seed": 0,
        "difficulty": 0.8,
        "seconds": 10,
        "fps": 30,
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "depth_schema": schema,
        "sampler": "deterministic_mean",
        "perturbed": False,
        "source_snapshot": None,
        "wandb_mode": "offline",
        "wandb_publication": "not_requested_standalone_preview",
        "protocol_source_sha256": PROTOCOL_SOURCE_SHA256,
        "protocol_digest": digest,
        "action_bounds": config["diffusion"]["action_bounds"],
    }
    if any(side.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "stairs: final capture sidecar differs from the stairs preview contract"
        )
    if (
        (side.get("frames"), side.get("width"), side.get("height"))
        != (decoded["frames"], decoded["width"], decoded["height"])
        or not _finite(side.get("encoder_fps"))
        or abs(side["encoder_fps"] - decoded["encoder_fps"]) > 0.1
        or abs(decoded["encoder_fps"] - 30) > 0.1
    ):
        raise ValueError(
            "stairs: decoded media disagrees with the capture sidecar or did not decode at 30fps"
        )
    if (
        side.get("input_schema_sha256")
        != hashlib.sha256(
            json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    ):
        raise ValueError(
            "stairs: capture input-schema SHA differs from the depth schema"
        )
    record = side.get("camera_input_witness")
    if (
        not isinstance(record, dict)
        or record.get("path") != "final.camera.png"
        or record.get("sha256") != _sha(witness)
    ):
        raise ValueError(
            "stairs: camera witness path/hash differs from the sidecar record"
        )
    if (
        not all(_finite(record.get(key)) for key in ("min", "max", "std"))
        or not -0.5 <= record["min"] < record["max"] <= 0.5
        or record["std"] <= 0
    ):
        raise ValueError(
            "stairs: camera witness statistics sit outside the schema-2 camera range or show no observable input"
        )
    return {"decoded_frames": decoded["frames"], "witness_sha256": record["sha256"]}


def _online(root, receipt, launch):
    top = _real(root, "online.json")
    producer = _real(root, "run/online.json")
    if _sha(top) != _sha(producer):
        raise ValueError(
            "stairs: package online evidence is not byte-identical to the producer file"
        )
    data = _json(top)
    if set(data) != {
        "online_mode",
        "wandb_run_id",
        "run_name",
        "url",
        "entity",
        "project",
        "group",
        "tags",
        "train_config",
    }:
        raise ValueError(
            "stairs: online evidence key set differs from the P21O producer schema"
        )
    if data["online_mode"] != "online" or launch["wandb_mode"] != "online":
        raise ValueError(
            "stairs: online evidence mode is not the producer-observed online mode"
        )
    if (
        data["wandb_run_id"] != receipt["wandb_run_id"]
        or data["run_name"] != receipt["run_name"]
        or data["group"] != receipt["group"]
    ):
        raise ValueError(
            "stairs: online evidence identity differs from the receipt/native identity"
        )
    if not all(
        isinstance(data[key], str) and data[key] for key in ("url", "entity", "project")
    ) or (data["entity"], data["project"]) != (
        launch["wandb_entity"],
        launch["wandb_project"],
    ):
        raise ValueError(
            "stairs: online entity/project differ from the launch W&B stamps"
        )
    if not all(
        piece in data["url"]
        for piece in (data["entity"], data["project"], data["wandb_run_id"])
    ):
        raise ValueError(
            "stairs: online URL is not coherent with entity/project/run id"
        )
    tags = data["tags"]
    if (
        not isinstance(tags, list)
        or not all(isinstance(tag, str) and tag for tag in tags)
        or not set(launch["tags"]) <= set(tags)
    ):
        raise ValueError("stairs: online tags differ from the launch identity tags")
    train_config = data["train_config"]
    if not isinstance(train_config, dict) or set(train_config) != {
        "experiment_name",
        "run_name",
        "seed",
        "max_iterations",
    }:
        raise ValueError("stairs: online train_config differs from the P21O allowlist")
    if (
        train_config["experiment_name"] != EXPERIMENT_NAME
        or train_config["run_name"] != receipt["run_name"]
        or train_config["seed"] != 0
        or train_config["max_iterations"] not in (25, 50)
    ):
        raise ValueError(
            "stairs: online train_config identity differs (stored leg-1 max_iterations 25 or cumulative 50 are the only truthful values)"
        )
    if any(
        token in json.dumps(data).lower()
        for token in ("api_key", "apikey", "authorization", "secret")
    ):
        raise ValueError("stairs: online evidence carries a credential-shaped string")
    return {
        "online_mode": data["online_mode"],
        "url": data["url"],
        "max_iterations": train_config["max_iterations"],
    }


def receipt(root):
    """Create receipt.json from sealed evidence only; exclusive, fail-closed, no post-seal input."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"stairs: package directory missing: {root}")
    if (root / "receipt.json").exists() or (root / "receipt.json").is_symlink():
        raise ValueError("stairs: receipt.json already exists; refusing to re-receipt")
    native = _native(root)
    launch = _launch_facts(root, native["run_name"])
    stage = _stage(root, native)
    online = _json(_real(root, "run/online.json"))
    if (
        online.get("online_mode") != "online"
        or online.get("wandb_run_id") != native["pins"]["wandb_run_id"]
        or online.get("run_name") != native["run_name"]
    ):
        raise ValueError(
            "stairs: producer online evidence is absent or does not match the native identity"
        )
    uid = re.fullmatch(
        r"go2-depth\.g1cmd\.smoke\.ppo-stairs-uniformnoise-s0-(job[0-9]+(?:-[0-9]+)?|pid[0-9]+)",
        native["run_name"],
    ).group(1)
    legs = [
        json.loads(line)
        for line in (_safe(root, "run/legs.jsonl")).read_text().splitlines()
        if line.strip()
    ]
    data = {
        "schema_version": RECEIPT_SCHEMA,
        **BUDGET,
        "run_name": native["run_name"],
        "kit_run_uid": uid,
        **{key: native["pins"][key] for key in PINS},
        "group": launch["group"],
        "job_type": launch["job_type"],
        "tags": launch["tags"],
        "checkpoint": CHECKPOINT,
        "checkpoint_sha256": _sha(_safe(root, CHECKPOINT)),
        "checkpoints": {
            "run/model_24.pt": _sha(_safe(root, "run/model_24.pt")),
            CHECKPOINT: _sha(_safe(root, CHECKPOINT)),
        },
        "legs": legs,
        "stage": stage,
        "stage_exit_codes": launch["stage_exit_codes"],
        "online": {
            "path": "online.json",
            "producer_path": "run/online.json",
            "online_mode": online["online_mode"],
            "wandb_run_id": online["wandb_run_id"],
            "run_name": online["run_name"],
            "group": launch["group"],
        },
        "sampler": {
            "selector": launch["gpu_selector"],
            "scope": "whole_chain",
            "started_and_stamped": True,
            "stopped_before_seal": True,
            "sealed": True,
        },
        "conformance": CONFORMANCE,
        "audit_trail": AUDIT_TRAIL,
        "artifacts": _artifact_hashes(root),
    }
    temporary = root / "receipt.json.tmp"
    temporary.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, root / "receipt.json")
    return data


def check(root):
    if not (root := Path(root)).is_dir():
        raise ValueError(f"stairs: package directory missing: {root}")
    evidence = _native(root)
    evidence["policy_reload"] = _reload(root)
    evidence["learning"] = _learning(root)
    try:
        launch = _launch_facts(root, evidence["run_name"])
        evidence["receipt"] = _receipt(root, evidence.pop("pins"), launch)
    except ValueError as error:
        raise ValueError(
            f"{error} | native_gate={json.dumps(evidence, sort_keys=True)}"
        ) from error
    sealed = _json(_safe(root, "receipt.json"))
    evidence["diagnostic"] = _diagnostic(root, sealed, launch)
    evidence["metric_updates"] = _metrics(root)
    config, schema, digest = _stairs_protocol(_json(_real(root, "diagnostic.json")))
    evidence["media"] = _media(root, sealed, config, schema, digest)
    evidence["online"] = _online(root, sealed, launch)
    print("DEPTH STAIRS SMOKE ppo PASS")
    return {
        **evidence,
        "gate": "local-complete",
        "server_publication": "not established locally; root verifies the server run after the smoke",
    }


def _attempt_facts(root, run_name, wandb_run_id):
    """Parse the preserved failed attempt's launch audit. Its facts are read from the bytes, never transcribed."""
    lines = (_real(root, "attempt/launch.txt")).read_text().splitlines()

    def one(prefix):
        hits = [line for line in lines if line.startswith(prefix)]
        if len(hits) != 1:
            raise ValueError(
                f"stairs: attempt launch.txt {prefix.rstrip('=')} stamp missing or ambiguous"
            )
        return hits[0]

    def index(prefix):
        hits = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        return hits[0] if len(hits) == 1 else None

    def digit_stamp(prefix, label):
        value = one(prefix).split("=", 1)[1]
        if not value.isdigit():
            raise ValueError(
                f"stairs: attempt launch.txt {label} is missing or not a job id"
            )
        return value

    identity = re.fullmatch(
        r"identity=(\S+) group=(\S+) job_type=(\S+) tags=(\S+)", one("identity=")
    )
    if identity is None or identity.group(1) != run_name:
        raise ValueError(
            "stairs: attempt launch identity differs from the native run identity"
        )
    job_id = digit_stamp("slurm_job_id=", "attempt slurm job stamp")
    if one("gpu_memory_scope=") != "gpu_memory_scope=whole_chain":
        raise ValueError(
            "stairs: attempt GPU trace scope stamp differs from the whole-chain training sampler"
        )
    for stage in ("leg1", "leg2"):
        stamp = one(f"{stage}_exit_code=").split("=", 1)[1]
        if stamp != "0":
            raise ValueError(
                f"stairs: attempt training leg {stage} did not complete: {stage}_exit_code={stamp}"
            )
    leg_ids = [
        one(f"leg{leg}_verified_wandb_run_id=").split("=", 1)[1] for leg in (1, 2)
    ]
    if not all(leg_id == wandb_run_id for leg_id in leg_ids):
        raise ValueError(
            "stairs: attempt verified W&B id drifted or differs from the native identity"
        )
    stage_stamp = one("stage_exit_code=").split("=", 1)[1]
    if not stage_stamp.isdigit() or int(stage_stamp) == 0:
        raise ValueError(
            "stairs: attempt launch claims a successful or malformed stage; the preserved audit must carry the actual failure"
        )
    start, end = index("gpu_memory_start_utc="), index("gpu_memory_end_utc=")
    if start is None or end is None or start >= end:
        raise ValueError(
            "stairs: attempt GPU trace start/end stamps are missing or out of order"
        )
    return {
        "job_id": job_id,
        "group": identity.group(2),
        "job_type": identity.group(3),
        "tags": identity.group(4).split(","),
        "stage_exit_code": int(stage_stamp),
        "training_gpu_trace": {
            "path": "attempt/gpu-memory.csv",
            "scope": "whole_chain",
            "sampled_by_job_id": job_id,
        },
    }


def _recovery_launch_facts(root):
    """Parse the recovery job's pre-seal audit and enforce its sealed-chain ordering contract."""
    lines = (_safe(root, "recovery-launch.txt")).read_text().splitlines()

    def one(prefix):
        hits = [line for line in lines if line.startswith(prefix)]
        if len(hits) != 1:
            raise ValueError(
                f"stairs: recovery-launch.txt {prefix.rstrip('=')} stamp missing or ambiguous"
            )
        return hits[0]

    def index(prefix):
        hits = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        return hits[0] if len(hits) == 1 else None

    recipe = re.fullmatch(
        rf"recovery_recipe=(\S+) consumer_source_commit=([0-9a-f]{{40}}) code_and_diff_tree_sha256=([0-9a-f]{{64}})",
        one("recovery_recipe="),
    )
    if recipe is None or recipe.group(1) != RECOVERY_RECIPE:
        raise ValueError(
            "stairs: recovery recipe/consumer source stamp is missing or malformed"
        )
    pins = re.fullmatch(
        r"producer_pins=([0-9a-f]{40}) ([0-9a-f]{40}) ([0-9a-f]{64})",
        one("producer_pins="),
    )
    if pins is None:
        raise ValueError("stairs: recovery producer pin stamp is missing or malformed")
    job_stamp = one("slurm_job_id=").split("=", 1)[1]
    if not job_stamp.isdigit():
        raise ValueError("stairs: recovery slurm job stamp is missing or not a job id")
    codes = {}
    for stage in ("stage", "diagnostic", "preview"):
        stamp = one(f"{stage}_exit_code=")
        value = stamp.split("=", 1)[1]
        if not value.isdigit() or int(value) != 0:
            raise ValueError(f"stairs: recovery stage {stage} did not succeed: {stamp}")
        codes[f"{stage}_exit_code"] = 0
    if one("gpu_memory_scope=") != "gpu_memory_scope=postprocess":
        raise ValueError(
            "stairs: recovery GPU trace scope stamp differs from the postprocess-only sampler"
        )
    selector = one("gpu_memory_selector=").split("=", 1)[1]
    if not selector or not any(
        line.startswith("gpu_memory_sampler ") and f" -i {selector} -l 1" in line
        for line in lines
    ):
        raise ValueError(
            "stairs: recovery GPU sampler command/selector evidence is missing or inconsistent"
        )
    copies = {}
    empty_rels = {
        rel
        for key, rel in RECOVERY_ATTEMPT_FILES.items()
        if key in RECOVERY_ALLOWED_EMPTY
    }
    for line in (hit for hit in lines if hit.startswith("attempt_evidence_copy=")):
        copied = re.fullmatch(r"attempt_evidence_copy=(\S+) bytes=(\d+)", line)
        if copied is None or (
            int(copied.group(2)) <= 0 and copied.group(1) not in empty_rels
        ):
            raise ValueError(
                f"stairs: recovery attempt evidence copy stamp is malformed or empty: {line}"
            )
        copies[copied.group(1)] = int(copied.group(2))
    if set(copies) != {rel for rel in RECOVERY_ATTEMPT_FILES.values()}:
        raise ValueError(
            "stairs: recovery attempt evidence copies do not cover the preserved attempt audit exactly"
        )
    online_copied = re.fullmatch(
        r"online_evidence_copy=producer_to_package bytes=(\d+)",
        one("online_evidence_copy="),
    )
    if online_copied is None or int(online_copied.group(1)) <= 0:
        raise ValueError(
            "stairs: recovery online evidence copy stamp is missing or empty"
        )
    order = [
        "slurm_job_id=",
        "gpu_memory_start_utc=",
        "stage_exit_code=",
        "diagnostic_exit_code=",
        "preview_exit_code=",
        "gpu_memory_end_utc=",
        SEAL_MARKER,
    ]
    positions = [index(prefix) for prefix in order]
    if any(position is None for position in positions) or positions != sorted(
        positions
    ):
        raise ValueError(
            "stairs: recovery evidence ordering broke the sealed-chain lifecycle (postprocess trace must span stage through preview, then stop, then seal)"
        )
    for tail in ("receipt_exit_code=", "check_exit_code=", "chain_state="):
        position = index(tail)
        if position is not None and position < positions[-1]:
            raise ValueError(
                f"stairs: post-seal audit line precedes the seal marker: {tail}"
            )
    return {
        "recipe": recipe.group(1),
        "consumer_source_commit": recipe.group(2),
        "code_and_diff_tree_sha256": recipe.group(3),
        "producer_pins": pins.groups(),
        "slurm_job_id": job_stamp,
        "gpu_selector": selector,
        "stage_exit_codes": codes,
    }


def _recovery_artifact_hashes(root):
    return {
        key: _sha(_real(root, rel, allow_empty=key in RECOVERY_ALLOWED_EMPTY))
        for key, rel in RECOVERY_STABLE_ARTIFACTS.items()
    }


def _receipt_recovery(root, native):
    path = _safe(root, "receipt.json")
    if not path.is_file():
        raise ValueError("stairs: recovery receipt missing; refusing closed")
    receipt = _json(path)
    if receipt.get("schema_version") != RECOVERY_SCHEMA or any(
        receipt.get(key) != native["pins"].get(key) for key in PINS
    ):
        raise ValueError(
            "stairs: recovery receipt schema/producer pins differ from the native pins"
        )
    if receipt.get("checkpoint") != CHECKPOINT or receipt.get(
        "checkpoint_sha256"
    ) != _sha(_safe(root, CHECKPOINT)):
        raise ValueError(
            "stairs: recovery receipt checkpoint path/SHA differs from the native bytes"
        )
    launch = _recovery_launch_facts(root)
    if launch["producer_pins"] != (
        native["pins"]["source_commit"],
        native["pins"]["mjlab_commit"],
        native["pins"]["input_sha256"],
    ):
        raise ValueError(
            "stairs: recovery producer pin stamp differs from the native pins"
        )
    attempt = _attempt_facts(root, native["run_name"], native["pins"]["wandb_run_id"])
    if {key: receipt.get(key) for key in BUDGET} != BUDGET:
        raise ValueError(
            "stairs: recovery receipt budget identity differs from the fixed smoke budget"
        )
    uid = re.fullmatch(
        r"go2-depth\.g1cmd\.smoke\.ppo-stairs-uniformnoise-s0-(job[0-9]+(?:-[0-9]+)?|pid[0-9]+)",
        native["run_name"],
    ).group(1)
    if (receipt.get("run_name"), receipt.get("kit_run_uid")) != (
        native["run_name"],
        uid,
    ):
        raise ValueError(
            "stairs: recovery receipt run identity/uid differs from the native run"
        )
    if (receipt.get("group"), receipt.get("job_type"), receipt.get("tags")) != (
        attempt["group"],
        attempt["job_type"],
        attempt["tags"],
    ):
        raise ValueError(
            "stairs: recovery receipt W&B identity differs from the preserved attempt identity"
        )
    if receipt.get("checkpoints") != {
        "run/model_24.pt": _sha(_safe(root, "run/model_24.pt")),
        CHECKPOINT: receipt["checkpoint_sha256"],
    }:
        raise ValueError(
            "stairs: recovery receipt checkpoint map differs from the sealed checkpoint bytes"
        )
    if receipt.get("legs") != [
        json.loads(line)
        for line in (_safe(root, "run/legs.jsonl")).read_text().splitlines()
        if line.strip()
    ]:
        raise ValueError(
            "stairs: recovery receipt leg records differ from the native terminal legs"
        )
    if receipt.get("stage") != _stage(root, native):
        raise ValueError(
            "stairs: recovery receipt stage record differs from the sealed stage result"
        )
    if receipt.get("stage_exit_codes") != launch["stage_exit_codes"]:
        raise ValueError(
            "stairs: recovery receipt stage exit codes differ from the recovery launch record"
        )
    expected_attempt = {**attempt, "audit": _recovery_artifact_hashes(root)}
    if receipt.get("original_attempt") != expected_attempt:
        raise ValueError(
            "stairs: recovery receipt original-attempt block differs from the preserved audit and package bytes"
        )
    expected_postprocess = {
        "job_id": launch["slurm_job_id"],
        "recipe": launch["recipe"],
        "consumer_source_commit": launch["consumer_source_commit"],
        "code_and_diff_tree_sha256": launch["code_and_diff_tree_sha256"],
        "gpu_trace": {
            "path": "gpu-memory-postprocess.csv",
            "scope": "postprocess_only",
        },
    }
    if receipt.get("postprocess") != expected_postprocess:
        raise ValueError(
            "stairs: recovery receipt postprocess block differs from the recovery launch record"
        )
    if receipt.get("sampler") != {
        "selector": launch["gpu_selector"],
        "scope": "postprocess_only",
        "started_and_stamped": True,
        "stopped_before_seal": True,
        "sealed": True,
    }:
        raise ValueError(
            "stairs: recovery receipt sampler lifecycle differs from the sealed recovery evidence"
        )
    if receipt.get("conformance") != CONFORMANCE:
        raise ValueError(
            "stairs: recovery receipt conformance claims differ from the local gates"
        )
    if receipt.get("audit_trail") != RECOVERY_AUDIT_TRAIL:
        raise ValueError("stairs: recovery receipt audit-trail contract differs")
    if receipt.get("artifacts") != _recovery_artifact_hashes(root):
        raise ValueError(
            "stairs: recovery receipt artifact hashes differ from the sealed package bytes (post-seal mutation or drift)"
        )
    return {
        "schema_version": RECOVERY_SCHEMA,
        "checkpoint": CHECKPOINT,
        "kit_run_uid": uid,
        "artifacts": len(receipt["artifacts"]),
    }


def _online_recovery(root, receipt):
    top = _real(root, "online.json")
    producer = _real(root, "run/online.json")
    if _sha(top) != _sha(producer):
        raise ValueError(
            "stairs: package online evidence is not byte-identical to the producer file"
        )
    data = _json(top)
    if set(data) != {
        "online_mode",
        "wandb_run_id",
        "run_name",
        "url",
        "entity",
        "project",
        "group",
        "tags",
        "train_config",
    }:
        raise ValueError(
            "stairs: online evidence key set differs from the P21O producer schema"
        )
    if data["online_mode"] != "online":
        raise ValueError(
            "stairs: online evidence mode is not the producer-observed online mode"
        )
    if (
        data["wandb_run_id"] != receipt["wandb_run_id"]
        or data["run_name"] != receipt["run_name"]
        or data["group"] != receipt["group"]
    ):
        raise ValueError(
            "stairs: online evidence identity differs from the receipt/native identity"
        )
    if not all(
        isinstance(data[key], str) and data[key] for key in ("url", "entity", "project")
    ):
        raise ValueError("stairs: online entity/project/url are missing or malformed")
    if not all(
        piece in data["url"]
        for piece in (data["entity"], data["project"], data["wandb_run_id"])
    ):
        raise ValueError(
            "stairs: online URL is not coherent with entity/project/run id"
        )
    tags = data["tags"]
    if (
        not isinstance(tags, list)
        or not all(isinstance(tag, str) and tag for tag in tags)
        or not set(receipt["tags"]) <= set(tags)
    ):
        raise ValueError(
            "stairs: online tags differ from the preserved attempt identity tags"
        )
    train_config = data["train_config"]
    if not isinstance(train_config, dict) or set(train_config) != {
        "experiment_name",
        "run_name",
        "seed",
        "max_iterations",
    }:
        raise ValueError("stairs: online train_config differs from the P21O allowlist")
    if (
        train_config["experiment_name"] != EXPERIMENT_NAME
        or train_config["run_name"] != receipt["run_name"]
        or train_config["seed"] != 0
        or train_config["max_iterations"] not in (25, 50)
    ):
        raise ValueError(
            "stairs: online train_config identity differs (stored leg-1 max_iterations 25 or cumulative 50 are the only truthful values)"
        )
    if any(
        token in json.dumps(data).lower()
        for token in ("api_key", "apikey", "authorization", "secret")
    ):
        raise ValueError("stairs: online evidence carries a credential-shaped string")
    return {
        "online_mode": data["online_mode"],
        "url": data["url"],
        "max_iterations": train_config["max_iterations"],
    }


def receipt_recovery(root):
    """Create the recovery receipt.json from sealed evidence only; exclusive, fail-closed, no post-seal input."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"stairs: package directory missing: {root}")
    if (root / "receipt.json").exists() or (root / "receipt.json").is_symlink():
        raise ValueError("stairs: receipt.json already exists; refusing to re-receipt")
    native = _native(root)
    launch = _recovery_launch_facts(root)
    if launch["producer_pins"] != (
        native["pins"]["source_commit"],
        native["pins"]["mjlab_commit"],
        native["pins"]["input_sha256"],
    ):
        raise ValueError(
            "stairs: recovery producer pin stamp differs from the native pins"
        )
    attempt = _attempt_facts(root, native["run_name"], native["pins"]["wandb_run_id"])
    online = _json(_real(root, "run/online.json"))
    if (
        online.get("online_mode") != "online"
        or online.get("wandb_run_id") != native["pins"]["wandb_run_id"]
        or online.get("run_name") != native["run_name"]
        or online.get("group") != attempt["group"]
    ):
        raise ValueError(
            "stairs: producer online evidence is absent or does not match the native/attempt identity"
        )
    uid = re.fullmatch(
        r"go2-depth\.g1cmd\.smoke\.ppo-stairs-uniformnoise-s0-(job[0-9]+(?:-[0-9]+)?|pid[0-9]+)",
        native["run_name"],
    ).group(1)
    legs = [
        json.loads(line)
        for line in (_safe(root, "run/legs.jsonl")).read_text().splitlines()
        if line.strip()
    ]
    data = {
        "schema_version": RECOVERY_SCHEMA,
        **BUDGET,
        "run_name": native["run_name"],
        "kit_run_uid": uid,
        **{key: native["pins"][key] for key in PINS},
        "group": attempt["group"],
        "job_type": attempt["job_type"],
        "tags": attempt["tags"],
        "checkpoint": CHECKPOINT,
        "checkpoint_sha256": _sha(_safe(root, CHECKPOINT)),
        "checkpoints": {
            "run/model_24.pt": _sha(_safe(root, "run/model_24.pt")),
            CHECKPOINT: _sha(_safe(root, CHECKPOINT)),
        },
        "legs": legs,
        "stage": _stage(root, native),
        "stage_exit_codes": launch["stage_exit_codes"],
        "original_attempt": {**attempt, "audit": _recovery_artifact_hashes(root)},
        "postprocess": {
            "job_id": launch["slurm_job_id"],
            "recipe": launch["recipe"],
            "consumer_source_commit": launch["consumer_source_commit"],
            "code_and_diff_tree_sha256": launch["code_and_diff_tree_sha256"],
            "gpu_trace": {
                "path": "gpu-memory-postprocess.csv",
                "scope": "postprocess_only",
            },
        },
        "online": {
            "path": "online.json",
            "producer_path": "run/online.json",
            "online_mode": online["online_mode"],
            "wandb_run_id": online["wandb_run_id"],
            "run_name": online["run_name"],
            "group": online["group"],
        },
        "sampler": {
            "selector": launch["gpu_selector"],
            "scope": "postprocess_only",
            "started_and_stamped": True,
            "stopped_before_seal": True,
            "sealed": True,
        },
        "conformance": CONFORMANCE,
        "audit_trail": RECOVERY_AUDIT_TRAIL,
        "artifacts": _recovery_artifact_hashes(root),
    }
    temporary = root / "receipt.json.tmp"
    temporary.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, root / "receipt.json")
    return data


def check_recovery(root):
    """Recovery check: native/reload/learning gates, then the recovery receipt, diagnostic, metrics, media and online evidence."""
    if not (root := Path(root)).is_dir():
        raise ValueError(f"stairs: package directory missing: {root}")
    evidence = _native(root)
    evidence["policy_reload"] = _reload(root)
    evidence["learning"] = _learning(root, trace_rel="attempt/gpu-memory.csv")
    try:
        launch = _recovery_launch_facts(root)
        evidence["receipt"] = _receipt_recovery(root, {**evidence})
    except ValueError as error:
        raise ValueError(
            f"{error} | native_gate={json.dumps(evidence, sort_keys=True)}"
        ) from error
    evidence.pop("pins", None)
    sealed = _json(_safe(root, "receipt.json"))
    evidence["original_attempt"] = {
        key: sealed["original_attempt"][key]
        for key in ("job_id", "stage_exit_code", "training_gpu_trace")
    }
    evidence["diagnostic"] = _diagnostic(
        root,
        sealed,
        {"slurm_job_id": launch["slurm_job_id"]},
        expected_source_commit=sealed["postprocess"]["consumer_source_commit"],
    )
    evidence["metric_updates"] = _metrics(root)
    config, schema, digest = _stairs_protocol(_json(_real(root, "diagnostic.json")))
    evidence["media"] = _media(root, sealed, config, schema, digest)
    evidence["online"] = _online_recovery(root, sealed)
    print("DEPTH STAIRS SMOKE ppo RECOVERY PASS")
    return {
        **evidence,
        "gate": "local-recovery-complete",
        "server_publication": "not established locally; root verifies the server run after the recovery",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("check", "receipt", "check-recovery", "receipt-recovery")
    )
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    try:
        command = {
            "check": check,
            "receipt": receipt,
            "check-recovery": check_recovery,
            "receipt-recovery": receipt_recovery,
        }[args.command]
        print(json.dumps(command(args.package), sort_keys=True))
    except ValueError as error:
        print(f"stairs: refused: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
