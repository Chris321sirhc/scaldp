"""Validate and stage native files for bounded Go2 depth smokes."""

import argparse, hashlib, json, os, re, shutil
from pathlib import Path
from scaldp.checkpoints.io import (
    load_checkpoint,
)
from scaldp.runs.naming import wandb_fields

TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
BUDGETS = {"b": (4096, 24, 50), "c": (4096, 24, 50), "d": (4096, 128, 9)}


def _json(path):
    return json.loads(path.read_text())


def _one(paths, label):
    found = list(paths)
    if len(found) != 1:
        raise ValueError(f"{label}: expected one match, found {len(found)}")
    return found[0]


def _run_id(run, arm):
    if arm == "b":
        return _json(run / "ppo_run_identity.json")["wandb_run_id"]
    if arm == "c":
        owner = _one(
            (run / "wandb").glob("offline-run-*"), "c output-local offline run"
        )
        return _one(owner.glob("run-*.wandb"), "c output-local W&B payload").stem[4:]
    return _json(run / "run_complete.json")["wandb_run_id"]


def _owner(root, run_id):
    owner = _one(root.glob(f"offline-run-*-{run_id}"), f"offline W&B run {run_id}")
    payload = owner / f"run-{run_id}.wandb"
    if not payload.is_file() or not payload.stat().st_size:
        raise ValueError(f"offline W&B payload missing for {run_id}")
    return owner


def _complete(run, arm, transitions, updates):
    if arm == "c":
        return
    marker = _json(run / "run_complete.json")
    valid = (
        (
            marker.get("schema_version") == "trudi-run-complete/v2"
            and marker.get("task") == TASK
            and marker.get("profile") == "canonical_reverse_base"
            and marker.get("seed") == 0
        )
        if arm == "d"
        else marker.get("target_transitions") == transitions
    )
    if (
        not valid
        or marker.get("actual_transitions", marker.get("end_transitions"))
        != transitions
        or marker.get("actual_iterations", marker.get("end_iterations")) != updates
    ):
        raise ValueError(f"{arm}: native completion marker differs from smoke budget")
    legs = [
        _json_line(line)
        for line in (run / "legs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not legs or any(
        x.get("ended") != "complete"
        or x.get("end_transitions") != transitions
        or x.get("end_iterations") != updates
        for x in legs
    ):
        raise ValueError(f"{arm}: native leg is incomplete or stopped")


def _json_line(line):
    return json.loads(line)


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def _stairs_pins(ident, run):
    pins = ident.get("producer_provenance")
    patterns = {
        "source_commit": r"[0-9a-f]{40}",
        "mjlab_commit": r"[0-9a-f]{40}",
        "input_sha256": r"[0-9a-f]{64}",
    }
    if (
        not isinstance(pins, dict)
        or set(pins) != set(patterns)
        or any(
            not isinstance(pins.get(key), str)
            or re.fullmatch(pattern, pins[key]) is None
            for key, pattern in patterns.items()
        )
    ):
        raise ValueError(
            "stairs: native producer provenance block is missing or malformed"
        )
    legs = [
        _json_line(line)
        for line in (run / "legs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not legs:
        raise ValueError("stairs: native terminal legs missing")
    for index, leg in enumerate(legs):
        if leg.get("ended") not in ("complete", "stopped", "failed") or any(
            leg.get(key) != value for key, value in pins.items()
        ):
            raise ValueError(
                f"stairs: native leg {index + 1} producer provenance mismatch"
            )
    return pins, legs


def _stairs_actor_state_ok(state, actor_cfg, camera_shape):
    """Schema-2 native CNNModel actor layout, derived from the run's own recorded config.

    The native producer keys its actor state after module names (obs_normalizer,
    distribution, mlp, cnns.camera); no key contains "actor". Anchor on the tensors whose
    shapes the recorded producer config and schema stamp determine.
    """
    import torch

    if not isinstance(state, dict) or not state or not isinstance(actor_cfg, dict):
        return False
    hidden, cnn = actor_cfg.get("hidden_dims"), actor_cfg.get("cnn_cfg") or {}
    channels, kernels = cnn.get("output_channels"), cnn.get("kernel_size")
    if (
        not isinstance(hidden, list)
        or not hidden
        or not isinstance(channels, list)
        or len(channels) != 3
        or not isinstance(kernels, list)
        or len(kernels) != 3
        or not isinstance(camera_shape, list)
        or not camera_shape
    ):
        return False
    anchors = {
        "obs_normalizer._mean": (1, 47),
        "distribution.std_param": (12,),
        "cnns.camera.0.weight": (channels[0], camera_shape[0], kernels[0], kernels[0]),
        "cnns.camera.2.weight": (channels[1], channels[0], kernels[1], kernels[1]),
        "cnns.camera.4.weight": (channels[2], channels[1], kernels[2], kernels[2]),
        "mlp.0.weight": (hidden[0], 47 + channels[2]),
        f"mlp.{2 * len(hidden)}.weight": (12, hidden[-1]),
    }
    return all(
        torch.is_tensor(state.get(key)) and tuple(state[key].shape) == shape
        for key, shape in anchors.items()
    )


def stage_stairs_schema2(source_run, package, *, wandb_run_id):
    """Stage native stairs PPO files; this rehearses transport, not schema acceptance."""
    run, package = Path(source_run), Path(package)
    if run.is_symlink() or not run.is_dir():
        raise ValueError("stairs: source run must be a real directory")
    for path in run.rglob("*"):
        if path.is_symlink() and (
            not path.exists() or not path.resolve().is_relative_to(run.resolve())
        ):
            raise ValueError(
                f"stairs: linked input is broken or escapes source: {path}"
            )
    ident = _json(run / "ppo_run_identity.json")
    marker = _json(run / "run_complete.json")
    pins, legs = _stairs_pins(ident, run)
    name = ident.get("run_name", "")
    named = re.fullmatch(
        r"go2-depth\.g1cmd\.smoke\.ppo-stairs-uniformnoise-s0-(?P<uid>job[0-9]+(?:-[0-9]+)?|pid[0-9]+)",
        name,
    )
    if not named:
        raise ValueError("stairs: unexpected native run identity")
    task = "Unitree-Go2-Stairs-G1Cmd-Depth"
    if (
        ident.get("wandb_run_id") != wandb_run_id
        or not wandb_run_id
        or run.name != name
    ):
        raise ValueError("stairs: producer task/W&B identity mismatch")
    cfg = ident.get("baseline_config", {})
    envs = cfg.get("env", {}).get("scene", {}).get("num_envs")
    agent = cfg.get("agent", {})
    steps = agent.get("num_steps_per_env")
    if (
        envs != 4096
        or steps != 24
        or agent.get("seed") != 0
        or str(agent.get("logger", "")).lower() != "wandb"
    ):
        raise ValueError("stairs: producer env/rollout/W&B identity mismatch")
    total, updates = marker.get("target_transitions"), marker.get("target_iterations")
    if (
        type(total) is not int
        or type(updates) is not int
        or total != envs * steps * updates
        or marker.get("end_transitions") != total
        or marker.get("end_iterations") != updates
    ):
        raise ValueError("stairs: native completion clocks mismatch")
    history = ident.get("target_history", [])
    fields = (
        "leg",
        "ended",
        "start_transitions",
        "start_iterations",
        "target_transitions",
        "target_iterations",
        "end_transitions",
        "end_iterations",
    )
    if (
        not isinstance(history, list)
        or len(history) != len(legs)
        or any(
            any(saved.get(key) != leg.get(key) for key in fields)
            for saved, leg in zip(history, legs)
        )
    ):
        raise ValueError("stairs: native terminal leg history mismatch")
    leg = legs[-1]
    if (
        not history
        or history[-1].get("ended") != "complete"
        or leg.get("ended") != "complete"
        or any(
            leg.get(k) != marker.get(k) or history[-1].get(k) != marker.get(k)
            for k in (
                "target_transitions",
                "target_iterations",
                "end_transitions",
                "end_iterations",
            )
        )
    ):
        raise ValueError("stairs: terminal native leg mismatch")
    import yaml

    agent_yaml = yaml.load(
        (run / "params/agent.yaml").read_text(), Loader=yaml.BaseLoader
    )
    env_yaml = yaml.load((run / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    if (
        env_yaml.get("scene", {}).get("num_envs") != "4096"
        or agent_yaml.get("num_steps_per_env") != "24"
        or agent_yaml.get("seed") != "0"
    ):
        raise ValueError("stairs: native params differ from producer identity")
    checkpoints = sorted(run.glob("model_[0-9]*.pt"), key=lambda p: int(p.stem[6:]))
    if not checkpoints:
        raise ValueError("stairs: native checkpoint missing")
    checkpoint = checkpoints[-1]
    payload = load_checkpoint(checkpoint, map_location="cpu")
    index = int(checkpoint.stem[6:])
    state = payload.get("actor_state_dict")
    from scaldp.training_eval.depth_adapters import native_depth_checkpoint_stamp

    stamp = native_depth_checkpoint_stamp(task)
    if (
        payload.get("iter") != index
        or index + 1 != updates
        or not _stairs_actor_state_ok(
            state, agent.get("actor"), stamp.get("observation", {}).get("camera")
        )
        or (payload.get("infos") or {}).get("depth_schema") != stamp
    ):
        raise ValueError("stairs: native actor checkpoint clock/state mismatch")
    files = [
        run / x
        for x in (
            "ppo_run_identity.json",
            "run_complete.json",
            "legs.jsonl",
            "params/agent.yaml",
            "params/env.yaml",
        )
    ]
    files += [checkpoint]
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"stairs: native artifact incomplete: {path.name}")
    pins["wandb_run_id"] = ident["wandb_run_id"]
    if package.exists():
        raise ValueError(f"staging destination exists: {package}")
    shutil.copytree(run, package / "run", symlinks=False)
    copied = package / "run" / checkpoint.name
    if _sha(copied) != _sha(checkpoint) or any(
        not (package / "run" / p.relative_to(run)).is_file()
        or not (package / "run" / p.relative_to(run)).stat().st_size
        for p in files
    ):
        shutil.rmtree(package)
        raise ValueError("stairs: staged checkpoint SHA differs from source")
    return {
        "invocation": "stage-stairs-schema2",
        "transport_rehearsal": "local_staging_only",
        "kit_run_uid": named.group("uid"),
        "schema2_acceptance": "not_established",
        "run_name": name,
        **pins,
        "checkpoint": str(copied.relative_to(package)),
        "checkpoint_sha256": _sha(copied),
        "artifacts": [str(Path("run") / p.relative_to(run)) for p in files],
    }


def stage_evidence(arm, source_run, package, *, wandb_root=None):
    if arm not in BUDGETS:
        raise ValueError(f"unknown smoke arm: {arm}")
    run, package = Path(source_run), Path(package)
    if not run.is_dir():
        raise ValueError(f"{arm}: native run missing: {run}")
    envs, rollout, updates = BUDGETS[arm]
    transitions = envs * rollout * updates
    algo = {"b": "ppo", "c": "dagger", "d": "trudi-base"}[arm]
    if not re.fullmatch(
        rf"go2\.g1cmd\.smoke\.{algo}-mixed-uniformnoise-s0-job[0-9]+-0", run.name
    ):
        raise ValueError(f"{arm}: unexpected native identity {run.name}")
    _complete(run, arm, transitions, updates)
    checkpoint = (
        run / ({"b": "model_49.pt", "c": "model_final.pt", "d": "model_final.pt"}[arm])
    )
    if not checkpoint.is_file():
        raise ValueError(f"{arm}: native checkpoint missing")
    identity = _json(run / "ppo_run_identity.json") if arm == "b" else {}
    cfg = identity.get("baseline_config", {})
    if arm == "b" and (
        not (run / "params/agent.yaml").is_file()
        or cfg.get("env", {}).get("scene", {}).get("num_envs") != envs
        or cfg.get("agent", {}).get("num_steps_per_env") != rollout
        or cfg.get("agent", {}).get("actor", {}).get("class_name") != "CNNModel"
    ):
        raise ValueError("b: PPO config/parameters differ from smoke budget")
    try:
        payload = load_checkpoint(checkpoint, map_location="cpu")
    except Exception as error:
        raise ValueError(f"{arm}: native checkpoint is unreadable") from error
    if arm == "b":
        model_state = payload.get("actor_state_dict", payload.get("model_state_dict"))
        if (
            payload.get("iter") != 49
            or not isinstance(model_state, dict)
            or not model_state
        ):
            raise ValueError("b: model_49 progress/payload invalid")
    elif arm == "c":
        from scaldp.runs.depth_dagger import (
            DepthDaggerRunner,
        )

        config, _ = DepthDaggerRunner._validate_payload(payload)
        clocks = payload.get("clocks", {})
        training = config.get("training", {})
        if (
            config.get("task_id") != TASK
            or config.get("resolved_num_envs") != envs
            or training.get("rollout_steps") != rollout
            or training.get("total_transitions") != transitions
            or clocks.get("completed_cycles") != updates
            or clocks.get("transitions") != transitions
            or clocks.get("optimizer_steps", 0) < 1
        ):
            raise ValueError("c: DAgger config/clocks differ from smoke budget")
    else:
        import yaml

        cfg = yaml.safe_load((run / "resolved_config.yaml").read_text())
        if (
            cfg.get("task_id") != TASK
            or cfg.get("resolved_num_envs") != envs
            or cfg.get("training", {}).get("rollout_steps") != rollout
            or cfg.get("training", {}).get("total_transitions") != transitions
            or cfg.get("seed") != 0
            or payload.get("global_transitions") != transitions
            or payload.get("iteration") != updates
        ):
            raise ValueError("d: config/checkpoint progress differs from smoke budget")
    run_id = _run_id(run, arm)
    owner = _owner(Path(wandb_root) if wandb_root else run / "wandb", run_id)
    staged = package / "run"
    if staged.exists():
        raise ValueError(f"staging destination exists: {staged}")
    package.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run, staged, symlinks=True)
    if owner.parent != run / "wandb":
        (staged / "wandb").mkdir(exist_ok=True)
        shutil.copytree(owner, staged / "wandb" / owner.name, symlinks=True)
    return {
        "arm": arm,
        "run_id": run_id,
        "original_run_dir": str(run.resolve()),
        "original_checkpoint": str(checkpoint.resolve()),
        "checkpoint": str((staged / checkpoint.name).resolve()),
        "checkpoint_sha256": _sha(checkpoint),
        "transitions": transitions,
        "updates": updates,
    }


def _verify_c(run):
    clip = run / "videos/final-smoke_4915200.mp4"
    side = clip.with_suffix(".capture.json")
    data = _json(side)
    if data != {
        "variant": "final-smoke",
        "task_id": TASK,
        "iteration": 50,
        "transitions": 4915200,
        "seed": 0,
        "difficulty": 0.8,
        "fps": 30,
        "seconds": 10,
    }:
        raise ValueError("c: existing preview sidecar differs from smoke contract")
    rows = [
        _json_line(x)
        for x in (run / "metrics.jsonl").read_text().splitlines()
        if x.strip()
    ]
    video = status = False
    video = any(
        x.get("iteration") == 50
        and x.get("transitions") == 4915200
        and Path(x.get("media/clip", {}).get("path", "/missing")).name == clip.name
        for x in rows
    )
    status = any(
        x.get("iteration") == 50
        and x.get("transitions") == 4915200
        and (
            x.get("media/clip_attempts"),
            x.get("media/clip_written"),
            x.get("media/clip_failed"),
        )
        == (1, 1, 0)
        for x in rows
    )
    if not clip.is_file() or not video or not status:
        raise ValueError("c: existing clip or training media status is incomplete")
    from scaldp.tooling.render_go2_depth_smoke_preview import _decode

    return _decode(clip, 30)


def write_receipt(arm, package, train_exit=0, diagnostic_exit=0, preview_exit=0):
    package = Path(package)
    dest = package / "smoke_complete.json"
    launch = (package / "launch.txt").read_text()
    stage = json.loads(
        next(x[13:] for x in launch.splitlines() if x.startswith("stage_result="))
    )
    if (
        arm not in BUDGETS
        or (train_exit, diagnostic_exit, preview_exit) != (0, 0, 0)
        or dest.exists()
    ):
        raise ValueError("receipt requires successful stages and no prior receipt")
    if "container_wandb_mode=offline" not in launch:
        raise ValueError("container W&B mode was not recorded as offline")
    if stage.get("arm") != arm:
        raise ValueError("staged arm differs from receipt arm")
    diag = _json(package / "diagnostic.json")
    if diag.get("task_id") != TASK or diag.get("checkpoint_sha256") != stage.get(
        "checkpoint_sha256"
    ):
        raise ValueError("diagnostic task/checkpoint identity differs")
    identity = re.search(
        r"identity=(\S+) group=(\S+) job_type=(\S+) tags=(\S+)", launch
    )
    commit = re.search(
        r"code_commit=([0-9a-f]{40}) code_and_diff_tree_sha256=([0-9a-f]{64})", launch
    )
    if not identity or not commit:
        raise ValueError("launch identity/commit stamps are missing")
    name, group, job_type, tags = identity.groups()
    algo = {"b": "ppo", "c": "dagger", "d": "trudi-base"}[arm]
    if (
        not name.startswith(f"go2.g1cmd.smoke.{algo}-")
        or group
        != wandb_fields(
            TASK, algo=algo, profile="go2-depth", terrain="mixed", mode="uniformnoise"
        )["group"]
        or job_type != algo
        or Path(stage["original_run_dir"]).name != name
    ):
        raise ValueError("launch/staged run identity differs from smoke arm")
    run = package / "run"
    checkpoint = (
        run / ({"b": "model_49.pt", "c": "model_final.pt", "d": "model_final.pt"}[arm])
    )
    media = (
        package / "final-smoke.mp4"
        if arm != "c"
        else run / "videos/final-smoke_4915200.mp4"
    )
    capture = media.with_suffix(".capture.json")
    if _sha(checkpoint) != stage.get("checkpoint_sha256"):
        raise ValueError("staged checkpoint changed after validation")
    if arm == "c":
        _verify_c(run)
    else:
        side = _json(capture)
        iteration = BUDGETS[arm][2] - (arm == "b")
        transitions = BUDGETS[arm][0] * BUDGETS[arm][1] * BUDGETS[arm][2]
        sampler = "deterministic_mean" if arm == "b" else "ode"
        if (
            any(
                side.get(k) != v
                for k, v in {
                    "schema_version": "go2-depth-smoke-preview/v1",
                    "arm": arm,
                    "task_id": TASK,
                    "iteration": iteration,
                    "transitions": transitions,
                    "seed": 0,
                    "difficulty": 0.8,
                    "seconds": 10,
                    "fps": 30,
                    "checkpoint_sha256": stage["checkpoint_sha256"],
                    "sampler": sampler,
                    "perturbed": False,
                    "source_snapshot": None,
                    "wandb_mode": "offline",
                    "wandb_publication": "not_requested_standalone_preview",
                }.items()
            )
            or not side.get("depth_schema")
            or side.get("frames", 0) < 1
            or side.get("width", 0) < 1
            or side.get("height", 0) < 1
            or side.get("encoder_fps") != 30
        ):
            raise ValueError("standalone preview sidecar differs from smoke contract")
    paths = {
        "launch": "launch.txt",
        "input_hashes": "input-hashes.sha256",
        "diagnostic": "diagnostic.json",
        "diagnostic_provenance": "diagnostic.provenance.json",
        "logging": "run/logging.json",
        "metrics": "run/metrics.jsonl",
        "checkpoint": str(checkpoint.relative_to(package)),
        "wandb_payload": f"run/wandb/offline-run-*-{stage['run_id']}/run-{stage['run_id']}.wandb",
        "final_smoke": str(media.relative_to(package)),
        "capture": str(capture.relative_to(package)),
    }
    paths.update(
        {
            "depth_encoder_init": "run/depth_encoder_init.pt",
            "gpu_memory": "gpu-memory.csv",
        }
    )
    paths.update(
        {"native_complete": "run/run_complete.json", "legs": "run/legs.jsonl"}
        if arm in "bd"
        else {}
    )
    paths.update(
        {
            "ppo_identity": "run/ppo_run_identity.json",
            "params_agent": "run/params/agent.yaml",
            "params_env": "run/params/env.yaml",
        }
        if arm == "b"
        else {}
    )
    paths.update(
        {
            "provenance": "run/provenance.json",
            "resolved_config": "run/resolved_config.yaml",
        }
        if arm == "d"
        else {}
    )
    payload = {}
    for key, rel in paths.items():
        path = (
            _one(package.glob(rel), f"receipt artifact {key}")
            if "*" in rel
            else package / rel
        )
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"receipt artifact missing/empty: {rel}")
        payload[key] = _sha(path)
    envs, rollout, updates = BUDGETS[arm]
    transitions = envs * rollout * updates
    receipt = {
        "schema_version": "go2-depth-smoke-complete/v1",
        "arm": arm,
        "task_id": TASK,
        "seed": 0,
        "num_envs": envs,
        "rollout_steps": rollout,
        "updates": updates,
        "transitions": transitions,
        "source_commit": commit.group(1),
        "code_and_diff_tree_sha256": commit.group(2),
        "wandb_mode": "offline",
        "wandb_run_id": stage["run_id"],
        "train_exit_code": train_exit,
        "diagnostic_exit_code": diagnostic_exit,
        "preview_exit_code": preview_exit,
        "run_name": name,
        "group": group,
        "job_type": job_type,
        "tags": tags,
        "original_run_dir": stage["original_run_dir"],
        "original_checkpoint": stage["original_checkpoint"],
        "artifacts": payload,
    }
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    os.replace(temp, dest)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=("stage", "receipt", "verify-c", "stage-stairs-schema2")
    )
    p.add_argument("paths", nargs="+")
    p.add_argument("--wandb-root", type=Path)
    p.add_argument("--wandb-run-id")
    a = p.parse_args()
    if a.command == "stage-stairs-schema2":
        if len(a.paths) != 2 or not a.wandb_run_id:
            p.error("stage-stairs-schema2 needs source, package, and --wandb-run-id")
        print(
            json.dumps(
                stage_stairs_schema2(*a.paths, wandb_run_id=a.wandb_run_id),
                sort_keys=True,
            )
        )
        return
    if not a.paths or a.paths[0] not in BUDGETS:
        p.error("historical commands require an arm")
    arm, a.paths = a.paths[0], a.paths[1:]
    count = 2 if a.command == "stage" else 1
    if len(a.paths) != count:
        p.error("stage needs source run and package; receipt/verify-c need one path")
    if a.command == "verify-c" and arm != "c":
        p.error("verify-c is only for arm c")
    result = (
        stage_evidence(arm, a.paths[0], a.paths[1], wandb_root=a.wandb_root)
        if a.command == "stage"
        else _verify_c(Path(a.paths[0]))
        if a.command == "verify-c"
        else write_receipt(arm, a.paths[0])
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
