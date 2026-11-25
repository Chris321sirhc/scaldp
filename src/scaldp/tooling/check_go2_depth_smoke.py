"""Read-only validation of the fixed Go2 depth smoke package."""

import hashlib, json, math, re, yaml
from pathlib import Path
from scaldp.checkpoints.io import (
    load_checkpoint,
)
from scaldp.runs.naming import wandb_fields
from scaldp.tooling.go2_depth_smoke_evidence import BUDGETS, TASK

ALGO = {"b": "ppo", "c": "dagger", "d": "trudi-base"}
COMMON = {
    "launch": "launch.txt",
    "input_hashes": "input-hashes.sha256",
    "diagnostic": "diagnostic.json",
    "diagnostic_provenance": "diagnostic.provenance.json",
    "logging": "run/logging.json",
    "metrics": "run/metrics.jsonl",
    "depth_encoder_init": "run/depth_encoder_init.pt",
    "gpu_memory": "gpu-memory.csv",
}
ARM_FILES = {
    "b": {
        "checkpoint": "run/model_49.pt",
        "native_complete": "run/run_complete.json",
        "legs": "run/legs.jsonl",
        "ppo_identity": "run/ppo_run_identity.json",
        "params_agent": "run/params/agent.yaml",
        "params_env": "run/params/env.yaml",
        "final_smoke": "final-smoke.mp4",
        "capture": "final-smoke.capture.json",
    },
    "c": {
        "checkpoint": "run/model_final.pt",
        "final_smoke": "run/videos/final-smoke_4915200.mp4",
        "capture": "run/videos/final-smoke_4915200.capture.json",
    },
    "d": {
        "checkpoint": "run/model_final.pt",
        "native_complete": "run/run_complete.json",
        "legs": "run/legs.jsonl",
        "provenance": "run/provenance.json",
        "resolved_config": "run/resolved_config.yaml",
        "final_smoke": "final-smoke.mp4",
        "capture": "final-smoke.capture.json",
    },
}


def _json(path):
    return json.loads(path.read_text())


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _depth_protocol():
    from scaldp.training_eval.eval_routed_stratified import (
        DEPTH_PROTOCOL_SOURCE_SHA256,
        _depth_schema,
        derive_depth_protocol,
        protocol_digest,
    )
    import torch
    from scaldp.training_eval.depth_adapters import load_historical_depth_eval_config

    source_path = Path("/workspace/artifacts/kit-eval-protocol/model_144179200.pt")
    _require(
        source_path.is_file() and _sha(source_path) == DEPTH_PROTOCOL_SOURCE_SHA256,
        "pinned protocol checkpoint missing or changed",
    )
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    depth = load_historical_depth_eval_config(
        Path(__file__).resolve().parents[3]
        / "configs/trudi/candidate_a_go2_depth_smoke.yaml"
    )
    config = derive_depth_protocol(
        source["resolved_config"], DEPTH_PROTOCOL_SOURCE_SHA256, TASK, depth
    )
    return config, _depth_schema(config), protocol_digest(config)


def _check_diagnostic(arm, root, receipt, run):
    from scaldp.training_eval.legacy_identity import condition_fingerprint
    from scaldp.envs.stratified import stratified_difficulty_band

    config, schema, digest = _depth_protocol()
    report = _json(root / "diagnostic.json")
    prefix = "routed_stratified_v2"
    policy = {"b": "depth-ppo", "c": "depth-dagger", "d": "depth-trudi"}[arm]
    checkpoint = root / ARM_FILES[arm]["checkpoint"]
    _require(
        report.get("policy") == policy
        and report.get("task_id") == TASK
        and report.get("training_seed") == 0
        and report.get("sampler") == "ode",
        "diagnostic policy/task/seed/sampler mismatch",
    )
    _require(
        report.get("evaluation_config") == prefix
        and report.get("evaluation_complete") is False
        and bool(report.get("evaluation_incomplete_reason")),
        "diagnostic must be explicitly incomplete",
    )
    _require(
        report.get("rows") == [0, 3, 6, 9]
        and report.get(prefix + "/rows") == [0, 3, 6, 9]
        and report.get("episodes_per_row") == 20
        and report.get(prefix + "/evaluation_config") == prefix,
        "diagnostic row/episode contract mismatch",
    )
    checkpoint_path = Path(report.get("checkpoint", "/"))
    _require(
        report.get("checkpoint_sha256")
        == receipt["artifacts"]["checkpoint"]
        == _sha(checkpoint)
        and checkpoint_path.is_absolute()
        and checkpoint_path.parts[-4:] == ("smokes", arm, "run", checkpoint.name),
        "diagnostic checkpoint identity mismatch",
    )
    _require(
        report.get("protocol_checkpoint_sha256")
        == "21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce"
        and report.get("protocol_digest")
        == digest
        == "89a61911e147534b5f44d97a27ea6aae07bec985abae4d672ad0afa95f86196a"
        and report.get("depth_schema") == schema,
        "diagnostic protocol/camera schema mismatch",
    )
    total = receipt["transitions"]
    if arm == "b":
        _require(
            report.get("transitions") is None
            and report.get("transitions_unavailable_reason")
            == "checkpoint carries no transition clock",
            "PPO report transition clock must retain its reason",
        )
    else:
        _require(
            report.get("transitions") == total,
            "diagnostic transition clock differs from receipt",
        )
    prov = _json(root / "diagnostic.provenance.json")
    expected_dir = f"/workspace/logs/herdr-scratch/go2-depth/smokes/{arm}"
    _require(
        prov.get("entry_point") == "eval_routed_stratified.py"
        and prov.get("site") == "kit"
        and prov.get("run_dir") == expected_dir
        and re.fullmatch(r"[0-9a-f]{40}", prov.get("source_commit", ""))
        and re.fullmatch(r"[0-9a-f]{64}", prov.get("resolved_config_sha256", "")),
        "diagnostic provenance identity malformed",
    )
    _require(
        prov.get("slurm_job_id")
        == re.search(r"-job([0-9]+)-0$", receipt["run_name"]).group(1),
        "diagnostic provenance job differs from checkpoint run",
    )
    terrain = config["terrain"]
    expected_ranges = {
        row: list(
            stratified_difficulty_band(
                row, tuple(terrain["difficulty_range"]), terrain["num_rows"]
            )
        )
        for row in (0, 3, 6, 9)
    }
    families = {"stairs", "slopes", "rough", "waves"}
    hashes = set()
    for row in (0, 3, 6, 9):
        p = f"{prefix}/row_{row}/"
        ident = report.get(p + "condition_identity") or {}
        details = report.get(p + "episodes_detail") or {}
        cmap = report.get(p + "condition_metadata", {}).get("column_map") or []
        _require(
            report.get(p + "condition_fingerprint") == condition_fingerprint(ident)
            and ident.get("depth_schema") == schema
            and ident.get("task_id") == TASK
            and ident.get("sampler") == "ode",
            "row condition fingerprint/schema mismatch",
        )
        _require(
            all(
                ident.get(k) == v
                for k, v in {
                    "condition": prefix,
                    "episodes": 20,
                    "episode_rule": "one_episode_per_env",
                    "max_episode_steps": 1000,
                    "grid_shape": [terrain["num_rows"], terrain["num_cols"]],
                    "command_seed": config["evaluation"]["command_seed"],
                    "terrain_seed": config["evaluation"]["terrain_seed"],
                    "terrain_curriculum": True,
                    "terrain_levels_curriculum": False,
                    "difficulty_range": expected_ranges[row],
                    "lateral_command": [0.0, 0.0],
                    "control_frequency_hz": 50.0,
                }.items()
            )
            and re.fullmatch(r"[0-9a-f]{64}", ident.get("terrain_sha256", "")),
            "row protocol condition mismatch",
        )
        hashes.add(ident["terrain_sha256"])
        _require(
            report.get(p + "episodes") == 20
            and report.get(p + "max_episode_steps") == 1000
            and report.get(p + "episode_sampling", {}).get("rule")
            == "one_episode_per_env"
            and report.get(p + "terrain_row") == row,
            "row sampling/band mismatch",
        )
        _require(
            len(cmap) == 20
            and [x.get("column") for x in cmap] == list(range(20))
            and {x.get("family") for x in cmap} == families,
            "row column allocation incomplete",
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
        values = [report.get(p + k) for k in required]
        _require(
            all(_finite_number(x) for x in values)
            and all(values[i] >= 0 for i in (1, 2, 3, 4, 5, 6, 7)),
            "required diagnostic aggregate is nonfinite",
        )
        ratios = (
            "command_progress_efficiency_mean",
            "displacement_efficiency_mean",
            "path_efficiency_mean",
            "straightness_mean",
        )
        _require(
            all(
                report.get(p + k) is None or _finite_number(report.get(p + k))
                for k in ratios
            ),
            "diagnostic ratio is neither finite nor undefined",
        )
        names = (
            "return",
            "length",
            "terminated",
            "truncated",
            "env_id",
            "terrain_row",
            "terrain_column",
            "family",
        )
        _require(
            all(len(details.get(k, [])) == 20 for k in names),
            "diagnostic episode details incomplete",
        )
        _require(
            details["env_id"] == details["terrain_column"] == list(range(20))
            and details["terrain_row"] == [row] * 20
            and all(details["family"][i] == cmap[i]["family"] for i in range(20)),
            "spawn-excluded tile allocation mismatch",
        )
        _require(
            all(
                type(a) is int and type(b) is int and a + b == 1
                for a, b in zip(details["terminated"], details["truncated"])
            )
            and all(_positive_or_zero(x) for x in details["length"])
            and all(_finite_number(x) for x in details["return"]),
            "diagnostic episodes are not completed finite records",
        )
        if arm == "b":
            _require(
                report.get(p + "transitions") is None
                and report.get(p + "transitions_unavailable_reason")
                == "checkpoint carries no transition clock",
                "PPO row transition clock must retain its reason",
            )
        else:
            _require(
                report.get(p + "transitions") == total,
                "row transition clock differs from receipt",
            )
    _require(
        len(hashes) == 1
        and report.get("wandb_run_id") is None
        and bool(report.get("wandb_run_id_unavailable_reason")),
        "diagnostic terrain/W&B provenance mismatch",
    )


def _positive_or_zero(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _smoke_readout(arm, root, checkpoint, metrics_path, trace_path="gpu-memory.csv"):
    import torch

    initial = torch.load(
        root / "run/depth_encoder_init.pt", map_location="cpu", weights_only=True
    )
    if arm == "b":
        state = checkpoint.get("actor_state_dict")
        prefix = "cnns.camera."
    elif arm == "c":
        state = checkpoint.get("student")
        prefix = "cnns.camera."
    else:
        state = checkpoint.get("actor")
        prefix = "forward_score.depth_encoder."
    if arm == "b" and not isinstance(state, dict):
        state = checkpoint.get("model_state_dict")
        prefix = "actor.cnns.camera."
    _require(
        isinstance(initial, dict) and isinstance(state, dict),
        "initial/final depth encoder state missing",
    )
    final = {
        k[len(prefix) :]: v
        for k, v in state.items()
        if isinstance(k, str) and k.startswith(prefix)
    }
    _require(
        initial and final and set(initial) == set(final),
        "initial/final depth encoder parameter keys differ",
    )
    parameters = {}
    for key, before in initial.items():
        after = final[key]
        _require(
            isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor),
            f"non-tensor encoder parameter: {key}",
        )
        _require(
            before.shape == after.shape
            and before.dtype == after.dtype
            and before.is_floating_point(),
            f"encoder parameter shape/dtype mismatch: {key}",
        )
        _require(
            torch.isfinite(before).all() and torch.isfinite(after).all(),
            f"non-finite encoder parameter: {key}",
        )
        change = float(
            torch.linalg.vector_norm((after.double() - before.double()).reshape(-1))
        )
        norm = float(torch.linalg.vector_norm(after.double().reshape(-1)))
        _require(
            math.isfinite(change) and change > 0 and math.isfinite(norm),
            f"encoder parameter did not change finitely: {key}",
        )
        parameters[key] = {"change_l2": change, "parameter_l2": norm}
    trace = []
    for line in (root / trace_path).read_text().splitlines():
        if line.strip():
            try:
                value = float(line)
            except ValueError:
                raise ValueError("malformed GPU memory trace") from None
            _require(
                math.isfinite(value) and value >= 0,
                "non-finite or negative GPU memory trace",
            )
            trace.append(value)
    _require(
        trace and max(trace) > 0, "GPU memory trace is empty or has no positive sample"
    )
    torch_values = (
        [
            json.loads(x)["trudi/peak_gpu_memory_mb"]
            for x in metrics_path.read_text().splitlines()
            if "trudi/peak_gpu_memory_mb" in x
        ]
        if arm == "d"
        else []
    )
    if arm == "d":
        _require(
            torch_values and all(_positive_or_zero(x) for x in torch_values),
            "guided Torch allocated peak is missing or invalid",
        )
    return {
        "encoder_parameters": parameters,
        "device_peak_mib": max(trace),
        "device_peak_scope": "one-second sampled whole-device peak over the training command",
        "torch_allocated_peak_mib": max(torch_values) if torch_values else None,
        **(
            {}
            if arm == "d"
            else {"torch_allocated_peak_unavailable_reason": "not recorded by this arm"}
        ),
    }


def _decode_smoke_clip(path):
    from scaldp.tooling.render_go2_depth_smoke_preview import _decode

    return _decode(path, 30)


def _check_media(arm, root, receipt, run, report):
    clip = root / ARM_FILES[arm]["final_smoke"]
    capture = root / ARM_FILES[arm]["capture"]
    decoded = _decode_smoke_clip(clip)
    side = _json(capture)
    _require(
        decoded.get("frames", 0) > 0
        and decoded.get("width", 0) > 0
        and decoded.get("height", 0) > 0
        and _finite_number(decoded.get("encoder_fps"))
        and abs(decoded["encoder_fps"] - 30) <= 0.1,
        "smoke video did not fully decode at 30fps",
    )
    transitions = receipt["transitions"]
    if arm == "c":
        _require(
            side
            == {
                "variant": "final-smoke",
                "task_id": TASK,
                "iteration": 50,
                "transitions": transitions,
                "seed": 0,
                "difficulty": 0.8,
                "fps": 30,
                "seconds": 10,
            },
            "DAgger final capture axes mismatch",
        )
    else:
        iteration = receipt["updates"] - (arm == "b")
        sampler = "deterministic_mean" if arm == "b" else "ode"
        expected = {
            "schema_version": "go2-depth-smoke-preview/v1",
            "arm": arm,
            "task_id": TASK,
            "iteration": iteration,
            "transitions": transitions,
            "seed": 0,
            "difficulty": 0.8,
            "seconds": 10,
            "fps": 30,
            "checkpoint_sha256": receipt["artifacts"]["checkpoint"],
            "depth_schema": report["depth_schema"],
            "sampler": sampler,
            "perturbed": False,
            "source_snapshot": None,
            "wandb_mode": "offline",
            "wandb_publication": "not_requested_standalone_preview",
        }
        _require(
            all(side.get(k) == v for k, v in expected.items())
            and side.get("frames") == decoded["frames"]
            and side.get("width") == decoded["width"]
            and side.get("height") == decoded["height"]
            and _finite_number(side.get("encoder_fps"))
            and abs(side["encoder_fps"] - decoded["encoder_fps"]) <= 0.1,
            "standalone preview capture/checkpoint mismatch",
        )
    events = []
    for line in (run / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if any(k in row for k in ("media/clip", "media/clip_attempts", "video")):
            events.append(row)
    if arm == "c":
        clips = [x for x in events if "media/clip" in x]
        status = [x for x in events if "media/clip_attempts" in x]
        media = clips[0].get("media/clip") if len(clips) == 1 else None
        _require(
            len(clips) == len(status) == 1
            and isinstance(media, dict)
            and not any("video" in x for x in events)
            and clips[0].get("iteration")
            == status[0].get("iteration")
            == receipt["updates"]
            and clips[0].get("transitions")
            == status[0].get("transitions")
            == transitions
            and Path(media.get("path", "/")).name == clip.name
            and tuple(
                status[0].get(k)
                for k in (
                    "media/clip_attempts",
                    "media/clip_written",
                    "media/clip_failed",
                )
            )
            == (1, 1, 0),
            "DAgger clip mirror/status or video cadence mismatch",
        )
    else:
        _require(not events, "unexpected scheduled/native smoke clip or video event")
    return {"media": clip.name, "decoded_frames": decoded["frames"]}


def check(arm, evidence_root):
    result = check_artifacts(arm, evidence_root)
    result["policy_reload"] = _strict_policy_reload(arm, Path(evidence_root))
    print(f"DEPTH SMOKE {arm} PASS")
    return result


def _strict_policy_reload(arm, root):
    import torch
    from scaldp.training_eval.depth_adapters import depth_policy_schema
    from scaldp.training_eval.policy_adapters import load_policy

    run = root / "run"
    checkpoint = root / ARM_FILES[arm]["checkpoint"]
    payload = load_checkpoint(checkpoint, map_location="cpu")
    if arm == "b":
        state = payload.get("actor_state_dict") or {
            k[6:]: v
            for k, v in payload.get("model_state_dict", {}).items()
            if k.startswith("actor.")
        }
        normalizer = state
    elif arm == "c":
        state = payload.get("student")
        normalizer = state
    else:
        state = payload.get("actor")
        normalizer = {**(state or {}), **(payload.get("actor_normalizer") or {})}
    _require(
        isinstance(normalizer, dict)
        and normalizer
        and all(
            not torch.is_tensor(v)
            or not v.is_floating_point()
            or torch.isfinite(v).all()
            for v in normalizer.values()
        ),
        "saved actor/normalizer contains missing or non-finite state",
    )
    config = (
        yaml.safe_load((run / "resolved_config.yaml").read_text())
        if arm == "d"
        else None
    )
    schema = depth_policy_schema(config) if config else depth_policy_schema()
    generator = torch.Generator(device="cpu").manual_seed(2718)
    spec = {
        "loader": {"b": "go2_depth_ppo", "c": "go2_depth_dagger", "d": "ctrudi"}[arm],
        "task_id": TASK,
        "checkpoint": {"path": str(checkpoint), "sha256": _sha(checkpoint)},
        "depth_schema": schema,
        "control_frequency_hz": 50,
    }
    if arm == "d":
        spec["action_bounds"] = config["diffusion"]["action_bounds"]
    policy = load_policy(f"depth-{arm}", spec, device="cpu", generator=generator)
    groups = {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)}

    def infer(camera):
        generator.manual_seed(2718)
        return policy.act_groups({**groups, "camera": camera})

    first, repeat, changed = (
        infer(groups["camera"]),
        infer(groups["camera"]),
        infer(torch.full_like(groups["camera"], 0.25)),
    )
    _require(
        torch.isfinite(first).all() and torch.equal(first, repeat),
        "saved depth policy inference is not finite and repeatable",
    )
    _require(
        not torch.allclose(first, changed, rtol=1e-6, atol=1e-7),
        "saved depth policy is insensitive to camera input",
    )
    return {
        "loader": spec["loader"],
        "device": "cpu",
        "repeatable": True,
        "camera_sensitive": True,
    }


def check_artifacts(arm, evidence_root):
    _require(arm in BUDGETS, "unknown arm")
    root = Path(evidence_root).resolve(strict=True)
    receipt_path = root / "smoke_complete.json"
    _require(receipt_path.is_file(), "completion receipt missing")
    r = _json(receipt_path)
    envs, steps, updates = BUDGETS[arm]
    total = envs * steps * updates
    algo = ALGO[arm]
    for k, v in {
        "schema_version": "go2-depth-smoke-complete/v1",
        "arm": arm,
        "task_id": TASK,
        "seed": 0,
        "num_envs": envs,
        "rollout_steps": steps,
        "updates": updates,
        "transitions": total,
        "wandb_mode": "offline",
        "train_exit_code": 0,
        "diagnostic_exit_code": 0,
        "preview_exit_code": 0,
    }.items():
        _require(type(r.get(k)) is type(v) and r.get(k) == v, f"receipt {k} mismatch")
    _require(
        type(r.get("seed")) is int
        and all(
            type(r.get(k)) is int
            for k in ("num_envs", "rollout_steps", "updates", "transitions")
        ),
        "receipt counts must be integers",
    )
    name = r.get("run_name", "")
    _require(
        re.fullmatch(
            rf"go2\.g1cmd\.smoke\.{re.escape(algo)}-mixed-uniformnoise-s0-job[0-9]+-0",
            name,
        )
        is not None,
        "run name mismatch",
    )
    tags = set(r.get("tags", "").split(","))
    _require(
        (r.get("group"), r.get("job_type"))
        == (
            wandb_fields(
                TASK,
                algo=algo,
                profile="go2-depth",
                terrain="mixed",
                mode="uniformnoise",
            )["group"],
            algo,
        )
        and {
            f"algo:{algo}",
            "seed:0",
            f"task:{TASK}",
            "observation:depth",
            "actor-scan:none",
            "depth-pixel-noise:none",
        }
        <= tags,
        "receipt identity/tags mismatch",
    )
    _require(
        Path(r.get("original_checkpoint", "/")).name
        == ("model_49.pt" if arm == "b" else "model_final.pt"),
        "original checkpoint identity mismatch",
    )
    _require(
        re.fullmatch(r"[0-9a-f]{40}", r.get("source_commit", ""))
        and re.fullmatch(r"[0-9a-f]{64}", r.get("code_and_diff_tree_sha256", "")),
        "receipt source stamps malformed",
    )
    launch = (root / "launch.txt").read_text()
    stamp = re.search(
        r"code_commit=([0-9a-f]{40}) code_and_diff_tree_sha256=([0-9a-f]{64})", launch
    )
    ident = re.search(r"identity=(\S+) group=(\S+) job_type=(\S+) tags=(\S+)", launch)
    _require(
        "container_wandb_mode=offline" in launch
        and stamp
        and ident
        and stamp.groups() == (r["source_commit"], r["code_and_diff_tree_sha256"]),
        "launch offline/source stamps mismatch",
    )
    _require(
        ident.groups() == (name, r["group"], r["job_type"], r["tags"])
        and Path(r.get("original_run_dir", "/")).name == name,
        "launch run identity mismatch",
    )
    _require(
        f"robot=Unitree Go2 task={TASK} arm={arm} seed=0 envs={envs} rollout={steps} updates={updates} transitions={total} dtype=fp32"
        in launch,
        "launch recipe identity/budget mismatch",
    )
    stage = json.loads(
        next(x[13:] for x in launch.splitlines() if x.startswith("stage_result="))
    )
    _require(
        stage.get("arm") == arm
        and stage.get("run_id") == r.get("wandb_run_id")
        and stage.get("original_run_dir") == r.get("original_run_dir")
        and stage.get("original_checkpoint") == r.get("original_checkpoint")
        and Path(stage.get("checkpoint", "/")).name
        == ("model_49.pt" if arm == "b" else "model_final.pt"),
        "stage provenance differs from receipt",
    )
    paths = COMMON | ARM_FILES[arm]
    rid = r.get("wandb_run_id", "")
    _require(re.fullmatch(r"[A-Za-z0-9_-]+", rid) is not None, "W&B run id malformed")
    payloads = list(root.glob(f"run/wandb/offline-run-*-{rid}/run-{rid}.wandb"))
    _require(len(payloads) == 1, "owning offline W&B payload missing or ambiguous")
    _require(
        set(r.get("artifacts", {})) == set(paths) | {"wandb_payload"},
        "receipt artifact keys differ",
    )
    files = {
        k: (payloads[0] if k == "wandb_payload" else root / paths[k])
        for k in paths | {"wandb_payload": ""}
    }
    for key, path in files.items():
        _require(
            path.resolve().is_relative_to(root)
            and path.is_file()
            and path.stat().st_size > 0,
            f"artifact missing/outside root: {key}",
        )
        digest = r["artifacts"][key]
        _require(
            re.fullmatch(r"[0-9a-f]{64}", digest or "") and _sha(path) == digest,
            f"artifact hash mismatch: {key}",
        )
    run = root / "run"
    if arm == "b":
        m = _json(run / "run_complete.json")
        i = _json(run / "ppo_run_identity.json")
        leg = json.loads((run / "legs.jsonl").read_text().splitlines()[0])
        _require(
            all(
                m.get(k) == v
                for k, v in {
                    "target_iterations": 50,
                    "end_iterations": 50,
                    "target_transitions": total,
                    "end_transitions": total,
                }.items()
            ),
            "PPO completion counts mismatch",
        )
        _require(
            leg.get("ended") == "complete"
            and all(
                leg.get(k) == v
                for k, v in {
                    "target_iterations": 50,
                    "end_iterations": 50,
                    "target_transitions": total,
                    "end_transitions": total,
                }.items()
            ),
            "PPO terminal leg mismatch",
        )
        cfg = i.get("baseline_config", {})
        history = i.get("target_history", [])
        ap = yaml.load((run / "params/agent.yaml").read_text(), Loader=yaml.BaseLoader)
        ep = yaml.load((run / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
        _require(
            not (run / "leg_pending.json").exists()
            and i.get("run_name") == name
            and i.get("wandb_run_id") == rid
            and cfg.get("env", {}).get("scene", {}).get("num_envs") == envs
            and cfg.get("agent", {}).get("num_steps_per_env") == steps
            and cfg.get("agent", {}).get("seed") == 0
            and history
            and history[-1].get("ended") == "complete"
            and ap.get("seed") == "0"
            and ap.get("num_steps_per_env") == str(steps)
            and ap.get("run_name") == name
            and ap.get("obs_groups")
            == {"actor": ["actor", "camera"], "critic": ["critic"]}
            and ap.get("actor", {}).get("cnn_cfg")
            and ap.get("critic")
            and ep.get("scene", {}).get("num_envs") == str(envs),
            "PPO identity/config mismatch",
        )
        ck = load_checkpoint(run / "model_49.pt", map_location="cpu")
        _require(
            ck.get("iter") == 49
            and isinstance(
                ck.get("actor_state_dict") or ck.get("model_state_dict"), dict
            ),
            "PPO selected checkpoint iteration mismatch",
        )
    elif arm == "c":
        _require(
            not (run / "run_complete.json").exists(),
            "DAgger must not claim a native completion marker",
        )
        ck = load_checkpoint(run / "model_final.pt", map_location="cpu")
        clocks = ck.get("clocks", {})
        cfg = ck.get("resolved_config", {})
        _require(
            (ck.get("format_version"), ck.get("algorithm"))
            == (1, "routed_depth_dagger")
            and cfg.get("task_id") == TASK
            and cfg.get("seed") == 0
            and clocks.get("completed_cycles") == updates
            and clocks.get("transitions") == total
            and clocks.get("optimizer_steps", 0) > 0,
            "DAgger checkpoint progress mismatch",
        )
    else:
        m = _json(run / "run_complete.json")
        leg = json.loads((run / "legs.jsonl").read_text().splitlines()[0])
        p = _json(run / "provenance.json")
        _require(
            all(
                m.get(k) == v
                for k, v in {
                    "schema_version": "trudi-run-complete/v2",
                    "algorithm": "trudi-base",
                    "profile": "canonical_reverse_base",
                    "task": TASK,
                    "seed": 0,
                    "target_transitions": total,
                    "actual_transitions": total,
                    "expected_iterations": updates,
                    "actual_iterations": updates,
                    "evaluations_expected": 0,
                    "evaluations_written": 0,
                    "evaluations_failed": 0,
                    "clips_written": 0,
                }.items()
            ),
            "guided completion marker mismatch",
        )
        _require(
            leg.get("ended") == "complete"
            and leg.get("target_transitions") == total
            and leg.get("end_transitions") == total
            and leg.get("target_iterations") == updates
            and leg.get("end_iterations") == updates
            and p.get("source_commit") == r["source_commit"]
            and m.get("source_commit") == r["source_commit"]
            and p.get("resolved_config_sha256") == m.get("resolved_config_sha256")
            and m.get("wandb_run_id") == rid,
            "guided terminal leg/provenance mismatch",
        )
        _require(
            Path(m.get("final_checkpoint", "/")).name == "model_final.pt"
            and Path(r.get("original_checkpoint", "/")).name == "model_final.pt",
            "guided final checkpoint identity mismatch",
        )
        ck = load_checkpoint(run / "model_final.pt", map_location="cpu")
    report = _json(root / "diagnostic.json")
    _check_diagnostic(arm, root, r, run)
    check_metrics(arm, run / "metrics.jsonl")
    _check_media(arm, root, r, run, report)
    readout = _smoke_readout(arm, root, ck, run / "metrics.jsonl")
    return {
        "arm": arm,
        "transitions": total,
        "run_name": name,
        "artifacts_checked": len(files),
        "readout": readout,
    }


def check_metrics(arm, path):
    from scaldp.runs.logging_contract import (
        Context,
        assert_keys,
        environment_keys,
        event_rows,
        keys,
    )

    _require(arm in BUDGETS, "unknown arm")
    envs, steps, updates = BUDGETS[arm]
    per = envs * steps
    total = per * updates
    manifest = {"b": "ppo", "c": "dagger-depth", "d": "l2-candidate-a"}[arm]
    families = ("stairs", "slopes", "rough", "waves")
    bounded = arm == "d"
    from scaldp.training_eval.depth_adapters import depth_policy_schema

    joints = tuple(depth_policy_schema()["action"]["joint_order"]) if bounded else ()
    envkeys = tuple(
        k
        for k in environment_keys("go2", support_bounded=bounded)
        if not k.startswith("Episode_Metrics/action_")
    )
    allowed_events = event_rows(
        manifest,
        (
            "eval_off",
            "video_off",
            "clips_on" if arm == "c" else "clips_off",
            "diagnostics_off",
        ),
    )
    expected = {(i if arm == "b" else i + 1, (i + 1) * per) for i in range(updates)}
    groups = {}
    events = {"clip": 0, "clip_status": 0, "video": 0}
    history_seen = False
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        _require(
            isinstance(row, dict)
            and type(row.get("iteration")) is int
            and type(row.get("transitions")) is int,
            "metric axes must be integers",
        )
        axis = (row["iteration"], row["transitions"])
        event = (
            "clip"
            if "media/clip" in row
            else "clip_status"
            if "media/clip_attempts" in row
            else "video"
            if "video" in row
            else None
        )
        if event:
            _require(
                event in allowed_events and axis == (updates, total),
                "unexpected event row or axes",
            )
            assert_keys(row, manifest, event)
            events[event] += 1
            for k, v in row.items():
                if k not in (
                    "iteration",
                    "transitions",
                    "media/clip",
                ) and not k.startswith("system/"):
                    _finite(k, v)
            continue
        _require(axis in expected, "metric update axis outside smoke budget")
        merged = groups.setdefault(axis, {})
        for k, v in row.items():
            if k in ("iteration", "transitions") or k.startswith("system/"):
                continue
            _require(k not in merged, f"duplicate scalar {k} at {axis}")
            merged[k] = v
    _require(set(groups) == expected, "missing update axis groups")
    guided_event = arm == "d" and any(
        any(
            token in k
            for token in (
                "score_sq_error_unweighted_mean",
                "/grad/layer/",
                "/grad/dot_",
                "/grad/cosine_",
            )
        )
        for r in groups.values()
        for k in r
    )
    actor_parameters = ()
    timesteps = ()
    if guided_event:
        actor_parameters, timesteps = _guided_domains(Path(path).parent)
    optimizer_steps = 0
    for axis, row in sorted(groups.items()):
        valid = (
            tuple(
                f
                for f in families
                if _positive(
                    row.get(
                        (
                            "dagger/oracle/count_"
                            if arm == "c"
                            else "trudi/teacher/guided_kd/route/count/"
                        )
                        + f,
                        0,
                    )
                )
            )
            if arm in "cd"
            else ()
        )
        active = (
            tuple(
                f
                for f in families
                if _positive(
                    row.get(f"trudi/teacher/family/{f}/guided_kd/active_rows", 0)
                )
            )
            if arm == "d"
            else ()
        )
        means = {"Train/mean_reward", "Train/mean_episode_length"} & row.keys()
        _require(
            len(means) in (0, 2) and (not history_seen or len(means) == 2),
            "episode-history means partial or disappeared",
        )
        history_seen |= bool(means)
        completions = bool(
            {
                "Episode_Metrics/action_abs_mean",
                "Episode_Metrics/action_nominal_exceedance",
                "Episode_Metrics/action_saturation",
            }
            & row.keys()
        )
        ctx = Context(
            families=families,
            joints=joints,
            timesteps=timesteps,
            actor_parameters=actor_parameters,
            valid_families=valid,
            active_families=active,
            env_keys=envkeys,
            episode_history=bool(means),
            rollout_completions=completions,
            support_bounded=bounded,
            allow_empty=tuple(
                k
                for k, v in (
                    ("valid_family", valid),
                    ("active_family", active),
                    ("actor_parameter", actor_parameters),
                    ("timestep", timesteps),
                )
                if not v
            ),
        )
        diagnostics = ("routed", "eta_bound") if arm == "d" else ()
        required, optional = keys(manifest, context=ctx, diagnostics=diagnostics)
        observed = set(row) | {"iteration", "transitions"}
        guided_keys = set()
        if arm == "d" and guided_event:
            gr, go = keys(manifest, context=ctx, diagnostics=(*diagnostics, "guided"))
            guided_required = gr - required
            guided_optional = go - optional
            guided_keys = guided_required | guided_optional
            if any(k in guided_keys for k in observed):
                _require(
                    axis[0] == 1 and guided_keys <= observed,
                    "guided cadence event is incomplete or off-axis",
                )
                required |= guided_required
                optional |= guided_optional
        missing = required - observed
        extra = observed - required - optional
        _require(
            not missing and not extra,
            f"{manifest}/update: missing={sorted(missing)} unexpected={sorted(extra)}",
        )
        if arm == "d":
            optional |= {
                f"trudi/unmasked_{term}_{side}"
                for term in ("reward", "alpha_logp", "beta_kl")
                for side in ("compliant", "violated")
            }
        for k, v in row.items():
            if not k.startswith("system/"):
                _finite(k, v, optional)
        if arm == "c":
            _check_dagger(row, valid, optimizer_steps, per)
            optimizer_steps = row["dagger/optimizer_steps"]
        if arm == "d":
            _check_routes(row, valid, active, per)
    if arm == "c":
        _require(
            events["clip"] == events["clip_status"] == 1 and events["video"] == 0,
            "DAgger media/status events incomplete",
        )
    return len(groups)


def _guided_domains(run):
    from scaldp.training_eval.depth_adapters import (
        depth_policy_schema,
        load_depth_model,
    )

    config = yaml.safe_load((run / "resolved_config.yaml").read_text())
    checkpoint = run / "model_final.pt"
    _require(
        type(config.get("diffusion", {}).get("steps")) is int
        and config["diffusion"]["steps"] > 0,
        "invalid resolved diffusion steps",
    )
    _act, _digest, metadata = load_depth_model(
        checkpoint,
        _sha(checkpoint),
        depth_policy_schema(config),
        "go2_depth_trudi",
        "cpu",
    )
    return tuple(metadata["actor_parameters"]), tuple(
        range(1, config["diffusion"]["steps"] + 1)
    )


def _positive(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _finite(key, value, optional=()):
    _require(
        value is None
        and key in optional
        or isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value),
        f"metric is not finite numeric: {key}",
    )


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)


def _check_dagger(row, valid, previous, per):
    n = row["dagger/valid_rows"]
    skip = row["dagger/update_skipped"]
    steps = row["dagger/optimizer_steps"]
    _require(
        type(n) is int
        and 0 <= n <= per
        and type(skip) is int
        and skip == (n == 0)
        and type(steps) is int
        and steps == previous + (n > 0),
        "DAgger skip/optimizer clocks mismatch",
    )
    _require(("dagger/mse" in row) == (n > 0), "DAgger MSE applicability mismatch")
    invalid = row["dagger/oracle/invalid_rows"]
    counts = [
        row[f"dagger/oracle/count_{f}"] for f in ("stairs", "slopes", "rough", "waves")
    ]
    _require(
        type(invalid) is int
        and invalid + n == per
        and all(type(v) is int and v >= 0 for v in counts)
        and sum(counts) == n,
        "DAgger router counts mismatch",
    )
    _require(
        _close(row["dagger/oracle/valid_fraction"], n / per),
        "DAgger valid fraction mismatch",
    )
    for f, count in zip(("stairs", "slopes", "rough", "waves"), counts):
        _require(
            _close(row[f"dagger/oracle/share_{f}"], count / max(n, 1)),
            f"DAgger share mismatch: {f}",
        )
        for suffix in ("action_abs_mean", "action_nominal_exceedance"):
            _require(
                (f"dagger/teacher/{f}/{suffix}" in row) == (f in valid),
                f"DAgger sampled-family metric mismatch: {f}/{suffix}",
            )


def _check_routes(row, valid, active, per):
    fs = ("stairs", "slopes", "rough", "waves")
    counts = [row[f"trudi/teacher/guided_kd/route/count/{f}"] for f in fs]
    n = sum(counts)
    bad = row["trudi/teacher/guided_kd/route/invalid_rows"]
    _require(
        all(v >= 0 and _close(v, round(v)) for v in counts)
        and bad >= 0
        and _close(bad, round(bad))
        and n + bad == per
        and _close(row["trudi/teacher/oracle/valid_fraction"], n / per),
        "guided route totals/fraction mismatch",
    )
    for f, count in zip(fs, counts):
        _require(
            _close(row[f"trudi/teacher/oracle/share_{f}"], count / max(n, 1))
            and ((count > 0) == (f in valid)),
            f"guided route share/domain mismatch: {f}",
        )
        _require(
            (row[f"trudi/teacher/family/{f}/guided_kd/active_rows"] > 0)
            == (f in active),
            f"guided active-family domain mismatch: {f}",
        )
