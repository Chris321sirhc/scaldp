import copy, hashlib, io, json, os, re, sys, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
import torch
from scripts import check_go2_depth_stairs_smoke as checker
from scaldp.training_eval.depth_adapters import native_depth_checkpoint_stamp

PINS = {"source_commit": "a" * 40, "mjlab_commit": "b" * 40, "input_sha256": "c" * 64}
NATIVE = {**PINS, "wandb_run_id": "abc123"}
NAME = "go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job123-0"
GROUP, TAGS = "go2-depth-ppo-stairs-uniformnoise", "robot:go2-depth,profile:go2-depth"
STAMP = {"task_id": checker.TASK, "observation": {"actor": [47], "camera": [1, 58, 87]}}


def leg(index, start, end):
    return {
        "leg": index,
        "ended": "complete",
        "start_transitions": start * 98304,
        "start_iterations": start,
        "target_transitions": end * 98304,
        "target_iterations": end,
        "end_transitions": end * 98304,
        "end_iterations": end,
        **PINS,
    }


def payload(index, **changes):
    return {
        "iter": index,
        "actor_state_dict": {
            "cnns.camera.0.weight": torch.tensor([1.0, 2.0]),
            "cnns.camera.0.bias": torch.tensor([0.0, 0.0]),
        },
        "infos": {"depth_schema": native_depth_checkpoint_stamp(checker.TASK)},
        **changes,
    }


def protocol_source():
    for candidate in (
        Path("/workspace/artifacts/kit-eval-protocol/model_144179200.pt"),
        Path(__file__).resolve().parents[3]
        / "scaldp/artifacts/kit-eval-protocol/model_144179200.pt",
    ):
        if candidate.is_file():
            return candidate
    raise AssertionError(
        "pinned stairs protocol checkpoint is unavailable to the suite"
    )


def metric_rows():
    from tests.logging.contract import Context, environment_keys, keys
    from scaldp.training_eval.depth_adapters import depth_policy_schema

    ctx = Context(
        families=("stairs", "slopes", "rough", "waves"),
        joints=tuple(depth_policy_schema()["action"]["joint_order"]) if False else (),
        valid_families=(),
        active_families=(),
        env_keys=tuple(
            k
            for k in environment_keys("go2", support_bounded=False)
            if not k.startswith("Episode_Metrics/action_")
        ),
        support_bounded=False,
    )
    required, _ = keys("ppo", context=ctx)
    return [
        {**{k: 1.0 for k in required}, "iteration": i, "transitions": (i + 1) * 98304}
        for i in range(50)
    ]


LAUNCH = f"""robot=Unitree Go2 task=Unitree-Go2-Stairs-G1Cmd-Depth arm=b seed=0 envs=4096 rollout=24 updates=50 leg1_target=25 leg1_final=model_24.pt leg1_transitions=2457600 dtype=fp32
identity={NAME} group={GROUP} job_type=ppo tags={TAGS}
slurm_job_id=123
native_log_root=/workspace/logs/rsl_rl/go2_depth_velocity/{NAME}
leg1_witnesses=1
gpu_memory_selector=GPU-abc
gpu_memory_units=MiB
gpu_memory_interval_seconds=1
gpu_memory_scope=whole_chain
gpu_memory_sampler nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i GPU-abc -l 1
gpu_memory_start_utc=2026-10-05T10:00:00Z
wandb_mode_probe apptainer exec --env WANDB_MODE=online image.sif python -c probe
container_wandb_mode=online
leg1 containers/kit-go2-depth-stairs-run.sh ppo 25
leg1_exit_code=0
leg1_verified_wandb_run_id=abc123
leg2_gate=provenance_reverified leg2_witnesses=0
leg2 containers/kit-go2-depth-stairs-run.sh ppo 50
leg2_exit_code=0
leg2_verified_wandb_run_id=abc123
stage apptainer exec image.sif python scripts/go2_depth_smoke_evidence.py stage-stairs-schema2 src pkg --wandb-run-id abc123
stage_exit_code=0
diagnostic apptainer exec image.sif python scripts/eval_routed_stratified.py {checker.TASK} --policy depth-ppo
diagnostic_exit_code=0
preview apptainer exec image.sif python scripts/render_go2_depth_smoke_preview.py --arm b
preview_exit_code=0
evidence_handoff=scratch_to_package artifacts=launch.txt gpu-memory.csv
slurm_output_copy=snapshot source=logs/herdr-scratch/go2-depth/slurm/kit-go2-depth-stairs-smoke-424242.out
wandb_entity=fake-entity wandb_project=mjlab
online_evidence_copy=producer_to_package bytes=512
gpu_memory_end_utc=2026-10-05T10:20:00Z
evidence_sealed=2026-10-05T10:20:01Z
"""
ONLINE = {
    "online_mode": "online",
    "wandb_run_id": "abc123",
    "run_name": NAME,
    "url": "https://wandb.ai/fake-entity/mjlab/runs/abc123",
    "entity": "fake-entity",
    "project": "mjlab",
    "group": GROUP,
    "tags": [
        "robot:go2-depth",
        "profile:go2-depth",
        "task:Unitree-Go2-Stairs-G1Cmd-Depth",
    ],
    "train_config": {
        "experiment_name": "go2_depth_velocity",
        "run_name": NAME,
        "seed": 0,
        "max_iterations": 25,
    },
}


def fixture(root):
    run = root / "run"
    run.mkdir(parents=True)
    ident = {
        "run_name": NAME,
        "wandb_run_id": "abc123",
        "producer_provenance": dict(PINS),
        "baseline_config": {
            "env": {"scene": {"num_envs": 4096}},
            "agent": {"num_steps_per_env": 24, "seed": 0},
        },
        "target_history": [leg(1, 0, 25), leg(2, 25, 50)],
    }
    (run / "ppo_run_identity.json").write_text(json.dumps(ident))
    (run / "legs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in ident["target_history"])
    )
    (run / "run_complete.json").write_text(
        json.dumps(
            {
                "target_transitions": 4915200,
                "target_iterations": 50,
                "end_transitions": 4915200,
                "end_iterations": 50,
            }
        )
    )
    for name, index in (("model_24.pt", 24), ("model_49.pt", 49)):
        torch.save(payload(index), run / name)
    return run


def rewrite(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def write_diagnostic(root, checkpoint_sha):
    from scaldp.training_eval.legacy_identity import condition_fingerprint
    from scaldp.training_eval.stratified import stratified_difficulty_band

    config, schema, digest = checker._stairs_protocol(
        {"protocol_checkpoint": str(protocol_source())}
    )
    terrain = config["terrain"]
    rows, cols = terrain["num_rows"], terrain["num_cols"]
    report = {
        "policy": "depth-ppo",
        "task_id": checker.TASK,
        "training_seed": 0,
        "sampler": "ode",
        "evaluation_config": checker.PROFILE,
        "evaluation_complete": False,
        "evaluation_incomplete_reason": "diagnostic: full protocol requires rows 0/3/6/9, 200 episodes each",
        "rows": [0, 3, 6, 9],
        "episodes_per_row": 20,
        "transitions": None,
        "transitions_unavailable_reason": checker.TRANSITION_CLOCK_REASON,
        "checkpoint": str((root / "run/model_49.pt").resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "protocol_checkpoint": str(protocol_source()),
        "protocol_checkpoint_sha256": checker.PROTOCOL_SOURCE_SHA256,
        "protocol_digest": digest,
        "depth_schema": schema,
        "wandb_run_id": None,
        "wandb_run_id_unavailable_reason": "--wandb was not given (smoke or local run)",
        f"{checker.PROFILE}/rows": [0, 3, 6, 9],
        f"{checker.PROFILE}/evaluation_config": checker.PROFILE,
    }
    for row in (0, 3, 6, 9):
        p = f"{checker.PROFILE}/row_{row}/"
        band = list(
            stratified_difficulty_band(row, tuple(terrain["difficulty_range"]), rows)
        )
        ident = {
            "task_id": checker.TASK,
            "condition": checker.PROFILE,
            "sampler": "ode",
            "episodes": 20,
            "episode_rule": "one_episode_per_env",
            "max_episode_steps": 1000,
            "difficulty_range": band,
            "grid_shape": [rows, cols],
            "observation_mode": "bare_unoise",
            "lateral_command": [0.0, 0.0],
            "command_seed": config["evaluation"]["command_seed"],
            "terrain_seed": config["evaluation"]["terrain_seed"],
            "terrain_curriculum": False,
            "terrain_levels_curriculum": False,
            "terrain_sha256": "e" * 64,
            "control_frequency_hz": 50.0,
            "depth_schema": schema,
            "protocol_digest": digest,
            "depth_protocol_source": {
                "checkpoint_sha256": checker.PROTOCOL_SOURCE_SHA256
            },
        }
        metadata = {
            "evaluation_config": checker.PROFILE,
            "observation_mode": "bare_unoise",
            "lateral_command": [0.0, 0.0],
            "terrain_source": "recreated_training_condition",
            "grid_shape": [rows, cols],
            "difficulty_range": band,
            "terrain_curriculum": False,
            "max_episode_steps": 1000,
            "step_dt": 0.02,
            "control_frequency_hz": 50.0,
            "sampler": "ode",
            "terrain_row": row,
            "terrain_grid_rows": rows,
            "terrain_difficulty_axis": [0.0, 1.0],
            "difficulty_source": "terrain_row",
            "difficulty_sampling": "uniform_per_tile_within_band",
            "sub_terrains": {"stairs": {"difficulty": band}},
        }
        report.update(
            {
                p + "condition_identity": ident,
                p + "condition_fingerprint": condition_fingerprint(ident),
                p + "condition_metadata": metadata,
                p + "episodes": 20,
                p + "max_episode_steps": 1000,
                p + "episode_sampling": {
                    "rule": "one_episode_per_env",
                    "num_envs": 20,
                    "length_bias": "none",
                },
                p + "terrain_row": row,
                p + "difficulty_range": band,
                p + "terrain_curriculum": False,
                p + "return_mean": 1.0,
                p + "return_std": 0.0,
                p + "episode_length_mean": 1000.0,
                p + "episode_length_max": 1000.0,
                p + "terminated_fraction": 0.0,
                p + "fall_rate": 0.0,
                p + "velocity_tracking_error_mean": 0.1,
                p + "velocity_tracking_error_yaw_mean": 0.1,
                p + "command_progress_efficiency_mean": None,
                p + "displacement_efficiency_mean": None,
                p + "path_efficiency_mean": None,
                p + "straightness_mean": None,
                p + "episodes_detail": {
                    "env_id": list(range(20)),
                    "return": [1.0] * 20,
                    "length": [1000.0] * 20,
                    "terminated": [0] * 20,
                    "truncated": [1] * 20,
                    "fell": [0] * 20,
                    "velocity_error_xy": [0.1] * 20,
                    "velocity_error_yaw": [0.1] * 20,
                    "path_length": [10.0] * 20,
                    "displacement": [9.0] * 20,
                    "commanded_path": [10.0] * 20,
                    "command_progress": [10.0] * 20,
                },
                p + "transitions": None,
                p + "transitions_unavailable_reason": checker.TRANSITION_CLOCK_REASON,
            }
        )
    (root / "diagnostic.json").write_text(json.dumps(report))
    (root / "diagnostic.provenance.json").write_text(
        json.dumps(
            {
                "entry_point": "eval_routed_stratified.py",
                "site": "kit",
                "run_dir": str(root),
                "source_commit": PINS["source_commit"],
                "resolved_config_sha256": "d" * 64,
                "slurm_job_id": "123",
            }
        )
    )


def write_media(root, checkpoint_sha):
    import imageio.v2 as imageio
    from scripts.render_go2_depth_smoke_preview import _decode

    config, schema, digest = checker._stairs_protocol(
        {"protocol_checkpoint": str(protocol_source())}
    )
    clip, witness = root / "final.mp4", root / "final.camera.png"
    with imageio.get_writer(clip, fps=30, macro_block_size=1) as writer:
        for value in (10, 120, 240):
            writer.append_data(torch.full((4, 4, 3), value, dtype=torch.uint8).numpy())
    camera = torch.rand(58, 87) * 0.8 - 0.4
    imageio.imwrite(witness, ((camera.clamp(-0.5, 0.5) + 0.5) * 255).byte().numpy())
    decoded = _decode(clip, 30)
    side = {
        "schema_version": "go2-depth-smoke-preview/v2",
        "arm": "b",
        "task_id": checker.TASK,
        "iteration": 49,
        "transitions": 4915200,
        "seed": 0,
        "difficulty": 0.8,
        "seconds": 10,
        "fps": 30,
        "checkpoint_sha256": checkpoint_sha,
        "depth_schema": schema,
        "sampler": "deterministic_mean",
        "perturbed": False,
        "source_snapshot": None,
        "wandb_mode": "offline",
        "wandb_publication": "not_requested_standalone_preview",
        "protocol_source_sha256": checker.PROTOCOL_SOURCE_SHA256,
        "protocol_digest": digest,
        "action_bounds": config["diffusion"]["action_bounds"],
        "input_schema_sha256": hashlib.sha256(
            json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "camera_input_witness": {
            "path": "final.camera.png",
            "sha256": checker._sha(witness),
            "min": float(camera.min()),
            "max": float(camera.max()),
            "std": float(camera.std()),
        },
        **decoded,
    }
    (root / "final.capture.json").write_text(json.dumps(side))


def rename_run(root, name, stamp):
    """Rebuild the fixture for a different P18 submit uid (e.g. pid flow) under the actual launch Slurm job."""
    rewrite(root / "run/ppo_run_identity.json", lambda data: data.update(run_name=name))
    (root / "launch.txt").write_text(
        (root / "launch.txt")
        .read_text()
        .replace(NAME, name)
        .replace("slurm_job_id=123", f"slurm_job_id={stamp}")
    )
    rewrite(root / "stage-result.json", lambda data: data.update(run_name=name))
    rewrite(
        root / "run/online.json",
        lambda data: (
            data.update(run_name=name),
            data["train_config"].update(run_name=name),
        ),
    )
    (root / "online.json").write_bytes((root / "run/online.json").read_bytes())
    rewrite(
        root / "diagnostic.provenance.json",
        lambda data: data.update(slurm_job_id=stamp),
    )
    return root


def complete_fixture(root):
    run = fixture(root)
    (run / "params").mkdir()
    (run / "params/agent.yaml").write_text("seed: 0\nnum_steps_per_env: 24\n")
    (run / "params/env.yaml").write_text("scene:\n  num_envs: 4096\n")
    (run / "logging.json").write_text("{}\n")
    (run / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in metric_rows())
    )
    from rsl_rl.models import MLPModel, CNNModel
    from tensordict import TensorDict
    from src.tasks.velocity.config.go2.depth_rl_cfg import (
        unitree_go2_depth_ppo_runner_cfg,
    )

    width = native_depth_checkpoint_stamp(checker.TASK)["observation"]["critic"][0]
    critic = MLPModel(
        TensorDict({"critic": torch.zeros(1, width)}, batch_size=[1]),
        {"critic": ["critic"]},
        "critic",
        1,
        hidden_dims=[8, 4],
        activation="elu",
        obs_normalization=True,
    )
    critic_init = {key: value.clone() for key, value in critic.state_dict().items()}
    critic_final = copy.deepcopy(critic_init)
    parameters = set(dict(critic.named_parameters()))
    for key, value in critic_final.items():
        if key in parameters:
            value.add_(0.05)
    critic_final["obs_normalizer.count"] = critic_final["obs_normalizer.count"] + 98304
    rewrite(
        run / "ppo_run_identity.json",
        lambda data: data["baseline_config"]["agent"].update(
            critic={
                "class_name": "MLPModel",
                "hidden_dims": [8, 4],
                "activation": "elu",
                "obs_normalization": True,
            }
        ),
    )
    torch.save({**payload(24), "critic_state_dict": critic_init}, run / "model_24.pt")
    cfg = unitree_go2_depth_ppo_runner_cfg()
    model = CNNModel(
        TensorDict(
            {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
            batch_size=[1],
        ),
        {"actor": ["actor", "camera"]},
        "actor",
        12,
        hidden_dims=cfg.actor.hidden_dims,
        activation=cfg.actor.activation,
        obs_normalization=True,
        distribution_cfg=cfg.actor.distribution_cfg,
        cnn_cfg=cfg.actor.cnn_cfg,
    )
    state = model.state_dict()
    prefix = "cnns.camera."
    init = {
        key[len(prefix) :]: (value - 0.05).clone()
        for key, value in state.items()
        if key.startswith(prefix)
    }
    torch.save(init, run / "depth_encoder_init.pt")
    torch.save(
        {
            "iter": 49,
            "actor_state_dict": state,
            "critic_state_dict": critic_final,
            "infos": {"depth_schema": native_depth_checkpoint_stamp(checker.TASK)},
        },
        run / "model_49.pt",
    )
    (root / "gpu-memory.csv").write_text("11000\n12500\n")
    (root / "gpu-memory.stderr").write_text("")
    (root / "slurm-output.log").write_text("synthetic slurm output snapshot\n")
    (root / "input-hashes.sha256").write_text(
        "".join(f"{digit * 64}  fixture-{digit}\n" for digit in "012")
    )
    checkpoint_sha = checker._sha(run / "model_49.pt")
    (root / "stage-result.json").write_text(
        json.dumps(
            {
                "invocation": "stage-stairs-schema2",
                "transport_rehearsal": "local_staging_only",
                "kit_run_uid": "job123-0",
                "schema2_acceptance": "not_established",
                "run_name": NAME,
                "source_commit": PINS["source_commit"],
                "mjlab_commit": PINS["mjlab_commit"],
                "input_sha256": PINS["input_sha256"],
                "wandb_run_id": "abc123",
                "checkpoint": "run/model_49.pt",
                "checkpoint_sha256": checkpoint_sha,
                "artifacts": [
                    "run/ppo_run_identity.json",
                    "run/run_complete.json",
                    "run/legs.jsonl",
                    "run/params/agent.yaml",
                    "run/params/env.yaml",
                    "run/model_49.pt",
                ],
            }
        )
    )
    (root / "launch.txt").write_text(LAUNCH)
    (run / "online.json").write_text(json.dumps(ONLINE, sort_keys=True) + "\n")
    (root / "online.json").write_bytes((run / "online.json").read_bytes())
    write_diagnostic(root, checkpoint_sha)
    write_media(root, checkpoint_sha)
    return run


class StairsNativeGateTests(unittest.TestCase):
    def test_cli_refuses_missing_receipt_with_truthful_native_evidence_and_no_pass(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            complete_fixture(Path(temp))
            err = io.StringIO()
            with (
                patch.object(sys, "argv", ["checker", "check", temp]),
                patch.object(
                    checker, "_reload", return_value={"loader": "go2_depth_ppo"}
                ),
                redirect_stderr(err),
                self.assertRaises(SystemExit) as outcome,
            ):
                checker.main()
            message = err.getvalue()
            self.assertEqual(outcome.exception.code, 2)
            self.assertIn("receipt missing", message)
            self.assertNotIn("PASS", message)
            evidence = json.loads(message.split("native_gate=", 1)[1])
            self.assertEqual(
                (
                    evidence["run_name"],
                    evidence["checkpoints"],
                    evidence["policy_reload"]["loader"],
                ),
                (NAME, ["run/model_24.pt", "run/model_49.pt"], "go2_depth_ppo"),
            )

    def test_partial_native_gate_returns_native_pins_and_checkpoint_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence = checker._native(fixture(Path(temp)).parent)
            self.assertEqual(evidence["pins"], NATIVE)
            self.assertEqual(
                evidence["checkpoints"], ["run/model_24.pt", "run/model_49.pt"]
            )

    def test_native_gate_refuses_drift_mutation_and_unsafe_paths(self):
        def rows(path, index, change):
            parsed = [json.loads(line) for line in path.read_text().splitlines()]
            change(parsed[index])
            path.write_text("".join(json.dumps(row) + "\n" for row in parsed))

        cases = (
            (
                "marker_clocks",
                lambda run: rewrite(
                    run / "run_complete.json",
                    lambda data: data.update(end_iterations=49),
                ),
            ),
            (
                "history_drift",
                lambda run: rewrite(
                    run / "ppo_run_identity.json",
                    lambda data: data["target_history"][1].update(end_iterations=49),
                ),
            ),
            (
                "leg_pins",
                lambda run: rows(
                    run / "legs.jsonl",
                    0,
                    lambda row: row.update(source_commit="d" * 40),
                ),
            ),
            (
                "leg_stopped",
                lambda run: rows(
                    run / "legs.jsonl", 1, lambda row: row.update(ended="stopped")
                ),
            ),
            (
                "consistent_wrong_target",
                lambda run: (
                    rows(
                        run / "legs.jsonl",
                        1,
                        lambda row: row.update(
                            target_iterations=49, target_transitions=4816896
                        ),
                    ),
                    rewrite(
                        run / "ppo_run_identity.json",
                        lambda data: data["target_history"][1].update(
                            target_iterations=49, target_transitions=4816896
                        ),
                    ),
                ),
            ),
            (
                "wrong_leg_index",
                lambda run: (
                    rows(run / "legs.jsonl", 0, lambda row: row.update(leg=4)),
                    rewrite(
                        run / "ppo_run_identity.json",
                        lambda data: data["target_history"][0].update(leg=4),
                    ),
                ),
            ),
            (
                "checkpoint_iter",
                lambda run: torch.save(payload(50), run / "model_49.pt"),
            ),
            ("missing_checkpoint", lambda run: (run / "model_24.pt").unlink()),
            (
                "malformed_state",
                lambda run: torch.save({"iter": 24}, run / "model_24.pt"),
            ),
            (
                "nonfinite_state",
                lambda run: torch.save(
                    payload(24, actor_state_dict={"w": torch.tensor([float("nan")])}),
                    run / "model_24.pt",
                ),
            ),
            (
                "escaped_path",
                lambda run: (
                    (run / "model_49.pt").unlink(),
                    (run / "model_49.pt").symlink_to("/etc/passwd"),
                ),
            ),
            ("pending_leg", lambda run: (run / "leg_pending.json").write_text("{}")),
        )
        for defect, mutate in cases:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temp:
                run = fixture(Path(temp))
                mutate(run)
                with self.assertRaises(ValueError):
                    checker._native(run.parent)

    def test_metadata_paths_resolve_safely_before_any_read(self):
        with tempfile.TemporaryDirectory() as outside:
            (Path(outside) / "external.json").write_text("{}")
            for name, link in (
                ("ppo_run_identity.json", "external.json"),
                ("legs.jsonl", "external.json"),
                ("run_complete.json", "gone.json"),
                ("leg_pending.json", "external.json"),
                ("leg_pending.json", None),
            ):
                with (
                    self.subTest(metadata=name, link=link),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    fixture(Path(temp))
                    path = Path(temp) / "run" / name
                    path.unlink(missing_ok=True)
                    path.symlink_to(
                        Path(outside) / link if link else path.parent / "missing.json"
                    )
                    with self.assertRaises(ValueError):
                        checker._native(Path(temp))

    def test_nonfinite_changed_camera_response_refuses(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temp:
            fixture(Path(temp))
            policy = SimpleNamespace(
                act_groups=lambda groups: torch.full(
                    (1, 12),
                    float("nan") if float(groups["camera"].abs().sum()) else 0.0,
                )
            )
            with (
                patch(
                    "scaldp.training_eval.policy_adapters.load_policy",
                    return_value=policy,
                ),
                self.assertRaisesRegex(ValueError, "non-finite"),
            ):
                checker._reload(Path(temp))

    def test_provisional_receipt_pin_path_sha_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            complete_fixture(root)
            checker.receipt(root)
            result = checker._receipt(root, NATIVE)
            self.assertEqual(
                (result["schema_version"], result["checkpoint"]),
                (checker.RECEIPT_SCHEMA, "run/model_49.pt"),
            )
            receipt = json.loads((root / "receipt.json").read_text())
            for field, value in (
                ("checkpoint", "checkpoint.pt"),
                ("checkpoint_sha256", "0" * 64),
                ("wandb_run_id", "other"),
                ("schema_version", "go2-depth-smoke-complete/v1"),
            ):
                with self.subTest(field=field):
                    (root / "receipt.json").write_text(
                        json.dumps({**receipt, field: value})
                    )
                    with self.assertRaises(ValueError):
                        checker._receipt(root, NATIVE)


class StairsStrictReloadTests(unittest.TestCase):
    def test_real_schema2_checkpoint_reloads_finitely_repeatably_and_camera_sensitive(
        self,
    ):
        from tensordict import TensorDict
        from rsl_rl.models import CNNModel
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )

        with tempfile.TemporaryDirectory() as temp:
            run = fixture(Path(temp))
            cfg = unitree_go2_depth_ppo_runner_cfg()
            model = CNNModel(
                TensorDict(
                    {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
                    batch_size=[1],
                ),
                {"actor": ["actor", "camera"]},
                "actor",
                12,
                hidden_dims=cfg.actor.hidden_dims,
                activation=cfg.actor.activation,
                obs_normalization=True,
                distribution_cfg=cfg.actor.distribution_cfg,
                cnn_cfg=cfg.actor.cnn_cfg,
            )
            torch.save(
                payload(49, actor_state_dict=model.state_dict()), run / "model_49.pt"
            )
            self.assertEqual(
                checker._reload(run.parent),
                {
                    "loader": "go2_depth_ppo",
                    "device": "cpu",
                    "schema_version": 2,
                    "repeatable": True,
                    "camera_sensitive": True,
                },
            )


class StairsLearningTests(unittest.TestCase):
    def test_full_check_passes_with_real_cnn_media_protocol_and_prints_exactly_one_pass(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            complete_fixture(root)
            checker.receipt(root)
            captured = io.StringIO()
            with redirect_stdout(captured):
                evidence = checker.check(root)
            self.assertEqual(
                captured.getvalue().splitlines(), ["DEPTH STAIRS SMOKE ppo PASS"]
            )
            self.assertEqual(evidence["gate"], "local-complete")
            self.assertIn("not established locally", evidence["server_publication"])
            readout = evidence["learning"]["encoder"]
            self.assertIsNone(readout["torch_allocated_peak_mib"])
            self.assertEqual(
                readout["torch_allocated_peak_unavailable_reason"],
                "PPO does not record a Torch allocation peak",
            )
            self.assertGreater(readout["device_peak_mib"], 0)
            self.assertTrue(
                evidence["learning"]["critic"]["trainable_parameters_moved"] > 0
            )
            self.assertEqual(evidence["diagnostic"]["episodes"], 80)
            self.assertEqual(evidence["metric_updates"], 50)

    def test_critic_learning_gate_rejects_unmoved_and_nonfinite_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            complete_fixture(root)
            moved = checker._learning(root)["critic"]["trainable_parameters_moved"]
            self.assertGreater(moved, 0)
        for defect in ("param_unmoved", "nonfinite"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                complete_fixture(root)
                final = torch.load(
                    root / "run/model_49.pt", map_location="cpu", weights_only=False
                )
                state = copy.deepcopy(final["critic_state_dict"])
                if defect == "param_unmoved":
                    before = torch.load(
                        root / "run/model_24.pt", map_location="cpu", weights_only=False
                    )["critic_state_dict"]
                    state["mlp.0.weight"] = before["mlp.0.weight"].clone()
                else:
                    state["mlp.0.bias"] = torch.tensor([float("nan")])
                final["critic_state_dict"] = state
                torch.save(final, root / "run/model_49.pt")
                with self.assertRaises(ValueError):
                    checker._learning(root)

    def test_encoder_and_trace_defects_refuse(self):
        cases = (
            "unchanged",
            "nonfinite_init",
            "empty_trace",
            "malformed_trace",
            "negative_trace",
        )
        for defect in cases:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                complete_fixture(root)
                if defect == "unchanged":
                    final = torch.load(
                        root / "run/model_49.pt", map_location="cpu", weights_only=False
                    )
                    init = torch.load(
                        root / "run/depth_encoder_init.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    state = {**final["actor_state_dict"]}
                    for key, value in init.items():
                        state["cnns.camera." + key] = value.clone()
                    final["actor_state_dict"] = state
                    torch.save(final, root / "run/model_49.pt")
                elif defect == "nonfinite_init":
                    init = torch.load(
                        root / "run/depth_encoder_init.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    first = next(iter(init))
                    init[first] = torch.full_like(init[first], float("nan"))
                    torch.save(init, root / "run/depth_encoder_init.pt")
                else:
                    (root / "gpu-memory.csv").write_text(
                        {
                            "empty_trace": "",
                            "malformed_trace": "bad\n",
                            "negative_trace": "-5\n12500\n",
                        }[defect]
                    )
                with self.assertRaises(ValueError):
                    checker._learning(root)


class StairsReceiptLifecycleTests(unittest.TestCase):
    def test_receipt_command_is_exclusive_and_validates_seal_stage_codes_and_online(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            complete_fixture(root)
            first = checker.receipt(root)
            self.assertEqual(first["schema_version"], checker.RECEIPT_SCHEMA)
            self.assertEqual(set(first["artifacts"]), set(checker.STABLE_ARTIFACTS))
            self.assertFalse(first["audit_trail"]["launch.txt"]["hashed"])
            with self.assertRaisesRegex(ValueError, "already exists"):
                checker.receipt(root)
            checker.check(root)

    def test_receipt_refuses_missing_seal_missing_stage_code_and_missing_online(self):
        cases = (
            (
                "no_seal",
                lambda root: (root / "launch.txt").write_text(
                    "".join(
                        line + "\n"
                        for line in (root / "launch.txt").read_text().splitlines()
                        if not line.startswith(checker.SEAL_MARKER)
                    )
                ),
            ),
            (
                "stage_code_missing",
                lambda root: (root / "launch.txt").write_text(
                    "".join(
                        line + "\n"
                        for line in (root / "launch.txt").read_text().splitlines()
                        if not line.startswith("diagnostic_exit_code=")
                    )
                ),
            ),
            (
                "stage_code_failed",
                lambda root: (root / "launch.txt").write_text(
                    (root / "launch.txt")
                    .read_text()
                    .replace("diagnostic_exit_code=0", "diagnostic_exit_code=2")
                ),
            ),
            ("online_absent", lambda root: (root / "online.json").unlink()),
            (
                "producer_online_absent",
                lambda root: (root / "run/online.json").unlink(),
            ),
            ("artifact_missing", lambda root: (root / "gpu-memory.csv").unlink()),
            (
                "slurm_snapshot_missing",
                lambda root: (root / "slurm-output.log").unlink(),
            ),
        )
        for defect, mutate in cases:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                complete_fixture(root)
                mutate(root)
                with self.assertRaises(ValueError):
                    checker.receipt(root)

    def test_post_seal_mutation_of_a_hashed_artifact_refuses_check(self):
        for artifact in ("gpu-memory.csv", "slurm-output.log"):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                complete_fixture(root)
                checker.receipt(root)
                with (root / artifact).open("a") as handle:
                    handle.write(
                        "99999\n" if artifact.endswith(".csv") else "post-seal noise\n"
                    )
                with redirect_stderr(io.StringIO()), self.assertRaises(ValueError):
                    checker.check(root)

    def test_launch_ordering_and_selector_consistency_gate(self):
        cases = (
            ("end_before_start", lambda lines: lines[::-1]),
            (
                "seal_before_sampler_end",
                lambda lines: [
                    line
                    for line in lines
                    if not line.startswith(("gpu_memory_end_utc=", checker.SEAL_MARKER))
                ]
                + [
                    line
                    for line in lines
                    if line.startswith(checker.SEAL_MARKER)
                    or line.startswith("gpu_memory_end_utc=")
                ][::-1],
            ),
            (
                "selector_drift",
                lambda lines: [
                    line.replace(" -i GPU-abc -l 1", " -i GPU-other -l 1")
                    if line.startswith("gpu_memory_sampler")
                    else line
                    for line in lines
                ],
            ),
            (
                "no_positive_trace_stamp",
                lambda lines: [
                    line.replace(
                        "online_evidence_copy=producer_to_package bytes=512",
                        "online_evidence_copy=producer_to_package bytes=0",
                    )
                    for line in lines
                ],
            ),
        )
        for defect, mutate in cases:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                complete_fixture(root)
                (root / "launch.txt").write_text(
                    "".join(
                        line + "\n"
                        for line in mutate(
                            (root / "launch.txt").read_text().splitlines()
                        )
                    )
                )
                with self.assertRaises(ValueError):
                    checker._launch_facts(root, NAME)


class StairsDiagnosticTests(unittest.TestCase):
    def mutated(self, change):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        complete_fixture(root)
        checker.receipt(root)
        path = root / "diagnostic.json"
        report = json.loads(path.read_text())
        change(report, root)
        path.write_text(json.dumps(report))
        return root

    def test_diagnostic_contract_mutations_refuse(self):
        cases = (
            (
                "rough_prefix",
                lambda report, root: report.update(
                    evaluation_config="routed_stratified_v2",
                    **{
                        "routed_stratified_v2/rows": report[f"{checker.PROFILE}/rows"],
                        "routed_stratified_v2/evaluation_config": "routed_stratified_v2",
                    },
                ),
            ),
            (
                "complete_slice",
                lambda report, root: (
                    report.update(evaluation_complete=True),
                    report.pop("evaluation_incomplete_reason"),
                ),
            ),
            (
                "protocol_digest_drift",
                lambda report, root: report.update(protocol_digest="0" * 64),
            ),
            (
                "transition_clock_present",
                lambda report, root: report.update(
                    transitions=4915200, transitions_unavailable_reason=None
                ),
            ),
            ("wrong_rows", lambda report, root: report.update(rows=[0, 3, 6])),
            (
                "checkpoint_foreign",
                lambda report, root: report.update(
                    checkpoint="/elsewhere/run/model_49.pt"
                ),
            ),
            (
                "identity_band_drift",
                lambda report, root: report[
                    f"{checker.PROFILE}/row_0/condition_identity"
                ].update(difficulty_range=[0.5, 0.6]),
            ),
            (
                "row_aggregate_nonfinite",
                lambda report, root: report.__setitem__(
                    f"{checker.PROFILE}/row_9/return_mean", None
                ),
            ),
            (
                "episode_completion_gap",
                lambda report, root: report[f"{checker.PROFILE}/row_0/episodes_detail"][
                    "truncated"
                ].__setitem__(0, 0),
            ),
            (
                "missing_per_env_records",
                lambda report, root: report[
                    f"{checker.PROFILE}/row_0/episodes_detail"
                ].update(env_id=list(range(19))),
            ),
            (
                "provenance_job_drift",
                lambda report, root: (root / "diagnostic.provenance.json").write_text(
                    json.dumps(
                        {
                            "entry_point": "eval_routed_stratified.py",
                            "site": "kit",
                            "run_dir": str(root),
                            "source_commit": PINS["source_commit"],
                            "resolved_config_sha256": "d" * 64,
                            "slurm_job_id": "999",
                        }
                    )
                ),
            ),
        )
        for defect, change in cases:
            with self.subTest(defect=defect):
                root = self.mutated(change)
                receipt = json.loads((root / "receipt.json").read_text())
                with self.assertRaises(ValueError):
                    checker._diagnostic(root, receipt)

    def test_negative_finite_returns_are_valid_mechanics_and_nonfinite_refuse(self):
        root = self.mutated(
            lambda report, root: (
                report[f"{checker.PROFILE}/row_0/episodes_detail"].update(
                    {"return": [-25.0] * 20}
                ),
                report.update({f"{checker.PROFILE}/row_0/return_mean": -25.0}),
            )
        )
        receipt = json.loads((root / "receipt.json").read_text())
        self.assertEqual(checker._diagnostic(root, receipt)["episodes"], 80)
        root = self.mutated(
            lambda report, root: report[f"{checker.PROFILE}/row_0/episodes_detail"][
                "return"
            ].__setitem__(0, float("nan"))
        )
        with self.assertRaises(ValueError):
            checker._diagnostic(root, json.loads((root / "receipt.json").read_text()))

    def test_pid_submit_flow_compares_against_actual_launch_job_stamp(self):
        name = "go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-pid123"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            complete_fixture(root)
            rename_run(root, name, "424242")
            checker.receipt(root)
            launch = checker._launch_facts(root, name)
            receipt = json.loads((root / "receipt.json").read_text())
            self.assertEqual(
                (receipt["kit_run_uid"], launch["slurm_job_id"]), ("pid123", "424242")
            )
            self.assertEqual(checker._diagnostic(root, receipt, launch)["episodes"], 80)
            rewrite(
                root / "diagnostic.provenance.json",
                lambda data: data.update(slurm_job_id="999"),
            )
            with self.assertRaisesRegex(ValueError, "actual launch slurm job stamp"):
                checker._diagnostic(root, receipt, launch)

    def test_job_identity_stamp_consistency_preserved_and_mismatch_refused_at_receipt(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            complete_fixture(root)
            self.assertEqual(checker._launch_facts(root, NAME)["slurm_job_id"], "123")
            (root / "launch.txt").write_text(
                (root / "launch.txt")
                .read_text()
                .replace("slurm_job_id=123", "slurm_job_id=424242")
            )
            with self.assertRaisesRegex(
                ValueError, "differs from the job-form run uid"
            ):
                checker._launch_facts(root, NAME)
            with self.assertRaisesRegex(
                ValueError, "differs from the job-form run uid"
            ):
                checker.receipt(root)

    def test_protocol_checkpoint_missing_or_altered_refuses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = {"protocol_checkpoint": str(Path(temp) / "absent.pt")}
            with self.assertRaises(ValueError):
                checker._stairs_protocol(report)
            altered = Path(temp) / "altered.pt"
            raw = bytearray(protocol_source().read_bytes())
            raw[len(raw) // 2] ^= 0xFF
            altered.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                checker._stairs_protocol({"protocol_checkpoint": str(altered)})


class StairsMediaAndMetricsTests(unittest.TestCase):
    def mutated_media(self, change):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        complete_fixture(root)
        checker.receipt(root)
        path = root / "final.capture.json"
        side = json.loads(path.read_text())
        change(side, root)
        path.write_text(json.dumps(side))
        return root

    def test_media_contract_mutations_refuse(self):
        from scripts.render_go2_depth_smoke_preview import _decode

        cases = (
            ("wrong_fps", lambda side, root: side.update(fps=60)),
            ("clock_drift", lambda side, root: side.update(iteration=50)),
            (
                "checkpoint_drift",
                lambda side, root: side.update(checkpoint_sha256="0" * 64),
            ),
            (
                "witness_sha_drift",
                lambda side, root: side["camera_input_witness"].update(sha256="1" * 64),
            ),
            (
                "flat_witness",
                lambda side, root: side["camera_input_witness"].update(std=0.0),
            ),
            (
                "witness_out_of_range",
                lambda side, root: side["camera_input_witness"].update(
                    min=-0.9, max=0.4
                ),
            ),
            ("decoded_disagreement", lambda side, root: side.update(frames=99)),
        )
        for defect, change in cases:
            with self.subTest(defect=defect):
                root = self.mutated_media(change)
                receipt = json.loads((root / "receipt.json").read_text())
                config, schema, digest = checker._stairs_protocol(
                    {"protocol_checkpoint": str(protocol_source())}
                )
                with self.assertRaises(ValueError):
                    checker._media(root, receipt, config, schema, digest)

    def test_undecodable_media_refuses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            complete_fixture(root)
            checker.receipt(root)
            (root / "final.mp4").write_bytes(b"not a video")
            receipt = json.loads((root / "receipt.json").read_text())
            config, schema, digest = checker._stairs_protocol(
                {"protocol_checkpoint": str(protocol_source())}
            )
            with self.assertRaises(Exception):
                checker._media(root, receipt, config, schema, digest)

    def test_metric_manifest_violations_refuse(self):
        from scripts.check_go2_depth_smoke import check_metrics

        def rows_variant(change):
            rows = metric_rows()
            change(rows)
            return rows

        cases = (
            (
                "missing_key",
                lambda rows: rows[0].pop("Loss/value")
                if "Loss/value" in rows[0]
                else rows[0].pop(sorted(rows[0])[4]),
            ),
            (
                "nonfinite",
                lambda rows: rows[3].update(
                    {
                        sorted(
                            k for k in rows[3] if k not in ("iteration", "transitions")
                        )[0]: float("nan")
                    }
                ),
            ),
            ("axis_outside_budget", lambda rows: rows[7].update(iteration=99)),
            (
                "stray_clip_event",
                lambda rows: rows[10].update({"media/clip_attempts": 1}),
            ),
        )
        for defect, change in cases:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "metrics.jsonl"
                path.write_text(
                    "".join(json.dumps(row) + "\n" for row in rows_variant(change))
                )
                with self.assertRaises((ValueError, AssertionError)):
                    check_metrics("b", path)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in metric_rows()))
            self.assertEqual(check_metrics("b", path), 50)


class StairsOnlineTests(unittest.TestCase):
    def mutated_online(self, change):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        complete_fixture(root)
        checker.receipt(root)
        data = json.loads((root / "online.json").read_text())
        change(data)
        (root / "online.json").write_text(json.dumps(data, sort_keys=True) + "\n")
        return root

    def test_online_evidence_mutations_refuse(self):
        cases = (
            (
                "byte_drift",
                lambda data: data.update(
                    url="https://wandb.ai/fake-entity/mjlab/runs/abc1239"
                ),
            ),
            ("foreign_run_id", lambda data: data.update(wandb_run_id="ffffff")),
            ("offline_mode", lambda data: data.update(online_mode="offline")),
            (
                "name_drift",
                lambda data: data.update(
                    run_name="go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job999-0"
                ),
            ),
            ("group_drift", lambda data: data.update(group="other-group")),
            ("entity_drift", lambda data: data.update(entity="someone-else")),
            (
                "url_incoherent",
                lambda data: data.update(url="https://example.com/nowhere"),
            ),
            (
                "config_budget_fabricated",
                lambda data: data["train_config"].update(max_iterations=7),
            ),
            ("extra_top_level_key", lambda data: data.update(api_key_hint="x")),
            (
                "credential_shaped",
                lambda data: data.update(tags=["robot:go2-depth", "secret:token"]),
            ),
            (
                "experiment_drift",
                lambda data: data["train_config"].update(
                    experiment_name="other_experiment"
                ),
            ),
        )
        for defect, change in cases:
            with self.subTest(defect=defect):
                root = self.mutated_online(change)
                with self.assertRaises(ValueError):
                    checker._online(
                        root,
                        json.loads((root / "receipt.json").read_text()),
                        checker._launch_facts(root, NAME),
                    )

    def test_leg1_stored_config_max_iterations_25_is_truthful_not_inconsistent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            complete_fixture(root)
            checker.receipt(root)
            evidence = checker._online(
                root,
                json.loads((root / "receipt.json").read_text()),
                checker._launch_facts(root, NAME),
            )
            self.assertEqual(evidence["max_iterations"], 25)


class StairsRecoveryGateTests(unittest.TestCase):
    """Recovery receipt/check for the postprocess-only completion of the failed 7464617 chain."""

    PID_NAME = "go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-pid3355866"
    ATTEMPT_JOB, RECOVERY_JOB = "7464617", "424242"
    CONSUMER_COMMIT = "9" * 40
    ATTEMPT_LAUNCH = f"""robot=Unitree Go2 task=Unitree-Go2-Stairs-G1Cmd-Depth arm=b seed=0 envs=4096 rollout=24 updates=50 leg1_target=25 leg1_final=model_24.pt leg1_transitions=2457600 dtype=fp32
identity={{name}} group={GROUP} job_type=ppo tags={TAGS}
slurm_job_id=7464617
native_log_root=/workspace/logs/rsl_rl/go2_depth_velocity/{{name}}
leg1_witnesses=1
gpu_memory_selector=0
gpu_memory_units=MiB
gpu_memory_interval_seconds=1
gpu_memory_scope=whole_chain
gpu_memory_sampler nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -l 1
gpu_memory_start_utc=2026-10-05T21:38:58Z
leg1 containers/kit-go2-depth-stairs-run.sh ppo 25
container_wandb_mode=online
leg1_exit_code=0
leg1_verified_wandb_run_id={NATIVE["wandb_run_id"]}
leg2_gate=provenance_reverified leg2_witnesses=0
leg2 containers/kit-go2-depth-stairs-run.sh ppo 50
leg2_exit_code=0
leg2_verified_wandb_run_id={NATIVE["wandb_run_id"]}
stage apptainer exec image.sif python scripts/go2_depth_smoke_evidence.py stage-stairs-schema2 src pkg --wandb-run-id {NATIVE["wandb_run_id"]}
stage_exit_code=1
gpu_memory_end_utc=2026-10-05T21:44:58Z
"""
    RECOVERY_LAUNCH = f"""recovery_recipe={checker.RECOVERY_RECIPE} consumer_source_commit={CONSUMER_COMMIT} code_and_diff_tree_sha256={"8" * 64}
producer_pins={PINS["source_commit"]} {PINS["mjlab_commit"]} {PINS["input_sha256"]}
slurm_job_id=424242
gpu_memory_selector=GPU-abc
gpu_memory_units=MiB
gpu_memory_interval_seconds=1
gpu_memory_scope=postprocess
gpu_memory_sampler nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i GPU-abc -l 1
gpu_memory_start_utc=2026-10-06T10:00:00Z
attempt_evidence_copy=attempt/launch.txt bytes=512
attempt_evidence_copy=attempt/gpu-memory.csv bytes=1024
attempt_evidence_copy=attempt/gpu-memory.stderr bytes=0
attempt_evidence_copy=attempt/input-hashes.sha256 bytes=256
attempt_evidence_copy=attempt/slurm-output.log bytes=512
stage apptainer exec image.sif python scripts/go2_depth_smoke_evidence.py stage-stairs-schema2 native pkg --wandb-run-id {NATIVE["wandb_run_id"]}
stage_exit_code=0
diagnostic apptainer exec image.sif python scripts/eval_routed_stratified.py {checker.TASK} --policy depth-ppo
diagnostic_exit_code=0
preview apptainer exec image.sif python scripts/render_go2_depth_smoke_preview.py --arm b
preview_exit_code=0
online_evidence_copy=producer_to_package bytes=512
gpu_memory_end_utc=2026-10-06T10:20:00Z
evidence_sealed=2026-10-06T10:20:01Z
"""

    def recovery_fixture(self, root):
        run = complete_fixture(root)
        rename_run(root, self.PID_NAME, self.RECOVERY_JOB)
        # The recovery evaluator runs under the changed consumer tree, so its provenance names the
        # recovery consumer commit, not the training producer pin the native identity still carries.
        rewrite(
            root / "diagnostic.provenance.json",
            lambda data: data.update(source_commit=self.CONSUMER_COMMIT),
        )
        (root / "launch.txt").unlink()
        for absent in ("gpu-memory.csv", "gpu-memory.stderr", "slurm-output.log"):
            (root / absent).unlink()
        (run / "logging.json").unlink()
        attempt = root / "attempt"
        attempt.mkdir()
        (attempt / "launch.txt").write_text(
            self.ATTEMPT_LAUNCH.format(name=self.PID_NAME)
        )
        (attempt / "gpu-memory.csv").write_text("11000\n12500\n")
        (attempt / "gpu-memory.stderr").write_text("")
        (attempt / "input-hashes.sha256").write_text(
            "".join(f"{'a' * 64}  attempt-input\n")
        )
        (attempt / "slurm-output.log").write_text(
            "original failed chain slurm snapshot\n"
        )
        (root / "gpu-memory-postprocess.csv").write_text("9000\n10500\n")
        (root / "gpu-memory-postprocess.stderr").write_text("")
        (root / "input-hashes.sha256").write_text(
            "".join(f"{'f' * 64}  recovery-input\n")
        )
        (root / "recovery-launch.txt").write_text(self.RECOVERY_LAUNCH)
        return run

    def mutated(self, change=None, sealed=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.recovery_fixture(root)
        if change and not sealed:
            change(root)
        if sealed:
            checker.receipt_recovery(root)
            if change:
                change(root)
        return root

    def test_recovery_receipt_check_passes_with_distinct_pass_and_honest_attempt_block(
        self,
    ):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.recovery_fixture(root)
        checker.receipt_recovery(root)
        captured = io.StringIO()
        with redirect_stdout(captured):
            evidence = checker.check_recovery(root)
        self.assertEqual(
            captured.getvalue().splitlines(), ["DEPTH STAIRS SMOKE ppo RECOVERY PASS"]
        )
        self.assertEqual(evidence["gate"], "local-recovery-complete")
        receipt = json.loads((root / "receipt.json").read_text())
        self.assertEqual(receipt["schema_version"], checker.RECOVERY_SCHEMA)
        self.assertEqual(
            (
                receipt["original_attempt"]["job_id"],
                receipt["original_attempt"]["stage_exit_code"],
            ),
            (self.ATTEMPT_JOB, 1),
        )
        self.assertEqual(
            receipt["original_attempt"]["training_gpu_trace"]["scope"], "whole_chain"
        )
        self.assertEqual(
            (receipt["postprocess"]["job_id"], receipt["postprocess"]["recipe"]),
            (self.RECOVERY_JOB, checker.RECOVERY_RECIPE),
        )
        self.assertEqual(
            evidence["original_attempt"],
            {
                "job_id": self.ATTEMPT_JOB,
                "stage_exit_code": 1,
                "training_gpu_trace": {
                    "path": "attempt/gpu-memory.csv",
                    "scope": "whole_chain",
                    "sampled_by_job_id": self.ATTEMPT_JOB,
                },
            },
        )
        self.assertEqual(evidence["learning"]["encoder"]["device_peak_mib"], 12500.0)
        self.assertEqual(
            evidence["learning"]["critic"]["trainable_parameters_moved"] > 0, True
        )
        self.assertEqual(evidence["diagnostic"]["episodes"], 80)
        self.assertEqual(receipt["online"]["online_mode"], "online")

    def test_diagnostic_consumer_may_differ_from_producer_and_defaults_stay_producer(
        self,
    ):
        """Recovery: evaluator provenance names the consumer commit; v1 default still demands the producer pin."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.recovery_fixture(root)
        checker.receipt_recovery(root)
        receipt = json.loads((root / "receipt.json").read_text())
        self.assertNotEqual(
            receipt["postprocess"]["consumer_source_commit"], receipt["source_commit"]
        )
        launch = checker._recovery_launch_facts(root)
        evidence = checker._diagnostic(
            root,
            receipt,
            {"slurm_job_id": launch["slurm_job_id"]},
            expected_source_commit=receipt["postprocess"]["consumer_source_commit"],
        )
        self.assertEqual(evidence["episodes"], 80)
        with self.assertRaisesRegex(ValueError, "provenance pins malformed"):
            checker._diagnostic(root, receipt, {"slurm_job_id": launch["slurm_job_id"]})

    def test_recovery_refusals(self):
        def drop_line(path, prefix):
            lines = [
                line
                for line in path.read_text().splitlines()
                if not line.startswith(prefix)
            ]
            path.write_text("".join(line + "\n" for line in lines))

        cases = (
            (
                "attempt_stage_falsified_as_success",
                lambda root: (root / "attempt/launch.txt").write_text(
                    (root / "attempt/launch.txt")
                    .read_text()
                    .replace("stage_exit_code=1", "stage_exit_code=0")
                ),
                "actual failure",
            ),
            (
                "attempt_leg_incomplete",
                lambda root: (root / "attempt/launch.txt").write_text(
                    (root / "attempt/launch.txt")
                    .read_text()
                    .replace("leg1_exit_code=0", "leg1_exit_code=3")
                ),
                "did not complete",
            ),
            (
                "attempt_wandb_drift",
                lambda root: (root / "attempt/launch.txt").write_text(
                    (root / "attempt/launch.txt")
                    .read_text()
                    .replace(
                        "leg1_verified_wandb_run_id=" + NATIVE["wandb_run_id"],
                        "leg1_verified_wandb_run_id=other",
                    )
                ),
                "differs from the native identity",
            ),
            (
                "attempt_file_missing",
                lambda root: (root / "attempt/slurm-output.log").unlink(),
                "missing or empty",
            ),
            (
                "attempt_copy_stamp_missing",
                lambda root: drop_line(
                    root / "recovery-launch.txt",
                    "attempt_evidence_copy=attempt/slurm-output.log ",
                ),
                "do not cover",
            ),
            (
                "attempt_copy_stamp_empty",
                lambda root: (root / "recovery-launch.txt").write_text(
                    (root / "recovery-launch.txt")
                    .read_text()
                    .replace(
                        "attempt_evidence_copy=attempt/launch.txt bytes=512",
                        "attempt_evidence_copy=attempt/launch.txt bytes=0",
                    )
                ),
                "malformed or empty",
            ),
            (
                "postprocess_trace_empty",
                lambda root: (root / "gpu-memory-postprocess.csv").write_text(""),
                "missing or empty",
            ),
            (
                "recovery_seal_order_broken",
                lambda root: drop_line(
                    root / "recovery-launch.txt", "gpu_memory_end_utc="
                ),
                "sealed-chain lifecycle",
            ),
            (
                "recovery_stage_failed",
                lambda root: (root / "recovery-launch.txt").write_text(
                    (root / "recovery-launch.txt")
                    .read_text()
                    .replace("preview_exit_code=0", "preview_exit_code=2")
                ),
                "did not succeed",
            ),
            (
                "producer_pin_stamp_drift",
                lambda root: (root / "recovery-launch.txt").write_text(
                    (root / "recovery-launch.txt")
                    .read_text()
                    .replace(
                        "producer_pins=" + PINS["source_commit"],
                        "producer_pins=" + "2" * 40,
                    )
                ),
                "differs from the native pins",
            ),
        )
        for defect, change, message in cases:
            with self.subTest(defect=defect), redirect_stderr(io.StringIO()):
                root = self.mutated(change)
                with self.assertRaisesRegex(ValueError, message):
                    checker.receipt_recovery(root)

    def test_post_seal_mutations_refuse_check(self):
        cases = (
            (
                "attempt_bytes_mutated",
                lambda root: (root / "attempt/gpu-memory.csv")
                .open("a")
                .write("99999\n"),
            ),
            (
                "attempt_launch_appended",
                lambda root: (root / "attempt/launch.txt")
                .open("a")
                .write("tamper=1\n"),
            ),
            (
                "receipt_schema_downgraded",
                lambda root: rewrite(
                    root / "receipt.json",
                    lambda data: data.update(schema_version=checker.RECEIPT_SCHEMA),
                ),
            ),
            (
                "postprocess_job_drift",
                lambda root: rewrite(
                    root / "receipt.json",
                    lambda data: data["postprocess"].update(job_id="999"),
                ),
            ),
        )
        for defect, change in cases:
            with self.subTest(defect=defect), redirect_stderr(io.StringIO()):
                root = self.mutated(change, sealed=True)
                with self.assertRaises(ValueError):
                    checker.check_recovery(root)

    def test_recovery_cli_is_exclusive_and_wired(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.recovery_fixture(root)
        for argv in (
            ["checker", "receipt-recovery", str(root)],
            ["checker", "check-recovery", str(root)],
        ):
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as out:
                checker.main()
            self.assertIn("RECOVERY", out.getvalue()) if argv[1].startswith(
                "check"
            ) else None
        with (
            patch.object(sys, "argv", ["checker", "receipt-recovery", str(root)]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as outcome,
        ):
            checker.main()
        self.assertEqual(outcome.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
