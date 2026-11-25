import io, json, os, tempfile, unittest
import shutil
from collections import OrderedDict
from pathlib import Path
import torch
from unittest.mock import patch
from scripts import check_go2_depth_smoke as checker
from tests.logging.contract import Context, environment_keys, keys
from scaldp.training_eval.depth_adapters import depth_policy_schema
from scaldp.training_eval.stratified import stratified_difficulty_band


class HistoricalProtocolTests(unittest.TestCase):
    def test_schema1_protocol_retains_recorded_identity(self):
        config, schema, digest = checker._depth_protocol()
        self.assertEqual(config["task_id"], "Unitree-Go2-Rough-G1Cmd-Depth")
        self.assertEqual(config["contract"]["observation_schema_version"], 1)
        self.assertEqual(
            config["depth_protocol_source"]["checkpoint_sha256"],
            "21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce",
        )
        self.assertEqual(
            digest, "89a61911e147534b5f44d97a27ea6aae07bec985abae4d672ad0afa95f86196a"
        )
        self.assertEqual(
            schema, depth_policy_schema(task_id=checker.TASK, schema_version=1)
        )


def metric_rows(arm):
    envs, steps, updates = checker.BUDGETS[arm]
    per = envs * steps
    fs = ("stairs", "slopes", "rough", "waves")
    bounded = arm == "d"
    manifest = {"b": "ppo", "c": "dagger-depth", "d": "l2-candidate-a"}[arm]
    valid = fs if arm in "cd" else ()
    active = fs if bounded else ()
    ctx = Context(
        families=fs,
        joints=tuple(depth_policy_schema()["action"]["joint_order"]) if bounded else (),
        valid_families=valid,
        active_families=active,
        env_keys=tuple(
            k
            for k in environment_keys("go2", support_bounded=bounded)
            if not k.startswith("Episode_Metrics/action_")
        ),
        support_bounded=bounded,
    )
    required, _ = keys(
        manifest, context=ctx, diagnostics=("routed", "eta_bound") if bounded else ()
    )
    rows = []
    for i in range(updates):
        row = {k: 1.0 for k in required}
        row.update(iteration=i if arm == "b" else i + 1, transitions=(i + 1) * per)
        if arm == "d":
            row["trudi/peak_gpu_memory_mb"] = 3000.0
        if arm == "c":
            row.update(
                {
                    "dagger/valid_rows": per,
                    "dagger/update_skipped": 0,
                    "dagger/optimizer_steps": i + 1,
                    "dagger/mse": 0.5,
                    "dagger/oracle/valid_fraction": 1.0,
                    "dagger/oracle/invalid_rows": 0,
                }
            )
            for f in fs:
                row[f"dagger/oracle/count_{f}"] = per // 4
                row[f"dagger/oracle/share_{f}"] = 0.25
                row[f"dagger/teacher/{f}/action_abs_mean"] = 1.0
                row[f"dagger/teacher/{f}/action_nominal_exceedance"] = 0.1
        if bounded:
            row["trudi/teacher/oracle/valid_fraction"] = 1.0
            row["trudi/teacher/guided_kd/route/invalid_rows"] = 0
            for f in fs:
                row[f"trudi/teacher/guided_kd/route/count/{f}"] = per // 4
                row[f"trudi/teacher/oracle/share_{f}"] = 0.25
                row[f"trudi/teacher/family/{f}/guided_kd/active_rows"] = 1.0
        rows.append(row)
    if arm == "c":
        rows.extend(
            (
                {
                    "iteration": updates,
                    "transitions": per * updates,
                    "media/clip": {
                        "type": "Video",
                        "path": f"/workspace/logs/herdr-scratch/go2-depth/smokes/c/{checker.ALGO['c']}-job123-0/videos/final-smoke_4915200.mp4",
                    },
                },
                {
                    "iteration": updates,
                    "transitions": per * updates,
                    "media/clip_attempts": 1,
                    "media/clip_written": 1,
                    "media/clip_failed": 0,
                },
            )
        )
    return rows


def write_metrics(root, arm, rows=None):
    path = root / "run/metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in (rows or metric_rows(arm))))
    return path


class CompletionArtifactTests(unittest.TestCase):
    def fixture(self, root, arm):
        algo = checker.ALGO[arm]
        name = f"go2.g1cmd.smoke.{algo}-mixed-uniformnoise-s0-job123-0"
        envs, steps, updates = checker.BUDGETS[arm]
        total = envs * steps * updates
        files = checker.COMMON | checker.ARM_FILES[arm]
        for rel in files.values():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("evidence\n")
        if arm == "b":
            (root / "run/params/agent.yaml").write_text(
                json.dumps(
                    {
                        "seed": 0,
                        "num_steps_per_env": steps,
                        "run_name": f"go2.g1cmd.smoke.ppo-mixed-uniformnoise-s0-job123-0",
                        "obs_groups": {
                            "actor": ["actor", "camera"],
                            "critic": ["critic"],
                        },
                        "actor": {"cnn_cfg": {"output_channels": [16]}},
                        "critic": {"hidden_dims": [1]},
                    }
                )
            )
            (root / "run/params/env.yaml").write_text(
                json.dumps({"scene": {"num_envs": envs}})
            )
        rid = "abc123"
        owner = root / f"run/wandb/offline-run-date-{rid}/run-{rid}.wandb"
        owner.parent.mkdir(parents=True)
        owner.write_bytes(b"payload")
        run = root / "run"
        write_metrics(root, arm)
        if arm == "b":
            (run / "run_complete.json").write_text(
                json.dumps(
                    dict(
                        target_iterations=50,
                        end_iterations=50,
                        target_transitions=total,
                        end_transitions=total,
                    )
                )
            )
            (run / "legs.jsonl").write_text(
                json.dumps(
                    dict(
                        ended="complete",
                        target_iterations=50,
                        end_iterations=50,
                        target_transitions=total,
                        end_transitions=total,
                    )
                )
                + "\n"
            )
            (run / "ppo_run_identity.json").write_text(
                json.dumps(
                    dict(
                        run_name=name,
                        wandb_run_id=rid,
                        target_history=[{"ended": "complete"}],
                        baseline_config={
                            "env": {"scene": {"num_envs": envs}},
                            "agent": {"num_steps_per_env": steps, "seed": 0},
                        },
                    )
                )
            )
            torch.save(
                {
                    "iter": 49,
                    "actor_state_dict": OrderedDict(
                        {
                            "cnns.camera.0.weight": torch.tensor([2.0, 1.0]),
                            "cnns.camera.0.bias": torch.tensor([0.5, 0.0]),
                        }
                    ),
                    "critic_state_dict": {},
                    "optimizer_state_dict": {},
                    "infos": {},
                },
                run / "model_49.pt",
            )
        elif arm == "c":
            torch.save(
                {
                    "format_version": 1,
                    "algorithm": "routed_depth_dagger",
                    "resolved_config": {"task_id": checker.TASK, "seed": 0},
                    "clocks": {
                        "completed_cycles": updates,
                        "optimizer_steps": updates,
                        "transitions": total,
                    },
                    "student": {
                        "cnns.camera.cnn.0.weight": torch.tensor([2.0, 1.0]),
                        "cnns.camera.cnn.0.bias": torch.tensor([0.5, 0.0]),
                    },
                },
                run / "model_final.pt",
            )
        else:
            marker = dict(
                schema_version="trudi-run-complete/v2",
                algorithm="trudi-base",
                profile="canonical_reverse_base",
                task=checker.TASK,
                seed=0,
                target_transitions=total,
                actual_transitions=total,
                expected_iterations=updates,
                actual_iterations=updates,
                evaluations_expected=0,
                evaluations_written=0,
                evaluations_failed=0,
                clips_written=0,
                wandb_run_id=rid,
                final_checkpoint="/remote/model_final.pt",
                source_commit="a" * 40,
                resolved_config_sha256="c" * 64,
            )
            (run / "run_complete.json").write_text(json.dumps(marker))
            (run / "legs.jsonl").write_text(
                json.dumps(
                    dict(
                        ended="complete",
                        target_transitions=total,
                        end_transitions=total,
                        target_iterations=updates,
                        end_iterations=updates,
                    )
                )
                + "\n"
            )
            (run / "provenance.json").write_text(
                json.dumps(
                    dict(source_commit="a" * 40, resolved_config_sha256="c" * 64)
                )
            )
            torch.save(
                {
                    "actor": {
                        "forward_score.depth_encoder.cnn.0.weight": torch.tensor(
                            [2.0, 1.0]
                        ),
                        "forward_score.depth_encoder.cnn.0.bias": torch.tensor(
                            [0.5, 0.0]
                        ),
                    }
                },
                run / "model_final.pt",
            )
        initial = (
            {"0.weight": torch.tensor([1.0, 2.0]), "0.bias": torch.tensor([0.0, 0.0])}
            if arm == "b"
            else {
                "cnn.0.weight": torch.tensor([1.0, 2.0]),
                "cnn.0.bias": torch.tensor([0.0, 0.0]),
            }
        )
        torch.save(initial, run / "depth_encoder_init.pt")
        (root / "gpu-memory.csv").write_text("11000\n12500\n")
        tags = f"algo:{algo},seed:0,task:{checker.TASK},observation:depth,actor-scan:none,depth-pixel-noise:none,site:kit"
        stage = dict(
            arm=arm,
            run_id=rid,
            original_run_dir=f"/remote/{name}",
            original_checkpoint=f"/remote/{name}/model_{'49' if arm == 'b' else 'final'}.pt",
            checkpoint=f"/workspace/run/model_{'49' if arm == 'b' else 'final'}.pt",
        )
        (root / "launch.txt").write_text(
            f"robot=Unitree Go2 task={checker.TASK} arm={arm} seed=0 envs={envs} rollout={steps} updates={updates} transitions={total} dtype=fp32\ncode_commit={'a' * 40} code_and_diff_tree_sha256={'b' * 64}\nidentity={name} group=go2-depth-{algo}-mixed-uniformnoise job_type={algo} tags={tags}\ncontainer_wandb_mode=offline\nstage_result={json.dumps(stage)}\n"
        )
        (root / "smoke_complete.json").write_text("{}")
        receipt = dict(
            schema_version="go2-depth-smoke-complete/v1",
            arm=arm,
            task_id=checker.TASK,
            seed=0,
            num_envs=envs,
            rollout_steps=steps,
            updates=updates,
            transitions=total,
            source_commit="a" * 40,
            code_and_diff_tree_sha256="b" * 64,
            wandb_mode="offline",
            train_exit_code=0,
            diagnostic_exit_code=0,
            preview_exit_code=0,
            run_name=name,
            group=f"go2-depth-{algo}-mixed-uniformnoise",
            job_type=algo,
            tags=tags,
            original_run_dir=f"/remote/{name}",
            original_checkpoint=f"/remote/{name}/model_{'49' if arm == 'b' else 'final'}.pt",
            wandb_run_id=rid,
        )
        _, schema, digest = checker._depth_protocol()
        media_path = root / checker.ARM_FILES[arm]["final_smoke"]
        capture_path = root / checker.ARM_FILES[arm]["capture"]
        if arm == "c":
            side = {
                "variant": "final-smoke",
                "task_id": checker.TASK,
                "iteration": 50,
                "transitions": total,
                "seed": 0,
                "difficulty": 0.8,
                "fps": 30,
                "seconds": 10,
            }
        else:
            side = {
                "schema_version": "go2-depth-smoke-preview/v1",
                "arm": arm,
                "task_id": checker.TASK,
                "iteration": updates - (arm == "b"),
                "transitions": total,
                "seed": 0,
                "difficulty": 0.8,
                "seconds": 10,
                "fps": 30,
                "checkpoint_sha256": checker._sha(
                    root / checker.ARM_FILES[arm]["checkpoint"]
                ),
                "depth_schema": schema,
                "sampler": "deterministic_mean" if arm == "b" else "ode",
                "perturbed": False,
                "source_snapshot": None,
                "wandb_mode": "offline",
                "wandb_publication": "not_requested_standalone_preview",
                "frames": 300,
                "width": 960,
                "height": 540,
                "encoder_fps": 30.0,
            }
        capture_path.write_text(json.dumps(side))
        receipt = dict(
            schema_version="go2-depth-smoke-complete/v1",
            arm=arm,
            task_id=checker.TASK,
            seed=0,
            num_envs=envs,
            rollout_steps=steps,
            updates=updates,
            transitions=total,
            source_commit="a" * 40,
            code_and_diff_tree_sha256="b" * 64,
            wandb_mode="offline",
            train_exit_code=0,
            diagnostic_exit_code=0,
            preview_exit_code=0,
            run_name=name,
            group=f"go2-depth-{algo}-mixed-uniformnoise",
            job_type=algo,
            tags=tags,
            original_run_dir=f"/remote/{name}",
            original_checkpoint=f"/remote/{name}/model_{'49' if arm == 'b' else 'final'}.pt",
            wandb_run_id=rid,
        )
        artifacts = {k: checker._sha(root / v) for k, v in files.items()}
        artifacts["wandb_payload"] = checker._sha(owner)
        receipt["artifacts"] = artifacts
        report = dict(
            policy={"b": "depth-ppo", "c": "depth-dagger", "d": "depth-trudi"}[arm],
            task_id=checker.TASK,
            training_seed=0,
            sampler="ode",
            evaluation_config="routed_stratified_v2",
            evaluation_complete=False,
            evaluation_incomplete_reason="diagnostic: full protocol requires 200 episodes per row",
            rows=[0, 3, 6, 9],
            episodes_per_row=20,
            transitions=None if arm == "b" else total,
            transitions_unavailable_reason="checkpoint carries no transition clock"
            if arm == "b"
            else None,
            checkpoint=f"/workspace/logs/herdr-scratch/go2-depth/smokes/{arm}/run/model_{'49' if arm == 'b' else 'final'}.pt",
            checkpoint_sha256=checker._sha(root / checker.ARM_FILES[arm]["checkpoint"]),
            protocol_checkpoint_sha256="21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce",
            protocol_digest=digest,
            depth_schema=schema,
            wandb_run_id=None,
            wandb_run_id_unavailable_reason="--wandb was not given",
        )
        report["routed_stratified_v2/rows"] = [0, 3, 6, 9]
        report["routed_stratified_v2/evaluation_config"] = "routed_stratified_v2"
        from scaldp.training_eval.legacy_identity import condition_fingerprint

        cmap = [
            {
                "column": i,
                "family": ("stairs", "slopes", "rough", "waves")[min(i // 5, 3)],
            }
            for i in range(20)
        ]
        for row in (0, 3, 6, 9):
            p = f"routed_stratified_v2/row_{row}/"
            ident = dict(
                condition="routed_stratified_v2",
                task_id=checker.TASK,
                sampler="ode",
                episodes=20,
                episode_rule="one_episode_per_env",
                max_episode_steps=1000,
                grid_shape=[10, 20],
                command_seed=0,
                terrain_seed=0,
                terrain_curriculum=True,
                terrain_levels_curriculum=False,
                difficulty_range=list(stratified_difficulty_band(row, (0.0, 1.0), 10)),
                lateral_command=[0.0, 0.0],
                control_frequency_hz=50.0,
                terrain_sha256="c" * 64,
                depth_schema=schema,
            )
            detail = {
                k: [v] * 20
                for k, v in {
                    "return": 1.0,
                    "length": 1000.0,
                    "terminated": 0,
                    "truncated": 1,
                    "terrain_row": row,
                }.items()
            }
            detail.update(
                env_id=list(range(20)),
                terrain_column=list(range(20)),
                family=[x["family"] for x in cmap],
            )
            report.update(
                {
                    p + "condition_identity": ident,
                    p + "condition_fingerprint": condition_fingerprint(ident),
                    p + "condition_metadata": {"column_map": cmap},
                    p + "episodes": 20,
                    p + "max_episode_steps": 1000,
                    p + "episode_sampling": {"rule": "one_episode_per_env"},
                    p + "terrain_row": row,
                    p + "return_mean": 1.0,
                    p + "return_std": 0.0,
                    p + "episode_length_mean": 1000.0,
                    p + "episode_length_max": 1000,
                    p + "terminated_fraction": 0.0,
                    p + "fall_rate": 0.0,
                    p + "velocity_tracking_error_mean": 0.0,
                    p + "velocity_tracking_error_yaw_mean": 0.0,
                    p + "episodes_detail": detail,
                    p + "transitions": None if arm == "b" else total,
                }
            )
            if arm == "b":
                report[p + "transitions_unavailable_reason"] = (
                    "checkpoint carries no transition clock"
                )
        (root / "diagnostic.json").write_text(json.dumps(report))
        (root / "diagnostic.provenance.json").write_text(
            json.dumps(
                dict(
                    entry_point="eval_routed_stratified.py",
                    site="kit",
                    run_dir=f"/workspace/logs/herdr-scratch/go2-depth/smokes/{arm}",
                    source_commit="a" * 40,
                    resolved_config_sha256="d" * 64,
                    slurm_job_id="123",
                )
            )
        )
        receipt["artifacts"]["diagnostic"] = checker._sha(root / "diagnostic.json")
        receipt["artifacts"]["diagnostic_provenance"] = checker._sha(
            root / "diagnostic.provenance.json"
        )
        (root / "smoke_complete.json").write_text(json.dumps(receipt))
        return receipt

    def test_complete_staged_packages_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                checker,
                "_decode_smoke_clip",
                return_value={
                    "frames": 300,
                    "width": 960,
                    "height": 540,
                    "encoder_fps": 30.0,
                },
            ):
                for arm in "bcd":
                    root = Path(tmp) / arm
                    root.mkdir()
                    self.fixture(root, arm)
                    result = checker.check_artifacts(arm, root)
                    self.assertEqual(result["arm"], arm)
                    readout = result["readout"]
                    encoder_weight = "0.weight" if arm == "b" else "cnn.0.weight"
                    self.assertEqual(readout["device_peak_mib"], 12500.0)
                    self.assertEqual(
                        readout["device_peak_scope"],
                        "one-second sampled whole-device peak over the training command",
                    )
                    self.assertAlmostEqual(
                        readout["encoder_parameters"][encoder_weight]["change_l2"],
                        2**0.5,
                    )
                    self.assertAlmostEqual(
                        readout["encoder_parameters"][encoder_weight]["parameter_l2"],
                        5**0.5,
                    )
                    self.assertEqual(
                        readout["torch_allocated_peak_mib"],
                        3000.0 if arm == "d" else None,
                    )
                    if arm != "d":
                        self.assertEqual(
                            readout["torch_allocated_peak_unavailable_reason"],
                            "not recorded by this arm",
                        )

    def test_missing_drifted_and_wrong_identity_evidence_fails(self):
        cases = (
            ("b", "run/model_49.pt", b"mutated"),
            ("b", "run/run_complete.json", None),
            ("b", "run/ppo_run_identity.json", None),
            ("d", "run/run_complete.json", None),
            ("c", "smoke_complete.json", None),
            ("b", "run/depth_encoder_init.pt", None),
            ("c", "gpu-memory.csv", None),
            ("d", "run/depth_encoder_init.pt", b"changed"),
            ("d", "gpu-memory.csv", b"changed"),
        )
        for arm, rel, data in cases:
            with self.subTest(arm=arm, rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root, arm)
                path = root / rel
                if rel == "smoke_complete.json":
                    path.unlink()
                elif data is not None:
                    path.write_bytes(data)
                else:
                    path.unlink()
                with self.assertRaises(ValueError):
                    checker.check_artifacts(arm, root)

    def test_encoder_and_trace_witnesses_reject_bad_values(self):
        import torch

        failures = (
            "unchanged",
            "nonfinite",
            "final_nonfinite",
            "keys",
            "shape",
            "dtype",
            "empty",
            "malformed",
            "nonfinite_trace",
        )
        for defect in failures:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "run").mkdir()
                before = {
                    "cnn.weight": torch.tensor([1.0, 2.0]),
                    "cnn.bias": torch.tensor([0.0, 0.0]),
                }
                after = {"cnns.camera." + k: v.clone() for k, v in before.items()}
                after["cnns.camera.cnn.weight"] = torch.tensor([2.0, 1.0])
                after["cnns.camera.cnn.bias"] = torch.tensor([0.5, 0.0])
                if defect == "unchanged":
                    after["cnns.camera.cnn.bias"] = before["cnn.bias"].clone()
                if defect == "nonfinite":
                    before["cnn.weight"][0] = float("nan")
                if defect == "final_nonfinite":
                    after["cnns.camera.cnn.weight"][0] = float("nan")
                if defect == "keys":
                    after.pop("cnns.camera.cnn.bias")
                if defect == "shape":
                    after["cnns.camera.cnn.bias"] = torch.ones(3)
                if defect == "dtype":
                    after["cnns.camera.cnn.bias"] = torch.ones(2, dtype=torch.float64)
                torch.save(before, root / "run/depth_encoder_init.pt")
                (root / "gpu-memory.csv").write_text(
                    {"empty": "", "malformed": "bad\n", "nonfinite_trace": "nan\n"}.get(
                        defect, "100\n"
                    )
                )
                with self.assertRaises(ValueError):
                    checker._smoke_readout(
                        "b", root, {"actor_state_dict": after}, root / "metrics.jsonl"
                    )

    def test_ppo_iteration_off_by_one_and_counts_fail(self):
        for field, value in (("iter", 50), ("target_iterations", 49)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root, "b")
                ck = root / "run/model_49.pt"
                if field == "iter":
                    torch.save(
                        {"iter": value, "model_state_dict": {"weight": torch.ones(1)}},
                        ck,
                    )
                else:
                    p = root / "run/run_complete.json"
                    data = json.loads(p.read_text())
                    data[field] = value
                    p.write_text(json.dumps(data))
                rec = json.loads((root / "smoke_complete.json").read_text())
                rec["artifacts"]["checkpoint"] = checker._sha(ck)
                rec["artifacts"]["native_complete"] = checker._sha(
                    root / "run/run_complete.json"
                )
                (root / "smoke_complete.json").write_text(json.dumps(rec))
                with self.assertRaises(ValueError):
                    checker.check_artifacts("b", root)

    def test_ppo_accepts_legacy_model_state_dict_layout(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                checker,
                "_decode_smoke_clip",
                return_value={
                    "frames": 300,
                    "width": 960,
                    "height": 540,
                    "encoder_fps": 30.0,
                },
            ),
        ):
            root = Path(tmp)
            self.fixture(root, "b")
            ck = root / "run/model_49.pt"
            torch.save(
                {
                    "iter": 49,
                    "model_state_dict": {
                        "actor.cnns.camera.0.weight": torch.tensor([2.0, 1.0]),
                        "actor.cnns.camera.0.bias": torch.tensor([0.5, 0.0]),
                    },
                },
                ck,
            )
            receipt = json.loads((root / "smoke_complete.json").read_text())
            receipt["artifacts"]["checkpoint"] = checker._sha(ck)
            diagnostic = root / "diagnostic.json"
            report = json.loads(diagnostic.read_text())
            report["checkpoint_sha256"] = receipt["artifacts"]["checkpoint"]
            diagnostic.write_text(json.dumps(report))
            receipt["artifacts"]["diagnostic"] = checker._sha(diagnostic)
            (root / "smoke_complete.json").write_text(json.dumps(receipt))
            capture = root / "final-smoke.capture.json"
            side = json.loads(capture.read_text())
            side["checkpoint_sha256"] = receipt["artifacts"]["checkpoint"]
            capture.write_text(json.dumps(side))
            receipt["artifacts"]["capture"] = checker._sha(capture)
            (root / "smoke_complete.json").write_text(json.dumps(receipt))
            self.assertEqual(checker.check_artifacts("b", root)["arm"], "b")

    def test_dagger_rejects_fabricated_native_marker_and_wrong_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, "c")
            (root / "run/run_complete.json").write_text("{}")
            with self.assertRaises(ValueError):
                checker.check_artifacts("c", root)
            rec = json.loads((root / "smoke_complete.json").read_text())
            rec["task_id"] = "wrong"
            (root / "smoke_complete.json").write_text(json.dumps(rec))
            with self.assertRaises(ValueError):
                checker.check_artifacts("c", root)

    def test_wrong_count_offline_mode_and_external_symlink_fail(self):
        for field, value in (("transitions", 1), ("wandb_mode", "online")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root, "d")
                rec = json.loads((root / "smoke_complete.json").read_text())
                rec[field] = value
                (root / "smoke_complete.json").write_text(json.dumps(rec))
                with self.assertRaises(ValueError):
                    checker.check_artifacts("d", root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, "b")
            path = root / "run/model_49.pt"
            path.unlink()
            path.symlink_to("/etc/passwd")
            with self.assertRaises(ValueError):
                checker.check_artifacts("b", root)


class DiagnosticArtifactTests(unittest.TestCase):
    def test_valid_diagnostic_and_undefined_ratios_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = CompletionArtifactTests().fixture(root, "b")
            report = json.loads((root / "diagnostic.json").read_text())
            report["routed_stratified_v2/row_0/path_efficiency_mean"] = None
            (root / "diagnostic.json").write_text(json.dumps(report))
            receipt["artifacts"]["diagnostic"] = checker._sha(root / "diagnostic.json")
            (root / "smoke_complete.json").write_text(json.dumps(receipt))
            with patch.object(
                checker,
                "_decode_smoke_clip",
                return_value={
                    "frames": 300,
                    "width": 960,
                    "height": 540,
                    "encoder_fps": 30.0,
                },
            ):
                self.assertEqual(checker.check_artifacts("b", root)["arm"], "b")

    def test_incomplete_or_drifted_diagnostic_contract_fails(self):
        cases = (
            ("b", lambda r: r.update(rows=[0, 3, 6])),
            ("b", lambda r: r.update(rows=[0, 3, 3, 9])),
            ("b", lambda r: r.update(evaluation_complete=True)),
            ("b", lambda r: r.update(checkpoint_sha256="0" * 64)),
            ("b", lambda r: r.update(protocol_digest="0" * 64)),
            ("b", lambda r: r.update(depth_schema={})),
            (
                "b",
                lambda r: r["routed_stratified_v2/row_0/episodes_detail"][
                    "return"
                ].pop(),
            ),
            (
                "b",
                lambda r: r["routed_stratified_v2/row_0/episodes_detail"].update(
                    terrain_column=[0] * 20
                ),
            ),
            ("b", lambda r: r.update({"routed_stratified_v2/row_0/episodes": 19})),
            ("b", lambda r: r.update(episodes_per_row=2)),
            (
                "b",
                lambda r: r.update(
                    {"routed_stratified_v2/row_0/transitions_unavailable_reason": None}
                ),
            ),
            ("c", lambda r: r.update({"routed_stratified_v2/row_9/transitions": 1})),
        )
        for arm, mutate in cases:
            with (
                self.subTest(arm=arm, case=mutate),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                receipt = CompletionArtifactTests().fixture(root, arm)
                path = root / "diagnostic.json"
                report = json.loads(path.read_text())
                mutate(report)
                path.write_text(json.dumps(report))
                receipt["artifacts"]["diagnostic"] = checker._sha(path)
                (root / "smoke_complete.json").write_text(json.dumps(receipt))
                with self.assertRaises(ValueError):
                    checker.check_artifacts(arm, root)


class SmokeArtifactTests(unittest.TestCase):
    def test_full_bcd_packages_pass_all_artifact_layers(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                checker,
                "_decode_smoke_clip",
                return_value={
                    "frames": 300,
                    "width": 960,
                    "height": 540,
                    "encoder_fps": 30.0,
                },
            ),
        ):
            for arm in "bcd":
                root = Path(tmp) / arm
                root.mkdir()
                CompletionArtifactTests().fixture(root, arm)
                self.assertEqual(checker.check_artifacts(arm, root)["arm"], arm)

    def test_bad_capture_decode_publication_and_early_video_fail(self):
        for arm in "bcd":
            with (
                self.subTest(arm=arm),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(
                    checker,
                    "_decode_smoke_clip",
                    return_value={
                        "frames": 300,
                        "width": 960,
                        "height": 540,
                        "encoder_fps": 30.0,
                    },
                ),
            ):
                root = Path(tmp)
                rec = CompletionArtifactTests().fixture(root, arm)
                capture = root / checker.ARM_FILES[arm]["capture"]
                side = json.loads(capture.read_text())
                side["iteration"] = -1
                capture.write_text(json.dumps(side))
                rec["artifacts"]["capture"] = checker._sha(capture)
                (root / "smoke_complete.json").write_text(json.dumps(rec))
                with self.assertRaises(ValueError):
                    checker.check_artifacts(arm, root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            CompletionArtifactTests().fixture(root, "d")
            path = root / checker.ARM_FILES["d"]["final_smoke"]
            with (
                patch.object(
                    checker, "_decode_smoke_clip", side_effect=ValueError("corrupt mp4")
                ),
                self.assertRaises(ValueError),
            ):
                checker.check_artifacts("d", root)

    def test_c_failed_publication_and_d_early_video_fail(self):
        for arm in ("c", "d"):
            with (
                self.subTest(arm=arm),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(
                    checker,
                    "_decode_smoke_clip",
                    return_value={
                        "frames": 300,
                        "width": 960,
                        "height": 540,
                        "encoder_fps": 30.0,
                    },
                ),
            ):
                root = Path(tmp)
                rec = CompletionArtifactTests().fixture(root, arm)
                path = root / "run/metrics.jsonl"
                rows = [json.loads(x) for x in path.read_text().splitlines()]
                if arm == "c":
                    rows[-1]["media/clip_written"] = 0
                else:
                    rows.append(
                        {
                            "iteration": 9,
                            "transitions": 4718592,
                            "video": {"path": "early.mp4"},
                        }
                    )
                path.write_text("".join(json.dumps(x) + "\n" for x in rows))
                rec["artifacts"]["metrics"] = checker._sha(path)
                (root / "smoke_complete.json").write_text(json.dumps(rec))
                with self.assertRaises(ValueError):
                    checker.check_artifacts(arm, root)

    def test_preview_checkpoint_hash_and_missing_clip_fail(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                checker,
                "_decode_smoke_clip",
                return_value={
                    "frames": 300,
                    "width": 960,
                    "height": 540,
                    "encoder_fps": 30.0,
                },
            ),
        ):
            root = Path(tmp)
            rec = CompletionArtifactTests().fixture(root, "b")
            path = root / checker.ARM_FILES["b"]["capture"]
            side = json.loads(path.read_text())
            side["checkpoint_sha256"] = "0" * 64
            path.write_text(json.dumps(side))
            rec["artifacts"]["capture"] = checker._sha(path)
            (root / "smoke_complete.json").write_text(json.dumps(rec))
            with self.assertRaises(ValueError):
                checker.check_artifacts("b", root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            CompletionArtifactTests().fixture(root, "c")
            (root / checker.ARM_FILES["c"]["final_smoke"]).unlink()
            with self.assertRaises(ValueError):
                checker.check_artifacts("c", root)


class MetricArtifactTests(unittest.TestCase):
    def test_complete_arm_unions_cold_history_and_axes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arm in "bcd":
                self.assertEqual(
                    checker.check_metrics(arm, write_metrics(Path(tmp) / arm, arm)),
                    checker.BUDGETS[arm][2],
                )
            rows = metric_rows("b")
            rows[-1].update(
                {"Train/mean_reward": 0.0, "Train/mean_episode_length": 0.0}
            )
            self.assertEqual(
                checker.check_metrics(
                    "b", write_metrics(Path(tmp) / "sparse", "b", rows)
                ),
                50,
            )
            rows = metric_rows("d")
            rows[0].update(
                {
                    "trudi/kl_violation_fraction": 0.0,
                    "trudi/unmasked_reward_violated": None,
                    "trudi/unmasked_alpha_logp_violated": None,
                    "trudi/unmasked_beta_kl_violated": None,
                }
            )
            self.assertEqual(
                checker.check_metrics(
                    "d", write_metrics(Path(tmp) / "undefined", "d", rows)
                ),
                9,
            )

    def test_bad_union_crossed_key_axes_history_numbers_and_dagger_clock_fail(self):
        cases = (
            ("b", lambda r: r[0].pop("Loss/value")),
            ("b", lambda r: r[0].update({"dagger/mse": 0.2})),
            ("b", lambda r: r.pop(0)),
            ("b", lambda r: r[0].update({"Loss/entropy": float("nan")})),
            ("b", lambda r: r[0].update({"Loss/value": None})),
            ("d", lambda r: r[0].update({"trudi/teacher/oracle/valid_fraction": 0.4})),
            ("c", lambda r: r[-3].update({"dagger/optimizer_steps": 2})),
            ("c", lambda r: r[-1].update({"iteration": 49})),
        )
        for arm, mutate in cases:
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                rows = metric_rows(arm)
                mutate(rows)
                with self.assertRaises((ValueError, AssertionError)):
                    checker.check_metrics(arm, write_metrics(Path(tmp), arm, rows))
        with tempfile.TemporaryDirectory() as tmp:
            rows = metric_rows("b")
            rows[-1]["Train/mean_reward"] = 0.0
            with self.assertRaises((ValueError, AssertionError)):
                checker.check_metrics("b", write_metrics(Path(tmp), "b", rows))

    def test_guided_event_uses_strict_domains_and_rejects_domain_drift(self):
        params = (
            "raw_friction",
            "log_temperature",
            "log_lagrangian",
            "forward_score.depth_encoder.cnn.0.weight",
        )
        domains = (params, (1, 2))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            (run / "resolved_config.yaml").write_text("diffusion:\n  steps: 2\n")
            (run / "model_final.pt").write_bytes(b"checkpoint")
            from unittest.mock import patch

            with (
                patch(
                    "scaldp.training_eval.depth_adapters.depth_policy_schema",
                    return_value={},
                ),
                patch(
                    "scaldp.training_eval.depth_adapters.load_depth_model",
                    return_value=(None, "sha", {"actor_parameters": params}),
                ) as loader,
            ):
                self.assertEqual(checker._guided_domains(run), domains)
                self.assertEqual(loader.call_args.args[3:], ("go2_depth_trudi", "cpu"))
        for defect in (
            "missing_cnn",
            "extra_parameter",
            "wrong_timestep",
            "nonfinite",
            "exact",
        ):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                rows = metric_rows("d")
                ctx = Context(
                    families=("stairs", "slopes", "rough", "waves"),
                    joints=tuple(depth_policy_schema()["action"]["joint_order"]),
                    valid_families=("stairs", "slopes", "rough", "waves"),
                    active_families=("stairs", "slopes", "rough", "waves"),
                    actor_parameters=params,
                    timesteps=(1, 2),
                    env_keys=tuple(
                        k
                        for k in environment_keys("go2", support_bounded=True)
                        if not k.startswith("Episode_Metrics/action_")
                    ),
                    support_bounded=True,
                )
                base = keys(
                    "l2-candidate-a", context=ctx, diagnostics=("routed", "eta_bound")
                )
                full = keys(
                    "l2-candidate-a",
                    context=ctx,
                    diagnostics=("routed", "eta_bound", "guided"),
                )
                event = (full[0] | full[1]) - (base[0] | base[1])
                rows[0].update({k: 1.0 for k in event})
                if defect == "missing_cnn":
                    rows[0].pop(
                        "trudi/teacher/guided_kd/grad/layer/forward_score.depth_encoder.cnn.0.weight/q_norm_postclip"
                    )
                if defect == "extra_parameter":
                    rows[0][
                        "trudi/teacher/guided_kd/grad/layer/forward_score.unknown.weight/q_norm_postclip"
                    ] = 1.0
                if defect == "wrong_timestep":
                    rows[0]["trudi/teacher/guided_kd/ell_a_by_timestep/r9"] = 1.0
                if defect == "nonfinite":
                    rows[0][
                        "trudi/teacher/guided_kd/score_sq_error_unweighted_mean"
                    ] = None
                with patch.object(checker, "_guided_domains", return_value=domains):
                    if defect == "exact":
                        self.assertEqual(
                            checker.check_metrics(
                                "d", write_metrics(Path(tmp), "d", rows)
                            ),
                            9,
                        )
                    else:
                        with self.assertRaises((ValueError, AssertionError)):
                            checker.check_metrics(
                                "d", write_metrics(Path(tmp), "d", rows)
                            )


class RealSmokePolicyTests(unittest.TestCase):
    def test_real_bcd_checkpoints_reload_repeatably_and_use_camera(self):
        evidence = Path(os.environ.get("GO2_DEPTH_SMOKE_EVIDENCE_ROOT", "/missing"))
        if not evidence.is_dir():
            self.skipTest("read-only real smoke evidence mount not configured")
        from contextlib import redirect_stdout

        output = io.StringIO()
        with redirect_stdout(output):
            for arm, commit in (
                ("b", "0a51426fd281792ada7213fc19545c05304df666"),
                ("c", "13b52ec7c2cd386097ca12106225fc517aece6d4"),
                ("d", "f2f4439285f4a3f615b8dab006ba642789b19a3e"),
            ):
                result = checker.check(arm, evidence / arm)
                self.assertEqual(
                    json.loads((evidence / arm / "smoke_complete.json").read_text())[
                        "source_commit"
                    ],
                    commit,
                )
                expected = {
                    "loader": {
                        "b": "go2_depth_ppo",
                        "c": "go2_depth_dagger",
                        "d": "ctrudi",
                    }[arm],
                    "device": "cpu",
                    "repeatable": True,
                    "camera_sensitive": True,
                }
                self.assertEqual(result["policy_reload"], expected)
        self.assertEqual(
            output.getvalue().splitlines(), [f"DEPTH SMOKE {arm} PASS" for arm in "bcd"]
        )

    def test_real_guided_loader_rejects_corrupt_cnn_and_normalizer(self):
        evidence = (
            Path(os.environ.get("GO2_DEPTH_SMOKE_EVIDENCE_ROOT", "/missing")) / "d"
        )
        if not evidence.is_dir():
            self.skipTest("read-only real smoke evidence mount not configured")
        from scaldp.checkpoints.io import (
            load_checkpoint,
        )

        source = evidence / "run/model_final.pt"
        config = evidence / "run/resolved_config.yaml"
        for part in ("cnn", "normalizer"):
            with self.subTest(part=part), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "run").mkdir()
                payload = load_checkpoint(source, map_location="cpu")
                if part == "cnn":
                    payload["actor"]["forward_score.depth_encoder.cnn.0.weight"] = (
                        torch.zeros(1)
                    )
                else:
                    payload["actor_normalizer"].pop(
                        next(iter(payload["actor_normalizer"]))
                    )
                torch.save(payload, root / "run/model_final.pt")
                shutil.copyfile(config, root / "run/resolved_config.yaml")
                with self.assertRaises(ValueError):
                    checker._strict_policy_reload("d", root)

    def test_real_checkpoint_rejects_camera_insensitive_loader(self):
        evidence = (
            Path(os.environ.get("GO2_DEPTH_SMOKE_EVIDENCE_ROOT", "/missing")) / "d"
        )
        if not evidence.is_dir():
            self.skipTest("read-only real smoke evidence mount not configured")
        from types import SimpleNamespace

        with patch(
            "scaldp.training_eval.policy_adapters.load_policy",
            return_value=SimpleNamespace(act_groups=lambda groups: torch.zeros(1, 12)),
        ):
            with self.assertRaisesRegex(ValueError, "insensitive to camera"):
                checker._strict_policy_reload("d", evidence)


if __name__ == "__main__":
    unittest.main()
