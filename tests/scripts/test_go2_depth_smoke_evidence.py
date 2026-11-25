import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import torch

from scripts import go2_depth_smoke_evidence as evidence


class StageEvidenceTests(unittest.TestCase):
    def fixture(self, root, arm, job="123"):
        algo = {"b": "ppo", "c": "dagger", "d": "trudi-base"}[arm]
        path = (
            root
            / ({"b": "rsl_rl/go2_depth_velocity", "c": "", "d": ""}[arm])
            / f"go2.g1cmd.smoke.{algo}-mixed-uniformnoise-s0-job{job}-0"
        )
        path.mkdir(parents=True)
        (path / "depth_encoder_init.pt").write_bytes(b"initial encoder")
        envs, rollout, updates = evidence.BUDGETS[arm]
        total = envs * rollout * updates
        if arm != "c":
            marker = {
                "target_transitions": total,
                "actual_transitions": total,
                "actual_iterations": updates,
            }
            if arm == "d":
                marker.update(
                    schema_version="trudi-run-complete/v2",
                    task=evidence.TASK,
                    profile="canonical_reverse_base",
                    seed=0,
                    wandb_run_id="wid",
                )
            (path / "run_complete.json").write_text(json.dumps(marker))
            (path / "legs.jsonl").write_text(
                json.dumps(
                    {
                        "ended": "complete",
                        "end_transitions": total,
                        "end_iterations": updates,
                    }
                )
                + "\n"
            )
        if arm == "b":
            cfg = {
                "env": {"scene": {"num_envs": envs}},
                "agent": {
                    "num_steps_per_env": rollout,
                    "actor": {"class_name": "CNNModel"},
                },
            }
            (path / "ppo_run_identity.json").write_text(
                json.dumps(
                    {
                        "run_name": path.name,
                        "wandb_run_id": "wid",
                        "baseline_config": cfg,
                    }
                )
            )
            (path / "params").mkdir()
            (path / "params/agent.yaml").write_text("agent: {}\n")
            wandb = root / "writer"
        else:
            wandb = path / "wandb"
        if arm == "d":
            (path / "resolved_config.yaml").write_text(
                "task_id: Unitree-Go2-Rough-G1Cmd-Depth\nresolved_num_envs: 4096\nseed: 0\ntraining:\n  rollout_steps: 128\n  total_transitions: 4718592\n"
            )
        owner = wandb / "offline-run-date-wid"
        owner.mkdir(parents=True)
        (owner / "run-wid.wandb").write_bytes(b"payload")
        checkpoint = (
            path
            / {"b": "model_49.pt", "c": "model_final.pt", "d": "model_final.pt"}[arm]
        )
        checkpoint.write_bytes(b"original")
        return path, checkpoint, wandb

    def test_synthetic_b_c_d_stage_and_preserve_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in "bcd":
                smoke = root / arm
                smoke.mkdir()
                run, ckpt, writer = self.fixture(smoke, arm)
                total = (
                    evidence.BUDGETS[arm][0]
                    * evidence.BUDGETS[arm][1]
                    * evidence.BUDGETS[arm][2]
                )
                data = {
                    "b": {"iter": 49, "actor_state_dict": {"cnns.camera.0.weight": 1}},
                    "c": {
                        "clocks": {
                            "completed_cycles": 50,
                            "transitions": total,
                            "optimizer_steps": 50,
                        }
                    },
                    "d": {"global_transitions": total, "iteration": 9},
                }[arm]
                if arm == "c":
                    data["resolved_config"] = {}
                with patch.object(evidence, "load_checkpoint", return_value=data):
                    if arm == "c":
                        with patch(
                            "scaldp.trainers.depth_dagger.DepthDaggerRunner._validate_payload",
                            return_value=(
                                {
                                    "task_id": evidence.TASK,
                                    "resolved_num_envs": 4096,
                                    "training": {
                                        "rollout_steps": 24,
                                        "total_transitions": 4915200,
                                    },
                                },
                                {},
                            ),
                        ):
                            result = evidence.stage_evidence(
                                arm, run, root / f"stage-{arm}"
                            )
                    else:
                        result = evidence.stage_evidence(
                            arm,
                            run,
                            root / f"stage-{arm}",
                            wandb_root=writer if arm == "b" else None,
                        )
                self.assertEqual(result["checkpoint_sha256"], evidence._sha(ckpt))
                self.assertEqual(ckpt.read_bytes(), b"original")
                self.assertTrue(Path(result["checkpoint"]).is_file())
                self.assertEqual(
                    (root / f"stage-{arm}/run/depth_encoder_init.pt").read_bytes(),
                    b"initial encoder",
                )
                self.assertTrue(
                    (
                        root
                        / f"stage-{arm}/run/wandb/offline-run-date-wid/run-wid.wandb"
                    ).is_file()
                )

    def test_bad_budget_missing_params_payload_and_run_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, _, _ = self.fixture(root, "b")
            marker = json.loads((run / "run_complete.json").read_text())
            marker["target_transitions"] = 1
            (run / "run_complete.json").write_text(json.dumps(marker))
            with self.assertRaises(ValueError):
                evidence.stage_evidence("b", run, root / "out")
            (run / "run_complete.json").write_text(
                json.dumps(
                    {
                        "target_transitions": 4915200,
                        "actual_transitions": 4915200,
                        "actual_iterations": 50,
                    }
                )
            )
            (run / "params/agent.yaml").unlink()
            with self.assertRaises(ValueError):
                evidence.stage_evidence("b", run, root / "out")
            (run / "params/agent.yaml").write_text("agent: {}\n")
            with self.assertRaises(ValueError):
                evidence.stage_evidence("b", run, root / "out")
            with self.assertRaises(ValueError):
                evidence.stage_evidence("b", root / "missing", root / "out")
            (run / "model_49.pt").unlink()
            with self.assertRaises(ValueError):
                evidence.stage_evidence("b", run, root / "out")

    def test_stopped_leg_and_dagger_clock_mismatch_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, _, _ = self.fixture(root, "d")
            leg = json.loads((run / "legs.jsonl").read_text())
            leg["ended"] = "stopped"
            (run / "legs.jsonl").write_text(json.dumps(leg))
            with self.assertRaises(ValueError):
                evidence.stage_evidence("d", run, root / "out")
            root2 = Path(tmp) / "c"
            root2.mkdir()
            self.fixture(root2, "c")
            with (
                patch.object(
                    evidence,
                    "load_checkpoint",
                    return_value={
                        "clocks": {
                            "completed_cycles": 50,
                            "transitions": 1,
                            "optimizer_steps": 50,
                        }
                    },
                ),
                patch(
                    "scaldp.trainers.depth_dagger.DepthDaggerRunner._validate_payload",
                    return_value=(
                        {
                            "task_id": evidence.TASK,
                            "resolved_num_envs": 4096,
                            "training": {
                                "rollout_steps": 24,
                                "total_transitions": 4915200,
                            },
                        },
                        {},
                    ),
                ),
            ):
                with self.assertRaises(ValueError):
                    evidence.stage_evidence(
                        "c", root2 / next(root2.iterdir()), Path(tmp) / "out-c"
                    )

    def test_dagger_stage_rejects_wrong_resolved_budget(self):
        expected = {
            "task_id": evidence.TASK,
            "resolved_num_envs": 4096,
            "training": {"rollout_steps": 24, "total_transitions": 4915200},
        }
        for field, value in (
            ("resolved_num_envs", 2048),
            ("rollout_steps", 128),
            ("total_transitions", 4718592),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run, _, _ = self.fixture(root, "c")
                config = json.loads(json.dumps(expected))
                if field == "resolved_num_envs":
                    config[field] = value
                else:
                    config["training"][field] = value
                payload = {
                    "clocks": {
                        "completed_cycles": 50,
                        "transitions": 4915200,
                        "optimizer_steps": 50,
                    }
                }
                with (
                    patch.object(evidence, "load_checkpoint", return_value=payload),
                    patch(
                        "scaldp.trainers.depth_dagger.DepthDaggerRunner._validate_payload",
                        return_value=(config, {}),
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "config/clocks differ"):
                        evidence.stage_evidence("c", run, root / "out")

    def stairs_fixture(self, root):
        run = root / "go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job123-0"
        run.mkdir()
        pins = {
            "source_commit": "a" * 40,
            "mjlab_commit": "b" * 40,
            "input_sha256": "c" * 64,
        }

        def record(number, start, end):
            return {
                "schema_version": 1,
                "leg": number,
                "ended": "complete",
                "start_transitions": 4096 * 24 * start,
                "start_iterations": start,
                "target_transitions": 4096 * 24 * end,
                "target_iterations": end,
                "end_transitions": 4096 * 24 * end,
                "end_iterations": end,
                **pins,
            }

        first, final = record(1, 0, 25), record(2, 25, 50)
        total = 4096 * 24 * 50
        ident = {
            "run_name": run.name,
            "wandb_run_id": "online123",
            "producer_provenance": pins,
            "baseline_config": {
                "env": {"scene": {"num_envs": 4096}},
                "agent": {
                    "num_steps_per_env": 24,
                    "seed": 0,
                    "logger": "wandb",
                    "actor": {
                        "hidden_dims": [2048, 1024, 512, 256, 128],
                        "cnn_cfg": {
                            "output_channels": [16, 32, 64],
                            "kernel_size": [5, 3, 3],
                        },
                    },
                },
            },
            "target_history": [
                {
                    k: v
                    for k, v in first.items()
                    if k not in pins and k != "schema_version"
                },
                {
                    k: v
                    for k, v in final.items()
                    if k not in pins and k != "schema_version"
                },
            ],
        }
        (run / "ppo_run_identity.json").write_text(json.dumps(ident))
        (run / "run_complete.json").write_text(
            json.dumps(
                {
                    k: v
                    for k, v in final.items()
                    if k not in ("ended", "schema_version", *pins)
                }
            )
        )
        (run / "legs.jsonl").write_text(
            json.dumps(first) + "\n" + json.dumps(final) + "\n"
        )
        (run / "params").mkdir()
        (run / "params/agent.yaml").write_text("seed: 0\nnum_steps_per_env: 24\n")
        (run / "params/env.yaml").write_text("scene:\n  num_envs: 4096\n")
        (run / "model_49.pt").write_bytes(b"native checkpoint")
        return run

    def stairs_actor_state(self, **overrides):
        """Measured native schema-2 CNNModel actor layout: no key contains "actor"."""
        import torch

        shapes = {
            "obs_normalizer._mean": (1, 47),
            "distribution.std_param": (12,),
            "cnns.camera.0.weight": (16, 1, 5, 5),
            "cnns.camera.2.weight": (32, 16, 3, 3),
            "cnns.camera.4.weight": (64, 32, 3, 3),
            "mlp.0.weight": (2048, 111),
            "mlp.10.weight": (12, 128),
        }
        state = {key: torch.zeros(shape) for key, shape in shapes.items()}
        return {**state, **overrides}

    def stairs_payload(self, state, stamp=None, iter_index=49):
        return {
            "iter": iter_index,
            "actor_state_dict": state,
            "infos": {
                "depth_schema": {
                    "task_id": "Unitree-Go2-Stairs-G1Cmd-Depth",
                    "observation": {"schema": 2, "camera": [1]},
                }
                if stamp is None
                else stamp
            },
        }

    def test_stairs_schema2_stages_transport_without_acceptance_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.stairs_fixture(root)
            stamp = {
                "task_id": "Unitree-Go2-Stairs-G1Cmd-Depth",
                "observation": {"schema": 2, "camera": [1]},
            }
            with (
                patch.object(
                    evidence,
                    "load_checkpoint",
                    return_value=self.stairs_payload(self.stairs_actor_state(), stamp),
                ),
                patch(
                    "scaldp.training_eval.depth_adapters.native_depth_checkpoint_stamp",
                    return_value=stamp,
                ),
            ):
                result = evidence.stage_stairs_schema2(
                    run, root / "stage", wandb_run_id="online123"
                )
            self.assertEqual(
                (result["transport_rehearsal"], result["schema2_acceptance"]),
                ("local_staging_only", "not_established"),
            )
            self.assertEqual(result["kit_run_uid"], "job123-0")
            self.assertEqual(result["source_commit"], "a" * 40)
            self.assertEqual(result["mjlab_commit"], "b" * 40)
            self.assertEqual(result["input_sha256"], "c" * 64)
            self.assertEqual(result["wandb_run_id"], "online123")
            self.assertEqual(
                result["checkpoint_sha256"], evidence._sha(run / "model_49.pt")
            )
            self.assertEqual(
                evidence._sha(run / "model_49.pt"),
                evidence._sha(root / "stage/run/model_49.pt"),
            )
            self.assertTrue(all(p.startswith("run/") for p in result["artifacts"]))

    def test_stairs_rejects_fabricated_actor_key_and_wrong_cnn_shape(self):
        """The staged predicate must read the native CNN layout, not a legacy "actor." key."""
        fabricated = {"actor.layers.0.weight": torch.tensor(1.0)}
        wrong_shape = self.stairs_actor_state(
            **{"cnns.camera.0.weight": torch.zeros(16, 3, 5, 5)}
        )
        for change, state in (
            ("legacy-actor-key", fabricated),
            ("camera-shape", wrong_shape),
        ):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = self.stairs_fixture(root)
                stamp = {
                    "task_id": "Unitree-Go2-Stairs-G1Cmd-Depth",
                    "observation": {"schema": 2, "camera": [1]},
                }
                with (
                    patch.object(
                        evidence,
                        "load_checkpoint",
                        return_value=self.stairs_payload(state, stamp),
                    ),
                    patch(
                        "scaldp.training_eval.depth_adapters.native_depth_checkpoint_stamp",
                        return_value=stamp,
                    ),
                ):
                    with self.assertRaises(ValueError):
                        evidence.stage_stairs_schema2(
                            run, root / "stage", wandb_run_id="online123"
                        )
                self.assertFalse((root / "stage").exists())

    def test_stairs_rejects_clock_schema_and_escaping_link_before_publish(self):
        for change in ("clock", "schema", "link", "broken", "identity-link"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = self.stairs_fixture(root)
                stamp = {
                    "task_id": "Unitree-Go2-Stairs-G1Cmd-Depth",
                    "observation": {"schema": 2, "camera": [1]},
                }
                if change == "clock":
                    (run / "run_complete.json").write_text(
                        json.dumps({"target_transitions": 1})
                    )
                if change == "link":
                    (run / "outside").symlink_to("/etc/passwd")
                if change == "broken":
                    (run / "outside").symlink_to("missing")
                if change == "identity-link":
                    (run / "ppo_run_identity.json").unlink()
                    (run / "ppo_run_identity.json").symlink_to(root / "identity.json")
                    (root / "identity.json").write_text("{}")
                if change in ("link", "broken", "identity-link"):
                    with (
                        patch.object(
                            evidence,
                            "_json",
                            side_effect=AssertionError("linked input was read"),
                        ),
                        self.assertRaises(ValueError),
                    ):
                        evidence.stage_stairs_schema2(
                            run, root / "stage", wandb_run_id="online123"
                        )
                    self.assertFalse((root / "stage").exists())
                    continue
                with (
                    patch.object(
                        evidence,
                        "load_checkpoint",
                        return_value=self.stairs_payload(
                            self.stairs_actor_state(),
                            {} if change == "schema" else stamp,
                        ),
                    ),
                    patch(
                        "scaldp.training_eval.depth_adapters.native_depth_checkpoint_stamp",
                        return_value=stamp,
                    ),
                ):
                    with self.assertRaises(ValueError):
                        evidence.stage_stairs_schema2(
                            run, root / "stage", wandb_run_id="online123"
                        )
                self.assertFalse((root / "stage").exists())

    def test_stairs_rejects_missing_source_pin_and_wrong_online_owner(self):
        for bad in (
            "source",
            "wandb",
            "missing_identity",
            "malformed_identity",
            "earlier_leg",
            "final_leg",
            "earlier_clock",
        ):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = self.stairs_fixture(root)
                if bad in ("source", "earlier_leg", "final_leg", "earlier_clock"):
                    legs = [
                        json.loads(line)
                        for line in (run / "legs.jsonl").read_text().splitlines()
                    ]
                    if bad == "source":
                        legs[-1].pop("source_commit")
                    elif bad == "earlier_clock":
                        legs[0]["end_iterations"] = 24
                    else:
                        legs[0 if bad == "earlier_leg" else 1]["input_sha256"] = (
                            "d" * 64
                        )
                    (run / "legs.jsonl").write_text(
                        "".join(json.dumps(row) + "\n" for row in legs)
                    )
                if bad in ("missing_identity", "malformed_identity"):
                    ident = json.loads((run / "ppo_run_identity.json").read_text())
                    if bad == "missing_identity":
                        ident["producer_provenance"].pop("mjlab_commit")
                    else:
                        ident["producer_provenance"]["input_sha256"] = "C" * 64
                    (run / "ppo_run_identity.json").write_text(json.dumps(ident))
                with (
                    patch.object(
                        evidence,
                        "load_checkpoint",
                        return_value=self.stairs_payload(
                            self.stairs_actor_state(),
                            {"observation": {"schema": 2, "camera": [1]}},
                        ),
                    ),
                    patch(
                        "scaldp.training_eval.depth_adapters.native_depth_checkpoint_stamp",
                        return_value={"observation": {"schema": 2, "camera": [1]}},
                    ),
                ):
                    with self.assertRaises(ValueError):
                        evidence.stage_stairs_schema2(
                            run,
                            root / "stage",
                            wandb_run_id="wrong" if bad == "wandb" else "online123",
                        )
                self.assertFalse((root / "stage").exists())

    def test_stairs_rejects_missing_or_malformed_identity_pins(self):
        for key in ("source_commit", "mjlab_commit", "input_sha256"):
            for malformed in (False, True):
                with (
                    self.subTest(key=key, malformed=malformed),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    run = self.stairs_fixture(root)
                    ident = json.loads((run / "ppo_run_identity.json").read_text())
                    if malformed:
                        ident["producer_provenance"][key] = "Z" * len(
                            ident["producer_provenance"][key]
                        )
                    else:
                        ident["producer_provenance"].pop(key)
                    (run / "ppo_run_identity.json").write_text(json.dumps(ident))
                    with self.assertRaises(ValueError):
                        evidence.stage_stairs_schema2(
                            run, root / "stage", wandb_run_id="online123"
                        )
                    self.assertFalse((root / "stage").exists())


class ReceiptEvidenceTests(unittest.TestCase):
    def fixture(self, root, arm):
        algo = {"b": "ppo", "c": "dagger", "d": "trudi-base"}[arm]
        name = f"go2.g1cmd.smoke.{algo}-mixed-uniformnoise-s0-job123-0"
        run = root / "run"
        run.mkdir()
        envs, rollout, updates = evidence.BUDGETS[arm]
        total = envs * rollout * updates
        ck = (
            run
            / ({"b": "model_49.pt", "c": "model_final.pt", "d": "model_final.pt"}[arm])
        )
        ck.write_bytes(b"checkpoint")
        digest = evidence._sha(ck)
        (run / "depth_encoder_init.pt").write_bytes(b"initial encoder")
        (root / "gpu-memory.csv").write_text("12000\n")
        (run / "logging.json").write_text("{}")
        (run / "metrics.jsonl").write_text("{}\n")
        if arm in "bd":
            for file in ("run_complete.json", "legs.jsonl"):
                (run / file).write_text("{}\n")
        if arm == "b":
            (run / "ppo_run_identity.json").write_text("{}")
            (run / "params").mkdir()
            (run / "params/agent.yaml").write_text("agent: {}\n")
            (run / "params/env.yaml").write_text("env: {}\n")
        if arm == "d":
            (run / "provenance.json").write_text("{}")
            (run / "resolved_config.yaml").write_text("{}\n")
        owner = run / "wandb/offline-run-date-wid"
        owner.mkdir(parents=True)
        (owner / "run-wid.wandb").write_bytes(b"wandb")
        media = (
            root / "final-smoke.mp4"
            if arm != "c"
            else run / "videos/final-smoke_4915200.mp4"
        )
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"clip")
        if arm == "c":
            capture = {
                "variant": "final-smoke",
                "task_id": evidence.TASK,
                "iteration": 50,
                "transitions": 4915200,
                "seed": 0,
                "difficulty": 0.8,
                "fps": 30,
                "seconds": 10,
            }
            (run / "metrics.jsonl").write_text(
                json.dumps(
                    {
                        "media/clip": {"path": str(media)},
                        "iteration": 50,
                        "transitions": total,
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "media/clip_attempts": 1,
                        "media/clip_written": 1,
                        "media/clip_failed": 0,
                        "iteration": 50,
                        "transitions": total,
                    }
                )
                + "\n"
            )
        else:
            iteration = updates - (arm == "b")
            capture = {
                "schema_version": "go2-depth-smoke-preview/v1",
                "arm": arm,
                "task_id": evidence.TASK,
                "iteration": iteration,
                "transitions": total,
                "seed": 0,
                "difficulty": 0.8,
                "fps": 30,
                "seconds": 10,
                "checkpoint_sha256": digest,
                "sampler": "deterministic_mean" if arm == "b" else "ode",
                "perturbed": False,
                "source_snapshot": None,
                "wandb_mode": "offline",
                "wandb_publication": "not_requested_standalone_preview",
                "depth_schema": {"camera": [1, 58, 87]},
                "frames": 300,
                "width": 960,
                "height": 540,
                "encoder_fps": 30,
            }
        media.with_suffix(".capture.json").write_text(json.dumps(capture))
        stage = {
            "arm": arm,
            "run_id": "wid",
            "checkpoint_sha256": digest,
            "original_run_dir": f"/original/{name}",
            "original_checkpoint": f"/original/{name}/{ck.name}",
        }
        group = f"go2-depth-{algo}-mixed-uniformnoise"
        tags = f"algo:{algo},seed:0,task:{evidence.TASK}"
        launch = f"code_commit={'a' * 40} code_and_diff_tree_sha256={'b' * 64}\nidentity={name} group={group} job_type={algo} tags={tags}\ncontainer_wandb_mode=offline\nstage_result={json.dumps(stage)}\n"
        (root / "launch.txt").write_text(launch)
        (root / "input-hashes.sha256").write_text("input\n")
        (root / "diagnostic.json").write_text(
            json.dumps({"task_id": evidence.TASK, "checkpoint_sha256": digest})
        )
        (root / "diagnostic.provenance.json").write_text("{}\n")
        return stage

    def test_all_arm_receipts_hash_measured_outputs(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "scripts.render_go2_depth_smoke_preview._decode",
                return_value={"frames": 300},
            ),
        ):
            for arm in "bcd":
                root = Path(tmp) / arm
                root.mkdir()
                self.fixture(root, arm)
                receipt = evidence.write_receipt(arm, root)
                self.assertEqual(
                    receipt["schema_version"], "go2-depth-smoke-complete/v1"
                )
                self.assertEqual(
                    receipt["transitions"],
                    evidence.BUDGETS[arm][0]
                    * evidence.BUDGETS[arm][1]
                    * evidence.BUDGETS[arm][2],
                )
                self.assertEqual(receipt["wandb_run_id"], "wid")
                self.assertEqual(
                    receipt["artifacts"]["checkpoint"],
                    evidence._sha(
                        root
                        / "run"
                        / (
                            {
                                "b": "model_49.pt",
                                "c": "model_final.pt",
                                "d": "model_final.pt",
                            }[arm]
                        )
                    ),
                )
                self.assertEqual(
                    receipt["artifacts"]["depth_encoder_init"],
                    evidence._sha(root / "run/depth_encoder_init.pt"),
                )
                self.assertEqual(
                    receipt["artifacts"]["gpu_memory"],
                    evidence._sha(root / "gpu-memory.csv"),
                )
                self.assertEqual(
                    json.loads((root / "smoke_complete.json").read_text()), receipt
                )

    def test_failed_exit_or_changed_checkpoint_never_writes_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, "b")
            with self.assertRaises(ValueError):
                evidence.write_receipt("b", root, train_exit=1)
            (root / "run/model_49.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                evidence.write_receipt("b", root)
            self.assertFalse((root / "smoke_complete.json").exists())
            (root / "run/model_49.pt").write_bytes(b"checkpoint")
            (root / "gpu-memory.csv").unlink()
            with self.assertRaises(ValueError):
                evidence.write_receipt("b", root)


if __name__ == "__main__":
    unittest.main()
