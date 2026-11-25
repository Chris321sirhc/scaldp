import ast
import importlib.metadata
import json
import os
import re
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).parents[1] / "scripts" / "train.py"
HELPER_NAMES = {
    "latest_numbered_checkpoint",
    "_progress",
    "_target_progress",
    "_compare_progress",
    "_verify_config",
    "_scrub_object_addresses",
    "_restore_first_leg_selectors",
    "_resumed_run_keeps_stored_config",
    "_validate_budget",
    "_validate_wandb_resume",
    "_immutable_runner_class",
    "_depth_checkpoint_stamp",
    "_validate_depth_resume_checkpoint",
    "_capture_wandb_id",
    "_write_run_identity",
    "_write_jsonl",
    "_recover_pending_leg",
    "_install_wandb_capture",
    "_sync_wandb_legs",
    "_read_legs",
    "_leg_metadata",
    "_stairs_producer_provenance",
    "_pending_leg_record",
    "_terminal_leg_record",
    "_capture_online_run",
}


def helpers():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    nodes = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in HELPER_NAMES)
        or (isinstance(node, ast.ClassDef) and node.name == "_StopRequested")
    ]
    namespace = {
        "Path": Path,
        "re": re,
        "os": os,
        "json": json,
        "contextmanager": contextmanager,
        "nullcontext": nullcontext,
        "_NUMBERED_CHECKPOINT": re.compile(r"^model_(\d+)\.pt$"),
        "_RUN_IDENTITY": "ppo_run_identity.json",
        "_PENDING_LEG": "leg_pending.json",
        "_LEGS": "legs.jsonl",
        "_COMPLETE": "run_complete.json",
        "_ONLINE": "online.json", "_ONLINE_CONFIG_FIELDS": ("experiment_name", "run_name", "seed", "max_iterations"),
        "_LEG_SCHEMA_VERSION": 1,
        "_DEPTH_TASK_IDS": {"Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"},
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec"), namespace)
    return namespace


class RunIdentityTests(unittest.TestCase):
    def test_depth_checkpoint_stamp_and_resume_gate_check_live_schema_and_critic(self):
        import torch
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
        from dataclasses import asdict
        import src.tasks  # noqa: F401
        task = "Unitree-Go2-Rough-G1Cmd-Depth"; h = helpers()
        stamp = h["_depth_checkpoint_stamp"](task, load_env_cfg(task), asdict(load_rl_cfg(task)))
        self.assertEqual((stamp["observation"]["schema_version"], stamp["observation"]["critic"],
                          stamp["observation"]["forward_scan_rays"]), (2, [1222], 961))
        self.assertEqual(stamp["observation"]["perception"]["camera_noise"]["std"], 0.0115470054)
        self.assertEqual((stamp["observation"]["actor"], stamp["observation"]["camera"],
                          stamp["observation"]["critic"]), ([47], [1, 58, 87], [1222]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_0.pt"
            torch.save({"infos": {"depth_schema": stamp},
                        "critic_state_dict": {"mlp.0.weight": torch.zeros(512, 1222)}}, path)
            h["_validate_depth_resume_checkpoint"](path, stamp)
            for payload, message in (
                ({"infos": {"depth_schema": {**stamp, "task_id": "wrong"}},
                  "critic_state_dict": {"mlp.0.weight": torch.zeros(512, 1222)}}, "stamp differs"),
                ({"infos": {"depth_schema": stamp},
                  "critic_state_dict": {"mlp.0.weight": torch.zeros(512, 261)}}, "critic does not have"),
            ):
                torch.save(payload, path)
                with self.assertRaisesRegex(RuntimeError, message):
                    h["_validate_depth_resume_checkpoint"](path, stamp)

    def test_depth_runner_save_injects_native_stamp(self):
        class BaseRunner:
            def __init__(self):
                self.current_learning_iteration = 0; self.logger = types.SimpleNamespace(save_model=lambda *_: None)
            def save(self, path, infos=None):
                self.infos = infos; Path(path).write_text("checkpoint")
        h = helpers(); stamp = {"task_id": "depth"}; Runner = h["_immutable_runner_class"](BaseRunner, stamp)
        with tempfile.TemporaryDirectory() as directory:
            runner = Runner(); runner.save(str(Path(directory) / "model_0.pt"))
            self.assertEqual(runner.infos, {"depth_schema": stamp})

    def test_numeric_checkpoint_sort_and_filename_iteration(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for filename in ("model_9.pt", "model_100.pt", "model_100.pt.bak", "model_final.pt"):
                (run_dir / filename).touch()
            checkpoint = helpers()["latest_numbered_checkpoint"](run_dir)
            self.assertEqual(checkpoint.name, "model_100.pt")
            self.assertEqual(helpers()["_progress"](run_dir / "model_12.pt", 64, 24), (19_968, 13))

    def test_resume_progress_starts_after_saved_iteration(self):
        h = helpers()
        self.assertEqual(h["_progress"](Path("model_7.pt"), 64, 24), (12_288, 8))
        self.assertEqual(h["_target_progress"](10, 64, 24), (15_360, 10))

    def test_checkpoint_never_overwritten_and_same_iteration_duplicate_is_ignored(self):
        class BaseRunner:
            def __init__(self):
                self.current_learning_iteration = 4
                self.saves = 0
                self.uploads = []
                self.logger = types.SimpleNamespace(save_model=lambda path, iteration: self.uploads.append((path, iteration)))

            def save(self, path, infos=None):
                self.saves += 1
                Path(path).write_text(f"save-{self.saves}")
                # Mirrors task-specific runner hooks that derive the ONNX path
                # from path.split("model")[0].
                (Path(path.split("model")[0]) / "policy.onnx").write_text("exported")
                self.logger.save_model(path, self.current_learning_iteration)

        Runner = helpers()["_immutable_runner_class"](BaseRunner)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "model_4.pt"
            runner = Runner()
            runner.save(str(destination))
            original = destination.read_text()
            runner.save(str(destination))  # periodic + final save, no update between
            self.assertEqual(destination.read_text(), original)
            self.assertEqual(runner.saves, 1)
            self.assertEqual(runner.uploads, [(str(destination), 4)])
            self.assertEqual((Path(directory) / "policy.onnx").read_text(), "exported")
            runner.current_learning_iteration = 5
            with self.assertRaises(FileExistsError):
                runner.save(str(destination))
            self.assertEqual(destination.read_text(), original)
            self.assertFalse(list(Path(directory).glob("*.tmp")))

    def test_wandb_id_is_persisted_at_writer_initialization_hook(self):
        h = helpers()
        wandb = types.SimpleNamespace(run=types.SimpleNamespace(id="run-123"))
        with tempfile.TemporaryDirectory() as directory:
            identity_path = Path(directory) / "ppo_run_identity.json"
            identity = {"run_name": "named-run"}
            with patch.dict(sys.modules, {"wandb": wandb}):
                h["_capture_wandb_id"](identity_path, identity, enabled=True)
            self.assertEqual(json.loads(identity_path.read_text())["wandb_run_id"], "run-123")

    def test_wandb_legs_config_is_ordered_jsonl_content(self):
        h = helpers()
        expected = [
            {"schema_version": 1, "leg": 1, "end_iterations": 2},
            {"schema_version": 1, "leg": 2, "end_iterations": 5},
        ]
        wandb = types.SimpleNamespace(
            run=object(), config=types.SimpleNamespace(update=lambda value, **kwargs: captured.update(value))
        )
        captured = {}
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "legs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in expected))
            with patch.dict(sys.modules, {"wandb": wandb}):
                h["_sync_wandb_legs"](run_dir)
        self.assertEqual(captured["legs"], expected)

    def test_pending_and_terminal_leg_records_include_schema_version(self):
        h = helpers()
        current = {
            "leg": 1, "start_transitions": 0, "start_iterations": 0,
            "target_transitions": 15360, "target_iterations": 10,
        }
        metadata = {"job_id": None, "array_task_id": None, "site": "kit",
                    "source_commit": "abc", "mjlab_commit": "a" * 40,
                    "input_sha256": "b" * 64, "slurm_log_path": None}
        pending = h["_pending_leg_record"](current, 64, 24, metadata)
        self.assertEqual(pending["schema_version"], 1)
        for outcome in ("stopped", "complete"):
            terminal = h["_terminal_leg_record"](current, outcome, 0, 0, metadata)
            self.assertEqual(terminal["schema_version"], 1)
            self.assertEqual(terminal["ended"], outcome)
            self.assertEqual((terminal["mjlab_commit"], terminal["input_sha256"]),
                             (pending["mjlab_commit"], pending["input_sha256"]))
        self.assertEqual(terminal["slurm_log_path"], None)

    def test_leg_metadata_fields_exist_even_without_slurm_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            metadata = helpers()["_leg_metadata"]()
        self.assertEqual(set(metadata), {
            "job_id", "array_task_id", "site", "source_commit", "mjlab_commit",
            "input_sha256", "slurm_log_path"
        })
        self.assertTrue(all(value is None for value in metadata.values()))
        with patch.dict(os.environ, {"SCALDP_WORKING_COMMIT": "working", "SCALDP_COMMIT": "parent",
                                     "SCALDP_MJLAB_COMMIT": "a" * 40, "SCALDP_INPUT_SHA256": "b" * 64}, clear=True):
            metadata = helpers()["_leg_metadata"]()
        self.assertEqual((metadata["source_commit"], metadata["mjlab_commit"], metadata["input_sha256"]),
                         ("working", "a" * 40, "b" * 64))

    def test_stairs_provenance_guard_precedes_recovery_and_persists_immutable_pins(self):
        h = helpers(); task = "Unitree-Go2-Stairs-G1Cmd-Depth"
        env = {"SCALDP_WORKING_COMMIT": "a" * 40, "SCALDP_COMMIT": "a" * 40,
               "SCALDP_MJLAB_COMMIT": "b" * 40, "SCALDP_INPUT_SHA256": "c" * 64}
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        launcher = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_launch_training_locked")
        h["TrainConfig"] = object
        exec(compile(ast.Module(body=[launcher], type_ignores=[]), str(SCRIPT), "exec"), h)
        h["_resolved_config"] = lambda _args: {"fixed": True}
        h["select_gpus"] = lambda _ids: (None, 0)
        h["run_train"] = lambda *_args: None

        def args(iterations):
            return types.SimpleNamespace(
                env=types.SimpleNamespace(scene=types.SimpleNamespace(num_envs=2)),
                agent=types.SimpleNamespace(num_steps_per_env=1, max_iterations=iterations, logger=""),
                gpu_ids=None,
            )

        def identity(block):
            value = {"run_name": "stairs", "baseline_config": {"fixed": True}, "target_history": [
                {"leg": 1, "target_transitions": 2, "target_iterations": 1,
                 "start_transitions": 0, "start_iterations": 0}],
            }
            if block is not None:
                value["producer_provenance"] = block
            return value

        pins = {"source_commit": "a" * 40, "mjlab_commit": "b" * 40, "input_sha256": "c" * 64}
        invalid = [("missing old block", identity(None), env)]
        for key in pins:
            bad = dict(pins); bad.pop(key)
            invalid.append((f"missing {key}", identity(bad), env))
            bad = dict(pins); bad[key] = "A" * (64 if key == "input_sha256" else 40)
            invalid.append((f"malformed {key}", identity(bad), env))
            bad = dict(pins); bad[key] = "d" * len(bad[key])
            invalid.append((f"drifted {key}", identity(bad), env))
            env_key = {"source_commit": "SCALDP_WORKING_COMMIT", "mjlab_commit": "SCALDP_MJLAB_COMMIT",
                       "input_sha256": "SCALDP_INPUT_SHA256"}[key]
            bad_env = dict(env); del bad_env[env_key]
            if key == "source_commit":
                del bad_env["SCALDP_COMMIT"]
            invalid.append((f"missing live {key}", identity(pins), bad_env))
            bad_env = dict(env); bad_env[env_key] = "A" * len(env[env_key])
            if key == "source_commit":
                bad_env["SCALDP_COMMIT"] = bad_env[env_key]
            invalid.append((f"malformed live {key}", identity(pins), bad_env))
        mismatch = dict(env); mismatch["SCALDP_COMMIT"] = "d" * 40
        invalid.append(("alias mismatch", identity(pins), mismatch))
        for label, saved, current in invalid:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                run_dir = Path(directory); (run_dir / "model_0.pt").write_bytes(b"checkpoint")
                (run_dir / "ppo_run_identity.json").write_text(json.dumps(saved))
                (run_dir / "leg_pending.json").write_text(json.dumps({"leg": 1, **pins}))
                (run_dir / "legs.jsonl").write_text('{"leg":1,"ended":"stopped"}\n')
                before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
                with patch.dict(os.environ, current, clear=True), self.assertRaises(RuntimeError):
                    h["_launch_training_locked"](task, args(3), run_dir, "stairs")
                self.assertEqual({p.name: p.read_bytes() for p in run_dir.iterdir()}, before)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            run_dir = Path(directory)
            h["_launch_training_locked"](task, args(2), run_dir, "stairs")
            fresh = json.loads((run_dir / "ppo_run_identity.json").read_text())
            self.assertEqual(fresh["producer_provenance"], pins)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            run_dir = Path(directory); saved = identity(pins)
            (run_dir / "model_0.pt").write_bytes(b"checkpoint")
            (run_dir / "ppo_run_identity.json").write_text(json.dumps(saved))
            h["_launch_training_locked"](task, args(3), run_dir, "stairs")
            extended = json.loads((run_dir / "ppo_run_identity.json").read_text())
            self.assertEqual(extended["producer_provenance"], pins)
            self.assertEqual(len(extended["target_history"]), 2)
        self.assertIsNone(h["_stairs_producer_provenance"]("Unitree-Go2-Rough-G1Cmd-Depth", None))

    def test_config_drift_and_budget_decrease_are_refused(self):
        h = helpers()
        with self.assertRaisesRegex(RuntimeError, "config differs"):
            h["_verify_config"]({"seed": 1}, {"seed": 2})
        with self.assertRaisesRegex(RuntimeError, "cannot decrease"):
            h["_validate_budget"](1000, 500, 999)
        self.assertEqual(h["_validate_budget"](1000, 500, 1500), "extend")
        self.assertEqual(h["_validate_budget"](1000, 1000, 1000), "reached")
        h["_validate_wandb_resume"]({"wandb_init_started": False}, True, False)
        with self.assertRaisesRegex(RuntimeError, "saved id"):
            h["_validate_wandb_resume"]({"wandb_init_started": True}, True, False)
        with self.assertRaisesRegex(RuntimeError, "saved id"):
            h["_validate_wandb_resume"]({}, True, True)

    def test_drift_check_ignores_process_local_object_addresses(self):
        h = helpers()
        # Two processes stringify the same callable with different addresses.
        baseline = {"seed": 0, "nested": {"func": "<function terrain_levels_vel at 0x14e03175f9c0>"}}
        requested = {"seed": 0, "nested": {"func": "<function terrain_levels_vel at 0x7f2ac1d4e910>"}}
        h["_verify_config"](baseline, requested)
        self.assertEqual(
            h["_scrub_object_addresses"](requested),
            {"seed": 0, "nested": {"func": "<function terrain_levels_vel>"}},
        )
        with self.assertRaisesRegex(RuntimeError, "config differs"):
            h["_verify_config"](baseline, {"seed": 1, "nested": requested["nested"]})
        with self.assertRaisesRegex(RuntimeError, "config differs"):
            h["_verify_config"](baseline, {"seed": 0, "nested": {"func": "<function other at 0x7f2ac1d4e910>"}})

    def test_logged_train_cfg_keeps_first_leg_resume_selectors(self):
        h = helpers()
        resumed = {"resume": True, "load_run": "smoke.ppo.run-1-0",
                   "load_checkpoint": "model_142.pt", "seed": 0, "logger": "wandb"}
        h["_restore_first_leg_selectors"](resumed)
        self.assertEqual(resumed, {"resume": False, "load_run": ".*",
                                   "load_checkpoint": "model_.*.pt", "seed": 0, "logger": "wandb"})
        fresh = {"resume": False, "load_run": ".*", "load_checkpoint": "model_.*.pt"}
        h["_restore_first_leg_selectors"](fresh)
        self.assertEqual(fresh, {"resume": False, "load_run": ".*", "load_checkpoint": "model_.*.pt"})

    def test_resumed_run_keeps_stored_config_scope(self):
        h = helpers()
        calls = []

        class FakeWriter:
            def store_config(self, env_cfg, train_cfg):
                calls.append((env_cfg, train_cfg))

        wandb_utils = importlib.import_module("rsl_rl.utils.wandb_utils")
        with patch.object(wandb_utils, "WandbSummaryWriter", FakeWriter):
            with h["_resumed_run_keeps_stored_config"]():
                FakeWriter().store_config({"a": 1}, {"b": 2})
            self.assertEqual(calls, [])
            FakeWriter().store_config({"a": 1}, {"b": 2})
        self.assertEqual(calls, [({"a": 1}, {"b": 2})])

    def test_pending_without_checkpoint_recovers_zero_progress_once(self):
        h = helpers()
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            target = {"leg": 1, "start_transitions": 0, "start_iterations": 0,
                      "target_transitions": 15360, "target_iterations": 10,
                      "num_envs": 64, "steps_per_env": 24,
                      "job_id": "90", "array_task_id": "2", "site": "KIT",
                      "source_commit": "abc", "mjlab_commit": "a" * 40,
                      "input_sha256": "b" * 64, "slurm_log_path": "/logs/job.out"}
            (run_dir / "model_9.pt").touch()
            (run_dir / "leg_pending.json").write_text(json.dumps(target))
            (run_dir / "ppo_run_identity.json").write_text(json.dumps({"target_history": [target]}))
            with patch.dict(os.environ, {"SCALDP_MJLAB_COMMIT": "c" * 40,
                                         "SCALDP_INPUT_SHA256": "d" * 64}, clear=True):
                h["_recover_pending_leg"](run_dir)
            self.assertFalse((run_dir / "leg_pending.json").exists())
            row = json.loads((run_dir / "legs.jsonl").read_text().strip())
            self.assertEqual((row["ended"], row["end_transitions"], row["end_iterations"]), ("failed", None, None))
            self.assertEqual(row["schema_version"], 1)
            for key in ("job_id", "array_task_id", "site", "source_commit", "mjlab_commit",
                        "input_sha256", "slurm_log_path"):
                self.assertEqual(row[key], target[key])
            h["_recover_pending_leg"](run_dir)
            self.assertEqual(len((run_dir / "legs.jsonl").read_text().splitlines()), 1)


class OnlineEvidenceTests(unittest.TestCase):
    @staticmethod
    def fake_wandb(mode="online", run_id="adopted-run", **overrides):
        run = types.SimpleNamespace(
            settings=types.SimpleNamespace(mode=mode), id=run_id,
            name="go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job1",
            url=f"https://wandb.ai/entity/mjlab/runs/{run_id}",
            entity="entity", project="mjlab", group="ppo-go2-depth-stairs-uniformnoise", tags=["algo:ppo", "terrain:stairs"],
            config={"train_cfg": {"experiment_name": "depth", "run_name": "named", "seed": 0, "max_iterations": 25, "wandb_api_key": "sentinel-secret"}},
        )
        run.__dict__.update(overrides)
        return types.SimpleNamespace(run=run)

    def test_online_capture_same_id_writes_allowlisted_schema_and_updates_snapshot(self):
        h = helpers()
        identity = {"run_name": "named", "wandb_run_id": "adopted-run"}
        schema = ({"online_mode", "wandb_run_id", "run_name", "url", "entity", "project",
                   "group", "tags", "train_config"}, {"experiment_name", "run_name", "seed", "max_iterations"})
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            with patch.dict(sys.modules, {"wandb": self.fake_wandb()}):
                record = h["_capture_online_run"](run_dir, identity)
            self.assertEqual((record["online_mode"], record["wandb_run_id"],
                              set(record), set(record["train_config"])),
                             ("online", "adopted-run") + schema)
            self.assertEqual((record["train_config"]["seed"], record["tags"],
                              json.loads((run_dir / "online.json").read_text())),
                             (0, ["algo:ppo", "terrain:stairs"], record))
            self.assertNotIn("sentinel-secret", (run_dir / "online.json").read_text())
            with patch.dict(sys.modules, {"wandb": self.fake_wandb(
                    tags=["algo:ppo", "resume"], config={"train_cfg": {"seed": 3}})}):
                record = h["_capture_online_run"](run_dir, identity)
            none_config = {"experiment_name": None, "run_name": None, "seed": 3, "max_iterations": None}
            self.assertEqual((record["train_config"], json.loads(
                (run_dir / "online.json").read_text())["tags"]), (none_config, ["algo:ppo", "resume"]))

    def test_online_refusals_fail_closed_and_preserve_prior_evidence(self):
        h = helpers()
        identity = {"run_name": "named", "wandb_run_id": "adopted-run"}
        prior = {"online_mode": "online", "wandb_run_id": "adopted-run"}
        for label, fake, current in (
            ("mismatched id", self.fake_wandb(run_id="other-run"), identity),
            ("unadopted identity", self.fake_wandb(), {"run_name": "named"}),
            ("missing url", self.fake_wandb(url=None), identity),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                online_json = Path(directory) / "online.json"
                online_json.write_text(json.dumps(prior))
                with patch.dict(sys.modules, {"wandb": fake}), self.assertRaises(RuntimeError):
                    h["_capture_online_run"](Path(directory), current)
                self.assertEqual((online_json.read_text(), [p.name for p in Path(directory).glob("online*")]),
                                 (json.dumps(prior), ["online.json"]))

    def test_offline_disabled_absent_and_importless_runs_write_no_evidence(self):
        h = helpers()
        identity = {"run_name": "named", "wandb_run_id": "adopted-run"}
        with tempfile.TemporaryDirectory() as directory:
            for label, fake in (("offline", self.fake_wandb(mode="offline")), ("disabled", self.fake_wandb(mode="disabled")),
                                ("absent", types.SimpleNamespace(run=None)), ("importless", None)):
                with patch.dict(sys.modules, {"wandb": fake}):
                    self.assertIsNone(h["_capture_online_run"](Path(directory), identity))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_capture_refusal_after_terminal_write_keeps_first_leg_semantics(self):
        run_train = next(n for n in ast.parse(SCRIPT.read_text(encoding="utf-8")).body
                         if isinstance(n, ast.FunctionDef) and n.name == "run_train")
        finalize_src = next(n for n in ast.walk(run_train)
                            if isinstance(n, ast.FunctionDef) and n.name == "finalize_leg")
        finalize_src.body = [ast.Global(names=["leg_finalized"]) if isinstance(n, ast.Nonlocal) else n
                             for n in finalize_src.body]
        h = helpers()
        refused = Mock(side_effect=RuntimeError("capture refused"))
        h["_capture_online_run"] = refused
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            identity_path = run_dir / "ppo_run_identity.json"
            identity_path.write_text(json.dumps({
                "run_name": "named", "wandb_run_id": "adopted-run",
                "target_history": [{"leg": 1, "start_transitions": 0, "start_iterations": 0,
                                    "target_transitions": 10, "target_iterations": 5}]}))
            namespace = dict(h, rank=0, identity_path=identity_path, log_dir=run_dir, leg_finalized=False, cfg=types.SimpleNamespace(
                env=types.SimpleNamespace(scene=types.SimpleNamespace(num_envs=2)), agent=types.SimpleNamespace(num_steps_per_env=1)))
            exec(compile(ast.fix_missing_locations(ast.Module(body=[finalize_src], type_ignores=[])), str(SCRIPT), "exec"), namespace)
            with self.assertRaisesRegex(RuntimeError, "capture refused"):
                namespace["finalize_leg"]("complete")
            namespace["finalize_leg"]("failed")  # the finally-path retry must latch out silently
            self.assertEqual(json.loads((run_dir / "legs.jsonl").read_text())["ended"], "complete")
            self.assertEqual((json.loads(identity_path.read_text())["target_history"][-1]["ended"],
                              refused.call_count), ("complete", 1))
            self.assertFalse(list(run_dir.glob("online*")) + list(run_dir.glob("leg_pending*")))


installed_rsl_version = importlib.metadata.version("rsl-rl-lib")
if installed_rsl_version != "5.0.1":
    raise RuntimeError(f"expected rsl_rl 5.0.1, got {installed_rsl_version}")
from rsl_rl.runners.on_policy_runner import OnPolicyRunner


class InstalledRslRlTermTest(unittest.TestCase):
    def test_writer_init_id_capture_and_sigterm_failures_do_not_publish(self):
        import torch

        h = helpers()
        StopRequested = h["_StopRequested"]
        for failure_point in ("before_update", "during_update", "save_staging", "final_1527"):
            with self.subTest(failure_point=failure_point), tempfile.TemporaryDirectory() as directory:
                run_dir = Path(directory)
                identity_path = run_dir / "ppo_run_identity.json"
                identity_path.write_text(json.dumps({"run_name": "test", "target_history": []}))
                wandb = types.SimpleNamespace(
                    run=types.SimpleNamespace(id="instrumented-run"),
                    config=types.SimpleNamespace(update=lambda *args, **kwargs: None),
                )

                def initialize_wandb():
                    wandb.config.update({}, allow_val_change=True)

                class Env:
                    device = "cpu"

                    def get_observations(self):
                        return torch.zeros((1, 1))

                    def step(self, actions):
                        return torch.zeros((1, 1)), torch.zeros(1), torch.zeros(1), {}

                logger = types.SimpleNamespace(
                    log_dir=str(run_dir), writer=object(), logger_type="wandb",
                    init_logging_writer=initialize_wandb,
                    process_env_step=lambda *args: None,
                    log=lambda **kwargs: None,
                    save_model=lambda *args: None,
                    stop_logging_writer=lambda: None,
                )

                class Algorithm:
                    learning_rate = 0.001

                    def __init__(self):
                        self.update_count = 0

                    def train_mode(self):
                        pass

                    def act(self, obs):
                        saved = json.loads(identity_path.read_text())
                        if saved.get("wandb_run_id") != "instrumented-run":
                            raise AssertionError("W&B id was not persisted before rollout/update")
                        if failure_point == "before_update":
                            raise StopRequested()
                        return torch.zeros((1, 1))

                    def process_env_step(self, *args):
                        pass

                    def compute_returns(self, obs):
                        pass

                    def update(self):
                        self.update_count += 1
                        if failure_point == "during_update" and self.update_count == 2:
                            raise StopRequested()
                        return {}

                    def get_policy(self):
                        return types.SimpleNamespace(output_std=0.1)

                    def save(self):
                        return {"weights": "stub"}

                runner_cls = h["_immutable_runner_class"](OnPolicyRunner)
                runner = runner_cls.__new__(runner_cls)
                runner.env = Env()
                runner.cfg = {"num_steps_per_env": 1, "algorithm": {"rnd_cfg": None},
                              "check_for_nan": False, "save_interval": 25 if failure_point == "final_1527" else 1}
                runner.device = "cpu"
                runner.is_distributed = False
                runner.current_learning_iteration = 0
                runner._identity_last_saved = {}
                runner.alg = Algorithm()
                runner.logger = logger
                h["_install_wandb_capture"](runner, identity_path, {"logger": "wandb"})
                with patch.dict(sys.modules, {"wandb": wandb}):
                    if failure_point == "final_1527":
                        runner.learn(1528, init_at_random_ep_len=False)
                        final = run_dir / "model_1527.pt"
                        self.assertTrue(final.is_file())
                        self.assertEqual(torch.load(final, weights_only=False)["iter"], 1527)
                        self.assertEqual(h["_progress"](final, 4096, 24), (150208512, 1528))
                        continue
                    elif failure_point == "save_staging":
                        with patch("os.link", side_effect=StopRequested()):
                            with self.assertRaises(StopRequested):
                                runner.learn(3, init_at_random_ep_len=False)
                    else:
                        with self.assertRaises(StopRequested):
                            runner.learn(3, init_at_random_ep_len=False)
                self.assertEqual(json.loads(identity_path.read_text())["wandb_run_id"], "instrumented-run")
                checkpoints = list(run_dir.glob("model_*.pt"))
                if failure_point == "during_update":
                    self.assertEqual([path.name for path in checkpoints], ["model_0.pt"])
                    self.assertEqual(h["_progress"](checkpoints[0], 64, 24), (1536, 1))
                else:
                    self.assertEqual(checkpoints, [])
                self.assertEqual(list(run_dir.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
