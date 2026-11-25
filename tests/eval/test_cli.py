"""EF4 CLI joins with explicit CPU runtime/actor doubles; no simulator proof."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import copy
import hashlib
import io
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import yaml

from scaldp.eval import cli
from scaldp.eval.interfaces import PolicyDescription
from scaldp.eval.protocols.native import (
    build_native_config,
    describe_config,
    actor_observation_signature,
)
from scaldp.eval.resolve import resolve_cell
from scaldp.eval.spec import load_spec, load_suite, expand_cells
from .test_core_spec import ROOT, write_pair, pair_data, suite_data
from .test_core_runner import RuntimeDouble, ActorDouble


def invoke(args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(args)
    return code, out.getvalue(), err.getvalue()


def describe_double(ref):
    cell = describe_double.cells[ref.id]
    _, obs, action = describe_config(build_native_config(cell), cell)
    return PolicyDescription(
        ref.id,
        cell.condition.robot,
        ref.provenance["training_task_id"],
        ref.observation_profile,
        actor_observation_signature(obs),
        action,
        cell.condition.control_hz,
        (),
        {"class": "CPU actor DOUBLE"},
        {},
        ref.sampling,
        ref.provenance,
    )


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ef4 paths with spaces ")
        self.root = Path(self.temp.name)
        self.spec_path = write_pair(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_help_preview_no_heavy_imports_or_checkpoint_reads(self):
        code = """import sys
from pathlib import Path
from scaldp.eval.cli import main
from unittest.mock import patch
original=Path.open
def guarded(self,*args,**kwargs):
 if self.suffix=='.empty': raise AssertionError('checkpoint opened in preview')
 return original(self,*args,**kwargs)
with patch.object(Path,'open',guarded):
 assert main(['--spec',sys.argv[1]])==0
assert not any(x.split('.')[0] in {'torch','mjlab','wandb','src'} for x in sys.modules)
"""
        subprocess.run(
            [sys.executable, "-c", code, str(self.spec_path)],
            cwd=ROOT,
            capture_output=True,
            check=True,
        )
        process = subprocess.run(
            [sys.executable, "scripts/eval_policy.py", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(process.returncode, 0)
        self.assertIn("prepare-latest", process.stdout)

    def test_native_preview_counts_pins_sensor_naming(self):
        code, out, err = invoke(["--spec", str(self.spec_path)])
        self.assertEqual((code, err), (0, ""))
        p = json.loads(out)
        self.assertEqual((p["cell_count"], p["episodes_requested"]), (8, 1600))
        self.assertEqual({r["row"] for r in p["cells"]}, {0, 3, 6, 9})
        self.assertTrue(
            all(
                r["naming"]["algorithm"] == "ppo" and r["naming"]["job_type"] == "eval"
                for r in p["cells"]
            )
        )
        self.assertEqual(p["cells"][0]["sensor_intervention"]["schema"], 2)
        self.assertEqual(
            p["cells"][0]["naming"]["group"], "go2-depth-ppo-stairs-uniformnoise"
        )
        self.assertIn("profile:go2-depth", p["cells"][0]["naming"]["tags"])
        self.assertEqual(p["cells"][-1]["sensor_intervention"]["mode"], "bare_unoise")
        self.assertTrue(all("sha256" in r["checkpoint"] for r in p["cells"]))

    def test_export_takes_purpose_from_flag_or_env_and_refuses_missing(self):
        receipt = self.root / "runtime.json"
        receipt.write_text("{}")
        base = [
            "--operation",
            "export",
            "--spec",
            str(self.spec_path),
            "--all",
            "--output",
            str(self.root / "out"),
            "--runtime-evidence",
            str(receipt),
        ]
        env = {
            "RUN_CAMPAIGN": "2026-10-16-depth-final",
            "RUN_PURPOSE": "final",
        }
        with patch.dict(os.environ, env, clear=False):
            code, out, err = invoke(base)
        self.assertEqual((code, err), (0, ""), err)
        self.assertIn("export RUN_PURPOSE=final", out)
        self.assertIn("export RUN_CAMPAIGN=2026-10-16-depth-final", out)
        self.assertNotIn("RUN_PURPOSE=smoke", out)
        scrubbed = {k: v for k, v in os.environ.items() if k.startswith("RUN_")}
        with patch.dict(os.environ, scrubbed, clear=True):
            code, _, err = invoke([*base, "--campaign", "2026-10-16-depth-final"])
        self.assertEqual(code, 2)
        self.assertIn("explicit purpose", err)

    def test_ant_preview_unavailable_metrics_have_reasons(self):
        s = yaml.safe_load((ROOT / "eval/configs/suites/ant-flat-v1.yaml").read_text())
        s["conditions"]["flat"]["metrics"] = [
            "task_return_v1",
            "tracking_xy_v1",
            "travel_v1",
        ]
        data = pair_data()
        data["policies"] = {"scan": data["policies"]["scan"]}
        p = data["policies"]["scan"]
        p["observation_profile"] = "state"
        p["provenance"]["training_task_id"] = "Ant-Flat"
        data["cells"] = [{"policies": ["scan"], "conditions": ["flat"]}]
        data["comparisons"] = []
        path = write_pair(self.root, s, data)
        code, out, err = invoke(["--spec", str(path)])
        self.assertEqual(code, 0, err)
        blocked = json.loads(out)["cells"][0]["metrics_unavailable"]
        self.assertEqual(blocked["tracking_xy_v1"]["missing"], ["twist"])
        self.assertIn("reason", blocked["travel_v1"])

    def test_selection_and_task_contradictions_fail_before_runtime(self):
        for flags in (
            [],
            ["--cell-index", "99"],
            ["--all", "--cell-index", "0"],
            ["--cell-index", "0", "--cell-index", "0"],
        ):
            with patch(
                "scaldp.eval.cli.verify_runtime",
                side_effect=AssertionError("should not verify"),
            ):
                code, _, err = invoke(
                    [
                        "--operation",
                        "run",
                        "--spec",
                        str(self.spec_path),
                        "--output",
                        str(self.root / "out"),
                        "--runtime-evidence",
                        "none",
                        *flags,
                    ]
                )
            self.assertEqual(code, 2)
            self.assertTrue(err)
        with patch(
            "scaldp.eval.cli.verify_runtime",
            side_effect=AssertionError("should not verify"),
        ):
            code, _, err = invoke(
                [
                    "Unitree-Go2-Stairs-G1Cmd",
                    "--operation",
                    "run",
                    "--spec",
                    str(self.spec_path),
                    "--cell-index",
                    "0",
                    "--output",
                    str(self.root / "out"),
                    "--runtime-evidence",
                    "none",
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("contradicts", err)

    def test_missing_runtime_pin_schema_and_hash_fail_before_actor(self):
        for mutation in (
            lambda d: d["runtime"].pop("image_digest"),
            lambda d: d.update(schema="bad"),
            lambda d: d["policies"]["depth"]["provenance"]["source"].update(
                sha256="f" * 64
            ),
        ):
            data = pair_data()
            mutation(data)
            path = write_pair(self.root, pair=data)
            with patch(
                "scaldp.eval.adapters.describe_policy",
                side_effect=AssertionError("must not load"),
            ):
                code, _, _ = invoke(
                    [
                        "--operation",
                        "run",
                        "--spec",
                        str(path),
                        "--all",
                        "--output",
                        "none",
                        "--runtime-evidence",
                        "none",
                    ]
                )
            self.assertEqual(code, 2)

    def exercise_double(self, fail=False, known_gap=False, physical=False):
        s = suite_data()
        s["conditions"]["stairs"].update(
            rows=[0], episodes_per_row=2, batch_envs=2, horizon_steps=5
        )
        self.spec_path = write_pair(self.root, s)
        spec = load_spec(self.spec_path)
        cells = expand_cells(spec, load_suite(spec.suite.path))
        describe_double.cells = {c.policy.id: c for c in cells}
        runtimes = []
        actors = []

        def resolver(*args, **kwargs):
            trial = resolve_cell(*args, **kwargs)

            def factory(n, seed):
                # Disk inputs must exist before the first runtime allocation/step.
                directory = self.root / "results" / trial.cell.id
                self.assertEqual(
                    json.loads((directory / "status.json").read_text())["state"],
                    "running",
                )
                self.assertTrue((directory / "resolved.json").is_file())
                runtime = RuntimeDouble(n, fail_at=2 if fail else None)
                if known_gap:
                    original_step = runtime.step

                    def scored_step(actions):
                        step = original_step(actions)
                        return replace(
                            step,
                            rewards=tuple(
                                [5.0 if trial.cell.policy.id == "scan" else 2.0] * n
                            ),
                            terminated=tuple([True] * n),
                            reset_env_ids=tuple(range(n)),
                        )

                    runtime.step = scored_step
                if physical:
                    original_physical_step = runtime.step

                    def measured_step(actions):
                        from scaldp.eval.interfaces import StepSnapshot

                        step = original_physical_step(actions)
                        values = {
                            "velocity_error_xy": [0.25] * n,
                            "velocity_error_yaw": [0.5] * n,
                            "fell_over": [False] * n,
                            "planar_position_x": [float(runtime.step_count)] * n,
                            "planar_position_y": [0.0] * n,
                            "commanded_speed": [1.0] * n,
                            "command_progress_rate": [1.0] * n,
                        }
                        return replace(step, snapshot=StepSnapshot(values))

                    runtime.step = measured_step
                runtimes.append(runtime)
                return runtime

            return replace(trial, runtime_factory=factory)

        def actor_loader(*args):
            actor = ActorDouble()
            actors.append(actor)
            return actor

        with (
            patch(
                "scaldp.eval.cli.verify_runtime",
                return_value={"verified": False, "kind": "CPU runtime DOUBLE"},
            ),
            patch("scaldp.eval.adapters.describe_policy", side_effect=describe_double),
            patch("scaldp.eval.resolve.resolve_cell", side_effect=resolver),
            patch("scaldp.eval.adapters.load_actor", side_effect=actor_loader),
        ):
            code, out, err = invoke(
                [
                    "--operation",
                    "run",
                    "--spec",
                    str(self.spec_path),
                    "--all",
                    "--output",
                    str(self.root / "results"),
                    "--runtime-evidence",
                    "double",
                ]
            )
        self.assertEqual(code, 1 if fail else 0, err)
        self.assertTrue(all(r.closed for r in runtimes))
        self.assertTrue(all(a.closed for a in actors))
        self.assertEqual(len(actors), 1 if fail else 2)  # run_cell consumes each actor
        dirs = [self.root / "results" / c.id for c in cells]
        for directory in dirs[: len(actors)]:
            records = [
                json.loads(l)
                for l in (directory / "episodes.jsonl").read_text().splitlines()
            ]
            self.assertTrue(
                records[0]["metrics"]["task_return_v1"]["value"] is not None
            )
            status = json.loads((directory / "status.json").read_text())
            self.assertEqual(
                (status["state"], status["actual_count"]),
                ("failed", 1) if fail else ("complete", 2),
            )
            self.assertFalse(
                json.loads((directory / "runtime-verification.json").read_text())[
                    "verified"
                ]
            )
        return dirs

    def test_whole_cli_resolve_actor_run_saved_summary_compare_double(self):
        dirs = self.exercise_double()
        code, out, err = invoke(["--operation", "summary", "--result", str(dirs[0])])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["summary"]["actual_count"], 2)
        compare_path = self.root / "comparison.json"
        code, out, err = invoke(
            [
                "--operation",
                "compare",
                "--result",
                str(dirs[0]),
                "--result",
                str(dirs[1]),
                "--output",
                str(compare_path),
            ]
        )
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertTrue(result["eligibility"]["metrics"]["task_return_v1"]["eligible"])
        self.assertEqual(
            json.loads(compare_path.read_text())["schema"], "eval-comparison/v1"
        )
        self.assertIn("disabled", result["publication"])
        n = json.loads((dirs[0] / "naming.json").read_text())
        self.assertEqual(n["group"], "go2-depth-ppo-stairs-uniformnoise")
        self.assertIn("profile:go2-depth", n["tags"])
        with patch(
            "scaldp.eval.adapters.describe_policy",
            side_effect=AssertionError("summary must not load actor"),
        ):
            self.assertEqual(
                invoke(["--operation", "summary", "--result", str(dirs[0])])[0], 0
            )

    def test_failure_retains_partial_population_refuses_comparison(self):
        dirs = self.exercise_double(fail=True)
        self.assertEqual(
            invoke(["--operation", "summary", "--result", str(dirs[0])])[0], 0
        )
        self.assertEqual(
            invoke(
                [
                    "--operation",
                    "compare",
                    "--result",
                    str(dirs[0]),
                    "--result",
                    str(dirs[0]),
                ]
            )[0],
            2,
        )

    def test_saved_hash_tampering_refused(self):
        dirs = self.exercise_double()
        (dirs[0] / "resolved.json").write_text("{}")
        self.assertEqual(
            invoke(["--operation", "summary", "--result", str(dirs[0])])[0], 2
        )

    def test_actual_scheduler_delivers_encoded_paths_with_spaces(self):
        spec = load_spec(self.spec_path)
        cells = expand_cells(spec, load_suite(spec.suite.path))[:1]
        payload_output = self.root / 'result with $literal; quotes " and spaces'
        exported = cli.export_campaign(
            spec,
            cells,
            campaign="2026-10-08-ef4-delivery",
            purpose="smoke",
            spec_path=str(self.spec_path),
            output=str(payload_output),
            device="cpu",
            runtime_evidence=str(self.root / "receipt with spaces.json"),
            accept_stripped=True,
        )
        # Execute THE EXISTING eval.sbatch. Site init and Apptainer are explicit doubles.
        repo = self.root / "scheduler"
        (repo / "containers").mkdir(parents=True)
        (repo / "scripts").mkdir()
        (repo / "containers/kit-launch-common.sh").write_text(
            "kit_launch_init() { LOGS=/tmp; CACHE=/tmp; SIF=double.sif; KIT_WANDB_ENV=(); KIT_TMP_BIND=(); WANDB_MODE=disabled; }\n"
        )
        fake = self.root / "bin"
        fake.mkdir()
        capture = self.root / "argv.json"
        apptainer = fake / "apptainer"
        apptainer.write_text(
            "#!"
            + sys.executable
            + '\nimport os,sys,json\na=sys.argv[1:]; i=a.index("python"); json.dump(a[i+1:],open(os.environ["EF4_CAPTURE"],"w"))\n'
        )
        apptainer.chmod(0o755)
        campaign = self.root / "campaign.env"
        campaign.write_text(exported)
        env = {
            **os.environ,
            "REPO": str(repo),
            "EF4_CAPTURE": str(capture),
            "PATH": str(fake) + ":" + os.environ["PATH"],
            "SLURM_ARRAY_TASK_ID": "0",
        }
        subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; bash "$2"',
                "ef4",
                str(campaign),
                str(ROOT / "containers/kit/eval.sbatch"),
            ],
            env=env,
            capture_output=True,
            check=True,
        )
        delivered = json.loads(capture.read_text())
        self.assertEqual(
            delivered[:3],
            [
                "-u",
                "scripts/eval_policy.py",
                cells[0].condition.observation_profiles[
                    cells[0].policy.observation_profile
                ]["task_id"],
            ],
        )
        self.assertEqual(len(delivered), 5)
        self.assertEqual(delivered[3], "--dispatch")
        decoded = cli.decode_dispatch(delivered[4])
        self.assertEqual(decoded["output"], str(payload_output))
        self.assertEqual(decoded["spec"], str(self.spec_path))
        self.assertIs(decoded["accept_stripped"], True)
        # Feed actual delivered argv to the CLI, intercepting only rollout join.
        with patch(
            "scaldp.eval.cli.run", return_value=({"delivery": "DOUBLE"}, 0)
        ) as run:
            code, _, err = invoke(delivered[2:])
        self.assertEqual(code, 0, err)
        args = run.call_args.args[-1]
        self.assertEqual(args.output, str(payload_output))
        self.assertEqual(args.operation, "run")
        self.assertIs(args.accept_stripped, True)

    def test_export_dispatch_acceptance_roundtrip_and_legacy_default(self):
        for accepted in (False, True):
            with self.subTest(accepted=accepted):
                code, exported, err = invoke([
                    "--operation", "export", "--spec", str(self.spec_path), "--all",
                    "--output", str(self.root / "out"),
                    "--runtime-evidence", str(self.root / "runtime.json"),
                    "--campaign", "2026-10-23-checkpoint-strip", "--purpose", "repair",
                    *(["--accept-stripped"] if accepted else []),
                ])
                self.assertEqual(code, 0, err)
                assignment = next(line for line in exported.splitlines()
                                  if line.startswith("export CELL_0_ARGS="))
                dispatch = shlex.split(shlex.split(assignment.split("=", 1)[1])[0])
                decoded = cli.decode_dispatch(dispatch[1])
                self.assertIs(decoded["accept_stripped"], accepted)
                with patch("scaldp.eval.cli.run", return_value=({}, 0)) as run:
                    code, _, err = invoke(dispatch)
                self.assertEqual(code, 0, err)
                self.assertIs(run.call_args.args[-1].accept_stripped, accepted)
                # Original six-field tokens remain full-checkpoint invocations.
                del decoded["accept_stripped"]
                legacy = cli.encode_dispatch(decoded)
                self.assertIs(cli.decode_dispatch(legacy)["accept_stripped"], False)
                with patch("scaldp.eval.cli.run", return_value=({}, 0)) as run:
                    code, _, err = invoke(["--dispatch", legacy])
                self.assertEqual(code, 0, err)
                self.assertIs(run.call_args.args[-1].accept_stripped, False)

    def test_dispatch_refuses_nonboolean_acceptance_and_external_override(self):
        spec = load_spec(self.spec_path)
        cell = expand_cells(spec, load_suite(spec.suite.path))[0]
        value = {
            "spec": str(self.spec_path), "spec_sha256": cli.digest(self.spec_path),
            "cell": cell.id, "output": str(self.root / "out"), "device": "cpu",
            "runtime_evidence": str(self.root / "runtime.json"),
        }
        for invalid in (0, 1, "true", "false", None, [], {}):
            with self.subTest(invalid=invalid), patch("scaldp.eval.cli.run") as run:
                token = cli.encode_dispatch({**value, "accept_stripped": invalid})
                code, _, err = invoke(["--dispatch", token])
                self.assertEqual(code, 2)
                self.assertIn("must be a boolean", err)
                run.assert_not_called()
        with patch("scaldp.eval.cli.run") as run:
            code, _, err = invoke([
                "--dispatch", cli.encode_dispatch(value), "--accept-stripped",
            ])
            self.assertEqual(code, 2)
            self.assertIn("conflicts", err)
            run.assert_not_called()

    def test_dispatch_rejects_conflicting_flags_and_bad_schema(self):
        for token in ("bad; token", cli.encode_dispatch({"spec": "missing"})):
            self.assertEqual(invoke(["--dispatch", token])[0], 2)
        value = {
            "spec": str(self.spec_path),
            "spec_sha256": cli.digest(self.spec_path),
            "cell": "x",
            "output": "x",
            "device": "cpu",
            "runtime_evidence": "x",
        }
        self.assertEqual(
            invoke(["--dispatch", cli.encode_dispatch(value), "--all"])[0], 2
        )

    def test_runtime_digest_container_source_and_missing_inventory_refused(self):
        spec = load_spec(self.spec_path)
        e = {
            "schema": "eval-runtime-evidence/v1",
            "kind": "oci",
            "image": {"Digest": spec.runtime.image_digest, "Id": "a" * 64},
            "container": {"Image": "a" * 64, "Id": "b" * 64},
            "source_files": {},
        }
        path = self.root / "runtime.json"
        for mutation, pattern in (
            (lambda d: d["image"].update(Digest="sha256:" + "c" * 64), "digest"),
            (lambda d: d["container"].update(Image="c" * 64), "image ID"),
            (lambda d: d["container"].update(Id="c" * 64), "container identity"),
        ):
            d = copy.deepcopy(e)
            mutation(d)
            path.write_text(json.dumps(d))
            with patch.dict(os.environ, HOSTNAME="b" * 12):
                with self.assertRaisesRegex(ValueError, pattern):
                    cli.verify_runtime(spec.runtime, path)
        path.write_text(json.dumps(e))
        with (
            patch.dict(os.environ, HOSTNAME="b" * 12),
            patch("subprocess.check_output", return_value="c" * 40),
        ):
            with self.assertRaisesRegex(ValueError, "commit mismatch"):
                cli.verify_runtime(spec.runtime, path)

    def test_layout_guard_admits_document_reports_and_refuses_python_ones(self):
        common = ROOT / "containers/kit-launch-common.sh"
        command = ["bash", "-c", 'source "$1"; kit_host_layout_guard', "ef4", str(common)]

        def guard(tree):
            return subprocess.run(
                command, env={**os.environ, "REPO": str(tree)}, capture_output=True, text=True
            )

        tree = self.root / "reports-layout"
        (tree / "eval").mkdir(parents=True)
        (tree / "reports" / "thesis-figures").mkdir(parents=True)
        (tree / "reports" / "thesis-figures" / "README.md").write_text("plan\n")
        self.assertEqual(guard(tree).returncode, 0)
        (tree / "reports" / "thesis-figures" / "render.py").write_text("")
        refused = guard(tree)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("reports/", refused.stderr)

    def test_real_layout_guard_accepts_repo_and_refuses_import_risk(self):
        common = ROOT / "containers/kit-launch-common.sh"
        command = [
            "bash",
            "-c",
            'source "$1"; kit_host_layout_guard',
            "ef4",
            str(common),
        ]
        accepted = subprocess.run(
            command,
            env={**os.environ, "REPO": str(ROOT)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

        fake = self.root / "layout"
        fake.mkdir()
        (fake / "eval").mkdir()
        (fake / "unexpected_import_risk").mkdir()
        rejected = subprocess.run(
            command,
            env={**os.environ, "REPO": str(fake)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("unexpected_import_risk/", rejected.stderr)
        (fake / "unexpected_import_risk").rmdir()
        (fake / "shadow_module.py").write_text("")
        rejected = subprocess.run(
            command,
            env={**os.environ, "REPO": str(fake)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("shadow_module.py", rejected.stderr)

        accepted_src = self.root / "layout-src"
        accepted_src.mkdir()
        (accepted_src / "eval").mkdir()
        (accepted_src / "src/scaldp").mkdir(parents=True)
        accepted = subprocess.run(
            command,
            env={**os.environ, "REPO": str(accepted_src)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

        notebooks = accepted_src / "notebooks"
        notebooks.mkdir()
        (notebooks / "run_table_quickstart.ipynb").write_text("{}")
        accepted = subprocess.run(
            command,
            env={**os.environ, "REPO": str(accepted_src)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        for name in (
            "__init__.py",
            "nested/shadow.py",
            "cached.pyc",
            "extension.so",
            "modules.zip",
        ):
            with self.subTest(notebook_import_risk=name):
                risk = notebooks / name
                risk.parent.mkdir(exist_ok=True)
                risk.write_text("")
                rejected = subprocess.run(
                    command,
                    env={**os.environ, "REPO": str(accepted_src)},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(rejected.returncode, 2, rejected.stderr)
                self.assertIn("notebooks/", rejected.stderr)
                risk.unlink()
        link = notebooks / "linked"
        link.symlink_to(accepted_src / "src", target_is_directory=True)
        rejected = subprocess.run(
            command,
            env={**os.environ, "REPO": str(accepted_src)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("notebooks/", rejected.stderr)
        link.unlink()
        notebooks.rename(accepted_src / "notebook-documents")
        notebooks.symlink_to(
            accepted_src / "notebook-documents", target_is_directory=True
        )
        rejected = subprocess.run(
            command,
            env={**os.environ, "REPO": str(accepted_src)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("notebooks/", rejected.stderr)

        linked_src = self.root / "layout-linked-src"
        linked_src.mkdir()
        (linked_src / "eval").mkdir()
        (linked_src / "src").symlink_to(accepted_src / "src", target_is_directory=True)
        rejected = subprocess.run(
            command,
            env={**os.environ, "REPO": str(linked_src)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("src/", rejected.stderr)

        def rejects_src(label, prepare):
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                candidate = Path(tmp)
                (candidate / "eval").mkdir()
                src = candidate / "src"
                src.mkdir()
                prepare(src)
                result = subprocess.run(
                    command,
                    env={**os.environ, "REPO": str(candidate)},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2, label + ": " + result.stderr)
                self.assertIn("src/", result.stderr, label)

        rejects_src(
            "initializer file", lambda src: (src / "__init__.py").write_text("")
        )
        rejects_src("initializer directory", lambda src: (src / "__init__.py").mkdir())
        rejects_src(
            "dangling initializer symlink",
            lambda src: (src / "__init__.py").symlink_to("missing-init"),
        )
        rejects_src("tasks directory", lambda src: (src / "tasks").mkdir())
        rejects_src(
            "tasks symlink",
            lambda src: (src / "tasks").symlink_to(
                src / "scaldp", target_is_directory=True
            ),
        )
        rejects_src(
            "dangling tasks symlink",
            lambda src: (src / "tasks").symlink_to(
                src / "missing-tasks", target_is_directory=True
            ),
        )

        env = {**os.environ, "PYTHONPATH": f"{ROOT}/src:{ROOT}:{ROOT}/unitree_rl_mjlab"}
        code = (
            'import pathlib,src; print(src.__file__); assert pathlib.Path(src.__file__).resolve()==pathlib.Path(r"'
            + str(ROOT / "unitree_rl_mjlab/src/__init__.py")
            + '").resolve()'
        )
        imported = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(imported.returncode, 0, imported.stderr)

    def test_saved_identity_cannot_rehash_edited_protocol_runtime_seeds_policy(self):
        from scaldp.eval.identity import canonical_json

        dirs = self.exercise_double()
        path = dirs[0] / "identity.json"
        original = json.loads(path.read_text())
        mutations = [
            lambda d: d["protocol"].update(row=9),
            lambda d: d["runtime"].update(image_digest="sha256:" + "f" * 64),
            lambda d: d["seeds"]["declared"].update(actor=99),
            lambda d: d.update(metric_capabilities=[]),
            lambda d: d["policy"]["identity"].update(training_task_id="wrong"),
        ]
        for mutation in mutations:
            data = copy.deepcopy(original)
            mutation(data)
            data.pop("identity_sha256")
            data["identity_sha256"] = hashlib.sha256(
                canonical_json(data).encode()
            ).hexdigest()
            path.write_text(json.dumps(data))
            code, _, err = invoke(
                [
                    "--operation",
                    "compare",
                    "--result",
                    str(dirs[0]),
                    "--result",
                    str(dirs[1]),
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("identity/resolved mismatch", err)
        path.write_text(json.dumps(original))

    def test_cli_independent_bootstrap_known_gap_and_unavailable_quantities(self):
        dirs = self.exercise_double(known_gap=True)
        code, out, err = invoke(
            [
                "--operation",
                "compare",
                "--result",
                str(dirs[0]),
                "--result",
                str(dirs[1]),
                "--analysis-seed",
                "17",
            ]
        )
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        gap = result["differences"]["task_return_v1"]
        self.assertEqual(gap["estimate"], 3.0)
        self.assertEqual(gap["ci_95"], [3.0, 3.0])
        self.assertEqual(
            (
                gap["direction"],
                gap["analysis_seed"],
                gap["valid_counts"],
                gap["pairing"],
            ),
            ("right_minus_left", 17, [2, 2], "unpaired"),
        )
        blocked = result["differences"]["tracking_xy_v1"]
        self.assertIsNone(blocked["estimate"])
        self.assertEqual(blocked["reason"], "no_valid_episodes")
        self.assertEqual(blocked["valid_counts"], [0, 0])
        self.assertTrue(blocked["invalid_reasons"][0])
        code, out, err = invoke(
            [
                "--operation",
                "compare",
                "--rule",
                "same_condition_policy_v1",
                "--result",
                str(dirs[0]),
                "--result",
                str(dirs[1]),
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(out)["differences"]["task_return_v1"]["reason"],
            "metric_comparison_ineligible",
        )

    def test_publish_saved_refuses_cpu_double_before_wandb_init(self):
        dirs = self.exercise_double()
        with patch(
            "scaldp.runs.telemetry.RunLogger",
            side_effect=AssertionError("must not initialize W&B"),
        ):
            code, _, err = invoke(
                [
                    "--operation",
                    "publish",
                    "--result",
                    str(dirs[0]),
                    "--wandb-project",
                    "DOUBLE",
                    "--output",
                    str(self.root / "publication.json"),
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("runtime double", err)

    def test_explicit_native_publication_cli_with_logger_double(self):
        from unittest.mock import Mock
        from scaldp.training_eval.legacy_identity import condition_fingerprint

        dirs = self.exercise_double(known_gap=True, physical=True)
        saved_naming = json.loads((dirs[0] / "naming.json").read_text())
        # Publication-only receipt DOUBLE; W&B construction and writes stay mocked.
        (dirs[0] / "runtime-verification.json").write_text(
            json.dumps({"verified": True, "kind": "PUBLICATION RECEIPT DOUBLE"})
        )
        logger = Mock()
        logger.run_id = "actual-id-from-logger-DOUBLE"
        with (
            patch.dict(os.environ, {"SLURM_JOB_ID": "999999"}),
            patch(
                "scaldp.runs.telemetry.RunLogger", return_value=logger
            ) as constructor,
        ):
            code, out, err = invoke(
                [
                    "--operation",
                    "publish",
                    "--result",
                    str(dirs[0]),
                    "--wandb-project",
                    "DOUBLE",
                    "--output",
                    str(self.root / "published.json"),
                ]
            )
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual(result["wandb_run"], "actual-id-from-logger-DOUBLE")
        self.assertEqual(result["return_mean"], 2.0)
        self.assertEqual(result["velocity_tracking_error_mean"], 0.25)
        self.assertEqual(
            result["condition_fingerprint"],
            condition_fingerprint(result["condition_identity"]),
        )
        self.assertEqual(constructor.call_args.kwargs["run_name"], saved_naming["name"])
        self.assertEqual(
            constructor.call_args.kwargs["group"], "go2-depth-ppo-stairs-uniformnoise"
        )
        self.assertEqual(logger.log.call_args.kwargs["prefix"], "eval/stratified/row_0")
        logger.finish.assert_called_once()

    def test_publish_saved_refuses_tampered_saved_naming_before_wandb_init(self):
        dirs = self.exercise_double(known_gap=True, physical=True)
        (dirs[0] / "runtime-verification.json").write_text(
            json.dumps({"verified": True, "kind": "PUBLICATION RECEIPT DOUBLE"})
        )
        naming_path = dirs[0] / "naming.json"
        saved = json.loads(naming_path.read_text())
        saved["name"] = "different-name"
        naming_path.write_text(json.dumps(saved))
        with (
            patch.dict(os.environ, {"SLURM_JOB_ID": "999999"}),
            patch(
                "scaldp.runs.telemetry.RunLogger",
                side_effect=AssertionError("must not initialize W&B"),
            ) as constructor,
        ):
            code, _, err = invoke(
                [
                    "--operation",
                    "publish",
                    "--result",
                    str(dirs[0]),
                    "--wandb-project",
                    "DOUBLE",
                    "--output",
                    str(self.root / "published.json"),
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("saved naming mismatch", err)
        constructor.assert_not_called()
