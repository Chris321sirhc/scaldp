"""Contract acceptance tests 16, 17, 18, and 21: output safety, provenance
hash verification and rerun stability, dirty-checkout provenance, and the
manifest helper.

Host-light: fixtures avoid figure rendering (samples=0 cells) except where a
PNG is the object under test, which gates on REQUIRES_FULL_ENV.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _analysis_support as support

from unittest.mock import patch

from scaldp.analysis import __version__
from scaldp.analysis.errors import UnsafePathError
from scaldp.analysis.manifest_helper import build_manifest, write_manifest
from scaldp.analysis.provenance import generator_hashes
from scaldp.analysis.runner import _generator_identity
from scaldp.analysis.selector import load_manifest, resolve_record

ANALYSIS = "action_distributions"


def _cell_run(self: support.TempCase, name: str = "run-a") -> Path:
    run = support.make_g1_run(self.tmp, name, samples=0)
    return support.write_manifest(
        self.tmp,
        [
            support.run_record(
                run, name, [support.action_source()], label=f"{name} fixture"
            )
        ],
    )


def _sparse_eval_run(self: support.TempCase, name: str = "run-a") -> Path:
    """G1 run whose eval JSONs lack the curve fields: the eval_curves
    table still writes, but no figure renders (keeps the test host-light;
    the required PNG's absence makes the first bundle exit 1)."""
    run = support.make_g1_run(self.tmp, name, samples=0)
    for t in support.G1_TRANSITIONS:
        (run / f"evaluation_{t}.json").write_text(
            json.dumps(
                support.g1_eval_payload(
                    t,
                    fall_rate=None,
                    return_std=None,
                    velocity_tracking_error_mean=None,
                    velocity_tracking_error_yaw_mean=None,
                )
            )
            + "\n",
            encoding="utf-8",
        )
    return support.write_manifest(
        self.tmp,
        [
            support.run_record(
                run,
                name,
                [
                    support.action_source(),
                    *[
                        support.eval_source(f"evaluation_{t}.json", f"eval-{t}")
                        for t in support.G1_TRANSITIONS
                    ],
                ],
            )
        ],
    )


class OutputSafetyTests(support.TempCase):
    @support.REQUIRES_FULL_ENV
    def test_figure_sidecars_use_extension_specific_names(self) -> None:
        run = support.make_g1_run(self.tmp, "run-a", samples=6)
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "run-a",
                    [
                        support.action_source(),
                        support.trainer_source(),
                    ],
                )
            ],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            ANALYSIS,
            "--analysis",
            "term_sizes",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        figures = sorted(out.rglob("*/figures/*.png"))
        self.assertEqual(len(figures), 2)  # violins + term curves
        sidecars = sorted(
            p.relative_to(out).as_posix() for p in out.rglob("*.provenance.json")
        )
        self.assertEqual(
            sidecars,
            sorted(
                fig.relative_to(out).as_posix() + ".provenance.json" for fig in figures
            ),
        )
        tables = sorted(out.glob("*/tables/*.json"))
        self.assertTrue(tables)
        self.assertFalse(
            any(p.with_name(p.name + ".provenance.json").exists() for p in tables)
        )

    def test_rerun_removes_stale_runner_owned_artifacts(self) -> None:
        manifest = _sparse_eval_run(self)
        out = self.tmp / "out"
        first = support.run_cli(
            "--analysis",
            ANALYSIS,
            "--analysis",
            "eval_curves",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        # exit 1: the sparse eval fixture cannot produce the required
        # eval-curves PNG; the bundle itself (tables, analyses.json) is written.
        self.assertEqual(first.returncode, 1, first.stderr)
        eval_jsons = sorted(out.glob("eval_curves/tables/*.json"))
        self.assertTrue(eval_jsons)

        second = support.run_cli(
            "--analysis", ANALYSIS, "--runs-json", manifest, "--output-dir", out
        )
        self.assertEqual(second.returncode, 0, second.stderr)
        leftovers = [p for p in out.glob("eval_curves/**/*") if p.is_file()]
        self.assertEqual(leftovers, [])
        bundle = support.load_json(out / "analyses.json")
        self.assertEqual([a["name"] for a in bundle["analyses"]], [ANALYSIS])
        self.assertTrue(
            all(entry["analysis"] == ANALYSIS for entry in bundle["artifacts"]),
            bundle["artifacts"],
        )

    def test_collision_with_unowned_planned_file_rejected(self) -> None:
        manifest = _cell_run(self)
        out = self.tmp / "out"
        # first run to learn the planned name
        first = support.run_cli(
            "--analysis", ANALYSIS, "--runs-json", manifest, "--output-dir", out
        )
        self.assertEqual(first.returncode, 0, first.stderr)
        table = next(out.glob(f"{ANALYSIS}/tables/*.json"))
        relative = table.relative_to(out).as_posix()

        # fresh output root: an unowned file sits exactly where the runner plans
        out2 = self.tmp / "out2"
        (out2 / relative).parent.mkdir(parents=True)
        (out2 / relative).write_text("human note, do not touch\n", encoding="utf-8")
        second = support.run_cli(
            "--analysis", ANALYSIS, "--runs-json", manifest, "--output-dir", out2
        )
        self.assertEqual(second.returncode, 2)
        self.assertIn("does not own", second.stderr)
        self.assertEqual((out2 / relative).read_text(), "human note, do not touch\n")

    def test_unowned_files_left_alone(self) -> None:
        manifest = _cell_run(self)
        out = self.tmp / "out"
        out.mkdir()
        (out / "notes.txt").write_text("unowned\n", encoding="utf-8")
        result = support.run_cli(
            "--analysis", ANALYSIS, "--runs-json", manifest, "--output-dir", out
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((out / "notes.txt").read_text(), "unowned\n")
        bundle = support.load_json(out / "analyses.json")
        self.assertNotIn(
            "notes.txt", [entry["relative_path"] for entry in bundle["artifacts"]]
        )

    def test_sources_never_mutated(self) -> None:
        run = support.make_g1_run(self.tmp, "run-a", samples=0)
        before = support.hash_tree(run)
        manifest = support.write_manifest(
            self.tmp,
            [support.run_record(run, "run-a", [support.action_source()])],
        )
        result = support.run_cli(
            "--analysis",
            ANALYSIS,
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(support.hash_tree(run), before)


class RerunStabilityTests(support.TempCase):
    @support.REQUIRES_FULL_ENV
    def test_same_bundle_twice_is_byte_stable(self) -> None:
        run = support.make_g1_run(self.tmp, "run-a")
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "run-a",
                    [
                        support.trainer_source(),
                        support.eval_source("evaluation_5000000.json", "eval-5m"),
                    ],
                )
            ],
        )
        out = self.tmp / "out"
        args = [
            "--analysis",
            "term_sizes",
            "--analysis",
            "eval_curves",
            "--runs-json",
            str(manifest),
            "--output-dir",
            str(out),
        ]
        first = support.run_cli(*args)
        self.assertEqual(first.returncode, 0, first.stderr)
        table = support.artifact_path(
            out, "term_sizes", "run-a", None, "term-sizes", "json"
        )
        png = support.artifact_path(
            out, "term_sizes", "run-a", None, "term-curves", "png"
        )
        selected_first = (out / "selected-runs.json").read_bytes()
        table_first = table.read_bytes()
        png_first = png.read_bytes()

        second = support.run_cli(*args)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(table.read_bytes(), table_first)
        self.assertEqual(png.read_bytes(), png_first)
        self.assertEqual((out / "selected-runs.json").read_bytes(), selected_first)


class ProvenanceHashTests(support.TempCase):
    @support.REQUIRES_FULL_ENV
    def test_sidecar_hashes_verify_by_recomputation(self) -> None:
        run = support.make_g1_run(self.tmp, "run-a")
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "run-a",
                    [
                        support.trainer_source(),
                        support.eval_source("evaluation_5000000.json", "eval-5m"),
                    ],
                )
            ],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis", "term_sizes", "--runs-json", manifest, "--output-dir", out
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        table = support.artifact_path(
            out, "term_sizes", "run-a", None, "term-sizes", "json"
        )
        payload = support.load_json(table)
        record = payload["provenance"]
        self.assertEqual(record["schema_versions"]["request"], "analysis-request/v1")
        self.assertEqual(record["schema_versions"]["bundle"], "analysis-bundle/v1")
        self.assertEqual(record["schema_versions"]["metrics"], "analysis-metrics/v1")

        # embedded table hash: body as written without the provenance member
        body = {key: value for key, value in payload.items() if key != "provenance"}
        canonical = json.dumps(body, indent=2, sort_keys=True) + "\n"
        self.assertEqual(
            support.sha256_bytes(canonical.encode("utf-8")), record["output"]["sha256"]
        )

        # input hashes: the provenance carries every prepared source of the run
        for entry in record["inputs"]:
            source = Path(entry["resolved_path"])
            self.assertEqual(support.sha256_bytes(source.read_bytes()), entry["sha256"])
        self.assertEqual(
            {Path(entry["resolved_path"]).name for entry in record["inputs"]},
            {"training.out", "evaluation_5000000.json"},
        )

        # generator and helper hashes: src/scaldp/reporting/run_report.py plus analysis/*.py
        generator = record["generator"]
        self.assertEqual(generator["name"], "scripts.run_report")
        self.assertEqual(
            generator["entry_sha256"],
            support.sha256_bytes(
                (
                    support.ROOT / "src" / "scaldp" / "reporting" / "run_report.py"
                ).read_bytes()
            ),
        )
        for name, entry in record["helper_hashes"].items():
            self.assertTrue(name.startswith("scaldp.analysis"))
            self.assertEqual(
                support.sha256_bytes(Path(entry["path"]).read_bytes()), entry["sha256"]
            )
        self.assertIn("scaldp.analysis.runner", record["helper_hashes"])

        # request hash present and stable-shaped
        self.assertRegex(record["request_hash"], r"^[0-9a-f]{64}$")

        # figure sidecar: analysis-figure-provenance/v1 hashing the exact bytes
        png = support.artifact_path(
            out, "term_sizes", "run-a", None, "term-curves", "png"
        )
        sidecar = support.load_json(png.with_name(png.name + ".provenance.json"))
        self.assertEqual(sidecar["schema_version"], "analysis-figure-provenance/v1")
        self.assertEqual(
            support.sha256_bytes(png.read_bytes()), sidecar["output"]["sha256"]
        )
        self.assertEqual(sidecar["request_hash"], record["request_hash"])
        self.assertIn("metadata_overrides", sidecar["metadata"])

    @support.REQUIRES_FULL_ENV
    def test_bundle_records_no_self_hash(self) -> None:
        run = support.make_g1_run(self.tmp, "run-a")
        manifest = support.write_manifest(
            self.tmp,
            [support.run_record(run, "run-a", [support.trainer_source()])],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis", "term_sizes", "--runs-json", manifest, "--output-dir", out
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        bundle_bytes = (out / "analyses.json").read_bytes()
        bundle = support.load_json(out / "analyses.json")
        relatives = [entry["relative_path"] for entry in bundle["artifacts"]]
        self.assertNotIn("analyses.json", relatives)
        self.assertNotIn(
            support.sha256_bytes(bundle_bytes),
            json.dumps(bundle),
            "the bundle must not contain a hash of itself",
        )

    def test_generator_identity_fallback_on_missing_reporting_entry(self) -> None:
        """When src/scaldp/reporting/run_report.py is missing at the lookup
        boundary, _generator_identity falls back to hashing the moved package
        init (src/scaldp/analysis/__init__.py) with name='analysis'."""
        normal_generator, normal_helpers = _generator_identity()
        self.assertEqual(normal_generator["name"], "scripts.run_report")
        self.assertEqual(normal_generator["version"], __version__)
        self.assertEqual(
            normal_generator["entry_sha256"],
            support.sha256_bytes(
                (
                    support.ROOT / "src" / "scaldp" / "reporting" / "run_report.py"
                ).read_bytes()
            ),
        )
        self.assertIn("scaldp.analysis.runner", normal_helpers)

        real_is_file = Path.is_file

        def fake_is_file(path_obj: Path) -> bool:
            if path_obj.name == "run_report.py" and "reporting" in path_obj.parts:
                return False
            return real_is_file(path_obj)

        expected_init = support.ROOT / "src" / "scaldp" / "analysis" / "__init__.py"
        self.assertTrue(
            expected_init.is_file(), f"expected init missing at {expected_init}"
        )
        expected_sha256 = next(iter(generator_hashes([expected_init]).values()))[
            "sha256"
        ]

        with patch.object(Path, "is_file", fake_is_file):
            generator, helper_hashes = _generator_identity()

        self.assertEqual(
            generator,
            {
                "name": "analysis",
                "version": __version__,
                "entry_sha256": expected_sha256,
            },
        )
        self.assertEqual(
            generator["entry_sha256"],
            support.sha256_bytes(expected_init.read_bytes()),
        )
        self.assertIn("scaldp.analysis.runner", helper_hashes)
        self.assertTrue(all(k.startswith("scaldp.analysis") for k in helper_hashes))


class DirtyCheckoutTests(support.TempCase):
    def _scratch_repo(self) -> tuple[Path, str]:
        repo = self.tmp / "scratch-repo"
        shutil.copytree(
            support.ROOT / "src/scaldp", repo / "src/scaldp",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (repo / "scripts").mkdir()
        (repo / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
        (repo / "scripts" / "run_report.py").write_bytes(
            (support.ROOT / "scripts" / "run_report.py").read_bytes()
        )
        env = dict(
            os.environ,
            GIT_AUTHOR_NAME="test",
            GIT_AUTHOR_EMAIL="test@example.com",
            GIT_COMMITTER_NAME="test",
            GIT_COMMITTER_EMAIL="test@example.com",
            HOME=str(self.tmp),  # keep the host git config out of the probe
        )

        def git(*args: str) -> str:
            out = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, env=env
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            return out.stdout.strip()

        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "scratch runner copy")
        return repo, git("rev-parse", "HEAD")

    def _bundle_code_state(self, repo: Path) -> dict:
        run = self.tmp / "probe-run"
        if not run.exists():
            run.mkdir()
            (run / "action_cell.json").write_text(
                json.dumps(support.action_cell(support.G1_JOINTS, samples=0)) + "\n",
                encoding="utf-8",
            )
        manifest = support.write_manifest(
            self.tmp,
            [support.run_record(run, "probe-run", [support.action_source()])],
            name="dirty-selection.json",
        )
        script = repo / "scripts" / "run_report.py"
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--analysis",
                ANALYSIS,
                "--runs-json",
                str(manifest),
                "--output-dir",
                str(self.tmp / "dirty-out"),
            ],
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return support.load_json(self.tmp / "dirty-out" / "analyses.json")["code_state"]

    def test_clean_checkout_records_commit_and_version(self) -> None:
        repo, head = self._scratch_repo()
        state = self._bundle_code_state(repo)
        self.assertTrue(state["git_presence"])
        self.assertEqual(state["git_commit"], head)
        self.assertFalse(state["dirty"])
        self.assertEqual(state["version"], "1.0.0")

    def test_dirty_checkout_still_records_version_and_commit(self) -> None:
        repo, head = self._scratch_repo()
        registry = repo / "src" / "scaldp" / "analysis" / "registry.py"
        registry.write_text(registry.read_text() + "\n# local modification\n")
        state = self._bundle_code_state(repo)
        self.assertTrue(state["git_presence"])
        self.assertEqual(state["git_commit"], head)
        self.assertTrue(state["dirty"])
        self.assertEqual(state["version"], "1.0.0")


class ManifestHelperTests(support.TempCase):
    def _g1_folder(
        self,
        name: str = "run-a",
        *,
        with_config: bool = True,
        corrupt_eval: bool = False,
    ) -> Path:
        run = self.tmp / name
        run.mkdir(parents=True)
        (run / "evaluation_5000000.json").write_text(
            json.dumps(support.prefixed_eval_payload(5_000_000)) + "\n",
            encoding="utf-8",
        )
        (run / "monitor_current_15000000.json").write_text(
            json.dumps(support.monitor_payload(15_000_000)) + "\n", encoding="utf-8"
        )
        if corrupt_eval:
            (run / "evaluation_666.json").write_text("{broken", encoding="utf-8")
        support.write_trainer_out(
            run, [support.g1_trainer_row(t) for t in support.G1_TRANSITIONS]
        )
        if with_config:
            (run / "resolved_config.yaml").write_text(
                "task_id: Unitree-G1-Stairs\n"
                "algorithm_profile: canonical_reverse_base\n"
                "contract:\n"
                "  actor_observation_dim: 285\n"
                "  critic_observation_dim: 300\n"
                "  action_dim: 29\n",
                encoding="utf-8",
            )
        return run

    def test_fills_only_readable_fields_and_placeholders_the_rest(self) -> None:
        run = self._g1_folder()
        payload = build_manifest([run], self.tmp / "out" / "manifest.json")
        record = payload["runs"][0]
        self.assertEqual(record["schema_version"], "analysis-run/v1")
        self.assertEqual(record["id"], "run-a")
        self.assertEqual(record["run_dir"], str(run))
        self.assertEqual(record["env_profile"], "g1_velocity")  # from contract dims
        self.assertEqual(
            record["policy_profile"], "canonical_reverse_base"
        )  # from algorithm
        self.assertEqual(record["task_id"], "Unitree-G1-Stairs")
        self.assertEqual(record["label"], "<FILL: label>")  # unreadable: placeholder
        self.assertEqual(record["state"], "<FILL: state (live|terminal)>")
        kinds = {source["kind"] for source in record["sources"]}
        self.assertEqual(kinds, {"eval_json", "trainer_log"})
        schemas = {
            source["schema"]
            for source in record["sources"]
            if source["kind"] == "eval_json"
        }
        self.assertIn("prefixed_trudi_runner", schemas)
        self.assertIn("trudi_monitor_current", schemas)

    def test_unreadable_eval_json_is_not_guessed(self) -> None:
        run = self._g1_folder(corrupt_eval=True)
        payload = build_manifest([run], self.tmp / "out" / "manifest.json")
        paths = [source["path"] for source in payload["runs"][0]["sources"]]
        self.assertNotIn("evaluation_666.json", paths)

    def test_writes_one_manifest_outside_run_dirs_and_no_sidecars(self) -> None:
        run = self._g1_folder()
        before = support.hash_tree(run)
        out = self.tmp / "manifests"
        payload = build_manifest([run], out / "manifest.json")
        write_manifest(payload, out / "manifest.json")
        written = sorted(
            p.relative_to(self.tmp).as_posix() for p in out.rglob("*") if p.is_file()
        )
        self.assertEqual(written, ["manifests/manifest.json"])
        self.assertEqual(support.hash_tree(run), before)
        self.assertNotIn("analysis-inputs.json", [p.name for p in run.iterdir()])

    def test_refuses_output_inside_a_run_directory(self) -> None:
        run = self._g1_folder()
        with self.assertRaises(UnsafePathError) as ctx:
            build_manifest([run], run / "manifest.json")
        self.assertIn("inside run directory", str(ctx.exception))
        result = support.run_cli(
            "--init-manifest", run / "manifest.json", "--from-run-dir", run
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("inside run directory", result.stderr)
        self.assertFalse((run / "manifest.json").exists())

    def test_refuses_symlinked_and_missing_run_dirs(self) -> None:
        run = self._g1_folder()
        link = self.tmp / "run-link"
        link.symlink_to(run)
        with self.assertRaisesRegex(Exception, "symlink"):
            build_manifest([link], self.tmp / "m.json")
        with self.assertRaisesRegex(Exception, "does not exist"):
            build_manifest([self.tmp / "nope"], self.tmp / "m.json")

    def test_generated_manifest_validates_end_to_end(self) -> None:
        run = self._g1_folder()
        # the helper only declares what it can read (eval/monitor/trainer);
        # an action cell in the folder is never picked up
        (run / "action_cell.json").write_text(
            json.dumps(support.action_cell(support.G1_JOINTS, samples=0)) + "\n",
            encoding="utf-8",
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--init-manifest", self.tmp / "generated.json", "--from-run-dir", run
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = support.load_json(self.tmp / "generated.json")
        self.assertEqual(payload["schema_version"], "analysis-runs/v1")
        record = payload["runs"][0]
        self.assertEqual(
            {source["kind"] for source in record["sources"]},
            {"eval_json", "trainer_log"},
        )
        record["label"] = "Generated fixture"
        record["state"] = "terminal"
        record["sources"].append(support.action_source())
        support.write_manifest(
            self.tmp, [record], payload.get("input_roots"), name="filled.json"
        )
        selection = load_manifest(self.tmp / "filled.json")
        resolve_record(selection.runs[0], selection.input_roots)
        # and the filled manifest drives a real bundle (host-light analysis)
        result = support.run_cli(
            "--analysis",
            ANALYSIS,
            "--runs-json",
            self.tmp / "filled.json",
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_helper_scans_whole_log_for_jsonl(self) -> None:
        """The first metric line may sit behind hundreds of banner lines."""
        run = self.tmp / "late-banner"
        run.mkdir()
        rows = [support.g1_trainer_row(t) for t in support.G1_TRANSITIONS]
        banner = "".join("[preflight] banner\n" for _ in range(500))
        (run / "late.out").write_text(
            banner + "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        payload = build_manifest([run], self.tmp / "m.json")
        sources = payload["runs"][0]["sources"]
        self.assertEqual([s["id"] for s in sources], ["trainer-late"])
        self.assertEqual(sources[0]["kind"], "trainer_log")

    def test_ids_derived_from_directory_names_and_collisions_refused(self) -> None:
        # the id is the directory basename; two folders may not share one
        first = self.tmp / "a" / "shared-name"
        second = self.tmp / "b" / "shared-name"
        self._g1_folder(str(first))
        self._g1_folder(str(second))
        with self.assertRaisesRegex(Exception, "would collide"):
            build_manifest([first, second], self.tmp / "m.json")


if __name__ == "__main__":
    unittest.main()
