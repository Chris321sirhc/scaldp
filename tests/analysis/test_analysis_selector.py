"""Contract acceptance test 3: analysis-runs/v1 selector validation.

Covers: JSON-only manifests, the analysis-request recursion guard, duplicate
ids, missing fields, relative run_dir/input_roots against the manifest
parent, traversal escape, `..` inside the root, symlinked sources,
nonexistent run dirs, direct --run-dir sidecar round-trip, and the
missing-sidecar exit-2 message. Host-light: no numpy/matplotlib needed.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _analysis_support as support

from scaldp.analysis.errors import RequestError, UnsafePathError
from scaldp.analysis.selector import load_manifest, load_run_dir_sidecar, resolve_record


class SelectorValidationTests(support.TempCase):
    def _write_run(self, name: str = "run-a", *, payload: dict | None = None) -> Path:
        run = self.tmp / name
        run.mkdir(parents=True)
        (run / "evaluation_1000.json").write_text(
            json.dumps(support.g1_eval_payload(1000, episodes=4)) + "\n",
            encoding="utf-8",
        )
        if payload is None:
            payload = support.run_record(
                run, "run-a", [support.eval_source("evaluation_1000.json", "eval-1000")]
            )
        return run

    def _manifest(
        self,
        runs: list,
        *,
        name: str = "selection.json",
        input_roots: dict | None = None,
        raw: str | None = None,
    ) -> Path:
        if raw is not None:
            path = self.tmp / name
            path.write_text(raw, encoding="utf-8")
            return path
        return support.write_manifest(self.tmp, runs, input_roots, name=name)

    def test_json_only_manifest_rejects_yaml(self) -> None:
        run = self._write_run()
        record = support.run_record(
            run, "run-a", [support.eval_source("evaluation_1000.json", "eval-1000")]
        )
        raw = json.dumps({"schema_version": "analysis-runs/v1", "runs": [record]})
        # valid JSON, but a YAML-flavored document must still be JSON: a
        # YAML document (no JSON punctuation) is rejected by the parser.
        yaml_text = "schema_version: analysis-runs/v1\nruns: []\n"
        path = self._manifest([], raw=yaml_text)
        with self.assertRaises(RequestError) as ctx:
            load_manifest(path)
        self.assertIn("not valid JSON", str(ctx.exception))
        del raw  # the JSON form is exercised by every other test here

    def test_analysis_request_root_rejected_without_recursion(self) -> None:
        # the --runs-json FILE ITSELF is an analysis-request/v1 document:
        # the selector must refuse it instead of recursing into its nested
        # selector path
        request_doc = {
            "schema_version": "analysis-request/v1",
            "analyses": ["term_sizes"],
            "selector": {"kind": "runs_json", "path": "nested.json"},
            "output_dir": "out",
        }
        path = self._manifest([], raw=json.dumps(request_doc))
        with self.assertRaises(RequestError) as ctx:
            load_manifest(path)
        message = str(ctx.exception)
        self.assertIn("analysis-request/v1", message)
        self.assertIn("analysis-runs/v1", message)
        # the selector must not recurse into the nested selector path
        self.assertNotIn("nested.json is", message)

    def test_wrong_schema_version_rejected(self) -> None:
        run = self._write_run()
        record = support.run_record(
            run, "run-a", [support.eval_source("evaluation_1000.json", "eval-1000")]
        )
        record["schema_version"] = "analysis-runs/v2"
        with self.assertRaises(RequestError) as ctx:
            load_manifest(self._manifest([record]))
        self.assertIn("schema_version", str(ctx.exception))

    def test_duplicate_run_ids_rejected(self) -> None:
        run = self._write_run()
        record = support.run_record(
            run, "run-a", [support.eval_source("evaluation_1000.json", "eval-1000")]
        )
        with self.assertRaises(RequestError) as ctx:
            load_manifest(self._manifest([record, dict(record, run_dir=str(run))]))
        self.assertIn("duplicate run id", str(ctx.exception))

    def test_missing_required_field_names_the_field(self) -> None:
        run = self._write_run()
        record = support.run_record(
            run, "run-a", [support.eval_source("evaluation_1000.json", "eval-1000")]
        )
        del record["task_id"]
        with self.assertRaises(RequestError) as ctx:
            load_manifest(self._manifest([record]))
        self.assertIn("task_id", str(ctx.exception))

    def test_source_missing_required_fields_rejected(self) -> None:
        run = self._write_run()
        source = support.eval_source("evaluation_1000.json", "eval-1000")
        del source["schema"]
        record = support.run_record(run, "run-a", [source])
        with self.assertRaises(RequestError) as ctx:
            load_manifest(self._manifest([record]))
        self.assertIn("schema", str(ctx.exception))

    def test_unknown_source_kind_rejected(self) -> None:
        run = self._write_run()
        source = support.eval_source(
            "evaluation_1000.json", "eval-1000", schema="native_trudi_runner"
        )
        source["kind"] = "tensorboard_event"
        record = support.run_record(run, "run-a", [source])
        with self.assertRaises(RequestError) as ctx:
            load_manifest(self._manifest([record]))
        self.assertIn("unknown source kind", str(ctx.exception))

    def test_nonexistent_run_dir_rejected(self) -> None:
        record = support.run_record(
            self.tmp / "does-not-exist",
            "run-a",
            [support.eval_source("evaluation_1000.json", "eval-1000")],
        )
        with self.assertRaises(RequestError) as ctx:
            load_manifest(self._manifest([record]))
        self.assertIn("does not exist", str(ctx.exception))

    def test_relative_run_dir_resolves_against_manifest_parent(self) -> None:
        run = self._write_run()
        record = support.run_record(
            run, "run-a", [support.eval_source("evaluation_1000.json", "eval-1000")]
        )
        record["run_dir"] = "run-a"  # relative to the manifest parent
        path = support.write_manifest(self.tmp, [record])
        selection = load_manifest(path)
        self.assertEqual(selection.runs[0].run_dir, run.resolve())
        resolve_record(selection.runs[0], selection.input_roots)
        resolved = selection.runs[0].sources[0].resolved_path
        assert resolved is not None
        self.assertTrue(resolved.exists())

    def test_relative_input_roots_resolve_against_manifest_parent(self) -> None:
        run = self._write_run()
        outreach = self.tmp / "outreach"
        outreach.mkdir()
        (outreach / "evaluation_2000.json").write_text(
            json.dumps(support.g1_eval_payload(2000, episodes=4)) + "\n",
            encoding="utf-8",
        )
        source = support.eval_source(
            "evaluation_2000.json", "eval-external", input_root="outreach"
        )
        record = support.run_record(run, "run-a", [source])
        manifest = self.tmp / "manifests" / "selection.json"
        manifest.parent.mkdir()
        support.write_manifest(
            manifest.parent, [record], input_roots={"outreach": "../outreach"}
        )
        selection = load_manifest(manifest)
        self.assertEqual(selection.input_roots["outreach"], outreach.resolve())
        resolve_record(selection.runs[0], selection.input_roots)
        self.assertEqual(
            selection.runs[0].sources[0].resolved_path,
            (outreach / "evaluation_2000.json").resolve(),
        )

    def test_undeclared_input_root_rejected(self) -> None:
        run = self._write_run()
        source = support.eval_source(
            "evaluation_1000.json", "eval-x", input_root="mystery"
        )
        record = support.run_record(run, "run-a", [source])
        selection = load_manifest(self._manifest([record]))
        with self.assertRaises(RequestError) as ctx:
            resolve_record(selection.runs[0], selection.input_roots)
        self.assertIn("undeclared input_root", str(ctx.exception))

    def test_traversal_escape_rejected(self) -> None:
        run = self._write_run()
        # the run dir is <tmp>/run-a, so ../secret.json resolves to
        # <tmp>/secret.json — outside the declared root
        secret = self.tmp / "secret.json"
        secret.write_text("{}", encoding="utf-8")
        source = support.eval_source("../secret.json", "eval-escape")
        record = support.run_record(run, "run-a", [source])
        path = self._manifest([record])
        selection = load_manifest(path)
        with self.assertRaises(UnsafePathError) as ctx:
            resolve_record(selection.runs[0], selection.input_roots)
        self.assertIn("escapes its declared root", str(ctx.exception))

    def test_parent_syntax_allowed_inside_declared_root(self) -> None:
        run = self._write_run()
        (run / "sub").mkdir()
        source = support.eval_source("sub/../evaluation_1000.json", "eval-1000")
        record = support.run_record(run, "run-a", [source])
        selection = load_manifest(self._manifest([record]))
        resolve_record(selection.runs[0], selection.input_roots)
        self.assertEqual(
            selection.runs[0].sources[0].resolved_path,
            (run / "evaluation_1000.json").resolve(),
        )

    def test_symlinked_source_rejected(self) -> None:
        run = self._write_run()
        # a symlink that stays inside the run dir is rejected as a symlink
        link = run / "evaluation_link.json"
        link.symlink_to(run / "evaluation_1000.json")
        source = support.eval_source("evaluation_link.json", "eval-link")
        record = support.run_record(run, "run-a", [source])
        selection = load_manifest(self._manifest([record]))
        with self.assertRaises(UnsafePathError) as ctx:
            resolve_record(selection.runs[0], selection.input_roots)
        self.assertIn("symlink", str(ctx.exception))

    def test_symlink_escaping_the_root_is_rejected(self) -> None:
        run = self._write_run()
        outside = self.tmp / "outside.json"
        outside.write_text(
            json.dumps(support.g1_eval_payload(1000, episodes=4)), encoding="utf-8"
        )
        link = run / "evaluation_out.json"
        link.symlink_to(outside)
        source = support.eval_source("evaluation_out.json", "eval-out")
        record = support.run_record(run, "run-a", [source])
        selection = load_manifest(self._manifest([record]))
        with self.assertRaises(UnsafePathError) as ctx:
            resolve_record(selection.runs[0], selection.input_roots)
        # the declared path is rejected as a symlink before it is followed
        self.assertIn("symlink", str(ctx.exception))

    def test_wandb_remote_must_be_fully_qualified(self) -> None:
        run = self._write_run()
        source = support.wandb_source("cache/wb.json", remote="abc123")
        record = support.run_record(run, "run-a", [source])
        with self.assertRaises(RequestError) as ctx:
            load_manifest(self._manifest([record]))
        self.assertIn("fully qualified", str(ctx.exception))

    def test_direct_run_dir_sidecar_round_trip(self) -> None:
        run = self._write_run()
        (run / "action_cell.json").write_text(
            json.dumps(support.action_cell(support.G1_JOINTS)) + "\n", encoding="utf-8"
        )
        sidecar = {
            "schema_version": "analysis-run/v1",
            "id": "sidecar-run",
            "run_dir": str(run),
            "label": "Sidecar fixture",
            **support.G1_META,
            "sources": [support.action_source()],
        }
        (run / "analysis-inputs.json").write_text(
            json.dumps(sidecar) + "\n", encoding="utf-8"
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--run-dir",
            run,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        selected = support.load_json(out / "selected-runs.json")
        self.assertEqual(len(selected["runs"]), 1)
        normalized = selected["runs"][0]
        self.assertEqual(normalized["id"], "sidecar-run")
        self.assertEqual(normalized["run_dir"], str(run.resolve()))
        self.assertEqual(normalized["label"], "Sidecar fixture")
        self.assertEqual(normalized["sources"][0]["declared_path"], "action_cell.json")

    def test_direct_run_dir_sidecar_loads_via_python(self) -> None:
        run = self._write_run()
        sidecar = {
            "schema_version": "analysis-run/v1",
            "id": "sidecar-run",
            "run_dir": ".",
            "label": "Sidecar fixture",
            **support.G1_META,
            "sources": [support.eval_source("evaluation_1000.json", "eval-1000")],
        }
        (run / "analysis-inputs.json").write_text(
            json.dumps(sidecar) + "\n", encoding="utf-8"
        )
        record = load_run_dir_sidecar(run)
        self.assertEqual(record.run_id, "sidecar-run")
        self.assertEqual(record.run_dir, run.resolve())
        self.assertIsNone(record.manifest_path)

    def test_missing_sidecar_exit_2_names_the_manifest_route(self) -> None:
        run = self._write_run()
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis", "term_sizes", "--run-dir", run, "--output-dir", out
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("analysis-inputs.json", result.stderr)
        self.assertIn("analysis-runs/v1", result.stderr)
        self.assertFalse(out.exists())

    def test_malformed_sidecar_exit_2(self) -> None:
        run = self._write_run()
        (run / "analysis-inputs.json").write_text("{not json", encoding="utf-8")
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--run-dir",
            run,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("not valid JSON", result.stderr)

    def test_run_dir_and_runs_json_are_mutually_exclusive(self) -> None:
        run = self._write_run()
        record = support.run_record(
            run, "run-a", [support.eval_source("evaluation_1000.json", "eval-1000")]
        )
        manifest = support.write_manifest(self.tmp, [record])
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--run-dir",
            run,
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("provide exactly one of --run-dir", result.stderr)


if __name__ == "__main__":
    unittest.main()
