"""F0 runner mode: a run-table request runs a probe analysis end to end on
the synthetic table; mixed, doubled and v1 requests are refused."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scaldp.analysis import registry
from scaldp.analysis.analyses import RUNNERS
from scaldp.analysis.analyses.base import AnalysisOutput, TableArtifact, table_payload
from scaldp.analysis.errors import RequestError
from scaldp.analysis.registry import AnalysisSpec, ArtifactSpec
from scaldp.analysis.request import AnalysisRequest, RunTableInput
from scaldp.analysis.results import synthetic
from scaldp.analysis.results.schema import GROUP_KEYS, parse_scope, read_yaml
from scaldp.analysis.results.table import corrected_evals, group_frame, scoped, table_inputs
from scaldp.analysis.runner import build_analysis_bundle
from scaldp.analysis.selector import Selection
from scaldp.reporting.results import Bundle

from .conftest import scope_module

PROBE = "results_probe"


def probe(ctx):
    """Test-only analysis: final corrected native-return cells per group."""
    st = scoped(ctx)
    evals = corrected_evals(st)
    runs = st.runs.loc[st.runs["cohort"].isin(st.scope.cohorts)]
    rows = []
    for key, group in group_frame(runs):
        ids = set(group["run_id"])
        cells = evals.loc[
            evals["run_id"].isin(ids)
            & (evals["metric"] == "task_return_v1")
            & (evals["condition"] == st.scope.headline_condition)
        ]
        rows.append({**dict(zip(GROUP_KEYS, key)), "runs": len(ids), "cells": len(cells),
                     "scope_id": st.scope.scope_id})
    payload = table_payload(ctx=ctx, analysis=PROBE, run_id=None, frames=[], inputs=table_inputs(st),
                            metadata={"dropped": len(evals.attrs["uncorrected_dropped"])})
    return AnalysisOutput(analysis=PROBE, tables=[TableArtifact("probe", payload, rows)])


class RunTableRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        scope_cm = scope_module()
        scope_cm.__enter__()
        self.addCleanup(scope_cm.__exit__, None, None, None)
        registry.REGISTRY[PROBE] = AnalysisSpec(
            name=PROBE,
            version=1,
            required_capabilities=("run_table",),
            optional_capabilities=(),
            environment_profiles=("go2_depth_velocity_v2",),
            parameters={},
            outputs=(
                ArtifactSpec("probe", "json", "analysis-metrics/v1", True, "evaluation"),
                ArtifactSpec("probe", "csv", None, True, "evaluation"),
            ),
            evidence_role="evaluation",
        )
        RUNNERS[PROBE] = probe
        self.addCleanup(registry.REGISTRY.pop, PROBE, None)
        self.addCleanup(RUNNERS.pop, PROBE, None)

    def _request(self, analyses=(PROBE,), table=None, **kwargs) -> AnalysisRequest:
        if table is None:
            path, sha, scope = synthetic.write_synthetic(self.root / "table")
            table = RunTableInput(path, sha, scope)
        return AnalysisRequest(analyses=list(analyses), selector=kwargs.pop("selector", None),
                               output_dir=self.root / "out", run_table=table, **kwargs)

    def test_probe_runs_through_the_bundle(self) -> None:
        result = build_analysis_bundle(self._request())
        self.assertEqual(result.exit_code, 0, result.bundle.get("warnings"))
        out = result.output_dir
        with next(out.rglob("*-probe.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 11)  # 10 student × arm × λ groups + blind
        blind = [r for r in rows if r["inputs_ablation"] == "blind"]
        self.assertEqual([(r["runs"], r["cells"]) for r in blind], [("1", "4")])
        gap = next(r for r in rows if (r["student"], r["arm"], r["lambda"]) == ("trudi", "kd", "0.005")
                   and r["inputs_ablation"] == "none")
        # 3 runs × 2 checkpoints × 2 rows = 12 mixed cells, minus the 2 uncorrected ones.
        self.assertEqual((gap["runs"], gap["cells"]), ("3", "10"))
        record = json.loads((out / "analyses.json").read_text())
        self.assertEqual(record["analyses"][0]["status"], "available")
        self.assertEqual(record["analyses"][0]["metadata"], {})
        selected = json.loads((out / "selected-runs.json").read_text())
        self.assertEqual(len(selected["runs"]), 33)
        body = json.loads(next(out.rglob("*-probe.json")).read_text())
        roles = [item.get("role") for item in body["provenance"]["inputs"]]
        self.assertEqual(roles, ["run-table", "scope"])
        self.assertEqual(body["metadata"]["dropped"], 2)

    def test_analysis_metadata_survives_bundle_serialization(self) -> None:
        metadata = {
            "hypotheses": [{"id": "H1", "wording": "KD improves performance."}],
            "verdict_rule": {"interval": ["ci95_low", "ci95_high"]},
            "declared": True,
        }

        def metadata_probe(ctx):
            output = probe(ctx)
            output.metadata = metadata
            return output

        RUNNERS[PROBE] = metadata_probe
        result = build_analysis_bundle(self._request())
        self.assertEqual(result.exit_code, 0, result.bundle.get("warnings"))
        record = json.loads((result.output_dir / "analyses.json").read_text())
        self.assertEqual(record["analyses"][0]["metadata"], metadata)
        self.assertEqual(result.bundle["analyses"][0]["metadata"], metadata)

    def test_gzip_table_round_trips_and_has_stable_hash(self) -> None:
        def gzip_probe(ctx):
            output = probe(ctx)
            output.tables[0].csv_compression = "gzip"
            return output

        RUNNERS[PROBE] = gzip_probe
        request = self._request()
        first = build_analysis_bundle(request)
        self.assertEqual(first.exit_code, 0, first.bundle.get("warnings"))
        first_record = next(
            item for item in first.bundle["artifacts"]
            if item["analysis"] == PROBE and item["media"] == "csv"
        )
        self.assertTrue(first_record["relative_path"].endswith("-probe.csv.gz"))
        first_path = first.output_dir / first_record["relative_path"]
        compressed = first_path.read_bytes()
        self.assertEqual(compressed[4:8], b"\0\0\0\0")  # gzip mtime
        self.assertEqual(compressed[3] & 0x08, 0)  # no original filename field
        with gzip.open(first_path, "rt", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 11)
        scope = parse_scope(read_yaml(request.run_table.scope), "0" * 64)
        loaded = Bundle.load(first.output_dir, scope)
        self.assertEqual(len(loaded.table(PROBE, "probe")), 11)
        first_sha = hashlib.sha256(first_path.read_bytes()).hexdigest()
        self.assertEqual(first_record["sha256"], first_sha)

        request.output_dir = self.root / "out-second"
        second = build_analysis_bundle(request)
        second_record = next(
            item for item in second.bundle["artifacts"]
            if item["analysis"] == PROBE and item["media"] == "csv"
        )
        second_path = second.output_dir / second_record["relative_path"]
        self.assertEqual(second_record["sha256"], first_sha)
        self.assertEqual(second_path.read_bytes(), first_path.read_bytes())

    def test_unknown_csv_compression_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported CSV compression"):
            TableArtifact("probe", {}, [], csv_compression="brotli")

    def test_request_hash_follows_table_hash(self) -> None:
        first = build_analysis_bundle(self._request()).bundle["request_hash"]
        frames = synthetic.synthetic_frames()
        frames["evals"].loc[0, "value"] += 1.0
        path, sha, scope = synthetic.write_synthetic(self.root / "changed", frames=frames)
        second = build_analysis_bundle(self._request(table=RunTableInput(path, sha, scope))).bundle["request_hash"]
        self.assertNotEqual(first, second)

    def test_mixed_request_refused(self) -> None:
        with self.assertRaisesRegex(RequestError, "only run-table analyses"):
            self._request(analyses=(PROBE, "managed_grid_tables")).validate()

    def test_selection_request_naming_results_refused(self) -> None:
        request = AnalysisRequest(analyses=[PROBE], selector=Selection(runs=[]), output_dir=self.root / "o")
        with self.assertRaisesRegex(RequestError, "need a run-table request"):
            request.validate()

    def test_selector_and_table_refused(self) -> None:
        with self.assertRaisesRegex(RequestError, "not both"):
            self._request(selector=Selection(runs=[])).validate()

    def test_v1_pickle_refused(self) -> None:
        frames = synthetic.synthetic_frames()
        for frame in frames.values():
            frame.attrs["schema_version"] = "run-table/v1"
        path, sha, scope = synthetic.write_synthetic(self.root / "v1", frames=frames)
        with self.assertRaisesRegex(RequestError, "run-table/v2"):
            build_analysis_bundle(self._request(table=RunTableInput(path, sha, scope)))
        self.assertFalse((self.root / "out").exists())

    def test_hash_mismatch_refused(self) -> None:
        path, _, scope = synthetic.write_synthetic(self.root / "table")
        with self.assertRaisesRegex(RequestError, "does not match"):
            build_analysis_bundle(self._request(table=RunTableInput(path, "0" * 64, scope)))

    def test_declared_not_implemented_is_a_request_error(self) -> None:
        from importlib.util import find_spec

        if find_spec("scaldp.analysis.analyses.results_final_rows") is not None:
            self.skipTest("results_final_rows has landed")
        with self.assertRaisesRegex(RequestError, "declared, not implemented"):
            build_analysis_bundle(self._request(analyses=("results_final_rows",)))


if __name__ == "__main__":
    unittest.main()
