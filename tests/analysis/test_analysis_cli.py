"""Contract acceptance tests 2, 4, 19, and 23: entry points, list-analyses,
dry-run, exit codes, and the offline/default-path purity boundary.

Host-light: every test here runs on the plain interpreter (the fixture
analyses avoid figure rendering and numpy math).
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _analysis_support as support

from scaldp.analysis.request import AnalysisRequest, Options
from scaldp.analysis.runner import dry_run
from scaldp.analysis.selector import build_selection

FORBIDDEN_TOP_LEVEL_MODULES = (
    "wandb",
    "torch",
    "mjlab",
    "trudi",
    "pickle",
    "unitree_rl_mjlab",
    "karam_mjlab",
    "safe_rl",
    "action_distribution_probe",
    "action_angle_probe",
    "train_trudi_mjlab",
    "train_trudi_action_matching",
    "eval_trudi_mjlab",
    "train_safe_mjlab",
)

HOST_LIGHT_ANALYSIS = "action_distributions"


def _host_light_run(self: support.TempCase, name: str = "run-a") -> Path:
    """A complete fixture whose bundle needs no numpy/matplotlib: the action
    cell carries statistics but no samples, so no figure renders."""
    run = support.make_g1_run(self.tmp, name, samples=0)
    return support.write_manifest(
        self.tmp,
        [
            support.run_record(
                run, name, [support.action_source()], label=f"{name} fixture"
            )
        ],
    )


class EntryPointTests(support.TempCase):
    def test_cli_from_unrelated_cwd_with_absolute_paths(self) -> None:
        manifest = _host_light_run(self)
        elsewhere = self.tmp / "unrelated"
        elsewhere.mkdir()
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            HOST_LIGHT_ANALYSIS,
            "--runs-json",
            manifest,
            "--output-dir",
            out,
            cwd=elsewhere,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((out / "analyses.json").is_file())

    def test_python_entry_from_unrelated_cwd_with_absolute_paths(self) -> None:
        manifest = _host_light_run(self)
        elsewhere = self.tmp / "unrelated"
        elsewhere.mkdir()
        out = self.tmp / "out-py"
        probe = f"""
import importlib.util, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("run_report_entry", {str(support.SCRIPT)!r})
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

from scaldp.analysis.request import AnalysisRequest
from scaldp.analysis.selector import build_selection

selection = build_selection([], Path({str(manifest)!r}))
request = AnalysisRequest(
    analyses=[{HOST_LIGHT_ANALYSIS!r}],
    selector=selection,
    output_dir=Path({str(out)!r}),
)
result = module.build_analysis_bundle(request)
assert result.exit_code == 0, (result.exit_code, result.bundle)
assert (Path({str(out)!r}) / "analyses.json").is_file()
print("OK")
"""
        result = support.run_python(probe, cwd=elsewhere)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK", result.stdout)


class ListAnalysesTests(support.TempCase):
    def test_list_analyses_needs_no_inputs(self) -> None:
        result = support.run_cli("--list-analyses")
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads(result.stdout)
        self.assertEqual(record["schema_version"], "analysis-registry/v1")
        by_name = {entry["name"]: entry for entry in record["analyses"]}
        for name in (
            "reward_composition",
            "term_sizes",
            "eval_curves",
            "run_comparison",
            "action_distributions",
        ):
            self.assertIn(name, by_name)
            self.assertEqual(by_name[name]["version"], 1)
            self.assertTrue(by_name[name]["outputs"])
            self.assertTrue(by_name[name]["required_capabilities"])
        self.assertIn("g1_monitor_occupancy", by_name)  # retained, monitoring-only
        self.assertEqual(
            by_name["g1_monitor_occupancy"]["environment_profiles"], ["g1_velocity"]
        )

    def test_list_analyses_ignores_input_flags(self) -> None:
        # --list-analyses takes no inputs; the CLI must not demand a selector.
        result = support.run_cli("--list-analyses", "--run-dir", self.tmp / "missing")
        self.assertEqual(result.returncode, 0, result.stderr)


class DryRunTests(support.TempCase):
    def test_dry_run_validates_and_writes_nothing(self) -> None:
        run = support.make_g1_run(self.tmp)
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "g1-a", [support.trainer_source()])]
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
            "--dry-run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(out.exists())  # no output dir
        self.assertFalse((out.parent / "analysis-cache").exists())  # no cache
        self.assertEqual(list(out.parent.glob("analyses.json")), [])

    def test_dry_run_reports_needs_fetch_without_claiming_validation(self) -> None:
        run = self.tmp / "run"
        run.mkdir()
        cache_dir = self.tmp / "wb-cache"
        cache_dir.mkdir()  # exists, but empty
        source = support.wandb_source(
            "kd-missing.json", input_root="wb", remote="entity/project/runid"
        )
        manifest = support.write_manifest(
            self.tmp,
            [support.run_record(run, "wb-run", [source])],
            input_roots={"wb": str(cache_dir)},
        )
        selection = build_selection([], manifest)
        request = AnalysisRequest(
            analyses=["term_sizes"],
            selector=selection,
            output_dir=self.tmp / "out",
            options=Options(dry_run=True),
        )
        result = dry_run(request)
        self.assertEqual(result.exit_code, 1)
        self.assertTrue(result.needs_fetch)
        entry = result.needs_fetch[0]
        self.assertEqual(entry["run_id"], "wb-run")
        self.assertEqual(entry["source_id"], "wandb-metrics")
        self.assertFalse(entry["validated"])  # no validation claim
        self.assertEqual(entry["remote"], "entity/project/runid")
        self.assertTrue(result.bundle["dry_run"])
        self.assertFalse((self.tmp / "out").exists())
        self.assertEqual(list(cache_dir.iterdir()), [])  # nothing cached

    def test_cli_dry_run_prints_needs_fetch_and_exits_1(self) -> None:
        run = self.tmp / "run"
        run.mkdir()
        cache_dir = self.tmp / "wb-cache"
        cache_dir.mkdir()
        source = support.wandb_source(
            "kd-missing.json", input_root="wb", remote="e/p/r"
        )
        manifest = support.write_manifest(
            self.tmp,
            [support.run_record(run, "wb-run", [source])],
            input_roots={"wb": str(cache_dir)},
        )
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
            "--dry-run",
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("needs-fetch", result.stderr)
        self.assertIn("wb-run", result.stderr)
        self.assertFalse((self.tmp / "out").exists())


class ExitCodeTests(support.TempCase):
    def test_exit_0_complete_bundle(self) -> None:
        manifest = _host_light_run(self)
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            HOST_LIGHT_ANALYSIS,
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        bundle = support.load_json(out / "analyses.json")
        entry = bundle["analyses"][0]
        self.assertEqual(entry["status"], "available")
        self.assertTrue(all(a["status"] == "available" for a in entry["artifacts"]))

    def test_exit_1_when_required_analysis_unavailable(self) -> None:
        # term_sizes needs a trainer/wandb series; this run has only eval JSONs.
        run = self.tmp / "g1-eval-only"
        run.mkdir()
        for t in support.G1_TRANSITIONS:
            (run / f"evaluation_{t}.json").write_text(
                json.dumps(support.g1_eval_payload(t)) + "\n", encoding="utf-8"
            )
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "g1-eval-only",
                    [
                        support.eval_source(f"evaluation_{t}.json", f"eval-{t}")
                        for t in support.G1_TRANSITIONS
                    ],
                )
            ],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis", "term_sizes", "--runs-json", manifest, "--output-dir", out
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        bundle = support.load_json(out / "analyses.json")
        entry = bundle["analyses"][0]
        self.assertEqual(entry["status"], "unavailable")
        self.assertEqual(entry["reason"], "no run produced a training series")
        unavailable = [a for a in entry["artifacts"] if a["status"] == "unavailable"]
        self.assertTrue(unavailable)
        self.assertTrue(all(a["reason"] for a in unavailable))

    def test_exit_1_when_required_figure_unavailable(self) -> None:
        # eval JSONs without the curve fields: the table exists but the
        # required eval-curves PNG cannot be produced.
        run = self.tmp / "g1-sparse"
        run.mkdir()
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
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "g1-sparse",
                    [
                        support.eval_source(f"evaluation_{t}.json", f"eval-{t}")
                        for t in support.G1_TRANSITIONS
                    ],
                )
            ],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis", "eval_curves", "--runs-json", manifest, "--output-dir", out
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        bundle = support.load_json(out / "analyses.json")
        entry = bundle["analyses"][0]
        statuses = {
            (a["artifact_id"], a["media"]): a["status"] for a in entry["artifacts"]
        }
        self.assertEqual(statuses[("eval-curves", "json")], "available")
        self.assertEqual(statuses[("eval-curves", "png")], "unavailable")
        unavailable = [a for a in entry["artifacts"] if a["status"] == "unavailable"]
        self.assertTrue(all(a["reason"] for a in unavailable))

    def test_exit_2_on_corrupt_source_json(self) -> None:
        run = self.tmp / "g1-corrupt"
        run.mkdir()
        (run / "evaluation_5000000.json").write_text("{corrupt", encoding="utf-8")
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "g1-corrupt",
                    [support.eval_source("evaluation_5000000.json", "eval-bad")],
                )
            ],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis", "eval_curves", "--runs-json", manifest, "--output-dir", out
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("corrupt JSON", result.stderr)


class PurityTests(support.TempCase):
    def test_package_imports_no_simulator_trainer_checkpoint_pickle_or_wandb(
        self,
    ) -> None:
        probe = f"""
import json, sys
sys.path.insert(0, {str(support.ROOT)!r})
sys.path.insert(0, {str(support.ROOT / "src")!r})
import scaldp.analysis.runner          # noqa: F401
import scaldp.analysis.adapters        # noqa: F401
import scaldp.analysis.analyses        # noqa: F401
import scaldp.analysis.manifest_helper # noqa: F401
import scaldp.analysis.selector        # noqa: F401
import scaldp.analysis._cli            # noqa: F401
import scaldp.analysis.provenance      # noqa: F401
import scaldp.analysis.export          # noqa: F401
import scaldp.analysis.registry        # noqa: F401
import scaldp.analysis.request         # noqa: F401
import scaldp.analysis.figures         # noqa: F401
forbidden = {set(FORBIDDEN_TOP_LEVEL_MODULES)!r}
loaded = sorted(m for m in sys.modules if m.split(".")[0] in forbidden)
print(json.dumps(loaded))
"""
        elsewhere = self.tmp / "unrelated"
        elsewhere.mkdir()
        result = support.run_python(probe, cwd=elsewhere)
        self.assertEqual(result.returncode, 0, result.stderr)
        loaded = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(loaded, [], "analysis package imported forbidden modules")
        # and the lazy-optional claim: no numpy/matplotlib at import time either
        probe_np = probe.replace(
            "forbidden = ",
            "forbidden = {'numpy', 'matplotlib'} | ",
        )
        result = support.run_python(probe_np, cwd=elsewhere)
        self.assertEqual(result.returncode, 0, result.stderr)
        loaded = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(
            loaded, [], "analysis package eagerly imported optional dependencies"
        )

    def test_dry_run_bundle_makes_no_network_calls(self) -> None:
        run = self.tmp / "run"
        run.mkdir()
        support.write_trainer_out(
            run, [support.g1_trainer_row(t) for t in support.G1_TRANSITIONS]
        )
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "g1-a", [support.trainer_source()])]
        )
        out = self.tmp / "out"
        probe = f"""
import socket, sys
import importlib.util

def _blocked(*args, **kwargs):
    raise AssertionError("network access attempted")

socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked
socket.gethostbyname = _blocked

spec = importlib.util.spec_from_file_location("run_report_entry", {str(support.SCRIPT)!r})
assert spec is not None and spec.loader is not None
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
rc = m.main([
    "--analysis", "term_sizes", "--dry-run",
    "--runs-json", {str(manifest)!r},
    "--output-dir", {str(out)!r},
])
assert rc == 0, rc
print("OK")
"""
        result = support.run_python(probe)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK", result.stdout)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
