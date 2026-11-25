"""Tests for scripts/readout_gpu_scaling_test.py on a synthetic fixture.

The fixture carries the three cells: a healthy solo4096 with one evaluation to
exercise the exclusion rule, a packed cell whose r1 replica died after two
iterations, and a wide solo8192. Expected medians and peaks are computed from the
fixture here, not restated from the script.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import statistics
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO / "scripts" / "readout_gpu_scaling_test.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "readout_gpu_scaling_test", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def training_line(iteration: int, per_iteration: int, seconds: float) -> str:
    return json.dumps(
        {
            "iteration": iteration,
            "transitions": iteration * per_iteration,
            "seconds": seconds,
            "critic_boundary_fraction": 0.0,
        },
        sort_keys=True,
    )


def write_cells(tmp: Path) -> dict[str, Path]:
    per_4096 = 4096 * 128
    per_8192 = 8192 * 128

    solo_lines = [
        "===== TruDi GPU scaling test | terrain=stairs cell=solo4096 replicas=1 num_envs=4096 =====",
        training_line(1, per_4096, 60.0),
        training_line(2, per_4096, 60.0),
    ]
    solo_seconds = {
        1: 60.0,
        2: 60.0,
        3: 40.0,
        4: 41.0,
        5: 42.0,
        6: 43.0,
        7: 44.0,
        8: 45.0,
        9: 46.0,
        10: 47.0,
        11: 48.0,
        12: 49.0,
    }
    for iteration in range(3, 13):
        solo_lines.append(training_line(iteration, per_4096, solo_seconds[iteration]))
        if iteration == 10:
            # An evaluation report: JSON without "seconds", printed after the
            # iteration's own line.
            solo_lines.append(
                json.dumps(
                    {"fall_rate": 0.1, "episodes": 100, "transitions": 10 * per_4096},
                    sort_keys=True,
                )
            )
    solo_lines.append(
        "===== TruDi GPU scaling test | terrain=stairs cell=solo4096 exit=0 run_dirs=/workspace/logs/trudi/scaling/stairs-solo4096-r0-9_0 ====="
    )
    solo_log = tmp / "solo4096.out"
    solo_log.write_text("\n".join(solo_lines) + "\n", encoding="utf-8")

    r0_lines = [
        "trainer r0 start",
        training_line(1, per_4096, 80.0),
        training_line(2, per_4096, 80.0),
        training_line(3, per_4096, 80.0),
        training_line(4, per_4096, 81.0),
        training_line(5, per_4096, 82.0),
        training_line(6, per_4096, 83.0),
    ]
    r0_log = tmp / "trainer-r0.log"
    r0_log.write_text("\n".join(r0_lines) + "\n", encoding="utf-8")

    r1_lines = [
        training_line(1, per_4096, 70.0),
        training_line(2, per_4096, 70.0),
        "torch.cuda.OutOfMemoryError: CUDA out of memory",
    ]
    r1_log = tmp / "trainer-r1.log"
    r1_log.write_text("\n".join(r1_lines) + "\n", encoding="utf-8")

    packed_lines = [
        "===== TruDi GPU scaling test | terrain=stairs cell=packed2x4096 replicas=2 num_envs=4096 =====",
        "===== TruDi GPU scaling test | replica r0 exit=0 =====",
        "===== TruDi GPU scaling test | replica r1 exit=1 =====",
        "===== TruDi GPU scaling test | terrain=stairs cell=packed2x4096 exit=1 run_dirs=two =====",
    ]
    packed_log = tmp / "packed2x4096.out"
    packed_log.write_text("\n".join(packed_lines) + "\n", encoding="utf-8")

    wide_lines = [
        "===== TruDi GPU scaling test | terrain=stairs cell=solo8192 replicas=1 num_envs=8192 =====",
        training_line(1, per_8192, 90.0),
        training_line(2, per_8192, 90.0),
        training_line(3, per_8192, 95.0),
        training_line(4, per_8192, 95.0),
        "===== TruDi GPU scaling test | terrain=stairs cell=solo8192 exit=0 run_dirs=/workspace/logs/trudi/scaling/stairs-solo8192-r0-9_2 =====",
    ]
    wide_log = tmp / "solo8192.out"
    wide_log.write_text("\n".join(wide_lines) + "\n", encoding="utf-8")

    solo_sampler = tmp / "solo4096-gpusampler.log"
    solo_sampler.write_text(
        "\n".join(
            [
                "[gpu] 2026-09-15T21:00:00.000,94477,20000,62,410,700",
                "[gpu] 2026-09-15T21:00:00.000,94477,25000,70,400,700",
                "[gpu] 2026-09-15T21:00:05.000,94477,24000,61,405,700",
                "[gpu] 2026-09-15T21:00:05.000,94477,23000,60,400,700",
                "[gpu] 2026-09-15T21:00:10.000,94477,19500,58,398,700",
                "[gpu] 2026-09-15T21:00:10.000,94477,22500,59,402,700",
                "[app] 21:00:00 123,10000",
                "[app] 21:00:00 456,9000",
                "[app] 21:00:05 123,9500",
                "[app] 21:00:05 456,8500",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    packed_sampler = tmp / "packed-gpusampler.log"
    packed_sampler.write_text(
        "\n".join(
            [
                "[gpu] 2026-09-15T21:01:00.000,94477,40000,90,600,700",
                "[app] 21:01:00 123,19000",
                "[app] 21:01:00 456,19000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    wide_sampler = tmp / "wide-gpusampler.log"
    wide_sampler.write_text(
        "[gpu] 2026-09-15T21:02:00.000,94477,30000,75,500,700\n"
        "[app] 21:02:00 123,29000\n",
        encoding="utf-8",
    )
    return {
        "solo_log": solo_log,
        "packed_log": packed_log,
        "wide_log": wide_log,
        "r0": r0_log,
        "r1": r1_log,
        "solo_sampler": solo_sampler,
        "packed_sampler": packed_sampler,
        "wide_sampler": wide_sampler,
    }


class ReadoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.files = write_cells(tmp)
        self.out = tmp / "results.json"
        self.module = load_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_readout(self) -> tuple[int, str, dict]:
        stdout = io.StringIO()
        argv = [
            "--cell",
            f"solo4096={self.files['solo_log']}",
            "--cell",
            f"packed2x4096={self.files['packed_log']}",
            "--cell",
            f"solo8192={self.files['wide_log']}",
            "--sampler",
            f"solo4096={self.files['solo_sampler']}",
            "--sampler",
            f"packed2x4096={self.files['packed_sampler']}",
            "--sampler",
            f"solo8192={self.files['wide_sampler']}",
            "--replica-log",
            f"packed2x4096:0={self.files['r0']}",
            "--replica-log",
            f"packed2x4096:1={self.files['r1']}",
            "--out",
            str(self.out),
        ]
        with contextlib.redirect_stdout(stdout):
            code = self.module.main(argv)
        result = json.loads(self.out.read_text(encoding="utf-8"))
        return code, stdout.getvalue(), result

    def test_median_seconds_excludes_eval_and_warmup(self) -> None:
        _, _, result = self.run_readout()
        r0 = result["cells"]["solo4096"]["replicas"]["r0"]
        self.assertEqual(r0["iterations_reached"], 12)
        self.assertEqual(r0["eval_flagged"], [10])
        included = [3, 4, 5, 6, 7, 8, 9, 11, 12]
        self.assertEqual(r0["iterations_included"], len(included))
        expected = statistics.median(
            [40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 48.0, 49.0]
        )
        self.assertEqual(r0["median_seconds"], expected)

    def test_failed_replica_reported_and_sampler_peak_kept(self) -> None:
        code, stdout, result = self.run_readout()
        self.assertEqual(code, 1, msg="a failed replica must fail the readout")
        r1 = result["cells"]["packed2x4096"]["replicas"]["r1"]
        self.assertTrue(r1["failed"])
        self.assertEqual(r1["exit"], 1)
        self.assertEqual(r1["iterations_reached"], 2)
        self.assertIsNone(r1["median_seconds"])
        # The packed cell's sampler peak survives the failure.
        self.assertAlmostEqual(
            result["cells"]["packed2x4096"]["sampler"]["memory_peak_gib"], 40000 / 1024
        )

    def test_sampler_statistics_reduce_max_across_gpus(self) -> None:
        _, _, result = self.run_readout()
        sampler = result["cells"]["solo4096"]["sampler"]
        self.assertAlmostEqual(sampler["memory_peak_gib"], 25000 / 1024)
        self.assertAlmostEqual(sampler["memory_median_gib"], 24000 / 1024)
        self.assertEqual(sampler["util_median"], 61.0)
        self.assertEqual(sampler["util_p90"], 70.0)
        self.assertEqual(sampler["power_median_w"], 405.0)
        self.assertAlmostEqual(sampler["app_peak_gib"], 19000 / 1024)
        # Two [gpu] lines per sample: the max may be another job's device, so it is flagged.
        self.assertEqual(sampler["max_gpus_per_sample"], 2)
        self.assertTrue(sampler["gpu_ambiguous"])
        packed = result["cells"]["packed2x4096"]["sampler"]
        self.assertEqual(packed["max_gpus_per_sample"], 1)
        self.assertFalse(packed["gpu_ambiguous"])

    def test_ratios_against_solo4096(self) -> None:
        _, _, result = self.run_readout()
        wide = result["cells"]["solo8192"]["ratios_vs_solo4096"]
        self.assertAlmostEqual(wide["memory_peak"], 30000 / 25000)
        expected_seconds = 95.0 / statistics.median(
            [40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 48.0, 49.0]
        )
        self.assertAlmostEqual(wide["median_seconds"], expected_seconds)

    def test_baselines_and_table_reach_stdout(self) -> None:
        _, stdout, _ = self.run_readout()
        self.assertIn("## GPU scaling test — stairs", stdout)
        self.assertIn("## Baselines (fixed references, sources as stated)", stdout)
        for baseline in self.module.BASELINES:
            self.assertIn(baseline, stdout)

    def test_missing_cell_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            self.module.main(["--cell", "solo4096=x", "--sampler", "solo4096=x"])


if __name__ == "__main__":
    unittest.main()
