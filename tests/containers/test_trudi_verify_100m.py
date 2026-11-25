"""Behavioral tests for containers/kit-trudi-verify-100m.py.

The verifier runs as a subprocess against a fixture run dir, so these tests cover
the real script, not a copy of its logic. Two contract tiers are exercised:

- Terminal artifacts (terminal-step evaluation JSON(s), terminal monitor_current
  JSON, terminal clip) must exist and carry the exact terminal transition count,
  whatever the gap knobs say.
- Interior counts are a floor: a type may miss up to VERIFY_*_MAX_GAP slots
  (default 0 = the historical exact-count strictness), and every accepted gap is
  itemized in stdout with its transition slot and the knob that allowed it. With
  VERIFY_LEG_END_TRANSITIONS, that budget applies independently to each leg; the
  grid and cadence stay unchanged, and every boundary artifact is mandatory.

imageio is stubbed on PYTHONPATH: the host running these tests has no imageio and
no ffmpeg, and the decode contract is exercised on the cluster where the container
ships both. The stub only satisfies the import and the reader protocol; every
check under test here is verifier logic.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERIFIER = ROOT / "containers/kit-trudi-verify-100m.py"

# Small campaign shape with interior slots: 40 iterations -> ACTUAL 20,971,520.
# Cadence model at the 5M/10M/every-2nd-eval contract:
#   evaluations: 5242880, 10485760, 15204352, 20447232 + terminal 20971520 (5)
#   monitors:    10485760, 20447232 + terminal 20971520 (3)
#   clips:       10485760, 20447232 + terminal 20971520 (3)
ITERATIONS = 40
ACTUAL = ITERATIONS * 4096 * 128
BASE_ENV = {
    "VERIFY_ITERATIONS": str(ITERATIONS),
    "VERIFY_TARGET": "20000000",
    "VERIFY_EVAL_COUNT": "5",
    "VERIFY_MONITOR_COUNT": "3",
    "VERIFY_CLIP_COUNT": "3",
}

# Minimal imageio.v2 stand-in: readable metadata, one non-empty frame, some frames.
IMAGEIO_STUB_V2 = """
class _StubFrame:
    size = 16  # ndarray.size is an int, and the verifier compares it to 0


class _StubReader:
    def get_meta_data(self):
        return {"extension": "mp4"}

    def get_data(self, index):
        return _StubFrame()

    def count_frames(self):
        return 2

    def close(self):
        pass


def get_reader(path, **kwargs):
    return _StubReader()
"""

# The 100M campaign shape (a 10-eval grid): 191 iterations, ACTUAL 100,139,008.
# The verifier's cadence model puts interior evaluations at the first
# rollout-grid multiple at or after each 5M boundary and the terminal at ACTUAL;
# clips sit on every second interior evaluation plus the terminal clip, which
# the model carries unconditionally (terminal artifacts stay exact).
CAMPAIGN_ITERATIONS = 191
CAMPAIGN_ACTUAL = CAMPAIGN_ITERATIONS * 4096 * 128
CAMPAIGN_ENV = {
    "VERIFY_ITERATIONS": str(CAMPAIGN_ITERATIONS),
    "VERIFY_TARGET": "100000000",
    "VERIFY_EVAL_COUNT": "10",
    "VERIFY_MONITOR_COUNT": "1",
    "VERIFY_CLIP_COUNT": "5",
}
CAMPAIGN_EVAL_SLOTS = (
    5_242_880,
    10_485_760,
    15_204_352,
    20_447_232,
    25_165_824,
    30_408_704,
    35_127_296,
    40_370_176,
    45_088_768,
)
CAMPAIGN_CLIP_SLOTS = (10_485_760, 20_447_232, 30_408_704, 40_370_176)
FOURTH_EVAL_SLOT = 20_447_232
BOUNDARY = 10_485_760

# The 6817228 smoke shape: resumed at iteration 382 for ten smoke iterations, so
# ACTUAL is 205,520,896 and ACTUAL // 5M = 41 -- an odd terminal index. Parity
# thinning the terminal slot dropped it from the clip model, the model yielded 4
# against VERIFY_CLIP_COUNT=5, and the gate hard-failed before any file check
# while all five on-disk clips were complete and the one lost evaluation sat
# inside VERIFY_EVAL_MAX_GAP.
SMOKE_ITERATIONS = 392
SMOKE_ACTUAL = SMOKE_ITERATIONS * 4096 * 128
SMOKE_ENV = {
    "VERIFY_ITERATIONS": str(SMOKE_ITERATIONS),
    "VERIFY_TARGET": "205500000",
    "VERIFY_EVAL_COUNT": "10",
    "VERIFY_MONITOR_COUNT": "1",
    "VERIFY_CLIP_COUNT": "5",
}


def build_grid_run_dir(root: Path, actual: int, target: int) -> Path:
    """A complete run dir on the verifier's cadence grid at a 10-eval shape.

    Nine interior evaluations at the 5M-boundary slots, the terminal evaluation
    and monitor at ACTUAL, and five clips: the four even-parity interior slots
    plus the terminal clip.
    """
    run = root / "run"
    (run / "videos").mkdir(parents=True)
    (run / "run_complete.json").write_text(
        json.dumps(
            {
                "schema_version": "trudi-run-complete/v1",
                "target_transitions": target,
                "actual_transitions": actual,
                "final_checkpoint": str(run / "model_final.pt"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "model_final.pt").write_bytes(b"checkpoint-bytes")
    for slot in CAMPAIGN_EVAL_SLOTS:
        (run / f"evaluation_{slot}.json").write_text("{}\n", encoding="utf-8")
    (run / f"evaluation_{actual}.json").write_text(
        json.dumps(
            {
                "play_headline/transitions": actual,
                "training_bridge/transitions": actual,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run / f"monitor_current_{actual}.json").write_text(
        json.dumps({"transitions": actual}) + "\n", encoding="utf-8"
    )
    for slot in CAMPAIGN_CLIP_SLOTS + (actual,):
        (run / "videos" / f"clip_{slot}.mp4").write_bytes(b"stub-mp4-bytes")
        (run / "videos" / f"clip_{slot}.metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": "trudi-training-current-clip/v1",
                    "role": "training-current",
                    "transition": slot,
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return run


def build_run_dir(root: Path) -> Path:
    """A complete, exact run dir at the small campaign shape."""
    run = root / "run"
    (run / "videos").mkdir(parents=True)
    (run / "run_complete.json").write_text(
        json.dumps(
            {
                "schema_version": "trudi-run-complete/v1",
                "target_transitions": int(BASE_ENV["VERIFY_TARGET"]),
                "actual_transitions": ACTUAL,
                "final_checkpoint": str(run / "model_final.pt"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "model_final.pt").write_bytes(b"checkpoint-bytes")
    for slot in (5_242_880, BOUNDARY, 15_204_352, 20_447_232):
        payload = (
            {
                "play_headline/transitions": slot,
                "training_bridge/transitions": slot,
            }
            if slot in (BOUNDARY, 20_447_232)
            else {}
        )
        (run / f"evaluation_{slot}.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
    (run / f"evaluation_{ACTUAL}.json").write_text(
        json.dumps(
            {
                "play_headline/transitions": ACTUAL,
                "training_bridge/transitions": ACTUAL,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    for slot in (BOUNDARY, 20_447_232):
        payload = {"transitions": slot} if slot in (BOUNDARY, 20_447_232) else {}
        (run / f"monitor_current_{slot}.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
    (run / f"monitor_current_{ACTUAL}.json").write_text(
        json.dumps({"transitions": ACTUAL}) + "\n", encoding="utf-8"
    )
    for slot in (10_485_760, 20_447_232, ACTUAL):
        (run / "videos" / f"clip_{slot}.mp4").write_bytes(b"stub-mp4-bytes")
        (run / "videos" / f"clip_{slot}.metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": "trudi-training-current-clip/v1",
                    "role": "training-current",
                    "transition": slot,
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return run


class KitTrudiVerify100MTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory()
        stub = Path(cls._temp.name) / "stub"
        (stub / "imageio").mkdir(parents=True)
        (stub / "imageio" / "__init__.py").write_text("", encoding="utf-8")
        (stub / "imageio" / "v2.py").write_text(IMAGEIO_STUB_V2, encoding="utf-8")
        cls.stub_dir = stub

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def run_verifier(
        self, run: Path, **env_overrides: int | str
    ) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if not k.startswith("VERIFY_")}
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(self.stub_dir), env.get("PYTHONPATH", "")) if part
        )
        env.update(BASE_ENV)
        env.update({k: str(v) for k, v in env_overrides.items()})
        return subprocess.run(
            [sys.executable, str(VERIFIER), str(run)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )

    def make_run_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(dir=self._temp.name))
        return build_run_dir(root)

    def make_grid_run_dir(self, actual: int, target: int) -> Path:
        root = Path(tempfile.mkdtemp(dir=self._temp.name))
        return build_grid_run_dir(root, actual, target)

    def test_exact_complete_run_passes_with_default_zero_gaps(self) -> None:
        proc = self.run_verifier(self.make_run_dir())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("completion verifier: PASS", proc.stdout)

    def test_v2_completion_marker_passes_the_marker_checks(self) -> None:
        # AZ WP2 added trudi-run-complete/v2 (identity + evidence counts). The
        # verifier reads the same three facts from either schema and stays green.
        run = self.make_run_dir()
        marker = json.loads((run / "run_complete.json").read_text(encoding="utf-8"))
        marker.update(
            {
                "schema_version": "trudi-run-complete/v2",
                "algorithm": "ctrudi",
                "wandb_run_id": "h8otkead",
                "wandb_project": "mjlab",
                "slurm_job_id": "7203987",
                "slurm_array_task_id": "0",
                "source_commit": "aa0f912",
                "resolved_config_sha256": "0" * 64,
                "evaluations_expected": 5,
                "evaluations_written": 5,
                "clips_written": 3,
            }
        )
        (run / "run_complete.json").write_text(
            json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        proc = self.run_verifier(run)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("completion verifier: PASS", proc.stdout)

    def test_unknown_completion_marker_schema_fails(self) -> None:
        run = self.make_run_dir()
        marker = json.loads((run / "run_complete.json").read_text(encoding="utf-8"))
        marker["schema_version"] = "trudi-run-complete/v9"
        (run / "run_complete.json").write_text(
            json.dumps(marker) + "\n", encoding="utf-8"
        )
        proc = self.run_verifier(run)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("trudi-run-complete/v1 or v2", proc.stdout + proc.stderr)
        self.assertNotIn("accepted gap", proc.stdout)

    def test_one_missing_interior_eval_passes_only_within_gap_knob(self) -> None:
        run = self.make_run_dir()
        (run / "evaluation_15204352.json").unlink()
        strict = self.run_verifier(run)
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn("15204352", strict.stderr)

        allowed = self.run_verifier(run, VERIFY_EVAL_MAX_GAP=1)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertIn("evaluation_", allowed.stdout)
        self.assertIn("15204352", allowed.stdout)
        self.assertIn("VERIFY_EVAL_MAX_GAP=1", allowed.stdout)
        self.assertIn("completion verifier: PASS", allowed.stdout)

    def test_missing_terminal_artifact_fails_regardless_of_gap_knobs(self) -> None:
        knobs = dict(
            VERIFY_EVAL_MAX_GAP=5, VERIFY_MONITOR_MAX_GAP=5, VERIFY_CLIP_MAX_GAP=5
        )
        run = self.make_run_dir()
        (run / f"evaluation_{ACTUAL}.json").unlink()
        proc = self.run_verifier(run, **knobs)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing artifact", proc.stderr)

        run = self.make_run_dir()
        (run / f"monitor_current_{ACTUAL}.json").unlink()
        proc = self.run_verifier(run, **knobs)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing artifact", proc.stderr)

        run = self.make_run_dir()
        (run / "videos" / f"clip_{ACTUAL}.mp4").unlink()
        proc = self.run_verifier(run, **knobs)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing artifact", proc.stderr)

    def test_two_missing_interior_evals_fail_with_max_gap_one(self) -> None:
        run = self.make_run_dir()
        (run / "evaluation_5242880.json").unlink()
        (run / "evaluation_15204352.json").unlink()
        proc = self.run_verifier(run, VERIFY_EVAL_MAX_GAP=1)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing 2 of 5", proc.stderr)
        self.assertIn("5242880", proc.stderr)
        self.assertIn("15204352", proc.stderr)

    def test_one_missing_eval_per_leg_passes_with_per_leg_gap_budget(self) -> None:
        """A resumed run gets one bounded gap on each side of its boundary."""
        run = self.make_run_dir()
        (run / "evaluation_5242880.json").unlink()
        (run / "evaluation_15204352.json").unlink()
        proc = self.run_verifier(
            run,
            VERIFY_LEG_END_TRANSITIONS=BOUNDARY,
            VERIFY_EVAL_MAX_GAP=1,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("5242880", proc.stdout)
        self.assertIn("15204352", proc.stdout)
        self.assertIn("leg 1", proc.stdout)
        self.assertIn("leg 2", proc.stdout)
        self.assertIn("completion verifier: PASS", proc.stdout)

    def test_multiple_boundaries_partition_gap_budgets(self) -> None:
        run = self.make_run_dir()
        (run / "evaluation_5242880.json").unlink()
        (run / "evaluation_15204352.json").unlink()
        proc = self.run_verifier(
            run,
            VERIFY_LEG_END_TRANSITIONS=f"{BOUNDARY},20447232",
            VERIFY_EVAL_MAX_GAP=1,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("leg 1", proc.stdout)
        self.assertIn("leg 2", proc.stdout)

    def test_two_missing_on_one_leg_still_fail_with_max_gap_one(self) -> None:
        run = self.make_run_dir()
        for slot in (15_204_352, 20_447_232):
            (run / f"evaluation_{slot}.json").unlink()
        proc = self.run_verifier(
            run,
            VERIFY_LEG_END_TRANSITIONS=BOUNDARY,
            VERIFY_EVAL_MAX_GAP=1,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing 2 of 3 evaluation_ leg 2 slots", proc.stderr)
        self.assertIn("15204352", proc.stderr)
        self.assertIn("20447232", proc.stderr)

    def test_missing_boundary_eval_fails_despite_large_gap_budget(self) -> None:
        run = self.make_run_dir()
        (run / f"evaluation_{BOUNDARY}.json").unlink()
        proc = self.run_verifier(
            run,
            VERIFY_LEG_END_TRANSITIONS=BOUNDARY,
            VERIFY_EVAL_MAX_GAP=99,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing artifact", proc.stderr)

    def test_off_cadence_leg_boundary_is_forced_into_each_enabled_grid(self) -> None:
        boundary = 15_728_640
        run = self.make_run_dir()
        (run / f"evaluation_{boundary}.json").write_text(
            json.dumps(
                {
                    "play_headline/transitions": boundary,
                    "training_bridge/transitions": boundary,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run / f"monitor_current_{boundary}.json").write_text(
            json.dumps({"transitions": boundary}) + "\n", encoding="utf-8"
        )
        clip = run / "videos" / f"clip_{boundary}.mp4"
        clip.write_bytes(b"stub-mp4-bytes")
        clip.with_suffix(".metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": "trudi-training-current-clip/v1",
                    "role": "training-current",
                    "transition": boundary,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        proc = self.run_verifier(
            run,
            VERIFY_EVAL_COUNT=6,
            VERIFY_MONITOR_COUNT=4,
            VERIFY_CLIP_COUNT=4,
            VERIFY_LEG_END_TRANSITIONS=boundary,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("completion verifier: PASS", proc.stdout)

    def test_unaligned_leg_boundary_fails_closed(self) -> None:
        proc = self.run_verifier(
            self.make_run_dir(),
            VERIFY_LEG_END_TRANSITIONS=BOUNDARY + 1,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("must align", proc.stderr)

    def test_leg_boundary_list_rejects_malformed_orderedness_and_range(self) -> None:
        for value, message in (
            (",10485760", "empty item"),
            ("10485760,", "empty item"),
            ("not-an-integer", "comma-separated list of integers"),
            ("10485760,10485760", "duplicates"),
            ("15204352,10485760", "strictly increasing"),
            ("0", "START (0) < boundary"),
            (str(ACTUAL), "START (0) < boundary"),
        ):
            with self.subTest(value=value):
                proc = self.run_verifier(
                    self.make_run_dir(), VERIFY_LEG_END_TRANSITIONS=value
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(message, proc.stderr)

    def test_leg_boundary_before_start_fails_closed(self) -> None:
        proc = self.run_verifier(
            self.make_run_dir(),
            VERIFY_LEG_END_TRANSITIONS=0,
            VERIFY_START_TRANSITIONS=1,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("START (1) < boundary", proc.stderr)

    def test_boundary_eval_monitor_clip_records_require_terminal_identity(self) -> None:
        run = self.make_run_dir()
        (run / f"evaluation_{BOUNDARY}.json").write_text(
            json.dumps(
                {
                    "play_headline/transitions": BOUNDARY,
                    "training_bridge/transitions": BOUNDARY - 1,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        proc = self.run_verifier(
            run,
            VERIFY_LEG_END_TRANSITIONS=BOUNDARY,
            VERIFY_EVAL_MAX_GAP=99,
            VERIFY_MONITOR_MAX_GAP=99,
            VERIFY_CLIP_MAX_GAP=99,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("leg boundary transition mismatch", proc.stderr)

        run = self.make_run_dir()
        (run / f"monitor_current_{BOUNDARY}.json").write_text(
            json.dumps({"transitions": BOUNDARY - 1}) + "\n", encoding="utf-8"
        )
        proc = self.run_verifier(
            run,
            VERIFY_LEG_END_TRANSITIONS=BOUNDARY,
            VERIFY_EVAL_MAX_GAP=99,
            VERIFY_MONITOR_MAX_GAP=99,
            VERIFY_CLIP_MAX_GAP=99,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("leg boundary transition mismatch", proc.stderr)

        run = self.make_run_dir()
        (run / "videos" / f"clip_{BOUNDARY}.metadata.json").unlink()
        proc = self.run_verifier(
            run,
            VERIFY_LEG_END_TRANSITIONS=BOUNDARY,
            VERIFY_EVAL_MAX_GAP=99,
            VERIFY_MONITOR_MAX_GAP=99,
            VERIFY_CLIP_MAX_GAP=99,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing artifact", proc.stderr)

    def test_off_grid_artifact_fails_even_within_tolerance(self) -> None:
        run = self.make_run_dir()
        (run / "evaluation_6000000.json").write_text("{}\n", encoding="utf-8")
        proc = self.run_verifier(run, VERIFY_EVAL_MAX_GAP=3)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("off the transition grid", proc.stderr)
        self.assertIn("6000000", proc.stderr)

    def test_interior_monitor_and_clip_gaps_use_their_own_knobs(self) -> None:
        run = self.make_run_dir()
        (run / "monitor_current_10485760.json").unlink()
        (run / "videos" / "clip_10485760.mp4").unlink()
        allowed = self.run_verifier(
            run, VERIFY_MONITOR_MAX_GAP=1, VERIFY_CLIP_MAX_GAP=1
        )
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertIn("VERIFY_MONITOR_MAX_GAP=1", allowed.stdout)
        self.assertIn("VERIFY_CLIP_MAX_GAP=1", allowed.stdout)
        strict = self.run_verifier(run)
        self.assertNotEqual(strict.returncode, 0)

    def test_lost_fourth_eval_and_its_dependent_clip_pass_at_gaps_one_one_one(
        self,
    ) -> None:
        """One lost evaluation must not move the clip model, only itemize a gap.

        The 4th evaluation slot and its dependent clip are both absent. The
        evaluation gap and the clip gap are itemized separately, each inside its
        own knob of 1 (the launchers' 1/1/1), and the run passes: the clip model
        comes from the cadence grid, not from which evaluations survived.
        """
        run = self.make_grid_run_dir(
            CAMPAIGN_ACTUAL, int(CAMPAIGN_ENV["VERIFY_TARGET"])
        )
        (run / f"evaluation_{FOURTH_EVAL_SLOT}.json").unlink()
        (run / "videos" / f"clip_{FOURTH_EVAL_SLOT}.mp4").unlink()
        (run / "videos" / f"clip_{FOURTH_EVAL_SLOT}.metadata.json").unlink()
        proc = self.run_verifier(
            run,
            **CAMPAIGN_ENV,
            VERIFY_EVAL_MAX_GAP=1,
            VERIFY_MONITOR_MAX_GAP=1,
            VERIFY_CLIP_MAX_GAP=1,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("accepted gap in evaluation_", proc.stdout)
        self.assertIn("accepted gap in clip:", proc.stdout)
        self.assertIn(str(FOURTH_EVAL_SLOT), proc.stdout)
        self.assertIn("VERIFY_EVAL_MAX_GAP=1", proc.stdout)
        self.assertIn("VERIFY_CLIP_MAX_GAP=1", proc.stdout)
        self.assertIn("completion verifier: PASS", proc.stdout)

    def test_clip_gap_beyond_the_knob_still_fails(self) -> None:
        """The tolerated clip gap is bounded: two missing clips exceed a knob of 1."""
        run = self.make_grid_run_dir(
            CAMPAIGN_ACTUAL, int(CAMPAIGN_ENV["VERIFY_TARGET"])
        )
        (run / f"evaluation_{FOURTH_EVAL_SLOT}.json").unlink()
        (run / "videos" / "clip_10485760.mp4").unlink()
        (run / "videos" / f"clip_{FOURTH_EVAL_SLOT}.mp4").unlink()
        proc = self.run_verifier(
            run,
            **CAMPAIGN_ENV,
            VERIFY_EVAL_MAX_GAP=1,
            VERIFY_MONITOR_MAX_GAP=1,
            VERIFY_CLIP_MAX_GAP=1,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing 2 of 5 clip slots", proc.stderr)
        self.assertIn("10485760", proc.stderr)
        self.assertIn(str(FOURTH_EVAL_SLOT), proc.stderr)

    def test_smoke_odd_terminal_parity_keeps_the_terminal_clip_in_the_model(
        self,
    ) -> None:
        """The 6817228 regression: an odd ACTUAL // 5M must keep the terminal clip.

        The smoke resumed at iteration 382 and ran ten iterations, so
        ACTUAL // 5M = 41. Parity-thinning the terminal slot made the cadence
        model yield 4 clips against VERIFY_CLIP_COUNT=5 and fail the gate before
        any file check, though all five clips were on disk and the lost
        evaluation sat inside its gap knob.
        """
        run = self.make_grid_run_dir(SMOKE_ACTUAL, int(SMOKE_ENV["VERIFY_TARGET"]))
        (run / f"evaluation_{FOURTH_EVAL_SLOT}.json").unlink()
        proc = self.run_verifier(
            run,
            **SMOKE_ENV,
            VERIFY_EVAL_MAX_GAP=1,
            VERIFY_MONITOR_MAX_GAP=1,
            VERIFY_CLIP_MAX_GAP=1,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("clip cadence model disagrees", proc.stdout + proc.stderr)
        self.assertIn("accepted gap in evaluation_", proc.stdout)
        self.assertNotIn("accepted gap in clip:", proc.stdout)
        self.assertIn("completion verifier: PASS", proc.stdout)

    def test_compressed_smoke_cadence_passes_with_the_interval_knob(self) -> None:
        """The smoke's one-iteration eval cadence sits on the grid only with the knob.

        Attempt 4 (job 6817370) failed because the verifier's hardcoded 5M
        interval rejected every compressed-cadence artifact as off-grid. With
        VERIFY_EVAL_INTERVAL matching the run's cadence, the same shape passes:
        nine of ten evaluations on disk (one lost evaluation, itemized), five
        clips, and no monitor file inside its tolerated gap.
        """
        interval = 4096 * 128
        slots = [i * interval for i in range(383, 393)]
        missing = 204_472_320
        actual = slots[-1]
        root = Path(tempfile.mkdtemp(dir=self._temp.name))
        run = root / "run"
        (run / "videos").mkdir(parents=True)
        (run / "run_complete.json").write_text(
            json.dumps(
                {
                    "schema_version": "trudi-run-complete/v1",
                    "target_transitions": 205_500_000,
                    "actual_transitions": actual,
                    "final_checkpoint": str(run / "model_final.pt"),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run / "model_final.pt").write_bytes(b"checkpoint-bytes")
        for slot in slots:
            if slot == missing:
                continue
            payload = "{}\n"
            if slot == actual:
                payload = (
                    json.dumps(
                        {
                            "play_headline/transitions": actual,
                            "training_bridge/transitions": actual,
                        }
                    )
                    + "\n"
                )
            (run / f"evaluation_{slot}.json").write_text(payload, encoding="utf-8")
        for i, slot in enumerate(slots, start=383):
            if i % 2 != 0:
                continue
            (run / "videos" / f"clip_{slot}.mp4").write_bytes(b"stub-mp4-bytes")
            (run / "videos" / f"clip_{slot}.metadata.json").write_text(
                json.dumps(
                    {
                        "schema_version": "trudi-training-current-clip/v1",
                        "role": "training-current",
                        "transition": slot,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        env = {
            "VERIFY_ITERATIONS": 392,
            "VERIFY_TARGET": 205_500_000,
            "VERIFY_EVAL_COUNT": 10,
            "VERIFY_MONITOR_COUNT": 0,
            "VERIFY_CLIP_COUNT": 5,
            "VERIFY_EVAL_MAX_GAP": 1,
            "VERIFY_MONITOR_MAX_GAP": 0,
            "VERIFY_CLIP_MAX_GAP": 1,
            "VERIFY_START_TRANSITIONS": 200_278_016,
        }
        proc = self.run_verifier(run, **env)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("cadence model disagrees", proc.stdout + proc.stderr)
        proc = self.run_verifier(run, **env, VERIFY_EVAL_INTERVAL=interval)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("completion verifier: PASS", proc.stdout)
        self.assertIn("accepted gap in evaluation_", proc.stdout)

    def test_v2_sidecar_passes_the_identity_check(self) -> None:
        """v2 keeps every v1 field the verifier reads, so it must verify identically."""
        run = self.make_run_dir()
        for clip in run.glob("videos/clip_*.metadata.json"):
            payload = json.loads(clip.read_text(encoding="utf-8"))
            payload["schema_version"] = "trudi-training-current-clip/v2"
            payload["sampler"] = "ode"
            payload["disturbances"] = {
                "push_robot": {"enabled": True, "interval_range_s": [5.0, 6.0]}
            }
            clip.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        proc = self.run_verifier(run)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("completion verifier: PASS", proc.stdout)

    def test_unknown_sidecar_schema_still_fails(self) -> None:
        run = self.make_run_dir()
        terminal = run / "videos" / f"clip_{ACTUAL}.metadata.json"
        payload = json.loads(terminal.read_text(encoding="utf-8"))
        payload["schema_version"] = "trudi-training-current-clip/v3"
        terminal.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        proc = self.run_verifier(run)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("sidecar schema", proc.stderr)

    def test_terminal_record_read_through_the_new_prefix_map_passes(self) -> None:
        """A dual-emitting future run carries the ratified eval/<condition> keys; the
        static old->new map must read it exactly like the historical flat names."""
        run = self.make_run_dir()
        (run / f"evaluation_{ACTUAL}.json").write_text(
            json.dumps(
                {
                    "eval/play/transitions": ACTUAL,
                    "eval/bridge/transitions": ACTUAL,
                    "play_headline/transitions": ACTUAL,
                    "training_bridge/transitions": ACTUAL,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        proc = self.run_verifier(run)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_old_flat_names_are_never_rejected_by_the_prefix_map(self) -> None:
        run = self.make_run_dir()
        (run / f"evaluation_{ACTUAL}.json").write_text(
            json.dumps(
                {
                    "play_headline/transitions": ACTUAL,
                    "training_bridge/transitions": ACTUAL,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        proc = self.run_verifier(run)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_terminal_transition_missing_under_both_sides_of_the_map_fails(
        self,
    ) -> None:
        run = self.make_run_dir()
        (run / f"evaluation_{ACTUAL}.json").write_text(
            json.dumps(
                {
                    "play_headline/transitions": ACTUAL,
                    "training_bridge/transitions": ACTUAL - 1,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        proc = self.run_verifier(run)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("training_bridge", proc.stderr)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
