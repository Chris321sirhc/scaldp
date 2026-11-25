"""Contract acceptance tests 1, 20, and 22: legacy CLI parity, migrated
figure appearance parity, and the term-size readout parity over real data.

- Legacy parity is host-light (stdlib-only legacy path).
- Appearance parity and the real-data term parity need the full env and the
  readout sources under the MAIN checkout (read-only); they skip with a
  clear reason when absent.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _analysis_support as support

TERM_MILESTONES = [
    1_000_000,
    10_000_000,
    25_000_000,
    50_000_000,
    100_000_000,
    150_000_000,
    250_000_000,
]
MILESTONE_KEYS = {
    "1M": 1_000_000,
    "10M": 10_000_000,
    "25M": 25_000_000,
    "50M": 50_000_000,
    "100M": 100_000_000,
    "150M": 150_000_000,
    "250M": 250_000_000,
}
CANONICAL_FOR = {
    "task": "term:task_reward",
    "pen": "term:matching_penalty",
    "pen_over_gross": "term:pen_over_gross",
    "ep_task": "term:episode_task_return",
    "ep_shaped": "term:episode_shaped_return",
}
ABS_DIFF_OK = 5.1e-05  # the readout rounds terms to 4 decimals


class LegacyParityTests(support.TempCase):
    """The legacy path is untouched, so byte identity across two runs plus
    schema/content assertions is the practical parity check."""

    def _fixture(self) -> Path:
        run = self.tmp / "legacy-run"
        (run / "params").mkdir(parents=True)
        (run / "videos").mkdir()
        (run / "resolved_config.yaml").write_text("profile: local\n", encoding="utf-8")
        (run / "slurm-123.out").write_text("finished\n", encoding="utf-8")
        (run / "model_final.pt").write_bytes(b"checkpoint")
        (run / "curriculum_audit_summary.json").write_text(
            '{"reset_count": 0}\n', encoding="utf-8"
        )
        (run / "events.out.tfevents.1").write_bytes(b"events")
        (run / "videos" / "episode.mp4").write_bytes(b"video")
        trudi_fixed = {
            "profile": "canonical_reverse_base",
            "checkpoint_format": 3,
            "episodes": 100,
            "sampler": "ode",
            "terrain_curriculum": False,
            "protocol_terrain_seed": 0,
            "protocol_command_seed": 0,
            "episode_sampling": {
                "rule": "one_episode_per_env",
                "num_envs": 100,
                "length_bias": "none",
            },
        }
        (run / "evaluation_10.json").write_text(
            json.dumps(
                {
                    **trudi_fixed,
                    "transitions": 10,
                    "return_mean": 1.0,
                    "episode_length_mean": 4.0,
                    "terminated_fraction": 0.25,
                    "fall_rate": 0.1,
                }
            ),
            encoding="utf-8",
        )
        (run / "evaluation_20.json").write_text(
            json.dumps(
                {
                    **trudi_fixed,
                    "transitions": 20,
                    "return_mean": 2.0,
                    "episode_length_mean": 5.0,
                    "terminated_fraction": 0.2,
                }
            ),
            encoding="utf-8",
        )
        (run / "monitor_current_20.json").write_text(
            json.dumps(support.monitor_payload(20)), encoding="utf-8"
        )
        (run / "monitor_current_10.json").write_text(
            json.dumps(support.monitor_payload(10)), encoding="utf-8"
        )
        return run

    def test_two_legacy_runs_are_byte_identical_with_expected_schemas(self) -> None:
        run = self._fixture()
        out = self.tmp / "out"
        args = [
            "--run-dir",
            str(run),
            "--profile",
            "trudi-base",
            "--state",
            "terminal",
            "--narrative",
            "packet",
            "--figures",
            "core",
            "--output-dir",
            str(out),
        ]
        first = support.run_cli(*args)
        self.assertEqual(first.returncode, 0, first.stderr)
        snapshot = support.hash_tree(out)
        second = support.run_cli(*args)
        self.assertEqual(second.returncode, 0, second.stderr)
        rerun = support.hash_tree(out)

        names = (
            "report.json",
            "provenance.json",
            "figure-manifest.json",
            "briefing-input.json",
            "evaluation_fixed_full_spread.svg",
            "monitor_current_occupancy.svg",
        )
        for name in names:
            self.assertIn(name, snapshot)
            self.assertEqual(snapshot[name], rerun[name], name)

        report = support.load_json(out / "report.json")
        self.assertEqual(report["schema_version"], "run-report/v1")
        self.assertIsNone(report["verdict"])
        self.assertIsNone(report["gate_verdict"])
        provenance = support.load_json(out / "provenance.json")
        self.assertEqual(provenance["schema_version"], "run-report-provenance/v1")
        self.assertFalse(provenance["method"]["wandb"])
        manifest = support.load_json(out / "figure-manifest.json")
        self.assertEqual(manifest["schema_version"], "run-report-figures/v1")
        packet = support.load_json(out / "briefing-input.json")
        self.assertEqual(packet["schema_version"], "run-report-packet/v1")
        svg = (out / "evaluation_fixed_full_spread.svg").read_text(encoding="utf-8")
        self.assertIn("Observed per-checkpoint", svg)
        monitor_svg = (out / "monitor_current_occupancy.svg").read_text(
            encoding="utf-8"
        )
        self.assertIn("Exact source occupancy", monitor_svg)
        self.assertIn("Allocated sample", monitor_svg)


@support.REQUIRES_FULL_ENV
class AppearanceParityTests(support.TempCase):
    """The migrated figure code is a verbatim copy: PNG bytes must match the
    legacy scripts under the same interpreter."""

    LABEL = "Parity Run"

    def _prefixed_fixture(
        self, directory: Path, transitions, *, return_base=10.0
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for t in transitions:
            (directory / f"evaluation_{t}.json").write_text(
                json.dumps(
                    support.prefixed_eval_payload(
                        t,
                        return_mean=return_base + t / 1e7,
                        detail=(t == transitions[-1]),
                    )
                )
                + "\n",
                encoding="utf-8",
            )

    def _runner_eval_bundle(self, fixture: Path, run_id: str, out: Path) -> Path:
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    fixture,
                    run_id,
                    [
                        support.eval_source(
                            f"evaluation_{t}.json",
                            f"eval-{t}",
                            condition="play_headline",
                            schema="prefixed_trudi_runner",
                        )
                        for t in support.G1_TRANSITIONS
                    ],
                    label=self.LABEL,
                ),
            ],
            name=f"{run_id}-selection.json",
        )
        result = support.run_cli(
            "--analysis",
            "eval_curves",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return support.artifact_path(
            out, "eval_curves", run_id, "play_headline", "eval-curves", "png"
        )

    def test_eval_curves_png_matches_legacy_script_bytes(self) -> None:
        fixture = self.tmp / "g1-parity"
        self._prefixed_fixture(fixture, support.G1_TRANSITIONS)
        legacy_out = self.tmp / "legacy-eval"
        result = subprocess.run(
            [
                sys.executable,
                str(support.PLOT_EVAL),
                str(fixture),
                "--out",
                str(legacy_out),
                "--label",
                self.LABEL,
                "--condition",
                "play_headline",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        runner_png = self._runner_eval_bundle(
            fixture, "g1-parity", self.tmp / "runner-eval"
        )

        legacy_png = legacy_out / "eval-curves.png"
        self.assertEqual(
            legacy_png.read_bytes(),
            runner_png.read_bytes(),
            "migrated eval-curves PNG diverged from the legacy script",
        )
        # the optional distribution figure renders identical pixels; the PNG
        # encoder picks different filter bytes across the two call paths, so
        # the contract's pixel fallback applies there
        legacy_dist = legacy_out / "final-distribution.png"
        runner_dist = support.artifact_path(
            self.tmp / "runner-eval",
            "eval_curves",
            "g1-parity",
            "play_headline",
            "final-distribution",
            "png",
        )
        self.assertTrue(runner_dist.is_file())
        self.assertEqual(
            support.imread(legacy_dist).tobytes(),
            support.imread(runner_dist).tobytes(),
            "migrated final-distribution PNG diverged from the legacy script",
        )

    def test_run_comparison_png_matches_legacy_script_bytes(self) -> None:
        # the legacy comparison script reads flat records only (no prefix
        # handling), so the parity fixture is flat on both sides
        first = self.tmp / "cmp-a"
        second = self.tmp / "cmp-b"
        for directory, base in ((first, 10.0), (second, 25.0)):
            directory.mkdir(parents=True, exist_ok=True)
            for t in support.G1_TRANSITIONS:
                (directory / f"evaluation_{t}.json").write_text(
                    json.dumps(support.g1_eval_payload(t, return_mean=base + t / 1e7))
                    + "\n",
                    encoding="utf-8",
                )
        legacy_out = self.tmp / "legacy-cmp"
        result = subprocess.run(
            [
                sys.executable,
                str(support.PLOT_COMPARISON),
                str(first),
                str(second),
                "--out",
                str(legacy_out),
                "--label",
                "cmp-a",
                "--label",
                "cmp-b",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    first,
                    "cmp-a",
                    [
                        support.eval_source(f"evaluation_{t}.json", f"eval-{t}")
                        for t in support.G1_TRANSITIONS
                    ],
                    label="cmp-a",
                ),
                support.run_record(
                    second,
                    "cmp-b",
                    [
                        support.eval_source(f"evaluation_{t}.json", f"eval-{t}")
                        for t in support.G1_TRANSITIONS
                    ],
                    label="cmp-b",
                ),
            ],
            name="cmp-selection.json",
        )
        out = self.tmp / "runner-cmp"
        bundle = support.run_cli(
            "--analysis",
            "run_comparison",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(bundle.returncode, 0, bundle.stderr)
        runner_png = support.artifact_path(
            out, "run_comparison", None, None, "run-comparison", "png"
        )
        self.assertEqual(
            (legacy_out / "run-comparison.png").read_bytes(),
            runner_png.read_bytes(),
            "migrated run-comparison PNG diverged from the legacy script",
        )


@support.REQUIRES_FULL_ENV
@unittest.skipIf(
    not (support.READOUT_DIR / "summary.json").is_file()
    or not (
        support.MAIN_CHECKOUT / "logs" / "kit" / "action_matching_overnight_6708830"
    ).is_dir()
    or not (
        support.MAIN_CHECKOUT / "logs" / "locomotion-investigation-2026-09-16" / "wandb"
    ).is_dir(),
    "readout data not available",
)
class TermParityRealDataTests(support.TempCase):
    """Reproduce docs/current/term-size-readout-2026-09-16/summary.json from
    the runner over the real readout sources (read-only)."""

    RUN_IDS = (
        "mixed-unitbox-6708830",
        "stairs-kneeankle-6948951",
        "stairs-hiproll-6948952",
        "stairs-unitbox-6865604",
    )

    def _build_manifest(self) -> Path:
        main = support.MAIN_CHECKOUT
        mixed_dir = main / "logs" / "kit" / "action_matching_overnight_6708830"
        kneeankle_dir = main / "logs" / "kit" / "kd-kneeankle-250m-6948951"
        hiproll_dir = main / "logs" / "kit" / "kd-hiproll-250m-6948952"
        stub = self.tmp / "run-stub-unitbox-6865604"
        stub.mkdir()  # mirrors the manual-fill workflow: an existing run dir

        mixed_sources = [
            support.trainer_source(
                "trudi-action-match-overnight-6708749.out",
                "trainer-trudi-action-match-overnight-6708749",
            ),
            support.trainer_source(
                "trudi-action-match-overnight-6708830.out",
                "trainer-trudi-action-match-overnight-6708830",
            ),
        ]
        wandb_files = {
            "stairs-kneeankle-6948951": "kd-kneeankle-6948951.json",
            "stairs-hiproll-6948952": "kd-hiproll-6948952.json",
            "stairs-unitbox-6865604": "kd-unitbox-6865604.json",
        }
        run_dirs = {
            "stairs-kneeankle-6948951": kneeankle_dir,
            "stairs-hiproll-6948952": hiproll_dir,
            "stairs-unitbox-6865604": stub,
        }
        runs = [
            support.run_record(
                mixed_dir,
                "mixed-unitbox-6708830",
                mixed_sources,
                label="mixed 4-family, unit box (6708749->6708830, cqp1x9cx)",
                task_id="Unitree-G1-Rough",
            ),
        ]
        for run_id, cell_file in wandb_files.items():
            runs.append(
                support.run_record(
                    run_dirs[run_id],
                    run_id,
                    [support.wandb_source(cell_file, input_root="wandb")],
                    label=run_id,
                    task_id="Unitree-G1-Rough"
                    if run_id != "stairs-unitbox-6865604"
                    else "Unitree-G1-Stairs",
                )
            )
        return support.write_manifest(
            self.tmp,
            runs,
            {
                "wandb": str(
                    main / "logs" / "locomotion-investigation-2026-09-16" / "wandb"
                )
            },
            name="term-parity.json",
        )

    def test_term_sizes_reproduces_the_readout_summary(self) -> None:
        summary = support.load_json(support.READOUT_DIR / "summary.json")
        manifest = self._build_manifest()
        options = self.tmp / "term-options.json"
        options.write_text(
            json.dumps(
                {
                    "term_sizes": {
                        "milestones": TERM_MILESTONES,
                        "milestone_policy": "nearest_recorded_step",
                    }
                }
            ),
            encoding="utf-8",
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        for run_id in self.RUN_IDS:
            with self.subTest(run=run_id):
                table = support.load_json(
                    support.artifact_path(
                        out, "term_sizes", run_id, None, "term-sizes", "json"
                    )
                )
                frames = table["frames"]
                expected = summary[run_id]

                def at(canonical: str, milestone: int) -> float:
                    matches = support.find_frames(
                        frames,
                        canonical=canonical,
                        derived_requested_milestone=milestone,
                    )
                    self.assertEqual(
                        len(matches), 1, f"{run_id}: {canonical}@{milestone}"
                    )
                    return matches[0]["value"]

                for key, milestone in MILESTONE_KEYS.items():
                    for field, canonical in CANONICAL_FOR.items():
                        want = expected[key][field]
                        if want is None:
                            continue
                        self.assertAlmostEqual(
                            at(canonical, milestone), want, delta=1e-9
                        )
                    for term, want in expected[key]["terms"].items():
                        self.assertAlmostEqual(
                            at(f"term:size:{term}", milestone),
                            want,
                            delta=ABS_DIFF_OK,
                            msg=f"{run_id}: term {term} at {key}",
                        )
                    counted = at("term:n_terms_bigger_than_penalty", milestone)
                    self.assertEqual(
                        counted, float(expected[key]["n_terms_bigger_than_pen"])
                    )

                zero_cross = support.one_frame(
                    frames, canonical="term:zero_cross_transitions"
                )
                self.assertAlmostEqual(
                    zero_cross["value"] / 1e6, expected["zero_cross_M"], delta=1e-9
                )
                for family, want in expected["families_final"].items():
                    self.assertAlmostEqual(
                        at(f"term:family_penalty:{family}", 250_000_000),
                        want,
                        delta=1e-9,
                        msg=f"{run_id}: family {family}",
                    )


if __name__ == "__main__":
    unittest.main()
