from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run_report.py"


class RunReportTests(unittest.TestCase):
    def _module(self):
        spec = importlib.util.spec_from_file_location("run_report_under_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def _fixture(self, root: Path) -> Path:
        run = root / "run"
        (run / "params").mkdir(parents=True)
        (run / "videos").mkdir()
        (run / "resolved_config.yaml").write_text("profile: local\n", encoding="utf-8")
        (run / "slurm-123.out").write_text("finished\n", encoding="utf-8")
        (run / "model_final.pt").write_bytes(b"checkpoint")
        (run / "evaluation_10.json").write_text('{"episodes": 1}\n', encoding="utf-8")
        (run / "curriculum_audit_summary.json").write_text(
            '{"reset_count": 0}\n', encoding="utf-8"
        )
        (run / "events.out.tfevents.1").write_bytes(b"events")
        (run / "videos" / "episode.mp4").write_bytes(b"video")
        return run

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args], capture_output=True, text=True
        )

    def test_terminal_bundle_is_hashed_but_not_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self._fixture(Path(temp))
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "terminal",
                "--narrative",
                "packet",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = run / "report"
            report = json.loads((output / "report.json").read_text())
            provenance = json.loads((output / "provenance.json").read_text())
            packet = json.loads((output / "briefing-input.json").read_text())

            self.assertEqual(report["schema_version"], "run-report/v1")
            self.assertEqual(report["classification"], "terminal-incomplete")
            self.assertIsNone(report["verdict"])
            self.assertTrue(report["evidence"]["checkpoint"]["available"])
            self.assertTrue(report["evidence"]["evaluation_json"]["available"])
            self.assertEqual(provenance["method"]["mode"], "local-only")
            self.assertFalse(provenance["method"]["wandb"])
            self.assertIn("briefing-input.json", provenance["output"]["files"])
            self.assertEqual(packet["schema_version"], "run-report-packet/v1")
            self.assertEqual(
                packet["facts"][1], {"name": "success_verdict", "value": None}
            )
            self.assertEqual(
                packet["facts"][3],
                {"name": "terminal_validation", "value": "not-performed"},
            )

            entry = next(
                item
                for item in report["evidence"]["checkpoint"]["files"]
                if item["path"] == "model_final.pt"
            )
            self.assertEqual(entry["sha256"], hashlib.sha256(b"checkpoint").hexdigest())
            self.assertEqual(entry["size_bytes"], len(b"checkpoint"))
            self.assertEqual(entry["path"], "model_final.pt")

    def test_live_report_is_preliminary_and_has_no_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            result = self._run(
                "--run-dir", str(run), "--profile", "ppo-safe-rl", "--state", "live"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((run / "report" / "report.json").read_text())
            self.assertEqual(report["classification"], "PRELIMINARY")
            self.assertIsNone(report["verdict"])
            self.assertIsNone(report["gate_verdict"])
            self.assertIn(
                {"kind": "checkpoint", "reason": "no matching local file"},
                report["evidence"]["unavailable"],
            )

    def test_terminal_without_terminal_evidence_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            (run / "resolved_config.yaml").write_text("x: 1\n", encoding="utf-8")
            result = self._run(
                "--run-dir", str(run), "--profile", "trudi-base", "--state", "terminal"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((run / "report" / "report.json").read_text())
            self.assertEqual(report["classification"], "terminal-incomplete")
            self.assertIsNone(report["verdict"])

    def test_rejects_run_root_as_output_and_does_not_create_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "live",
                "--output-dir",
                str(run),
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("must not equal", result.stderr)
            self.assertFalse((run / "report.json").exists())

    def test_none_mode_removes_a_stale_packet(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self._fixture(Path(temp))
            packet_args = (
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "terminal",
                "--narrative",
                "packet",
            )
            self.assertEqual(self._run(*packet_args).returncode, 0)
            self.assertTrue((run / "report" / "briefing-input.json").exists())
            none_args = (
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "terminal",
            )
            self.assertEqual(self._run(*none_args).returncode, 0)
            self.assertFalse((run / "report" / "briefing-input.json").exists())

    def test_help_is_local_and_explicit(self) -> None:
        result = self._run("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--run-dir", result.stdout)
        self.assertIn("never inferred", result.stdout)
        self.assertIn("--narrative", result.stdout)
        self.assertIn("--figures", result.stdout)

    def test_core_figures_are_local_hashed_and_role_labeled(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self._fixture(Path(temp))
            (run / "evaluation_10.json").write_text(
                json.dumps(
                    {
                        "profile": "canonical_reverse_base",
                        "checkpoint_format": 3,
                        "episodes": 100,
                        "transitions": 10,
                        "return_mean": 1.0,
                        "episode_length_mean": 4.0,
                        "terminated_fraction": 0.25,
                        "fall_rate": 0.1,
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
                ),
                encoding="utf-8",
            )
            (run / "evaluation_20.json").write_text(
                json.dumps(
                    {
                        "profile": "canonical_reverse_base",
                        "checkpoint_format": 3,
                        "episodes": 100,
                        "transitions": 20,
                        "return_mean": 2.0,
                        "episode_length_mean": 5.0,
                        "terminated_fraction": 0.2,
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
                ),
                encoding="utf-8",
            )
            source = [[0] * 20 for _ in range(10)]
            sampled = [[0] * 20 for _ in range(10)]
            source[0][0] = 4
            sampled[0][0] = 100
            (run / "monitor_current_20.json").write_text(
                json.dumps(
                    {
                        "schema_version": "trudi-monitor-current/v1",
                        "evidence_role": "monitoring_only",
                        "transitions": 20,
                        "source": {
                            "kind": "live_training_terrain_snapshot",
                            "grid_shape": [10, 20],
                            "num_envs": 4,
                        },
                        "terrain_generator_curriculum": True,
                        "terrain_level_updates": False,
                        "population": 100,
                        "sampler": "ode",
                        "allocation_rule": "largest_remainder_floor_then_fractional_remainder_seeded_ties",
                        "episode_sampling": {
                            "rule": "one_episode_per_env",
                            "num_envs": 100,
                            "length_bias": "none",
                        },
                        "sampled_pairs": [[0, 0]] * 100,
                        "source_occupancy": source,
                        "sampled_occupancy": sampled,
                    }
                ),
                encoding="utf-8",
            )
            (run / "monitor_current_10.json").write_text(
                json.dumps(
                    {
                        "schema_version": "trudi-monitor-current/v1",
                        "evidence_role": "monitoring_only",
                        "transitions": 10,
                        "source": {
                            "kind": "live_training_terrain_snapshot",
                            "grid_shape": [10, 20],
                            "num_envs": 4,
                        },
                        "terrain_generator_curriculum": True,
                        "terrain_level_updates": False,
                        "population": 100,
                        "sampler": "ode",
                        "allocation_rule": "largest_remainder_floor_then_fractional_remainder_seeded_ties",
                        "episode_sampling": {
                            "rule": "one_episode_per_env",
                            "num_envs": 100,
                            "length_bias": "none",
                        },
                        "sampled_pairs": [[0, 0]] * 100,
                        "source_occupancy": source,
                        "sampled_occupancy": sampled,
                    }
                ),
                encoding="utf-8",
            )
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "terminal",
                "--figures",
                "core",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = run / "report"
            report = json.loads((output / "report.json").read_text())
            manifest = json.loads((output / "figure-manifest.json").read_text())
            self.assertEqual(report["classification"], "terminal-incomplete")
            self.assertIsNone(report["gate_verdict"])
            self.assertEqual(
                set(report["figures"]["references"]),
                {"evaluation_fixed_full_spread.svg", "monitor_current_occupancy.svg"},
            )
            fixed = next(
                item
                for item in manifest["figures"]
                if item["id"] == "evaluation_fixed_full_spread"
            )
            self.assertEqual(fixed["status"], "available")
            self.assertEqual(fixed["role"], "evaluation/fixed_full_spread")
            self.assertEqual(
                {point["schema"] for point in fixed["data_points"]}, {"trudi_fixed"}
            )
            self.assertIn("fall_rate", fixed["data_points"][1]["missing_common_fields"])
            self.assertEqual(
                fixed["data_points"][0]["protocol_seeds"],
                {"protocol_terrain_seed": 0, "protocol_command_seed": 0},
            )
            self.assertEqual(
                fixed["inputs"][0]["sha256"],
                hashlib.sha256((run / "evaluation_10.json").read_bytes()).hexdigest(),
            )
            self.assertIn(
                "Observed per-checkpoint",
                (output / "evaluation_fixed_full_spread.svg").read_text(),
            )
            monitor = next(
                item
                for item in manifest["figures"]
                if item["id"] == "monitor_current_occupancy"
            )
            self.assertEqual(monitor["status"], "available")
            self.assertEqual(monitor["role"], "monitor_current / monitoring-only")
            self.assertEqual(
                monitor["selection_rule"], "highest-transition valid monitor record"
            )
            self.assertEqual(
                monitor["selected_input"]["path"], "monitor_current_20.json"
            )
            monitor_svg = (output / "monitor_current_occupancy.svg").read_text()
            self.assertIn("Exact source occupancy", monitor_svg)
            self.assertIn("Allocated sample", monitor_svg)
            self.assertFalse(
                manifest["mechanisms"]["action_replay"]["counts_as_report_result"]
            )
            self.assertFalse(
                json.loads((output / "provenance.json").read_text())["method"]["wandb"]
            )

    def test_profile_incompatible_and_unknown_fixed_records_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self._fixture(Path(temp))
            valid = {
                "profile": "canonical_reverse_base",
                "checkpoint_format": 3,
                "episodes": 100,
                "transitions": 10,
                "return_mean": 1.0,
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
            ppo = {
                "terrain": "stairs",
                "teacher": "ppo_teacher",
                "transitions": 20,
                "return_mean": 2.0,
                "sampler": "ode",
                "terrain_curriculum": False,
                "episode_sampling": {
                    "rule": "one_episode_per_env",
                    "num_envs": 100,
                    "length_bias": "none",
                },
            }
            (run / "evaluation_10.json").write_text(json.dumps(valid), encoding="utf-8")
            (run / "evaluation_20.json").write_text(json.dumps(ppo), encoding="utf-8")
            (run / "evaluation_30.json").write_text(
                json.dumps({**valid, "transitions": 30, "terrain_curriculum": True}),
                encoding="utf-8",
            )
            (run / "evaluation_40.json").write_text(
                json.dumps(
                    {
                        "episodes": 1,
                        "transitions": 40,
                        "return_mean": 4.0,
                        "sampler": "ode",
                        "terrain_curriculum": False,
                        "episode_sampling": {
                            "rule": "one_episode_per_env",
                            "num_envs": 100,
                            "length_bias": "none",
                        },
                        "episodes_detail": {"env_id": [0]},
                    }
                ),
                encoding="utf-8",
            )
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "live",
                "--figures",
                "core",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((run / "report" / "figure-manifest.json").read_text())
            fixed = next(
                item
                for item in manifest["figures"]
                if item["id"] == "evaluation_fixed_full_spread"
            )
            self.assertEqual(
                [point["schema"] for point in fixed["data_points"]], ["trudi_fixed"]
            )
            reasons = " ".join(item["reason"] for item in fixed["unavailable_reasons"])
            self.assertIn("profile-incompatible", reasons)
            self.assertIn("current-curriculum", reasons)
            self.assertIn("episodes must equal 100", reasons)

    def test_native_w0_evaluation_is_accepted_and_series_is_labeled(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            details = {"env_id": list(range(100))}
            (run / "evaluation_10.json").write_text(
                json.dumps(
                    {
                        "episodes": 100,
                        "transitions": 10,
                        "sampler": "ode",
                        "terrain_curriculum": False,
                        "protocol_terrain_seed": 0,
                        "protocol_command_seed": 0,
                        "episode_sampling": {
                            "rule": "one_episode_per_env",
                            "num_envs": 100,
                            "length_bias": "none",
                        },
                        "episodes_detail": details,
                        "return_mean": 10.0,
                    }
                ),
                encoding="utf-8",
            )
            (run / "evaluation_20.json").write_text(
                json.dumps(
                    {
                        "profile": "canonical_reverse_base",
                        "checkpoint_format": 3,
                        "episodes": 100,
                        "transitions": 20,
                        "sampler": "ode",
                        "terrain_curriculum": False,
                        "protocol_terrain_seed": 0,
                        "protocol_command_seed": 0,
                        "episode_sampling": {
                            "rule": "one_episode_per_env",
                            "num_envs": 100,
                            "length_bias": "none",
                        },
                        "return_mean": 20.0,
                    }
                ),
                encoding="utf-8",
            )
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "live",
                "--figures",
                "core",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = run / "report"
            manifest = json.loads((output / "figure-manifest.json").read_text())
            fixed = next(
                item
                for item in manifest["figures"]
                if item["id"] == "evaluation_fixed_full_spread"
            )
            self.assertEqual(fixed["status"], "available")
            self.assertEqual(fixed["series"], ["native_trudi_runner", "trudi_fixed"])
            self.assertIn(
                "series: native_trudi_runner, trudi_fixed",
                (output / "evaluation_fixed_full_spread.svg").read_text(),
            )

    def test_dense_evaluation_axis_is_thinned_but_plots_every_point(self) -> None:
        """A 50-checkpoint campaign must not emit one x label per point."""
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            count = 50
            for index in range(1, count + 1):
                transitions = index * 5_000_000
                (run / f"evaluation_{transitions}.json").write_text(
                    json.dumps(
                        {
                            "episodes": 100,
                            "transitions": transitions,
                            "sampler": "ode",
                            "terrain_curriculum": False,
                            "episode_sampling": {
                                "rule": "one_episode_per_env",
                                "num_envs": 100,
                                "length_bias": "none",
                            },
                            "episodes_detail": {"env_id": list(range(100))},
                            "return_mean": float(index),
                        }
                    ),
                    encoding="utf-8",
                )
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "terminal",
                "--figures",
                "core",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = run / "report"
            manifest = json.loads((output / "figure-manifest.json").read_text())
            fixed = next(
                item
                for item in manifest["figures"]
                if item["id"] == "evaluation_fixed_full_spread"
            )
            self.assertEqual(fixed["status"], "available")
            self.assertEqual(len(fixed["data_points"]), count)

            svg = (output / "evaluation_fixed_full_spread.svg").read_text()
            self.assertEqual(
                svg.count("<circle"), count + 1
            )  # one per point, plus the legend swatch
            # Both ends of the axis stay labeled; the interior is thinned.
            self.assertIn(">5000000<", svg)
            self.assertIn(f">{count * 5_000_000}<", svg)
            axis_labels = [
                label
                for label in re.findall(r">(\d+)<", svg)
                if int(label) % 5_000_000 == 0
            ]
            self.assertLessEqual(len(axis_labels), 8)
            # The value axis carries a readable scale rather than a bare line.
            self.assertIn(">1<", svg)
            self.assertIn(f">{float(count):.4g}<", svg)

    def test_ppo_fixed_adapter_keeps_ppo_series_separate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            for transitions in (10, 20):
                (run / f"evaluation_{transitions}.json").write_text(
                    json.dumps(
                        {
                            "terrain": "stairs",
                            "teacher": "ppo_teacher",
                            "policy": "ppo_teacher",
                            "episodes": 100,
                            "transitions": transitions,
                            "sampler": "ode",
                            "terrain_curriculum": False,
                            "protocol_terrain_seed": 0,
                            "protocol_command_seed": 0,
                            "episode_sampling": {
                                "rule": "one_episode_per_env",
                                "num_envs": 100,
                                "length_bias": "none",
                            },
                            "return_mean": float(transitions),
                        }
                    ),
                    encoding="utf-8",
                )
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "ppo-safe-rl",
                "--state",
                "live",
                "--figures",
                "core",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((run / "report" / "figure-manifest.json").read_text())
            fixed = next(
                item
                for item in manifest["figures"]
                if item["id"] == "evaluation_fixed_full_spread"
            )
            self.assertEqual(fixed["series"], ["ppo_reference"])

    def test_standalone_fixed_seed_contract_rejects_missing_and_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            base = {
                "profile": "canonical_reverse_base",
                "checkpoint_format": 3,
                "episodes": 100,
                "sampler": "ode",
                "terrain_curriculum": False,
                "episode_sampling": {
                    "rule": "one_episode_per_env",
                    "num_envs": 100,
                    "length_bias": "none",
                },
                "return_mean": 1.0,
            }
            (run / "evaluation_10.json").write_text(
                json.dumps(
                    {
                        **base,
                        "transitions": 10,
                        "protocol_terrain_seed": 0,
                        "protocol_command_seed": 0,
                    }
                ),
                encoding="utf-8",
            )
            (run / "evaluation_20.json").write_text(
                json.dumps({**base, "transitions": 20, "protocol_terrain_seed": 0}),
                encoding="utf-8",
            )
            (run / "evaluation_30.json").write_text(
                json.dumps(
                    {
                        **base,
                        "transitions": 30,
                        "protocol_terrain_seed": 1,
                        "protocol_command_seed": 0,
                    }
                ),
                encoding="utf-8",
            )
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "trudi-base",
                "--state",
                "live",
                "--figures",
                "core",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((run / "report" / "figure-manifest.json").read_text())
            fixed = next(
                item
                for item in manifest["figures"]
                if item["id"] == "evaluation_fixed_full_spread"
            )
            self.assertEqual(
                [point["transitions"] for point in fixed["data_points"]], [10]
            )
            reasons = " ".join(item["reason"] for item in fixed["unavailable_reasons"])
            self.assertIn("missing protocol_command_seed", reasons)
            self.assertIn("protocol_terrain_seed must equal 0", reasons)

    def test_core_figures_record_unavailable_evidence_without_failing_report(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            (run / "report").mkdir()
            (run / "report" / "evaluation_fixed_full_spread.svg").write_text(
                "stale", encoding="utf-8"
            )
            (run / "report" / "monitor_current_occupancy.svg").write_text(
                "stale", encoding="utf-8"
            )
            (run / "evaluation_10.json").write_text("{not-json", encoding="utf-8")
            (run / "monitor_current_10.json").write_text("[]", encoding="utf-8")
            result = self._run(
                "--run-dir",
                str(run),
                "--profile",
                "ppo-safe-rl",
                "--state",
                "live",
                "--figures",
                "core",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = run / "report"
            report = json.loads((output / "report.json").read_text())
            manifest = json.loads((output / "figure-manifest.json").read_text())
            self.assertEqual(report["classification"], "PRELIMINARY")
            self.assertIsNone(report["verdict"])
            for figure in manifest["figures"]:
                self.assertEqual(figure["status"], "unavailable")
                self.assertTrue(figure["unavailable_reasons"])
                self.assertIsNone(figure["path"])
            self.assertFalse((output / "evaluation_fixed_full_spread.svg").exists())
            self.assertFalse((output / "monitor_current_occupancy.svg").exists())

    def test_monitor_full_runtime_provenance_rejections_are_recorded(self) -> None:
        source = [[0] * 20 for _ in range(10)]
        sampled = [[0] * 20 for _ in range(10)]
        source[0][0] = 1
        sampled[0][0] = 100
        base = {
            "schema_version": "trudi-monitor-current/v1",
            "evidence_role": "monitoring_only",
            "transitions": 10,
            "source": {
                "kind": "live_training_terrain_snapshot",
                "grid_shape": [10, 20],
                "num_envs": 1,
            },
            "terrain_generator_curriculum": True,
            "terrain_level_updates": False,
            "population": 100,
            "sampler": "ode",
            "allocation_rule": "largest_remainder_floor_then_fractional_remainder_seeded_ties",
            "episode_sampling": {
                "rule": "one_episode_per_env",
                "num_envs": 100,
                "length_bias": "none",
            },
            "sampled_pairs": [[0, 0]] * 100,
            "source_occupancy": source,
            "sampled_occupancy": sampled,
        }
        cases = {
            "schema_version": "schema_version",
            "source_kind": "source.kind",
            "generator": "terrain_generator_curriculum",
            "level_updates": "terrain_level_updates",
            "source_total": "source occupancy total",
            "sample_total": "sampled_occupancy must total 100",
            "integer_matrix": "integer 10x20 matrices",
            "population": "population must equal 100",
            "sampler": "sampler must be ode",
            "allocation_rule": "allocation_rule is not",
            "episode_sampling": "episode_sampling.rule",
            "source_grid": "source.grid_shape",
            "pair_legal": "sampled_pairs contains an illegal",
            "pair_recompute": "does not equal the recomputed",
            "transition_filename": "filename transition",
        }
        for name, expected_reason in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                run = Path(temp) / "run"
                run.mkdir()
                payload = json.loads(json.dumps(base))
                filename = "monitor_current_10.json"
                if name == "schema_version":
                    payload["schema_version"] = "wrong"
                elif name == "source_kind":
                    payload["source"]["kind"] = "curriculum_audit"
                elif name == "generator":
                    payload["terrain_generator_curriculum"] = False
                elif name == "level_updates":
                    payload["terrain_level_updates"] = True
                elif name == "source_total":
                    payload["source"]["num_envs"] = 2
                elif name == "sample_total":
                    payload["sampled_occupancy"][0][0] = 99
                elif name == "integer_matrix":
                    payload["source_occupancy"][0][0] = 1.5
                elif name == "population":
                    payload["population"] = 99
                elif name == "sampler":
                    payload["sampler"] = "sde"
                elif name == "allocation_rule":
                    payload["allocation_rule"] = "wrong"
                elif name == "episode_sampling":
                    payload["episode_sampling"]["rule"] = "wrong"
                elif name == "source_grid":
                    payload["source"]["grid_shape"] = [9, 20]
                elif name == "pair_legal":
                    payload["sampled_pairs"][0] = [10, 0]
                elif name == "pair_recompute":
                    payload["sampled_pairs"] = [[0, 1]] * 100
                elif name == "transition_filename":
                    filename = "monitor_current_11.json"
                (run / filename).write_text(json.dumps(payload), encoding="utf-8")
                result = self._run(
                    "--run-dir",
                    str(run),
                    "--profile",
                    "trudi-base",
                    "--state",
                    "live",
                    "--figures",
                    "core",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                manifest = json.loads(
                    (run / "report" / "figure-manifest.json").read_text()
                )
                monitor = next(
                    item
                    for item in manifest["figures"]
                    if item["id"] == "monitor_current_occupancy"
                )
                self.assertTrue(
                    any(
                        expected_reason in item["reason"]
                        for item in monitor["unavailable_reasons"]
                    )
                )

    def test_inventory_hash_mismatch_rejects_parsed_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            run.mkdir()
            path = run / "evaluation_10.json"
            path.write_text(json.dumps({"transitions": 10}), encoding="utf-8")
            module = self._module()
            points, unavailable = module._evaluation_inputs(
                run,
                {
                    "evaluation_json": {
                        "files": [{"path": "evaluation_10.json", "sha256": "0" * 64}]
                    }
                },
                "trudi-base",
            )
            self.assertEqual(points, [])
            self.assertIn(
                "input hash differs from prior inventory", unavailable[0]["reason"]
            )

    def test_figures_none_is_default_and_removes_stale_core_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self._fixture(Path(temp))
            output = run / "report"
            output.mkdir()
            (output / "figure-manifest.json").write_text("{}", encoding="utf-8")
            (output / "evaluation_fixed_full_spread.svg").write_text(
                "old", encoding="utf-8"
            )
            result = self._run(
                "--run-dir", str(run), "--profile", "trudi-base", "--state", "terminal"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((output / "figure-manifest.json").exists())
            self.assertFalse((output / "evaluation_fixed_full_spread.svg").exists())
            report = json.loads((output / "report.json").read_text())
            self.assertNotIn("figures", report)


if __name__ == "__main__":
    unittest.main()
