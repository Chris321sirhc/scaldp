"""Host-side path safety checks for the critic/teacher probe report command."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT)]

from scripts.probes.critic_teacher_probe import (  # noqa: E402
    DEFAULT_WORK_DIR,
    _figure_link,
    main,
)


class CriticTeacherProbePathTests(unittest.TestCase):
    def test_default_work_dir_uses_moved_probe_child(self):
        self.assertEqual(
            DEFAULT_WORK_DIR,
            REPO_ROOT
            / "logs/analysis/2026-09-16-critic-teacher-probes/critic-teacher-2026-09-16",
        )

    def test_figure_link_is_relative_to_selected_doc_and_output_dir(self):
        doc = Path("/tmp/analysis/reports/probe.md")
        output = Path("/tmp/analysis/figures")
        self.assertEqual(
            _figure_link(doc, output, "return_shares.png"),
            "../figures/return_shares.png",
        )

    def test_report_requires_both_output_paths(self):
        for extra_args in (
            (),
            ("--out-dir", "/tmp/probe-out"),
            ("--doc", "/tmp/probe.md"),
        ):
            with (
                self.subTest(extra_args=extra_args),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as raised:
                    main(("report", *extra_args))
            self.assertEqual(raised.exception.code, 2)

    def test_report_refuses_frozen_report_destination_before_creating_files(self):
        protected = REPO_ROOT / "docs/reports/2026-09-16-critic-teacher-probes"
        output = protected / "new-probe-output"
        doc = protected / "new-probe.md"
        self.assertFalse(output.exists())
        self.assertFalse(doc.exists())

        with self.assertRaisesRegex(SystemExit, "frozen path docs/reports"):
            main(("report", "--out-dir", str(output), "--doc", str(doc)))

        self.assertFalse(output.exists())
        self.assertFalse(doc.exists())

    def test_report_refuses_symlink_into_frozen_report_before_creating_files(self):
        protected = REPO_ROOT / "docs/reports/2026-09-16-critic-teacher-probes"
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            output_link = temp / "moved-output"
            output_link.symlink_to(protected, target_is_directory=True)
            output = output_link / "new-probe-output"
            doc = temp / "new-probe.md"

            with self.assertRaisesRegex(SystemExit, "frozen path docs/reports"):
                main(("report", "--out-dir", str(output), "--doc", str(doc)))

            self.assertFalse((protected / "new-probe-output").exists())
            self.assertFalse(doc.exists())

    def test_report_reads_rollout_from_selected_work_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            work = root / "critic-teacher-2026-09-16"
            output = root / "report-output"
            doc = root / "report.md"
            work.mkdir()
            npz_path = work / "rollout_fixture.npz"
            npz_path.touch()
            episode = {
                "g_task": 1.0,
                "g_teacher": -0.1,
                "g_entropy": 0.0,
                "g_shaped": 0.9,
                "length": 1,
                "split_residual": 0.0,
                "share_task": 1.0 / 0.9,
                "share_teacher": -0.1 / 0.9,
                "share_entropy": 0.0,
            }
            (work / "rollout_fixture.json").write_text(
                json.dumps(
                    {
                        "npz": str(npz_path),
                        "episodes": [episode],
                        "episodes_finished": 1,
                    }
                ),
                encoding="utf-8",
            )
            critic_summary = {
                "rollout": str(work / "rollout_fixture.json"),
                "per_critic": {
                    name: {
                        "contrast_teacher_minus_random": {"mean": 0.1},
                        "teacher_beats_median_random_fraction": 0.6,
                        "raw_prefers_teacher_fraction": 0.7,
                    }
                    for name in ("student_critic", "base_critic")
                },
            }
            (work / "critic_fixture.json").write_text(
                json.dumps(critic_summary), encoding="utf-8"
            )

            arrays = {
                "r_task": [[1.0]],
                "penalty": [[0.1]],
                "entropy_term": [[0.0]],
                "done": [[True]],
            }
            fake_numpy = SimpleNamespace(
                load=lambda _path: {
                    name: SimpleNamespace(tolist=lambda value=value: value)
                    for name, value in arrays.items()
                }
            )
            with (
                patch.dict(sys.modules, {"numpy": fake_numpy}),
                patch("scripts.probes.critic_teacher_probe._figures"),
                patch("scripts.probes.critic_teacher_probe._doc"),
            ):
                main(
                    (
                        "report",
                        "--work-dir",
                        str(work),
                        "--out-dir",
                        str(output),
                        "--doc",
                        str(doc),
                    )
                )

            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("fixture", summary["rollouts"])


class CriticTeacherProbeFigureResolutionTests(unittest.TestCase):
    """Real-figure resolution of critic_<key>.npz from the selected work directory.

    The round-two test patched ``_figures`` and used fresh local paths, so it missed
    the real-data failure: each frozen critic JSON keeps its as-run
    ``logs/probes/critic-teacher-2026-09-16/...`` rollout path after the ignored-log
    moves, and figure 2 used to derive the NPZ from that stale path. This test runs
    the real ``report`` with as-run metadata and an unpatched ``_figures``.
    """

    def test_report_resolves_critic_npz_from_the_selected_work_dir(self):
        try:
            import matplotlib

            matplotlib.use("Agg")
            import numpy as np
        except ImportError as error:  # figures run in the simulation image
            raise unittest.SkipTest(
                "probe figures run in unitree-rl-mjlab:latest"
            ) from error

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            work = root / "critic-teacher-2026-09-16"
            output = root / "report-output"
            doc = root / "report.md"
            work.mkdir()

            np.savez(
                work / "rollout_fixture.npz",
                r_task=np.array([[1.0]]),
                penalty=np.array([[0.1]]),
                entropy_term=np.array([[0.0]]),
                done=np.array([[True]]),
            )
            episode = {
                "g_task": 1.0,
                "g_teacher": -0.1,
                "g_entropy": 0.0,
                "g_shaped": 0.9,
                "length": 1,
                "split_residual": 0.0,
                "share_task": 1.0 / 0.9,
                "share_teacher": -0.1 / 0.9,
                "share_entropy": 0.0,
            }
            # As-run metadata: the pre-move paths the frozen records still carry.
            (work / "rollout_fixture.json").write_text(
                json.dumps(
                    {
                        "npz": "logs/probes/critic-teacher-2026-09-16/rollout_fixture.npz",
                        "episodes": [episode],
                        "episodes_finished": 1,
                    }
                ),
                encoding="utf-8",
            )
            np.savez(
                work / "critic_fixture.npz",
                student_critic_contrast=np.array([0.1, 0.2, 0.15]),
                base_critic_contrast=np.array([0.3, 0.25, 0.28]),
            )
            critic_summary = {
                "rollout": "logs/probes/critic-teacher-2026-09-16/rollout_fixture.npz",
                "per_critic": {
                    name: {
                        "contrast_teacher_minus_random": {
                            "mean": 0.1,
                            "p5": -0.1,
                            "p95": 0.3,
                        },
                        "dq_teacher": {"mean": 0.2},
                        "dq_random": {"mean": 0.1},
                        "teacher_beats_median_random_fraction": 0.6,
                        "raw_prefers_teacher_fraction": 0.7,
                        "mean_q_line_teacher": [0.5, 0.5, 0.5, 0.5, 0.5],
                        "mean_q_line_random": [0.4, 0.4, 0.4, 0.4, 0.4],
                    }
                    for name in ("student_critic", "base_critic")
                },
            }
            critic_path = work / "critic_fixture.json"
            critic_path.write_text(json.dumps(critic_summary), encoding="utf-8")
            critic_before = critic_path.read_bytes()

            main(
                (
                    "report",
                    "--work-dir",
                    str(work),
                    "--out-dir",
                    str(output),
                    "--doc",
                    str(doc),
                )
            )

            # The frozen JSON is untouched: as-run metadata stays as-run.
            self.assertEqual(critic_path.read_bytes(), critic_before)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                summary["critic_pairs"]["fixture"]["rollout"],
                "logs/probes/critic-teacher-2026-09-16/rollout_fixture.npz",
            )
            # The real _figures ran and found the NPZ beside the selected JSONs.
            for figure in ("return_shares.png", "dq_contrast.png", "q_line_scan.png"):
                with self.subTest(figure=figure):
                    self.assertTrue((output / figure).is_file())


if __name__ == "__main__":
    unittest.main()
