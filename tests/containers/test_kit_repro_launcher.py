"""Guards for containers/kit-repro-campaign.sbatch.

Launcher bugs surface at submit time on the cluster, hours after the queue wait, so
they are worth catching here. Modelled on tests/test_kit_action_matching_launchers.py.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "containers" / "kit-repro-campaign.sbatch"
COMMON = ROOT / "containers" / "kit-launch-common.sh"


class SyntaxTests(unittest.TestCase):
    def test_launcher_parses(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(LAUNCHER)]).returncode, 0)

    def test_common_still_parses(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(COMMON)]).returncode, 0)


class HeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = LAUNCHER.read_text()

    def test_time_is_explicit(self):
        # The site default is 10 minutes, so an implicit wall silently kills every cell.
        self.assertIn("#SBATCH --time=", self.text)

    def test_output_is_relative_and_array_aware(self):
        self.assertIn("--output=slurm-logs/%x-%A_%a.out", self.text)

    def test_no_account_line(self):
        self.assertNotIn("#SBATCH --account", self.text)

    def test_goes_through_the_invariants(self):
        # An launcher that skips these is the B1 class of failure kit-launch-common exists
        # to prevent.
        self.assertIn("kit_launch_init", self.text)
        self.assertIn("kit_log_args run_arm.py", self.text)

    def test_binds_the_parent_repo_not_just_the_subdirectory(self):
        # Our arm imports trudi/ and the mjlab backend needs unitree_rl_mjlab/src.
        # Binding only paper-repro/ gives ModuleNotFoundError: No module named 'trudi'.
        self.assertIn('--bind "$REPO:/workspace/scaldp"', self.text)


class DispatchTests(unittest.TestCase):
    def test_kit_log_args_knows_run_arm(self):
        # The entry point is run_arm.py, NOT train.py: kit_log_args dispatches on
        # basename and mjlab's scripts/train.py already owns that key.
        self.assertIn("run_arm.py)", COMMON.read_text())

    def test_paper_repro_is_allowlisted(self):
        # kit_host_layout_guard rejects unrecognised root-level directories.
        self.assertIn("paper-repro", COMMON.read_text())


class MatrixTests(unittest.TestCase):
    def _count(self, **env) -> str:
        import os

        return subprocess.run(
            ["bash", str(LAUNCHER), "--count"],
            capture_output=True,
            text=True,
            env={**os.environ, **env},
        ).stdout

    def test_default_matrix_is_eighty_cells(self):
        # 8 tasks x 2 arms x 5 seeds. If this changes, --array must change with it.
        self.assertIn("80 cells -> sbatch --array=0-79", self._count())

    def test_subsets_recompute_the_range(self):
        out = self._count(TASKS="CartpoleBalance", ARMS="reference", SEEDS="1000")
        self.assertIn("1 cells -> sbatch --array=0-0", out)

    def test_seeds_default_to_the_references_own(self):
        # experiments/dmc_reppo_dime_rev_kl.yaml, first five.
        self.assertIn(
            'SEEDS="${SEEDS:-1000 2000 3000 4000 5000}"', LAUNCHER.read_text()
        )


if __name__ == "__main__":
    unittest.main()


class ExitStatusPropagationTests(unittest.TestCase):
    """Job 6739245_4 core-dumped and recorded COMPLETED 0:0.

    Two independent faults let that happen, and both are guarded here rather than
    trusted: the wait loop threw away the child's status, and the scheduler-kill
    mapping would have laundered an unwarned SIGABRT into a resumable code.
    """

    SBATCH = ROOT / "containers" / "kit-repro-campaign.sbatch"

    def test_the_wait_loop_captures_the_child_status_not_the_negation(self):
        """`if ! wait "$C"; then STATUS=$?; fi` records the status of `!`, always 0."""
        # Comments quote the broken form deliberately, so assert against code only.
        code = "\n".join(
            line
            for line in self.SBATCH.read_text().splitlines()
            if not line.lstrip().startswith("#")
        )
        self.assertNotIn('if ! wait "$CHILD"', code)
        self.assertIn('wait "$CHILD"\n  STATUS=$?', code)

    def test_the_bash_forms_actually_differ(self):
        """The claim above, executed. A child exiting 134 must survive as 134."""

        def run(body: str) -> str:
            return subprocess.run(
                [
                    "bash",
                    "-c",
                    f"(exit 134) & CHILD=$!; STATUS=0; {body}; echo $STATUS",
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

        broken = 'while kill -0 "$CHILD" 2>/dev/null; do if ! wait "$CHILD"; then STATUS=$?; fi; done'
        fixed = 'while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; STATUS=$?; done'
        self.assertEqual(run(broken), "0")
        self.assertEqual(run(fixed), "134")

    def test_the_kill_mapping_requires_a_warning_first(self):
        """An unwarned signal death is a crash, not a resumable scheduler kill."""
        script = self.SBATCH.read_text()
        self.assertIn('[ "$STATUS" -gt 128 ] && [ "${WARNED:-0}" -eq 1 ]', script)
        self.assertIn("WARNED=1", script)

    def test_a_clean_exit_must_leave_a_checkpoint(self):
        """Exiting 0 with nothing on disk is the contradiction that went unnoticed."""
        script = self.SBATCH.read_text()
        self.assertIn("FAILED INVARIANT", script)
        self.assertIn("exit 77", script)
