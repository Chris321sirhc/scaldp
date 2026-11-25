from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "containers/kit-wandb-sync.sh"
TEXT = SCRIPT.read_text(encoding="utf-8")


def _extract(function: str) -> str:
    """The function's source, lifted out of a script that cannot be sourced.

    `kit-wandb-sync.sh` runs on `source`: it pulls in kit-env.sh, demands a key and then
    syncs. Testing the helpers for real means cutting them out rather than importing.
    """
    start = TEXT.index(f"{function}() {{")
    end = TEXT.index("\n}\n", start) + len("\n}\n")
    return TEXT[start:end]


class RunIdOfDirTests(unittest.TestCase):
    """The id is read from `run-<id>.wandb`, not split out of the directory name."""

    def _run_id_of(self, dir_name: str, datastore: str) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / dir_name
            run_dir.mkdir()
            (run_dir / datastore).touch()
            return subprocess.run(
                [
                    "bash",
                    "-c",
                    _extract("run_id_of_dir") + f'\nrun_id_of_dir "{run_dir}"',
                ],
                capture_output=True,
                text=True,
            )

    def test_it_reads_the_id_from_the_datastore_filename(self) -> None:
        result = self._run_id_of(
            "offline-run-20260903_213154-72e7b9p3", "run-72e7b9p3.wandb"
        )
        self.assertEqual(result.stdout, "72e7b9p3")

    def test_an_id_containing_a_dash_survives(self) -> None:
        """Splitting the directory name on '-' would return 'b' and target another run."""
        result = self._run_id_of("offline-run-20260903_213154-a-b", "run-a-b.wandb")
        self.assertEqual(result.stdout, "a-b")

    def test_a_directory_without_a_datastore_fails_rather_than_guessing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                ["bash", "-c", _extract("run_id_of_dir") + f'\nrun_id_of_dir "{tmp}"'],
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")


class AppendModeContractTests(unittest.TestCase):
    def test_the_script_parses(self) -> None:
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_append_mode_passes_the_id_and_the_append_flag(self) -> None:
        self.assertIn('wandb sync --append --id "$run_id"', TEXT)

    def test_append_reports_the_history_it_moved(self) -> None:
        """`wandb sync` prints "done" whether or not a row was ingested, so the mode
        compares the server's history step either side and fails when nothing moved."""
        self.assertIn('before="$(server_history_step "$run_id")"', TEXT)
        self.assertIn('after="$(server_history_step "$run_id")"', TEXT)
        self.assertIn('if [ "$before" = "$after" ]; then', TEXT)

    def test_the_plain_path_refuses_a_run_that_already_has_history(self) -> None:
        """The 2026-09-04 loss: a plain sync into a populated run keeps the old history
        and overwrites everything else, so the charts freeze at the previous budget."""
        self.assertIn("kit-wandb-sync.sh append <offline-run-dir>...", TEXT)
        guard = TEXT[TEXT.index("blocked=()") : TEXT.index("# No --nv:")]
        self.assertIn("exit 1", guard)

    def test_an_unreachable_api_blocks_instead_of_syncing(self) -> None:
        """Fail closed: the sync needs the same network, so 'unknown' is never a pass."""
        self.assertIn("unknown)", TEXT)
        self.assertIn("Refusing rather", TEXT)

    def test_only_unsynced_directories_are_inspected(self) -> None:
        """`--sync-all` picks up exactly those, so the guard must look at the same set."""
        self.assertIn('[ -e "${datastore}.synced" ] && continue', TEXT)


if __name__ == "__main__":
    unittest.main()
