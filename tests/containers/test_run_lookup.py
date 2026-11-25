"""Locked campaign-cell identity, without Slurm or a container."""

import subprocess
import tempfile
import unittest
from pathlib import Path

LOOKUP = Path(__file__).resolve().parents[2] / "containers/kit/run-lookup.sh"


class RunLookupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def lookup(self, cell="0", seed="0", job="101", name="trudi-base-stairs-s0-job101"):
        return subprocess.run(
            [
                "bash",
                str(LOOKUP),
                str(self.root),
                "2026-09-26-test",
                cell,
                seed,
                job,
                name,
            ],
            capture_output=True,
            text=True,
        )

    def test_first_leg_and_later_leg_keep_name_directory_and_first_job(self):
        first = self.lookup()
        self.assertEqual(first.returncode, 0, first.stderr)
        name, directory, state = first.stdout.strip().split("\t")
        self.assertEqual(state, "new")
        self.assertTrue(Path(directory).is_dir())
        self.assertEqual(Path(directory).name, name)
        again = self.lookup(job="202", name="different-name")
        self.assertEqual(again.stdout.strip(), f"{name}\t{directory}\texisting")
        self.assertIn(
            "0\t0\ttrudi-base-stairs-s0-job101\t101",
            (self.root / "2026-09-26-test/runs.tsv").read_text(),
        )

    def test_mismatched_seed_and_stale_entry_fail(self):
        self.lookup()
        self.assertIn("locked to seed", self.lookup(seed="1").stderr)
        (self.root / "2026-09-26-test/trudi-base-stairs-s0-job101").rmdir()
        self.assertIn("stale entry", self.lookup().stderr)

    def test_duplicate_cells_and_corrupt_table_fail(self):
        self.lookup()
        table = self.root / "2026-09-26-test/runs.tsv"
        with table.open("a") as stream:
            stream.write("0\t0\tother\t102\n")
        self.assertIn("duplicated cells", self.lookup().stderr)
        table.write_text("broken\n")
        self.assertIn("corrupt", self.lookup().stderr)

    def test_distinct_cells_do_not_share_a_directory(self):
        self.lookup()
        collision = self.lookup(cell="1")
        self.assertNotEqual(collision.returncode, 0)
        self.assertIn("unindexed directory", collision.stderr)

    def test_concurrent_claims_keep_one_row(self):
        argv = [
            "bash",
            str(LOOKUP),
            str(self.root),
            "2026-09-26-test",
            "0",
            "0",
            "101",
            "first",
        ]
        children = [
            subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            for _ in range(4)
        ]
        results = [child.communicate() for child in children]
        self.assertTrue(all(child.returncode == 0 for child in children), results)
        self.assertEqual(
            (self.root / "2026-09-26-test/runs.tsv").read_text().splitlines(),
            [
                "cell\tseed\trun name\tfirst job",
                "0\t0\tfirst\t101",
            ],
        )


if __name__ == "__main__":
    unittest.main()
