from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "gen_run_inventory.py"
REPO = Path(__file__).resolve().parents[2]

PRODUCER = "logs/rsl_rl/g1_velocity/2026-07-02_23-07-22_flat-ppo-lateral0"


def run_gen(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=True,
    )


class InventoryDiscovery(unittest.TestCase):
    """Synthetic logs/ tree: discovery, exclusion, leaf-collapse, annotations, lineage."""

    def _make_tree(
        self, root: Path, with_reference: bool = False, lineage: str | None = None
    ) -> Path:
        logs = root / "logs"
        # timestamped PPO train run (leaf producer) + its derivative exported/ subdir
        train = (
            logs / "rsl_rl" / "g1_velocity" / "2026-07-02_23-07-22_flat-ppo-lateral0"
        )
        train.mkdir(parents=True)
        (train / "model_1499.pt").write_text("")
        (train / "policy.onnx").write_text("")
        (train / "exported").mkdir()  # must NOT become its own row
        (train / "exported" / "policy.onnx").write_text("")
        # eval cell with a metric json
        ev = logs / "loco_dp_eval" / "flat_blind"
        ev.mkdir(parents=True)
        (ev / "offline_dp.json").write_text("{}")
        # collect dir with manifest
        col = logs / "collect" / "flat_blind"
        col.mkdir(parents=True)
        (col / "manifest.json").write_text("{}")
        (col / "ep_000000.npz").write_text("")
        # dp train dir recognised structurally (checkpoints/ subdir, no artefact file)
        dp = logs / "dp" / "dp_merged_locomotion" / "train"
        dp.mkdir(parents=True)
        (dp / "checkpoints").mkdir()
        # archived run
        arc = logs / "_archive" / "rsl_rl" / "g1_velocity" / "2026-06-15_15-58-05"
        arc.mkdir(parents=True)
        (arc / "model_0.pt").write_text("")
        # a PPO train run whose dir name has NO "ppo" token (e.g. canon expert) —
        # algo must still infer to PPO via the rsl_rl structural default
        canon = logs / "rsl_rl" / "g1_velocity" / "2026-07-11_18-43-18_canon-flat"
        canon.mkdir(parents=True)
        (canon / "model_4999.pt").write_text("")
        # excluded roots — must never appear
        (logs / "wandb" / "offline-run-x").mkdir(parents=True)
        (logs / "wandb" / "offline-run-x" / "manifest.json").write_text("{}")
        (logs / "depth_spike").mkdir()
        (logs / "depth_spike" / "front_depth_env0.png").write_text("")
        (logs / "collect_dump").mkdir()
        (logs / "collect_dump" / "frames.npz").write_text("")
        # optional source reference for the lineage cross-check (hermetic: under root)
        if with_reference:
            cfg = root / "configs" / "nav.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(f"walker_path: {PRODUCER}\n")
            bundle = root / "configs" / "artifacts" / "planned.json"
            bundle.parent.mkdir(parents=True, exist_ok=True)
            bundle.write_text(f'{{"path": "scaldp-{PRODUCER}"}}\n')
        return logs

    def _annot(self, root: Path, lineage: str | None) -> Path:
        ann = root / "ann.csv"
        lin = f'"{lineage}"' if lineage else ""
        ann.write_text(
            "path,run_id,wandb,job_id,notes,lineage\n"
            f"{PRODUCER},R1,nefsygx6,14087522,,{lin}\n"
        )
        return ann

    def test_discovery_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lin = "model_1499.pt → walker for N2/N3 (2026-07-10)"
            self._make_tree(root, with_reference=True, lineage=lin)
            ann = self._annot(root, lin)
            out_md, out_csv = root / "inv.md", root / "inv-full.csv"
            run_gen(
                "--repo-root",
                str(root),
                "--logs-root",
                str(root / "logs"),
                "--annotations",
                str(ann),
                "--out-md",
                str(out_md),
                "--out-csv",
                str(out_csv),
            )
            with out_csv.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            paths = {r["path"] for r in rows}
            # expected leaves present
            self.assertIn(PRODUCER, paths)
            self.assertIn("logs/loco_dp_eval/flat_blind", paths)
            self.assertIn("logs/collect/flat_blind", paths)
            self.assertIn("logs/dp/dp_merged_locomotion/train", paths)
            self.assertIn("logs/_archive/rsl_rl/g1_velocity/2026-06-15_15-58-05", paths)
            # derivative / excluded / non-leaf dirs absent
            self.assertNotIn(PRODUCER + "/exported", paths)
            self.assertFalse(any(p.startswith("logs/wandb") for p in paths))
            self.assertFalse(any(p.startswith("logs/depth_spike") for p in paths))
            self.assertFalse(any(p.startswith("logs/collect_dump") for p in paths))
            # annotation joined
            r1 = next(r for r in rows if r["run_id"] == "R1")
            self.assertEqual(r1["wandb"], "nefsygx6")
            self.assertEqual(r1["job_id"], "14087522")
            self.assertEqual(r1["type"], "train")
            self.assertEqual(r1["algo"], "PPO")
            # a no-token rsl_rl PPO run (canon expert) infers PPO via the structural default
            canon = next(r for r in rows if "canon-flat" in r["path"])
            self.assertEqual(canon["algo"], "PPO")
            # lineage + referenced_by populated; not flagged as a gap
            self.assertEqual(r1["lineage"], lin)
            self.assertIn("configs/nav.yaml", r1["referenced_by"])
            self.assertNotIn("configs/artifacts", r1["referenced_by"])
            # archived typed correctly
            arc = next(r for r in rows if "_archive" in r["path"])
            self.assertEqual(arc["type"], "archived")
            # MD: clickable cross-link + lineage cell + NO lineage-gap warning
            md = out_md.read_text()
            self.assertIn("[R1](run-details.md#R1)", md)
            self.assertIn("Used in", md)
            self.assertIn(lin, md)
            self.assertNotIn("Lineage gap", md)

    def test_check_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_tree(root)
            ann = self._annot(root, None)
            out_md, out_csv = root / "inv.md", root / "inv-full.csv"
            run_gen(
                "--repo-root",
                str(root),
                "--logs-root",
                str(root / "logs"),
                "--annotations",
                str(ann),
                "--out-md",
                str(out_md),
                "--out-csv",
                str(out_csv),
            )
            # second invocation in --check mode must report clean (exit 0)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--check",
                    "--repo-root",
                    str(root),
                    "--logs-root",
                    str(root / "logs"),
                    "--annotations",
                    str(ann),
                    "--out-md",
                    str(out_md),
                    "--out-csv",
                    str(out_csv),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_stale_annotation_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_tree(root)
            ann = root / "ann.csv"
            ann.write_text(
                "path,run_id,wandb,job_id,notes,lineage\n"
                "logs/does/not/exist,R9,,99999,ghost,\n"
            )
            out_md, out_csv = root / "inv.md", root / "inv-full.csv"
            # stale annotation -> non-zero exit + MD warning block
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(root),
                    "--logs-root",
                    str(root / "logs"),
                    "--annotations",
                    str(ann),
                    "--out-md",
                    str(out_md),
                    "--out-csv",
                    str(out_csv),
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("logs/does/not/exist", out_md.read_text())

    def test_lineage_gap_flagged(self):
        """Producer referenced in source but with no lineage annotation -> flagged."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_tree(root, with_reference=True)  # configs/nav.yaml references it
            ann = self._annot(root, None)  # ...but no lineage provided
            out_md, out_csv = root / "inv.md", root / "inv-full.csv"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(root),
                    "--logs-root",
                    str(root / "logs"),
                    "--annotations",
                    str(ann),
                    "--out-md",
                    str(out_md),
                    "--out-csv",
                    str(out_csv),
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            md = out_md.read_text()
            self.assertIn("Lineage gap", md)
            self.assertIn(PRODUCER, md)
            # referenced_by still recorded in the full CSV for the machine view
            with out_csv.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            r1 = next(r for r in rows if r["run_id"] == "R1")
            self.assertIn("configs/nav.yaml", r1["referenced_by"])


class InventoryRealRepoSmoke(unittest.TestCase):
    """Light check against the actual repo logs/ (structure-coupled, not mtime)."""

    def test_known_paths_and_exclusions(self):
        out_csv = REPO / "docs" / "continuous" / "run-inventory-full.csv"
        with out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        paths = {r["path"] for r in rows}
        self.assertIn(PRODUCER, paths)
        # archived dirs present
        self.assertTrue(any("_archive" in p for p in paths), "archived rows missing")
        # excluded roots absent
        self.assertFalse(any(p.startswith("logs/wandb") for p in paths))
        self.assertFalse(any(p.startswith("logs/depth_spike") for p in paths))
        # R-series velocity runs annotated
        self.assertTrue(any(r["run_id"] == "R1" for r in rows))
        # R1-flat is the frozen walker: lineage + config references both present
        r1flat = next(r for r in rows if r["path"] == PRODUCER)
        self.assertIn("walker", r1flat["lineage"])
        self.assertIn("configs/nav_stage1.yaml", r1flat["referenced_by"])
        # N3b cross-link renders (anchor added to run-details.md)
        md = (REPO / "docs" / "continuous" / "run-inventory.md").read_text()
        self.assertIn("[N3b](run-details.md#N3b)", md)


if __name__ == "__main__":
    unittest.main()
