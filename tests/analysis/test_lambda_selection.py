"""D7.3 λ selection: seed-iqm/v1, the CI-overlap tie-break, and input refusals.

The 42-run tests read the real final campaign env and recipes; only the run
directories are synthetic and the managed-grid reader is patched with typed
assets, so these tests prove matching, refusal and selection, not saved-byte
verification (the managed-grid reader tests own that). `RealSmokeTests` runs
the command on the four KIT 7789033 smoke copybacks when they exist locally.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scaldp.analysis import lambda_selection as ls
from scaldp.analysis.adapters.managed_grid import CANDIDATES_KEY, RESCORE_KEY, overlay_rescore
from scaldp.analysis import seed_statistics as st
from scaldp.analysis.errors import AnalysisError
from scaldp.analysis.metrics import AdapterResult

ROOT = Path(__file__).resolve().parents[2]
FINAL_ENV = ROOT / "containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env"
SMOKE_ENV = ROOT / "containers/kit/campaigns/2026-10-17-go2-depth-final-smoke.env"
CAMPAIGN = "2026-10-17-go2-depth-final-mixed"
TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
BUDGET = 150_000_000
FINAL = 150_208_512  # 573 rollouts of 2048 envs x 128 steps
LAMBDAS = {"kd1": 0.005, "kd2": 0.01, "kd3": 0.02, "am1": 0.1, "am2": 1.0, "am3": 10.0}


class SeedStatisticsTests(unittest.TestCase):
    def test_quantile_weights_keep_every_seed_for_small_n(self):
        np.testing.assert_allclose(st.iqm_weights(1), [1.0])
        np.testing.assert_allclose(st.iqm_weights(3), [1 / 6, 2 / 3, 1 / 6])
        np.testing.assert_allclose(st.iqm_weights(4), [0, 0.5, 0.5, 0])
        np.testing.assert_allclose(st.iqm_weights(5), [0, 0.3, 0.4, 0.3, 0])

    def test_iqm_is_order_free_and_refuses_non_finite(self):
        self.assertAlmostEqual(st.iqm([6.0, 0.0, 12.0]), 6.0)
        self.assertAlmostEqual(st.iqm([0.0, 6.0, 0.0]), 1.0)  # sorted 0, 0, 6: 6 x 1/6
        with self.assertRaises(ValueError):
            st.iqm([1.0, float("nan"), 2.0])

    def test_bootstrap_is_seeded_and_needs_two_seeds(self):
        values = [1.0, 2.0, 4.0]
        self.assertEqual(st.bootstrap_iqm_ci(values), st.bootstrap_iqm_ci(values))
        low, high = st.bootstrap_iqm_ci(values)
        self.assertLessEqual(low, st.iqm(values))
        self.assertGreaterEqual(high, st.iqm(values))
        self.assertGreaterEqual(low, 1.0)
        self.assertLessEqual(high, 4.0)
        self.assertIsNone(st.bootstrap_iqm_ci([3.0]))
        self.assertEqual(st.bootstrap_iqm_ci([2.0, 2.0, 2.0]), (2.0, 2.0))


def row(lam, iqm, ci):
    return ls.LambdaRow(lam=lam, cell="c", seeds=[0, 1, 2], values=[iqm] * 3, iqm=iqm, ci=ci)


class TieBreakTests(unittest.TestCase):
    def test_smallest_overlapping_lambda_beats_the_best(self):
        best, selected, reason = ls.choose(
            [row(0.005, 9.0, (8.0, 10.5)), row(0.01, 9.5, (8.5, 11.0)), row(0.02, 10.0, (9.0, 11.0))]
        )
        self.assertEqual((best, selected), (0.02, 0.005))
        self.assertIn("smaller λ wins", reason)

    def test_disjoint_cis_keep_the_best(self):
        best, selected, _ = ls.choose(
            [row(0.1, 1.0, (0.5, 1.5)), row(1.0, 2.0, (1.6, 2.4)), row(10.0, 5.0, (4.0, 6.0))]
        )
        self.assertEqual((best, selected), (10.0, 10.0))

    def test_only_lambdas_overlapping_the_best_are_candidates(self):
        best, selected, _ = ls.choose(
            [row(0.005, 1.0, (0.0, 2.0)), row(0.01, 4.0, (3.0, 5.0)), row(0.02, 5.0, (4.5, 6.0))]
        )
        self.assertEqual((best, selected), (0.02, 0.01))

    def test_larger_lambda_overlapping_a_small_best_does_not_win(self):
        best, selected, _ = ls.choose(
            [row(0.1, 5.0, (4.0, 6.0)), row(1.0, 4.9, (3.9, 5.9)), row(10.0, 1.0, (0.0, 2.0))]
        )
        self.assertEqual((best, selected), (0.1, 0.1))

    def test_touching_endpoints_overlap_and_exact_ties_go_small(self):
        _, selected, _ = ls.choose([row(0.01, 1.0, (0.0, 2.0)), row(0.02, 3.0, (2.0, 4.0))])
        self.assertEqual(selected, 0.01)
        best, selected, _ = ls.choose([row(0.01, 3.0, (2.9, 3.1)), row(0.02, 3.0, (2.9, 3.1))])
        self.assertEqual((best, selected), (0.01, 0.01))

    def test_missing_ci_refuses_when_lambdas_compete(self):
        with self.assertRaises(ls.SelectionRefused) as caught:
            ls.choose([row(0.01, 1.0, None), row(0.02, 2.0, (1.0, 3.0))])
        self.assertIn(st.INSUFFICIENT_SEEDS, str(caught.exception))
        self.assertEqual(ls.choose([row(0.01, 1.0, None)])[1], 0.01)


def grid_asset(score, *, seed, profile, conditions=("mixed",), final=FINAL, total=BUDGET):
    cells = []
    for transitions in (15_000_000 + 0, final):
        for condition in conditions if transitions == final else ("mixed",):
            for number in (0, 3):
                cells.append(
                    {
                        "transitions": transitions,
                        "condition": condition,
                        "protocol": "terrain_subset_v1",
                        "observation_profile": "depth",
                        "declared_rows": [0, 3],
                        "declared_row_weights": [0.5, 0.5],
                        "row": number,
                        "condition_fingerprint": "f" * 64,
                        "metrics": {
                            ls.METRIC: {
                                "unit": ls.UNIT,
                                "mean": score + (0.5 if number else -0.5),
                                "valid_count": 100,
                                "requested_count": 100,
                            }
                        },
                    }
                )
    return {
        "grid": {"checkpoints": [15_000_000, final], "requested_total_transitions": total},
        "training": {"training_seed": seed, "profile": profile, "training_task_id": TASK},
        "cells": cells,
    }


class Campaign:
    """42 synthetic run directories of the real final design."""

    def __init__(self, root: Path, scores):
        self.root = root
        self.design = ls.load_design(FINAL_ENV, ROOT)
        self.assets: dict[Path, dict] = {}
        self.scores = scores
        for cell in self.design.cells:
            self.write(cell)

    def write(self, cell, name=None, **overrides):
        run = self.root / CAMPAIGN / (name or f"run-{cell.index:02d}")
        run.mkdir(parents=True)
        config = {
            "algorithm_profile": cell.profile,
            "seed": cell.seed,
            "run_algorithm": cell.run_algorithm,
            "task_id": TASK,
            "recipe_parameters": {"cell": cell.cell, "campaign_values": {}},
            "training": {"total_transitions": overrides.pop("total", BUDGET)},
            "managed_checkpoint_grid": {"condition": "mixed"},
        }
        if cell.lam is not None:
            config["recipe_parameters"]["campaign_values"]["lambda"] = cell.lam
            config[ls.WEIGHT_BLOCKS[cell.arm]] = {"lambda": cell.lam}
        (run / "run_identity.json").write_text(json.dumps({"baseline_config": config}))
        (run / "provenance.json").write_text(json.dumps({"campaign": CAMPAIGN}))
        complete = {"target_transitions": BUDGET, "actual_transitions": overrides.pop("actual", FINAL)}
        if not overrides.pop("unfinished", False):
            (run / "run_complete.json").write_text(json.dumps(complete))
        (run / ls.GRID_DIR).mkdir()
        self.assets[run.resolve()] = grid_asset(
            self.scores(cell), seed=cell.seed, profile=cell.profile, **overrides
        )
        return run

    def reader(self, source, record):
        result = AdapterResult(source_id=source.source_id)
        asset = self.assets[Path(record.run_dir).resolve()]
        # The adapter stamps every cell with its source directory.
        result.typed_assets["managed_grid"] = {
            **asset, "cells": [{**cell, "source": ls.GRID_DIR} for cell in asset["cells"]]
        }
        return result

    def main(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(ls, "read_source", side_effect=self.reader), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            code = ls.main(["--root", str(ROOT), "--jobs", "1", str(self.root), *extra])
        return code, out.getvalue(), err.getvalue()


def designed_scores(cell):
    """Per-seed scores chosen so each arm exercises a different branch.

    TruDi KD: kd3 best but kd1 overlaps it -> 0.005. TruDi AM: am2 best,
    am1 disjoint -> 1.0. Gaussian KD: kd2 best, kd1 disjoint -> 0.01.
    Gaussian AM: am1 best -> 0.1. λ = 0 scores far above, proving it is
    never a candidate.
    """
    jitter = (-1.0, 0.0, 1.0)[cell.seed]
    if cell.arm == "zero":
        return 100.0 + jitter
    base = {
        ("trudi", "kd1"): 9.5, ("trudi", "kd2"): 9.0, ("trudi", "kd3"): 10.0,
        ("trudi", "am1"): 0.0, ("trudi", "am2"): 20.0, ("trudi", "am3"): 5.0,
        ("gaussian", "kd1"): 0.0, ("gaussian", "kd2"): 30.0, ("gaussian", "kd3"): 29.0,
        ("gaussian", "am1"): 50.0, ("gaussian", "am2"): 10.0, ("gaussian", "am3"): 0.0,
    }[(cell.student, cell.cell)]
    return base + jitter


class FinalCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.campaign = Campaign(Path(self.temp.name), designed_scores)

    def tearDown(self):
        self.temp.cleanup()

    def cell(self, index):
        return self.campaign.design.cells[index]

    def test_complete_campaign_prints_scores_selection_and_h1a_line(self):
        json_path = Path(self.temp.name) / "selection.json"
        code, out, err = self.campaign.main("--json", str(json_path))
        self.assertEqual(code, 0, err)
        self.assertIn(
            "H1A_TRUDI_KD_LAMBDA=0.005 H1A_TRUDI_AM_LAMBDA=1.0 "
            "H1A_GAUSSIAN_KD_LAMBDA=0.01 H1A_GAUSSIAN_AM_LAMBDA=0.1",
            out,
        )
        self.assertNotIn("PROOF", out)
        self.assertEqual(out.count("(λ=0 reference, not a candidate)"), 4)
        record = json.loads(json_path.read_text())
        self.assertEqual(len(record["runs"]), 42)
        for selection in record["selections"]:
            self.assertEqual(len(selection["rows"]), 3)
            for item in selection["rows"]:
                self.assertEqual(item["seeds"], [0, 1, 2])
                self.assertIsNotNone(item["ci95"])
        trudi_kd = record["selections"][0]
        self.assertEqual((trudi_kd["best"], trudi_kd["selected"]), (0.02, 0.005))

    def test_missing_cell_refuses(self):
        run = Path(self.temp.name) / CAMPAIGN / "run-07"
        (run / "run_identity.json").unlink()
        code, out, err = self.campaign.main()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("missing cell 7: configs/trudi/final_go2_depth_mixed_trudi_kd2.yaml seed 1", err)

    def test_duplicate_run_refuses(self):
        self.campaign.write(self.cell(12), name="run-12-retry")
        code, _, err = self.campaign.main()
        self.assertEqual(code, 2)
        self.assertIn("cell 12: configs/trudi/final_go2_depth_mixed_trudi_am1.yaml seed 0 has 2 runs", err)

    def test_unfinished_and_non_final_checkpoints_refuse(self):
        for index, kwargs in ((3, {"unfinished": True}), (4, {"final": 135_004_160})):
            run = Path(self.temp.name) / CAMPAIGN / f"run-{index:02d}"
            shutil.rmtree(run)
            self.campaign.write(self.cell(index), **kwargs)
        code, _, err = self.campaign.main()
        self.assertEqual(code, 2)
        self.assertIn("run-03: no run_complete.json; the run has not finished", err)
        self.assertIn("run-04: last grid checkpoint 135004160 is not the final checkpoint", err)

    def test_wrong_condition_refuses(self):
        shutil.rmtree(Path(self.temp.name) / CAMPAIGN / "run-30")
        self.campaign.write(self.cell(30), conditions=("stairs", "slopes"))
        code, _, err = self.campaign.main()
        self.assertEqual(code, 2)
        self.assertIn("run-30: final checkpoint 150208512 has no 'mixed' condition", err)

    def test_short_budget_refuses_outside_proof_mode(self):
        shutil.rmtree(Path(self.temp.name) / CAMPAIGN / "run-00")
        self.campaign.write(self.cell(0), total=384)
        code, _, err = self.campaign.main()
        self.assertEqual(code, 2)
        self.assertIn("run-00: trained budget 384 is not the campaign's 150000000", err)

    def test_reader_refusal_and_foreign_runs_are_named(self):
        def refuse(source, record):
            if Path(record.run_dir).name == "run-41":
                raise AnalysisError("managed grid 'grid': grid state is 'partial'")
            return self.campaign.reader(source, record)

        other = Path(self.temp.name) / "other" / "x"
        other.mkdir(parents=True)
        (other / "run_identity.json").write_text(json.dumps({"baseline_config": {}}))
        (other / "provenance.json").write_text(json.dumps({"campaign": "elsewhere"}))
        with patch.object(ls, "read_source", side_effect=refuse):
            with self.assertRaises(ls.SelectionRefused) as caught:
                ls.run_selection(FINAL_ENV, [Path(self.temp.name) / CAMPAIGN], root=ROOT)
            self.assertIn("run-41: managed grid 'grid': grid state is 'partial'", str(caught.exception))
            with self.assertRaises(ls.SelectionRefused) as caught:
                ls.run_selection(FINAL_ENV, [Path(self.temp.name)], root=ROOT)
            self.assertIn("run of campaign 'elsewhere'", str(caught.exception))

    def test_a_recipe_with_another_protocol_refuses(self):
        design = self.campaign.design
        changed = dict(design.cells[5].protocol, tie_break="larger_lambda")
        cells = list(design.cells)
        cells[5] = ls.DesignCell(**{**cells[5].__dict__, "protocol": changed})
        reasons = ls.check_protocol(ls.Design(design.campaign, design.task_id, tuple(cells)), proof=False)
        self.assertEqual(len(reasons), 1)
        self.assertIn("'tie_break': 'larger_lambda'", reasons[0])


RESCORE = "rescore-waves_surface_lift_v1"


class RescoreSourceTests(unittest.TestCase):
    """H-E159: waves and mixed come from rescore-*/ when every run has one."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.campaign = Campaign(Path(self.temp.name), designed_scores)
        self.runs = sorted((Path(self.temp.name) / CAMPAIGN).iterdir())
        self.record = {
            "state": "complete",
            "kind": "rescore",
            "scope": {"conditions": ["mixed"], "rows": [0, 3]},
            "spawn_rule": {"id": "waves_surface_lift_v1"},
        }

    def tearDown(self):
        self.temp.cleanup()

    def add_rescore(self, run, name=RESCORE, shift=1000.0):
        (run / name).mkdir()
        (run / name / "grid.json").write_text(json.dumps(self.record))
        base = self.campaign.assets[run.resolve()]
        cells = []
        for cell in base["cells"]:
            if cell["transitions"] == FINAL and cell["condition"] == "mixed":
                item = cell["metrics"][ls.METRIC]
                cells.append(dict(cell, metrics={ls.METRIC: dict(item, mean=item["mean"] + shift)}))
        grid = {**base["grid"], "checkpoints": [FINAL]}
        self.campaign.assets[(run / name).resolve()] = {**base, "grid": grid, "cells": cells}

    def reader(self, source, record):
        """Stands in for the managed-grid adapter, overlay included."""
        run = Path(source.resolved_path).parent
        base = self.campaign.assets[run.resolve()]
        found = sorted(p for p in run.iterdir() if p.name.startswith("rescore-"))
        result = AdapterResult(source_id=source.source_id)
        if source.artifact_map.get(RESCORE_KEY) == "off" or not found:
            asset = {**base, "cells": [{**c, "source": ls.GRID_DIR} for c in base["cells"]]}
        else:
            record_json = json.loads((found[0] / "grid.json").read_text())
            asset = overlay_rescore(
                base, self.campaign.assets[found[0].resolve()], record_json,
                rescore_label=found[0].name,
            )
        result.typed_assets["managed_grid"] = asset
        return result

    def main(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(ls, "read_source", side_effect=self.reader), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            code = ls.main(["--root", str(ROOT), "--jobs", "1", str(self.campaign.root), *extra])
        return code, out.getvalue(), err.getvalue()

    def test_every_run_rescored_reads_mixed_from_the_rescore(self):
        for run in self.runs:
            self.add_rescore(run)
        json_path = Path(self.temp.name) / "selection.json"
        code, out, err = self.main("--json", str(json_path))
        self.assertEqual(code, 0, err)
        self.assertIn(f"sources: mixed from {RESCORE}/; every other condition from managed-grid/", out)
        record = json.loads(json_path.read_text())
        first = record["runs"][0]
        self.assertEqual(first["rescore"], RESCORE)
        self.assertEqual(first["cell_sources"], {"mixed r0": RESCORE, "mixed r3": RESCORE})
        self.assertGreater(first["score"], 900.0)
        # --grid-only ignores the re-score and gives back the managed-grid numbers.
        code, out, err = self.main("--grid-only", "--json", str(json_path))
        self.assertEqual(code, 0, err)
        self.assertIn("sources: every condition from managed-grid/", out)
        record = json.loads(json_path.read_text())
        self.assertLess(record["runs"][0]["score"], 900.0)
        self.assertEqual(record["runs"][0]["cell_sources"]["mixed r0"], "managed-grid")

    def test_the_rescore_binds_to_its_own_deploy_receipt(self):
        for run in self.runs:
            self.add_rescore(run)
        receipts = []
        for name in ("training", "rescore-a", "rescore-b"):
            receipt = Path(self.temp.name) / name / "runtime-evidence.json"
            receipt.parent.mkdir()
            receipt.write_text("{}")
            receipts.append(receipt)
        seen = []

        def reader(source, record):
            seen.append(dict(source.artifact_map))
            return self.reader(source, record)

        with patch.object(ls, "read_source", side_effect=reader):
            ls.run_selection(
                FINAL_ENV, [self.campaign.root], root=ROOT,
                evidence=receipts[0], rescore_evidence=receipts[1:],
            )
            self.assertEqual(
                seen[0][CANDIDATES_KEY], os.pathsep.join(str(r) for r in receipts)
            )
            self.assertNotIn(RESCORE_KEY, seen[0])
            seen.clear()
            ls.run_selection(FINAL_ENV, [self.campaign.root], root=ROOT, grid_only=True)
            self.assertEqual(seen[0][RESCORE_KEY], "off")
            self.assertNotIn(CANDIDATES_KEY, seen[0])

    def test_runs_with_and_without_a_rescore_refuse(self):
        for run in self.runs[:5]:
            self.add_rescore(run)
        code, out, err = self.main()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("runs read different sources for the re-scored conditions", err)
        self.assertIn("pass --grid-only", err)
        code, _, err = self.main("--grid-only")
        self.assertEqual(code, 0, err)

    def test_two_rescores_in_one_run_refuse(self):
        for run in self.runs:
            self.add_rescore(run)
        self.add_rescore(self.runs[3], name="rescore-other")
        code, _, err = self.main()
        self.assertEqual(code, 2)
        self.assertIn("2 re-score directories", err)

    def test_a_rescore_missing_a_row_refuses_the_run(self):
        for run in self.runs:
            self.add_rescore(run)
        asset = self.campaign.assets[(self.runs[7] / RESCORE).resolve()]
        asset["cells"] = [c for c in asset["cells"] if c["row"] != 3]
        code, _, err = self.main()
        self.assertEqual(code, 2)
        self.assertIn("never takes rows from two sources", err)


SMOKE = Path(
    "/HOME_PLACEHOLDER/projects/uni/thesis/scaldp/logs/kit/2026-10-17-supervisor-package-proof-7789033/transferred"
)


@unittest.skipUnless(SMOKE.is_dir(), "KIT 7789033 smoke copybacks are local-only")
class RealSmokeTests(unittest.TestCase):
    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ls.main(["--root", str(ROOT), "--campaign", str(SMOKE_ENV), *args])
        return code, out.getvalue(), err.getvalue()

    def test_four_family_smoke_runs_through_the_verified_reader(self):
        code, out, err = self.run_main("--proof", str(SMOKE / "2026-10-17-go2-depth-final-smoke"))
        self.assertEqual(code, 0, err)
        self.assertTrue(out.startswith("PROOF ONLY"))
        self.assertIn("final checkpoint (384 transitions)", out)
        self.assertIn("# PROOF ONLY, never submit: H1A_TRUDI_KD_LAMBDA=0.01", out)

    def test_smoke_without_proof_flag_refuses_on_the_missing_protocol(self):
        code, out, err = self.run_main(str(SMOKE / "2026-10-17-go2-depth-final-smoke"))
        self.assertEqual((code, out), (2, ""))
        self.assertEqual(err.count("no selection_protocol declared"), 4)


if __name__ == "__main__":
    unittest.main()
