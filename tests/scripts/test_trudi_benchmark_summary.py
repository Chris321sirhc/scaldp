from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts")]

import summarize_trudi_benchmark as summarizer  # noqa: E402


def _contract(ratified: bool = True) -> dict:
    return {
        "ratified": ratified,
        "comparison": {
            "differences": [
                {"policy": "ppo_baseline", "reference": "inherited_expert"},
                {"policy": "ctrudi", "reference": "ppo_baseline"},
            ]
        },
        "protocol": {
            "episodes": 100,
            "sampler": "ode",
            "terrain_seed": 0,
            "command_seed": 0,
        },
        "statistics": {
            "bootstrap_samples": 500,
            "bootstrap_seed": 42,
            "pairing": "none",
            "pooling": "seed_stratified",
        },
        "terrains": [{"terrain": "stairs", "task": "Unitree-G1-Stairs-Noisy"}],
        "policies": {
            "inherited_expert": {"training_seeds": [None]},
            "ppo_baseline": {"training_seeds": [0, 1, 2]},
            "ctrudi": {"training_seeds": [0, 1, 2]},
        },
    }


def _write_cell(
    root: Path,
    policy: str,
    terrain: str,
    seed,
    *,
    episodes: int = 100,
    mean: float = 500.0,
    task: str = "Unitree-G1-Stairs-Noisy",
    detail: bool = True,
) -> Path:
    rng = np.random.default_rng(abs(hash((policy, seed))) % 2**32)
    lengths = rng.normal(mean, 25.0, episodes)
    report = {
        "task_id": task,
        "policy": policy,
        "training_seed": seed,
        "episodes": episodes,
        "policy_latency_p95_ms": 3.0,
    }
    if detail:
        report["episodes_detail"] = {
            "return": list(rng.normal(0.0, 1.0, episodes)),
            "length": list(lengths),
            "terminated": [1] * episodes,
        }
    path = root / terrain / f"{policy}-s{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


class BenchmarkSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _populate(
        self,
        policies=(
            ("inherited_expert", [None]),
            ("ppo_baseline", [0, 1, 2]),
            ("ctrudi", [0, 1, 2]),
        ),
        **overrides,
    ) -> None:
        for policy, seeds in policies:
            for seed in seeds:
                _write_cell(self.root, policy, "stairs", seed, **overrides)

    def _run_raw(self, contract: dict):
        contract_path = self.root / "contract.yaml"
        # sort_keys=False: a real YAML document preserves mapping order, and the
        # summarizer derives arm order from `policies:` declaration order. Sorting
        # here would test an alphabetical order the real contract never has.
        contract_path.write_text(
            yaml.safe_dump(contract, sort_keys=False), encoding="utf-8"
        )
        out = self.root / "out"
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/summarize_trudi_benchmark.py"),
                "--eval-root",
                str(self.root),
                "--contract",
                str(contract_path),
                "--out-root",
                str(out),
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )

    def _run(self, contract: dict) -> dict:
        result = self._run_raw(contract)
        # Surfaced rather than swallowed: a CalledProcessError that hides the child's
        # traceback turns a one-line bug into a debugging session.
        self.assertEqual(result.returncode, 0, f"summarizer failed:\n{result.stderr}")
        return json.loads((self.root / "out" / "summary.json").read_text())

    def test_unratified_contract_is_refused(self) -> None:
        """The protocol must be fixed before the numbers are seen."""
        self._populate()
        contract_path = self.root / "contract.yaml"
        contract_path.write_text(
            yaml.safe_dump(_contract(ratified=False)), encoding="utf-8"
        )
        with self.assertRaises(ValueError) as caught:
            summarizer._load_contract(contract_path)
        self.assertIn("unratified", str(caught.exception))

    def test_incomplete_cell_raises_rather_than_averaging(self) -> None:
        """A quietly-short cell turns a three-seed claim into a one-seed claim."""
        self._populate()
        (self.root / "stairs" / "ppo_baseline-s2.json").unlink()
        with self.assertRaises(ValueError) as caught:
            self._runner_validate()
        self.assertIn("expected training seeds", str(caught.exception))

    def _runner_validate(self) -> None:
        paths = summarizer._discover(self.root, "ppo_baseline", "stairs")
        reports = [summarizer._load_cell(p) for p in paths]
        summarizer._validate_cell(
            "ppo_baseline", "stairs", reports, [0, 1, 2], "Unitree-G1-Stairs-Noisy"
        )

    def test_task_mismatch_is_caught(self) -> None:
        """G1 after the fact: a cell assembled from a clean-terrain evaluation."""
        self._populate()
        _write_cell(self.root, "ppo_baseline", "stairs", 2, task="Unitree-G1-Stairs")
        with self.assertRaises(ValueError) as caught:
            self._runner_validate()
        self.assertIn("contract declares", str(caught.exception))

    def test_missing_episode_detail_is_refused(self) -> None:
        """An evaluation without the per-episode record cannot carry an interval."""
        self._populate(detail=False)
        with self.assertRaises(ValueError) as caught:
            summarizer._load_cell(self.root / "stairs" / "ppo_baseline-s0.json")
        self.assertIn("episodes_detail", str(caught.exception))

    def test_summary_reports_all_three_policies_and_both_differences(self) -> None:
        self._populate()
        summary = self._run(_contract())
        cell = summary["terrains"]["stairs"]
        self.assertEqual(
            sorted(cell["policies"]), ["ctrudi", "inherited_expert", "ppo_baseline"]
        )
        self.assertEqual(
            sorted(cell["differences"]),
            ["ctrudi - ppo_baseline", "ppo_baseline - inherited_expert"],
        )
        for agg in cell["policies"].values():
            low, high = agg["length"]["ci95"]
            self.assertLess(low, agg["length"]["estimate"])
            self.assertGreater(high, agg["length"]["estimate"])

    def test_fourth_contract_policy_reaches_every_table(self) -> None:
        """Regression for the E6 defect: a declared fourth arm may not be dropped.

        Before the fix the fourth policy was enumerated, validated and aggregated
        with the rest, then silently absent from the markdown table, the CSV rows
        and the stdout block, because all three iterated a hard-coded POLICY_ORDER.
        """
        contract = _contract()
        contract["policies"]["unified_student"] = {"training_seeds": [0, 1]}
        self._populate(
            policies=(
                ("inherited_expert", [None]),
                ("ppo_baseline", [0, 1, 2]),
                ("ctrudi", [0, 1, 2]),
                ("unified_student", [0, 1]),
            )
        )
        summary = self._run(contract)

        cell = summary["terrains"]["stairs"]
        self.assertIn("unified_student", cell["policies"])
        self.assertEqual(cell["policies"]["unified_student"]["seeds"], [0, 1])

        csv_text = (self.root / "out" / "summary.csv").read_text(encoding="utf-8")
        csv_rows = [line for line in csv_text.strip().splitlines()[1:]]
        self.assertEqual(
            len(csv_rows), 4
        )  # one row per declared arm, no more, no fewer
        self.assertEqual(
            [line.split(",")[2] for line in csv_rows],
            ["inherited_expert", "ppo_baseline", "ctrudi", "unified_student"],
        )

        md_text = (self.root / "out" / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| unified_student |", md_text)
        self.assertEqual(
            len(
                [
                    line
                    for line in md_text.splitlines()
                    if line.startswith("| ppo_baseline | ")
                    or line.startswith("| ctrudi | ")
                    or line.startswith("| unified_student | ")
                    or line.startswith("| inherited_expert | ")
                ]
            ),
            4,
        )

    def test_reference_arm_shape_differences_every_other_policy(self) -> None:
        """The new draft shape: no comparison block, statistics.reference_arm instead."""
        contract = _contract()
        del contract["comparison"]
        contract["statistics"]["reference_arm"] = "ppo_baseline"
        self._populate()
        summary = self._run(contract)
        self.assertEqual(
            list(summary["terrains"]["stairs"]["differences"]),
            ["inherited_expert - ppo_baseline", "ctrudi - ppo_baseline"],
        )

    def test_reference_arm_pointing_outside_the_policies_is_refused(self) -> None:
        contract = _contract()
        del contract["comparison"]
        contract["statistics"]["reference_arm"] = "not_a_policy"
        self._populate()
        result = self._run_raw(contract)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a declared policy", result.stderr)

    def test_contract_declaring_no_differences_is_refused(self) -> None:
        """Neither comparison.differences nor statistics.reference_arm -> fail closed."""
        contract = _contract()
        del contract["comparison"]
        self._populate()
        result = self._run_raw(contract)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("declares no differences", result.stderr)

    def test_null_seed_arm_validates_and_aggregates(self) -> None:
        """training_seeds: [null] (no seed dimension) must validate and aggregate."""
        contract = _contract()
        contract["policies"]["unified_student"] = {"training_seeds": [None]}
        self._populate(
            policies=(
                ("inherited_expert", [None]),
                ("ppo_baseline", [0, 1, 2]),
                ("ctrudi", [0, 1, 2]),
                ("unified_student", [None]),
            )
        )
        summary = self._run(contract)
        agg = summary["terrains"]["stairs"]["policies"]["unified_student"]
        self.assertEqual(agg["seeds"], [None])
        self.assertEqual(agg["episodes_total"], 100)
        low, high = agg["return"]["ci95"]
        self.assertLess(low, agg["return"]["estimate"])
        self.assertGreater(high, agg["return"]["estimate"])

    def test_family_keyed_terrain_entry_uses_the_same_directory(self) -> None:
        """New draft terrains entries key the family as `family`; layout is unchanged."""
        contract = _contract()
        contract["terrains"] = [{"family": "stairs", "task": "Unitree-G1-Stairs-Noisy"}]
        self._populate()
        summary = self._run(contract)
        self.assertIn("stairs", summary["terrains"])
        self.assertEqual(
            sorted(summary["terrains"]["stairs"]["policies"]),
            ["ctrudi", "inherited_expert", "ppo_baseline"],
        )

    def test_ci_narrows_with_more_episodes(self) -> None:
        """A sanity check that the bootstrap responds to sample size at all."""
        rng = np.random.default_rng(0)

        def width(episodes: int) -> float:
            groups = [rng.normal(500.0, 25.0, episodes) for _ in range(3)]
            boot = summarizer._stratified_draw(groups, np.random.default_rng(1), 2000)
            low, high = np.quantile(boot, (0.025, 0.975))
            return float(high - low)

        self.assertLess(width(2000), width(50))

    def test_difference_of_identical_policies_covers_zero(self) -> None:
        groups = [np.random.default_rng(s).normal(500.0, 25.0, 200) for s in range(3)]
        reports = [
            {"episodes_detail": {"length": list(g)}, "training_seed": i}
            for i, g in enumerate(groups)
        ]
        delta = summarizer._difference(
            reports, reports, "length", np.random.default_rng(3), 2000
        )
        self.assertAlmostEqual(delta["estimate"], 0.0, places=6)
        self.assertLessEqual(delta["ci95"][0], 0.0)
        self.assertGreaterEqual(delta["ci95"][1], 0.0)
        self.assertFalse(delta["excludes_zero"])

    def test_difference_detects_a_real_separation(self) -> None:
        def reports(mean: float):
            return [
                {
                    "episodes_detail": {
                        "length": list(np.random.default_rng(s).normal(mean, 10.0, 200))
                    },
                    "training_seed": s,
                }
                for s in range(3)
            ]

        delta = summarizer._difference(
            reports(600.0), reports(500.0), "length", np.random.default_rng(4), 2000
        )
        self.assertGreater(delta["estimate"], 50.0)
        self.assertTrue(delta["excludes_zero"])


if __name__ == "__main__":
    unittest.main()
