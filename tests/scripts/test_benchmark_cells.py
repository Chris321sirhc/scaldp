"""W4 item E5 tests: generalized benchmark cell enumeration and generic dispatch.

Everything here is synthetic: the NEW contract shape is built in memory (an
unratified contract must not sit in configs/), and the OLD-contract regression
reads the ratified `configs/eval_benchmark.yaml` read-only, asserting the
commands are byte-identical to the pre-E5 behaviour (36 cells; the snapshot
below was captured from the script as it was before generalization).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
except (
    ImportError
) as error:  # Host is intentionally torch-free; run this suite in the sim image.
    raise unittest.SkipTest("PyTorch tests run in unitree-rl-mjlab:latest") from error

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts")]

import benchmark_cells as bench  # noqa: E402

FAMILIES = ("stairs", "slopes", "random_rough", "waves")


def _new_contract() -> dict:
    """The W4 draft shape (docs/stale/W4-measurement.md 4.2), in memory only.

    7 declared policies, 2 of them with `runs:` entries (one seeded, one
    null-seed), so the derived counts exercise exactly the arms that exist.
    """
    return {
        "contract_id": "eval_unoise_v1_draft",
        "ratified": False,
        "protocol": {
            "episodes": 100,
            "sampler": "ode",
            "contract": {
                "actor_obs": 285,
                "critic_obs": 300,
                "action": 29,
                "control_hz": 50,
            },
        },
        "evidence": {"wandb_project": "mjlab"},
        "terrains": [
            {
                "family": family,
                "task": f"Unitree-G1-{task_stem}",
                "clean_task": f"Unitree-G1-{task_stem}-Clean",
                "v1_task": f"Unitree-G1-{task_stem}-Noisy",
            }
            for family, task_stem in (
                ("stairs", "Stairs"),
                ("slopes", "Slopes"),
                ("random_rough", "RandomRough"),
                ("waves", "Waves"),
            )
        ],
        "conditions": [
            {"name": "headline", "task_key": "task", "policies": "all"},
            {
                "name": "transfer_noisefree",
                "task_key": "clean_task",
                "policies": "all",
                "status": "active",
            },
            {
                "name": "robustness_v1",
                "task_key": "v1_task",
                "policies": "all",
                "status": "excluded",
            },
            {
                "name": "cross_family",
                "task_key": "task",
                "policies": [
                    "ppo_rsl_rl",
                    "ppo_safe_rl_runner_supervisor",
                    "dppo",
                    "lerobot_bc",
                ],
                "status": "optional",
            },
        ],
        "policies": {
            "ppo_rsl_rl": {
                "role": "reference",
                "loader": "ppo_rsl_rl",
                "training_seeds": [0, 1, 2],
                "checkpoint": "model_final.pt",
                "clip": 1.0,
            },
            "ppo_safe_rl_runner_supervisor": {
                "role": "comparison_external",
                "loader": "ppo_rsl_rl",
                "training_seeds": [None],
                "clip": 1.0,
            },
            "trudi_student": {
                "role": "contribution",
                "loader": "trudi_student",
                "training_seeds": [0, 1, 2],
            },
            "moe_teacher": {
                "role": "comparison",
                "loader": "moe_teacher",
                "training_seeds": [0, 1, 2],
            },
            "dppo": {
                "role": "comparison",
                "loader": "dppo",
                "training_seeds": [0, 1, 2],
            },
            "lerobot_bc": {
                "role": "baseline",
                "loader": "lerobot_bc",
                "training_seeds": [0, 1, 2],
            },
            "constrained": {"role": "reserved", "training_seeds": []},
        },
        "runs": {
            "ppo_rsl_rl": {
                "stairs": {0: "rsl_rl/stairs_s0", 1: "rsl_rl/stairs_s1"},
                "slopes": {0: "rsl_rl/slopes_s0"},
                "random_rough": {},
                "waves": {},
            },
            "ppo_safe_rl_runner_supervisor": {
                family: {
                    "checkpoint": f"artifacts/karam_specialists/{family}/model_1999.pt"
                }
                for family in FAMILIES
            },
        },
    }


class OldContractRegressionTests(unittest.TestCase):
    """The ratified G12 contract must enumerate byte-identically to pre-E5."""

    CONTRACT = ROOT / "configs/eval_benchmark.yaml"

    # Snapshot taken 2026-08-18 from benchmark_cells.py BEFORE the E5
    # generalization, with the script's own defaults (--out-root
    # logs/trudi/benchmark --logs-prefix logs).
    SNAPSHOT = {
        0: "python -u scripts/eval_ppo_reference.py stairs --task Unitree-G1-Stairs-Noisy"
        " --episodes 100 --output logs/trudi/benchmark/stairs/inherited_expert-snone.json"
        " --wandb --wandb-project mjlab --wandb-name eval-stairs-inherited_expert-snone"
        " --clip 1.0",
        2: "python -u scripts/eval_ppo_reference.py stairs --task Unitree-G1-Stairs-Noisy"
        " --episodes 100 --output logs/trudi/benchmark/stairs/ppo_baseline-s1.json"
        " --wandb --wandb-project mjlab --wandb-name eval-stairs-ppo_baseline-s1"
        " --checkpoint logs/rsl_rl/g1_velocity/2026-08-13_15-32-35/model_10000.pt"
        " --training-seed 1 --clip 1.0",
        4: "python -u scripts/eval_trudi_mjlab.py Unitree-G1-Stairs-Noisy"
        " --checkpoint logs/trudi/Unitree-G1-Stairs-Noisy/2026-08-14_02-31-19/model_final.pt"
        " --sampler ode --episodes 100"
        " --output logs/trudi/benchmark/stairs/ctrudi-s0.json"
        " --wandb --wandb-project mjlab --wandb-name eval-stairs-ctrudi-s0",
        9: "python -u scripts/eval_trudi_mjlab.py Unitree-G1-Stairs"
        " --checkpoint logs/trudi/Unitree-G1-Stairs-Noisy/2026-08-14_02-31-19/model_final.pt"
        " --sampler ode --episodes 100"
        " --output logs/trudi/benchmark/transfer-clean/stairs/ctrudi-s0.json"
        " --wandb --wandb-project mjlab --wandb-name eval-clean-stairs-ctrudi-s0"
        " --transfer",
        20: "python -u scripts/eval_ppo_reference.py rough --task Unitree-G1-RandomRough-Noisy"
        " --episodes 100 --output logs/trudi/benchmark/rough/ppo_baseline-s2.json"
        " --wandb --wandb-project mjlab --wandb-name eval-rough-ppo_baseline-s2"
        " --checkpoint logs/rsl_rl/g1_velocity/2026-08-13_19-12-41/model_10000.pt"
        " --training-seed 2 --clip 1.0",
        27: "python -u scripts/eval_ppo_reference.py waves --task Unitree-G1-Waves-Noisy"
        " --episodes 100 --output logs/trudi/benchmark/waves/ppo_baseline-s0.json"
        " --wandb --wandb-project mjlab --wandb-name eval-waves-ppo_baseline-s0"
        " --checkpoint logs/rsl_rl/g1_velocity/2026-08-13_19-19-27/model_10000.pt"
        " --training-seed 0 --clip 1.0",
        30: "python -u scripts/eval_trudi_mjlab.py Unitree-G1-Waves-Noisy"
        " --checkpoint logs/trudi/Unitree-G1-Waves-Noisy/2026-08-14_07-49-46/model_final.pt"
        " --sampler ode --episodes 100"
        " --output logs/trudi/benchmark/waves/ctrudi-s0.json"
        " --wandb --wandb-project mjlab --wandb-name eval-waves-ctrudi-s0",
        35: "python -u scripts/eval_trudi_mjlab.py Unitree-G1-Waves"
        " --checkpoint logs/trudi/Unitree-G1-Waves-Noisy/2026-08-14_07-49-46/model_final.pt"
        " --sampler ode --episodes 100"
        " --output logs/trudi/benchmark/transfer-clean/waves/ctrudi-s0.json"
        " --wandb --wandb-project mjlab --wandb-name eval-clean-waves-ctrudi-s0"
        " --transfer",
    }

    def test_old_contract_commands_are_byte_identical(self) -> None:
        contract = bench.load_contract(self.CONTRACT)
        runnable, pending = bench.cells(contract)
        # The count and the pending ledger are part of the same behaviour.
        self.assertEqual(len(runnable), 36)
        # pending = ppo_baseline 2 missing seeds (slopes s2, rough s0: the
        # 2026-08-13 collision) + ctrudi 8 missing seeds (seeds 1-2 x 4 terrains).
        self.assertEqual(len(pending), 10)
        for index, expected in self.SNAPSHOT.items():
            actual = bench.command(
                runnable[index], contract, "logs/trudi/benchmark", "logs"
            )
            self.assertEqual(actual, expected, f"index {index} diverged")

    def test_old_contract_via_cli(self) -> None:
        # The CLI surface a slurm array actually calls, end to end.
        count = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/benchmark_cells.py"),
                "--count",
                "--contract",
                str(self.CONTRACT),
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(count.stdout.strip(), "36")
        index9 = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/benchmark_cells.py"),
                "--index",
                "9",
                "--contract",
                str(self.CONTRACT),
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(index9.stdout.strip(), self.SNAPSHOT[9])


class NewContractEnumerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = _new_contract()

    def test_derived_counts_are_exact_arithmetic(self) -> None:
        # Runnable: ppo_rsl_rl stairs s0+s1 and slopes s0 (3) + supervisor 4
        # families (4), each under headline AND transfer_noisefree => 7 * 2 = 14.
        runnable, pending = bench.cells(self.contract)
        self.assertEqual(len(runnable), 14)
        # Pending, reported once per missing (policy, family, seed) under the
        # primary condition only: ppo_rsl_rl 4*3-3 = 9, each stub arm 4*3 = 12
        # (trudi_student, moe_teacher, dppo, lerobot_bc), constrained none
        # (empty training_seeds), supervisor none.
        self.assertEqual(len(pending), 9 + 4 * 12)

    def test_headline_and_transfer_cells_both_present(self) -> None:
        runnable, _ = bench.cells(self.contract)
        by_condition = {}
        for cell in runnable:
            by_condition.setdefault(cell["condition"], []).append(cell)
        self.assertEqual(set(by_condition), {"headline", "transfer_noisefree"})
        # The transfer cells carry the clean task ids, the headline cells the bare ones.
        for cell in by_condition["transfer_noisefree"]:
            self.assertTrue(cell["task"].endswith("-Clean"))
        for cell in by_condition["headline"]:
            self.assertFalse(cell["task"].endswith("-Clean"))

    def test_excluded_condition_never_runs_and_optional_needs_the_flag(self) -> None:
        runnable, _ = bench.cells(self.contract)
        self.assertFalse(any(cell["condition"] == "robustness_v1" for cell in runnable))
        self.assertFalse(any(cell["task"].endswith("-Noisy") for cell in runnable))

        included, _ = bench.cells(self.contract, include_optional=True)
        cross = [cell for cell in included if cell["condition"] == "cross_family"]
        # cross_family is a LIST: only its four named arms, and of those only the
        # two with runs: entries produce cells => 3 + 4 = 7.
        self.assertEqual(len(cross), 7)
        self.assertEqual(
            {cell["policy"] for cell in cross},
            {"ppo_rsl_rl", "ppo_safe_rl_runner_supervisor"},
        )
        self.assertEqual(len(included), 14 + 7)

    def test_policies_all_enumerates_every_declared_arm(self) -> None:
        # `all` is the STRING: the pending ledger proves every seeded arm was
        # enumerated (a substring membership check would silently drop them all).
        _, pending = bench.cells(self.contract)
        for arm in ("ppo_rsl_rl", "trudi_student", "moe_teacher", "dppo", "lerobot_bc"):
            self.assertTrue(
                any(entry.startswith(f"{arm}/") for entry in pending),
                f"'all' did not enumerate {arm}",
            )
        # constrained declares no seeds, so it can appear neither as cell nor as pending.
        self.assertFalse(any(entry.startswith("constrained/") for entry in pending))

    def test_a_condition_policies_list_that_is_not_a_list_is_refused(self) -> None:
        contract = self.contract
        contract["conditions"][0]["policies"] = "ppo_rsl_rl"  # a bare string, not "all"
        with self.assertRaisesRegex(ValueError, "must be the string 'all' or a list"):
            bench.cells(contract)

    def test_unknown_condition_status_is_refused(self) -> None:
        contract = self.contract
        contract["conditions"][1]["status"] = "maybe"
        with self.assertRaisesRegex(ValueError, "unknown status 'maybe'"):
            bench.cells(contract)

    def test_null_seed_arm_makes_one_cell_with_the_snone_tag(self) -> None:
        runnable, _ = bench.cells(self.contract)
        supervisor = [
            cell
            for cell in runnable
            if cell["policy"] == "ppo_safe_rl_runner_supervisor"
        ]
        # One cell per family per active condition, seed None, checkpoint resolved
        # from runs[arm][family].checkpoint — the inherited_expert rule generalized.
        self.assertEqual(len(supervisor), 8)
        for cell in supervisor:
            self.assertIsNone(cell["seed"])
            self.assertEqual(
                cell["checkpoint"],
                f"artifacts/karam_specialists/{cell['terrain']}/model_1999.pt",
            )
            command = bench.command(cell, self.contract, "OUT", "LOGS")
            self.assertIn(f"{cell['policy']}-snone.json", command)
            self.assertNotIn("--training-seed", command)


class GenericDispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.contract_path = Path(self._tmp.name) / "eval_unoise_draft.yaml"
        self.contract = _new_contract()
        self.contract_path.write_text(
            yaml.safe_dump(self.contract, sort_keys=False), encoding="utf-8"
        )

    def _cell(self, policy: str, condition: str | None = "headline"):
        runnable, _ = bench.cells(self.contract)
        return next(
            cell
            for cell in runnable
            if cell["policy"] == policy
            and (condition is None or cell["condition"] == condition)
        )

    def test_loader_arm_without_evaluator_dispatches_to_the_generic_path(self) -> None:
        cell = self._cell("ppo_rsl_rl")
        command = bench.command(
            cell, self.contract, "OUT", "LOGS", contract_path=self.contract_path
        )
        # Shape: generic evaluator + --arm/--contract/--task/--condition/--checkpoint.
        self.assertTrue(command.startswith("python -u scripts/eval_ppo_reference.py "))
        self.assertIn(" stairs ", command)
        for flag, value in (
            ("--arm", "ppo_rsl_rl"),
            ("--contract", str(self.contract_path)),
            ("--task", "Unitree-G1-Stairs"),
            ("--condition", "headline"),
            ("--checkpoint", "LOGS/rsl_rl/stairs_s0/model_final.pt"),
            ("--training-seed", "0"),
            ("--output", "OUT/stairs/ppo_rsl_rl-s0.json"),
        ):
            self.assertIn(f" {flag} {value} ", command, f"missing {flag} {value}")
        # --clip is the final flag in this dispatch, so it ends the command.
        self.assertTrue(command.endswith(" --clip 1.0"), command)

    def test_transfer_condition_name_reaches_the_command_and_the_output_path(
        self,
    ) -> None:
        cell = self._cell("ppo_rsl_rl", condition="transfer_noisefree")
        command = bench.command(
            cell, self.contract, "OUT", "LOGS", contract_path=self.contract_path
        )
        self.assertIn(" --condition transfer_noisefree ", command)
        self.assertIn(" --task Unitree-G1-Stairs-Clean ", command)
        # Sibling transfer directory, as today: a condition never mixes into the
        # headline table's directory.
        self.assertIn(
            " --output OUT/transfer-transfer_noisefree/stairs/ppo_rsl_rl-s0.json ",
            command,
        )

    def test_family_keyed_terrain_names_directories_and_dispatch(self) -> None:
        rough_cell = next(
            c
            for c in bench.cells(self.contract)[0]
            if c["policy"] == "ppo_safe_rl_runner_supervisor"
            and c["terrain"] == "random_rough"
        )
        rough_command = bench.command(
            rough_cell, self.contract, "OUT", "LOGS", contract_path=self.contract_path
        )
        self.assertIn(" random_rough ", rough_command)
        self.assertIn(
            "OUT/random_rough/ppo_safe_rl_runner_supervisor-snone.json", rough_command
        )

    def test_declared_evaluator_and_mode_still_win(self) -> None:
        # A spec that DOES carry evaluator + evaluator_mode uses them verbatim:
        # the spec-driven table is the whole dispatch, no arm-name special cases
        # beyond the documented pre-E5 inference.
        self.contract["policies"]["ppo_rsl_rl"]["evaluator"] = (
            "scripts/eval_trudi_mjlab.py"
        )
        self.contract["policies"]["ppo_rsl_rl"]["evaluator_mode"] = "trudi"
        cell = self._cell("ppo_rsl_rl")
        command = bench.command(cell, self.contract, "OUT", "LOGS")
        self.assertIn(
            "scripts/eval_trudi_mjlab.py Unitree-G1-Stairs --checkpoint", command
        )
        self.assertNotIn("--arm", command)

    def test_unknown_evaluator_mode_is_refused(self) -> None:
        self.contract["policies"]["ppo_rsl_rl"]["evaluator"] = "scripts/x.py"
        self.contract["policies"]["ppo_rsl_rl"]["evaluator_mode"] = "telepathic"
        cell = self._cell("ppo_rsl_rl")
        with self.assertRaisesRegex(ValueError, "unknown evaluator_mode 'telepathic'"):
            bench.command(cell, self.contract, "OUT", "LOGS")


class EvalPpoReferenceArmTests(unittest.TestCase):
    """The generic evaluator entry point, exercised as the sweep invokes it."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.contract = _new_contract()
        self.contract_path = self.root / "contract.yaml"
        self.contract_path.write_text(
            yaml.safe_dump(self.contract, sort_keys=False), encoding="utf-8"
        )
        self.checkpoint = self.root / "model_final.pt"
        self.checkpoint.write_bytes(b"synthetic checkpoint payload")

    def _run(self, *extra: str):
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/eval_ppo_reference.py"),
                "stairs",
                *extra,
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )

    def test_arm_without_task_exits_nonzero_with_the_g1_refusal(self) -> None:
        result = self._run(
            "--arm",
            "dppo",
            "--contract",
            str(self.contract_path),
            "--checkpoint",
            str(self.checkpoint),
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--task is required with --arm dppo", result.stderr)

    def test_stub_arm_not_implemented_error_propagates_loudly(self) -> None:
        # dppo's E2 loader is a registered fail-closed stub: the refusal must
        # reach the operator as a traceback naming the blocking item (W1 I8),
        # not as a swallowed warning or a zero-cell success.
        result = self._run(
            "--arm",
            "dppo",
            "--contract",
            str(self.contract_path),
            "--checkpoint",
            str(self.checkpoint),
            "--task",
            "Unitree-G1-Stairs",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NotImplementedError", result.stderr)
        self.assertIn("I8", result.stderr)

    def test_unknown_arm_is_refused_with_the_declared_names(self) -> None:
        result = self._run(
            "--arm",
            "phantom_arm",
            "--contract",
            str(self.contract_path),
            "--checkpoint",
            str(self.checkpoint),
            "--task",
            "Unitree-G1-Stairs",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not a policy in", result.stderr)
        self.assertIn("ppo_rsl_rl", result.stderr)

    def test_arm_without_checkpoint_is_refused(self) -> None:
        result = self._run(
            "--arm",
            "ppo_rsl_rl",
            "--contract",
            str(self.contract_path),
            "--task",
            "Unitree-G1-Stairs",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--checkpoint is required with --arm", result.stderr)

    def test_arm_without_contract_is_refused(self) -> None:
        result = self._run(
            "--arm",
            "ppo_rsl_rl",
            "--checkpoint",
            str(self.checkpoint),
            "--task",
            "Unitree-G1-Stairs",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--contract is required with --arm", result.stderr)


if __name__ == "__main__":
    unittest.main()
