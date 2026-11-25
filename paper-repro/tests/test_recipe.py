"""The recipe's only job is to stop a run that would evaluate zero times."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repro import recipe
from repro.registry import get_task, load_tasks


class RegistryTests(unittest.TestCase):
    def test_the_registry_holds_the_paper_suite_plus_ant(self):
        tasks = load_tasks()
        # The 20 DMC tasks behind Figure 8, plus the mjlab congruence task.
        self.assertEqual(len(tasks), 21)
        self.assertEqual(sum(1 for t in tasks.values() if t.backend == "mjx"), 20)
        self.assertIn("Ant-Flat", tasks)

    def test_the_campaign_set_is_chriss_eight(self):
        from repro.registry import campaign_tasks

        self.assertEqual(
            {t.name for t in campaign_tasks()},
            {"CartpoleBalance", "BallInCup", "FingerSpin", "ReacherEasy",
             "CheetahRun", "HopperHop", "WalkerRun", "Ant-Flat"},
        )

    def test_every_dmc_task_uses_upstreams_own_support(self):
        # The reference has one config for all of DMC and no per-task override, so a
        # task block that disagrees means someone invented a value.
        for task in load_tasks().values():
            if task.backend == "mjx":
                self.assertEqual((task.vmin, task.vmax), (0, 150), task.name)
                self.assertEqual(task.num_envs, 1024, task.name)
                self.assertEqual(task.gamma, 0.99, task.name)

    def test_ant_carries_no_paper_anchor(self):
        # The paper never evaluates Ant. If this ever flips to True, someone has
        # quietly turned a congruence check into claimed parity evidence.
        self.assertFalse(get_task("Ant-Flat").has_paper_anchor)
        self.assertTrue(get_task("CartpoleBalance").has_paper_anchor)

    def test_unknown_task_is_refused(self):
        with self.assertRaises(SystemExit):
            get_task("HalfCheetah")


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.task = get_task("CartpoleBalance")

    def test_the_eval_model_matches_every_observed_run(self):
        # Predicted against what upstream actually did on the cluster and locally.
        # global_step starts at 0 and increments at the END of the loop body, so the
        # eval check only ever sees 0..iterations-1.
        for steps, envs, asked, observed in [
            (500_000, 256, 5, 5),
            (2_000_000, 1024, 4, 3),
            (2_000_000, 256, 4, 4),
            (1_000_000, 1024, 2, 1),   # KIT gate run 6725519
        ]:
            p = recipe.plan(self.task, total_steps=steps, num_envs=envs, num_eval=asked)
            self.assertEqual(len(p.eval_iterations), observed, f"{steps} steps, {envs} envs")

    def test_a_shortfall_is_reported_not_refused(self):
        # eval_interval is integer division, so fewer evals than asked is normal.
        p = recipe.plan(self.task, total_steps=2_000_000, num_envs=1024, num_eval=4)
        self.assertEqual(p.eval_shortfall, 1)

    def test_campaign_budget_fires_at_least_twenty_evals(self):
        # plan() defaults to campaign_steps (15M), not the paper's total_steps (50M).
        p = recipe.plan(self.task, num_eval=20)
        self.assertEqual(p.total_steps, self.task.campaign_steps)
        self.assertEqual(p.iterations, 115)
        self.assertEqual(len(p.eval_iterations), 22)
        self.assertGreaterEqual(min(p.eval_iterations), recipe.MEASURE_BURNIN)

    def test_the_papers_own_budget_still_plans(self):
        # The 50M number stays in the table so the deviation is reversible.
        p = recipe.plan(self.task, total_steps=self.task.total_steps, num_eval=20)
        self.assertEqual(p.iterations, 382)
        self.assertGreaterEqual(len(p.eval_iterations), 20)

    def test_only_zero_evals_is_refused(self):
        # 300k steps at 1024 envs is 3 iterations. Upstream evaluates only from
        # iteration measure_burnin=3, so this produced a healthy-looking wandb run
        # carrying no result at all. It must never be launchable again.
        with self.assertRaises(ValueError) as ctx:
            recipe.plan(self.task, total_steps=300_000, num_envs=1024, num_eval=2)
        self.assertIn("ZERO times", str(ctx.exception))

    def test_a_budget_below_burnin_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            recipe.plan(self.task, total_steps=131_072, num_envs=1024, num_eval=1)
        self.assertIn("ZERO times", str(ctx.exception))

    def test_smoke_budget_is_safe(self):
        p = recipe.plan(self.task, total_steps=2_000_000, num_envs=1024, num_eval=4)
        # (4, 8, 12), not (4, 8, 12, 16): 16 iterations means global_step runs 0..15, so
        # the eval check never sees 16. Confirmed by the 3 records wandb run 1vpughsb holds.
        self.assertEqual(p.eval_iterations, (4, 8, 12))


if __name__ == "__main__":
    unittest.main()
