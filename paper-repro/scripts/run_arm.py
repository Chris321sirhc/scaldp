#!/usr/bin/env python3
"""Run one arm on one task for one seed.

    uv run python scripts/run_arm.py --task CartpoleBalance --arm reference --seed 0
    uv run python scripts/run_arm.py --task CartpoleBalance --arm reference --smoke --dry-run

Named run_arm.py, not train.py, deliberately. containers/kit-launch-common.sh
dispatches logger flags on the entry point BASENAME, and mjlab's own
scripts/train.py already owns that key; a second train.py would silently inherit
--agent.logger=wandb and --video flags this CLI does not accept.

--smoke is a short budget that still evaluates. --dry-run prints the exact command
and stops, which is the fastest way to see what an arm actually does.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repro import recipe
from repro.registry import get_task, load_tasks

ARMS = ("reference", "ours", "ours_runner")

SMOKE_STEPS = 2_000_000
SMOKE_EVALS = 4
# Both arms, so a smoke stays matched. 1024 (the paper's count) fits the reference
# on a 12 GB card but not our arm: engine._compute_soft_rollout_targets runs one
# pass over the whole flattened rollout, 1024 x 128 x 512 floats, where the
# reference accumulates next_values incrementally during collection. The campaign
# runs at 1024 on an H100; local smoke does not need to.
SMOKE_ENVS = 256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=sorted(load_tasks()))
    parser.add_argument("--arm", required=True, choices=list(ARMS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None, help="override the task's 50M budget")
    parser.add_argument("--envs", type=int, default=None, help="override the task's 1024 envs")
    parser.add_argument("--evals", type=int, default=20, help="evaluations over the run (paper uses 20)")
    parser.add_argument("--videos", type=int, default=0, help="rollout videos to log to wandb (0 = off)")
    parser.add_argument("--smoke", action="store_true", help=f"{SMOKE_STEPS:,} steps, {SMOKE_EVALS} evals")
    parser.add_argument("--wandb", default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--dry-run", action="store_true", help="print the command, run nothing")
    args = parser.parse_args()

    task = get_task(args.task)
    # An explicit --steps/--evals always wins over --smoke, so the launch script can
    # pass overrides through without --smoke silently discarding them.
    steps = args.steps if args.steps is not None else (SMOKE_STEPS if args.smoke else None)
    envs = args.envs if args.envs is not None else (SMOKE_ENVS if args.smoke else None)
    evals = args.evals if args.evals != parser.get_default("evals") else (SMOKE_EVALS if args.smoke else args.evals)

    try:
        plan = recipe.plan(
            task,
            total_steps=steps,
            num_envs=envs,
            num_eval=evals,
            seed=args.seed,
            num_videos=args.videos,
        )
    except ValueError as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 2

    print(plan.describe())
    if plan.eval_shortfall:
        print(
            f"note  asked for {plan.num_eval} evals, this budget fires "
            f"{len(plan.eval_iterations)}: upstream derives eval_interval by integer "
            f"division. Not an error."
        )
    if not task.has_paper_anchor:
        print(f"note  {task.name} has no paper anchor: congruence-only, never parity evidence")

    # Label by the BUDGET ACTUALLY RUN, not by whether --smoke was passed. The cluster
    # launcher never passes --smoke; it shortens a run with STEPS=, so gate runs were
    # inheriting the "campaign" tag and sitting among 15M runs under identical names.
    # A run's label has to follow what it did.
    is_campaign = plan.total_steps >= task.campaign_steps
    budget = f"{plan.total_steps // 1_000_000}M" if plan.total_steps >= 1_000_000 else f"{plan.total_steps}"
    tags = [args.arm, task.suite, "campaign" if is_campaign else "short", budget]
    run_name = f"{args.arm}-{task.name}-s{args.seed}-{budget}"

    # Import ONLY the selected arm, and import it here rather than at module scope.
    # The two arms disagree about what a bare `src` means -- register entry D2.
    # `ours.py` puts the vendored reference tree on sys.path so `src` is
    # `src.env_utils`; `ours_runner.py` puts `unitree_rl_mjlab/` there so `src` is
    # `src.tasks`. Both insert at position 0, so whichever imports LAST wins for the
    # whole process. Importing all three eagerly made every DMC cell resolve `src` to
    # unitree's package and killed the ours arm on
    # `ModuleNotFoundError: No module named 'src.env_utils'` -- gate `6735236`,
    # 2026-08-29, 76 seconds into a run that would otherwise have been found by five
    # dead cells at 15:00.
    arm = importlib.import_module(f"repro.arms.{args.arm}")
    return arm.run(plan, run_name=run_name, tags=tags, wandb_mode=args.wandb, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
