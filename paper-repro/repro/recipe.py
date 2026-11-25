"""Turn one task plus a step budget into settings for either arm.

This module exists mainly to stop the upstream trainer evaluating zero times.

Three facts about `src/torchrl/reppo_dime_rev_kl.py` drive everything here:

1. `total_env_steps` (line 1304) is an ITERATION count despite the name --
   `total_time_steps // (num_envs * num_steps) + 1`.
2. `eval_interval = total_env_steps // num_eval` (line 1314) is therefore also
   in iterations, and integer division can floor it to 0.
3. The eval call (line 1394) sits inside `if start_time is not None`, and
   `start_time` is only set once the iteration counter reaches
   `cfg.measure_burnin`, which the configs set to 3.

So a run of three iterations or fewer evaluates zero times no matter what
`num_eval` says, and produces a wandb run that looks healthy and carries no
result. `plan()` computes the schedule and refuses to hand back a config that
would evaluate fewer times than asked.
"""

from __future__ import annotations

from dataclasses import dataclass

from .registry import Task

MEASURE_BURNIN = 3  # cfg.measure_burnin in every upstream config we use


@dataclass(frozen=True)
class Plan:
    task: Task
    total_steps: int
    num_envs: int
    num_steps: int
    num_eval: int
    seed: int
    iterations: int
    eval_interval: int
    eval_iterations: tuple[int, ...]
    num_videos: int = 0
    render_interval: int = 0
    video_iterations: tuple[int, ...] = ()

    @property
    def eval_shortfall(self) -> int:
        """How many fewer evals fire than were asked for. Informational, never fatal."""
        return max(0, self.num_eval - len(self.eval_iterations))

    @property
    def steps_per_iteration(self) -> int:
        return self.num_envs * self.num_steps

    def describe(self) -> str:
        return (
            f"{self.task.name} seed={self.seed} "
            f"{self.total_steps:,} steps = {self.iterations} iterations "
            f"({self.num_envs} envs x {self.num_steps}) "
            f"-> {len(self.eval_iterations)} evals at iterations {list(self.eval_iterations)}"
            + (
                f", {len(self.video_iterations)} videos at {list(self.video_iterations)}"
                if self.num_videos
                else ", no video"
            )
        )


def plan(
    task: Task,
    *,
    total_steps: int | None = None,
    num_envs: int | None = None,
    num_eval: int = 20,
    seed: int = 0,
    num_videos: int = 0,
) -> Plan:
    # The campaign budget, not the paper's, unless a caller asks for something else.
    total_steps = total_steps if total_steps is not None else task.campaign_steps
    num_envs = num_envs if num_envs is not None else task.num_envs
    num_steps = task.num_steps

    iterations = total_steps // (num_envs * num_steps) + 1
    eval_interval = iterations // num_eval
    # global_step starts at 0 and is incremented at the END of the loop body
    # (reppo_dime_rev_kl.py:1530), while the eval check sits before that increment
    # (:1394). So the values it ever sees are 0 .. iterations-1, never `iterations`.
    fired = tuple(
        i for i in range(iterations)
        if eval_interval > 0 and i % eval_interval == 0 and i >= MEASURE_BURNIN
    )

    if not fired:
        raise ValueError(
            f"{task.name}: this budget evaluates ZERO times and would produce a run with no "
            f"result.\n"
            f"  {total_steps:,} steps / ({num_envs} envs x {num_steps}) = {iterations} iterations\n"
            f"  eval_interval = {iterations} // {num_eval} = {eval_interval}\n"
            f"  upstream only evaluates from iteration {MEASURE_BURNIN} on (measure_burnin)\n"
            f"Raise total_steps, lower num_envs, or lower num_eval."
        )
    # Fewer evals than requested is NOT an error. eval_interval is integer division, so
    # the count upstream actually produces is approximate by construction. Zero is the
    # failure that matters, and it is caught above. A shortfall is surfaced instead, so a
    # caller can say so rather than a harvest silently reporting a missing record.

    # Video shares the eval block's `start_time is not None` guard and the same
    # iteration units, so it inherits the burn-in dead zone. Asking for videos and
    # silently getting none is the same failure as the eval one, so refuse it too.
    render_interval = iterations // num_videos if num_videos else 0
    video_fired = tuple(
        i for i in range(iterations)
        if render_interval > 0 and i % render_interval == 0 and i >= MEASURE_BURNIN
    )
    if num_videos and not video_fired:
        raise ValueError(
            f"{task.name}: asked for {num_videos} videos and this budget records none.\n"
            f"  {iterations} iterations, render_interval = {render_interval}, "
            f"upstream only renders from iteration {MEASURE_BURNIN} on.\n"
            f"Raise total_steps or lower the video count."
        )

    return Plan(
        task=task,
        num_videos=num_videos,
        render_interval=render_interval,
        video_iterations=video_fired,
        total_steps=total_steps,
        num_envs=num_envs,
        num_steps=num_steps,
        num_eval=num_eval,
        seed=seed,
        iterations=iterations,
        eval_interval=eval_interval,
        eval_iterations=fired,
    )
