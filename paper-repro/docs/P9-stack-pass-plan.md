# P9: the stack pass

Written 2026-08-27 for whoever picks this up. Detailed on purpose, so it can be executed
without re-deriving anything.

**Do not start this until P8 has a result.** Chris deferred it on 2026-08-27. If P8 shows
the arms disagree, the work becomes fixing the translation and this plan is premature.

## Why P9 exists

P8 compares `trudi/`'s algorithm core against the reference under a transcription of the
**reference's** outer loop (`paper-repro/repro/arms/ours.py`). The G1 runs, W-0e through
W-0g, do not use that loop. They use `CTrudiMjlabRunner` in `trudi/runner.py`, which owns
collection, normalisation, bootstrapping and update scheduling.

So a green P8 licenses "the algorithm core is faithful". It does not license "the code path
that produced the G1 results is sound". P9 is the difference between those two sentences,
and the second is the one Chris actually wants, since the purpose is ruling out our
implementation as the reason G1 fails.

## Why it cannot just be run

`trudi/runner.py` reaches the environment through `MjlabAdapter`, constructed at
`trudi/mjlab.py:225` as `MjlabAdapter(env, task_id)` with the default
`expected=(285, 300, 29)`. Two assertions in `MjlabAdapter.__init__`
(`trudi/mjlab.py:52-66`) reject anything else:

```python
actual = (actor.shape[-1], critic.shape[-1], action_dim)
if actual != expected:
    raise ValueError(f"{task_id} contract is {actual}, expected {expected}")
if abs(float(env.step_dt) - 0.02) > 1e-9:
    raise ValueError(f"{task_id} step_dt is {env.step_dt}, expected 0.02 s (50 Hz)")
```

`Ant-Flat` is `(48, 48, 8)` at `step_dt = 0.016666…`. Both assertions fail. DMC tasks are
not even candidates: they are not mjlab environments at all.

So P9 needs `trudi/` modified, which decision 2 of 2026-08-27 forbids for P4 through P8.
Chris's steer was to spend those changes **after** P8, disclosed in the register.

## The task: Ant-Flat, not CartpoleBalance

`trudi/runner.py` requires an mjlab environment. `Ant-Flat` is the only task in the registry
that is one. CartpoleBalance and the other DMC tasks run on MuJoCo Playground and cannot
reach `runner.py` at all without a second adapter, which is a bigger job than this plan.

Consequence, and state it in the write-up: P9's evidence is one task on our own simulator,
with no paper anchor. It answers "does our runner behave like our transcribed loop", not
"does our runner match the paper".

## Changes required, in order

### 1. Relax the two assertions (`trudi/mjlab.py`)

Make the contract a parameter rather than a constant, and the control rate a tolerance
rather than a fixed value. Keep both checks: the point is that a mismatch is loud, not that
G1's numbers are magic.

- `MjlabAdapter.__init__` already takes `expected`. The problem is only that
  `trudi/mjlab.py:225` never passes it. Thread a parameter through `build_mjlab_env` so a
  caller can state the contract it expects, defaulting to the G1 triple so every existing
  caller is unchanged.
- Replace the hard `step_dt == 0.02` with a comparison against an expected value supplied
  the same way, defaulting to 0.02.

Both defaults must leave G1 behaviour byte-identical. Verify by running the existing
`tests/test_trudi*.py` before and after.

### 2. Neutralise the G1-only startup checks

`CTrudiMjlabRunner.__init__` calls two things Ant cannot satisfy:

- `_verify_action_bounds_joint_order()` (`trudi/runner.py:388`, defined at `:398`). It
  returns early for uniform bounds, and P9 runs the identity box, so this is already inert.
  Confirm rather than change.
- `_start_curriculum_audit()` (`:394`) is guarded by `curriculum_audit`, a constructor
  argument defaulting to `False`. Leave it off.

### 3. Give `evaluate()` a non-G1 path

`CTrudiMjlabRunner.evaluate` (`trudi/runner.py:562`) reports twist-tracking and fall metrics
sourced from the E3 snapshot env in `trudi/mjlab.py:337-430`, which reads
`command_manager.get_term("twist")` and `termination_manager.get_term("fell_over")`. Ant
defines neither.

Cheapest correct change: make those metrics conditional on the terms existing, and emit
`episode_return_ode_100` and `episode_length` unconditionally, which is what
`paper-repro/repro/compare.py` reads. Do **not** invent Ant equivalents of the twist
metrics.

### 4. Add the arm

New `paper-repro/repro/arms/ours_runner.py`, alongside `ours.py`. It should:

- build the env with `trudi.mjlab.build_mjlab_env`, passing the Ant contract and step_dt
- build the config with the existing `repro.provenance.build_our_config`, unchanged
- construct `CTrudiMjlabRunner(env, config, log_dir, repo_root, logger=...)`
- call `runner.train(max_iterations=...)`
- write eval JSON in the **same schema** the other two arms write, so `compare.py` needs no
  change: `step`, `episode_return_ode_100`, `episode_length`, `num_episodes`, `seed`,
  `arm`, `task`, `trudi_sha`

Register `"ours_runner"` as a third arm in `paper-repro/scripts/run_arm.py` and in the
launcher's `ARMS` list.

## Verification

1. `python -m unittest discover tests` before
   and after the `trudi/` edits. The G1 defaults must leave every existing test passing.
   **If any test changes behaviour, stop and report.** The whole value of P9 depends on the
   runner still being the thing the G1 runs used.
2. `make test` in `paper-repro/` — 26 tests plus the launcher's 12.
3. Local smoke: `TASK=Ant-Flat ARM=ours_runner ./launch/train.sh -- --steps 400000 --evals 2 --envs 256`
4. Cluster: one cell at 15M, `ARMS="ours_runner" TASKS="Ant-Flat" sbatch --array=0-4 …`,
   five seeds, about 20 GPU-hours.
5. `make compare TASK=Ant-Flat` and read all three arms together.

## What a result means

- **All three agree.** Our runner and our transcribed loop and the reference all land in the
  same place on Ant. That is the strongest statement this project can make, and it removes
  the implementation from the list of G1 suspects.
- **`ours` matches `reference` but `ours_runner` does not.** The algorithm core is faithful
  and `trudi/runner.py` is not. That is a located bug, and the divergence register's
  collection-loop entries are where to look: reward shaping at collection versus update,
  the double-counted normaliser, the unused `bootstrap_values`, the missing truncation mask.
- **Neither of ours matches.** P8 already said that, and P9 adds nothing.

## Effort

One to two sessions plus roughly 20 GPU-hours. The `trudi/` edits are perhaps 20 lines
across two files; the arm is around 150. The care is in step 1's defaults, because getting
those wrong silently changes what the G1 checkpoints mean.

## Register entries to add when this lands

- The two relaxed assertions in `trudi/mjlab.py`, with the note that G1 defaults are
  unchanged and the existing tests prove it.
- The conditional evaluation metrics.
- That P9's evidence is one mjlab task with no paper anchor.
