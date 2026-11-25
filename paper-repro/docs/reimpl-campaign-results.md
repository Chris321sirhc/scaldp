# The re-implementation campaign: results and closure

Jobs `6739244` (ten benchmark cells) and `6739245` (five Ant cells), submitted 2026-08-30
against commit `816bd70`. Every number here comes from `paper-repro/repro/compare.py` over the
evaluation records on disk, never from the wandb workspace. The pre-re-implementation records
the "before" columns cite are archived under `paper-repro/runs-preimpl/`, moved out of `runs/`
before the campaign so the two could not be read as one curve.

## The headline: WalkerRun

| | ours | reference | gap | gate |
|---|---|---|---|---|
| before | 555.3 | 806.9 | 31.2 %, disjoint intervals | FAIL |
| after | **795.5** (789.2, 805.0) | 806.9 (800.1, 828.2) | **1.4 %**, overlapping | **PASS** |

This is the task the re-implementation was built for, and it cleared the gate at 15M where the
old arm needed 50M to reach the same 1.4 %.

**The mechanism moved, not just the endpoint.** The 50M extension had already established that
the failure was *when* our implementation started learning rather than where it topped out.
First evaluation step reaching return 500:

| | seeds |
|---|---|
| reference | 4.6M, 4.6M, 5.2M, 4.6M, 5.2M |
| ours, after | 5.2M, 5.2M, 5.2M, 5.2M, 5.2M |
| ours, before | 13.8M, never, 13.8M, never, 13.8M |

Three seeds took nearly three times as long to start; two never started inside the budget. All
five now take off one evaluation step behind the reference, and the seed spread collapsed from
hundreds of return points to 789-805. The diagnosis and the fix agree, which is the strongest
statement this campaign can make.

## The control: CartpoleBalance passed and got worse

| | ours | reference | gap | gate |
|---|---|---|---|---|
| before | 992.6 | 976.2 | 1.7 % | PASS |
| after | 935.1 (845.5, 986.6) | 976.2 (906.2, 999.8) | 4.2 % | PASS |

Read the per-seed values rather than the verdict:

| seed | before | after |
|---|---|---|
| 1000 | 992.9 | 915.3 |
| 2000 | 996.4 | 909.2 |
| 3000 | 988.5 | 980.9 |
| 4000 | 977.8 | 813.7 |
| 5000 | 999.1 | 989.4 |

**Every seed dropped.** The band went from 978-999 to 814-989, the gap tripled, and the
confidence interval is four times wider. It passes only because 4.2 is under 5.

This is what the control task was in the campaign for. Running only the three failures would
have shown two clean improvements and hidden this entirely.

**Withdrawn 2026-08-30: the regression does not survive a tail average.** Averaging each seed
over its last K evaluations instead of reading the single final point:

| K | ours | reference | gap |
|---|---|---|---|
| 1 (the number above) | 921.7 | 964.6 | 4.4 % |
| 3 | 907.3 | 940.9 | 3.6 % |
| 5 | 910.2 | 915.3 | 0.6 % |
| 8 | 886.1 | 868.3 | ours ahead by 2.0 % |

Both arms oscillate hard at convergence. Reference seed 5000 runs 691, 679, 627, 687, 980, 999
across its last six evaluations; seed 3000 dips to 551 and recovers. Reading one evaluation
point on a saturating task samples that swing, and the 4.2 % gap is where it landed.

So CartpoleBalance answers nothing in either direction: the estimator is too noisy for this
task, and the earlier "every seed dropped" reading was an artefact of the endpoint. That is a
defect in the gate statistic rather than in the implementation, and it is recorded as an open
methodological question in `archive/docs-stale/next-actions.md`. The other benchmark tasks were then measured
by the accepted 10M extension below.

## Ant-Flat: improved, still fails

All five seeds verified on `816bd70` before this was computed.

| arm | IQM (95% CI) | gap to reference |
|---|---|---|
| `ours` (transcribed loop, **pre-re-implementation code**) | 49.4 (47.4, 53.2) | 10.3 % |
| `ours_runner` (the runner, re-implemented) | **50.8** (47.9, 54.7) | **7.8 %** |
| `reference` | 55.1 (50.3, 57.0) | - |

Gate: **FAIL** at 7.8 %, intervals overlapping. Before the re-implementation the runner arm sat
at 48.6 and an 11.9 % gap, so it closed by about a third and remains outside the threshold.

**Read the `ours` column with care.** Only the runner arm was re-run; the `ours` row is the
older transcribed-loop code, retained because it is the reference's partner in this table and
was not part of this campaign. The two arms were within 1.7 % of each other before and are 2.8 %
apart now, which is the runner improving while the transcribed loop stayed where it was, not a
divergence between them.

Ant carries no fidelity weight either way: the published method ships no Ant configuration and
its critic support was measured here rather than inherited. Its job in the campaign is to
exercise the training loop G1 uses and to produce something viewable, and it did both.

The mixed-commit first attempt read 7.5 % against this 7.8 %. The contamination barely moved
the number, which could only be established by measuring it.

**Caveat on reading the Ant number as behaviour** (Chris, 2026-08-30). Ant-Flat's return is not
a gait score. `karam_mjlab/src/tasks/classic/ant_env_cfg.py:144-166` sums progress toward a
fixed target (weight 0.5), an alive bonus (0.5), an upright-posture bonus (0.1) and a
move-to-target bonus (0.5), then subtracts action-L2, energy and joint-limit penalties. A fall
below 0.31 m terminates the episode, so the alive bonus alone rewards a policy that stands
still and does not tip over. A 6-8 % return gap can therefore mean slower progress, a shorter
episode, a heavier control penalty, or any mix, and it maps onto locomotion quality only
loosely. The clips are the instrument for that question; the scalar is not. Nobody has watched
these yet.

Two further lenses on the same records, added 2026-08-30. The gap is stable rather than an
artefact of the endpoint: 7.8 % by IQM at the shared step, 5.9 % by mean, 6.5 % averaged over
the last five evaluations. It is also not uniform across seeds. Per-seed deficit against the
paired reference seed runs +12.3 %, -1.5 %, -0.6 %, +12.6 %, +5.7 % -- two seeds match the
reference and two sit twelve percent behind. A systematic algorithmic gap does not usually
look like that, which is worth knowing before anyone hunts for a missing term.

## Provenance, and a mistake worth recording

The ten benchmark cells all ran `816bd70`, so WalkerRun and CartpoleBalance above are clean.

Ant was not. Cell `6739245_4` (seed5000) core-dumped, so it was re-run as `6741714` — but by
then the working tree had advanced to `7121670`, which carries the overnight video and
bounds-warning work: 110 changed lines in `trudi/runner.py`, 16 in `base/engine.py`, 10 in
`telemetry.py`, 3 in `config.py`. Those changes are very probably inert for training numerics,
being a video cadence knob and a resume-time warning. Probably is not a measurement. A gate
number computed across two code versions is the same class of error as reading two runs in one
directory as one curve, which this project has already corrected twice this week.

Seed5000 is therefore being re-run a second time, at `816bd70`, so all five Ant seeds share
code. Both earlier attempts are archived rather than deleted, under
`scaldp-logs-reimpl/_crashed/`.

**The lesson is to check provenance before computing a gate, not after.** The commit stamp was
recorded correctly on every cell; nobody compared them.

## The pipeline itself

Fifteen cells, no failures on any job state. Every cell produced 22 evaluation records, four
clips and a real wandb run id. That last one had never been true for our arm: all 880 records
from the previous campaign carry `wandb_run: null`.

Two defects surfaced anyway, and both were silent.

**A crashed cell reported `COMPLETED 0:0`.** `6739245_4` aborted natively inside the clip path
and the job state showed success. It was caught only because its record count was 5 instead of
22, noticed by hand. Three faults combined: the wait loop captured the status of a negation
rather than of `wait`, so the status was always 0; the scheduler-kill mapping would have
laundered an unwarned SIGABRT into "resumable"; and nothing checked that a cell claiming
success had left a checkpoint. All three are fixed and tested in `18035c6`.

**The crash was transient.** Job `6741714`, the same seed, task and clip schedule, completed
cleanly with 22 records, 8 clips and 2 checkpoints. So the fault was in the graphics stack or
the node rather than in our clip path. That makes the guards the real protection: a transient
fault recurs eventually, and next time it will not be able to report success.

Note what that evidence is and is not. `6741714` is the run archived for carrying `7121670`
rather than the campaign commit, so it settles whether the crash reproduces and contributes
nothing to the gate. Those are separate questions and the same cell answered only the first.

## Accepted 10M closure

Chris accepted job `6748416`, array `0-24`, as sufficient to close the TruDi reimplementation
investigation and proceed. All 25 cells completed `0:0`, with elapsed times from 22:07 to 26:46.
Every cell has exactly 15 eval JSONs, four recorded videos, `policy_10092544.pt`, one non-null W&B
run ID, and one SHA. All 375 records carry
`trudi_sha=816bd704f97ab23b5ae14f97bd9f58c58feb282e`.

Across seven comparable DMC tasks, all six percentage-evaluable tasks meet the formal endpoint gate
at their accepted budgets. HopperHop is the seventh task and is reported separately by takeoff
behaviour. Five provide interpretable positive fidelity evidence. CartpoleBalance formally passes
but remains scientifically inconclusive under the single-point estimator. WalkerRun and
CartpoleBalance are 15M records; BallInCup, FingerSpin, ReacherEasy, and CheetahRun are accepted
10M records; HopperHop is takeoff-only at 10M.

The accepted budget is nominally 10M, with 10,092,544 transitions completed and final shared
evaluation at 9,830,400. This is 5M below the originally planned 15M budget. The closure claim
makes no assertion about persistence from 10M to 15M. The eval JSON and provenance files were
pulled without `--delete` into ignored local
`paper-repro/runs/screen-10m-6748416/`; no policies or W&B directories were pulled.

Comparisons use the repository's exact `repro.compare.compare` logic, five paired seeds, and the
matching prefix of existing 15M reference trajectories. These are not independently targeted 10M
reference runs. The prefix is valid because reference LR annealing is disabled and the screen kept
the same five-iteration evaluation cadence. The 10M and any later 15M reads share reference
trajectories and are not independent replications.

| Task | ours IQM | reference IQM | gap | result |
|---|---:|---:|---:|---|
| BallInCup | 975.0 | 973.7 | 0.1% | PASS, intervals overlap |
| FingerSpin | 703.3 | 700.1 | 0.5% | PASS, intervals overlap |
| ReacherEasy | 976.3 | 977.2 | 0.1% | PASS, intervals overlap |
| CheetahRun | 872.1 | 862.3 | 1.1% | PASS, intervals overlap |
| HopperHop | 1/5 leaves floor | 1/5 leaves floor | not reported | plateau departure, not a clear escape |

HopperHop is excluded from percentage claims and has no PASS/FAIL verdict. Each arm has 1/5 seeds
leaving the floor. Reference seed 4000 clearly escapes to 81.8. Ours seed 3000 reaches 7.7 and is
still rising, a plateau departure but not a clear escape. Equal counts do not imply equal
performance.

All five ours FingerSpin seeds cross return 500 at the same recorded evaluation as their reference
counterparts: seeds 1000/2000/3000/5000 at 3,276,800, and seed 4000 at 3,932,160. This rejects the
concern that the repair was WalkerRun-only, but does not isolate which implementation change caused
the improvement.

**Accepted claim.** With the documented Chan-normaliser deviation retained, current TruDi passes the
repository's endpoint fidelity gate on BallInCup, FingerSpin, ReacherEasy, and CheetahRun at the
accepted 10M budget, with IQM gaps of 0.1% to 1.1% and overlapping intervals. FingerSpin also
matches the reference's seed-wise takeoff timing. Together with WalkerRun's 15M pass, this shows
that the repair generalises beyond WalkerRun and provides sufficient multi-task fidelity to close
the reimplementation investigation and proceed. Across seven comparable DMC tasks, all six
percentage-evaluable tasks meet the formal endpoint gate at their accepted budgets. HopperHop is the
seventh task and is reported separately by takeoff behaviour. Five provide interpretable positive
fidelity evidence. CartpoleBalance formally passes but remains scientifically inconclusive under
the single-point estimator.

This does not broaden the claim to all tasks within 5%. CartpoleBalance remains inconclusive under
the single-point estimator, and HopperHop gets no percentage verdict. The separate
`6743853_[0-24]` 15M array remains PENDING and is no longer a prerequisite. If it runs, read it as
follow-up evidence for persistence at 15M and the 15M HopperHop account, and report conflicts with
this accepted P8 result. Do not cancel it or imply cancellation.
