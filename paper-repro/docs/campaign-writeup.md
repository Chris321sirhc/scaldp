# Reproduction campaign write-up

## Scope and method

This campaign tests whether the implementation under study reaches the reference
implementation's final performance on the reference tasks. The comparison uses
`episode_return_ode_100`, the deterministic ODE evaluation at `c = 1.0`, and the
interquartile mean (IQM) over five seeds at the final step shared by all seeds. The
reported interval is a 95% bootstrap confidence interval. These choices are fixed in
the comparison records ([method and seed definition](../runs/CartpoleBalance/comparison.md#L3-L6)).

The gate is conjunctive: the relative IQM gap at the final shared step must be at most
5%, and the two 95% bootstrap intervals must overlap ([gate definition](../../docs/reports/2026-09-07-reimplementation-parity/campaign-6726574-brief.html#L215-L217)). A failed gate is evidence of a discrepancy at that budget; a passed gate does not identify which implementation detail produced agreement.

## The [15M campaign](../../.agent/cluster-run-ledger.md#L130-L139)

The P8 array contained 80 cells. Five Ant-Flat reference cells failed before
training because the reference path had no usable mjlab backend, leaving seven
comparable DMC tasks ([campaign outcome](../../.agent/cluster-run-ledger.md#L130-L139)).
The table reports their final shared-step IQM at 14,417,920, its 95% bootstrap
interval, the relative IQM gap, and the gate. Each row links to the authoritative
comparison record.

| Task | [Ours IQM (95% CI)](../runs/CartpoleBalance/comparison.md#L6-L6) | [Reference IQM (95% CI)](../runs/CartpoleBalance/comparison.md#L6-L6) | [Relative IQM gap](../runs/CartpoleBalance/comparison.md#L6-L6) | Gate |
|---|---:|---:|---:|---|
| [CartpoleBalance](../runs/CartpoleBalance/comparison.md#L29) | 992.6 (981.4, 998.2) | 976.2 (906.2, 999.8) | 1.7% | Pass |
| [BallInCup](../runs/BallInCup/comparison.md#L29) | 975.0 (325.0, 975.0) | 974.3 (973.0, 975.0) | 0.1% | Pass |
| [FingerSpin](../runs/FingerSpin/comparison.md#L29) | 654.6 (500.8, 852.1) | 721.6 (697.7, 732.5) | 9.3% | Fail |
| [ReacherEasy](../runs/ReacherEasy/comparison.md#L29) | 978.2 (967.5, 981.5) | 980.6 (979.6, 982.1) | 0.2% | Pass |
| [CheetahRun](../runs/CheetahRun/comparison.md#L29) | 861.9 (848.1, 895.8) | 878.8 (867.0, 897.3) | 1.9% | Pass |
| [HopperHop](../runs/HopperHop/comparison.md#L29) | 39.5 (1.1, 114.9) | 1.4 (1.2, 62.0) | 2815.2% | Fail |
| [WalkerRun](../runs/WalkerRun/comparison.md#L29) | 555.3 (407.6, 625.6) | 806.9 (800.1, 828.2) | 31.2% | Fail |

The original Ant-Flat row was not a parity comparison. The later regenerated
reference arm supplied the separate three-arm result below.

## [Ant-Flat three-arm result](../runs/Ant-Flat/comparison.md#L36-L50)

The later Ant-Flat run evaluates the transcribed loop (`ours`), the production runner
path (`ours_runner`), and the regenerated reference arm at the same final shared step,
14,417,920 ([three-arm endpoint](../runs/Ant-Flat/comparison.md#L38-L46)).
This is the P9 stack pass. The three-arm result is:

| Arm | [IQM (95% CI)](../runs/Ant-Flat/comparison.md#L40-L44) | [Relative IQM gap to reference](../runs/Ant-Flat/comparison.md#L40-L46) |
|---|---:|---:|
| [ours](../runs/Ant-Flat/comparison.md#L38-L44) | 49.4 (47.4, 53.2) | 10.3% |
| [ours_runner](../runs/Ant-Flat/comparison.md#L38-L46) | 48.6 (47.8, 51.3) | 11.9% |
| [reference](../runs/Ant-Flat/comparison.md#L38-L46) | 55.1 (50.3, 57.0) | — |

The gate fails against the reference because the `ours` gap is 10.3% and the intervals
overlap ([Ant gate](../runs/Ant-Flat/comparison.md#L29-L33)). The runner is 1.7% from
`ours`, with overlapping intervals ([runner comparison](../runs/Ant-Flat/comparison.md#L42-L48)). Thus neither implementation arm matches the reference, and the runner adds no separate defect detectable by this result. The later regenerated three-arm Ant result supplies the eventual 15M parity result, but it does not turn the failed original reference cells into evidence from the original campaign.

## Curve shape: Ant is not DMC

Ant-Flat does not have the same curve shape as the DMC failures. At 2,621,440 steps,
`ours` is at 20.1 while the reference is at 16.6; by 5,898,240 steps the reference
has passed `ours`, and at the endpoint the reference reaches 55.1 while `ours` is at
49.4 ([Ant curve](../runs/Ant-Flat/comparison.md#L11-L16), [Ant endpoint](../runs/Ant-Flat/comparison.md#L24-L33)). Ant therefore starts ahead and later falls behind.

The DMC failures show a different late-takeoff pattern. On WalkerRun, `ours` stays
near 50 from about 2.6M to 8.5M steps before rising. On FingerSpin, `ours` stays
below 12 until about 3.3M steps and then improves late
([15M curve reading](../../docs/reports/2026-09-07-reimplementation-parity/campaign-6726574-brief.html#L269-L272)). The extension makes the
timing distinction explicit: the reference reaches return 500 at 5.0M on every seed
of both tasks; `ours` reaches it between 7.5M and 17.4M on the seeds that do so, with
one FingerSpin seed never reaching it ([takeoff table](../../docs/reports/2026-09-07-reimplementation-parity/extension-6730743-brief.html#L204-L225)).

No unified explanation currently explains both the Ant and DMC shapes. In particular,
both Ant arms rise between the final two measurements, so a budget artefact remains
possible for Ant ([Ant curve](../runs/Ant-Flat/comparison.md#L28-L29)). The Ant curve
must not be folded into the DMC late-takeoff mechanism merely because both comparisons
fail their gate.

## The [50M extension](comparison-50M-6730743.md#L1-L7)

The extension reran WalkerRun and FingerSpin to a final shared step of 49,807,360
([extension endpoint](comparison-50M-6730743.md#L21-L21)). The
records were split from the shared run directories before comparison; the final results
are:

| Task | [Ours IQM (95% CI)](comparison-50M-6730743.md#L14-L15) | [Reference IQM (95% CI)](comparison-50M-6730743.md#L14-L15) | [Relative IQM gap](comparison-50M-6730743.md#L14-L15) | Gate |
|---|---:|---:|---:|---|
| [WalkerRun](comparison-50M-6730743.md#L14-L21) | 910.7 (884.6, 926.2) | 923.6 (887.3, 934.9) | 1.4% | Pass |
| [FingerSpin](comparison-50M-6730743.md#L48-L69) | 667.9 (501.2, 737.7) | 737.3 (736.3, 737.7) | 9.4% | Fail |

WalkerRun changes from a 31.2% gap with disjoint intervals at 15M to a 1.4% gap with
overlapping intervals at 50M ([split check](comparison-50M-6730743.md#L3-L7), [Walker
gate](comparison-50M-6730743.md#L37-L41)). The reference had not plateaued at 15M: its
WalkerRun IQM rose from 801 to 807 over the last 1.3M of that run and reached 923.6 by
50M ([plateau correction](../../docs/reports/2026-09-07-reimplementation-parity/extension-6730743-brief.html#L279-L286)). The 15M Walker
endpoint therefore overstated the eventual difference.

FingerSpin remains a failure, but its final seed distribution explains why the endpoint
alone is insufficient. The five `ours` endpoints are 737.0, 738.0, 703.2, 563.5, and
470.1; the reference endpoints lie within a 1.9-unit spread. Two `ours` seeds reach the
reference's own result to a tenth, while the other seeds remain lower
([per-seed endpoints](../../docs/reports/2026-09-07-reimplementation-parity/extension-6730743-brief.html#L232-L241), [extension result](comparison-50M-6730743.md#L65-L73)).
This rules out B1 and B7 as the primary cause of the FingerSpin result: the
target-resolution and critic-capacity differences do not prevent every seed from reaching
the reference level. The remaining candidates are B3, B8, and B2
([extension attribution boundary](../../docs/reports/2026-09-07-reimplementation-parity/extension-6730743-brief.html#L244-L275)).

Stalled seeds are one outcome, not one mechanism. `BallInCup/ours/seed2000` had
`entropy_temperature` pinned at the floor, whereas the stalled FingerSpin seeds ended at
0.0132 and 0.0159 with healthy entropy signatures
([separate stalled-seed signatures](../../docs/reports/2026-09-07-reimplementation-parity/extension-6730743-brief.html#L288-L294)). The campaign
therefore keeps those outcomes separate rather than treating them as one diagnosed failure.

## Attribution boundaries

The DMC actor path is term-by-term congruent with the reference according to the
equivalence check, while the material differences are concentrated in the critic and
network shape ([comparison attribution note](../runs/WalkerRun/comparison.md#L31-L35), [divergence summary](divergence-register.md#L199-L222)). The campaign can therefore say that the observed DMC gap is consistent with critic-side structural differences, not that it has isolated one of them.

The 50M extension establishes a delay-versus-ceiling distinction for WalkerRun: more
budget closes the gap. It does not establish which of B3, B8, or B2 causes the FingerSpin
delay, because the extension compares complete arms rather than changing one divergence at
a time ([extension limitation](../../docs/reports/2026-09-07-reimplementation-parity/extension-6730743-brief.html#L261-L276)). The Ant result has
an even narrower boundary: it is one task on the project's own mjlab simulator with no
paper anchor, and it tests whether the runner behaves like the transcribed loop, not
whether the runner matches the paper ([P9 scope](P9-stack-pass-plan.md#L42-L50)).

Chris decided on 2026-08-29 to reimplement the critic correctly instead. This write-up
does not propose a critic ablation, because the campaign does not attribute the DMC
delay to one critic divergence.

## Divergence register

The register identifies the relevant structural differences without treating them as
diagnosed causes:

- **B1:** the reference constructs the critic target distribution by integrating a
  Gaussian CDF over bin edges; `ours` samples an unnormalised Gaussian PDF at atom centres
  and handles out-of-range targets differently ([B1](divergence-register.md#L22-L32)).
- **B2:** the reference masks truncated transitions from the critic loss; `ours` does
  not. The DMC tasks truncate at episode boundaries, so this difference is directly
  relevant to their training curves ([B2](divergence-register.md#L34-L43)).
- **B3:** the reference adds a learnable `zero_dist` logit prior to the critic; `ours`
  has no counterpart ([B3](divergence-register.md#L45-L49)).
- **B7:** the reference uses deeper critic encoder, head, and predictor components than
  `ours` ([B7](divergence-register.md#L69-L73)). The 50M FingerSpin result makes this a
  poor primary explanation, but does not erase the implementation difference.
- **B8:** the reference freezes the auxiliary target at collection, while `ours`
  recomputes it during minibatch updates; the target action, feature dimension, predictor,
  and truncation treatment also differ ([B8](divergence-register.md#L75-L85)).

The P9 comparison adds the runner boundary: neither Ant `ours` arm matches the reference,
so P9 adds no evidence that the runner is the cause of the core/reference gap
([P9 result](../runs/Ant-Flat/comparison.md#L46-L52)).

## Data integrity caveats

Run directory names do not encode the training budget. The 50M records therefore landed
beside the 15M records and had to be separated by `wandb_run`. The split is verified:
applying the other run in each directory reproduces the published 15M WalkerRun and
FingerSpin verdicts to the decimal, and `compare.py` now refuses to read two runs as one
curve ([split and verification](comparison-50M-6730743.md#L3-L7), [comparison guard](../../docs/reports/2026-09-07-reimplementation-parity/extension-6730743-brief.html#L297-L307)).

The directory sweep found exactly two independent gate-record collisions:
`Ant-Flat/reference/seed1000` held `eval_524288.json` from `ipi67ukq` beside the
campaign records from `zlyes3o4`, and `CartpoleBalance/reference/seed1000` held the
same step from `1cg9rgnz` beside `gf1417dl`. Both strays came from gate runs writing to
the campaign log root. Neither entered a shared-step set because no other seed has a
record at 524288. After moving the strays to `paper-repro/runs/_stray/` and regenerating
both comparisons, Ant-Flat still fails at 10.3% and CartpoleBalance still passes
([Ant result](../runs/Ant-Flat/comparison.md#L29-L33),
[CartpoleBalance result](../runs/CartpoleBalance/comparison.md#L29-L33)).

## Checkpoint correction

The original 80-cell P8 campaign saved no trained policy on either arm because upstream
sets `save_final_checkpoint: false` and the reference arm supplied no override
([checkpoint correction](sync-window-2026-08-29.html#L323-L328)). Commit `4ddc052` fixes
that setting for later runs. The later Ant reference and runner arms each have ten
checkpoint files. This correction affects reproducibility and subsequent inspection, not
the already recorded IQM comparisons.

## What the campaign did not deliver

**Traceability.** Across the swept run directories, excluding `_local-smokes` and
`_stray`, all 880 `ours` evaluation records have `wandb_run: null`. All 880 reference
records and all 110 `ours_runner` records carry an ID. The `ours` records therefore cannot
be traced to a workspace run. That is missing provenance, not a presentation problem, and
it is why this write-up uses the JSON records as its evidence.

**Policies to replay.** The 80 campaign cells saved no final policy, so they cannot meet
the requirement to replay final models in a play environment. Re-running cannot recover
them because same-seed episodes are not reproducible across processes. The later Ant-Flat
reference and runner arms do have checkpoints ([checkpoint correction](sync-window-2026-08-29.html#L323-L328)).

**Ant-Flat video.** None of the three Ant-Flat arms produced video. The clip path assumes a
deployment sampler and deployment seed, calls `build_mjlab_env` without the Ant task
contract, and passes terrain difficulty to a task without a terrain generator. The failure
is caught and reported rather than fatal. This is Ant-specific: DMC video pass 6730763
recorded four clips per cell and a policy checkpoint
([P9 video diagnosis](divergence-register.md#L260-L279),
[DMC video pass](../../.agent/cluster-run-ledger.md#L167-L170)).

## Conclusion

The campaign establishes four bounded conclusions. First, most 15M DMC tasks pass the
pre-registered final shared-step gate, while WalkerRun, FingerSpin, and HopperHop fail it
([15M table](#the-15m-campaign)). Second, WalkerRun's 50M result passes, showing that its
15M discrepancy was a delayed takeoff rather than a demonstrated lower ceiling
([WalkerRun extension](comparison-50M-6730743.md#L37-L41)). Third, FingerSpin still
fails at 50M and remains consistent with a variable takeoff delay, with B3, B8, and B2
left as un-attributed candidates ([FingerSpin extension](comparison-50M-6730743.md#L71-L75)).
Fourth, Ant-Flat supplies a later three-arm 15M result in which the runner tracks the
transcribed loop but neither arm reaches the regenerated reference result
([Ant P9 result](../runs/Ant-Flat/comparison.md#L36-L50)).

The campaign cannot attribute the DMC delay to one divergence, cannot use Ant's curve as
evidence for the DMC mechanism, and cannot claim paper parity for the runner path on the
basis of Ant. The next implementation decision is therefore the one already made: correct
the critic, without proposing a critic ablation.
