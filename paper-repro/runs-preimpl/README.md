# Pre-re-implementation records

The arms moved here were measured by the code before the parity re-implementation
(campaign 6726574 and its successors, up to 2026-08-29). They were moved out of `runs/`
on 2026-08-29 so the re-implementation campaign (jobs 6739244 and 6739245) could write
into clean directories.

`compare.py` reads `runs/<task>/<arm>/seed*/eval_*.json` and joins by seed and step. Two
runs in one directory read as one curve, which is the failure its collision banner exists
to catch. Keeping the old and new arms in separate trees is how that is avoided here.

The `reference` arm was NOT moved. Its numbers are the unchanged baseline both campaigns
compare against, and the reference code did not change.

For a before-and-after read, point compare.py at this tree or copy one arm back
deliberately. Do not merge the two.

## Second batch, 2026-08-30

The five benchmark tasks the original re-implementation campaign never touched --
`BallInCup`, `FingerSpin`, `ReacherEasy`, `CheetahRun`, `HopperHop` -- had their `ours`
arm moved here the same way, ahead of the extension that reran them at current code.
Those records carry `trudi_sha = 29b4701`, the pre-re-implementation tree.

Their gaps under that old code, IQM at the final shared step 14417920, are worth keeping
because they are the "before" column the extension will be read against:

| task | ours (29b4701) | reference | gap |
|---|---|---|---|
| BallInCup | 975.0 | 974.3 | -0.1 % |
| ReacherEasy | 978.2 | 980.6 | 0.2 % |
| CheetahRun | 861.9 | 878.8 | 1.9 % |
| FingerSpin | 654.6 | 721.6 | 9.3 % |
| HopperHop | 39.5 | 1.4 | see below |

Three of the five already passed the gate before any of this work. FingerSpin was the one
real test in the extension. The current-code extension is job `6748416`, accepted at the nominal
10M budget. Its result and the exact 10M-versus-15M caveat are recorded in
[`paper-repro/docs/reimpl-campaign-results.md`](../docs/reimpl-campaign-results.md).

**HopperHop is not a percentage.** It is a hard-exploration task where most seeds sit on a
plateau near return 1.2 and an occasional seed escapes. The reference has one seed of five
escaping (92.2, the rest 1.1-1.4); the old `ours` code has three (121.5, 101.8, and 15.6
climbing). An IQM over five seeds trims exactly the seeds that carry the signal, which is
why the table above would otherwise read a -2815 % gap. Chris ruled on 2026-08-30 that it
stays in the campaign and gets reported as a takeoff rate -- how many seeds leave the
plateau -- and is excluded from any statement of the form "within N percent".

## Current-code extension

Job `6748416` reran these five tasks at current code and the accepted nominal 10M budget. It
passes the repository's endpoint fidelity gate on BallInCup, FingerSpin, ReacherEasy, and
CheetahRun. HopperHop remains a takeoff-rate result with no percentage verdict. See the
[accepted closure record](../docs/reimpl-campaign-results.md#accepted-10m-closure).
