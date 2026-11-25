# Base TruDi: decisions and claim boundaries

Operational details live in the [TruDi reference](../../.agent/references/trudi.md), the twin of this document. This page keeps the decisions and limits that need Chris’s attention; it is not a run recipe.

Logging keys, media axes and declared cadences follow the [logging v2 authority](../reference/logging-authority.md). Base monitoring now defaults off; fixed-protocol evaluation remains on for TruDi.

## What the current implementation supports

The delivered Base TruDi policy is the canonical reverse-trajectory-KL profile. Seven ranked parity repairs landed, but that does not establish full paper parity. The forward-trajectory-KL alternate reproduces an archive-forward-cost surrogate, not full mathematical forward KL; it has only been locally smoke-verified, not trained or evaluated as a campaign. Compatibility loader names do not identify which profile produced a checkpoint.

The four terrain specialists are independent base policies, not heads of one policy. The PPO teachers form an oracle-routed ensemble, not a learned mixture-of-experts. The action-matching student is a distinct design: one canonical-reverse policy receives an oracle-routed teacher action-distance reward during training. Terrain labels are training-only. The retained multi-head KD candidate is not that student and is not congruent with the current canonical Base TruDi implementation.

The privileged-observation base contract is implemented. The final depth successor remains a separate policy and cannot use scan-based checkpoints. The stereo handoff is not available, and the future student lane must not be described as stereo-ready.

## Decisions and gates

A profile-aware run must name its profile explicitly in its records; the loader identity alone cannot establish the objective. Reverse and forward-surrogate results must keep separate run identities and must not be pooled. The forward alternate remains a surrogate claim, not a claim of full forward KL or upstream-run provenance.

No profile-aware campaign or evaluation submission is authorized by this guide. The W0d pre-compute gate and an authorized compute decision remain prerequisites. The operator contract, exact metadata fields, checks, and commands are in the twin reference.

For the initial four-policy comparison, keep each terrain’s capacity choice separate, preserve the per-task transition budget and seed, and run the policies sequentially. Resume restores algorithm/checkpoint state, not simulator physics. A seeded occupancy resume requires a terrain grid: it cannot be applied to gridless Ant-Flat as though that task had terrain cells. This caveat does not rule out ordinary checkpoint resume.

ODE is the headline evaluation sampler because it matches the training-curve axis and is deterministic; SDE remains secondary. The benchmark’s matched sweep, not a hand-run evaluator, owns benchmark comparisons. Manual Viser inspection remains an acceptance step, not a result.

## Scope boundary

This page explains why the implementation and evidence have these limits. Exact commands, flags, task IDs, paths, call stacks, configuration locations, and troubleshooting details belong only in the [operational reference](../../.agent/references/trudi.md). Historical status and campaign results remain owned by the run registers.

The former runbook’s detailed sections are retained in the twin reference under “Operational detail relocated from the Chris-facing runbook”; no section was discarded.
