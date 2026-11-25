# O5 — DP Evaluation Contract

**Status: RATIFIED 2026-07-14 (decision D1).** The user ratified the proposed
thresholds (survival ≥ 0.90× expert, fall/base-contact ≤ expert + 5 pp, tracking
error ≤ 1.5× expert), chose **100 paired evaluation seeds per cell** (the Stage-1
gate failed inside its n=50 CI, and local replays showed the fall estimate is
layout/rig-sensitive), and confirmed the **offline DP is a reported control only**
— it does not gate, so the method's target outcome (offline deficient, corrected
passing) is recordable as success. The machine-readable contract is
[`configs/eval_o5.yaml`](../../configs/eval_o5.yaml); this document is its rationale.

## Scope

O5 defines what "the DP matches the experts" means for **locomotion P3.2** and, by
extension, the evaluation discipline any **Navigation Stage-1 v2** must follow. The
completed Stage-1 v1 (P3.3) stays under its own frozen contract
(`configs/nav_stage1.yaml`) — this file does not reinterpret it.

## Design decisions and their reasons

- **Baselines.** The five canonical experts (`configs/experts.yaml`, `model_4999`)
  are the teachers. The merged-dataset offline DP (P3.1, job 14103386 `final`) is the
  reported control; the corrected DP is the gated policy. Both DP variants are
  evaluated on all five terrain×mode cells, each against that cell's expert.
- **Paired seeds, disjoint ranges.** Evaluation seeds start at 30000 (50 per cell),
  correction seeds at 40000 (20 per cell). Disjointness is enforced structurally:
  `collect_nav_correction.py` (and the P3.2 collector to be built) require an explicit
  seed with no default, and `juwels-nav-stage1.sbatch` refuses a correction seed equal
  to the eval seed. This closes the P3.3 seed-overlap caveat by construction.
- **Episode count (D1 sub-decision).** Default 50 paired seeds/cell for Stage-1
  parity. Caveat carried over from Stage 1: at n=50 a 5 pp safety threshold has wide
  intervals (the Stage-1 obstacle fall delta was `+0.06` with 95% CI `[-0.04, 0.16]`).
  Ratifying n=100 doubles eval time (~2× wall-clock per cell) and roughly halves CI
  width. **Choose 50 or 100 at ratification.**
- **Gate form.** Point-estimate thresholds, exactly like the executed Stage-1 gate,
  with mandatory paired-bootstrap 95% CIs (10,000 resamples) reported alongside every
  gate metric. CIs inform interpretation; they do not override the gate. Proposed
  thresholds per cell (corrected DP vs its expert): survival ≥ 0.90× expert,
  fall/base-contact ≤ expert + 5 pp, velocity-tracking error ≤ 1.5× expert. All five
  cells must pass. The 0.90×/5 pp values mirror Stage 1; the 1.5× tracking ratio is
  new (locomotion has no goal-success analogue) and is the most judgement-laden
  default here.
- **Sampler/checkpoint policy.** Inference always restores the checkpoint's saved
  pre/postprocessors, resets policy history at episode boundaries, and uses the
  trained sampler configuration (`n_obs_steps=2, horizon=16, n_action_steps=8`,
  100 diffusion steps — read from the locomotion checkpoint's `config.json`).
  The gated checkpoint is `final` (`last`); it is never relabelled `best`, and any
  best-checkpoint selection rule must be written into the YAML before evaluation
  starts, not after results are visible.
- **Evidence.** Standing rule: full metric panel AND at least one rollout video
  attached to the policy's own W&B training run (same-run continuation, fail-closed,
  as remediated for Stage 1 on 2026-07-14), plus local+scratch summary JSON/CSV and
  provenance hashes for the DP artifact tree and expert checkpoints. Scratch-only
  MP4s do not count.

## What ratification (D1) decided — 2026-07-14

1. Gate thresholds: **as proposed** (survival 0.90×, ±5 pp safety, 1.5× tracking
   error).
2. Evaluation episode count: **100 paired seeds per cell**. Rationale: Stage 1 was
   rejected on a 1 pp margin inside a ±10 pp CI, and local replays showed the fall
   estimate is layout/rig-sensitive; at n=100 the gate measures the policy rather
   than the draw. This protocol also governs the authorized Stage-1 v2 gate
   estimate (`configs/nav_stage1_v2.yaml`).
3. Offline DP: **control only** — reported against the same thresholds in the same
   tables, but it cannot veto the campaign. The claim under test is the corrected
   pipeline (locked D6/O3); offline-fails/corrected-passes is the method's target
   outcome and must be recordable as success.

Everything else (seed ranges, processors, resets, checkpoint policy, evidence
requirements) is engineering discipline with no scientific degree of freedom.
