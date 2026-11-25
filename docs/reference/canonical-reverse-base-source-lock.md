# Canonical reverse Base TruDi source lock

Phase 2 locks the new Base profile to the user-supplied archive
`artifacts/trudi/trudi.zip`, SHA-256
`b148b2c6a9ce368e3a31c1cf7168a3935f1173f4e725677125bf2482b46f0246` (archive git
commit `b564c531575be7149a88a31f520f798bd32b3118`). This is archive-aligned
canonical reverse Base TruDi, not a claim of full paper parity.

The implementation follows the archive's reverse soft TD(lambda) collection and
direct terminal/truncation/boundary recursion, one detached entropy dual for both
rollout shaping and DIME, `learn_backward: false` with an analytic zero-residual
backward Gaussian kernel, and the resolved eight-step dt/friction/config values.
The new checkpoint profile is `canonical_reverse_base` (format 3). Formats 1 and
2 reconstruct their old actor/critic graphs, dt vector, and backward network only
for evaluation; resume is refused rather than semantically converting them.

The score and critic normalization graphs intentionally retain no outer/inner
score clamp. The retained multi-head student candidate is explicitly isolated in
its own legacy profile (`retained_multiteacher_candidate`): it keeps its prior
unnormalized critic, learnable per-step dt with no Base dt factors, backward score,
effective friction `0.6931471805599453`, entropy start `1.0`, and
`aux_loss_mult: 0.1`.
Environment, launcher, cluster, and Viser paths are unchanged.
