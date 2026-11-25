# Term-logging metric schema (S-T-TERM-LOGGING)

Status: implemented on `feat/term-logging` (worktree `.slim/worktrees/term-logging`). This
document is the consumer contract for the new training-log keys; the runner lane's
`term_sizes` analysis reads these names.

## The objective being split

With `v = (trajectory_kl >= kl_bound)` per state, the actor part of the objective
(`trudi/diffusion.py:595-601`, Eq. 19) is:

```text
actor = mean( (1-v) * (-Q + alpha_detached * log_probs) + v * beta_detached * KL )
```

Equivalently, three masked addends:

```text
reward  = mean( (1-v) * -Q )
logp    = mean( (1-v) * alpha_detached * log_probs )
kl      = mean( v * beta_detached * KL )          # reward + logp + kl == actor
```

`entropy_loss` and `lagrangian_loss` tune alpha and beta; they are not actor terms and are
not part of this split.

**Naming trap (pre-existing):** the trainer's logged `actor_loss` (`trudi/base/engine.py:383`)
is the objective's RETURNED total, which also carries the entropy and lagrangian dual losses.
The three masked terms below sum to the actor-only part above, not to that total. The runner
contract (`.agent/plans/runner/analysis-runner-contract.md`, "Term sizes") already warns about this ambiguity.

## Every-update keys (always logged)

Computed detached in `masked_term_metrics` (`trudi/diffusion.py:125-166`), merged into the
objective's metrics at `trudi/diffusion.py:646`, averaged over minibatches and emitted by
`BaseTrainer.update` at `trudi/base/engine.py:399`. `Q`, `log_probs`, `KL`, `alpha`, `beta`,
`v` are the per-state tensors of that update's objective call.

| Key | Formula | Notes |
| --- | --- | --- |
| `actor_term_reward` | `mean((1-v) * -Q)` | masked reward addend |
| `actor_term_alpha_logp` | `mean((1-v) * alpha_detached * log_probs)` | masked entropy-scaled log-prob addend |
| `actor_term_beta_kl` | `mean(v * beta_detached * KL)` | masked trust-region addend |
| `unmasked_reward_compliant` | `mean(-Q \| v=0)` | per-state `-Q` on the compliant side only |
| `unmasked_reward_violated` | `mean(-Q \| v=1)` | NaN when the side is empty |
| `unmasked_alpha_logp_compliant` | `mean(alpha_detached * log_probs \| v=0)` | |
| `unmasked_alpha_logp_violated` | `mean(alpha_detached * log_probs \| v=1)` | NaN when empty |
| `unmasked_beta_kl_compliant` | `mean(beta_detached * KL \| v=0)` | |
| `unmasked_beta_kl_violated` | `mean(beta_detached * KL \| v=1)` | NaN when empty |
| `kl_compliant_fraction` | `mean(1-v)` | the mask's other side; complement of the pre-existing `kl_violation_fraction` |

Cadence: every update, on every minibatch, aggregated as the mean over minibatches. Empty
mask sides read NaN — missing coverage, never zero; log consumers already treat non-finite
values as missing coverage.

## Sampled gradient keys (config-gated)

Config key `training.term_grad_norm_every` (`configs/trudi/shared.yaml:46`, validated
`trudi/config.py:146-148`): non-negative int, **0 = off (default)**. When N > 0, the pass
runs on the **last minibatch of every update whose 0-based iteration index is divisible by
N** (`trudi/base/engine.py:279-280`, selected at `trudi/base/engine.py:324-330`). Last, not
first: with `polyak: 1.0` the reference equals the actor at the start of every iteration, so
the trajectory KL and its gradient are exactly zero on the first minibatch.

Computed in `masked_term_grad_diagnostics` (`trudi/diffusion.py:169-213`) via
`torch.autograd.grad(..., retain_graph=True, allow_unused=True)` w.r.t. the actor's
parameters, wired in at `trudi/diffusion.py:647-663`. It never writes `.grad` and never
touches the optimizer; the caller's own `backward` runs unchanged afterwards.

| Key | Formula | Notes |
| --- | --- | --- |
| `grad_norm_actor_term_reward` | `|| grad_p mean((1-v) * -Q) ||_2` | 0.0 when no state carries the term |
| `grad_norm_actor_term_alpha_logp` | `|| grad_p mean((1-v) * alpha_detached * log_probs) ||_2` | |
| `grad_norm_actor_term_beta_kl` | `|| grad_p mean(v * beta_detached * KL) ||_2` | 0.0 until a state actually violates the bound |
| `grad_cosine_reward_vs_beta_kl` | `cos(grad_p mean(-Q), grad_p mean(beta_detached * KL))` | UNMASKED pair: the masked KL gradient is usually exactly zero (few violations), which would make the cosine permanently undefined. NaN when either gradient is zero. |

Cadence: emitted only on updates where the N-update cadence hits. Consumers must treat
absence as "not sampled at this step", not as zero.

## What this is not

Per-term gradient norms are diagnostics, not additive contributions or causal importance;
the runner contract forbids reading them as either. The action-matching student has no
separate matching actor loss — its matching signal lives in the reward and reaches the actor
through Q — so no matching term appears in this split and none may be invented.

## Diagnostic value heads (step 4, config-gated)

Config key `training.diagnostic_value_heads` (`configs/trudi/shared.yaml`, boolean, validated
`trudi/config.py`, **false = default**). When true, the trainer carries a
`DiagnosticRolloutStorage` whose transitions add the two reward component columns
`reward_task` (= `r_task`) and `reward_penalty` (= `-lambda*dt*d`, already separated at
`trudi/action_matching_runner.py:428-430`; supplied by the runner at
`trudi/action_matching_runner.py:484-485`), and two small value heads
(`trudi/diagnostic_heads.py:58`) — one fit to the task return, one to the teacher-penalty
return. Each head has its own Adam optimizer. Both are pure diagnostics: nothing on the
policy path reads them, no policy or critic gradient flows through them, and every random
choice draws from a dedicated generator (construction is forked off the global RNG), so the
policy update is bit-identical with the heads on or off (tested).

Their targets are horizon-truncated Monte-Carlo returns of each component over the rollout
(`component_returns`, `trudi/diagnostic_heads.py:81`): no bootstrap at the rollout boundary,
continuation zeroed at termination/truncation. They are not the policy critic's GAE targets.

| Key | Formula | Cadence |
| --- | --- | --- |
| `diag_value_task_mse` | pre-fit MSE of the task head against this rollout's task-component returns | every update while enabled |
| `diag_value_teacher_penalty_mse` | pre-fit MSE of the penalty head against the penalty-component returns | every update while enabled |
| `diag_action_grad_norm_task` | batch mean of `||d Q_task(o,a)/da||_2` per state | `term_grad_norm_every` cadence |
| `diag_action_grad_norm_teacher_penalty` | batch mean of `||d Q_pen(o,a)/da||_2` per state | `term_grad_norm_every` cadence |
| `diag_action_grad_cosine_task_vs_teacher_penalty` | batch mean of per-state cosines between the two action gradients, skipping zero-gradient states; NaN if none | `term_grad_norm_every` cadence |

The action gradients are taken w.r.t. the ACTION input on one sampled state batch
(`action_grad_metrics`, `trudi/diagnostic_heads.py:164`), so the norms say how strongly each
value moves the action locally — the teacher's presence in value space, section 4's delayed
and blurred chain, made measurable. The fit itself runs after the update's policy work, so
its cost (FIT_STEPS=64 minibatch steps of FIT_BATCH=4096 per head) is off the policy path.
Heads state rides the checkpoint under `diagnostic_value_heads` only when enabled; heads-off
payloads stay byte-identical to the pre-lane contract.

## Tests

`tests/test_term_logging.py` covers the worked example (`Q=[2,4], alpha_logp=[1,3],
betaKL=[5,7], v=[0,1]` -> `-1, .5, 3.5`, actor target `3`), the training-numerics invariant
(logging on vs off: bit-identical loss, gradients, parameters, Adam state — both `kl_mode`
values), the cadence, the NaN rules, and the names reaching the action-matching runner's
logged dict. `test_trudi_resume.py` and `test_trudi_reverse_base.py` metric comparisons are
NaN-aware since the seam and twin tests compare full metric dicts.
