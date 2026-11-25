# Re-implementation spec

The complete list of what has to change in `trudi/` so our implementation matches the
reference, with the code to change it. Produced 2026-08-29. The baseline is
`divergence-register.md` (2026-08-27); that register is reprinted here as spec entries, and
this document adds what the register missed. Three claims from the register turned out to
need correction; they are marked as such and carry the evidence.

Method: four parallel line-by-line reads (evaluation and play environments; checkpoint
evaluation; collection, storage and RNG; a full sweep of `reppo_dime_rev_kl.py`,
`reppo_util.py`, `torch_models.py`, `torch_control_net.py` for counterpartless features),
then every load-bearing anchor re-opened and confirmed in this session. The campaign
numbers are treated as settled and are not re-analysed.

The reference tree is `paper-repro/vendor/trudi-b564c531/`, cited as `ref:`. Our code is
`trudi/` and `paper-repro/repro/`, cited as `ours:`.

## How to read this document

- **Decision column.** `match` = make ours equal the reference. `deviate-by-flag` = a
  named, config-switchable key with both directions implemented, because one side is
  deliberately different and Chris decides which way it points. `inert` = different, but
  it cannot move a compared number, or it corrects a register misreading.
- **Flags.** Every deliberate deviation is a config key with a default. Defaults below
  are recommendations; Chris sets them at review. Code defaults preserve the exact graphs
  that produced the G1 results, so applying the diffs alone changes no existing run and
  breaks no existing checkpoint. Flipping a critic or score-net flag changes parameter
  shapes and invalidates loading old checkpoints into the new module; a reference-parity
  rerun retrains from scratch anyway.
- **Diffs.** One cumulative unified diff per file, listed in the section of the primary
  item. Secondary items name their file. Each diff applies cleanly to the current
  tree. Nothing has been applied.
- **IDs.** Register IDs are reused (B1 to B9, D1 to D4). The register's class A table rows
  are numbered A1 to A5 here and its class C bullets are not renumbered. New findings are
  N1 upward.

## Summary table

| ID | What differs | ref | ours | Decision | Recommended default |
|---|---|---|---|---|---|
| B1 | Critic target: HL-Gauss CDF over bin edges, sigma 0.75 bin widths, targets clipped, versus Gaussian pdf at atom centres | `src/torchrl/reppo_util.py:762-783` | `trudi/networks.py:135-140` | deviate-by-flag `network.critic_target_mode` | `hl_gauss` |
| B2 | Critic loss drops truncated rows and the whole final rollout row; ours masks nothing | `src/torchrl/reppo_dime_rev_kl.py:192,251-268` | `trudi/networks.py:142-144` | deviate-by-flag `training.critic_truncation_mask` | on |
| B3 | Critic logits carry `+ 40.9 * zero_dist`, a learnable prior initialised at `hl_gauss(0)`; ours has none | `src/networks/torch_models.py:221-229,235` | `trudi/networks.py:128-133` | deviate-by-flag `network.critic_zero_dist` | on |
| B4 | Score net depth: `num_layers: 3` there is 2 hidden + output; our `layers: 3` is 3 hidden + output | `src/networks/reppo_dime/models/torch_control_net.py:63-78`, `config/reppo_dime_torch.yaml:99` | `trudi/networks.py:27-41`, `trudi/base/engine.py:55` | match (config value 3 -> 2) | `actor_layers: 2` |
| B5 | Time embedding: learnable-phase Fourier features projected by a 2-layer MLP to 16 dims; ours is a fixed 32-dim sinusoidal, raw | `torch_control_net.py:36-48,82-93` | `trudi/networks.py:44-53,67,86` | deviate-by-flag `network.time_embedding` | `fourier_mlp` |
| B6 | Score output clamp at 1e4; ours unclamped | `torch_control_net.py:100` | `trudi/networks.py:87` | deviate-by-flag `network.score_output_clip` | `1.0e4` |
| B7 | "Critic encoder, head and predictor depths 2 vs 1" | `torch_models.py:35-95,162-229` | `trudi/networks.py:109-122` | **register correction: inert** (see section) | none |
| B8 | Aux loss target: captured once at collection from the same next-action draw, feature width 512, masked; ours recomputes per minibatch from a fresh draw at width 256, unmasked | `reppo_dime_rev_kl.py:147-156,165,249,269-276` | `trudi/base/engine.py:250-257`, `trudi/networks.py:146-156` | match (freeze target, width 512) | both |
| B9 | Normaliser: the reference updates twice per raw observation and recomputes the Chan offset after the mean update; ours-DMC already matches the double count, the runner does not, and nobody matches the offset bug | `reppo_util.py:454-472` | `trudi/normalizer.py:33-41`, `repro/arms/ours.py:181,193`, `trudi/runner.py:526,543` | deviate-by-flag `training.normalizer_chan_delta`, runner opt-in | **`pre` on both paths (Chris, 2026-08-29, decisions T29)**; `post` stays available for a reference-parity rerun |
| A1-A5 | vmin/vmax, num_envs, num_eval cadence, render interval, polyak | `config/reppo_dime_torch.yaml`, `reference.py:66-76` | `configs/trudi/shared.yaml`, `repro/provenance.py` | match by config | register's table |
| N1 | mjlab evaluation condition: reference evaluates on the play config; `ours_runner` evaluates on the training config | `src/env_utils/torch_wrappers/mjlab_env.py:125-129` | `trudi/runner.py:613-624` | deviate-by-flag `eval_play_env` | **on (Chris, 2026-08-29, decisions T28), plus one bridging campaign that records the training-config number alongside** |
| N2 | Ant-Flat play variant exists; what a replay needs | `unitree_rl_mjlab/src/tasks/classic/config/__init__.py:23-27` | - | documented recipe | - |
| N3 | Checkpoint evaluation: 6 modes per checkpoint on the reference, 1 mode on ours; our ODE sampler has no coefficient parameter | `batch_evaluate_checkpoints.py:558-617`, `src/jaxrl/reppo_dime_eval.py`, `torch_dime_integrators.py:152-198` | `repro/evaluate.py:18-53`, `trudi/diffusion.py:290-333` | new capability + one `trudi/` diff | - |
| N4 | SDE headline vs ODE harvest | `reppo_dime_rev_kl.py:1399-1412` | `repro/arms/reference.py:21-25,180` | resolved: the campaign compared ODE to ODE on both arms | - |
| N5 | Score net activation GELU (reference) vs SiLU (ours) | `torch_control_net.py:59,70` | `trudi/networks.py:31` | deviate-by-flag `network.score_activation` | `gelu` |
| N6 | `torch.set_float32_matmul_precision("high")` set on the DMC arm, unset on the runner arm | `reppo_dime_rev_kl.py:43` | `repro/arms/ours.py:35` | inert (note) | - |
| N7 | Reference checkpoints carry no RNG state and resume at step 0; ours carries both | `reppo_dime_rev_kl.py:781-792,858-859` | `trudi/base/engine.py:355,424-428` | inert (keep ours) | - |
| N8 | RNG draw topology differs (two chains per collection step there; one plus an update-start chain here); eval draws shift the global stream differently | `reppo_dime_rev_kl.py:113,147` | `repro/arms/ours.py:182`, `trudi/base/engine.py:174` | inert (documented) | - |
| N9 | `torch.backends.cudnn.deterministic` assigned only on the reference, from a config whose value is false | `reppo_dime_rev_kl.py:946`, `config/platform/torch.yaml:5` | `repro/arms/ours.py:110-112` | inert (equal today) | - |
| N10 | Dead config knobs on the reference trainer, beyond the register's class C list | `config/reppo_dime_torch.yaml` | - | inert (list) | - |
| N11 | DMC evaluation protocol properties both arms share (single sim steps at eval, fixed reset keys, no EpisodeWrapper, no auto-reset) | `mujoco_playground_env.py:19-56,159-161` | same file via `ours.py:115` | informational | - |

---

## Part 1: the critic

### B1. The critic's target distribution

**Logic.** The reference builds its target with HL-Gauss: it clips the TD target into
`[vmin, vmax]`, then integrates a Gaussian CDF with sigma `0.75 x bin_width` over
`num_atoms + 1` edges spanning `vmin - bw/2` to `vmax + bw/2`, and takes the probability
mass between adjacent edges (`ref: reppo_util.py:762-783`). Ours evaluates an
un-normalised Gaussian pdf at the atom centres with sigma equal to one full bin width and
normalises by the sum of the sampled weights
(`ours: trudi/networks.py:135-140`). Three mechanisms differ at once. Clipping: a target
outside the support puts its whole mass on the edge atom in the reference; in ours the
mass falls outside every atom and is silently lost to the normalisation. Smoothing width:
HL-Gauss spreads each target over roughly two bins with correctly normalised mass; the pdf
trick under-covers the edges and over-smooths the centre. Guard epsilons: the reference
carries `1e-6` inside the sqrt and on the normaliser (`reppo_util.py:775,779`); ours has a
single `clamp_min(1e-12)` (`networks.py:140`). The reference's construction is the one the
paper specifies, and it touches every critic gradient of every iteration, which is why
this leads the critic family that the campaign isolated.

**Anchors.** ref `src/torchrl/reppo_util.py:762-783`, `src/networks/torch_models.py:221-229`;
ours `trudi/networks.py:135-140`.

**Diff.** `trudi/networks.py` (diff 1 below), plus config key
`network.critic_target_mode`. `hl_gauss` matches the reference exactly, including the
epsilons. `pdf_centres` preserves today's graph bit for bit.

**Test.** `tests/test_trudi_networks.py`, class `TestHLGauss`:
- a target at an atom centre produces the analytic two-bin split `(1/2 -/+ 1/(2z))`
  corrected by the CDF overlap, and rows sum to 1;
- a target far below `vmin` puts probability 1 (within 1e-6) on the bottom atom, and the
  same for the top, which is the clip behaviour ours lacks;
- `target_mode="pdf_centres"` reproduces the current tensor exactly (golden value from
  the pre-change code path).

### B2. The critic loss has no truncation mask

**Logic.** The reference zeroes the loss of every truncated transition and additionally
forces `truncated[-1] = 1.0`, so the whole final rollout row is dropped from both the
critic loss and the auxiliary loss (`ref: reppo_dime_rev_kl.py:192` writes through the
stored TensorDict in place; `:251-256` builds `truncation_mask = 1 - truncations`; the
mask weights the losses at `:265-268` and `:269-276`). The all-ones branch at `:251-254`
applies only when the env sets `partial_reset: true`, which is ManiSkill only; both our
backends run `partial_reset: false` (`ref: config/env/mjx_dmc.yaml:11`,
`config/env/mjlab.yaml:37`), so the mask applies. Ours takes a plain mean over every row
(`ours: trudi/networks.py:142-144`). On DMC every episode boundary is a truncation
(`ours: repro/arms/ours.py:184-186`), and at 1024 envs and 128 steps a rollout contains
about 130 truncated rows plus the 1024 forced ones, roughly 0.9 percent of the batch,
always concentrated at episode boundaries where the bootstrapped value is largest. The
target recursion itself already agrees: ours clones the truncation column and forces the
boundary before recursing (`ours: trudi/storage.py:125-126` against
`ref: reppo_dime_rev_kl.py:192`), so this item is purely about the loss mask.

**Anchors.** ref `reppo_dime_rev_kl.py:188-203,251-268`; ours `trudi/networks.py:142-144`,
`trudi/storage.py:104-137`, `trudi/base/engine.py:248-251`.

**Diff.** `trudi/base/engine.py` (diff 4) and `trudi/networks.py` (diff 1), plus config key
`training.critic_truncation_mask`. The mask weights the numerator and keeps the
reference's denominator (a mean over all rows, masked rows contributing zero), which is
`(mask * per_row).mean()`.

**Test.** `tests/test_trudi_reverse_base.py`, class `TestTruncationMask`: one storage row
marked truncated contributes exactly zero to the loss; the final row contributes zero even
when not truncated; with the flag off the loss equals the current value.

### B3. No `zero_dist` logit prior

**Logic.** The reference initialises a learnable parameter at `hl_gauss(0)`, the
histogram of value zero under the critic's support, and adds `40.9 * zero_dist` to every
critic logit vector before the softmax (`ref: torch_models.py:221-229,235`). This is a
strong learnable pull of the value distribution toward zero that decays only where the
TD loss pushes back. It interacts with B1: the prior's scale is expressed in the same
atom basis as the target, and 40.9 is a large logit offset, so the critic's early
predictions hover near zero return until evidence accumulates. Ours has no counterpart
(`ours: trudi/networks.py:128-133`), so our critic starts near-uniform over the support.
With the campaign's supports of `[0, 150]`, a near-uniform start predicts 75 where the
reference predicts near 0; that difference feeds straight into the actor's reward term.

**Anchors.** ref `torch_models.py:221-238`; ours `trudi/networks.py:123-133`.

**Diff.** `trudi/networks.py` (diff 1), plus config key `network.critic_zero_dist`.
The parameter exists only when the flag is on, so existing checkpoints keep loading.

**Test.** `tests/test_trudi_networks.py`, class `TestZeroDist`: with the flag on, the
parameter's initial value equals `hl_gauss(0)` of the same support; adding the prior
shifts the expected value of a zero-logit critic toward `vmin`; a gradient step on the
critic loss updates `zero_dist`.

### B4. The score network is a different depth

**Logic.** The reference's `ControlNetwork` with `num_layers: 3` builds one input block,
one middle block (the loop runs `num_layers - 2` times), and the output layer: 2 hidden
layers plus output, with the single LayerNorm on the middle block
(`ref: torch_control_net.py:51-80`, `layer_norm: true` at
`config/reppo_dime_torch.yaml:108`). Ours passes the same 3 to `_mlp`, which builds one
hidden block per value of `layers`: 3 hidden plus output, with the LayerNorm after the
second hidden linear (`ours: trudi/networks.py:27-41,76-77`, `engine.py:55` reads
`network["actor_layers"]`). Same config number, one extra hidden layer of 512 units here.

**Anchors.** ref `torch_control_net.py:51-80`; ours `trudi/networks.py:10-41,56-79`,
`trudi/base/engine.py:54-55`, `repro/provenance.py:52`.

**Fix.** Config only: `network.actor_layers: 2`. Under our convention that is 2 hidden
plus output, and `norm_positions={1}` puts the LayerNorm after the second hidden linear,
which is where the reference puts it. `repro/provenance.py:52` gets the corrected trace
string. No code change.

**Test.** `tests/test_trudi_networks.py`, class `TestScoreDepth`: with `layers=2`,
`TimeConditionedScore.net` has exactly three Linear modules with shapes
`in -> 512`, `512 -> 512`, `512 -> action_dim`, and exactly one LayerNorm, positioned
after the second Linear.

### B5. The time embedding is a different scheme

**Logic.** The reference embeds the diffusion step with a learnable-phase Fourier
feature: a `linspace(0.1, 100)` coefficient buffer and a learnable `timestep_phase`
produce sin/cos features of 64 dims, which a 2-layer GELU MLP projects to 16
(`ref: torch_control_net.py:36-48,82-93`); Appendix C of the paper describes this. Ours
concatenates a fixed 32-dim sinusoidal embedding with no projection
(`ours: trudi/networks.py:44-53,67,86`). Both sides feed the raw step index
(`ref: torch_dime_integrators.py:37,48` pass `step` and `step + 1`;
`ours: trudi/diffusion.py:202-206` passes `step`), so the input scale agrees and the
difference is purely the encoding and its learned projection. The projection gives the
network a learned, low-dimensional time axis; a raw sinusoidal gives it a fixed,
high-dimensional one. This changes what the score net can express per step, and the
score net is the actor's whole backward model.

**Anchors.** ref `torch_control_net.py:36-48,82-93`; ours `trudi/networks.py:44-53,56-87`.

**Diff.** `trudi/networks.py` (diff 1), plus config key `network.time_embedding`.
`fourier_mlp` transcribes the reference including the learnable phase;
`sinusoidal` preserves today's graph. `trudi/diffusion.py` (diff 5) threads the key
through `DiffusionActor`.

**Test.** `tests/test_trudi_networks.py`, class `TestFourierTimeCoder`: output shape is
`(batch, 16)`; `timestep_phase` receives a gradient; with `time_embedding="sinusoidal"`
the module's state dict keys are exactly today's (checkpoint compatibility).

### B6. No `outer_clip` on the score output

**Logic.** The reference clamps the score network's output to plus or minus 1e4
(`ref: torch_control_net.py:100`). Ours does not clamp (`ours: trudi/networks.py:87`).
The clamp is a guard rail: it only bites once a score component exceeds 1e4, but it also
bounds the backward model's influence inside the SDE update, and it is part of what the
reference's checkpoints were trained with. `inner_clip: 1e2` is stored and never used on
either side (`torch_control_net.py:31` vs a forward that reads only `outer_clip`).

**Anchors.** ref `torch_control_net.py:30,100`; ours `trudi/networks.py:81-87`.

**Diff.** `trudi/networks.py` (diff 1), plus config key `network.score_output_clip`.

**Test.** `tests/test_trudi_networks.py`, class `TestScoreClip`: with the clip set, a
forward on inputs that produce components beyond 1e4 returns values bounded by it; with
`null`, outputs are unbounded.

### B7. Register correction: the critic depths already agree

The register's B7 says the reference reads `num_critic_encoder_layers`,
`num_critic_head_layers`, `num_critic_pred_layers`, all 2, while ours hard-codes 1 for
all three, and calls it a structural divergence. Counting blocks instead of config
numbers dissolves it. The reference's `FCNN(layers=N)` builds `N - 1` normed
Linear + RMSNorm + SiLU blocks followed by one bare output Linear
(`ref: torch_models.py:35-95`). Our `_mlp(layers=N)` builds `N` normed blocks followed by
one bare output Linear (`ours: trudi/networks.py:27-41`). So the reference's
`layers=2` is the same block structure as our `layers=1`:

| module | reference `FCNN(layers=2)` | ours `_mlp(layers=1)` |
|---|---|---|
| encoder | `Linear(in, 512) + RMSNorm + SiLU`, `Linear(512, 512)` | `Linear(in, 512) + RMSNorm + SiLU`, `Linear(512, feature_dim)` |
| head | `SiLU`, `Linear(512, 512) + RMSNorm + SiLU`, `Linear(512, atoms)` | `SiLU`, `Linear(feat, 512) + RMSNorm + SiLU`, `Linear(512, atoms)` |
| predictor | `SiLU`, `Linear(512, 512) + RMSNorm + SiLU`, `Linear(512, 512)` | `SiLU`, `Linear(feat, 512) + RMSNorm + SiLU`, `Linear(512, feat)` |

Block for block these are identical once `feature_dim` is 512, which is B8's width row.
The only real depth consequence in the register's B7 is therefore the feature width, and
the register already carries it inside B8. The same correction applies to B8's
"predictor depth 2 vs hard-coded 1" row. Decision: **inert**, no diff to depths, and
`provenance.py`'s trace for `actor_layers` is the one that needed a config change (B4).

**Test.** `tests/test_trudi_networks.py`, class `TestBlockParity`: builds the reference
block sequence from primitives (no vendor import) and ours with `layers=1`,
`feature_dim=512`, and asserts the two Linear-shape sequences are equal for encoder, head
and predictor.

### B8. The auxiliary loss target is fresher in ours

**Logic.** The reference computes its auxiliary target once, at collection: the critic's
`pred_module` applied to the current pair is regressed toward the features of
`(next_obs, next_action)`, where `next_action` is the same draw that produced
`next_value` and the shaped reward (`ref: reppo_dime_rev_kl.py:147-156` computes it,
`:165` stores `next_embeddings`, `:249` reads it back, `:269-276` applies the masked MSE).
The stored target is frozen across all 4 epochs and 128 minibatches. Ours recomputes the
target per minibatch from the then-current critic and a fresh per-minibatch actor draw
(`ours: trudi/base/engine.py:250-257`, `trudi/networks.py:146-156`), so the target drifts
as the critic learns within one update, consumes one extra actor chain per minibatch, and
carries a feature width of 256 instead of 512 (`ours: configs/trudi/shared.yaml:45`,
`engine.py:89`). The width is the part that changes capacity; the drift and the extra
draws change what the predictor learns and what the update costs.

**Anchors.** ref `reppo_dime_rev_kl.py:147-156,165,249,269-276`;
ours `trudi/base/engine.py:168-187,200,248-257`, `trudi/networks.py:146-156`,
`trudi/storage.py:8-35`, `configs/trudi/shared.yaml:45`.

**Diff.** `trudi/storage.py` (whole diff), `trudi/base/engine.py` (diff 4),
`trudi/networks.py` (diff 1), and config key `network.auxiliary_feature_dim: 512` in
`provenance.py`. The one soft-target draw at update start now also produces the frozen
features, which land in a new storage column and reach the loss through the batch. No
parameter update happens between collection and update start, so drawing there instead
of at collection is distributionally identical (the register's class C reasoning), while
the per-minibatch draw and the width defect are gone.

**Test.** `tests/test_trudi_reverse_base.py`, class `TestAuxiliaryTarget`: the auxiliary
target tensor is identical across all minibatches of one update; the loss is masked with
the B2 mask; a storage built without `feature_dim` yields batches without the column and
the old one-arg behaviour still raises on a missing target source.

---

## Part 2: the score network (B4, B5, B6, N5)

B4, B5 and B6 are above. The register missed the activation function.

### N5. GELU versus SiLU in the score net

**Logic.** The reference's `ControlNetwork` uses GELU in every block, time coder included
(`ref: torch_control_net.py:46,59,70`). Ours uses SiLU everywhere (`ours:
trudi/networks.py:31`). The critic and actor MLPs use SiLU on both sides
(`ref: torch_models.py:15-16`, `get_activation("swish")`), so this is a score-net-only
divergence. GELU and SiLU differ most for small negative inputs, which is exactly the
regime of a score output initialised at 1e-8.

**Anchors.** ref `torch_control_net.py:46,59,70`; ours `trudi/networks.py:25,31`.

**Diff.** `trudi/networks.py` (diff 1), `trudi/diffusion.py` (diff 5), config key
`network.score_activation`.

**Test.** `tests/test_trudi_networks.py`, class `TestScoreActivation`: with `gelu`, the
hidden modules are `nn.GELU`; with `silu` they are `nn.SiLU`; the critic's `_mlp` stacks
stay SiLU in both cases.

---

## Part 3: the observation normaliser (B9)

### B9. Double update and the Chan offset

**Logic.** Two mechanisms, now separated because our arms differ on one of them.

Double count. The reference calls its normaliser on the acting observation and again on
the next observation inside one collection step (`ref: reppo_dime_rev_kl.py:110-111`
and `:145,150`), so every raw observation enters the running statistics twice. Our DMC
arm transcribes that deliberately (`ours: repro/arms/ours.py:181,193` with the comment at
`:189-192`), so the DMC arms agree and the register's "ours counts once" no longer
describes the DMC arm. Our runner arm counts each observation once: it normalises only
the next observation and carries the normalised tensor forward
(`ours: trudi/runner.py:526,543`).

Chan offset. The reference updates the mean first and then recomputes the offset
`delta2 = batch_mean - self._mean` against the already-updated mean
(`ref: reppo_util.py:454-461`), which shrinks the cross term and systematically
underestimates the combined variance. Ours uses the pre-update delta
(`ours: trudi/normalizer.py:33-41`), which is the correct Chan formula. The register
calls this correctly: ours is right and the reference is wrong.

Per the no-silent-fixes rule both directions are switchable and nothing changes without
Chris's key. The eps placement agrees (`ref: reppo_util.py:397,471` against
`ours: trudi/normalizer.py:12,44`), and eval-time freezing agrees
(`ref: reppo_dime_rev_kl.py:390,436` against the fact that our forward never updates).

**Anchors.** ref `reppo_util.py:440-472`; ours `trudi/normalizer.py:20-41`,
`repro/arms/ours.py:181,193`, `trudi/runner.py:526,543`.

**Diff.** `trudi/normalizer.py` (whole diff), `trudi/runner.py` (diff 6), config
keys `training.normalizer_chan_delta` and the runner's `double_normalizer_update`.

**Test.** `tests/test_trudi_normalizer.py` (new): feeding a known two-batch sequence,
the `post` mode reproduces the reference's formula computed by hand (variance strictly
below the `pre` value), and `pre` matches the current implementation.

---

## Part 4: evaluation and play environments

This is the thread the register had nothing on. The headline: **the two DMC arms agree
because they call the same wrapper; the mjlab arms do not agree, because the reference
evaluates on the play config and our runner evaluates on the training config.**

### N1. The mjlab evaluation condition differs between the arms

**Logic.** The reference's mjlab factory builds the eval env with `play=True`
(`ref: src/env_utils/torch_wrappers/mjlab_env.py:125-129`, reached through
`src/torchrl/envs.py:70-78`), so `load_env_cfg(task_id, play=True)` applies the task's
play overrides: for the G1 velocity tasks that means observation corruption off, the
push event removed, curriculum cleared, a 5x5 terrain grid and an effectively infinite
episode (`ref: unitree_rl_mjlab/src/tasks/velocity/config/g1/env_cfgs.py:190-215,538-569`;
`go2/env_cfgs.py:138-158,205-211`). Our runner builds its eval env without `play`
(`ours: trudi/runner.py:613-624`; the parameter exists and is unused there,
`trudi/mjlab.py:110,141`), pins only `curriculum=False`, and keeps training-config
pushes, corruption and episode length. On G1 this measures a different condition, not
just a different wrapper: `episode_length_mean` saturates at the training time-out by
construction, which a play env would not do.

**Why Ant-Flat is unaffected.** Ant-Flat's play variant changes only the env count and
observation corruption (`unitree_rl_mjlab/src/tasks/classic/config/env_cfgs.py:59-64`),
and Ant-Flat already ships `enable_corruption=False` on both observation groups and
defines no push event and no curriculum
(`src/tasks/classic/ant_env_cfg.py:90-97,115-137,174-215`). The wrapper then overrides
the play cfg's 32 envs with the caller's count (`mjlab_env.py:75`). So the Ant-Flat
three-arm comparison measured both arms on the same condition: 1024 envs, 16 s episodes,
no corruption, no pushes. The finding matters for G1, including the planned replays.

**Decision.** deviate-by-flag. `trudi/runner.py` gains `eval_play_env` (constructor
default true, `getattr` fallback false so P9's stub-built runners are untouched) and
passes `play=` to `build_mjlab_env`. With `curriculum=False` also set the two interact
safely: the play cfg's curriculum is already cleared and the pin is idempotent, and
Ant-Flat has no generator so `fix_evaluation_terrain` must stay off there, as it already
is.

**Anchors.** ref `mjlab_env.py:63-129`, `envs.py:64-78`; ours `trudi/runner.py:584-675`,
`trudi/mjlab.py:106-160`.

**Diff.** `trudi/runner.py` (diff 6).

**Test.** `tests/test_trudi_mjlab_contract.py` (new class): a runner built through
`__init__` calls `build_mjlab_env` with `play=True`; a stub-built runner keeps
`play=False`; Ant-Flat with `fix_evaluation_terrain=False` and `play=True` constructs.

### N2. Ant-Flat's play variant, and what a replay needs

Ant-Flat has a play variant: the task registers `play_env_cfg=ant_flat_env_cfg(play=True)`
(`unitree_rl_mjlab/src/tasks/classic/config/__init__.py:23-27`). Its `_apply_play` sets
`num_envs = 32` and disables observation corruption
(`src/tasks/classic/config/env_cfgs.py:59-64`); corruption is already off in the base
(`ant_env_cfg.py:92,95`), so the one live override is the env count. Against the
conventions of the velocity play blocks (infinite episodes, corruption off, push removed,
curriculum cleared, 5x5 grid), an Ant-Flat play block has nothing left to add: no push
event exists to remove, no curriculum dict to clear, no terrain generator to regrid. The
one convention it does not copy is the infinite episode; keeping the 16 s cap is right
for a bounded replay, and it is what bounds the runner's `episode_length_mean`.

For the rendered replay of the final models: build the env with
`load_env_cfg("Ant-Flat", play=True)` (or the new `play=True` path), let the wrapper
override `num_envs` to the replay count, keep the 16 s cap, and render through mjlab's
own recorder (`mjlab_env.py:121-122` refuses to render on this path, so the recorder is
the route). No `trudi/` change is needed for rendering beyond what P9 already
parameterised.

### N11. DMC evaluation properties both arms share

Not divergences, recorded so nobody hunts them: the DMC eval env is stepped once per
policy action with no action repeat and no EpisodeWrapper or auto-reset, with reset keys
fixed at construction so every evaluation of a run sees the same initial states
(`ref: src/env_utils/torch_wrappers/mujoco_playground_env.py:19-56,159-161`). Both arms
inherit all of it through the same function (`ours: repro/arms/ours.py:115-126`). The
eval env count is `num_envs` (1024) on both sides; `num_eval` sets the cadence only
(`ref: src/torchrl/envs.py:36-45`, `reppo_dime_rev_kl.py:1315`).

---

## Part 5: evaluating from a checkpoint

### N3. The reference protocol has six modes; ours has one

**Logic.** The reference's batch evaluator drives `eval_only=True` per method: SDE, ODE
at coefficients 0.0, 0.5 and 1.0, and best-of-K at K = 10 and 20, each a subprocess over
1024 envs with the training seed, all modes from one fair eval key so initial states
coincide (`ref: batch_evaluate_checkpoints.py:558-617`,
`src/jaxrl/reppo_dime_eval.py:1627-1650`; the config defaults are
`config/reppo_dime_evaluation.yaml:10,131`). Best-of-K samples K SDE actions per step and
keeps the one the critic scores highest, so it needs the critic restored too
(`reppo_dime_eval.py:300-340`). Ours evaluates inline, ODE at c = 1.0 only, one episode
per env, means only (`ours: repro/evaluate.py:18-53`). Our checkpoints carry everything a
faithful re-evaluation needs: actor, reference actor, critic, auxiliary predictor, both
normalisers and the full resolved config (`ours: repro/checkpoints.py:33-45`,
`trudi/base/engine.py:327-358`), which is more provenance than the reference stores
(its checkpoints carry no config; the eval script rebuilds models from the hydra YAML,
`reppo_dime_eval.py:1394-1395`).

**The one `trudi/` gap.** Our ODE sampler has no coefficient parameter:
`sample(sampler="ode")` sets the noise to zero and takes the mean
(`ours: trudi/diffusion.py:321-324`). The reference's ODE integrator scales only the
learned score by `ode_coef` and keeps the prior drift at full weight
(`ref: torch_dime_integrators.py:152-198`: `fwd_mean = x + eta * (drift + coef * score)`).
Coefficients 0.0 and 0.5 are structurally unreachable in ours. The diff below adds
`ode_coef` with algebra that is exact at every coefficient and never runs at 1.0, so the
deployed path is unchanged bit for bit.

**What the other modes need (all in `repro/`, none in `trudi/`).**
- SDE mode: call `trainer.actor.sample(normalized, sampler="sde")`; report mean and std.
- Best-of-K: a per-step loop that draws K actions and keeps the critic's argmax; the
  critic is in the checkpoint.
- Same-key fairness: reset a fresh env copy per mode from one seed.
- Reporting: the reference multiplies returns by `1 / env.reward_scaling` and reports
  mean, std and episode count per mode (`reppo_dime_eval.py:191-206,1438`).

**Cost.** Reference defaults: 6 modes x 1024 envs x up to 1000 steps, about 6.1M env
steps per checkpoint, with best-of-K multiplying actor FLOPs by K on 2M of those steps.
Ours today: 1 mode, about 1M env steps. A faithful protocol costs about 6x the episodes,
more in wall clock once best-of-K lands.

**Diff.** `trudi/diffusion.py` gains the `ode_coef` parameter (diff 5 below). The remaining work is a
new `paper-repro/repro/evaluate_modes.py` plus a thin driver; spec'd here, not written,
because it is new code rather than a change to existing code.

**Test.** `tests/test_trudi_diffusion.py` (new): `ode_coef=1.0` is bit-identical to the
current ODE path; `ode_coef=0.0` equals `latent + eta * prior_score` computed by hand;
`ode_coef=0.5` equals the hand-computed half-score step. And
`paper-repro/tests/test_evaluate_modes.py`: each mode against a mock env produces the
documented record keys.

### N4. SDE headline versus ODE harvest: resolved

The reference trainer logs the SDE eval return as its headline `eval/episode_return` and
the ODE eval separately (`ref: reppo_dime_rev_kl.py:1399-1412`), which looked like a
metric mismatch. It is not one for this campaign: the reference arm harvests
`eval/episode_return_ode_100` from wandb and writes it in the same schema ours writes
(`ours: repro/arms/reference.py:21-25,178-215`), so every compared number in the campaign
is the ODE c = 1.0 series on both arms. What remains is a wandb-shape difference: someone
reading the reference's headline key sees SDE. The reference config also carries
`stochastic_eval: true`, which the trainer reads from the env group, not the top level,
so it is inert here (`ref: config/reppo_dime_torch.yaml` top level against
`reppo_dime_rev_kl.py:1316`). Decision: no change; optional SDE eval as part of N3.

---

## Part 6: config-level items (class A) and the config diffs

The register's class A table stands. Current state against it:

| ID | key | reference | ours today | status |
|---|---|---|---|---|
| A1 | vmin/vmax | from the env per task (`reference.py:66-67` passes `plan.task.vmin/vmax`) | DMC: same via `tasks.toml`; Ant-Flat: measured `[-5, 15]` (`tasks.toml:312-318`); G1 shared.yaml: `[-60, 80]` | agreed for the comparison; G1's hand-set support remains a G1-only choice |
| A2 | num_envs | 1024 | 1024 pinned | done |
| A3 | num_eval | 20 | cadence differs (interval-based) | flip at the rerun, config only |
| A4 | render_interval | 0 | disabled on the comparison path | done |
| A5 | polyak | key present, never read, hard copy | `1.0`, arithmetically identical | documented |

Two register notes are now resolved by evidence. The register's P9 section says
`deployment_seed` is still missing; `configs/trudi/shared.yaml:58` has carried
`deployment_seed: 0` since the gate fix. And the baseline question of which reference
config the register's "everything agrees" rows came from: it is
`config/reppo_dime_torch.yaml`, the config the reference arm actually runs
(`reference.py:31`), and that file carries `ent_start: 0.01` (line 89),
`num_mini_batches: 128`, `num_envs: 1024`, `num_steps: 128`, `num_epochs: 4`, and the
critic layer triple of 2s. The register's baseline choice is the one that ran.

**Diff.** `configs/trudi/shared.yaml` (the flag keys, defaults preserving G1) and
`paper-repro/repro/provenance.py` (the DMC profile flips to the reference conventions and
gains the trace strings).

**Test.** `tests/test_trudi_config.py` (existing): the new keys round-trip through the
config builder, and `build_our_config` refuses an unknown `critic_target_mode` value
through the engine's own validation.

---

## Part 7: inert items the register does not have yet

- **N6.** `torch.set_float32_matmul_precision("high")`: set by the DMC arm
  (`repro/arms/ours.py:35`, matching `ref: reppo_dime_rev_kl.py:43`), unset on the runner
  arm. TF32-class reductions make bit-level GPU equivalence impossible where it is on.
  Inert for comparisons; note it whenever a bit-equality harness runs.
- **N7.** Checkpoint resume semantics: the reference saves no RNG state and its loader
  resets `global_step` to 0 (`ref: reppo_dime_rev_kl.py:781-792,858-859`); ours snapshots
  and restores RNG plus counters (`trudi/base/engine.py:355,424-428`). Both campaign arms
  start fresh, so this cannot have mattered. Keep ours.
- **N8.** RNG topology: the reference draws two diffusion chains per collection step
  (acting and next-action, `ref: reppo_dime_rev_kl.py:113,147`), ours one per step plus
  one at update start (`trudi/base/engine.py:174`), and the reference's SDE eval burns
  global-stream draws that ours does not. Seed-for-seed stream alignment is therefore
  impossible; no systematic numeric effect exists. Inert.
- **N9.** `torch.backends.cudnn.deterministic` is assigned only on the reference, from
  `torch_deterministic: false` (`ref: reppo_dime_rev_kl.py:946`,
  `config/platform/torch.yaml:5`), which equals the default ours never touches. Inert
  today; flip both or neither if it ever turns on.
- **N10.** Dead knobs on the reference trainer, beyond the register's class C list:
  `eval_interval` (the trainer computes its own from `num_eval`,
  `reppo_dime_rev_kl.py:1315`), `inner_clip`, `use_simplical_embedding`, `use_critic_skip`,
  `use_actor_skip`, `use_path_gradient`, `use_target_score`, `use_step_size_scheduler`,
  `integrator`, `lmbda_min`, `logvar_action_rep`, `log_pnorm`, `log_gnorm`,
  `action_histogram_*`, and the top-level `stochastic_eval`. Also
  `RewardNormalizer`/`PerTaskRewardNormalizer` exist in `reppo_util.py:480-515` but only
  `fast_td3.py` imports them; the reference DMC trainer imports exactly
  `EmpiricalNormalization` and `hl_gauss` (`reppo_dime_rev_kl.py:17`), so there is no
  reward normalisation to match.
- **Batch order.** Both sides shuffle once per epoch with `torch.randperm` on the device
  and slice sequential minibatches, critic then actor per minibatch
  (`ref: reppo_dime_rev_kl.py:1326-1335` against `ours: trudi/storage.py:150-154`,
  `engine.py:251-284`). The register's class C row on reward-shaping timing and the
  "what agrees" section are confirmed and extended by this.

---

## The diffs

Generated mechanically against the current tree and verified with
`git apply --check`; syntax of every touched Python file is checked. Eight files,
35 hunks. Nothing has been applied. Applied in full, ours matches the reference
everywhere this document says `match` or `deviate-by-flag`, with every direction
switchable and with today's graphs as the code-level defaults.

### Diff 1 of 8: `trudi/networks.py`

Belongs to B1, B2, B3, B5, B6, B8 and N5.

```diff
diff --git a/trudi/networks.py b/trudi/networks.py
index b0bb69e..c449223 100644
--- a/trudi/networks.py
+++ b/trudi/networks.py
@@ -18,6 +18,7 @@ def _mlp(
     norm_positions: set[int] | None = None,
     input_activation: bool = False,
     output_init: float | None = None,
+    activation: type[nn.Module] = nn.SiLU,
 ) -> nn.Sequential:
     modules: list[nn.Module] = []
     current = in_dim
@@ -28,7 +29,7 @@ def _mlp(
         modules.append(nn.Linear(current, width))
         if norm is not None and index in norm_positions:
             modules.append(norm(width))
-        modules.append(nn.SiLU())
+        modules.append(activation())
         current = width
     output = nn.Linear(current, out_dim)
     if output_init is not None:
@@ -53,6 +54,42 @@ def timestep_embedding(step: torch.Tensor, dim: int = 32) -> torch.Tensor:
     return F.pad(embedding, (0, dim - embedding.shape[-1]))
 
 
+def hl_gauss(values: torch.Tensor, v_min: float, v_max: float, atoms: int) -> torch.Tensor:
+    """HL-Gauss target of the histogram-loss family, transcribed from reppo_util.py:762-783."""
+    x = torch.clip(values, v_min, v_max)
+    bin_width = (v_max - v_min) / (atoms - 1)
+    sigma = bin_width * 0.75
+    support = torch.linspace(
+        v_min - bin_width / 2, v_max + bin_width / 2, atoms + 1, device=values.device
+    )
+    cdf = torch.erf((support.unsqueeze(0) - x) / (math.sqrt(2.0) * sigma + 1e-6))
+    z = cdf[..., -1] - cdf[..., 0]
+    probs = cdf[..., 1:] - cdf[..., :-1]
+    return (probs / (z.unsqueeze(-1) + 1e-6)).reshape(*values.shape[:-1], atoms)
+
+
+class FourierTimeCoder(nn.Module):
+    """Learnable-phase Fourier time embedding plus projection, torch_control_net.py:36-48."""
+
+    def __init__(self, num_time_hid: int = 32, num_time_out: int = 16) -> None:
+        super().__init__()
+        self.timestep_phase = nn.Parameter(torch.zeros(1, num_time_hid))
+        self.register_buffer(
+            "timestep_coeff", torch.linspace(0.1, 100, num_time_hid).unsqueeze(0)
+        )
+        self.mlp = nn.Sequential(
+            nn.Linear(num_time_hid * 2, num_time_hid),
+            nn.GELU(),
+            nn.Linear(num_time_hid, num_time_out),
+        )
+
+    def forward(self, step: torch.Tensor) -> torch.Tensor:
+        step = step.reshape(-1, 1).to(self.timestep_coeff.dtype)
+        angled = self.timestep_coeff * step + self.timestep_phase
+        features = torch.cat((angled.sin(), angled.cos()), dim=-1)
+        return self.mlp(features)
+
+
 class TimeConditionedScore(nn.Module):
     def __init__(
         self,
@@ -62,9 +99,20 @@ class TimeConditionedScore(nn.Module):
         layers: int = 3,
         *,
         source_aligned: bool = True,
+        activation: type[nn.Module] = nn.SiLU,
+        time_embedding: str = "sinusoidal",
+        output_clip: float | None = None,
     ) -> None:
         super().__init__()
-        self.time_dim = 32
+        self.output_clip = output_clip
+        if time_embedding == "fourier_mlp":
+            self.time_coder: FourierTimeCoder | None = FourierTimeCoder()
+            self.time_dim = 16
+        elif time_embedding == "sinusoidal":
+            self.time_coder = None
+            self.time_dim = 32
+        else:
+            raise ValueError(f"unknown time_embedding {time_embedding!r}")
         # The archive's three-layer control trunk has exactly one LayerNorm: after
         # its second hidden linear. The legacy path deliberately keeps the old
         # unnormalised graph for evaluation-only checkpoint loading.
@@ -76,6 +124,7 @@ class TimeConditionedScore(nn.Module):
             norm=nn.LayerNorm if source_aligned else None,
             norm_positions={1} if source_aligned else set(),
             output_init=1e-8 if source_aligned else None,
+            activation=activation,
         )
 
     def forward(self, latent: torch.Tensor, observation: torch.Tensor, step: torch.Tensor | int) -> torch.Tensor:
@@ -83,8 +132,15 @@ class TimeConditionedScore(nn.Module):
             step = torch.full((latent.shape[0],), float(step), device=latent.device)
         elif step.ndim == 0:
             step = step.expand(latent.shape[0])
-        time = timestep_embedding(step.to(latent.device), self.time_dim)
-        return self.net(torch.cat((latent, observation, time), dim=-1))
+        step = step.to(latent.device)
+        if self.time_coder is not None:
+            time = self.time_coder(step)
+        else:
+            time = timestep_embedding(step, self.time_dim)
+        out = self.net(torch.cat((latent, observation, time), dim=-1))
+        if self.output_clip is not None:
+            out = torch.clamp(out, -self.output_clip, self.output_clip)
+        return out
 
 
 class DistributionalCritic(nn.Module):
@@ -100,12 +156,22 @@ class DistributionalCritic(nn.Module):
         feature_dim: int = 256,
         *,
         legacy: bool = False,
+        target_mode: str = "pdf_centres",
+        zero_dist_prior: bool = False,
     ) -> None:
         super().__init__()
         self.observation_dim = observation_dim
         self.action_dim = action_dim
         self.atoms = atoms
         self.v_min, self.v_max = map(float, support)
+        if target_mode not in {"pdf_centres", "hl_gauss"}:
+            raise ValueError(f"unknown target_mode {target_mode!r}")
+        self.target_mode = target_mode
+        self.zero_dist_prior = zero_dist_prior
+        if zero_dist_prior:
+            self.zero_dist = nn.Parameter(
+                hl_gauss(torch.zeros(1, 1), self.v_min, self.v_max, atoms)
+            )
         if legacy:
             self.encoder = _mlp(observation_dim + action_dim, feature_dim, width, 2)
             self.value_head = nn.Linear(feature_dim, atoms)
@@ -126,7 +192,10 @@ class DistributionalCritic(nn.Module):
         return self.encoder(torch.cat((observation, action), dim=-1))
 
     def logits(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
-        return self.value_head(self.features(observation, action))
+        logits = self.value_head(self.features(observation, action))
+        if self.zero_dist_prior:
+            logits = logits + 40.9 * self.zero_dist
+        return logits
 
     def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
         probabilities = self.logits(observation, action).softmax(dim=-1)
@@ -134,26 +203,48 @@ class DistributionalCritic(nn.Module):
 
     def target_distribution(self, target: torch.Tensor, sigma: float | None = None) -> torch.Tensor:
         target = target.reshape(-1, 1)
+        if self.target_mode == "hl_gauss":
+            return hl_gauss(target, self.v_min, self.v_max, self.atoms)
         spacing = (self.v_max - self.v_min) / (self.atoms - 1)
         sigma = spacing if sigma is None else sigma
         weights = torch.exp(-0.5 * ((self.support.reshape(1, -1) - target) / sigma).square())
         return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
 
-    def loss(self, observation: torch.Tensor, action: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
+    def loss(
+        self,
+        observation: torch.Tensor,
+        action: torch.Tensor,
+        target: torch.Tensor,
+        mask: torch.Tensor | None = None,
+    ) -> torch.Tensor:
         labels = self.target_distribution(target)
-        return -(labels * self.logits(observation, action).log_softmax(dim=-1)).sum(dim=-1).mean()
+        per_row = -(labels * self.logits(observation, action).log_softmax(dim=-1)).sum(dim=-1)
+        if mask is None:
+            return per_row.mean()
+        return (mask * per_row).mean()
 
     def auxiliary_loss(
         self,
         observation: torch.Tensor,
         action: torch.Tensor,
-        next_observation: torch.Tensor,
-        next_action: torch.Tensor,
+        next_observation: torch.Tensor | None,
+        next_action: torch.Tensor | None,
+        *,
+        mask: torch.Tensor | None = None,
+        target_features: torch.Tensor | None = None,
     ) -> torch.Tensor:
         prediction = self.auxiliary_predictor(self.features(observation, action))
         with torch.no_grad():
-            target = self.features(next_observation, next_action)
-        return F.mse_loss(prediction, target)
+            if target_features is None:
+                if next_observation is None or next_action is None:
+                    raise ValueError(
+                        "auxiliary target needs target_features or (next_observation, next_action)"
+                    )
+                target_features = self.features(next_observation, next_action)
+        per_row = F.mse_loss(prediction, target_features, reduction="none").mean(dim=-1)
+        if mask is None:
+            return per_row.mean()
+        return (mask * per_row).mean()
 
     def boundary_fraction(self, targets: torch.Tensor) -> float:
         hits = (targets <= self.v_min) | (targets >= self.v_max)
```

### Diff 2 of 8: `trudi/normalizer.py`

Belongs to B9. The code default is `pre`, ours-correct; the rerun profile sets `post`.

```diff
diff --git a/trudi/normalizer.py b/trudi/normalizer.py
index 7c75c8a..c608216 100644
--- a/trudi/normalizer.py
+++ b/trudi/normalizer.py
@@ -9,9 +9,15 @@ from torch import nn
 class EmpiricalNormalizer(nn.Module):
     """Streaming normalizer using the corrected ``sqrt(var + eps)`` convention."""
 
-    def __init__(self, size: int, eps: float = 1e-2) -> None:
+    def __init__(self, size: int, eps: float = 1e-2, *, chan_delta: str = "pre") -> None:
         super().__init__()
         self.eps = float(eps)
+        if chan_delta not in {"pre", "post"}:
+            raise ValueError(f"chan_delta must be 'pre' or 'post', got {chan_delta!r}")
+        # "pre" is the correct Chan offset (computed before the mean update). "post"
+        # reproduces the reference, which recomputes the offset after the mean update
+        # (reppo_util.py:454-461) and so underestimates the combined variance.
+        self.chan_delta = chan_delta
         self.register_buffer("mean", torch.zeros(size))
         self.register_buffer("var", torch.ones(size))
         self.register_buffer("count", torch.zeros((), dtype=torch.float64))
@@ -35,6 +41,10 @@ class EmpiricalNormalizer(nn.Module):
         new_mean = self.mean + delta * (batch_count / total)
         m_a = self.var * self.count
         m_b = batch_var * batch_count
+        if self.chan_delta == "post":
+            # reppo_util.py:461 reads self._mean AFTER it was updated at :455. The
+            # offset against the new mean shrinks the cross term, which is the bug.
+            delta = batch_mean - new_mean
         m2 = m_a + m_b + delta.square() * self.count * batch_count / total
         self.mean.copy_(new_mean)
         self.var.copy_(m2 / total)
```

### Diff 3 of 8: `trudi/storage.py`

Belongs to B8. The `next_features` column defaults to absent, so old checkpoints load unchanged.

```diff
diff --git a/trudi/storage.py b/trudi/storage.py
index b86bc9d..4d655a8 100644
--- a/trudi/storage.py
+++ b/trudi/storage.py
@@ -20,6 +20,7 @@ class RolloutBatch:
     returns: torch.Tensor
     advantages: torch.Tensor
     episode_lengths: torch.Tensor
+    next_features: torch.Tensor | None = None
 
 
 class RolloutStorage:
@@ -32,7 +33,7 @@ class RolloutStorage:
 
     batch_class: type = RolloutBatch
     # returns/advantages are computed by compute_returns, never supplied to add().
-    DERIVED_FIELDS = ("returns", "advantages")
+    DERIVED_FIELDS = ("returns", "advantages", "next_features")
 
     def __init__(
         self,
@@ -42,11 +43,19 @@ class RolloutStorage:
         critic_dim: int,
         action_dim: int,
         device: torch.device | str,
+        feature_dim: int | None = None,
     ) -> None:
         self.rollout_steps = rollout_steps
         self.num_envs = num_envs
         self.device = torch.device(device)
         self.cursor = 0
+        # Frozen auxiliary target features (spec B8). None keeps the pre-spec storage
+        # schema, so old checkpoints load and batches simply omit the column.
+        self.next_features: torch.Tensor | None = None
+        if feature_dim is not None:
+            self.next_features = torch.empty(
+                rollout_steps, num_envs, feature_dim, device=device
+            )
         self.actor_observations = torch.empty(rollout_steps, num_envs, actor_dim, device=device)
         self.critic_observations = torch.empty(rollout_steps, num_envs, critic_dim, device=device)
         self.next_actor_observations = torch.empty_like(self.actor_observations)
@@ -145,6 +154,7 @@ class RolloutStorage:
         flattened = {
             field.name: getattr(self, field.name).flatten(0, 1)
             for field in fields(self.batch_class)
+            if getattr(self, field.name) is not None
         }
         size = total // minibatches
         for _ in range(epochs):
@@ -159,13 +169,17 @@ class RolloutStorage:
     def state_dict(self) -> dict:
         state = {"cursor": self.cursor}
         for field in fields(self.batch_class):
-            state[field.name] = getattr(self, field.name).clone()
+            value = getattr(self, field.name)
+            if value is not None:
+                state[field.name] = value.clone()
         return state
 
     def load_state_dict(self, state: dict) -> None:
         self.cursor = int(state["cursor"])
         for field in fields(self.batch_class):
-            getattr(self, field.name).copy_(state[field.name])
+            value = getattr(self, field.name)
+            if value is not None and field.name in state:
+                value.copy_(state[field.name])
 
 
 @dataclass
```

### Diff 4 of 8: `trudi/base/engine.py`

Belongs to B2, B8, B9 and the score-net flag threading. The deleted per-minibatch `self.actor.sample(...)` is B8's extra actor chain; nothing else reads the name it defined.

```diff
diff --git a/trudi/base/engine.py b/trudi/base/engine.py
index 633e377..c424475 100644
--- a/trudi/base/engine.py
+++ b/trudi/base/engine.py
@@ -69,6 +69,10 @@ class BaseTrainer:
             # no `float()` here, because the value may now be a per-joint mapping;
             # `resolve_action_bounds` inside the actor validates either shape.
             action_bounds=diffusion.get("action_bounds", DEFAULT_ACTION_BOUNDS),
+            # Reference-convention switches (spec B4 config, B5, B6, N5).
+            score_activation=str(network.get("score_activation", "silu")),
+            time_embedding=str(network.get("time_embedding", "sinusoidal")),
+            score_output_clip=network.get("score_output_clip", None),
         ).to(self.device)
         # Materialise the resolved bounds back into the config the checkpoint carries.
         # A `rule` selector is an instruction, not a description: leaving it in
@@ -87,9 +91,16 @@ class BaseTrainer:
             network["critic_atoms"],
             tuple(network["critic_support"]),
             network["auxiliary_feature_dim"],
+            target_mode=str(network.get("critic_target_mode", "pdf_centres")),
+            zero_dist_prior=bool(network.get("critic_zero_dist", False)),
+        ).to(self.device)
+        chan_delta = str(training.get("normalizer_chan_delta", "pre"))
+        self.actor_normalizer = EmpiricalNormalizer(
+            contract["actor_observation_dim"], chan_delta=chan_delta
+        ).to(self.device)
+        self.critic_normalizer = EmpiricalNormalizer(
+            contract["critic_observation_dim"], chan_delta=chan_delta
         ).to(self.device)
-        self.actor_normalizer = EmpiricalNormalizer(contract["actor_observation_dim"]).to(self.device)
-        self.critic_normalizer = EmpiricalNormalizer(contract["critic_observation_dim"]).to(self.device)
         self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=training["learning_rate"])
         self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=training["learning_rate"])
         self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
@@ -100,6 +111,7 @@ class BaseTrainer:
             contract["critic_observation_dim"],
             contract["action_dim"],
             self.device,
+            feature_dim=network["auxiliary_feature_dim"],
         )
         self.num_envs = num_envs
         self.global_transitions = 0
@@ -175,6 +187,15 @@ class BaseTrainer:
         next_q = self.critic(next_critic, next_action).reshape(
             self.storage.rollout_steps, self.storage.num_envs
         )
+        # B8: the auxiliary target is this same draw's features, frozen for the whole
+        # update (reppo_dime_rev_kl.py:147-156,165 captures it at collection; nothing
+        # updates between there and here, so the distribution is identical).
+        if self.storage.next_features is not None:
+            self.storage.next_features.copy_(
+                self.critic.features(next_critic, next_action).reshape(
+                    self.storage.rollout_steps, self.storage.num_envs, -1
+                )
+            )
         shaped_rewards = self.storage.rewards - training["gamma"] * self.actor.temperature().detach() * next_log_pi.reshape(
             self.storage.rollout_steps, self.storage.num_envs
         )
@@ -245,15 +266,29 @@ class BaseTrainer:
         actor_state = copy.deepcopy(self.actor_normalizer.state_dict())
         critic_state = copy.deepcopy(self.critic_normalizer.state_dict())
         with self.actor_normalizer.frozen(), self.critic_normalizer.frozen():
+            truncation_mask: torch.Tensor | None = None
+            if bool(training.get("critic_truncation_mask", False)):
+                # B2 (reppo_dime_rev_kl.py:192,251-268): the reference drops every
+                # truncated row from both losses and forces truncated[-1] = 1.0, so
+                # the final rollout row is always dropped. Ours never mutates the
+                # stored column; compute_soft_returns already clones its own boundary.
+                mask_2d = (~self.storage.truncated).clone()
+                mask_2d[-1] = False
+                truncation_mask = mask_2d.flatten(0, 1).float()
             for batch in self.storage.batches(training["minibatches"], training["epochs"]):
-                with torch.no_grad():
-                    next_action = self.actor.sample(batch.next_actor_observations, sampler="sde")
-                critic_loss = self.critic.loss(batch.critic_observations, batch.actions, batch.returns)
+                critic_loss = self.critic.loss(
+                    batch.critic_observations,
+                    batch.actions,
+                    batch.returns,
+                    mask=truncation_mask,
+                )
                 auxiliary_loss = self.critic.auxiliary_loss(
                     batch.critic_observations,
                     batch.actions,
-                    batch.next_critic_observations,
-                    next_action,
+                    None,
+                    None,
+                    mask=truncation_mask,
+                    target_features=batch.next_features,
                 )
                 combined_critic = critic_loss + float(
                     self.config.get("aux_loss_mult", training.get("aux_loss_mult", 1.0))
```

### Diff 5 of 8: `trudi/diffusion.py`

The first two hunks thread B5, B6 and N5; the last two are N3's `ode_coef` (exact algebra, never evaluated at the deployed 1.0).

```diff
diff --git a/trudi/diffusion.py b/trudi/diffusion.py
index b7ff946..cdeba79 100644
--- a/trudi/diffusion.py
+++ b/trudi/diffusion.py
@@ -117,6 +117,10 @@ class DiffusionActor(nn.Module):
         # positionally through `legacy_duals`, so a mid-signature insert breaks them.
         # W-0g widened the type in place: a float still means b=0, c=s*1.
         action_bounds: float | Mapping[str, object] | ActionBounds = DEFAULT_ACTION_BOUNDS,
+        # Appended at the VERY END (P10 spec), for the same reason as the W-0f note.
+        score_activation: str = "silu",
+        time_embedding: str = "sinusoidal",
+        score_output_clip: float | None = None,
     ) -> None:
         super().__init__()
         self.observation_dim = observation_dim
@@ -134,8 +138,16 @@ class DiffusionActor(nn.Module):
         self.steps = steps
         self.initial_std = float(initial_std)
         self.legacy = legacy
+        activation = {"silu": nn.SiLU, "gelu": nn.GELU}[score_activation]
         self.forward_score = TimeConditionedScore(
-            observation_dim, action_dim, width, layers, source_aligned=not legacy
+            observation_dim,
+            action_dim,
+            width,
+            layers,
+            source_aligned=not legacy,
+            activation=activation,
+            time_embedding=time_embedding,
+            output_clip=score_output_clip,
         )
         if legacy:
             self.backward_score = TimeConditionedScore(
@@ -293,6 +305,7 @@ class DiffusionActor(nn.Module):
         sampler: str = "sde",
         generator: torch.Generator | None = None,
         return_trace: bool = False,
+        ode_coef: float = 1.0,
     ) -> torch.Tensor | tuple[torch.Tensor, DiffusionTrace]:
         if sampler not in {"sde", "ode"}:
             raise ValueError("sampler must be 'sde' or 'ode'")
@@ -321,6 +334,14 @@ class DiffusionActor(nn.Module):
             else:
                 noise = torch.zeros_like(latent)
                 next_latent = mean
+                if ode_coef != 1.0:
+                    # torch_dime_integrators.py:193 scales only the learned score by
+                    # ode_coef; the prior drift keeps full weight. Exact at every
+                    # coefficient, and never evaluated at the deployed coef = 1.0.
+                    eta, _ = self._coefficients(step)
+                    next_latent = mean - (1.0 - ode_coef) * eta * self.forward_score(
+                        latent, observation, step
+                    )
                 log_probs.append(torch.zeros(latent.shape[0], device=latent.device))
             noises.append(noise)
             latent = next_latent
```

### Diff 6 of 8: `trudi/runner.py`

Belongs to N1 (`play`) and B9's runner-side double count (opt-in, default off).

```diff
diff --git a/trudi/runner.py b/trudi/runner.py
index 30ee6df..35b1c49 100644
--- a/trudi/runner.py
+++ b/trudi/runner.py
@@ -370,6 +370,8 @@ class CTrudiMjlabRunner:
         expected_step_dt: float | None = None,
         twist_metrics: bool = True,
         fix_evaluation_terrain: bool = True,
+        eval_play_env: bool = True,
+        double_normalizer_update: bool = False,
     ) -> None:
         """The three P9 parameters all default to the G1 behaviour.
 
@@ -396,6 +398,8 @@ class CTrudiMjlabRunner:
         self._expected_step_dt = expected_step_dt
         self._twist_metrics = twist_metrics
         self._fix_evaluation_terrain = fix_evaluation_terrain
+        self._eval_play_env = eval_play_env
+        self._double_normalizer_update = double_normalizer_update
         self._curriculum_audit_requested = curriculum_audit
         self.curriculum_audit = None
         self._audit_target = None
@@ -541,6 +545,15 @@ class CTrudiMjlabRunner:
             )
             self.actor_raw, self.critic_raw = next_actor_raw, next_critic_raw
             self.actor_obs, self.critic_obs = next_actor_obs, next_critic_obs
+            if self._double_normalizer_update:
+                # The reference updates its statistics on the acting observation and
+                # again on the next observation (reppo_dime_rev_kl.py:110,145), so
+                # every raw observation counts twice. The runner counts once; this
+                # opt-in reproduces the reference's count.
+                self.actor_obs, self.critic_obs = self.trainer.normalize_collection(
+                    self.actor_raw, self.critic_raw
+                )
+
         metrics = self.trainer.update()
         if self.curriculum_audit is not None:
             metrics.update(self.curriculum_audit.consume_metrics())
@@ -607,6 +620,9 @@ class CTrudiMjlabRunner:
         # exactly as it did before these three parameters existed.
         twist_metrics = getattr(self, "_twist_metrics", True)
         fix_terrain = getattr(self, "_fix_evaluation_terrain", True)
+        # Stub-built runners keep the pre-P10 environment (play off). Runners built
+        # through __init__ default to the reference's play config (spec N1).
+        play_env = bool(getattr(self, "_eval_play_env", False))
         contract = getattr(self, "_expected_contract", None) or G1_CONTRACT
         step_dt = getattr(self, "_expected_step_dt", None) or G1_STEP_DT
 
@@ -615,6 +631,7 @@ class CTrudiMjlabRunner:
             num_envs,
             str(self.env.device),
             seed,
+            play=play_env,
             # False pins the difficulty spread; None leaves the task's own config
             # alone, which is the only option for a task with no terrain generator.
             curriculum=False if fix_terrain else None,
```

### Diff 7 of 8: `configs/trudi/shared.yaml`

G1 defaults preserve today's graphs; the DMC profile flips them.

```diff
diff --git a/configs/trudi/shared.yaml b/configs/trudi/shared.yaml
index ac76645..c47752d 100644
--- a/configs/trudi/shared.yaml
+++ b/configs/trudi/shared.yaml
@@ -18,6 +18,8 @@ training:
   gamma: 0.99
   gae_lambda: 0.95
   polyak: 1.0
+  critic_truncation_mask: false   # B2: reference masks truncated rows from both losses
+  normalizer_chan_delta: pre      # B9: "post" reproduces the reference's variance underestimate
   checkpoint_interval_transitions: 5000000
   evaluation_interval_transitions: 5000000
   # Clips per evaluation, not evaluations. The evaluation cadence above is
@@ -43,6 +45,14 @@ network:
   critic_atoms: 151
   critic_support: [-60.0, 80.0]
   auxiliary_feature_dim: 256
+  # Reference-convention switches (paper-repro/docs/reimplementation-spec.md). Each
+  # default preserves the graph that produced the G1 results; a reference-parity rerun
+  # flips them (the DMC profile in repro/provenance.py does).
+  score_activation: silu            # N5: reference uses gelu
+  time_embedding: sinusoidal        # B5: reference uses fourier_mlp
+  score_output_clip: null           # B6: reference clamps at 1.0e4
+  critic_target_mode: pdf_centres   # B1: reference uses hl_gauss
+  critic_zero_dist: false           # B3: reference adds 40.9 * zero_dist
 diffusion:
   steps: 8
   initial_std: 2.5
```

### Diff 8 of 8: `paper-repro/repro/provenance.py`

The DMC profile flips to the reference conventions and carries the corrected trace strings.

```diff
diff --git a/paper-repro/repro/provenance.py b/paper-repro/repro/provenance.py
index d749174..cf1d5b5 100644
--- a/paper-repro/repro/provenance.py
+++ b/paper-repro/repro/provenance.py
@@ -49,7 +49,7 @@ def _traced(plan: Plan, observation_dim: int, action_dim: int) -> dict[str, Trac
         "contract.action_dim": Traced(action_dim, "env"),
         # network
         "network.actor_width": Traced(512, "diffusion.score_model.num_hid"),
-        "network.actor_layers": Traced(3, "diffusion.score_model.num_layers (REGISTER B4: same number, 2 hidden there vs 3 here)"),
+        "network.actor_layers": Traced(2, "diffusion.score_model.num_layers (REGISTER B4: num_layers 3 there counts the output layer, ours counts hidden layers, so 2 here is also 2 hidden + output)"),
         "network.critic_width": Traced(512, "critic_hidden_dim"),
         "network.critic_atoms": Traced(151, "num_bins"),
         "network.critic_support": Traced(
@@ -59,7 +59,12 @@ def _traced(plan: Plan, observation_dim: int, action_dim: int) -> dict[str, Trac
             else "REGISTER: the reference has no Ant config, so this is MEASURED from a pilot, "
                  "not taken from upstream. See docs/divergence-register.md.",
         ),
-        "network.auxiliary_feature_dim": Traced(256, "REGISTER B8: reference ties this to critic_hidden_dim=512"),
+        "network.auxiliary_feature_dim": Traced(512, "critic_hidden_dim (REGISTER B8: the reference's critic features and predictor share the critic width)"),
+        "network.score_activation": Traced("gelu", "ControlNetwork activations (torch_control_net.py:59) (REGISTER N5)"),
+        "network.time_embedding": Traced("fourier_mlp", "ControlNetwork time coder (torch_control_net.py:36-48) (REGISTER B5)"),
+        "network.score_output_clip": Traced(1e4, "diffusion.score_model.outer_clip (REGISTER B6)"),
+        "network.critic_target_mode": Traced("hl_gauss", "hl_gauss: true, reppo_util.hl_gauss (REGISTER B1)"),
+        "network.critic_zero_dist": Traced(True, "Critic.forward adds 40.9 * zero_dist (torch_models.py:235) (REGISTER B3)"),
         # diffusion
         "diffusion.steps": Traced(8, "diffusion.diff_steps"),
         "diffusion.initial_std": Traced(2.5, "diffusion.init_std"),
@@ -79,6 +84,8 @@ def _traced(plan: Plan, observation_dim: int, action_dim: int) -> dict[str, Trac
         "training.gae_lambda": Traced(0.95, "lmbda (the TD trace, not GAE)"),
         "training.max_grad_norm": Traced(0.5, "max_grad_norm"),
         "training.polyak": Traced(1.0, "REGISTER: reference has the key but never reads it; a hard copy. 1.0 is arithmetically that."),
+        "training.critic_truncation_mask": Traced(True, "reppo_dime_rev_kl.py:251-268 masks truncated rows from both losses (REGISTER B2)"),
+        "training.normalizer_chan_delta": Traced("post", "reppo_util.py:461 recomputes the Chan offset after the mean update (REGISTER B9)"),
         "aux_loss_mult": Traced(1.0, "aux_loss_mult"),
         # run identity
         "seed": Traced(plan.seed, "plan"),
```

## Could not verify

- Whether any of the seven DMC playground tasks has an intrinsic terminal condition. The
  DMC eval loop breaks when every env reports `state.done`, and with no EpisodeWrapper
  that `done` is the raw env state's; if any task can terminate on its own, the eval
  length cap differs from 1000 steps for that task on both arms equally.
- Env-internal observation noise on the eval path. I confirmed there is no wrapper-level
  noise on either arm's eval env; whether `registry.get_default_config` tasks add noise
  from their own configs was not traced into the playground package.
- mjlab's registry internals for `load_env_cfg(task_id, play=True)` on the built-in G1
  tasks: the play-override claims are anchored in our fork's cfg functions and the
  wrapper, not in mjlab's own resolution code.
- What `ManagerBasedRlEnv` does with `cfg.seed` internally, and whether two env
  instances built with the same seed can interfere. Both arms set it identically, so any
  such effect is shared.
- `RandomizeInitialWrapper.step` returning `done` in the truncation slot: confirmed only
  through the shared wrapper's own docstring (`mjlab_env.py:14-20`) and the comment in
  `ours.py:184-186`, not by reading that wrapper's code.
- The exact per-minibatch draw count inside the reference's `sde_integrator_with_kl`
  during the actor update: N8's topology claim is anchored at the entry points, not
  counted through the integrator.
- `LogWrapper(env, cfg.hyperparameters.num_eval)` in the reference's JAX eval script:
  how the second argument controls the eval env count there, and hence the true
  per-mode env count of the reference's checkpoint evaluator (N3's cost numbers assume
  the driver's 1024).
- Whether our mjx eval wrapper applies a `reward_scaling` that would make the
  reference's `1 / reward_scaling` reporting step a measurement difference rather than a
  reporting one.
- Whether `torch.compile` on the reference's postprocess could reorder the in-place
  `truncated[-1] = 1.0`: it is wrapped in `@torch.compiler.disable()`, so probably not,
  but the compiled path was not executed.
- The best-of-K scoring loop was read in the reference's JAX eval script only; its
  numeric agreement with a torch port is untested until that port exists.
