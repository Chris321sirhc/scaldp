# Divergence register

Every place our `trudi/` differs from the reference. The register was produced by a
line-by-line read of both implementations on 2026-08-27. The reimplementation switches below
were added on 2026-08-29; each default is shown explicitly.

The useful split is not "big or small" but **can our arm match it without editing `trudi/`**.

- **Class A, config-level.** Our arm sets the reference value in its own config dict. No code
  change, no divergence at run time. These stop being findings the moment P4c lands.
- **Class B, structural.** Baked into `trudi/` code. Our arm cannot match them without editing
  the thing under test, which decision 2 forbids. **These are the actual findings.**
- **Class C, inert.** Different, but provably cannot affect the compared number.

---

## Class B, structural (before the reimplementation). Ranked by expected effect

These are what the exercise was for.

## Implementation status, 2026-08-29

The following entries are implemented. A switchable entry has both directions in code; the
listed default is the current configuration, not a claim that every run used the reference
behaviour.

| item | implementation | independent control and default |
|---|---|---|
| B1 | HL-Gauss CDF targets with clipping, alongside the existing pdf-centre targets | `network.critic_target_mode: hl_gauss` |
| B2 | truncation/final-row loss mask | `training.critic_truncation_mask: true` |
| B3 | learnable `40.9 * zero_dist` critic-logit prior | `network.critic_zero_dist: true` |
| B8 | frozen next features, same next-action draw, width 512, and loss-mask plumbing | `network.auxiliary_feature_dim: 512` |
| B9 | correct/pre-update Chan delta, plus an independent runner double-update path | `training.normalizer_chan_delta: pre`; `double_normalizer_update: false` |
| N1 | mjlab evaluation can select the play configuration | `eval_play_env: true` |
| B4 | score-net depth now uses `actor_layers: 2` for the reference's two hidden layers | `network.actor_layers: 2` |
| B5 | Fourier time coder and the legacy sinusoidal coder are selectable | `network.time_embedding: fourier_mlp` |
| B6 | score output clamp and unclamped path are selectable | `network.score_output_clip: 10000.0` |
| N5 | score-net GELU and SiLU are selectable; this is actor-side only | `network.score_activation: gelu` |

The score architecture is recorded in every new checkpoint. Loading a non-legacy checkpoint
with a different `actor_layers`, `score_activation`, `time_embedding`, or `score_output_clip`
raises a loud `ValueError` naming the checkpoint and loading architectures, before state
loading. This guard covers the actor score network only; it does not turn the critic switches
into an implicit checkpoint-compatibility promise.

### B1. The critic's target distribution is built differently — implemented

| | reference | ours |
|---|---|---|
| construction | integrates the Gaussian **CDF over bin edges**, `num_atoms+1` edges from `vmin-bw/2` to `vmax+bw/2` | evaluates an un-normalised Gaussian **pdf at atom centres** |
| sigma | `0.75 x bin_width` | `1.0 x bin_width` |
| out-of-range targets | **clipped** into `[vmin, vmax]` | **not clipped** |

`reppo_util.py:762-783` against `trudi/networks.py:135-140` (verified by hand). This is real
HL-Gauss versus a softmax over pdf samples. It touches every critic update, and the missing
clip means a target outside the support silently loses mass off the end.

**Implemented.** `DistributionalCritic.target_mode` selects `hl_gauss` or the existing
`pdf_centres` path; `network.critic_target_mode` defaults to `hl_gauss`.

### B2. The critic loss has no truncation mask — implemented

The reference masks truncated transitions out of the critic loss, and additionally forces
`truncated[-1] = 1.0` so the whole final rollout row is dropped
(`reppo_dime_rev_kl.py:191, 251-256, 264-268`). Ours is a plain `.mean()` over everything
(`trudi/networks.py:142-144`, verified by hand).

Both bootstrap from the **post-reset** observation on a truncated step. The reference
compensates by masking; we do not. DMC episodes never terminate but always truncate at 1000
steps, so on these tasks this is not an edge case, it is every episode boundary.

**Implemented.** `training.critic_truncation_mask` independently enables the reference mask;
its default is `true`.

### B3. No `zero_dist` logit prior — implemented

The reference adds `40.9 x zero_dist` to the critic logits, where `zero_dist` is a learnable
parameter initialised to `hl_gauss(0)` (`torch_models.py:221-234`, verified by hand). A strong
learnable pull toward zero value. We have no counterpart.

**Implemented.** `network.critic_zero_dist` independently enables the learnable prior; its
default is `true`.

### B4. The score network is a different depth — implemented

`num_layers: 3` means **2 hidden layers plus output** in the reference's `ControlNetwork`
(`torch_control_net.py:51-77`). Our `_mlp(layers=3)` builds **3 hidden plus output**
(`trudi/networks.py:27-38`). Same config number, different network.

**Implemented.** The comparison config now sets `network.actor_layers: 2`, which gives the
reference's two hidden layers plus output under our layer-counting convention.

### B5. The time embedding is a different scheme — implemented

Reference: learnable `timestep_phase`, a `linspace(0.1, 100)` coefficient buffer,
`num_time_hid=32` projected by a 2-layer MLP down to `num_time_out=16`, then concatenated.
Ours: a fixed 32-dim sinusoidal embedding concatenated raw, no projection
(`trudi/networks.py:56-86`). Appendix C of the paper describes the reference's scheme.

**Implemented.** `network.time_embedding` independently selects `fourier_mlp` or the legacy
`sinusoidal` path; the comparison default is `fourier_mlp`.

### B6. No `outer_clip` on the score output — implemented

The reference clamps the score to `1e4` (`torch_control_net.py:99`). We do not clamp. Only
bites on a blow-up, but it is a divergence in the guard rails.

**Implemented.** `network.score_output_clip` independently selects the `1e4` clamp or the
unclamped path; the comparison default is `10000.0`.

### B7. Critic encoder, head and predictor depths -- **withdrawn 2026-08-29, not a divergence**

The two trees count layers differently and nothing else. Reference `FCNN(layers=2)` builds one
hidden layer and the output layer (`src/networks/torch_models.py:61-90`). Our `_mlp(layers=1)`
builds one hidden layer and the output layer (`trudi/networks.py:18-31`). The reference counts
the output layer inside its `layers` argument and we do not, so its 2 and our 1 are the same
network. The critic depths already agree. The one real width difference is the auxiliary
feature dim, which is B8's row.

The 2026-08-27 read compared the two config numbers rather than the two constructors. Found by
the re-implementation sweep on 2026-08-29 and verified by hand; see `reimplementation-spec.md`.
**The 50M extension brief cites this entry as ruled out by the FingerSpin seed spread. That
reading stands on B1 alone, because there was never a B7 to rule out.**

### B8. The auxiliary loss target is fresher in ours — implemented

| | reference | ours |
|---|---|---|
| target | captured at collection, **frozen** across all 4 epochs x 128 minibatches | **recomputed every minibatch** from current critic parameters |
| next action for the target | the same one used for `next_value` | an **independent** draw |
| feature dim | 512, tied to `critic_hidden_dim` | 256 (`auxiliary_feature_dim`) |
| predictor depth | 2 | hard-coded 1 |
| truncation mask | yes | no |

Ours also costs an extra actor chain and two critic feature passes per minibatch.

**Implemented.** The update-start next-action draw now also stores frozen critic features in
rollout storage; minibatches reuse them, with width 512 and the B2 mask. This is
distributionally equivalent to collection-time capture because no parameter update occurs in
between, without claiming that the tensors are literally captured during collection.

### B9. The observation normalisers disagree — implemented; **corrected 2026-08-29**

Two separate behaviours. The original entry ran them together and got the second arm's
attribution wrong.

**The double update is not a campaign divergence.** The reference calls its normaliser twice
per step on the same raw observation, so every observation lands in the running statistics
twice. Our DMC comparison arm already does the same, deliberately, and says so in a comment
(`repro/arms/ours.py:187-193`). The G1 runner counts once (`trudi/runner.py:526,543`). So this
half is a disagreement between our own two paths, not between us and the reference.

**The variance bug is unmatched anywhere.** The reference's `update` recomputes the Chan
correction term after it has already moved the mean (`reppo_util.py:461`), which systematically
underestimates variance. Nothing on our side reproduces it; `trudi/normalizer.py:34-38` uses
the pre-update delta and is correct.

Being right is still a divergence. **Resolved 2026-08-29: we keep ours, on both paths.** The
flag stays so a reference-parity rerun can switch. The derivation, the measured bias and the
four tests that check it are in [`normalizer-correctness.md`](normalizer-correctness.md);
the decision is `.agent/decisions.md`, entry T29.

**Implemented.** `training.normalizer_chan_delta` independently selects the pre-update
(`pre`, default) or reference-style post-update (`post`) Chan delta. The mjlab runner has a
separate `double_normalizer_update` constructor flag, default `false`; the DMC arm already
performs its reference-compatible double update.

### N1. mjlab evaluation uses a different configuration

The reference evaluates with the task's `play` configuration; the old runner path built its
evaluation environment from the training configuration. `CTrudiMjlabRunner` now exposes
`eval_play_env`, passes it to `build_mjlab_env(play=...)`, and defaults it to `true` for normal
construction. Stub-built runners retain an explicit compatibility fallback of `false`.

### N5. Score-net activation differs

The reference score network uses GELU; the former actor path used SiLU. `score_activation` is
threaded through `DiffusionActor` and the score trunk, with `gelu` as the comparison default and
`silu` retained as an independent option. This switch is actor-side only; critic MLPs remain
SiLU.

---

## Class A, config-level. Our arm sets the reference value; no code change

| key | reference | ours today | action |
|---|---|---|---|
| `vmin` / `vmax` | **0 / 150**, from the env | **-60 / 80**, hand-set in `shared.yaml:44` | take the env's, per task table |
| `num_envs` | 1024 | resolved by capacity preflight from `[4096, 2048, 1024]` | pin to 1024 |
| `num_eval` | 20 | `evaluation_interval_transitions: 5e6`, so 10 | pin to 20 |
| `render_interval` | 0, disabled | `video_every_n_evaluations: 2`, enabled | disable |
| `polyak` | key exists, **never read**, so a hard copy | `training.polyak: 1.0`, live | 1.0 is arithmetically a hard copy; pin and note |

Everything else in the shared config already agrees: `total_time_steps` 50M, `lr` 3e-4,
`max_grad_norm` 0.5, `gamma` 0.99, `lambda` 0.95, `num_steps` 128, `num_mini_batches` 128,
`num_epochs` 4, `critic_hidden_dim` 512, `num_bins` 151, `kl_start` 0.01, `kl_bound` 0.1,
`ent_start` 0.01, `ent_target_mult` 4.0, `aux_loss_mult` 1.0, `diff_steps` 8, `init_std` 2.5,
`friction` 1.0, `learn_dt` false, `learn_backward` false, `score_model.num_hid` 512.

The dt schedule matches numerically: the reference's
`get_cosine_schedule(total_steps=8, min=0.001, s=0.008, pow=2)` gives `sched(0) = 0.999846`
against our pre-evaluated `dt_factors[0] = 0.99984472`.

---

## Class D, ours by necessity: places upstream gives no answer

Not divergences from the reference, because the reference is silent. Recorded because a
value with no upstream source is exactly what this register exists to make visible.

### D1. `Ant-Flat`'s critic support is measured, not inherited

The reference ships no Ant configuration, and `env_hyperparams.py` covers HumanoidBench,
IsaacLab and two manipulation envs but no mjlab task. DMC's `[0, 150]` would be badly
wrong here: Ant's reward terms are scaled by `step_dt`, so per-step reward tops out near
0.027 and nearly all probability mass would land on the bottom atom.

Measured instead. A 400k-step pilot of our arm at 256 envs put the TD targets in
**[-1.8, +0.8]** with `critic_boundary_fraction` at 0.000. The table carries
**[-5, 15]**, roughly three times that span each way, leaving room for a trained policy
whose per-step reward rises toward the cap the reward weights allow.

The run log prints `target [min, max]` and `boundary` every iteration. If the boundary
fraction ever leaves 0.000 the support is too narrow and this entry needs redoing.

### D2. The two trees both call their top-level package `src`

The vendored reference is `src.torchrl`, `src.env_utils`; `unitree_rl_mjlab` is
`src.tasks`, `src.assets`. Whichever imports first shadows the other entirely, so mjlab
tasks and the reference trainer could not coexist.

Resolved without renaming either tree: `enable_mjlab_imports()` appends unitree's
directory to the already-imported `src.__path__`, so each subtree resolves from its own
home. One attribute has to be carried by hand, `SRC_PATH`, which unitree's
`src/__init__.py` defines and the reference's (empty) one does not. A grep over the
unitree tree confirms `SRC_PATH` is the **only** name imported from bare `src`, so the
shim is complete rather than merely sufficient today.

### D4. We run 15M transitions, the paper runs 50M

Chris's call, 2026-08-27: every task in this suite is far easier than Unitree G1, so a
50M budget buys saturation we do not need. `tasks.toml` keeps `total_steps = 50_000_000`
as the paper's value and adds `campaign_steps = 15_000_000` as ours, so the deviation is
visible in the table rather than overwritten in it.

What this costs. The between-arm comparison is unaffected: both arms get the identical
budget, which is the question being asked. What weakens is the tie to Figure 8, whose
curves run to 50M; for tasks that saturate early the endpoint is still comparable, but
for the slow ones it is not. `HopperHop` is the one to watch, since the paper's own panel
tops out at 400 and it is among the hardest tasks in the suite.

### D3. Our arm does not use the critic-support restart

`trudi/runner.py` doubles the critic support and restarts training from transition zero
when the boundary fraction exceeds a threshold, which the reference has no counterpart
for. Our arm drives `trudi/base/engine.py` directly and never touches `runner.py`, so the
mechanism is inert for the whole comparison. It returns in P9, the stack pass.

## Class C, inert for this comparison

- **Action bounds** `a = b + c*tanh(x)` (`trudi/action_bounds.py`, all of W-0g). No reference
  counterpart, which squashes with a bare tanh and scales env-side. At `c = 1` our path is
  bit-identical to a bare tanh and `bounds_log_det` is exactly 0.0, so it is inert here. It
  must stay at the identity box for the whole comparison, and the harness should assert that.
- Stored-but-unused in ours: `values`, `bootstrap_values`, `advantages`, `episode_lengths`.
- `per_environment_generators`, built and checkpointed, never used to draw a sample.
- A `GradScaler` enabled on CUDA and then bypassed (`engine.py:95` vs `:263, 279`).
- Reference-side AMP and `GradScaler` are both no-ops in the shipped config
  (`amp_enabled: false`, and an `enabled` test comparing a string to a dtype that can never be
  true).
- `kl < bound` (reference) versus `kl >= bound` (ours). Differs only at exact equality.
- Reference `torch.compile` with `max-autotune-no-cudagraphs`; we do not compile. Speed only.
- Reward shaping at collection (reference) versus at update start (ours). Numerically identical,
  since no parameter update happens in between, but the stored `rewards` mean different things.
- Ours has extra `_finite` guards, normaliser-immutability assertions, a checkpoint profile
  registry, curriculum audit and terrain telemetry. None touch the loss.
- Reference-only knobs that its own trainer never reads, so they cannot cause a divergence
  even though they look like settings: `anneal_lr`, `polyak`, `hl_gauss`,
  `update_entropy_lagrangian`, `dime_loss`, `reduce_kl`, `kl_action_rep`, `actor_min_std`,
  `use_actor_norm`, `num_actor_layers`, `exploration_noise_*`.

---

## What agrees, and it is worth saying plainly

The trust region itself matches. Same TD(lambda) recursion with truncation priority, same
entropy-shaped reward `r - gamma * alpha * next_log_pi`, same per-step reverse KL expression
`log(sigma'/sigma) + (sigma^2 + (mu-mu')^2)/(2 sigma'^2) - 1/2` accumulated over the chain, same
clipped split objective, same two duals with the same expressions, same Adam at 3e-4, same 0.5
grad clip, same epoch and minibatch counts, same critic-then-actor order, same fresh chain per
minibatch with both policies evaluated at the same latent, and a `learn_backward: false` path
that zeroes the backward model on both sides.

The disagreements are concentrated in the **critic** and in **network shape**, not in the
trust-region mathematics that the paper contributes.

---

## Consequence for the plan

The reimplementation switches above are now available for the comparison arm. B1, B2 and B3
remain critic-side candidates that can change a learning curve on their own. This register
records implementation, not a campaign result.

Note what this does **not** say. None of it is evidence that our G1 results are wrong. It says
our implementation is not the reference implementation, in listed ways, and the campaign is
what decides whether those ways matter.

---

## P9: what we changed in `trudi/` to run the runner arm (2026-08-28)

Decisions 1 and 2 of `stale/STATE-AND-NEXT.md` kept `trudi/` untouched through P4 to P8, so a
green P8 could never be blamed on an edit made to pass it. Chris lifted that on
2026-08-28, after P8 returned a result. Every edit is listed here, and every one of them
defaults to the G1 behaviour.

**The two adapter checks became parameters** (`trudi/mjlab.py`). `MjlabAdapter.__init__`
hard-coded `expected=(285, 300, 29)` and `step_dt == 0.02`, and `build_mjlab_env` never
passed `expected` at all, so the only task that could reach `trudi/runner.py` was G1.
They are now `expected` / `expected_step_dt` on the adapter and `expected_contract` /
`expected_step_dt` on `build_mjlab_env`, defaulting to the new `G1_CONTRACT` and
`G1_STEP_DT` constants, which hold the values that were hard-coded. The check is relaxed,
not removed: a task that disagrees with the contract it declared still raises.

**The twist and fall metrics became conditional** (`trudi/runner.py`). `evaluate()` built
its evaluation env with `capture_twist_snapshot=True` unconditionally and then required
the snapshot, which reads `command_manager.get_term("twist")` and
`termination_manager.get_term("fell_over")`. Ant-Flat defines neither. A new
`twist_metrics` constructor argument, default `True`, turns the snapshot off; with it off,
`velocity_tracking_error_mean`, `velocity_tracking_error_yaw_mean` and `fall_rate` are
emitted as `null` rather than as zero, because a task with no `fell_over` term has no fall
rate and a zero there reads as "it never fell". `return_mean` and `episode_length_mean`,
which are what the comparison reads, are unaffected.

All three new attributes are read through `getattr` with the G1 value as the fallback, so
a runner built without `__init__` -- which is how `tests/test_trudi.py` constructs its
stubs -- behaves exactly as it did before these parameters existed.

**Evidence that G1 is unchanged.** `python -m unittest discover -s tests` in
`unitree-rl-mjlab:latest`, before and after: 551 tests before, 558 after (7 new in
`tests/test_trudi_mjlab_contract.py`), and the failure set is byte-identical -- the same 5
environmental errors, 3 needing `make` and 2 needing lerobot, none of them trudi's.

**Why the runner arm still records no video on Ant-Flat, exactly** (2026-08-29, from
gates `6735238` and `6735264`). Three separate G1 assumptions sit on the clip path, and
only the first two are config:

1. `config["diffusion"]["deployment_sampler"]` — supplied now, `ode`, matching
   `configs/trudi/shared.yaml:57`. `build_our_config` never traced it because the
   reference has no counterpart.
2. `config["diffusion"]["deployment_seed"]` — still missing. Gate `6735264` fails here.
3. **The blocker.** `record_deployment_clip` (`trudi/video.py:56-66`) calls
   `build_mjlab_env` without `expected_contract` or `expected_step_dt`, so that call
   takes the **G1 defaults** and Ant-Flat trips the very assertion P9 parameterised. It
   also passes `difficulty=0.8` with `curriculum=False`, which is the terrain assumption
   `fix_evaluation_terrain` had to fix elsewhere.

So Ant-Flat video is a `trudi/` change of the same shape as P9's, not a config fix. It was
**deliberately not made before P9 ran**: every further edit to `trudi/` before the runner
arm executes dilutes what P9 measures, which is the code path that produced the G1
results. The clip failure is caught and reported by `record_clip`, never fatal, so it
costs the run nothing. P9's cells are therefore submitted with `VIDEO=0` rather than with
four clip attempts per cell that provably cannot succeed.

**What P9's evidence is worth.** One task, Ant-Flat, on our own simulator, with no paper
anchor. It answers "does `trudi/runner.py` behave like our transcribed loop", never "does
our runner match the paper". The DMC tasks cannot reach this loop at all: they run on
MuJoCo Playground, and `runner.py` reaches its environment only through `MjlabAdapter`.
