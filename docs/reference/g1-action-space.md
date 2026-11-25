# G1 action space — what each algorithm commands, and what the robot can reach

Owner for the action-pipeline facts every algorithm in this repo shares: how a normalised
policy output becomes a joint target, what each joint can physically reach, and what each
policy family actually does with that space. Sibling reference:
[`isaaclab-action-scale.md`](isaaclab-action-scale.md) covers the upstream comparison.

Written 2026-08-27, from the tree at commit `350831b`. Regenerate the tables from the
sources named in §1 if the pin moves.

## 1. The pipeline

```
target_j = default_joint_pos_j + G1_ACTION_SCALE_j · action_j
```

- `mjlab/envs/mdp/actions/actions.py:148` — `processed = raw · scale + offset`
- `:203-204` — `JointPositionAction` with `use_default_offset=True`, so the offset is the
  default pose
- Targets are **joint angles in radians**, not velocities
- **No clamp against joint limits exists anywhere in this pipeline.** A target beyond a
  mechanical stop is commanded; MuJoCo resolves it as contact with the stop

`G1_ACTION_SCALE` is torque-normalised:
`unitree_rl_mjlab/src/assets/robots/unitree_g1/g1_constants.py:314`,
`0.25 · effort_limit / stiffness`. The comment at `:288-292` states the intent — *"a unit
action commands a fixed FRACTION of each actuator's effort limit, uniformly across joints"*.
It is per-joint so that small actuators are not over-commanded. **Nothing in the chain
normalises to range of motion.**

`karam_mjlab/src/assets/robots/unitree_g1/g1_constants.py:295` uses the identical formula.
The `SCALDP_ACTION_TORQUE_FRACTION` env var overrides the `0.25` for the W-0d C2 sweep and
resolves to `0.25` unset.

Scales below are cross-checked against
[`isaaclab-action-scale.md`](isaaclab-action-scale.md) §"Resolved", which was verified against
the four supplied specialists' own `params/env.yaml`: four distinct values spanning
0.0745–0.5475. Do not recompute them from the rotor inertias by hand — an earlier draft of
this file did and got two actuator groups wrong.

Sources for the table below: joint ranges from
`unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/g1.xml`; default pose from
`g1_constants.py:194-206` (`HOME_KEYFRAME`); soft limits at
`soft_joint_pos_limit_factor = 0.9` (`g1_constants.py:270`), computed as
`mean ± 0.5 · range · 0.9` at `mjlab/entity/entity.py:617-621`. The soft limits are what the
`joint_pos_limits` reward penalises.

## 2. Reach, per joint, at unit action

| joint | ROM (rad) | soft ROM | q0 | scale | box at \|a\|=1 | ROM covered | past soft |
|---|---|---|---:|---:|---|---:|---|
| `left_hip_pitch` | -2.531 … 2.880 | -2.260 … 2.609 | -0.10 | 0.5475 | -0.647 … 0.448 | 20.2% | — |
| `left_hip_roll` | -0.524 … 2.967 | -0.349 … 2.793 | +0.00 | 0.3507 | -0.351 … 0.351 | 20.1% | **0.002** |
| `left_hip_yaw` | -2.758 … 2.758 | -2.482 … 2.482 | +0.00 | 0.5475 | -0.547 … 0.547 | 19.9% | — |
| `left_knee` | -0.087 … 2.880 | 0.061 … 2.731 | +0.30 | 0.3507 | -0.051 … 0.651 | 23.6% | **0.112** |
| `left_ankle_pitch` | -0.873 … 0.524 | -0.803 … 0.454 | -0.20 | 0.4386 | -0.639 … 0.239 | 62.8% | — |
| `left_ankle_roll` | -0.262 … 0.262 | -0.236 … 0.236 | +0.00 | 0.4386 | -0.439 … 0.439 | 167.5% | **0.406** |
| `right_hip_pitch` | -2.531 … 2.880 | -2.260 … 2.609 | -0.10 | 0.5475 | -0.647 … 0.448 | 20.2% | — |
| `right_hip_roll` | -2.967 … 0.524 | -2.793 … 0.349 | +0.00 | 0.3507 | -0.351 … 0.351 | 20.1% | **0.002** |
| `right_hip_yaw` | -2.758 … 2.758 | -2.482 … 2.482 | +0.00 | 0.5475 | -0.547 … 0.547 | 19.9% | — |
| `right_knee` | -0.087 … 2.880 | 0.061 … 2.731 | +0.30 | 0.3507 | -0.051 … 0.651 | 23.6% | **0.112** |
| `right_ankle_pitch` | -0.873 … 0.524 | -0.803 … 0.454 | -0.20 | 0.4386 | -0.639 … 0.239 | 62.8% | — |
| `right_ankle_roll` | -0.262 … 0.262 | -0.236 … 0.236 | +0.00 | 0.4386 | -0.439 … 0.439 | 167.5% | **0.406** |
| `waist_yaw` | -2.618 … 2.618 | -2.356 … 2.356 | +0.00 | 0.5475 | -0.547 … 0.547 | 20.9% | — |
| `waist_roll` | -0.520 … 0.520 | -0.468 … 0.468 | +0.00 | 0.4386 | -0.439 … 0.439 | 84.3% | — |
| `waist_pitch` | -0.520 … 0.520 | -0.468 … 0.468 | +0.00 | 0.4386 | -0.439 … 0.439 | 84.3% | — |
| `left_shoulder_pitch` | -3.089 … 2.670 | -2.801 … 2.382 | +0.35 | 0.4386 | -0.089 … 0.789 | 15.2% | — |
| `left_shoulder_roll` | -1.588 … 2.252 | -1.396 … 2.060 | +0.18 | 0.4386 | -0.259 … 0.619 | 22.8% | — |
| `left_shoulder_yaw` | -2.618 … 2.618 | -2.356 … 2.356 | +0.00 | 0.4386 | -0.439 … 0.439 | 16.8% | — |
| `left_elbow` | -1.047 … 2.094 | -0.890 … 1.937 | +0.87 | 0.4386 | 0.431 … 1.309 | 27.9% | — |
| `left_wrist_roll` | -1.972 … 1.972 | -1.775 … 1.775 | +0.00 | 0.4386 | -0.439 … 0.439 | 22.2% | — |
| `left_wrist_pitch` | -1.614 … 1.614 | -1.453 … 1.453 | +0.00 | 0.0745 | -0.074 … 0.074 | 4.6% | — |
| `left_wrist_yaw` | -1.614 … 1.614 | -1.453 … 1.453 | +0.00 | 0.0745 | -0.074 … 0.074 | 4.6% | — |
| `right_shoulder_pitch` | -3.089 … 2.670 | -2.801 … 2.382 | +0.35 | 0.4386 | -0.089 … 0.789 | 15.2% | — |
| `right_shoulder_roll` | -2.252 … 1.588 | -2.060 … 1.396 | -0.18 | 0.4386 | -0.619 … 0.259 | 22.8% | — |
| `right_shoulder_yaw` | -2.618 … 2.618 | -2.356 … 2.356 | +0.00 | 0.4386 | -0.439 … 0.439 | 16.8% | — |
| `right_elbow` | -1.047 … 2.094 | -0.890 … 1.937 | +0.87 | 0.4386 | 0.431 … 1.309 | 27.9% | — |
| `right_wrist_roll` | -1.972 … 1.972 | -1.775 … 1.775 | +0.00 | 0.4386 | -0.439 … 0.439 | 22.2% | — |
| `right_wrist_pitch` | -1.614 … 1.614 | -1.453 … 1.453 | +0.00 | 0.0745 | -0.074 … 0.074 | 4.6% | — |
| `right_wrist_yaw` | -1.614 … 1.614 | -1.453 … 1.453 | +0.00 | 0.0745 | -0.074 … 0.074 | 4.6% | — |

**Coverage spans 4.6% to 167.5% — a 36× spread.** At unit action, **six** joints command
past their *soft* limit — the threshold the `joint_pos_limits` reward penalises —
`ankle_roll`, `knee` and `hip_roll`, both sides. Two (`ankle_roll` ×2) also pass the *hard*
mechanical stop, by 0.354 rad against a total range of 0.524.

Position setpoints beyond a stop are **permitted by design**, not a bug in itself: mjlab sets
`ctrllimited = False` on every position actuator (`mjlab/utils/spec.py:177-178`) precisely so
"the policy [can] output setpoints that are outside the kinematic limits of the joint", because
`force = stiffness · (ctrl − pos)` would otherwise go to zero exactly when a joint rests on its
limit. Only torque is bounded — `forcerange = ±effort_limit` at `:181`. What makes it a
problem here is the combination: the `joint_pos_limits` reward punishes the excursion, and a
policy at median saturation 0.947 is parked there almost always.

The asymmetry matters as much as the spread. The knee's reach from the default pose is
**0.68 action units down against 6.93 up**, because `q0 = 0.30` sits near the low stop at
−0.087; `hip_roll` runs 1.00 against 7.96. A box centred on `q0` and symmetric in action units therefore spends most of its
volume where the joint cannot go, and keeps almost none of the flexion range that walking
uses.

## 3. What each policy family does with this space

| family | bound | what it commands | measured |
|---|---|---|---|
| PPO specialists (`karam_specialists`) | none — `clip_actions is None` | unbounded Gaussian | knee p99 **3.33**, `max_abs_action` **7.56**, raw `action_rate_l2` **1.52** |
| Base TruDi (canonical reverse) | `a = s·tanh(x)`, `s = 1` | bounded, saturating | median joint saturation **0.947**, raw `action_rate_l2` **27.32** |
| Action-matching student | `s = 1`, enforced | bounded; teacher targets clamped into it | teacher knee demand exceeds the bound — see §4 |
| Multi-head KD candidate | `s = 1` | retained, not the current path | — |

Measurements and their provenance: `docs/stale/action-bounds-saturation-prior.md` §1 and
§4; `docs/stale/action-distribution-study.md` §3, §4, §8b.

The two rows that matter together: the experts routinely ask for **3.33** at the knee and
Base TruDi's ceiling is **1.0**. At the same time Base TruDi holds |a| ≈ 0.947 almost always,
so on `ankle_roll` it sits beyond the mechanical stop essentially all the time.

## 4. Two distinct problems, often conflated

Keep these apart. Confusing them is what produced the condemned W-0f arm.

- **Truncating a trained policy.** `action-distribution-study.md` §8b clipped a healthy PPO
  expert to ±1: stairs `fall_rate` 0.031 → 0.812, rough 0.000 → 1.000, with only 6–13% of
  joint commands altered. A policy that *learned* unbounded depends on that range, and
  removing it breaks the gait. **This applies to the action-matching student**, which must
  reproduce teacher actions it cannot express.
- **Constraining a learning policy.** Base TruDi learns from scratch inside the bound and
  never built a gait that needs more. W-0f widened the box uniformly to `s = 3.5` and made
  stairs strictly worse — full record in `docs/continuous/run-overview.md` and the cluster
  ledger, 2026-08-26. Widening restores nothing here; it enlarges a search space whose new
  volume is largely unreachable.

Corroborating: saturation is joint-agnostic (`trudi-upstream-parity-audit.md` §2.3 —
Spearman +0.072, legs-only Pearson −0.383, the wrong sign). The joints under the most range
pressure saturate least, so range pressure is not what drives Base TruDi to the rails.

## 5. Where the bound comes from, and what a per-joint bound changes

The ±1 is the **tanh's codomain**, not a clamp someone chose. `trudi/diffusion.py` computes
`a = tanh(x)` after the diffusion chain, and tanh maps to (−1, 1). Per-joint bounds do not
replace the tanh; they rescale what follows it:

```
today   a = 0 + 1 · tanh(x)          # the identity box, same for all 29 joints
W-0f    a = 0 + s · tanh(x)          # one scalar, size changed, placement never
W-0g    a = b + c ⊙ tanh(x)          # per joint: c sizes the box, b places its centre
```

The tanh stays because the policy needs a tractable density: it is invertible with a
computable Jacobian, which is what makes the trajectory log-prob computable at all. The affine
map costs exactly one extra constant, `−Σⱼ log cⱼ`, on the log-prob, with the matching
`+Σⱼ log cⱼ` on the entropy target. Dropping the tanh instead — an unbounded Gaussian with
env-side clipping, which is what `safe_rl`'s REPPO does
(`safe_rl/safe_rl/modules/reppo_actor_critic.py:19-21`) — is a different design and is not what
this repo does. Bounding onto the feasible set dominates clipping after the fact: the density
is then exact, and no probability mass sits outside the reachable box.

W-0f failed because a single scalar changes size and never placement. The knee's reach from
its default pose is 0.68 action units down against 6.93 up; no symmetric box centred on `q0`
fits it.

### The rule spectrum

Half-widths in **action units** (radians ÷ `G1_ACTION_SCALE`), measured from `q0` to the soft
limit. Left side only; right mirrors it except `hip_roll` and `shoulder_roll`, whose ranges are
signed per side.

| joint | today | `rom` | `rom_capped` M=2 | `ctrlrange` |
|---|---|---|---|---|
| `hip_pitch` | −1.00 … 1.00 | -3.95 … 4.95 | **-2.00 … 2.00** | -7.95 … 8.95 |
| `hip_roll` | −1.00 … 1.00 | -1.00 … 7.96 | **-1.00 … 2.00** | -5.00 … 11.96 |
| `hip_yaw` | −1.00 … 1.00 | -4.53 … 4.53 | **-2.00 … 2.00** | -8.53 … 8.53 |
| `knee` | −1.00 … 1.00 | -0.68 … 6.93 | **-0.68 … 2.00** | -4.68 … 10.93 |
| `ankle_pitch` | −1.00 … 1.00 | -1.37 … 1.49 | **-1.37 … 1.49** | -5.37 … 5.49 |
| `ankle_roll` | −1.00 … 1.00 | -0.54 … 0.54 | **-0.54 … 0.54** | -4.54 … 4.54 |
| `waist_yaw` | −1.00 … 1.00 | -4.30 … 4.30 | **-2.00 … 2.00** | -8.30 … 8.30 |
| `waist_roll` | −1.00 … 1.00 | -1.07 … 1.07 | **-1.07 … 1.07** | -5.07 … 5.07 |
| `waist_pitch` | −1.00 … 1.00 | -1.07 … 1.07 | **-1.07 … 1.07** | -5.07 … 5.07 |
| `shoulder_pitch` | −1.00 … 1.00 | -7.18 … 4.63 | **-2.00 … 2.00** | -11.18 … 8.63 |
| `shoulder_roll` | −1.00 … 1.00 | -3.59 … 4.29 | **-2.00 … 2.00** | -7.59 … 8.29 |
| `shoulder_yaw` | −1.00 … 1.00 | -5.37 … 5.37 | **-2.00 … 2.00** | -9.37 … 9.37 |
| `elbow` | −1.00 … 1.00 | -4.01 … 2.43 | **-2.00 … 2.00** | -8.01 … 6.43 |
| `wrist_roll` | −1.00 … 1.00 | -4.05 … 4.05 | **-2.00 … 2.00** | -8.05 … 8.05 |
| `wrist_pitch` | −1.00 … 1.00 | -19.50 … 19.50 | **-2.00 … 2.00** | -23.50 … 23.50 |
| `wrist_yaw` | −1.00 … 1.00 | -19.50 … 19.50 | **-2.00 … 2.00** | -23.50 … 23.50 |

Reading the columns:

- **`rom`** never touches a stop, but is unusable as-is: `wrist_pitch`/`wrist_yaw` get ±19.50
  because their scale is 0.0745 against a ±1.614 range, which asks 487% of the effort limit.
- **`rom_capped`** is `rom` with each side clamped at `M` action units before forming `b`/`c`,
  so peak demand is `25·M` percent of effort limit. At `M = 2` the knee opens from ±1.00 to
  −0.68 … 2.00 — four times the flexion — while `ankle_roll` tightens to ±0.54 and stops
  commanding into its own stop.
- **`ctrlrange`** extends the soft ROM by `headroom` action units per side, defaulting to the
  4.0 that mjlab itself uses (§1: `δ = effort_limit / stiffness`, and
  `G1_ACTION_SCALE = 0.25 · δ`, so δ is exactly 4.0 action units for every joint). It is the
  outer end of the spectrum — beyond it more command produces no more force — **not a
  recommended setting**: it gives `ankle_roll` ±4.54 against a ±0.262 range, which reproduces
  W-0f's failure mode in per-joint clothing.

The rule and its parameter are Chris's to pick. Nothing in the code prefers one.

## 6. Neither upstream tree fixes this

- `karam_mjlab` uses the same torque formula (§1).
- `safe_rl/safe_rl/modules/actor.py:210-211` accepts per-joint `action_low`/`action_high` and
  builds `a = b + c·tanh(x)` at `:304` with `−Σ log c_j` at `:284`/`:312` — but **nothing in
  that submodule ever supplies them**. The only other occurrences are scalar ±1.0 defaults in
  `fast_td3.py:176-177`. The capability exists and is unconfigured.

So a per-joint bound derived from range of motion is ours to establish, not something to
validate against an upstream run. The design lives in
[`../plans/W0g-per-joint-action-bounds.md`](../stale/W0g-per-joint-action-bounds.md).
