# IsaacLab's G1 action scale — the reference our own scale never had

> **What this is:** the upstream reference for parity-audit item **D2** ("action scale and PD
> gains have no reference at all"). Fetched from the public IsaacLab repository on
> **2026-08-24** under a one-time external-access approval from Chris. Read-only; nothing was
> cloned or installed.
>
> **Why it was needed:** upstream TruDi declares `action_bounds: 1.0` and every upstream actor
> is tanh-bounded, so a bounded policy's authority is decided entirely by the environment's
> action scale. The TruDi archive ships no environment definition, so the scale had to come
> from IsaacLab itself.

## Source

| | |
|---|---|
| Repository | `github.com/isaac-sim/IsaacLab`, branch `main` |
| Action term | `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py` |
| G1 override check | `.../velocity/config/g1/rough_env_cfg.py` |
| G1 actuators | `source/isaaclab_assets/isaaclab_assets/robots/unitree.py` |
| Physical limits | `unitreerobotics/unitree_ros`, `robots/g1_description/g1_29dof.urdf` |
| Fetched | 2026-08-24, via read-only HTTP, one-time approval from Chris |

## What upstream does

```python
joint_pos = mdp.JointPositionActionCfg(
    asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True
)
```

**A single uniform `scale=0.5` across every joint**, with `use_default_offset=True`. The G1
`rough_env_cfg.py` overrides rewards, scene, events, commands and terminations — it does
**not** override the action scale or the offset. So `0.5` is what G1 locomotion trains under
upstream.

## What we do

`unitree_rl_mjlab/src/assets/robots/unitree_g1/g1_constants.py:285-293` derives a **per-joint**
scale instead:

```python
G1_ACTION_SCALE[n] = 0.25 * e / s        # e = effort_limit, s = stiffness
```

Resolved, and confirmed byte-identical to the four supplied specialists' own
`params/env.yaml` (so this is also what the working experts trained under):

| joint group | ours | upstream | ratio |
|---|---:|---:|---:|
| hip_pitch · hip_yaw · waist_yaw | 0.5475 | 0.5 | 1.10× |
| ankles · shoulders · elbows · wrist_roll · waist pitch+roll | 0.4386 | 0.5 | 0.88× |
| **hip_roll · knee** | **0.3507** | **0.5** | **0.70×** |
| **wrist_pitch · wrist_yaw** | **0.0745** | **0.5** | **0.15×** |

## The two differences that matter

**1. The knee has 30% less authority than upstream.** A ±1-bounded policy commands at most
`0.3507 rad` of knee offset here against `0.5 rad` upstream. The knee and ankle-pitch are
exactly the joints the action-distribution study found the ±1 bound binds on
(`docs/stale/action-distribution-study.md` §3).

**2. Our action space is anisotropic; upstream's is isotropic.** Ours spans a **7.3× range**
across joints (0.0745 → 0.5475); upstream is flat. This is the structural difference, and it
is larger than the knee gap.

It matters specifically for a diffusion actor. TruDi samples in a latent space and squashes
with `tanh`, which is isotropic by construction — equal latent displacement in any dimension.
Under a flat `0.5` that maps to equal joint authority everywhere. Under our spread the same
latent step produces 7.3× more joint travel on `hip_pitch` than on `wrist_pitch`.

**This composes with the parity audit's finding that the saturation is joint-agnostic**
(§2.3: Spearman r = +0.072 between range pressure and saturation; joints with zero range
pressure saturate anyway). A policy that saturates uniformly against a scale that varies 7.3×
produces joint targets that are reasonable on some joints and meaningless on others — which is
what a uniform saturation against a non-uniform scale would look like.

## The comparable quantity is torque, not radians

Our formula is not arbitrary. Substituting it into the PD law makes that explicit:

```
tau = stiffness x (scale x action)
    = stiffness x (0.25 x effort_limit / stiffness) x action
    = 0.25 x effort_limit x action
```

**A unit action commands exactly 25% of that actuator's effort limit, on every joint.** Our
scale is uniform in *torque fraction*; IsaacLab's is uniform in *joint travel*. Two coherent
design philosophies, and radians are not the axis on which to compare them.

### Reference points, all three in the same units

Unitree's own URDF (`unitreerobotics/unitree_ros`, `g1_description/g1_29dof.urdf`, fetched
2026-08-24) gives the physical limits: knee `effort=139`, range `[-0.087, 2.880]`; hip_pitch
`effort=88`; ankle_pitch `effort=35`; wrist_pitch `effort=5`.

Taking the knee, where the ±1 bound actually binds:

| | stiffness | ±1 commands | as % of the URDF 139 N·m limit |
|---|---:|---:|---:|
| **ours** | 99.1 (derived) | 0.351 rad → **34.8 N·m** | **25%** |
| **IsaacLab** | 200 | 0.5 rad → **100 N·m** | **72%** |
| **our working expert** (unbounded, p99) | 99.1 | 1.169 rad → **115.8 N·m** | **83%** |

**IsaacLab gives a bounded policy 2.88× the knee torque authority ours does** — and its 72%
sits close to the 83% our own unbounded expert actually uses. That is the gap, stated against
the actuator rather than against an arbitrary number.

This also explains why upstream can afford a flat `0.5` where we cannot copy it directly: at
our stiffnesses, `0.5 rad` on the wrist (`stiffness` 16.8, `effort_limit` 5) would command
8.4 N·m against a 5 N·m limit. mjlab's per-joint derivation exists precisely to respect that.
**The scale and the gain scheme are a matched pair and neither transfers alone** — IsaacLab
also runs `effort_limit_sim: 300`, so it does not clamp at the URDF's 139 at all.

### What this suggests, as a hypothesis and not a change

The defect looks like the **coefficient**, not the structure and not the bound. Keeping the
torque-normalised form and raising `0.25` toward `0.75` would put a bounded policy at ~75% of
effort limit — inside the band where both IsaacLab (72%) and our own working expert (83%)
operate — while preserving the per-joint physical reasoning that stops the wrist actuator
being over-commanded.

**Untested.** See the proposed bounded-PPO coefficient sweep before acting on this.

## What this does and does not establish

**Establishes:** upstream's bounded actors train against a uniform `0.5`. Our scale is
`0.0745–0.5475`, per-joint, from a formula with no upstream counterpart. D2's "no reference at
all" is now closed on the reference side.

**Does not establish:** that the difference causes Base TruDi's failure. Nothing has been A/B
tested. Two specific cautions:

- The unbounded experts demand `1.17 rad` of knee travel, but **upstream walks bounded on at
  most `0.5 rad`**. That is evidence the `1.17` figure is unbounded-training drift rather than
  a physical requirement — so sizing any future scale to the experts' p99 would overshoot.
- `scale` multiplies exploration noise as well as authority. Changing it is a
  training-dynamics change, not only a range change.

**Not a decision.** Chris's position (2026-08-24) is that the `[-1,1]` regime is intentional
and correct, and that any correction belongs in the scaling applied after it — not in TruDi's
output bound. Nothing in `G1_ACTION_SCALE` or any config has been changed; that would alter the
environment contract every existing run was measured under and needs its own authorization.

## 2026-08-26 — the supervisor's proposal and the upstream knob

Chris's supervisor proposed, in writing, stretching the policy's tanh from ±1 to ±s with
the exact density corrections (−n·log s on the log-prob, +n·log s on the entropy target).
The math is correct; his code citations point at a `safe_rl` tree newer than our pin and
at a REPPO that does not squash at all (`safe_rl` at `2e575303` uses a raw Gaussian with
env-side clipping), so his entropy-target shift cannot be validated against his own code.
It is required for us specifically because our entropy is derived from the squashed
trajectory log-prob. The closest real reference at our pin is
`safe_rl/safe_rl/modules/actor.py:265-313`, which applies the same hand-rolled correction
in the same place.

The upstream TruDi archive then turned the constant above into a knob.
`artifacts/trudi/trudi.zip` carries `action_bounds` (default 1.0, locomotion; **3.0** on
both Franka manipulation presets), applied env-side in `isaaclab_env.py:75-76` as
`clamp(actions, -1, 1) * action_bounds`. So upstream agrees with Chris on placement (any
correction belongs after the ±1 regime, not in TruDi's output bound) and with the
supervisor that a non-unit bound is legitimate. The earlier records here, in
`docs/reports/2026-08-23-trudi-upstream-parity/README.md:122`, and in
`docs/stale/action-distribution-study.md:398,449` read `action_bounds: 1.0` as a
constant; it is a tunable, and those records are amended.

**Both positions stay live; neither supersedes the other here.** The position above
(2026-08-24, unchanged at :141-144) holds that the env-side scaling contract is
intentional. The supervisor's placement (inside the policy, scale travelling with the
checkpoint) is what W-0f implements, chosen because a policy then cannot be evaluated
under a bound it was not trained at. **Resolution trigger:** this D2 item resolves when
the W-0f arm (`docs/stale/W0f-action-bounds-for-base-trudi.md`) is implemented *and* its
gate adjudicated — not before. See `docs/stale/action-bounds-saturation-prior.md` for
the pre-registered predictions.

## Related

- `docs/reports/2026-08-22-w0d-parity-audit/README.md` — **D2**, the item this closes on the reference side
- `docs/reports/2026-08-23-trudi-upstream-parity/README.md` §2.3 — the joint-agnostic saturation finding
- `docs/stale/action-distribution-study.md` §3, §8b — clip binding and the 2×2
