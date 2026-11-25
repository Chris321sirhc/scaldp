# W-3 — The action-matching TruDi student, and retiring the head stack

> **Status:** drafted 2026-08-22. **Nothing here is authorized.** Part A is compute-free and
> can land whenever Chris says so. Part B is buildable now and **runnable only after W-0d**
> ([`W0d-sim-parity-and-config-audit.md`](../stale/W0d-sim-parity-and-config-audit.md)) — the student
> is plain TruDi, so it inherits every configuration defect the parity audit is chasing.
> Governing record: `.agent/decisions.md`, 2026-08-22, *What the TruDi student is*.

## 1. What the student is

**Plain TruDi — one policy, trained by RL — with a reward/penalty term proportional to the
distance between its actions and a teacher's actions.** Teacher supervision enters through
the **reward function**, not through a distillation loss on per-family heads.

```text
r_total(s, a) = r_task(s, a) - lambda(t) * d( a_student , a_teacher(s) )
```

The teacher depends on how the tasks are presented:

| Presentation | Teacher | Available today? |
|---|---|---|
| All tasks at once | a mixture over the four frozen specialists | **Yes — oracle-routed.** No MoE training (Chris, 2026-08-22) |
| Tasks sequentially | the single frozen PPO specialist for the current task | Yes |

Chris has stated there will be **at least one more distinct approach**; the likeliest
neighbour is closer to D-PPO / guided diffusion, for which `trudi/dppo.py` and the
fail-closed `dppo` loader stub already reserve a lane. This plan covers the first approach
only and must not foreclose the second.

## 2. Why the code does not implement it

`trudi/student.py` implements `MultiTeacherStudent`: a shared encoder, one `DiffusionActor`
head per terrain family, a learned router, and a `kd_loss` weighted by a decaying
`kd_weight`. That is a **distillation architecture**; the design above is **reward shaping
on a single policy**. They are not variants of each other.

The head stack was never chosen. It landed fully formed in `d511740`, the first `trudi/`
commit, and its written spec — `docs/current/policy-training-modes.md` §Mode 2, same day —
summarises the method correctly as *"act → reward + routed teacher target → improve
policy"* and then implements that sentence as a per-family KD loss. Every later plan (I4,
I6, D10, D28, D29, D31) describes the implementation rather than the sentence. Full
provenance is in the decisions entry; do not re-litigate it here.

---

## Part A — Retire the head stack without deleting it

**Do not delete anything.** The head stack may become the second approach, and its
supporting infrastructure is reused wholesale by Part B. What must stop is any reader —
human or agent — concluding from the tree that it is the intended design.

### A1. Mark the code

`trudi/student.py` keeps its filename. A **rename is not recommended**: seven files import
from it (`policy_adapters.py`, `teachers.py`, `student_algorithm.py`, `student_runner.py`,
`tests/test_policy_adapters.py`, `tests/test_trudi.py`, and the module itself), and a rename
buys nothing a status banner does not.

Add a status block at the top of the module and to `MultiTeacherStudent`'s docstring stating
plainly: this implements a per-family distilled head stack; the intended student is
reward-shaped action matching on a single policy; this class is retained as a candidate
second approach and is not on the current path. Cite the decisions entry by date.

### A2. Correct the documents that call it the contribution

These currently assert the head stack is the thesis contribution, and they are read first by
anyone orienting:

| Document | What is wrong |
|---|---|
| `docs/current/policy-training-modes.md` §Mode 2 | Titled "the thesis contribution"; the `L_total = L_reward + lambda_KD * L_KD` formulation and the four-head architecture table |
| `docs/current/trudi-runbook.md` | Student section describes the head stack as the target |
| `.agent/references/trudi.md` | "later-stage interfaces" paragraph |
| `docs/stale/W0c-student-readiness.md`, `W0c-student-readiness-i6-scope.md`, `W0c-i6-oracle-trainer-plan.md`, `i6-scope-and-campaign-handoff-brief.md` | Plans written inside the head-stack premise |

The four `W0c-*` plans are **historical records of a superseded premise** — annotate them
with a dated superseding note at the top; do not rewrite their bodies. The three live
documents get corrected text.

### A3. Repoint the loader stub

`trudi_student` in `trudi/policy_adapters.py` currently blocks on I6 slice S7, the head
stack's loader body. Once Part B has a checkpoint format, the stub names *that*. Until then
its message should say the design is under redefinition rather than naming a slice of a
superseded plan.

### A4. What A does not do

No file is deleted, no test is removed, `initialize_head` stays, and
`router` / `route_logits` / `router_ready` stay as the unused diagnostic T21 preserved.

---

## Part B — Build the action-matching student

### B1. What already exists and is directly reusable

More than the register suggests. None of this needs rewriting:

| Piece | Where | What it gives Part B |
|---|---|---|
| `load_ppo_teacher`, `FrozenPpoTeacher` | `trudi/teachers.py:24,55` | Frozen specialists, both checkpoint layouts, obs normalizer included |
| **`TeacherRouter.deterministic_targets(obs, labels)`** | `trudi/teachers.py:126` | **This is the all-at-once teacher.** Per-env deterministic 29-D teacher action, oracle-routed, already fails closed on an out-of-range label |
| `OracleTerrainLabels`, `family_for_subterrain`, `build_column_map` | `trudi/oracle.py` | Per-env terrain family from live position, with a `valid` mask that gates learning separately from acting |
| `MixedFamilyEnv`, `build_mixed_family_env` | `trudi/oracle_env.py` | The all-at-once training env. D29 answered: `restrict_to_teacher_subterrains` stays `true` |
| `kd_weight(progress)` | `trudi/student.py:19` | The 1.0 → 0.1 over 60% schedule, directly usable as `lambda(t)` |
| `act_with_context` | `trudi/policy_adapters.py` (D28/T23) | Act-time terrain labels through the evaluator interface |
| The C-TruDi trainer itself | `trudi/base/engine.py` (`ReverseBaseTrainer`), `trudi/runner.py` | Plain TruDi — the thing the reward term attaches to. Corrected 2026-09-04: the `e2412e2` extraction made `trudi/algorithm.py` a compatibility alias, not the implementation |

**The single largest consequence of "no learned MoE":** the all-at-once teacher is
`TeacherRouter.deterministic_targets` and nothing else. It exists, it is tested, and it needs
no training. There is no MoE arm on this path.

### B2. What has to be written

1. **The teacher-distance reward term.** One function: given the env's current observations,
   the student's emitted action, and the per-env terrain labels, return a per-env penalty.
   Wired as an additional reward term, not as a loss.
2. **The teacher query in the rollout loop.** One frozen forward pass per env-step. Cost is
   real and must be measured, not assumed — quantify it against the existing steps/s before
   any campaign sizing.
3. **The `valid`-mask interaction.** `trudi/oracle.py` deliberately separates *acting*
   (labels always index a real family) from *learning* (the `valid` mask gates it). The
   penalty is a learning signal, so it must respect `valid`; an off-grid column must
   contribute **zero penalty**, not a penalty against a guessed teacher.
4. **The sequential variant.** Same term, one fixed teacher, no routing, no mixed grid.
5. **Config surface and checkpoint format**, following `configs/trudi/shared.yaml`
   conventions so the student stays comparable to the specialists rather than tuned
   against them.

### B3. The distance function — what the choice actually costs

Chris raised KL against MSE and asked whether it touches action versus feature space. It
does not — they are **two independent axes**, and only one of them is genuinely open here.

**Axis 1: what is compared.** Action space (29-D joint targets) or feature space (internal
representations). Feature matching needs a shared or projected representation, and the
teacher is a PPO MLP while the student is a diffusion actor — their internals are not
comparable without inventing a projection head. It would also weaken the claim, because
features are not behaviour. **Recommendation: action space. Treat feature matching as out of
scope unless there is a specific reason to reopen it.**

**Axis 2: the divergence.** This is the real choice, and it is constrained by what each side
can produce:

| Option | Needs | Works here? |
|---|---|---|
| **MSE** on the action | two point estimates | **Yes.** Teacher gives a deterministic mean; the student gives a sampled/denoised action |
| **Huber** | same | Yes, and more robust where the teacher and student disagree wildly — which is exactly the early-training regime |
| **Mahalanobis** — squared error weighted by the teacher's `1/sigma^2` | teacher covariance | Yes, and it is a one-line upgrade on MSE |
| **KL** between policies | a **density** on both sides | **Not directly.** A diffusion policy has no tractable log-likelihood, so KL against the student is unavailable without a surrogate (score matching, or high-variance sampling estimates) |

So KL is not a drop-in alternative — it is a different mechanism requiring a surrogate, and
the surrogate is where diffusion distillation methods live. The middle ground worth knowing
about is Mahalanobis: plain MSE penalises deviation identically everywhere, but a teacher
with large `sigma` in a region is saying *many actions are fine here*, and MSE ignores that
while `1/sigma^2`-weighting respects it at almost no cost.

**ANSWERED — Chris, 2026-08-22.** **Huber is the default.** **Mahalanobis is a config
option**, so the teacher's `sigma` must be kept available rather than discarded at load.
**KL is a separate lane and its implementation is deferred** — it is not a variant of this
approach and nothing here should be shaped to accommodate it.

### B4. Reward term or loss term — state it, because they are not equivalent

As a **reward**, the penalty is credited through the value function and advantage: it shapes
behaviour over the return, weakly and with temporal credit assignment. As a **loss**, it puts
a direct gradient on the policy output: much stronger, and much closer to distillation. The
design above says reward, and **Chris confirmed that reading on 2026-08-22.** Whoever
implements it should say so in the code, because a later reader will otherwise assume a
loss and "fix" it.

---

## 3. What is not decided

Ordered by what each blocks. Put these to Chris in the `asking-chris` shape.

1. **Sequential, all-at-once, or both.** Picks the teacher and the environment. Both is
   roughly twice the work but is the more defensible thesis result. **Still open** — not
   blocking, because no student run is authorized until W-0d resolves.
2. **`lambda` schedule and magnitude.** `kd_weight`'s 1.0 → 0.1 over 60% is available and
   was designed for a *loss*. Its calibration as a *reward* coefficient is unexamined, and it
   competes directly against `r_task`.
3. ~~**Whether the penalty is a reward term or a loss term**~~ — **ANSWERED 2026-08-22:
   reward.** See B4.
4. **What happens to the head stack long-term** — genuine second approach, or eventually
   removed. Part A is correct either way and does not force this.

## 4. Sequencing

- **Part A** is compute-free, touches no training path, and can land immediately.
- **Part B1–B5** can be written and unit-tested against the frozen `karam_specialists`
  without a single cluster job.
- **No student training run** until W-0d resolves. The student *is* plain TruDi; launching it
  onto the current configuration would reproduce the collapse with an extra reward term
  attached, and cost a campaign to learn nothing.

## 5. Reading order

1. `.agent/decisions.md`, 2026-08-22 — *What the TruDi student is*, and *D29 answered*
2. This document
3. `docs/reports/2026-08-22-w0d-parity-audit/README.md` — why no run is authorized yet
4. `trudi/teachers.py`, `trudi/oracle.py`, `trudi/oracle_env.py` — the reusable half
5. `docs/current/policy-training-modes.md` §Mode 2 — **read as superseded**, per Part A
