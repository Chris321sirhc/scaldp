# Run naming: entity, project, and run name

> **Status:** current · owner: this file, for the naming grammar and its vocabularies ·
> last reviewed 2026-08-20

This file owns three strings and nothing else. Which wandb **entity** a run goes to, which
**project**, and what the run is **called**. Run identity as a record, meaning the manifest,
the `class` label and retention, is owned by [`W3-mechanism.md`](../stale/W3-mechanism.md) and is
not restated here.

> **SUPERSEDED 2026-08-24** All seven ranked parity repairs in
> `docs/reports/2026-08-23-trudi-upstream-parity/README.md` section 3 landed in commits `495c61e` and
> `e2412e2`. These repairs do not by themselves establish full paper parity.
> **Settled TruDi terminology (Phase 1, 2026-08-23).** **Base TruDi — paper-aligned
> reverse-trajectory-KL profile** is the canonical/current repaired objective; shared
> the seven ranked parity repairs landed 2026-08-24, so full paper parity is still not claimed `C-TruDi`, `CTrudi*`, and
> `ctrudi` are compatibility names across checkpoint profiles. **Base TruDi —
> forward-trajectory-KL profile** is implemented and locally smoke-verified from the
> hash-pinned upstream archive launcher path, but has not been trained/evaluated as a
> campaign. It exposes only `forward_kl_surrogate` for the separately old-sampled,
> mean-only archive-forward-cost calculation, not full mathematical forward KL, and has
> no reported upstream-run provenance. The future,
> unimplemented **action-matching TruDi student** is one canonical-reverse policy with
> a training-only oracle-routed PPO teacher action-distance reward, no deployment terrain
> labels, heads, or KD. The currently trainable `MultiTeacherStudent` stack is a retained
> **multi-head KD candidate**, not the action-matching design. Teacher routing is an
> oracle-routed PPO teacher ensemble, not a learned MoE; four terrain runs are independent
> base policies, never four heads.

---

## Synopsis

**The one decision that blocks everything: are the twelve T5 PPO baselines part of the
re-sync, or not?**

Chris named "the provided experts and the 12 trudi runs". He did not mention the T5 PPO
baselines. If C-TruDi moves to `chrismitschmiss` and T5 stays on `christopher-gabrian`, the
PPO-vs-C-TruDi overlay becomes **impossible**, not merely awkward. wandb overlays runs
only inside one entity+project pair, which is the whole reason both were forced into one
project in the first place ([`kit-env.sh:91-102`](../../containers/kit-env.sh)). That
overlay is supervisor item 1. **Recommendation: include T5.** It costs about 107 MiB more
upload and no new tooling. §7.1 costs both readings.

Four more things, in order of how much they change:

1. **The two halves of the item-1 comparison are not training on the same observation
   mode.** T5 PPO trained on the `-Noisy` task ids; C-TruDi job `6362903` is training on
   the bare `Unoise` ids. Both are in `mjlab` and are meant to be charted against each
   other. This is a consequence of D25 landing on 2026-08-18, four days after T5 ran. Nobody made a
   mistake. But nothing in either run's name says so, which is exactly why it went
   unnoticed. Under this convention the names read `ppo-waves-reconnoise-s0-…`
   against `ctrudi-waves-uniformnoise-s0-…`. **This needs a decision and it is not a
   naming decision.**
2. **The provided experts cannot be re-synced. Drop them.** Their wandb runs live on the
   supervisor's entity `uqerh-kit`, project `g1_terrain_specialists`, and we hold only
   `model_1999.pt` plus `params/`. No run directory, no transaction log, no write access
   (`configs/karam_specialists/artifacts.json`). Chris marked them optional. They are not
   feasible. §7.2.
3. **Re-syncing preserves run ids.** Verified in the client source. `wandb sync` rewrites
   entity and project but never the run id unless `--id` is passed. So the ~97 documented
   URLs are repaired by swapping path segments, not by rebuilding the map. §8.2.
4. **One run cannot live in two projects, and faking it is a trap.** It is mechanically
   possible, and it breaks the run id as a unique key. §5.3.

**Nothing was sent anywhere.** No rsync, no `wandb sync`, no rename, no delete. Every
wandb fact below was read from the client source in the built image or from documents in
this repository.

---

## 1. What went wrong, in one screen

Chris looked at the finished C-TruDi campaign and asked why the runs were called
`Unitree-G1-Waves-2026-08-20_12-42-21_s0` when they were supposed to be the TruDi runs.
They are the TruDi runs. The name is built at
[`scripts/train_trudi_mjlab.py:208`](../../scripts/train_trudi_mjlab.py) as
`f"{args.task}-{run_dir.name}"`, which is task id, timestamp, seed. The algorithm is absent.

The PPO half is worse. `rsl_rl`'s `WandbSummaryWriter` takes the wandb display name from
the log directory basename (`rsl_rl/utils/wandb_utils.py:28`), and mjlab builds that
directory as `<timestamp>[_<run_name>]` (`scripts/train.py:151-154`). The twelve T3
baselines were launched before `--agent.run_name` existed, so their display names are bare
timestamps like `2026-08-13_15-20-06`. Two of them are the *same* bare timestamp. Arrays 5
and 6 started in the same second, shared one run directory for hours, and one final
checkpoint overwrote the other.

Three separate costs, all from the same root.

| Cost | Evidence |
|---|---|
| The algorithm is unreadable, so the item-1 comparison chart cannot be read | `train_trudi_mjlab.py:208`; the run list itself |
| Two runs collided into one directory and one checkpoint was lost | [`run-details.md#T3`](../continuous/run-details.md#T3); `configs/eval_benchmark.yaml` `runs:` block |
| The run-dir → (task, seed) map had to be reconstructed from slurm logs by hand | `configs/eval_benchmark.yaml`, the `ppo_baseline` block's comment |

---

## 2. Audit: what every launcher produces today

> **RE-AUDITED 2026-09-25 (H-E31).** The table below is the pre-overhaul
> record, kept for provenance. After the overhaul every producer composes its
> identity through `kit-naming.sh` (§6); the current per-producer inventory —
> before and after — lives in the wandb-authority lane report
> (`logs/herdr-scratch/wandb-authority-report.md`, main checkout) and is
> enforced by `tests/containers/test_producer_identity.py` and the read-only
> audit (`scripts/wandb_name_audit.py`,
> [docs/current/wandb-name-audit.md](../current/wandb-name-audit.md)). The
> historical shapes it retired: the mjlab timestamp prefix (PPO display names),
> the campaign dialect, and the per-campaign ad-hoc literals.

Every row is read from the code, not inferred. Real observed names come from
`wandb-storage-prune-proposal.md` (deleted 2026-09-18; git history holds it), which was generated
against the live account on 2026-08-20.

| Launcher chain | wandb run name today | Run-dir name | Carries | Missing |
|---|---|---|---|---|
| `kit-train.sbatch` → `kit-run.sh` → mjlab `train.py` (**with** `RUN_TAG`) | `2026-08-14_13-01-01_stairs-noisy-corrected-v1-s0` | same string | terrain, mode-as-slug, campaign tag, seed, time | **algorithm**; collision-proof id |
| same, **without** `RUN_TAG` (T3, all twelve) | `2026-08-13_15-20-06` | same string | time only | everything |
| `kit-trudi-train.sbatch` → `kit-trudi-run.sh` → `train_trudi_four.sh` → `train_trudi_mjlab.py` | `Unitree-G1-RandomRough-2026-08-20_11-07-37_s0` | `2026-08-20_11-07-37_s0` | task id, mode-by-suffix, seed, time | **algorithm** |
| same, before `_s{seed}` was added (T4) | `Unitree-G1-RoughOnly-Noisy-2026-08-14_06-05-23` | `2026-08-14_06-05-23` | task id, mode, time | **algorithm**, **seed** |
| `train_trudi_student.py` (never launched) | `trudi-student-2026-08-20_10-00-00_s0` | `2026-08-20_10-00-00_s0` | algorithm, seed, time | terrain, mode |
| `kit-eval.sbatch` → `kit-eval-run.sh` → `benchmark_cells.py` | `eval-stairs-ppo_corrected-s0` | n/a (JSON output) | kind, terrain, policy, seed | mode, environment, job |
| same, transfer condition | `eval-clean-stairs-ctrudi-s0` | n/a | + condition | mode is implied by the condition, not stated |
| `train_ppo_safe_rl_mjlab.py` (`derive_run_name`) | `stairs-noisy-s0` | `<timestamp>_stairs-noisy-s0` | terrain, mode-as-slug, seed | **algorithm** |
| `train_safe_mjlab.py` | `""` → falls back to `experiment_name` or `"local"` | `<timestamp>[_<run_name>]` | nothing unless `--run_name` is passed | everything |
| `juwels-dp-train.sbatch` (retired) → `lerobot-train` | not set by us; lerobot's own default | `outputs/train` | none | everything |
| `juwels-run.sh` (JUWELS, retired, moved to `containers/retired/juwels/`) | as mjlab above | as mjlab above | none | none |

Two findings from building this table that are not about names:

- **`juwels-run.sh:40` defaults `WANDB_PROJECT` to `unitree-rl-mjlab`, and no project by
  that name exists on the account.** Every JUWELS run landed somewhere else. Dead default.
- **`kit-eval-run.sh` never passes `WANDB_ENTITY`.** It works today only because Apptainer
  propagates the host environment by default, so `kit-env.sh`'s export reaches the
  container anyway. It is load-bearing by accident. Fixed below.

---

## 3. The three levels

One scheme, three levels, each answering a different question.

| Level | Question it answers | Chosen by |
|---|---|---|
| **Entity** | Who pays for the storage, and which runs can be charted together at all | Quota and comparison group |
| **Project** | Which runs share one chart | The comparison, never the framework or the algorithm |
| **Run name** | What is this run | The convention in §4 |

### 3.1 Entity

**Rule: a run's name must be readable without knowing its entity.** The entity is a
storage decision. It carries no meaning, and it must never be the thing that distinguishes
two runs.

| Entity | Quota | Role |
|---|---|---|
| `chrismitschmiss` | 200 GB | **The default for everything, existing and new**, once §8 runs |
| `christopher-gabrian` | 5 GB | Archive. Holds the JUWELS-era runs that cannot be re-synced (§7.3) |

The "split by comparison group" plan in
`wandb-storage-strategy.md` (deleted 2026-09-18; git history holds it) is **superseded** by the
consolidation in §8. Its reasoning was correct for a world in which the old runs could not
move; they can.

### 3.2 Project

**Current decision: every new live-family comparison run goes to `mjlab`.**
Chris ratified this for now in logging standard v2 §10/D4 (2026-09-26).
Set the project explicitly in PPO and TruDi launchers; PPO's rsl_rl configuration
can override the `WANDB_PROJECT` environment variable.

The comparison still needs one project to overlay shared quantities. `scaldp-g1`
was a proposal and is superseded by this decision. More project names may come
later. Existing projects and historical runs stay where they are; this rule does
not authorize project moves or re-syncs. Ratified evaluation evidence destinations
already name `mjlab` and remain unchanged.

---

## 4. The run name

### 4.1 Grammar

```
[<robot>.][<recipe>.][<env>.][<kind>.][<purpose>.]<algorithm>-<terrain>-<noise>-s<seed>-<uid>
```

Dots separate the optional prefixes; hyphens join the mandatory body. Everything before the
first hyphen-joined token is an exception marker, and its absence means "ordinary".

The robot prefix follows the same mark-only-the-exception rule as `env` (§4.3): it is
present for every robot **except G1**, whose names keep the pre-axis spelling byte for
byte. `ant.` separates Ant runs from G1 runs of the same cell. Go2's ordinary tasks use
`go2.`; its depth-policy tasks use `go2-depth.` to distinguish this new run family from
existing Go2 identities. These prefixes are additive, never retroactive: historical names
stay as recorded (§4.2.1's immutability rule); the twins render the task-specific prefix.

The recipe prefix sits directly after the robot prefix. It marks the non-default
recipe on a robot that runs more than one: today that is Go2 recipe A, where
`g1cmd` is our G1 command and curriculum settings on the Go2, and the upstream
Go2 recipe stays unmarked.

| Field | Required | Values |
|---|---|---|
| `robot` | no | `ant`, `go2`, or `go2-depth` on non-G1 runs; absent means G1 |
| `recipe` | no | `g1cmd` — our G1 command and curriculum settings on another robot; absent means the robot's own recipe |
| `env` | no | `brokenenv` only, and only on T3/T4 (§4.3) |
| `kind` | no | `eval` for an evaluation run; absent means training |
| `purpose` | no | `smoke` · `probe` · `capacity` · `repair` · `resume` · `warmstart` · `final` · `ablation-<what>` |
| `algorithm` | **yes** | see legend |
| `terrain` | **yes** | `stairs` · `slopes` · `rough` · `waves` · `mixed` · `mixed-noslopes` · `flat` · `pyramid` · `inverted-pyramid` · `stairs-depth-privileged` · `rough-depth-privileged` |
| `noise` | **yes** | `nonoise` · `uniformnoise` · `reconnoise` · `stickynoise` |
| `seed` | **yes** | `s0`, `s1`, `s2`, … or `snone` when the run has no seed dimension |
| `uid` | **yes** | `job<id>` · `job<id>-<arraytask>` · `pid<n>` off-cluster; a managed checkpoint-grid eval cell appends the scored checkpoint point and, for a stratified cell, its row: `job<id>-t150M-r3` (Chris, 2026-10-17) |

Implementation: [`containers/kit-naming.sh`](../../containers/kit-naming.sh). That file is
the implementation; this document is the owner. Keep them in step.

**Variant suffixes ride the terrain slug.** A task-variant suffix is not a new
axis: the terrain token is the family word plus the lowercased variant, the way
`Stairs-TeacherBox` gives `stairs-teacherbox`. The privileged-critic PPO teacher
routes (`Unitree-Go2-*-G1Cmd-Depth-Privileged` task ids) therefore carry
`stairs-depth-privileged` and `rough-depth-privileged`; their robot prefix is
`go2-depth.` and their recipe prefix `g1cmd.`, like every depth task of that
recipe. Both terrain tokens are pinned in the two implementations
(`kit_terrain_slug`, `trudi.kit_naming.terrain_slug`) and covered by the twin
tests, so the 500M teacher run's name is convention, not fallback.

**A managed evaluation cell's terrain token is its real condition, not the
training world's** (Chris, 2026-10-17). The mixed/subset suite conditions score
one shared training task id — the mixed grid — filtered to their
`terrain.families`, so deriving the token from the task id would name every cell
of a grid `mixed`. One family scores under its own token, the unfiltered
four-family grid under `mixed`, and the three-family grid without slopes scores
under `mixed-noslopes` (H-R3, Chris 2026-10-30: the no-slopes re-evaluation of
the existing mixed records). Every other partial multi-family subset has no
token and fails loudly. The checkpoint-grid uid extension above is what keeps the
cells of one grid distinct: condition, row and scored checkpoint together name
exactly one cell.

`resume.` remains valid in the grammar because historical run names already use it. New
continuations are the same run, not a new purpose: they reuse the name fixed on the first
leg and do not add `resume.`. Use `warmstart.` for a new run initialized from another
run's weights; record the source run separately.

**The campaign launcher runs on plain §4.1** (ratified by Chris, 2026-09-25,
H-E31). `containers/kit/train.sbatch` composes `kit_run_name` for its task like
every other producer; the campaign slug and the array cell are launch-batch
facts and ride the `campaign:` tag, while the scheduler uid (`job<id>-<cell>`)
keeps names unique. The retired second shape
`<algo>-<campaign>-<task>-cell<n>-s<seed>` carried no terrain, no noise and no
robot prefix, and fails the §4.4 test on every axis that matters.

### 4.2 The legend

Chris's rule: a token passes only if a reader who has never opened this repository can tell
what it means. Applied honestly, that throws out several. What survives without a legend:

- `ppo`, `stairs`, `slopes`, `rough`, `waves`, `mixed`, `flat`, `pyramid`,
  `inverted-pyramid`, `nonoise`, `uniformnoise`, `go2-depth`, `s0`/`s1`/`s2`, `job…`/`pid…`,
  `smoke`, `probe`, `capacity`, `repair`, `resume`, `warmstart`, `ablation-…`, `eval`,
  `brokenenv`, `ant`, `go2`.

What needs the legend, and why it could not be spelled out. The live vocabulary is shown
alongside compatibility tokens; updating this legend does not rewrite an existing name.

| Token | Means | Why no plain word works |
|---|---|---|
| `ctrudi` | legacy local compatibility token for the Base TruDi profile | Preserve it in existing run identities; do not use it to imply a separate current method |
| `dagger` | routed online DAgger with the Go2 depth policy | The run algorithm is separate from the validated config's profile carrier |
| `trudi-base` | Base TruDi arm; profile metadata selects reverse or forward trajectory KL | Profile is mandatory; no retroactive rename |
| `trudi-action-matching` | future one-policy action-matching student | Oracle PPO action-distance reward; no per-teacher heads/KD |
| `multi-head-kd` | retained MultiTeacherStudent candidate | Candidate only, not the current student path |
| `trudi-student` | legacy planned unified-student token | Preserve historical/planned labels; future action-matching runs use additive arm/profile metadata |
| `moe-teacher` | legacy arm token for the oracle-routed PPO teacher ensemble | Preserve historical/planned labels; it does not imply a learned MoE |
| `dppo` | Diffusion-PPO, the second diffusion-RL arm | Same |
| `lerobot-bc` | LeRobot behavioural cloning | Same |
| `p3o`, `reppo`, `fastsac`, `fasttd3` | the safe/constrained and algorithm-comparison arms | Same |
| `karam-expert` | the four provided specialists | Same |
| `reconnoise` | the v1 memoryless FFS-reconstructor scan error model (`height_scan_noisy`) | Naming the mechanism takes a sentence |
| `stickynoise` | the v2 temporally persistent version (`height_scan_noisy_v2`) | Same |
| `capacity` | a capacity-measurement run | The name marks its operational purpose, not a training method |
| `repair` | a replacement run for a failed or invalid cell | Distinguishes the rerun without changing the original record |
| `resume` | historical purpose marker used on older names | New continuation legs reuse the first leg's name; this token is grammar-only for new runs |
| `warmstart` | a new run initialized from another run's weights | It has a new identity and points to its source run |
| `ablation-<what>` | an ablation, with the changed factor in `<what>` | The suffix names the factor being tested |
| `rough` | the `RandomRough` family, and its pre-rename spelling `RoughOnly` | Reuses the token `configs/eval_benchmark.yaml` already uses for this terrain |
| `g1cmd` | our G1 command and curriculum settings on another robot (Go2 recipe A) | Reader cannot decode "g1cmd" cold; naming the mechanism takes a sentence |
| `depth-privileged` | the terrain suffix of a privileged-critic PPO teacher run (`stairs-depth-privileged`, `rough-depth-privileged`; the KD teacher reads the clean critic row, not the camera) | "privileged" names the teacher's input, not the robot or the terrain; a reader cannot decode the route cold |

Other live name tokens used by launchers are `smoke`, `probe`, `eval`, `brokenenv`,
`ant`, `go2`, `go2-depth`, `nonoise`, `uniformnoise`, and `s<seed>` / `snone`; their meanings are
already apparent or described in the grammar. `go2-depth` marks Go2 depth-policy runs.
`warm` and `abl-…` may still occur in
older launcher inputs, but the current purpose forms are `warmstart` and
`ablation-<what>`. The implementation accepts older explicit `RUN_NAME` values as-is.

The algorithm tokens are anchored to the loader keys in
[`trudi/policy_adapters.py`](../../trudi/policy_adapters.py) (`LOADERS`), and the terrain
tokens to the `terrain:` keys in `configs/eval_benchmark.yaml`. Neither vocabulary is
invented here; this file maps them to name tokens and nothing more.

**Uniformity is the price of the legend.** A legend token must mean the same thing in a run
name, a run-dir name, the register, the inventory CSV, and a launcher banner. A token that
drifts between surfaces is worse than no convention.

### 4.2.1 Immutability and TruDi profile metadata (additive, not retroactive)

Names and run directories are immutable once written. No migration or continuation
renames historical names, directories, checkpoint paths, or evidence references. New
metadata and new-run naming rules are additive only. A legacy directory can keep its
historical basename. Continue it only when its identity is already recorded; if the name
or mapping is missing, do not guess or reconstruct it from directory contents.

Existing `ctrudi` names and evidence identities are immutable compatibility records. New
profiles must add explicit metadata/arm labels rather than rewriting those names:

| New record | Required additive labels | Boundary |
|---|---|---|
| Base TruDi canonical | `algorithm: trudi-base`, `profile: reverse-trajectory-kl` | Current repaired paper-aligned reverse trajectory KL; **SUPERSEDED 2026-08-24:** All seven ranked parity repairs in `docs/reports/2026-08-23-trudi-upstream-parity/README.md` section 3 landed in commits `495c61e` and `e2412e2`. These repairs do not by themselves establish full paper parity. |
| Base TruDi alternate | `algorithm: trudi-base`, `profile: forward-trajectory-kl` | Implemented and locally smoke-verified from the hash-pinned upstream archive launcher path; no campaign training/evaluation |
| Action-matching student | `algorithm: trudi-action-matching`, `profile: reverse-trajectory-kl`, `arm: student` | Future one policy plus training-only oracle-routed PPO action-distance reward; no deployment labels, heads, or KD |
| Candidate A (Ant action-matching candidate, KD λ arm) | `algorithm: trudi-base`, `profile: reverse-trajectory-kl`, `arm: candidate-a` (or `candidate-a-zero-kd`), plus `kd_lambda` | Ant-Flat candidate line (H-E21). Campaign envs set `RUN_ALGO=trudi-base`, never the legacy `ctrudi`; `ctrudi` stays the loader identity (§4.2.2) |
| Retained candidate | `algorithm: multi-head-kd`, `arm: candidate` | Existing `MultiTeacherStudent`; not the current student path |

These labels are profile-aware metadata/arm vocabulary. They do not rename historical
`ctrudi` artifacts or assert exact upstream run provenance.

### 4.2.1.1 Ratified display labels (H-R10/H-R11)

For user-facing figures, tables, and reports, operational tokens translate to ratified display labels:

| Historical / operational token | Ratified display label | Prose form / Convention |
|---|---|---|
| `zero`, `scratch`, `zero-kd`, `T-0`, `G-0` | `Base` | `Base (λ = 0)` |
| `kd`, `guided_kd`, `T-KD`, `G-KD` | `loss` | `teacher loss` |
| `am`, `action_matching`, `T-AM`, `G-AM` | `reward` | `teacher reward` |
| Single arm legend | `{Class} · {arm} · λ={val}` | e.g. `TruDi · reward · λ=1`, `Gaussian · loss · λ=0.01`, `TruDi · Base` |
| Contrast, same class | `{Class}: {arm1} − {arm2}` | e.g. `TruDi: reward − loss`, `Gaussian: loss − Base` |
| Contrast, same arm | `{arm}: {Class1} − {Class2}` | e.g. `loss: TruDi − Gaussian` |


### 4.2.2 Profile-aware operator identity

The compatibility loader identity remains `ctrudi` for both Base TruDi profiles. Profile
selection is the distinguishing field: absent an explicit selection, the operator records
`canonical_reverse_base` / `format_version: 3`; the forward alternate requires explicit
`forward_trajectory_kl_base` / `format_version: 4`. Do not encode the distinction by
renaming historical `ctrudi` runs.

For new records, keep run names, W&B metadata, output roots, and checkpoint payloads
distinct by profile. The minimum shared fields are:

```text
algorithm=trudi-base
profile=<canonical_reverse_base|forward_trajectory_kl_base>
format_version=<3|4>
loader=ctrudi
objective_metric=<reverse_kl|forward_kl_surrogate>
terrain=<family>  task=<task-id>  seed=<seed>
contract_digest=<digest>  parent_commit=<commit>
resolved_config=<path/hash>  checkpoint_sha256=<sha256>
```

Forward records additionally carry the source-lock archive SHA-256 and embedded commit.
Use profile-bearing run/output/checkpoint identities; never pool `reverse_kl` with the
mean-only archive-forward `forward_kl_surrogate`, which is not full mathematical forward
KL. A run-register row stays **NO-SUBMIT — W0d pre-compute gate** until the dry-run,
source-lock, and per-terrain capacity preflight fields are complete.

### 4.3 `brokenenv`, and why only the exception is marked

The T3/T5 difference is the environment configuration: T3 trained against a configuration
missing karam's stable-locomotion reward and init block, with a terrain level ceiling of 5;
T5 trained against the repaired one.

Two shapes were weighed.

**Qualify both**, with `oldenv` and `fixedenv` on every run. Rejected. `oldenv` rots,
because in 2027 the fixed environment is also old, and it puts a token on every future run
that will never vary.

**Mark only the obsolete one**, which is Chris's `superseded` proposal. Adopted in shape,
rejected in wording, for one decisive reason. `superseded` makes the clean name a **moving
pointer**. If a later campaign supersedes T5, T5 takes the marker and `ppo-stairs-s0` now
names a third run, while `run-details.md` cites runs by name. An evidence record cannot have names that
silently change referent. The secondary reason is Chris's own: it needs someone to remember
to go back and edit, which rots.

**What is adopted:** mark only the exception, and pick a marker that can never move.
`brokenenv` applies to T3 and T4 and to nothing else, ever, because the environment defect
was repaired once on 2026-08-14 and the repair is terminal. There is no second value for
this axis to take, so no future run can earn the marker and no name can change referent.
Every run from T5 onward simply has no environment prefix. That is also six to eight
characters shorter, which pays for the more verbose noise tokens.

If `brokenenv` reads as too strong a word for twelve runs the register calls a scratch
control, `oldenv` is a one-token substitution with the same mechanics. I recommend
`brokenenv` anyway. The failure this guards against is someone comparing across the repair,
and a token that understates gets compared.

**Who applies it, and when.** Only the retroactive rename pass of §8.5, once, against a
list of runs that is already closed. No ongoing maintenance action exists.

### 4.4 The confusion-pair test

A grammar is not proved by assertion. Below is every pair a reader could plausibly mix up,
side by side, with the character position where they first differ. The wandb run-list name column
truncates around 28 characters at default width, so a differentiator past character 28 has
failed.

| Pair | Name A | Name B | First differs at | Survives cut |
|---|---|---|---|---|
| T3 vs T5, same cell | `brokenenv.ppo-slopes-reconnoise-s0-job6300995-3` | `ppo-slopes-reconnoise-s0-job6311772-3` | 1 | yes |
| smoke vs its final | `smoke.ctrudi-stairs-uniformnoise-s0-pid300585` | `ctrudi-stairs-uniformnoise-s0-job6362903` | 1 | yes |
| repair rerun vs the cell it replaces | `brokenenv.ppo-rough-reconnoise-s0-job6300995-6` | `repair.ppo-rough-reconnoise-s0-job6311569-0` | 1 | yes |
| C-TruDi s0 vs a T5 PPO cell, same terrain | `ctrudi-waves-uniformnoise-s0-job6362903` | `ppo-waves-reconnoise-s0-job6311772-9` | 1 | yes |
| the student vs a specialist | `trudi-student-mixed-uniformnoise-s0-job6400000` | `ctrudi-rough-uniformnoise-s0-job6362903` | 1 | yes |
| the two runs that actually collided | `brokenenv.ppo-slopes-reconnoise-s2-job6300995-5` | `brokenenv.ppo-rough-reconnoise-s0-job6300995-6` | 15 | yes |
| an Ant run vs a G1 run of the same cell | `ant.ppo-flat-uniformnoise-s0-job6311772-3` | `ppo-flat-uniformnoise-s0-job6311772-3` | 1 | yes |
| Go2 recipe A vs recipe C, same cell | `go2.g1cmd.ppo-stairs-uniformnoise-s0-job6362903` | `go2.ppo-stairs-uniformnoise-s0-job6362903` | 5 | yes |
| headline eval vs noise-free transfer | `eval.ctrudi-stairs-reconnoise-s0-job6373204-3` | `eval.ctrudi-stairs-nonoise-s0-job6373204-9` | 20 | yes |
| seed 0 vs seed 1, same cell | `ppo-stairs-reconnoise-s0-job6311772-0` | `ppo-stairs-reconnoise-s1-job6311772-1` | 24 | yes |

Worst case is character 24; longest name is 47 characters. The seed pair is deliberately
the closest, because two seeds of one cell *are* the same experiment and should look alike.
The run group separates them further by collapsing them into one row (§4.5). The Ant pair
is the one case where name A and name B were identical before the robot axis existed: the
`ant.` prefix is not decoration, it is the only character position where those two runs
differ.

### 4.5 What survives truncation entirely

The name is truncated. Producers must also set a coherent group, job type, and tags; these
fields survive truncation. Build the group from the algorithm, optional profile, terrain,
and noise, and set job type to the algorithm (or `eval` for evaluation). Tags carry the
algorithm, terrain, noise, seed, task, and robot, plus any applicable recipe, campaign,
site, profile, purpose, and environment. A producer must pass these fields to the logging
container/logger, not just compose them in its shell. If the logger supplies an explicit
group, it must follow the same group rule as the environment-derived value.

| Field | Value | Why it works without touching the submodule |
|---|---|---|
| `WANDB_RUN_GROUP` | `<algorithm>-<terrain>-<noise>`; with a profile, `<profile>-<algorithm>-<terrain>-<noise>` | Producer contract; existing historical groups are immutable |
| `WANDB_JOB_TYPE` | the algorithm, or `eval` | Same for every producer |
| `WANDB_TAGS` | `algo:… terrain:… noise:… seed:… task:… robot:…` plus applicable `recipe`, `campaign`, `site`, `profile`, `purpose`, and `env` | Comma-split by W&B; producers must forward the complete set |

On the C-TruDi path `RunLogger` passes `group=` explicitly, An explicit argument beats
the environment (`wandb_init.py:1394-1410`), so the logger now falls back to the
environment when the caller supplies nothing.

Go2 depth sets `RUN_PROFILE=go2-depth` and follows the same group rule:
`go2-depth-ppo-mixed-uniformnoise`, `go2-depth-dagger-mixed-uniformnoise`,
`go2-depth-trudi-base-mixed-uniformnoise`; stairs uses
`go2-depth-ppo-stairs-uniformnoise`. Existing mixed-depth identities such as
`go2.g1cmd.smoke.ppo-mixed-…`
remain historical and unchanged. New mixed and stairs depth runs use
`go2-depth.g1cmd.smoke.` for training and `go2-depth.g1cmd.eval.probe.` for evaluation;
their robot tag is `robot:go2-depth`. Examples:
`go2-depth.g1cmd.smoke.ppo-mixed-uniformnoise-s0-job<id>-0` and
`go2-depth.g1cmd.smoke.trudi-base-stairs-uniformnoise-s0-job<id>-0`. DAgger's learner
identity is `routed_depth_dagger`; `canonical_reverse_base` remains its config profile
carrier.

I dropped the `class:` idea from the tags. The authoritative record class is A4's `class`
column in `run-inventory.csv` ([`W3-mechanism.md` §9.1](../stale/W3-mechanism.md)), and a
second copy in a tag would be a second owner.

---

## 5. Every run type: entity, project, name

Historical/planned snapshot from the original convention. Its proposed
`scaldp-g1` destinations were never authority to move runs; §3.2 now assigns
new live-family runs to `mjlab`. Planned names remain historical examples.

| Run type | Status | Entity | Project | Name |
|---|---|---|---|---|
| T3 PPO scratch control, 12 cells | exists | `chrismitschmiss` after §8 | `scaldp-g1` | `brokenenv.ppo-<terrain>-reconnoise-s<n>-job<id>-<k>` |
| T3 collided pair | exists, `invalid` | as above | `scaldp-g1` | as above; the uid is what separates them |
| T4 C-TruDi, 4 terrains | exists | as above | `scaldp-g1` | `brokenenv.ctrudi-<terrain>-reconnoise-s0-job6304769` |
| T5 corrected PPO, 12 cells | exists | as above | `scaldp-g1` | `ppo-<terrain>-reconnoise-s<n>-job6311772-<k>` |
| T5 node-fault stubs, 5 | exists, dead | as above | `scaldp-g1` | same body, different uid |
| T5 old-contract repairs, 2 | exists | as above | `scaldp-g1` | `repair.ppo-<terrain>-reconnoise-s<n>-job<id>-0` |
| C-TruDi seed 0, `6362903` | running | as above | `scaldp-g1` | `ctrudi-<terrain>-uniformnoise-s0-job6362903` |
| C-TruDi seeds 1-2, `6369146` | PENDING | as above | `scaldp-g1` | `ctrudi-<terrain>-uniformnoise-s<n>-job6369146` |
| T5 12-cell evaluation sweep | 1 cell ran and died | `chrismitschmiss` | `scaldp-eval` | `eval.ppo-<terrain>-reconnoise-s<n>-job<id>-<k>` |
| …its noise-free transfer condition | planned | `chrismitschmiss` | `scaldp-eval` | `eval.ppo-<terrain>-nonoise-s<n>-job<id>-<k>` |
| Action-matching TruDi student (W-3) | future, not measurable | `chrismitschmiss` | `scaldp-g1` | `trudi-action-matching-mixed-uniformnoise-s<n>-job<id>` plus profile/arm metadata |
| Oracle-routed PPO teacher ensemble | planned | `chrismitschmiss` | `scaldp-g1` | `moe-teacher-mixed-uniformnoise-s<n>-job<id>` plus `arm: teacher-ensemble` metadata |
| Multi-head KD candidate | retained candidate | `chrismitschmiss` | `scaldp-g1` | `multi-head-kd-mixed-uniformnoise-s<n>-job<id>` plus `arm: candidate` metadata |
| D-PPO arm | planned | `chrismitschmiss` | `scaldp-g1` | `dppo-<terrain>-uniformnoise-s<n>-job<id>` |
| LeRobot BC arm | planned | `chrismitschmiss` | `scaldp-g1` | `lerobot-bc-<terrain>-uniformnoise-s<n>-job<id>` |
| Learned-router arm (optional, gated) | planned | `chrismitschmiss` | `scaldp-g1` | `ablation-learnedrouter.trudi-student-mixed-uniformnoise-s<n>-job<id>` |
| Any ablation | planned | `chrismitschmiss` | `scaldp-g1` | `ablation-<what>.<algorithm>-…` |
| Smoke, any arm | recurring | `chrismitschmiss` | `scaldp-g1` | `smoke.<algorithm>-…-pid<n>` |
| Capacity ladder probe | recurring | never reaches wandb | none | `capacity.` if it ever does |
| Behaviour probe | planned | `chrismitschmiss` | `scaldp-g1` | `probe.<algorithm>-…` |
| Resumed run | recurring | `chrismitschmiss` | `scaldp-g1` | `resume.<algorithm>-…-job<newid>` |
| Warm-started run (contingent) | planned | `chrismitschmiss` | `scaldp-g1` | `warmstart.<algorithm>-…` |
| Repair rerun of a failed cell | recurring | `chrismitschmiss` | `scaldp-g1` | `repair.<algorithm>-…-job<newid>` |
| Provided karam specialists | exists, **not ours** | `uqerh-kit` | `g1_terrain_specialists` | not renameable; not re-syncable (§7.2) |
| G11 diffusion-policy line | exists | `christopher-gabrian` | `scaldp-dp` | stranded, JUWELS-era (§7.3) |
| REPPO / FastSAC / P3O comparison | exists | `christopher-gabrian` | `safe_rl` | stranded, JUWELS-era (§7.3) |
| New constrained / safe-RL work | reserved | `chrismitschmiss` | `scaldp-safe` | `p3o-<terrain>-uniformnoise-s<n>-job<id>` |

### 5.3 Can one run live in two projects?

Chris asked directly. **Mechanically yes; it is a trap.**

Verified in the client source: `wandb sync` rewrites `pb.run.project` from `--project`
(`wandb/sync/sync.py:92-95`) and the run reaches the server through
`upsertBucket(input: {name: <run_id>, modelName: <project>, entityName: <entity>, …})`
(`internal_api.py`, the `UpsertBucket` mutation). The bucket is keyed on the triple, so
syncing one scratch directory twice with two `--project` values produces **two independent
runs carrying the same run id**.

Three reasons not to:

1. **The run id stops being a unique key.** `run-inventory.csv`'s `wandb` column and every
   id cited in `run-details.md` are keyed on run id. Two copies make an id ambiguous.
2. **Updates hit one copy.** `scripts/backfill_wandb_videos.py:57` resumes by
   `wandb.init(project=…, id=…, resume="must")`. With two copies, a backfill silently
   leaves one stale, and nothing errors.
3. **Storage doubles** for the duplicated set.

**The right answer is one run in one project, chosen correctly.** That is what §3.2 does,
by putting new live-family comparisons into `mjlab`. If a cross-project view is ever
needed, wandb Reports can hold several run sets in one panel grid. That is **unverified
here** and worth a five-minute test before anyone restructures around it.

---

## 6. Wiring: what changed in the launchers

Every change is backward compatible and overridable, the way `VIDEO_INTERVAL` and
`WANDB_ENTITY` already are. `RUN_NAME` still wins over everything.

| File | Change |
|---|---|
| `containers/kit-naming.sh` | **new.** Pure string helpers: `kit_run_uid`, `kit_terrain_slug`, `kit_mode_slug`, `kit_run_name`, `kit_export_wandb_fields`. No site state, so it is usable from an `.sbatch` body and from a workstation. **H-E31 (2026-09-25):** `kit_export_wandb_fields` is the one group rule (`<algorithm>-<terrain>-<noise>`; with a profile, `<profile>-<algorithm>-<terrain>-<noise>`, §4.5) and the tag set (`algo,terrain,noise,seed,task,robot` plus `recipe,campaign,site,profile,purpose` when set). |
| `trudi/kit_naming.py` | **new, H-E31.** The Python twin: same grammar, group rule, tags, plus `parse_name` (the parser the grammar test and `scripts/wandb_name_audit.py` share). Parity-tested against the shell byte for byte. |
| `containers/kit-env.sh` | sources it; adds `RUN_ALGO`, `RUN_PURPOSE`, `RUN_KIND`, `RUN_ENV`, `RUN_SITE=kit` |
| `containers/kisski-env.sh` | sources the same naming helper; KISSKI depth jobs set `RUN_SITE=kisski`; site rides `site:kisski`, outside the name grammar |
| `containers/kit-train.sbatch` | composes the name with `kit_run_name`; `RUN_TAG` still works and lands in the purpose slot |
| `containers/kit-run.sh` | exports `WANDB_RUN_GROUP` / `WANDB_JOB_TYPE` / `WANDB_TAGS` into the container; banner shows the group. The non-campaign `RUN_NAME` continuation selector is the intended replacement for the legacy regex selector (see §6.1); PPO wiring still needs smoke verification. |
| `containers/kit/train.sbatch` | **H-E31:** composes the §4.1 name via `kit_run_name` (the campaign dialect is retired); campaign and cell ride the `campaign:` tag; group/job_type/tags pass into the container explicitly. A per-campaign cell lookup preserves the first name and run directory across legs (§6.1). |
| `scripts/train_trudi_four.sh` | composes the name **per cell** and passes `--run-name`; the profile rides the §4.5 group slot and the `profile:` tag, not the name |
| `scripts/train_trudi_mjlab.py` | new `--run-name`; default is now the §4.1 name via the twin (was the timestamped run-dir string) |
| `scripts/train_trudi_action_matching.py`, `scripts/train_trudi_student.py` | same twin default |
| `scripts/eval_trudi_mjlab.py`, `scripts/eval_ppo_reference.py` | default names are twin-rendered `eval.` §4.1 names; `eval_ppo_reference` moves clip/arm distinctions into a `variant:` tag |
| `scripts/train_ppo_safe_rl_mjlab.py` | `derive_run_name` delegates to the twin (the `-<contract>-` infix is retired; `RUN_CONTRACT` rides config metadata) |
| `scripts/benchmark_cells.py` | `evidence.run_naming: v3` renders through the twin; `v1`/`v2` stay byte-identical for ratified contracts |
| `trudi/telemetry.py` | `RunLogger` group fallback renders the §4.5 rule via the twin (the bare-task-id fallback survives only for task ids with no robot rule) |
| `trudi/runner.py` | media status: `media/clip_attempts` / `media/clip_written` / `media/clip_failed` at each clip boundary (logging-authority.md) |
| `unitree_rl_mjlab/scripts/train.py` | **submodule patch `patches/wandb-name-logdir.patch`:** the log dir is named after the run (uid keeps it unique), so the PPO W&B display name equals the §4.1 name; resume "latest" resolves by mtime |
| `scripts/wandb_name_audit.py` | **new, H-E31.** Read-only §4.1 audit over the live account; `--retag-plan` writes the not-applied tag plan ([docs/current/wandb-name-audit.md](../current/wandb-name-audit.md)) |

### 6.1 Continuing a run

A run's identity is fixed on its first leg: one name, one run directory, and one W&B run
id across every continuation and budget extension. There is no `resume.` rename and no
separate resume flag for the automatic paths.

- **Campaigns (`containers/kit/train.sbatch`):** the first leg records each cell's seed,
  run name, and first Slurm job id in `<LOGS>/<campaign>/runs.tsv`. Later submissions
  resolve the same cell through that table, reuse its name and directory, and resume from
  the highest numeric `model_<T>.pt`. If an existing cell has no numbered checkpoint,
  the launcher refuses to start a fresh run in that directory.
- **Non-campaign PPO (`containers/kit-train.sbatch` → `containers/kit-run.sh`):** the
  intended selector is `RUN_NAME=<exact existing name>`. It replaces the legacy
  `RESUME_RUN` regular-expression lookup; do not use a broad pattern to choose a run.
  This PPO selector and continuation flow are not yet claimed verified: the smoke must
  show it resumes the exact run in place and attaches to the same W&B id. The explicit
  direct `--run-name` argument on TruDi trainer entry points sets the name for a new
  invocation; continuations still need the original identity and directory.
- **Configuration and completion:** TruDi's baseline resolved configuration may change
  only by increasing `training.total_transitions`. Other configuration changes require
  a new `warmstart.` run and a source-run pointer. A completed target resubmitted unchanged
  is refused; a larger target extends the same run. The completion marker records target
  history rather than replacing earlier numbered checkpoints. `model_final.pt` is the
  current completed-target alias, not a resume checkpoint.
- **Checkpoint units:** TruDi `model_<T>.pt` suffixes are transition counts, and the
  shared W&B history axis is transitions. PPO checkpoint suffixes remain iteration
  numbers; PPO history must still advance on the transition-step axis. Never compare a
  PPO iteration suffix to a TruDi transition suffix as if they shared units.
- **Leg history and W&B:** each leg appends a row to `<run_dir>/legs.jsonl` with leg
  number, Slurm job and array task, site, source commit, start/end transition and
  iteration counts, target, terminal state (`complete`, `stopped`, or `failed`), and
  Slurm log path. The same leg list is included in W&B config under `legs`; the run keeps
  its original W&B id and display name.
- **Interrupted leg recovery:** a pending-leg record is recovered only when its owner is
  proven terminated. If the job/process state is inaccessible or ambiguous, recovery
  fails closed; verify termination before explicit recovery. Do not infer how a historical
  run was named or map an unrecorded directory to a run.
- **Stop behavior:** Base TruDi and the action-matching student save a numbered checkpoint
  on stop. PPO has no 60-second save-on-stop behavior: it keeps only its last periodic
  checkpoint. If a first PPO leg stops before any checkpoint exists, a retry starts in
  the same directory and under the same identity; it does not allocate a new name.

PPO continuation wiring and W&B resume behavior still require the planned smoke before
they can be called verified. In particular, do not treat this convention as evidence that
PPO attached to the original W&B run until that smoke passes.

**The collision fix here is a mask, not a repair.** Deriving the uid from Slurm makes it
impossible for two array tasks to compose the same name, but The defect is in mjlab's
run-directory construction, and closing it needs the submodule change proposed in
[`W3-mechanism.md` §4.1](../stale/W3-mechanism.md) (decision A). The submodule is untouched
here by instruction.

**RESOLVED 2026-09-25 (H-E31).** The PPO display-name limitation above is closed:
`patches/wandb-name-logdir.patch` names the run directory after the run (the scheduler
uid keeps it unique), so the display name equals the §4.1 name. Without an explicit run
name the timestamp stays. Resume "latest" resolves by mtime, since §4.1 names do not
sort chronologically.

---


## Where the consolidation plan went

The finished consolidation plan (§7–§8) moved to
[stale/run-naming-consolidation-plan.md](../stale/run-naming-consolidation-plan.md)
on 2026-09-20. Section 6 references its rename pass (§8.5).

## 9. Two things this convention surfaced that it cannot fix

1. **The item-1 comparison halves train on different observation modes.**
   `kit-train.sbatch:39` defaults `TERRAINS` to the `-Noisy` ids; `kit-trudi-train.sbatch:42`
   sets `NOISY=0`, the bare `Unoise` ids, per D25 of 2026-08-18. T5 ran on 2026-08-14, four
   days before that decision. Both sets are in `mjlab` and are meant to be charted together.
   Needs a decision from Chris.
2. **The PPO display name carried mjlab's timestamp prefix** because the submodule was
   byte-for-byte upstream. **Closed 2026-09-25 (H-E31)** by
   `patches/wandb-name-logdir.patch`. §6.

---

## Related

- [`task-mode-axis.md`](task-mode-axis.md) owns which tasks and observation modes exist.
  The `noise` vocabulary here maps onto it
- [`W3-mechanism.md`](../stale/W3-mechanism.md) owns run identity, the `class` label, and
  the D1 to D4 defect analysis. §19 decision D covers the twelve bare-timestamp runs
- `wandb-storage-strategy.md` (deleted 2026-09-18; git history holds it) holds the entity split,
  **superseded by §8**
- [`run-reporting-standard.md`](run-reporting-standard.md) holds the run card, and links
  here for naming
- [`containers/wandb-admin/`](../../containers/wandb-admin/) holds the read-only inventory,
  the guarded prune, and is where a rename pass would live

### Actor-input ablation (2026-10-29)

Proprio-only students on the depth task use the existing `ablation-blind` purpose:
`go2-depth.g1cmd.ablation-blind.trudi-base-mixed-uniformnoise-s1-job123-0`.
The robot/task prefix still describes the depth environment. Python receives
`actor_reads_camera=False` from the resolved contract; the shell twin reads
`RUN_ACTOR_READS_CAMERA=0` from the campaign. Both select this purpose even when
`RUN_PURPOSE=smoke`, so the actor ablation remains visible. Smoke status remains
in campaign metadata. Existing names retain their bytes when the flag is absent.
W&B's resolved config carries `observations.inputs.actor` and `contract.actor_inputs`;
critic and teacher declarations retain their original meaning.
