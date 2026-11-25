# Logging authority

Logging v2 governs **every live family**: PPO, Base TruDi, the action-matching
student and Candidate A. The retained multi-head path
`scripts/train_trudi_student.py` → `trudi/student_runner.py` is excluded and keeps
its historical v1 keys. H-E51's evaluation over all ten terrain rows is separate work.

The ratified [standard](../../../planning/research/2026-09-26-logging-standard.md),
its [BJ amendment](../../../archive/planning/handoffs/2026-09-30-BJ-logging-v2-resume.md),
and the [2026-09-30 axes ADR](../../../.agent/decisions.md) own the decisions.
The finite [manifests](../../configs/logging/) and their
[checker](../../src/scaldp/runs/logging_contract.py) specify exact producer key sets and
conditional domains. This page owns meanings, comparability and evidence rules.

## Layers and update keys

L0 is shared by every live family. L1 adds TruDi quantities. L2 adds teacher
quantities while retaining L0 and L1 names and meanings. Evaluation is a sparse
fixed-protocol surface; opt-in diagnostics do not become gates.
New runs emit each quantity once under its v2 name.

| Key | Meaning and aggregation |
|---|---|
| `iteration`, `transitions` | Exact learner iteration and global transitions on every scalar and media row. PPO uses zero-based iteration and `(it+1) × rollout_steps × num_envs × world_size`; TruDi reports its own completed-update clocks. |
| `Train/mean_reward` | Undiscounted **task** return over the rolling last 100 finished training episodes. Student shaped return has its own L2 key. |
| `Train/mean_episode_length` | Length of those same finished episodes. No fabricated values before any episode finishes. |
| `Episode_Reward/*`, `Episode_Termination/*`, `Episode_Metrics/*`, `Metrics/*`, `Curriculum/*` | Environment manager aggregates over rollout steps that publish the term. No TruDi `diag/env/` prefix. |
| `Perf/total_fps`, `Perf/collection_time`, `Perf/learning_time` | Per-update throughput, collection seconds and learner seconds. |
| `Loss/value`, `Loss/surrogate`, `Loss/entropy`, `Loss/learning_rate`, `Policy/mean_std` | PPO's rsl_rl algorithm quantities, unchanged. |
| `trudi/*` | TruDi objective, actor/critic/auxiliary losses, entropy/trust-region duals, term split, critic support and targets, policy entropy decomposition, mean Q and timers. Profile-specific `reverse_kl` or `forward_kl_surrogate` retains its meaning. |
| `trudi/episodes_finished`, `trudi/terminated_fraction` | TruDi rollout completions; conditional on finished episodes. |
| `trudi/eta_min`, `trudi/eta_max`, `trudi/a_min` | Read-only post-update live actor extrema on every TruDi path, including no-KD Base. Measuring them does not invoke or alter a KD guard. Conditional on the actor having a denoising schedule: the Gaussian student arm (H-E70, profile `gaussian_reverse_base`) has no eta and emits none — no fabricated zeros. |
| `trudi/policy_sigma_min`, `trudi/policy_sigma_max` | The Gaussian arm's live actor extrema: per-joint pre-squash sigma of the tanh-Gaussian policy. Present on every Gaussian-arm update, KD on or off; the eta analogue for reading the sigma-vs-entropy-dual interaction. Never emitted by a diffusion actor. |
| `trudi/eta_bound/at_min_fraction`, `trudi/eta_bound/at_max_fraction` | Shares of unclamped (timestep, joint) eta values at or beyond the lower/upper bound; counts when the clamp fires. |
| `trudi/eta_bound/eta_min`, `trudi/eta_bound/eta_max`, `trudi/eta_bound/eta_raw_max` | Bounded eta extrema used by the sampler and the pre-clamp raw maximum. Optional; no fabricated zeros for an actor without this instrumentation. |
| `system/*` | W&B client and hardware telemetry; outside the producer manifest. |

Rolling return windows are process-local, like rsl_rl. They survive an in-process
support restart and start empty in a resumed process. Training returns remain
diagnostic; only the fixed-protocol evaluation gates a verdict. Policy entropy
and return-target support are also diagnostic: matching wire names do not make
different critic representations or algorithm profiles comparable.

## Go2 depth DAgger

The `dagger-depth` v2 [manifest](../../configs/logging/dagger-depth.yaml) extends L0 with
Go2 fields and unbounded actions. Its per-cycle key set is finite: MSE needs valid rows,
teacher metrics need sampled families, and route counts/shares cover all four families.
Raw actions have no saturation key; nominal exceedance uses strict `abs(a)>1`.
DAgger has no in-training evaluator; the smoke records its disabled reason.

## Applied and teacher action metrics

These meanings and their rationale are **control-plane P3 rulings**, not quotations
from Chris. An action emitter's coordinates and bounds must be identified before
its magnitude can be compared.

| Key | Meaning and validity |
|---|---|
| `Episode_Metrics/action_abs_mean` | Mean absolute applied action in normalized manager coordinates **before** term scale and offset, aggregated per episode. |
| `Episode_Metrics/action_saturation` | Fraction of coordinates at or beyond the emitter's resolved support, with inward tolerance `1e-3 × half-range`. TruDi uses its resolved action box; Ant uses control bounds `[-1,1]`; bounded PPO uses finite `clip_actions`. **Unbounded PPO omits it.** |
| `Episode_Metrics/action_nominal_exceedance` | Strict fraction `abs(a) > 1` in normalized applied coordinates. Every live family supports it. Threshold exceedance does not claim clamping. |
| `trudi/teacher/<family>/action_abs_mean` | Literal raw PPO mean magnitude **before teacher-box conversion**. |
| `trudi/teacher/<family>/action_nominal_exceedance` | Strict raw PPO mean exceedance of `abs(a) > 1`, before conversion. No teacher saturation key: raw means have no finite support. |

Teacher metrics use valid oracle routes only, sample-weighted across the rollout.
Unsampled families stay absent. Converted-box rates and projection distances remain
separate: equating them with raw magnitudes or bound saturation would change meaning.

## Teacher variants

| Key or finite family | Meaning |
|---|---|
| `trudi/teacher/task_reward_mean`, `shaped_reward_mean`, `matching_reward_mean` | Rollout task, shaped and matching reward components. |
| `trudi/teacher/task_episode_return_mean`, `shaped_return_mean` | Completed-episode task and shaped return. `Train/mean_reward` always keeps the task return. |
| `trudi/teacher/distance_*`, `matching_penalty_*`, `distance_delta`, `dt`, `lambda_value` | Teacher action distance, penalty quantiles and declared shaping/KD parameters. |
| `trudi/teacher/teacher_raw_*`, `projection_delta_mean`, `student_saturation_fraction` | Raw teacher magnitudes/outside-support rates, converted projection distance and student support occupancy. |
| `trudi/teacher/oracle/share_<family>`, `valid_fraction`, `family_switches` | Oracle collection routing. Valid fraction is valid environment-step samples divided by **all** environment-step samples. |
| `trudi/teacher/family/<family>/*` | Valid sampled family distance, penalty and projection statistics; finite fields are in the student manifest. |
| `trudi/teacher/teacher_queries`, `teacher_query_seconds`, `teacher_query_seconds_per_step` | Teacher collection work. |
| `trudi/teacher/guided_kd/*` | Candidate A's guided-KD diagnostics; original suffixes, configured joint names and timestep suffixes survive. |
| `trudi/teacher/guided_kd/loss_weighted`, `ell_a_active_mean`, `ell_a_unmasked_mean` | Weighted KD objective and active/all-row action-distance terms. |
| `trudi/teacher/guided_kd/valid_fraction`, `active_fraction`, `violating_fraction`, `projection_fraction` | **Minibatch-row** fractions. KD validity differs from collection oracle validity. Projection rate is not projection distance. |
| `trudi/teacher/guided_kd/route/count/<family>`, `route/invalid_rows` | Collection routing counts and invalid rows. Shares and validity use the `oracle/*` rows above. |
| `trudi/teacher/guided_kd/teacher_projection_rate`, `teacher_outside_box_rate`, and their `/<joint>` suffixes; `teacher_abs_ratio_mean/<joint>` | Teacher collection coordinate rates and per-joint ratios. |
| `trudi/teacher/family/<family>/guided_kd/{teacher_projection_rate,teacher_outside_box_rate,active_rows,ell_a_active_mean}` | Candidate family-specific coordinate rates, active row counts and active distances. Rates use valid sampled family coordinates. |
| `trudi/teacher/guided_kd/grad/*`, `dual/*`, `score_sq_error_unweighted_mean`, `ell_a_by_timestep/r<n>`, `score_sq_error_by_timestep/r<n>` | KD gradient norms/clipping, term and layer diagnostics, dual steps and timestep diagnostics. The Candidate manifest expands the finite configured domains. |
| `trudi/teacher/guided_kd/kl_active_mean`, `kl_unmasked_mean`, and `/family/<family>/guided_kd/kl_active_mean` | The Gaussian arm's KD term value (H-E70): the closed-form pre-squash KL(student ‖ routed expert), active rows and all rows. Replaces `ell_a_*` on this arm; no timestep diagnostics exist. The variance leg may be stopped (`guided_distillation.kd_sigma_stopgrad`), which the config records; the KL value stays a proper KL either way. |
| `trudi/teacher/guided_kd/eval_ode/*`, `eval_sde/*` | Candidate ODE teacher-distance and SDE numeric evaluation diagnostics. These are not replacement gate views. |

Candidate `guided_kd/lambda` maps to `trudi/teacher/lambda_value`.
Pre-update eta aliases are suppressed; the common post-update L1 extrema remain.
The [Candidate manifest](../../configs/logging/l2-candidate-a.yaml) records every explicit map.

## Evaluation and comparability

TruDi evaluation defaults on: 100 episodes every 5,000,000 transitions. PPO has no
in-training evaluator in rsl_rl. Its resolved block stamps `eval.enabled: false`
and the reason; explicit `true` fails. PPO fixed-protocol evaluation runs post hoc
through `scripts/eval_ppo_reference.py`.

| Condition | New-run W&B form |
|---|---|
| One scored registry condition or student's own-env evaluation | `eval/<field>` |
| Several registry conditions | `eval/play/<field>`, `eval/bridge/<field>`, `eval/sde/<field>` |
| Student stairs slice | `eval/slice/<field>` |
| Stratified terrain row | `eval/stratified/row_<n>/<field>` |

Registry short names identify conditions. Fingerprints, protocol constants and
condition identity live in W&B config `evaluation_conditions/<short-name>`.
Only matching `condition_fingerprint` values permit an overlay; a missing historical
fingerprint requires explicit condition segmentation. `both_configs` diagnostic
`play/*` and `training/*` remain outside these registry gate views.
New-run `play_headline/*`, `training_bridge/*`, `sde_headline/*`, `evaluation/*`
and `stairs_slice/*` are retired with no dual emission.
`trudi/diag/evaluation_status/{attempts,completed,failed}` carries cumulative
training evaluation outcome counts, including failed/slice evaluation boundaries.
Failure records and config error notes remain on disk; any failed evaluation
invalidates completeness. The old `diag/evaluation_status/*` wire is retired.
Zero-episode rows carry only honest episodes/transitions completeness.
Missing sensors/task fields stay unavailable; neither null nor missing gate values
become fabricated wire zeros. Prefixed evaluation completeness transitions describe
the protocol and do not overwrite top-level training clocks.

## Frozen evaluation records

The on-disk `eval_*.json` contract is frozen. Keep `step`, `seed`, `arm`, `task`,
`wandb_run`, `episode_return_ode_100`, and every existing key. Do not rename, delete, or
retype a historical key. The record is separate from the W&B namespace and remains the
input consumed by `paper-repro/repro/compare.py:53-64`, which reads `eval_*.json` and joins
records by seed and step.

Every new evaluation record must carry a non-null `wandb_run`. It is the join key between a
record, its W&B history, and its run metadata. A disabled or missing W&B run is therefore an
invalid evidence record, not a record with a null placeholder. Historical null records remain
unchanged and receive no backfill.

The repository evidence identifies the writers. The DMC `ours` arm writes
`eval_<transitions>.json` from the record assembled at
`paper-repro/repro/arms/ours.py:240-262`. The reference harvester writes the same schema at
`paper-repro/repro/arms/reference.py:194-215`. The runner writes its native
`evaluation_<transitions>.json` at `trudi/runner.py:804-808`; the comparison adapter
translates it to frozen `eval_<step>.json` at
`paper-repro/repro/arms/ours_runner.py:121-148`, carrying `wandb_run_id` into `wandb_run`.
The runner's report includes that id at `trudi/runner.py:783-800`.

The runner's native report may retain richer keys such as `episodes_detail`; that nested
record is not a scalar W&B metric. The frozen comparison record stays compatible instead of
being expanded in place.

## Media and axes

`video` records env 0 of the live training environment with the training policy.
Default: enabled, 200 frames every 50,000,000 global transitions. The first capture
starts at the first representable environment step at or above that threshold;
there is no step-zero recording.

`media/clip` is the separate modal-tile ODE deployment clip, unperturbed, on by
default every second evaluation. Clean capture removes pushes, foot friction,
encoder bias, base COM and base pose randomization before environment construction.
It keeps `reset_robot_joints`, which on the velocity tasks sets the default standing
pose with zero ranges; without it the Go2 starts at qpos0 and resets every step on
heightfield tiles (H-E153, 2026-10-22). `media/clip_perturbed` opts into the same scene/seed
with training perturbations. Default duration is 10 seconds at 30 fps.
`media/clip_attempts`, `media/clip_written`, `media/clip_failed` sum both variants;
config/status metadata preserves each variant's identity and failure reason.
Zero clip cadence disables capture. Media is descriptive, never a gate.

The §5 amendment of **2026-09-30**, Chris's option C, makes W&B `_step` a monotonic
**emission counter for every family**, PPO included. Writers supply no explicit SDK
step. Every row carries its exact `iteration` and `transitions`; media keeps its
capture's coordinates and publishes in-line as soon as encoding completes.
`define_metric("*", step_metric="transitions")` declares the default chart axis.
Late media may have lower transitions than the preceding emission. The offline
SDK probe showed explicit steps drop late media or overwrite its axes; the emission
counter preserves the rows. Capture sidecars and publication ledgers support resume
deduplication. PPO flushes the recorder before writer shutdown and environment close.

Go2 default-on video is implemented; the C4 Go2 sign-off disables it under H-E44/H-E48.
Those smokes cannot verify Go2 rendering. Video-on KIT calls exclude
`uc3n082,uc3n088` per the node-bound abort finding.

## Logging configuration, checkpoints and diagnostics

[shared.yaml](../../configs/trudi/shared.yaml) owns defaults. Both TruDi trainers
resolve `logging:` and the PPO launcher translates supported settings. Explicit new
logging fields override legacy aliases; explicit CLI settings override the resolved
block. Each run stamps W&B config `logging`, writes `<run_dir>/logging.json`, and
mirrors every logger call to `<run_dir>/metrics.jsonl`. PPO's scalar writer calls
produce separate mirror rows; together their per-update key union is the update
manifest. Media mirror rows contain references, not MP4 binary data. TruDi disk mirrors encode non-finite scalars as JSON `null`, including undefined empty-mask means. W&B payloads and algorithm values remain unchanged.

| Setting | Default |
|---|---|
| `logging.axis` | `transitions`; iteration remains available |
| `train.return_window_episodes` | 100 |
| `eval.enabled`, `interval_transitions`, `episodes` | true, 5,000,000, 100 for TruDi; unsupported/off for PPO |
| `checkpoint.interval_transitions`, `keep_final`, `slim` | 50,000,000, true, true for TruDi |
| `video.enabled`, `interval_transitions`, `length_frames` | true, 50,000,000, 200 |
| `clip.every_n_evaluations`, `perturbed`, `seconds`, `fps` | 2, false, 10, 30 |
| `diagnostics.curriculum_audit`, `diagnostic_value_heads`, `term_grad_norm_every` | false, false, 0 |
| `diagnostics.monitor_current` | disabled; 10,000,000 transitions, population 100 when enabled |

**Base monitoring now defaults off**: logging standard v2 §7, ratified by Chris
on 2026-09-26, sets `monitor_current.enabled: false`; the control plane approved
the C3/P6 implementation. This replaces its
former true default. All live monitor series use `trudi/diag/monitor_current/*`,
including episode posture and source/sampled row populations. No new
`monitor_current/*` dual emission. `scripts/w0i_readout.py` retains those old reads
for historical W0i runs; new-run readouts must use the v2 prefix.
Curriculum audit, value heads and term-gradient diagnostics use `trudi/diag/*`
or the manifest's explicit `trudi/grad_*` names. They remain opt-in and non-gate.
`trudi/diag/critic_truncation_mask_enabled` is a 1/0 policy status flag.
`trudi/diag/critic_truncation_mask_fraction` appears only when the policy is
enabled: excluded rollout rows divided by all rows under the exact loss mask,
including the forced final rollout row. Do not reconstruct it from episode
statistics. Compare only matching mask policy, rollout geometry, truncation
semantics and reporting cadence; it is never a gate or historical backfill.

Checkpoint cadence is independent of evaluation. H-E38 preserves one name, directory
and W&B ID across legs, slim TruDi checkpoints, signal saves and final publication.
PPO translates requested transitions with
`ceil(requested / (rollout_steps × num_envs × world_size))`; its stamp includes
requested transitions, resolved save iterations and represented transitions.
PPO retains its final save and stamps `keep_final`/`slim` as `not_applicable`.
An explicit Candidate A overlay may keep its own 13,107,200-transition cadence.

## What gates a verdict

There are no discretionary substitutions. A verdict requires fixed-protocol completeness,
then reads exactly these metrics:

* `return_mean`
* `return_std`
* `episode_length_mean`
* `episode_length_max`
* `terminated_fraction`
* `velocity_tracking_error_mean`
* `velocity_tracking_error_yaw_mean`
* `fall_rate` when valid for the task contract
* `episode_return_ode_100` for reference-arm parity

`episodes` and the expected versus actual evaluation count are completeness checks. `transitions`
aligns the comparison and verifies the budget. Neither permits replacing a missing gate metric
with a training or diagnostic value. Task-specific fields that cannot be measured are marked
unavailable with their reason. They are never written as zero.

### Gate surfaces

A gate metric is read from a named artifact, and the artifact is part of the citation. Three
surfaces carry gate material and they do not carry the same fields: the frozen comparison
record (`eval_*.json`, consumed by `paper-repro/repro/compare.py`), the runner's native
report (`evaluation_<transitions>.json`), and the W&B series. The frozen schema is frozen:
where a surface spells a metric differently, the mapping below is the mapping, and no key is
renamed to close a gap.

| Gate metric | Frozen record | Runner native report | W&B series |
|---|---|---|---|
| `return_mean` | not present | `return_mean` | `eval/return_mean` (historical `evaluation/return_mean`) |
| `return_std` | not present | `return_std` | `eval/return_std` |
| `episode_length_mean` | `episode_length` (the same per-family mean under the frozen name) | `episode_length_mean` | `eval/episode_length_mean` |
| `episode_length_max` | not present | `episode_length_max` | `eval/episode_length_max` |
| `terminated_fraction` | not present | `terminated_fraction` | `eval/terminated_fraction` |
| `velocity_tracking_error_mean` | not present | `velocity_tracking_error_mean`; `null` when the task defines no twist | `eval/velocity_tracking_error_mean` (absent when the task cannot measure it) |
| `velocity_tracking_error_yaw_mean` | not present | `velocity_tracking_error_yaw_mean`, same null rule | `eval/velocity_tracking_error_yaw_mean` |
| `fall_rate` | not present | `fall_rate`; `null` when the task defines no `fell_over` | `eval/fall_rate` |
| `episode_return_ode_100` | `episode_return_ode_100` (the only gate metric every family's frozen record carries) | not emitted by the runner's own report; the translation at `paper-repro/repro/arms/ours_runner.py` derives it from `return_mean` under the ODE sampler | `eval/episode_return_ode_100` when the arm publishes it |

Completeness fields follow the same rule: `episodes` and `transitions` exist on the native
report and W&B; the frozen record carries `num_episodes` and `step` under its own names.

A verdict states which surfaces it read. For the runner family (G1, Ant-Flat), the seven
non-ODE gates come from the native report and the `eval/` series, and
`episode_return_ode_100` comes from the frozen record. For the DMC families, whose only
comparison artifact is the frozen record, the only decidable gate is
`episode_return_ode_100` beside `episode_length`; the remaining gates are marked unavailable
with the reason "no surface carries this metric for this family". A verdict computed from
`eval_*.json` alone therefore cites exactly the gates that record carries, and never
presents itself as the full gate table.

Every gate verdict cites task, terrain, command distribution, sampler, seed set, episode
count, global transitions, W&B run ID, seed-stratified uncertainty, and the named metric value.
Uncertainty is reported per seed before any aggregate across seeds. The verdict cites the
record and W&B series that supplied each number.

The W-0f incident is diagnostic support, not a universal gate substitution. At iteration 41,
the matched stairs comparison used episode length and distance, then explained the result
with `mean_action_acc`, `joint_pos_limits`, and `action_rate_l2`. The ledger records
episode-length divergence, distance falling from `0.487` to `0.398`, action acceleration
`5.41` versus `1.37`, a 55-fold joint-limit penalty difference, and action-rate values at
`.agent/cluster-run-ledger.md:238-283`. Those fields remain useful diagnostic incident
evidence. Only `episode_length_mean` enters the fixed gate, and only under the fixed protocol.
The BallInCup dead seed likewise earned diagnostic status because `mean_q` was `14.3` versus
`96.8` and `entropy_temperature` sat at its floor, as recorded at
`.agent/cluster-run-ledger.md:203-207`.

## Migration and overlay policy

The publication gate for **new `go2-depth` runs is open**: new Go2 depth stairs
recipes use the `go2-depth` identity and online W&B logging. Their shared setup
uses `kit-launch-common.sh` for account, project and credential forwarding, then
fails before launch if online mode or any required setting is unavailable. This
does not alter the completed mixed-depth smoke receipts: their historical
`go2.g1cmd.*` names and offline capture remain valid and readable. No old run is
renamed, replayed or backfilled.

New runs use v2 names only. Historical W&B histories remain unchanged unless Chris
selects a run for re-keying. That selected-run exception replaces the blanket
“never rename a historical key” rule: W&B cannot rename stored history in place,
so re-keying creates a new run and requires an explicit old → new ID map for the
frozen record's `wandb_run` join (native records use `wandb_run_id`). No re-keying,
project moves or backfill is performed by this implementation lane.
Frozen `eval_*.json` keys and native `evaluation_*.json` schemas stay unchanged.
Historical readers retain old-key support; aliases never create comparability.
Name grammar and truncation-safe metadata remain governed by
[run-naming-convention §4.1/§4.5](run-naming-convention.md).
