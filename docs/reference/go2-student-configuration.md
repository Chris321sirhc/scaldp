# Go2 student configuration and action-box provenance

The 38 final/H1a recipes and four mechanics smokes extend
[`configs/trudi/go2_depth_campaign.yaml`](../../configs/trudi/go2_depth_campaign.yaml).
The loader merges [`configs/trudi/shared.yaml`](../../configs/trudi/shared.yaml), then this
Go2 campaign base, then the KD/AM teacher base where applicable, then the leaf. `extends` is source-only and is removed from the resolved
configuration. The leaves keep campaign identity, family selection, policy profile, guidance,
recipe parameters, and intent bindings. The base owns settings shared across final and H1a;
smokes override their mechanics budget and logging cadence.

The recipe matrix, launch rules, and campaign decisions remain in
[Go2 mixed-depth student recipes](go2-depth-mixed-recipes.md).

## Shared campaign settings

The campaign base centralizes these values. Unless linked evidence says otherwise, it preserves
values that were already present in the recipe leaves; moving a value into the base does not
change its provenance.

| Area | Shared value | Provenance / use |
|---|---|---|
| Student observation contract | actor 47, critic 1222, action 12, 50 Hz, observation schema 2, forward scan 961, camera shape `1×58×87` | The actor/camera and critic dimensions are recorded as ratified in the [recipe contract](go2-depth-mixed-recipes.md). The campaign base sets `fwdscan_actor`/388; teacher-free leaves override this with `actor_camera`/5093. |
| Depth sensor | `front_depth`; near/far `0.3/3.0`; FOVy `58°`; latency 7; parent `robot/base_link`; position `[0.35, 0, 0.1]`; quaternion `[0.6472, 0.2848, -0.2848, -0.6472]`; float32 storage | Carried forward from the existing recipe values. The native [depth environment](../../unitree_rl_mjlab/src/tasks/velocity/config/go2/depth_env_cfg.py) owns these settings; its mount constant is labelled `face_clear`, CW-09. Near/far and position are metres; latency is control steps (7 at 50 Hz = 140 ms). The original mount-review rationale is not reproduced here. |
| Camera corruption | normalized Gaussian, mean `0`, std `0.0115470054`; clip `[-0.5, 0.5]` | The native [CW-46-01 comment](../../unitree_rl_mjlab/src/tasks/velocity/config/go2/depth_env_cfg.py) derives the normalized std as `0.02 / sqrt(3)`, matching the RMS of scan uniform noise after its 1/5 scale. Noise precedes clipping and the seven-step delay. |
| Training terrain | 10 rows × 20 columns, seed 0, difficulty `[0,1]`, uniform family allocation, teacher sub-terrains only | The grid and difficulty are in the [ratified recipe contract](go2-depth-mixed-recipes.md). Leaves supply `terrain.families`: all four families for final/smoke and one family for H1a. |
| Training schedule | 150M transitions; rollout 128; 4 epochs; 4096 samples per minibatch (128 minibatches at 4096 envs, 64 at 2048); evaluation and checkpoint cadence 15M; video cadence 0 | The budget and cadence are recorded in the [final recipe contract](go2-depth-mixed-recipes.md). Smoke leaves override transitions to 384, rollout to 8, epochs/minibatches to 1, and checkpoint/evaluation cadence to 128. |
| Evaluation/logging | empty inline evaluation; stairs slice disabled; managed checkpoint grid enabled after training, using `training.checkpoint_interval_transitions`; native evaluation, video, and clips disabled; monitor-current disabled | Grid and intent behavior are described in the [recipe contract](go2-depth-mixed-recipes.md); the managed intent and condition remain leaf-specific. |
| Student model and preflight | depth encoder `php_small_v1`; capacity candidates `[4096, 2048, 1024]`; require rollout and update | The encoder is identified in the recipe contract. The preflight candidates were carried forward from existing leaves; their original rationale is not recorded there. |
| Reward/action settings | action-rate space `tanh`; `diffusion.eta_max_fraction: 0.2`; `diffusion.eta_min: 0.0001` | Carried forward from existing recipe values. Their original rationale is not recorded in the recipe documentation. Guidance-specific blocks remain in leaves. |
| Action bounds | Reference the versioned [`go2-fwdscan-v1` record](../../configs/action-boxes/go2-fwdscan-v1.json). | The YAML base pins its SHA-256 for all 42 final/H1a/smoke recipes, including zero-KD. The record owns measurements, coefficients, cap arrays, and digests. The resolver materializes joints and coefficients before validation. |

## Action-box evidence

The current record uses the four forward-scan PPO experts Chris selected on 2026-10-20,
pinned by the [forward teacher manifest](../../configs/go2_teachers/fwdscan/artifacts.json).
Stairs uses seed 1, slopes seed 2, rough seed 1, and waves seed 0 from KIT array 7822394;
all use `model_5086.pt`. The manifest identifies the original checkpoints and inference bundles.
The record pins its [measurement archive](../../configs/action-boxes/measurements/go2-fwdscan-v1/),
selected expert checkpoints, teacher manifest, native model identity, and derivation source.
Those numeric identities belong in the JSON record; this page does not duplicate their hashes.

The eight compact reports preserve per-joint statistics and identities from 100 episodes per
expert-condition pair, using deterministic, unclipped raw PPO means. They cover `play_headline` and `training_bridge` for stairs, slopes,
rough, and waves. Per-joint p1 and p99 are **measured** in those reports. The pooling rule,
margin, floor, and native `ctrlrange` cap are recorded in the artifact. The optional raw action
NPZ files remain in experiment storage and are not needed to rederive the record from the
archived reports. The compact JSON archive preserves per-joint statistics and provenance; it
does **not** preserve the full action streams. `--save-actions` on the measurement wrapper writes
the full stream separately for analyses that need it.

The record's `b`, `c`, and log determinant are **derived** from pooled p1/p99 and the recorded
box rule. In each joint coordinate, the affine transform is `a = b + c × u`, where `u` is the
normalized action. The record's `joints` array follows the native robot joint-order contract in
[`scaldp.actions.bounds`](../../src/scaldp/actions/bounds.py); its ctrlrange cap comes from
`robot_bounds`. The derivation implementation is
[`scaldp/tooling/teacher_box.py`](../../src/scaldp/tooling/teacher_box.py). The current
coefficients come from eight new forward-teacher rollouts. The historical
[`go2-standard-scan-v1` record](../../configs/action-boxes/go2-standard-scan-v1.json),
its standard teacher manifest and archived measurements remain available for old run identities.

The runtime resolver adds `action_bounds_source` provenance to the resolved configuration.
Checkpoint reconstruction uses those materialized values and does not need to reopen the JSON.
The read-only drift check is
[`scripts/check_go2_action_boxes.py`](../../scripts/check_go2_action_boxes.py). It covers the
38 final/H1a and four smoke leaves, archived measurement hashes, expert linkage, and exact
p1/p99 rederivation.

The measurement wrapper is [`scripts/go2_teacher_demand.py`](../../scripts/go2_teacher_demand.py).
It takes expected observation and action widths from the supplied config. A `-FwdScan` task
requires both `--config` and `--teacher-manifest`. The selected forward experts have
actor/critic widths 388/415; the student keeps actor 47 plus depth and critic 1222.

## Replacing the measured record

Treat each action-box record as immutable. To replace it:

1. Select the already approved teacher identities from the Go2 manifest and choose the
   measurement conditions. Run one process for each expert-condition pair so each compact
   report identifies one task, checkpoint, and condition. For example:

   ```sh
   python scripts/go2_teacher_demand.py \
     --task Unitree-Go2-Stairs-G1Cmd-FwdScan \
     --terrain-key go2_stairs_g1cmd \
     --config configs/trudi/go2/stairs_g1cmd_fwdscan.yaml \
     --teacher-manifest configs/go2_teachers/fwdscan/artifacts.json \
     --condition play_headline \
     --output logs/action-distribution/<campaign>/stairs-play_headline.json
   ```

   Repeat for both recorded conditions and all four families, using the matching task,
   `terrain-key`, and per-family config. Keep the required observation width in that config
   aligned with the manifest teacher. For `-FwdScan`, pass both `--config` and
   `--teacher-manifest`, using the matching `*_g1cmd_fwdscan.yaml` overlay.

2. From a committed source checkout with the native submodule commit pinned, run
   [`scripts/derive_go2_action_box_record.py`](../../scripts/derive_go2_action_box_record.py)
   with the manifest and all eight report paths. The current forward record was derived with:

   ```sh
   python scripts/derive_go2_action_box_record.py \
     --teacher-manifest configs/go2_teachers/fwdscan/artifacts.json \
     --id go2-fwdscan-v1 \
     --output configs/action-boxes/go2-fwdscan-v1.json \
     <eight measurement paths>
   ```

   The command verifies the raw, deterministic, 100-episode, two-condition identities against
   four manifest experts; writes compact summaries and a schema-1 record; checks the exact
   p1/p99 derivation against native Go2 bounds; refuses existing output paths; and prints the
   new record's SHA-256. It does not edit recipes or select experts. The committed checkout is
   required because the record captures the source and native submodule commits for provenance.
   Review the generated record and archived summaries before proceeding.

3. **Only after that artifact review**, update `diffusion.action_bounds.record` and `sha256`
   together in [`go2_depth_campaign.yaml`](../../configs/trudi/go2_depth_campaign.yaml) to the
   reviewed artifact path and printed hash. Then run the read-only
   [`Go2 action-box drift check`](../../scripts/check_go2_action_boxes.py) against the full
   recipe inventory. It must confirm report hashes, expert linkage, and exact p1/p99
   rederivation. Resolve all 42 leaves and compare them with the campaign baseline; only the
   intended box and its provenance may change. If checks fail, restore the previous pin.

4. Keep the previous versioned record and archive available for old run identities. A new
   record is a new provenance version even when its resolved box matches the previous one.

## Checkpoint compatibility and sharing

The checkpoint records the materialized action bounds alongside its resolved config and
`action_bounds_source`. Checkpoint reconstruction uses those explicit values and provenance;
it does not need to reopen the source record. Share the checkpoint with its resolved config.
For reproducibility of the box derivation, share the versioned record and compact measurement
archive too. The compact reports preserve the percentile statistics needed to rederive the coefficients,
but not to replay or inspect every action; the full NPZ streams remain separate experiment
artifacts.

Base and action-matching checkpoints handle a changed box differently:

- **Base TruDi warns and continues.** On resume, [`resume_bounds_note`](../../src/scaldp/actions/bounds.py#L1068)
  compares the checkpoint box with the current config. A mismatch emits a warning; the trainer
  rebuilds the actor under the current config's box and does not restore the checkpoint's box.
  The resumed run therefore continues under the new box. Start a fresh run when results must
  remain comparable under one fixed box.
- **Action matching rejects a box change.** Its hashed shaping contract includes the action
  support. The live-config comparison in
  [`ActionMatchingRunner.load`](../../src/scaldp/runs/action_matching_runner.py#L670) refuses a
  checkpoint whose saved shaping contract differs from the current run's expected contract;
  [`validate_shaping_contract`](../../src/scaldp/config_action_matching.py#L292) checks its
  contents and digest. A different record hash with identical resolved box values does not
  itself change the action support; changed support does.

## Package admission

The package keep-list and computed closure include the shared YAML base, selected JSON
record, its compact measurement archive, the config resolver and the read-only checker.
`cut.py` checks both the extracted source commit and the kept package tree, before adding
teacher weights or publishing a local cut. Run it with the project Python environment;
the checker uses the existing PyYAML dependency. `--dry` validates a local cut without
publishing it. The maintained package branch, recut trigger, and release proof are in the
source repository’s `docs/current/supervisor-package.md` checklist.

`deploy.sh` runs the same checker inside the selected image before generating runtime
receipts or submitting jobs. A missing base, wrong artifact hash, altered report or
mismatched expert set stops deployment. `--dry-run` remains a submission-plan preview;
it does not claim to have run the image's semantic or runtime checks. Source byte receipts
and expert checkpoint hashes remain separate checks, since neither proves that a box
matches the measured expert set.

## Which values came from where

| Category | Values | Meaning |
|---|---|---|
| Measured | Per-joint p1/p99 in the eight archived reports | Observations of frozen expert raw actions under the recorded two-condition protocol. The artifact owns the values and source hashes. |
| Derived | Action-box `b`, `c`, and log determinant | Computed from measured p1/p99, the recorded margin/floor rule, and native ctrlrange caps. These are not measurements. |
| Native contract | Joint order and ctrlrange | Supplied by the Go2 action-coordinate contract and native robot model, linked above. |
| Ratified | 150M transitions, 15M cadence, seeds 0/1/2, 10×20 grid, difficulty `[0,1]`, final observations, and final/H1a matrix | Existing campaign decisions in the [recipe contract](go2-depth-mixed-recipes.md), not outputs of action-box measurement. |
| Inherited | Learner and policy settings from `configs/trudi/shared.yaml` | Shared reverse-KL learner settings. Their presence in `shared.yaml` is established; they are not all Go2-specific ratifications or measurements. |
| Preserved with undocumented origin | The original mount-review rationale, capacity-preflight candidates, action-rate coordinate, and eta values listed above | These values were copied from the existing recipes. Their original rationale is not documented in the available recipe record. |

`shared.yaml` supplies the inherited learner configuration. Its training defaults include seed 0,
Adam, learning rate `0.0003`, max gradient norm `0.5`, gamma `0.99`, GAE lambda `0.95`, Polyak
`1.0`, critic truncation mask enabled, and pre-update normalizer channel deltas. Its general
budget and cadence are 50M transitions, checkpoint every 50M, and evaluation every 5M; the Go2
base overrides those with its campaign budget and cadence. The shared file also supplies rollout
128, 4 epochs, and 128 minibatches, which the Go2 base retains and smoke leaves reduce.

These are **reverse-KL learner settings**, not a generic PPO-default claim. The shared file's
comments trace some trust-region values to the upstream archive configuration and the
[trust-region fidelity repair](../reports/2026-08-23-trust-region-fidelity/README.md). The
shared file is the available source for the other inherited network and diffusion values; where
it gives no origin or rationale, this page does not infer one. See
[`shared.yaml`](../../configs/trudi/shared.yaml) for the full values, including policy-network
and diffusion settings.

## Leaf ownership and nulls

- The 14 final leaves retain their TruDi/Gaussian profile, mixed-family list, KD/AM/zero
  guidance blocks, campaign metadata, and final managed intent. Each arm's lambda and family
  routing remain local to its leaf.
- The 24 H1a leaves retain single-family terrain and routing, family-specific managed intent,
  and the selected-lambda contract. `selected_lambda: null` is intentional until four-terrain
  selection; the KD/AM algorithm lambda is also null in these templates. Zero recipes stay
  teacher-free.
- The four smoke leaves retain their own guidance and policy settings and the 384-transition
  mechanics budget. Their `recipe_parameters.campaign_values.checkpoint_interval_transitions`
  and `selection_protocol` stay null, and `observations_ratified_for_real_run` stays false.
  They inherit the campaign's shared sensor, terrain geometry, and action-box reference.

The shared base also carries `training.target_minibatch_size: 4096` from the two-capacity launch contract ([measurement and admission reference](go2-depth-env-count.md)). Final/H1a runs admit only 4096 or 2048 environments. The four tiny mechanics recipes override the target to `null` for their 16-env
local checks. The external smoke campaign overrides the CLI target to 4096 at
2048/4096 envs, deriving 4/8 minibatches per update. Final/H1a settings are unchanged.

## Forward teacher migration (ratified, 2026-10-20)

Positive KD and AM leaves extend `go2_depth_kd.yaml` and `go2_depth_am.yaml`.
These two bases own the shared teacher input/action fields and the separate
`configs/go2_teachers/fwdscan/artifacts.json` path. Leaves retain their family lists;
H1a still routes only its own family. The campaign base owns `fwdscan_actor`/388.
Zero leaves keep their teacher-free contract and inherit no guidance blocks.
Student actor/camera/critic contracts, budgets and lambdas are unchanged. All leaves
inherit `go2-fwdscan-v1`, measured from the selected forward teachers.

The ratified manifest carries four inference bundles: actor MLP, frozen observation
normalizer and action standard deviation. It records native observation term order
and epsilon 0.01. The immutable box pins those manifest bytes and bundle hashes;
its measurement archive preserves exact p1/p99 rederivation.
The manifest note about pending box readiness records the state when it was frozen
before measurement; the box record now provides that evidence.

The original action-box migration only removed duplicated source text. For every leaf, deep-merging the base and
overlay reproduces the original resolved values, with the action-box record expanding to the
same explicit joint order and coefficients. Historical schema-1/2 smokes and other old recipes
do not extend this file and were not changed.
