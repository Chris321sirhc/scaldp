# Go2 mixed-depth student recipes

These recipes implement Chris's 2026-10-16 decisions for H-E110/H-E91. Their common Go2
settings and action-box provenance are documented in [Go2 student configuration](go2-student-configuration.md). They target
`Unitree-Go2-Rough-G1Cmd-Depth`: stairs, slopes, rough and waves on the ratified
10×20 grid, terrain seed 0, difficulty [0,1], uniform family allocation and
teacher sub-terrains only.

## Cells and parameters

`configs/trudi/final_go2_depth_mixed_{trudi,gaussian}_<cell>.yaml` provides seven
cells per student. Both use the shared `php_small_v1` depth encoder.

| Cell suffix | Guidance | Weight |
|---|---|---:|
| `zero_kd` | Teacher-free baseline shared by KD and AM | 0 |
| `kd1`, `kd2`, `kd3` | Guided KD in the actor loss | 0.005, 0.01, 0.02 |
| `am1`, `am2`, `am3` | Huber action matching in reward | 0.1, 1, 10 |

Every final cell requests 150,000,000 transitions. Three seeds per cell gives
42 runs with seeds 0, 1, 2 in every cell. D7.3 selects each arm's lambda by the highest
seed-IQM of final native return on headline mixed. When confidence intervals
overlap, the smaller lambda wins. Show all three values and label the headline
"selected on the same seeds"; there is no fresh-seed confirmation. Final overlays
inherit the shared training settings: rollout 128, epochs 4, minibatches 128. Four
separate `smoke_go2_depth_mixed_{trudi,gaussian}_{kd,am}.yaml` overlays use 16 environments,
rollout 8, epochs 1, minibatches 1 and 384 transitions (three updates) for the
16-env local mechanics check. The external smoke campaign at 2048/4096 passes
`--target-minibatch-size 4096`, deriving 4/8 minibatches per update while retaining
three updates. This matches the ratified final/H1a minibatch size; it avoids the
32K-sample gradient-diagnostic graph that exhausted a 94 GB H100 in `7848229_0`.

`scripts/select_lambda.py <copied-back campaign dir>` computes the D7.3 selection. It
reads the design from the campaign env and recipes, then scores every run through the
verified `managed_grid` reader. Per student and arm it prints each lambda's seed values,
`seed-iqm/v1` IQM and 95% seed-bootstrap CI, then the selected lambda and the
`H1A_*_LAMBDA=` line for H1a. Precisely: the best lambda has the highest IQM, and the
smallest lambda whose CI overlaps the best one's CI wins. It refuses, listing every
problem, when a cell is missing or duplicated, a run is unfinished or outside the
design, or the last grid checkpoint is not the final one. It also refuses when the
final checkpoint lacks a complete mixed `task_return_v1`. `--proof` admits the smoke
recipes for mechanics checks and comments out the H1a line.
Code: `src/scaldp/analysis/lambda_selection.py`.

Final recipes set `training.checkpoint_interval_transitions: 15000000` and the
same campaign parameter: ten nominal points per 150M run. The launcher checks that
the intervals agree and the run seed belongs to the ratified set 0, 1, 2. Chris
ratified observations for all 42 final runs: actor proprio 47 plus one camera
frame 1×58×87 through `php_small_v1`, no history window; critic 1222; the four
routed forward-scan experts consume the noisy 388-input forward-scan teacher group. Final overlays use
`recipe_parameters.scope: campaign` and set the observation ratification flag.
All final scientific fields are set. The shared zero baseline remains teacher-free.
Campaign launch still requires passing KIT smokes and the reviewed lane merge.

## Teacher and reward contracts

KD and AM use the four forward-scan PPO experts pinned in
`configs/go2_teachers/fwdscan/artifacts.json`, which `configs/trudi/go2_depth_kd.yaml`
loads as `guided_distillation.teacher.manifest`. Each retains its own learned normalization
and checkpoint hash. `contract.teacher_kind: scan_actor` and
`observation_dim: 388` describe this teacher input explicitly. The student
still receives only the packed proprio/camera transport (5093 values).

The environment copies the registered Go2 scan task's actor observation recipe to
a separate `teacher_scan` group using `configure_scan_teacher_input`. KD, AM and
managed diagnostics use one `ScanTeacherObservation` provider. It admits the actual
term order, manager recipe and terrain-scan sensor against the native noisy scan
actor. Its signature matches all four frozen experts. It never slices the clean
critic or feeds the depth camera to a scan MLP.

`runtime.diagnostic_teacher_observation()` returns `(signature, tensor)` where the
tensor is finite float32 `[B,388]` on the simulator device. Reset and step refresh
the cache from the returned manager observation. Each read returns the immutable
signature and an owned tensor copy; it neither recomputes observations nor draws
noise. All four experts receive the same cached realization at a state. The scan group's corruption is independent of
the depth actor's corruption: angular velocity ±0.2, gravity ±0.05, joint position
±0.01, joint velocity ±1.5 and height scan ±0.1, all additive uniform noise followed
by the native clipping/scaling pipeline. No read changes the simulator RNG state.

The new final suite explicitly opts in with
`observation_profiles.depth.diagnostic_teacher: scan_actor`; all four managed
intents pin its updated SHA-256. The teacher group appears in the recorded manager
facts, while the deployed student still consumes actor[47] and camera[1,58,87].
Historical suites without that field retain their previous construction and RNG
behavior. Enabling the group consumes the normal manager noise draws on each
observation refresh; it does not promise old depth-only seed trajectories.

Oracle labels select an expert in canonical family order. Validity stays separate:
invalid rows receive neither a KD learning term nor an AM penalty. PPO targets are
raw 12-D action means. The gate checks hashes, input widths, joint order, scale and
offset against the live action manager. AM clamps the teacher mean to the student's
union box and uses post-tanh/pre-action-scale coordinates:

`r_shaped = r_task − lambda × dt × normalized_Huber_distance`.

AM creates no KD loss. Gaussian AM reuses the Gaussian Base learner and preserves
the AM objective/shaping digest in checkpoints and evaluator descriptions.

The manifest, teacher observation kind/dimension and action contract are explicit
fields shared by all cells. Forward-extended-scan PPO successors can use the same
recipe shape. Their artifacts, registered input contract and observation-kind
adapter still need validation when they exist; this lane supplies no such teachers.

## Managed suite and checkpoint grid

`eval/configs/suites/go2-depth-final-v1.yaml` owns the final exposure. `mixed` is the
headline condition; `stairs`, `slopes`, `rough`, `waves` rebuild isolated family
subsets. Every condition uses rows 0/3/6/9, 200 episodes per row, 1000 steps, fixed seeds 0,
equal row weights and native task return. The mixed grid gives each family equal
column/exposure weight. The four new mixed intents pin the exact suite hash for
TruDi/Gaussian and their AM variants.

Every recipe declares `managed_checkpoint_grid` with condition `mixed` and its
matching intent. Final recipes also declare `final_suite: true`. Training saves
numbered checkpoints at 15M, 30M, ..., 150M nominal transitions.
After training, `scripts/eval_checkpoint_grid.py` scores every grid point through
the managed evaluator. It uses the pinned suite unchanged, refuses missing points,
verifies runtime receipts, and requires complete native-return samples. It records
requested cadence and actual checkpoint clocks in `grid.json`. Requested points
round up to completed rollouts, as the trainer does; the final completed rollout
is included. An interval shorter than one rollout is refused.

```sh
python scripts/eval_checkpoint_grid.py \
  --run-dir <run-directory> --output <new-grid-output> \
  --parent-commit <deployed-commit> --env-commit <native-commit> \
  --image-digest <verified-OCI-digest> \
  --runtime-evidence <verified-runtime-receipt> --device cuda:0
```

`--preview` checks declarations without scoring. Final recipes automatically add
all four isolated-family conditions at the final checkpoint. Intermediate points
score mixed only; an explicit full-suite request for one is refused. `--final-suite`
keeps the same final-only opt-in for smoke recipes. A training completion marker
does not establish managed-grid completion: that evidence is `grid.json` plus
the evaluator's per-cell artifacts. Native in-training evaluation is explicitly
disabled in these overlays; its completion count is zero. W&B L0/L1/L2 meanings
remain those in [logging authority](logging-authority.md). AM publishes as
`trudi-action-matching`; KD and zero-KD publish as `trudi-base`.

## Preserved evidence and remaining work

Use explicit YAMLs through `scripts/train.py` for these cells. The legacy generic
family descriptor still refuses mixed-depth guided KD and describes the native
AM teacher input. Its dynamic registry callsites pin the whole resolver AST;
refreshing that descriptor needs a separate review. The proposed diff is preserved
in the lane scratch report. Config admission and both actual launchers are verified
independently of that navigation descriptor.

The schema-1/2 historical smoke YAMLs and `go2-terrain-transfer-v1.yaml` retain their
original bytes and hashes. Fresh-training tests now exercise the new recipes and
assert that historical recipes stay refused.

## H1a reduced single-terrain recipes

`configs/trudi/h1a_go2_depth_<family>_<student>_<cell>.yaml` provides 24 recipes:
stairs/slopes/rough/waves × trudi/gaussian × zero/kd_selected/am_selected. Seeds
0,1,2 give 72 planned runs. Each uses 150M transitions and the 15M checkpoint grid,
the same PHP single-frame actor 47 + camera 1×58×87, critic 1222, and action support
as the four-terrain recipes. Zero is teacher-free. KD and AM route only the
family's own forward-scan expert (388 actor inputs; `configs/go2_teachers/fwdscan/artifacts.json`,
`teacher.families` in each H1a recipe). The disagreement panel evaluates all four
forward-scan experts (`docs/reference/expert-disagreement-panels.md`).

| Family | Existing task used | Dedicated single-family depth registration |
|---|---|---|
| stairs | Unitree-Go2-Stairs-G1Cmd-Depth | Exists |
| slopes | Unitree-Go2-Rough-G1Cmd-Depth, explicit slopes-only terrain | Missing |
| rough | Unitree-Go2-Rough-G1Cmd-Depth, explicit rough-only terrain | Missing |
| waves | Unitree-Go2-Rough-G1Cmd-Depth, explicit waves-only terrain | Missing |

The three fallbacks reuse the existing depth factory and generate only the named
family's teacher sub-terrains on the declared 10×20 grid. They are single-family
training worlds, not evaluation slices of a mixed training world. No task IDs were
added. H1a-scoped admission permits singleton geometry and routing; ordinary mixed
recipes still require at least two families. The stairs recipe also declares its
family/grid explicitly while retaining the existing stairs task ID. Run names and
default W&B groups use the actual family rather than the reused task's mixed slug.

KD/AM templates intentionally refuse loading and launch until
`recipe_parameters.campaign_values.selected_lambda` is supplied. Its value must be
the D7.3 four-terrain selection for that student and guidance arm, shared across
the four H1a families. KD accepts 0.005/0.01/0.02; AM accepts 0.1/1/10. The algorithm
block's raw `lambda: null` is bound to that required parameter by the loader. No
positive placeholder or per-family lambda search is implied. The eight zero
recipes need no selected weight. Tests supply explicitly synthetic weights in
temporary copies; those choices never enter the product templates.

Eight new managed intents pin the unchanged final suite and include the family's
condition plus mixed. Each grid point scores the family's condition. Only the
final checkpoint adds mixed transfer through `final_transfer_conditions: [mixed]`.
Rows 0/3/6/9, 200 episodes/row, 1000 steps, fixed suite seeds and native return remain
unchanged. Unlike the four-terrain final grid, H1a does not score the other three
families. Optional transfer can be disabled by clearing that list.

Run these recipes through the existing explicit-YAML Base or action-matching
launcher after the four-terrain campaign has selected its weights and its KIT
smokes/merge are accepted. These files authorize no H1a submission in this lane.
Config, source-interface, terrain-factory and frozen-expert checks are CPU tests;
there is no H1a trained checkpoint, learning result or cluster acceptance here.
