# The unified evaluator

One rollout-only evaluator scores any admitted policy on a pinned suite condition and writes
hash-bound records that analysis and the brief read without hand edits. Code lives in
`src/scaldp/eval/`; the entry point is `scripts/eval_policy.py`. The design and its
acceptance gates live in the plan pack, `.agent/plans/eval-framework/`. This page covers how
to run it and what it guarantees.

Results are not on this page. Run outcomes belong to `docs/continuous/`.

## The flow

```
suite (eval/configs/suites/*.yaml)          what the world is: robot, terrain, rows, commands,
        │                                   horizon, scoring reward, metrics, seeds
spec (eval-spec/v1)                         which checkpoints, pinned by sha256, on which
        │                                   conditions; runtime pins (commits, image digest)
preview ── no checkpoint read ──► eval-preview/v1: cells, episodes, task ids, naming
        │
resolve + verify                            world from the suite, never from the policy's
        │                                   training config; actor admission checks hash,
        │                                   schema, normalizer, sampler and action order
rollout                                     exact episode counts, pre-reset terminal capture
        │
<output>/<cell-id>/                         requested-spec.yaml, resolved.json, policy.json,
        │                                   identity.json, episodes.jsonl, summary.json,
        │                                   status.json, naming.json, runtime-verification.json
        ▼
analysis (scripts/run_report.py)  ·  brief (scripts/brief/{extract,render}.py)
```

Each cell is one policy × condition × terrain row. Its id spells that out, for example
`go2-depth-checkpoint-grid--student--stairs--r3--terrain0-command0-sensor0-actor0`.

## Commands

All commands run from the repository root, with
`PYTHONPATH=src:.:unitree_rl_mjlab`.

### Preview: no checkpoint, no simulator

```
python scripts/eval_policy.py --spec SPEC
python scripts/eval_policy.py --spec SPEC --cell CELL_ID
```

The output is `eval-preview/v1` JSON. It lists every cell with its episodes, task id,
pinned checkpoint and source, sampler, the metrics the declared capabilities cannot
serve, and the run name. The uid carries the scored checkpoint point and, for a
stratified cell, its row (`-t150M-r3`); outside a scheduler job its core is `pid<n>`.

### Run

```
python scripts/eval_policy.py [TASK] --operation run --spec SPEC --all \
    --output OUT --runtime-evidence EVIDENCE.json --device cuda:0
```

`run` refuses to start without `--output` and `--runtime-evidence`. The evidence file is
an `eval-runtime-evidence/v1` receipt (apptainer or oci). `TASK` is the scheduler's
positional task. When given, every selected cell must use that task id, or the run
refuses with `positional task contradicts selected evaluation cell`. Select cells with
`--all`, repeated `--cell CELL_ID`, or repeated `--cell-index N`; `--all` conflicts with
the other two.

### Read, compare, publish saved results

```
python scripts/eval_policy.py --operation summary --result OUT/CELL_ID
python scripts/eval_policy.py --operation compare --result OUT/A --result OUT/B \
    --rule scan_depth_native_v1 --output COMPARE_DIR
python scripts/eval_policy.py --operation publish --result OUT/CELL_ID \
    --wandb-project PROJECT --output PUBLISH_DIR
```

`summary` re-verifies every hash before printing. `compare` takes exactly two results and
one named rule (`same_condition_policy_v1`, `scan_depth_native_v1`,
`environment_response_v1`, `inter_robot_command_v1`). It reports each metric's
eligibility separately, so return can be refused while tracking passes. Cross-fingerprint
publication is disabled until the standards amendment
(`.agent/plans/eval-framework/standards-amendment.md`) is ratified. A scan-versus-depth
comparison therefore stays on disk.

### Scheduler export and latest-checkpoint selection

```
python scripts/eval_policy.py --operation export --spec SPEC --all \
    --output OUT --runtime-evidence EVIDENCE.json --campaign SLUG
python scripts/eval_policy.py --operation prepare-latest --source-index INDEX \
    --spec TEMPLATE --policy depth --output PINNED_SPEC
```

`export` prints one encoded `--dispatch` invocation per cell for a launcher. The
purpose comes from the caller (`--purpose` or `RUN_PURPOSE`) and is exported verbatim;
a missing purpose is refused, not defaulted to `smoke`. The campaign slug likewise
resolves from `--campaign` or `RUN_CAMPAIGN`. `naming` refuses an empty campaign
whenever the purpose is set and is not `smoke`, so a `final` dispatch without its
launch-batch campaign cannot start. `prepare-latest` turns a "latest
checkpoint" selection into a fixed spec with sha256 pins, plus a `.selection.json` that
records how it chose.

### Checkpoint grids

A recipe with `managed_checkpoint_grid` scores every regular checkpoint after training,
through `scripts/eval_checkpoint_grid.py` (the depth-recipes lane). It writes
`OUT/grid.json` and `OUT/<transitions>/{spec.yaml,preview.json,producer.json,out/<cell>/}`.
Only a grid whose `grid.json` says `"state": "complete"` is analysable. The launcher
threads `--campaign` (default `RUN_CAMPAIGN`) into every managed run, and each cell's
name carries its real condition, checkpoint point and row
(`go2-depth.g1cmd.eval.smoke.trudi-base-stairs-uniformnoise-s0-job7783281-t384-r3`).

### The legacy CLIs

`scripts/eval_ppo_reference.py`, `scripts/eval_trudi_mjlab.py` and
`scripts/eval_routed_stratified.py` keep their old flags, outputs and identities. Their
results stay reproducible; nothing changes unless `--eval-spec` is on the command line:

```
python scripts/eval_ppo_reference.py [TASK] --eval-spec SPEC [--eval-operation run] \
    [--cell CELL_ID | --cell-index N | --all] [--output OUT] \
    [--runtime-evidence EVIDENCE.json] [--device cuda:0]
```

That branch hands off to the unified evaluator (preview by default). It refuses every
legacy flag by name, because the spec owns world, episodes and policy. Each CLI admits
only its own loader family:

| CLI | Loaders admitted with `--eval-spec` |
|---|---|
| `eval_ppo_reference` | `ppo_rsl_rl`, `ppo_safe_rl`, `go2_depth_ppo`, `go2_depth_privileged_ppo` |
| `eval_trudi_mjlab` | `ctrudi`, `go2_depth_trudi`, `go2_depth_gaussian` |
| `eval_routed_stratified` | `ctrudi`, `oracle_ppo`, `ppo_rsl_rl`, `go2_depth_ppo`, `go2_depth_dagger`, `go2_depth_trudi`, `go2_depth_gaussian` |

New declared benchmarks use `scripts/eval_policy.py` directly. Old campaigns keep the
legacy route until real-environment parity between the two routes is shown.

## Reading results

### Analysis

Declare each grid as a `managed_grid` source in an `analysis-runs/v1` manifest. The
`artifact_map` relocates the paths recorded inside the container (`/workspace/logs`) and
names the runtime receipt:

```json
{"schema_version": "analysis-runs/v1", "runs": [{
  "schema_version": "analysis-run/v1", "id": "depth-smoke-7783281",
  "run_dir": "<copyback>/<campaign>", "label": "TruDi Base depth smoke 7783281",
  "env_profile": "go2_depth_velocity_v2", "policy_profile": "canonical_reverse_base",
  "state": "complete", "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
  "sources": [{"id": "grid", "kind": "managed_grid", "path": "managed-grid",
    "condition": null, "schema": "managed-checkpoint-grid", "axis_mapping": {},
    "artifact_map": {"/workspace/logs": "<copyback>",
                     "runtime-evidence": "<copyback>/kit/<deploy>/runtime-evidence.json"}}]}]}
```

```
python scripts/run_report.py --runs-json RUNS.json \
    --analysis managed_grid_tables --analysis shared_metrics --output-dir OUT
```

The reader verifies every listed cell through `read_verified_attempt` and refuses:

- a grid that is not complete;
- a cell directory the grid does not list, or a listed cell without a directory;
- a cell whose checkpoint hash or transitions disagree with `grid.json`;
- cells from different training runs in one grid;
- a declared `policy_profile` or `task_id` that contradicts the verified policy.

`managed_grid_tables` writes two tables, in JSON and CSV:

- `managed-grid-rows`: one line per checkpoint × cell × metric. Each line carries the mean,
  population SD, trial CI, valid and requested counts, invalid reasons, identity hash and
  condition fingerprint.
- `managed-grid-aggregate`: the declared-row-weight estimate per checkpoint × condition. A
  missing row or a null row mean refuses the line with a reason; nothing is renormalized.

`shared_metrics` plots the same metrics for every run that shares a managed condition
fingerprint. The fingerprint hashes the cell identity without its cell and policy parts,
so the world, sensor, seeds, rows and runtime must all match before two runs share an axis.

Managed metrics keep their evaluator names: `task_return_v1`, `survived_to_horizon_v1`,
`survival_seconds_v1`, `fall_v1`, `tracking_xy_v1`, `tracking_yaw_v1` and
`travel_v1/<field>`. The travel fields are `path_length`, `displacement`, `straightness`,
`commanded_path`, `path_efficiency`, `displacement_efficiency`, `command_progress` and
`command_progress_efficiency`. None of them maps onto a legacy name such as `return` or
`path_efficiency`, so old and new records never pool.

### Brief

```
python scripts/brief/extract.py --managed-runs RUNS.json --out brief-data.json
python scripts/brief/render.py brief-data.json --out BRIEF_DIR
```

`--managed-runs` adds a "Managed evaluation" section: one table per condition at each
run's final grid checkpoint, plus a per-row table with trial CIs. It combines with the
existing `--train-campaign`/`--eval-campaign` inputs and also works alone.

## What the numbers mean

- **Episodes.** Every cell runs all of its requested episodes; summaries use all of them.
  A null ratio (for example `commanded_path_below_floor`) lowers that metric's valid count
  and keeps its reason.
- **Uncertainty.** `trial_ci_95` is a fixed-seed episode bootstrap. It is trial
  uncertainty, not training-seed robustness. With several training seeds, resample at the
  seed level.
- **`fall_v1`** counts only the fall predicate. On Go2, `illegal_contact` ends episodes
  without counting as a fall, so read it next to `survival_v1`.
- **55.0** is historical mixed-grid oracle evidence, not a native baseline. The
  evaluator does not replace any published number, source path, W&B join or gate threshold.

## Support

| Loader | Observation | Runtime-verified on KIT |
|---|---|---|
| `ppo_rsl_rl` | scan | native stairs pair 7551597 |
| `go2_depth_ppo` | depth | native smoke 7549973, pair 7551597 |
| `go2_depth_trudi` | depth | checkpoint grid 7783281 |
| `go2_depth_gaussian` | depth | checkpoint grid 7783282 |
| `go2_depth_privileged_ppo` | depth-privileged | CPU managed eval only |
| `go2_depth_dagger`, `ctrudi`, `ppo_safe_rl`, `oracle_ppo`, LeRobot server | — | not yet |

An implemented adapter is not a verified capability. The full matrix, with protocol and
open defects, is in the EF7 review (`logs/herdr-scratch/ef-finish/EF7-review.md`, copied
to the main checkout at close).

## Training preflight

Managed training recipes declare `eval_preflight` (suite, conditions, actor family,
observation profile, robot, rate, input schema). `src/scaldp/eval/preflight.py` checks the
declaration before any optimizer update or W&B start, then checks the constructed actor,
and writes `eval_preflight.json` (`training-preflight/v1`) into the run directory. A resume
keeps its identity and clocks. The hooks live in the managed launch paths
(`src/scaldp/runs/launch_base.py`, `launch_action_matching.py`, `lambda_sweep.py`).
