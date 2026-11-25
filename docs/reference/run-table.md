# Saved run table

`scaldp.analysis.run_table` builds one pickle containing `runs`, `evals` and
`histories` DataFrames. The inputs stay with their existing owners. The table is
a local analysis cache; commit neither the pickle nor the logs.

### Current published table (v5)

`logs/analysis/run-table-final-h1a-v5/runs.pkl` is the table that the live
results package pins (`planning/reports/final-results-data/` in the hub), with
SHA-256 `8869280605266bbb6cb354ab37cc81e7becfd0fefb4fc942bac9f15adafa0852`.
It is a byte-for-byte copy of the November build: the archived v4 inputs plus
the final November manifest. `PROVENANCE.md` beside it names the source, the
recipe and the merged commits. v5 adds the November Go2 PPO runs to v4: KIT
scan 150M, KISSKI depth 150M and the KIT depth 983M finals. v4 stays at
`logs/analysis/run-table-final-h1a-v4/runs.pkl`; dated reproduce scripts and
reports pin it.

From the scaldp checkout:

```sh
uv sync --extra analysis
uv run --extra analysis python scripts/build_run_table.py \
  --repo-root /path/to/main/scaldp \
  --output /path/to/main/scaldp/logs/analysis/run-table/runs.pkl \
  --teacher-reference /path/to/hub/planning/reports/2026-10-27-teacher-reference \
  --correction-campaign /path/to/hub/planning/reports/2026-10-27-correction-campaign \
  --correction-mirror /path/to/hub/logs/herdr-scratch/runtable-correction-mirror \
  --compare-seed-values /path/to/hub/planning/reports/2026-10-27-results-collection/seed-values.csv
```

`--repo-root` names the main checkout whose logs were harvested, even when the
script runs in a feature worktree. The default inputs are the final KIT/KISSKI
Go2 depth campaign and the KIT forward-scan expert production records. The teacher
reference is optional because its saved attempts currently live in the hub.
`--campaign` adds a harvested runs directory supported by the thesis manifest
owner. `--receipt` adds an exact runtime receipt. `--manifest` adds any explicit
`analysis-runs/v1` cohort, including H1a when harvested; its `thesis_cell` and
`run_table` metadata fill identity fields. Run-table v2 requires explicit non-null
`cohort`, `train_terrain`, `inputs_ablation` and `spawn_regime` metadata on every
run. The CLI refuses a missing value; it never infers one from a run name or fills
a default. Historical pointer rows alone use `not-recorded` for the latter three.
In resolved configs, `terrain_family` records the task factory's base family (e.g.
`mixed` for filtered depth tasks); the effective training terrain is governed by
`terrain.families` or `recipe_parameters.family`.

### November 2026 Go2 PPO replays

From the feature worktree, set `MAIN` to the checkout holding the harvested
`logs/` and `SCRATCH` to a new output directory. Use the exact scan evaluator
source manifest and runtime receipt, and the preserved KISSKI 150M inputs:

```sh
python scripts/manifest_november_ppo.py \
  --repo-root "$MAIN" \
  --scan-runtime "$SCAN_RUNTIME_EVIDENCE" \
  --scan-producers "$SCAN_PRODUCER_MANIFEST" \
  --depth-replay-inputs "$KISSKI_150M_INPUTS" \
  --output "$SCRATCH/november-ppo.json"
python scripts/build_run_table.py \
  --repo-root "$MAIN" \
  --manifest "$SCRATCH/november-ppo.json" \
  --output "$SCRATCH/runs.pkl"
```

The input builder reads producer paths from the inventory and binds saved
replay cells against harvested previews, checkpoint pins and runtime evidence.
The run-table reader verifies the actual saved attempts; it runs no evaluator.
`9242088` used an earlier snapshot of KISSKI's PPO identity sidecar, so use the
exact bytes listed in `inputs/KISSKI-SHA256SUMS`, not the final sidecar.
The training rows still point to the final training harvest. `9232833` binds
only the five KIT scan producers. `9247533` binds the three KIT depth finals
to `model_9999.pt` using the KIT training manifests and saved eval inputs.
KISSKI has no saved final-clock evaluation. Keep the sites as separate
cohorts with repeated seeds.

This command does not publish a supplement or replace a published run table.
Diagnostic, scheduler-only and media receipts stay in the register.

For H1a `--campaign` inputs, the campaign owner reads
`recipe_parameters.scope/family` from `resolved_config.yaml`, cross-checks
`run_identity.json`, and checks the saved
singleton terrain against the native grid condition. It records `cohort=h1a-72`
and the configured `train_terrain`. H1a's `zero`, `kd_selected` and `am_selected`
cells use family-specific labels so the same student/arm/seed on different
terrains never collides. The run basename is not a terrain source. The published
scopes retain this cohort as context; the H1a contrast path selects each family
separately ([results contract](results-pipeline.md#declared-headline-choices-and-h1a-h-r5)).

Campaign actor identity comes from each run's saved resolved contract. Explicit
`observations.inputs.actor` streams are checked against `contract.actor_inputs`
and `actor_reads_camera`; a proprio-only actor is recorded as
`observation_profile=blind`, `inputs_ablation=blind`, `cohort=ablation-blind`.
The `ablation-blind` token follows the run-naming convention. Historical depth
configs deliberately predate these flags; their saved schema-v2 camera contract
retains the original depth/final-42 or depth/h1a-72 identity. Missing or conflicting
actor evidence refuses admission. The input basename never supplies this identity.

The `runs` frame also retains manifest `label` as `label: str`,
`thesis_cell.cell` as `cell: str`, and manifest `gpu` as `gpu: str | None`.
Analysed-cohort rows require non-null `label` and `cell`; context cohorts may
leave them null. These are recorded values, never reconstructed from run names.

Launch provenance and the W&B target are read from each run's own files, never
from its name. `source_commit`, `entry_point`, `campaign`,
`slurm_array` (`<array job>_<array task>`) and `resolved_config_sha256` come
from `provenance.json` (`source_commit` and the config sha fall back to
`run_complete.json`); `site` falls back to `provenance.json` when neither the
manifest nor the local `logs/<site>` layout records one, which fills the H1a
harvests. `wandb_project` comes from `run_complete.json`; `wandb_entity` and
`wandb_url` come from the run's own Slurm log (located beside the recorded
array task id), or `online.json` composes the URL when that log is out of
reach. A null `wandb_url` carries `wandb_url_reason` (offline at run time, no
run id, no reachable log); the other provenance columns are null for pointer
rows and runs that predate the records. `routes_to` is set on
`teacher-reference` rows only: the run's `deployment-spec.yaml` names the
routing manifest and teacher artifacts by path and sha256, and every routed
specialist's recorded training run, seed and checkpoint must match the table's
own rows — the build refuses and names every mismatch otherwise.

`--correction-campaign` names a correction-campaign report directory (layout
`harvest/<site>/<campaign>/<run>/rescore-*/` plus `receipts-<site>/`). For a
final run without a local `rescore-*/`, the grid source declares the run's
harvested re-score grid and `--correction-mirror`, the local root the build
materializes relocation mirrors under (`<mirror>/<site>/<run>/`, hard links to
the run's checkpoints and the harvested producer files, hash-checked on first
creation). The grid reader then overlays the harvested re-score through the
same whole-condition rule as a local one; runs that already carry a local
re-score never bind a harvested one, and both together refuse. The campaign's
runtime receipts join the candidate list, so every harvested cell still binds
the receipt whose sha256 it recorded. TruDi mixed/waves final and checkpoint
cells come from the 2026-10-27 correction campaign this way; the Gaussian runs
keep their local re-score directories.

`--eval-campaign /path/to/hub/planning/reports/2026-10-30-mixed-noslopes`
appends the campaign's harvested `eval-mixed-noslopes` grids to existing student
identities. The option is repeatable; repeating the same path adds no duplicate
sources. Supply its runtime receipt with the existing `--receipt` option. The
deployment plan declares the remote run paths, relocated to the read-only harvest
where checkpoints, configs and producers already coexist. Missing harvests add
no rows. A harvested grid or checkpoint refused by the owner reader contributes
refusal metadata. Its rows carry source `eval-mixed-noslopes`, condition
`mixed-noslopes`, the verified attempt's spawn-rule correction, and the cell's
condition fingerprint. Full-condition sources stay separate. Once the campaign's
expert attempts arrive, they bind to the existing `--teacher-reference` oracle
through the saved-attempt reader, with source `eval-mixed-noslopes/<cell-id>`.
This input never creates training runs or writes into the campaign harvest.
Once a training campaign is ingested through `--campaign` (as the H1a campaign
is), its harvested grids bind like any other identity and no longer need a
skip slug.

`--eval-campaign-skip-slug SLUG` skips a training campaign that has not been
ingested, such as `2026-10-18-go2-depth-h1a`. The option is repeatable. Each
skipped harvested grid records an exclusion in `.inputs.json`; a slug absent
from the deployment plan raises an error. Unskipped harvested grids still
require exactly one existing run.

The CLI writes sibling `.inputs.json` and `.report.json` files. The former records
the generated student manifest; the latter records shapes, source refusals,
manifest-owner exclusions and the optional exact-match check. Each frame also
carries `schema_version`, `inputs`, `refusals` and `input_notes` in `attrs`.

| Frame | Rows and identity |
|---|---|
| `runs` | One explicit run identity. Student/arm/λ/seed and the four v2 identity fields come from the manifest owner, not from parsing its display name. `job_id` uses the completion record's job when present, so a resumed run may name its final leg. Historical inventory paths identify older runs and link to their owner status and details. |
| `evals` | Run × checkpoint transitions × condition × difficulty row × metric. Managed values use the owner's versioned metric keys and units, with valid/requested counts, checkpoint hash, summary path/hash, row weights and condition fingerprint. `correction` is the scoring record's spawn-rule id, or null for an uncorrected cell. Legacy expert records also retain statistic, raw key, source and sample count; their sample count is not relabelled as a validity count. |
| `histories` | Finite logged scalar values with their exact key, original axis, transitions/iteration where known, source hash and source row. The trainer reader owns resume overlap; TensorBoard clocks use the expert production record's declared rollout dimensions. |

For managed evaluations, `evals.condition_fingerprint` holds the adapter
cell's `cell_condition_fingerprint`, computed from the verified attempt identity.
It identifies that checkpoint/condition/difficulty cell, matching the saved
teacher-attempt path and the collection's curve-row provenance. The adapter's
whole-condition fingerprint is not stored in this column.

Managed grid checkpoints pass `read_managed_grid_source`; saved teacher attempts
pass `read_managed_attempt_source`. The grid reader applies verified re-scores as
whole-condition overlays, from a `rescore-*/` beside the grid or from a declared
harvested correction (the `rescore-dir`/`rescore-root` artifact_map keys; see
above). A refused original checkpoint contributes no base rows, and its refusal stays
visible. An independently verified correction can still contribute its complete
scoped conditions when its checkpoint hash matches the base grid declaration.
The table never fills missing conditions from refused base values. An explicit
checkpoint selection changes the requested scope, not the verifier's rules. The
default grid-reader call still requires the full grid.

`evaluation_status` distinguishes verified, partial, refused, no-source and
pointer-only rows. It describes available sources; it is not a training-success
judgment. A null metric mean remains null. Missing telemetry is omitted, never
filled with zero. The table does not pool historical protocols or reinterpret a
legacy return as `task_return_v1`. Keep `source`, `statistic`, protocol and
fingerprint when grouping expert records; clipped and unclipped records are
separate sources.

`final_seed_values(frames)` selects each student's recorded final transitions and
calls the existing declared-row reducer. `--compare-seed-values` requires an exact
match of native `task_return_v1` values, identity, units and valid/requested counts
against the supplied CSV. It does not claim equivalence for other metrics.

Open `notebooks/run_table_quickstart.ipynb` with the analysis environment as its
kernel. It loads the pickle and plots final mixed-condition values per training
seed, restricted to runs carrying the verified spawn correction. Set `SCALDP_RUN_TABLE` to override the pickle path. Only load pickles from a
trusted source: pandas pickle loading executes Python's pickle format.

Authority: [logging keys and units](logging-authority.md),
[run identity](run-naming-convention.md),
[run status](../continuous/run-overview.md),
[historical details](../continuous/run-details.md).

To check an existing cache without repeating the log build:

```sh
uv run --extra analysis python scripts/check_run_table.py \
  logs/analysis/run-table/runs.pkl \
  --seed-values /path/to/hub/planning/reports/2026-10-27-results-collection/seed-values.csv
```

This runs both notebook code cells through ipykernel and requires one Plotly
figure. The committed notebook stays cleared. The CSV check requires every row
in its native-return slice; additional table conditions stay available separately.
