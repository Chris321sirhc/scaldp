# `scripts/` — index

142 tracked script files: 90 at the top level, plus `viewers/` (11), `retired/` (19),
`tools/` (7), `probes/` (6), `experimental/` (5) and `brief/` (4). Counts exclude the
three `README.md` files (145 tracked files under `scripts/` in all). This file exists
so a human can find the right one without grepping. It is an **index only**: it records what each script does and
where it lives; use/repurpose/retire verdicts are not made here (that assessment is
[`docs/stale/A7-infrastructure-doc-triage.md`](../docs/stale/A7-infrastructure-doc-triage.md),
under the specification hold).

Run status and results are **not** here. They live in the Run Register
([`docs/continuous/run-overview.md`](../docs/continuous/run-overview.md)) with the
evidence tier in [`run-details.md`](../docs/continuous/run-details.md). Cluster launch
recipes are [`docs/current/deploy.md`](../docs/current/deploy.md); local `make` targets
are `containers/Makefile` and do not apply on the cluster.

## Start here

| I want to… | Use |
|---|---|
| Replay any local checkpoint in Viser | `view.py --family <trudi\|ppo\|stairs\|slopes\|rough\|waves\|…>` |
| Pull cluster run artifacts to the workstation | `sync_runs.sh rsl_rl` |
| Check that a run really has metrics *and* video in wandb | `verify_wandb_evidence.py` |
| Regenerate the run inventory | `gen_run_inventory.py` (worktrees: `--logs-root <main>/logs`) |
| Validate the agent catalogue after editing `.agent/` | `check_agent_catalogue.sh` |
| Check the docs layout after moving, renaming, or retiring anything under `docs/` or `logs/` | `check_doc_layout.sh` (ten checks from the 2026-09-20 layout ADR; reads the hub's `.qmd/index.yml`, never writes it) |
| Check campaign and results-tree slugs after adding or renaming a campaign, overlay or report bundle | `check_campaign_slug.sh` (worktrees: `LOGS_ROOT=<main>/logs`; four checks: date-first slugs, campaign→overlay links, §1a report/analysis pairing, `logs/kit` listing) |

### Select a run-table ID or compare a pair

Use a trusted local results pickle (`run-table/v2`); never load untrusted pickles.
`--run-table` overrides the existing `SCALDP_RUN_TABLE` environment variable:

```bash
python scripts/view.py --run-id "$RUN_ID" --run-table logs/analysis/run-table-final-h1a-v5/runs.pkl
export SCALDP_RUN_TABLE=logs/analysis/run-table-final-h1a-v5/runs.pkl
python scripts/view.py --pair "$DEPTH_ID" "$BLIND_ID" --port 8100 --all-terrains --terrain-family stairs --terrain-row 9
```

IDs match the table's `runs.run_id` exactly, not its W&B ID. Unknown and duplicate
IDs fail before simulation. The selected row supplies only `run_dir`; checkpoint
records still determine task, policy and inputs. Relative directories resolve from
the working directory. Existing `--run`, `--checkpoint`, `--wandb-run` and legacy
`--family` routes remain available.

Pair mode starts independent viewers at `http://localhost:8100` and
`http://localhost:8101` in the example. Open them in adjacent browser windows.
Both receive the same terrain, row, sampler and command flags; each displays its
own source. Closing either viewer or interrupting the parent stops only that
pair's processes. Pair mode uses twice the simulation resources; use a single
`--run-id` on constrained hardware. `--describe` and `--headless-steps` also work
with pairs and wait for both children.

### Run-driven camera display

`view.py --run <directory>` shows **Consumed depth (noisy/delayed)** only
when the loaded actor adapter reads a camera input. Blind and privileged-only
actors hide that panel even on depth tasks: an environment camera is not evidence
that the policy consumes it. `--headless-steps N` reports the same decision as
`camera_panel` in its JSON output.

### Routed TruDi playback

Run a Go2 mixed-grid Base or Candidate A checkpoint with
`python scripts/view.py --family trudi --task Unitree-Go2-Rough-G1Cmd --ckpt <path>`
inside the sim image. The viewer rebuilds the routed grid from the checkpoint's
`resolved_config` through the trainer/evaluator's builder: rows, columns, seed,
family allocation and teacher sub-terrain filtering stay intact. It disables
terrain-level promotion without disabling the generator's family-per-column layout.
`--hold-command` still applies before environment construction.

Routed playback rejects `--terrain-level` and `--monitor-current-json`: narrowing
rows would change the checkpoint grid. It also ignores adjacent monitor reports.
Non-routed TruDi retains CLI row selection and monitor-based difficulty narrowing.

Routed playback picks the reset tile in the panel. **Reset family** (`random`,
`stairs`, `slopes`, `rough`, `waves`) resolves to columns through the checkpoint's
column map, and **Reset row** takes `random` or 0–9. Both default to `random`, so
every Reset lands on a new tile. The viewer also resets once at startup. Without
this, mjlab pins the viewer's single env to column 0 (stairs) and rows 0–2. The
readout under the controls shows the row, column, family, sub-terrain and root
position after each reset. A fall or timeout respawns on the current tile; only
the Reset button draws a new one. The mechanism lives in
`src/scaldp/playback/tiles.py`; `scripts/viewers/tiles.py` is its kept command
alias. Non-routed TruDi and the PPO routes don't get the control: their play envs build
without a family-per-column grid.

The TruDi panel's **Sampler** dropdown starts at `ode`. Select `sde` to use
stochastic diffusion sampling, or switch back to `ode`. A change takes effect on
the next policy call; it does not replace or reseed the deployment generator.
The selected-mode readout follows the dropdown. SDE adds transition noise, so
switching modes does not imply identical actions or preserve the generator's state.

### Robot-aware PPO specialists

Inside the sim image, `python scripts/view.py --family rough --robot go2` selects
the Go2 rough expert (`Unitree-Go2-RandomRough-G1Cmd`) from its manifest and verifies
the checkpoint SHA-256. The same selector works for `stairs`, `slopes` and `waves`.
Without `--robot` or a task, specialist aliases still select G1. An explicit `--task`
infers the robot; a conflicting `--robot` fails instead of selecting another expert.

From the host, `python scripts/view.py --family rsl --alias waves-spec --robot go2`
launches the custom PPO route in the sim container; add `--dry-run` to inspect it.
`--robot` applies only to PPO and RSL `*-spec` routes, not navigation, MoE or DP.
Keep verified artifacts at the manifest paths under `artifacts/`; worktrees may use
an ignored `artifacts` symlink to the main checkout's local artifact directory.

## Entry points

The programs a human types or a Slurm launcher calls. The campaign-shaped ones run
through `containers/kit/submit.sh <slug> train|eval|verify`; launch recipes live in
[`docs/current/deploy.md`](../docs/current/deploy.md).

### Training

| Script | Purpose |
|---|---|
| `train_trudi_mjlab.py` | Train a Base TruDi per-terrain policy in mjlab (the campaign trainer) |
| `train_trudi_action_matching.py` | Train the action-matching student: one canonical-reverse policy, oracle-routed PPO teacher action-distance reward |
| `train_trudi_student.py` | Train the retained multi-head KD candidate on the mixed-family grid under oracle routing |
| `train_trudi_four.sh` | Drive all four Base TruDi terrains locally; capacity is probed per task, not once for Stairs |
| `train_ppo_safe_rl_mjlab.py` | Train/resume an mjlab G1 task with **unconstrained** PPO on safe_rl's runner |
| `train_safe_mjlab.py` | Train G1 mjlab tasks with safe_rl's constrained algorithms (P3O, PPOL_PID, CUP…) |
| `train_nav_stage1_smoke.sh` / `train_nav_stage2_smoke.sh` | Nav retired 2026-10-14 (Chris, refactor triage G1-09); kept bannered as `scripts/retired/train_nav_stage1_smoke.sh` / `scripts/retired/train_nav_stage2_smoke.sh` |

### Evaluation

| Script | Purpose |
|---|---|
| `eval_trudi_mjlab.py` | Evaluate a Base TruDi mjlab checkpoint |
| `eval_ppo_reference.py` | Evaluate a frozen PPO teacher under the Base TruDi evaluation protocol |
| `eval_dp.py` / `eval_dp.sh` | Closed-loop eval for the G11 DiffusionPolicy |
| `eval_dp_openloop.py` | Open-loop action-reproduction eval |
| `eval_loco_dp.py` | Paired evaluator for expert/offline/corrected DP policies |
| `retired/eval_nav_stage1.py` | Nav retired 2026-10-14 (G3-07); was the paired evaluator for teacher/offline/corrected policies |
| `retired/eval_nav_stage2.py` | Nav retired 2026-10-14 (G3-08); was the paired evaluator against Stage 1 and the composite teacher |

### Collection and the DP/G11 producers

Runs in the isolated `containers/lerobot/` image; the two-container split is binding.
The LeRobot BC comparison is a thesis arm, not dead code — its KIT launchers are a
parked node (see `06-code.md`'s Deferred table).

| Script | Purpose |
|---|---|
| `collect_expert.py` | Expert-half depth recorder, sim side |
| `collect_loco_correction.py` | Collect one privileged-correction round for the P3.2 locomotion DP |
| `retired/collect_nav_correction.py` | Nav retired 2026-10-14 (G4-03); collected one privileged-correction round for Stage 1 |
| `retired/collect_nav_stage2.py` | Nav retired 2026-10-14 (G4-04); collected synchronized 50 Hz Stage-2 offline or correction episodes |
| `assemble_lerobot.py` | Assemble per-episode `.npz` dumps into LeRobotDataset(s) |
| `assemble_loco_correction.py` | Build the balanced P3.2 offline+correction fine-tuning view |
| `retired/assemble_nav_correction.py` | Nav retired 2026-10-14 (G4-06); built the balanced Stage-1 offline+correction view |
| `retired/assemble_nav_stage2_correction.py` | Nav retired 2026-10-14 (G4-06); built the balanced Stage-2 offline+correction view |
| `validate_lerobot.py` | Validate assembled LeRobotDataset(s) |
| `dp_policy_server.py` / `dp_client.py` | Inference server + client for the Phase 3.2 closed-loop bridge (`dp_client.py` is the kept command alias of `src/scaldp/serving/dp_client.py`; the alias is what the viewers and `test_nav_*` import) |
| `loco_eval_wandb.py` | Attach canonical P3.2 evaluation evidence to the DP training runs |
| `retired/nav_eval_wandb.py` | Nav retired 2026-10-15 (G3-12); attached canonical navigation evaluation evidence to policy runs |

### Recording and demonstrations

| Script | Purpose |
|---|---|
| `record_ppo_comparison.py` | Record the historical specialist vs. `teacher_v2` PPO locomotion clips; not current teacher evidence |
| `record_ppo_oracle_router.py` | Record the ground-truth oracle PPO router used by Viser |
| `record_trudi_action_matching_clip.py` | Record an action-matching student clip under the W3d protocol |
| `ant_vs_ppo_video.py` | Rollout video for one Ant-Flat campaign checkpoint (phase-3 material; the flat-task loading paths, not the training-time video path) |
| `ppo_router_demo.py` | Shared contracts for the bounded PPO visualization demonstrations (kept command alias; owner `src/scaldp/playback/ppo_router_demo.py`) |
| `view_ppo_oracle_router.py` / `view_ppo_oracle_router.sh` | Interactive oracle hard-switching PPO demonstrator (its GUI patch stays its own copy — Chris, 2026-09-20) |
| `render_markdown_html.py` | Render a brief's markdown to the saved HTML form |

### Smokes and diagnostics

Single-purpose investigations, each written against a specific confusion.

| Script | Purpose |
|---|---|
| `action_angle_probe.py` | Host-side action construction, angle arithmetic, settlement and raw-action sources |
| `action_distribution_probe.py` | Is the policy bad, or badly measured? Action distributions of PPO experts vs Base TruDi, plus checkpoint-only diffusion diagnostics |
| `eval_action_distribution.py` | Managed Go2 depth/Gaussian action-probe route: hash-pinned eval spec, valid first-episode steps, separate row assets and offline-compatible W&B; §4.5 run tags only, full suite/cell IDs in W&B config; emitted action marginals do not establish conditional multimodality |
| `diagnose_teacher_obs.py` | Does the Base TruDi observation stream match what a PPO teacher expects? |
| `probe_lateral_command.py` | Does the env actually emit a nonzero lateral velocity command? |
| `check_trudi_box_safety.py` | Bounded box-safety check (critic support, gates, worst reward); the critic-range and box-test campaigns' diagnostic |
| `check_trudi_seeded_resume.py` | Seeded-resume contract check for a run tree |
| `derive_teacher_box.py` | Generate a pinned teacher-box record and overlay (`configs/campaigns/derived/`) |
| `dump_resolved_env_config.py` | V1 resolved-config dump for the terrain-specialist families (config traceability) |
| `readout_gpu_scaling_test.py` | Read out the retired GPU-scaling test's sampler logs |
| `smoke_trudi_envs.py` | Reset and step all four Base TruDi task environments |
| `smoke_dppo_mjlab.py` | Two-iteration DPPO correctness smoke |
| `smoke_nav_checkpoint.py` | Nav retired 2026-10-14 (G4-11); was the checkpoint/processor smoke in the lerobot-dp image |
| `nav_walk_smoke.py` | Nav retired 2026-10-14 (G4-09); was the scripted-walk smoke for the hierarchical navigation task (N1) |
| `nav_ll_contract_check.py` | Nav retired 2026-10-14 (G4-10); was the low-level obs-contract + sensor-semantics gate for the nav scan port |
| `nav_stage1.py` / `nav_stage2.py` | Simulator-independent contracts for Stage 1 / Stage 2 (kept: live code still imports them) |
| `retired/nav_stage2_teacher.py` | Nav retired 2026-10-14 (G4-08); was the frozen 5 Hz navigation PPO + 50 Hz walker composite teacher the retired Stage-2 pair imported |
| `probes/critic_teacher_probe.py` | Teacher-vs-student critic visibility probes (frozen rollouts, dQ contrasts) |

#### F13 from the harvested final Go2 probes

`thesis_figures.py render --action-probes <harvest-folder> --only F13 --out <output>`
verifies the pinned remote SHA-256 manifest and all 72 row-cells before reading
them through the `action_probe` adapter and `action_distributions` analysis.
The harvest pin and admitted KIT spec live in `eval/configs/action-probe/`.
Use CPU-only execution with nice 19 and single-thread BLAS:

```sh
nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MPLBACKEND=Agg PYTHONPATH=src:. python scripts/thesis_figures.py render \
  --action-probes <harvest-folder> --only F13 --out <output>
```

Outputs include 72 per-cell JSON/CSV tables and violins, three paired comparison
sheets (KD, Base, AM), `generated/F13/F13-checks.json`, and `by-id/F13{,-2,-3}.png`.
Rows and training seeds stay separate. Actions use normalized manager coordinates,
not radians; these are policy-visited marginals, not matched-state evidence of
conditional multimodality. No simulator, checkpoint deserialization or GPU.

#### F18 learned-feature search

`search_f18_multimodal_features.py` verifies each checkpoint hash and extracts
the depth encoder features on CPU. The CLI owns checkpoint loading; the
reporting search takes arrays and does not import inference code. See the
[task 3 reproduction commands](../docs/reports/2026-11-17-f18-multimodal-search/task3/README.md#reproduce).

### Session and sync wrappers

| Script | Purpose |
|---|---|
| `nav_stage1_session.sh` / `nav_stage2_session.sh` | Nav retired 2026-10-14 (G4-12); were the local two-container correction/evaluation launchers, kept as `scripts/retired/nav_stage1_session.sh` / `scripts/retired/nav_stage2_session.sh` |
| `sync_runs.sh` | Pull checkpoints, configs, ONNX, and videos from the cluster |
| `sync_dp.sh` | Pull Phase-3 DP training output and the DP-trained dataset |
| `rerun_ppo_reference.sh` | Re-measure the PPO reference after the 2026-08-12 command-contract fix |
| `rescore_specialists_fixed.sh` | Re-score the historical specialist set under the corrected command contract |
| `benchmark_cells.py` | Enumerate the benchmark's evaluation cells from the contract |

## `brief/` — supervisor-brief generator (BZ, 2026-10-01)

Builds the supervisor brief page (`index.html`) from explicit run inputs, cut from the
approved 2026-10-01 template. The run set is never resolved: campaign slugs, checkpoint
and arm labels are inputs. Numbers live only in the extracted JSON; the template carries
none. Manual slots (hero sentence, what-it-means, discussion, Viser read) come from an
optional YAML sidecar; missing slots render as visible placeholders.

```sh
# 1. extract one brief-data.json (worktrees: point at the main checkout's logs/)
python scripts/brief/extract.py \
  --train-campaign <main>/logs/kit/2026-09-30-candidate-a-go2-mixed-rerun \
  --eval-campaign  <main>/logs/kit/2026-10-01-go2-mixed-stratified-eval \
  --checkpoint-T 144179200 \
  --arm-label 'kd0.01=KD λ 0.01' --arm-label 'control=control λ 0' \
  --clip 'stairs:3:<main>/logs/kit/2026-10-01-go2-mixed-ceiling-clips/clips' \
  --out brief-data.json

# 2. render (clips are copied into out/assets/clips/, posters extracted via ffmpeg)
python scripts/brief/render.py brief-data.json --out out/ --sidecar sidecar.yaml
```

| Script | Purpose |
|---|---|
| `brief/extract.py` | One `brief-data.json` from training campaign dir(s), a stratified eval campaign dir, an explicit clip list (`--clip FAMILY:ROW:DIR`, repeatable, order preserved), checkpoint T and arm labels. Any seed count, any λ arms, any families/rows. Parameters with 2026-10-01 defaults: rough pooled into one row group (`--row-group rough=all`; `rough=rows` splits), spawn exclusion ≤ 2 steps (H-E59), expert-ceiling rule CPE ≥ 0.5 and fall ≤ 0.2 on spawn-excluded values. η key per logging authority v2; the clamp bound is `--eta-bound` (1.25, not in the resolved config). Kept command alias; owner `src/scaldp/reporting/brief/extract.py`. |
| `brief/render.py` | Renders the page from the JSON plus sidecar; charts are generated inline SVG (return-vs-T, per-family dumbbells, η over training, fraction-of-expert and CPE dots with the expert's CPE beside every student CPE). Copies the listed clips into `out/assets/clips/` and extracts a poster JPG per clip (middle frame, ffmpeg; a failed poster leaves the video without one). Kept command alias; owner `src/scaldp/reporting/brief/render.py`. |
| `src/scaldp/reporting/brief/template.html.j2` | The page, versioned with the template: design tokens, collapsible details and print rules from the approved brief; the approach diagram and maths/explainers are static template text. Moved there with the R8 reporting owner; `scripts/brief/` keeps only the command aliases. |

Tests: `tests/brief/` — extraction on toy campaign fixtures, render slot behaviour, and a
golden test that re-derives the 2026-10-01 numbers from the real run dirs and matches
`logs/herdr-scratch/kd-rerun/kd-vs-control-numbers.json` and
`logs/herdr-scratch/he51-eval/bv-numbers.json`. Run: `python -m unittest discover -s tests/brief -t .`
(worktrees resolve the main checkout's logs via git). An example sidecar with every slot
documented ships beside the 2026-10-01 proof render:
`logs/herdr-scratch/brief-gen/sidecar.example.yaml` (main checkout only — `logs/` is
gitignored).

## Repo tooling

Validators, record generators and catalogue maintenance — run locally, no cluster.

| Script | Purpose |
|---|---|
| `check_agent_catalogue.sh` | Self-validator for the Agent Context Catalogue (12 checks) |
| `check_doc_layout.sh` | The 2026-09-20 layout ADR's ten checks (buckets, README index, retirement banners, bundle shape, date-first slugs) |
| `check_campaign_slug.sh` | Campaign slug and results-tree slug validator (Plan 6 Batch J) |
| `gen_run_inventory.py` | Generate `docs/continuous/run-inventory.md` + CSVs, with producer→consumer lineage (kept command alias; owner `src/scaldp/tooling/gen_run_inventory.py`) |
| `run_report.py` | The v1 analysis runner's report surface (kept command alias; owner `src/scaldp/reporting/run_report.py`; the runner itself is `src/scaldp/analysis/runner.py`) |
| `render_markdown_html.py` | (also an entry point) saved-HTML renderer for briefs |
| `manage_artifacts.py` | Promote immutable checksummed run bundles (kept command alias; owner `src/scaldp/tooling/manage_artifacts.py`). **Suspended on KIT** — that site has no durable tier |
| `spine-render.sh` / `spine-validate.sh` | Render and validate scaldp's thesis-spine subtree |
| `verify_wandb_evidence.py` | E8 — verify run evidence at source: metrics **and** video, per cell |
| `backfill_wandb_videos.py` | Backfill rollout videos into already-synced wandb runs |
| `dump_resolved_env_config.py` | (also a diagnostic) resolved-config traceability dump |

## `viewers/` — one Viser entry point

`view.py --family …` collapses the old 15 viewer files behind one entry point
(plan 06-code Batch F). `scripts/view.py` stays the command: it prepares arguments
through `scaldp.playback.cli`, dispatches the retained legacy families (`moe`, `dp`,
`nav`) itself, and hands the migrated families (`trudi`, `depth`, `ppo`, `rsl` and the
specialists) to `scaldp.playback.cli.dispatch`. The shared teleop GUI patch, the
container exec helpers and the seed/fixed-command helpers live in
`src/scaldp/playback/shared.py`; `viewers/shared.py` is the kept command alias. The
checkpoint shapes split by family:

| Module | Purpose |
|---|---|
| `view.py` | The entry point: `--family trudi` (Base TruDi checkpoint), `ppo`, or a specialist family (`stairs`/`slopes`/`rough`/`waves`). Command only — parsing and migrated-family dispatch live in `src/scaldp/playback/cli.py` |
| `viewers/shared.py` | Kept command alias; owner `src/scaldp/playback/shared.py` (the one velocity-GUI patch, container exec helpers, seed/fixed-command helpers) |
| `viewers/depth.py` | Kept command alias; owner `src/scaldp/playback/adapters/depth.py` (the `depth` family adapter) |
| `viewers/trudi.py` | Kept command alias; owner `src/scaldp/playback/adapters/trudi.py` (Base TruDi diffusion checkpoint viewing) |
| `viewers/ppo.py` | Kept command alias; owner `src/scaldp/playback/adapters/ppo.py` (specialist PPO checkpoints built from tensor shapes, and the `rsl_rl` `play.py` route) |
| `viewers/rsl.py` | Kept command alias; owner `src/scaldp/playback/adapters/rsl.py` (RSL-RL manifest aliases and the safe_rl branch as command builders) |
| `viewers/dp.py` | DiffusionPolicy viewing (retained owner — legacy family dispatched by `view.py`; two-container orchestration in `viewers/two_container.py`) |
| `viewers/nav.py` | Hierarchical navigation policies, `--walker` axis (retained owner — legacy family dispatched by `view.py`; the nav collectors, evaluators and summarizers themselves are retired under `scripts/retired/`) |
| `viewers/moe.py` | The MoE blend GUI, specialists-as-action-space (retained owner — legacy family dispatched by `view.py`) |
| `viewers/two_container.py` | The DP two-container orchestrator, lerobot-dp + sim, health-polled (retained owner) |

`view_ppo_oracle_router.py` is deliberately **outside** this package: its GUI patch
produced the accepted PV1–PV3 media and stays its own copy (Chris, 2026-09-20).

## `retired/` — kept, not deleted

The `docs/stale/` analogue for code: bannered, one README row, never `git rm`ed.

| Script | Purpose |
|---|---|
| `retired/verify_perception_port.py` | The G11 Phase-0 perception-port verifier (retired 2026-09-21; superseded by the completed port) |
| `retired/probe_play_mode.py` | Measure a PPO expert in the *viewer's* environment, not the evaluator's (retired 2026-09-21) |

## `experimental/` — 2026-07-11/12 spikes

Spike code whose purpose was served by the completed perception port
(`patches/g1-perception-isaaclab-factory.patch`).

| Script | Purpose |
|---|---|
| `experimental/collect_dump_spike.py` | P0.3 collection dump, sim side |
| `experimental/depth_render_spike.py` | P0.1 depth-render spike |
| `experimental/lerobot_roundtrip_spike.py` | P0.3 LeRobot round-trip, isolated-env side |

## Routed to `S-T-RUNNER-IMPL` — not moved here

The analysis-runner contract's migration table owned these. The two `plot_*` figure
owners have since moved to `src/scaldp/analysis/analyses/` (R8 wave 4); the two nav
summarizers retired with navigation (2026-10-15). The rest are still launch-path
scripts a cluster checkout calls, so they stay here:

| Script | Purpose |
|---|---|
| `summarize_loco_eval.py` | Merge sharded eval outputs and compute the O5 gate tables |
| `summarize_trudi_benchmark.py` | Merge matched per-cell evaluations into the G12 benchmark table |
| `retired/summarize_nav_stage1.py` | Nav retired 2026-10-15 (G3-10); summarized paired Stage-1 evaluation and computed the acceptance gate |
| `retired/summarize_nav_stage2.py` | Nav retired 2026-10-15 (G3-10); summarized Stage 2 and compared it to Stage 1 |
| `plot_eval_curves.py` | Evaluation-curve figures (kept command alias; owner `src/scaldp/analysis/analyses/plot_eval_curves.py`) |
| `plot_run_comparison.py` | Cross-run comparison figures (kept command alias; owner `src/scaldp/analysis/analyses/plot_run_comparison.py`) |
| `w0i_readout.py` | The W-0i readout table |
| `tracking_error_table.py` | Velocity tracking-error tables against the motionless null |
| `ant_a3_comparison.py` | The A3 action-matching comparison table |
| `ant_vs_ppo_verdict.py` | The Ant TruDi-vs-PPO final-point verdict (`tests/scripts/test_ant_vs_ppo_verdict.py` moves with it) |

`src/scaldp/analysis/runner.py` and its registry are already implemented and routed; the
contract header now says so (plan 06-code survey correction 1).
