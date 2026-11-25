# PPO specialist visualization and oracle-router demonstrator

> **Historical-input banner (Phase 1, 2026-08-23).** The original PV1–PV3 plan and its
> bounded recordings used the retired `configs/trudi/artifacts.json` / `wave_transfer`
> input set, including `teacher-v2`, `*-ft`, and `RoughOnly` names. Those inputs remain
> historical for reproducibility only. The live teacher source is
> `configs/karam_specialists/artifacts.json`, with current aliases `stairs-spec`,
> `slopes-spec`, `rough-spec`, and `waves-spec`; the current terrain name is
> `RandomRough`. Do not read the historical five-alias matrix as current teacher
> guidance, and do not rewrite its evidence identities.

This document is the implementation and operating record for three bounded additions:

1. view the four current supplied specialist PPO policies in Viser;
2. reproduce matched specialist-versus-generalist videos;
3. build an **oracle**, hard-switching PPO demonstrator on a deterministic mixed
   terrain grid.

It retains the original implementation detail so future work can be audited or
extended. Current experiment status remains owned by the
[Run Register](../continuous/run-overview.md). The implementation now lives in the
scripts and tests named below. The status table at the end distinguishes code/smoke
evidence from the remaining manual Viser and full-duration evidence steps.

## 1. Current capability baseline

| Capability | Present now? | Exact boundary |
|---|---|---|
| Generic and supplied PPO playback in Viser | Yes | `scripts/view_rsl_viser.sh` supports existing `logs/` profiles plus five manifest-backed aliases; supplied artifacts are hash-checked and mounted read-only |
| Four specialist PPO policies | Yes | Stairs, Slopes, RandomRough, and Waves checkpoints and ONNX exports are in the ignored artifact store and hash-registered |
| Mixed-terrain generalist PPO | Historical only | Retired `teacher_v2/model_9999.pt` and reference videos are preserved, but are not current teacher inputs |
| Four specialist mjlab environments | Yes | All reset/step at actor/critic/action `285/300/29`, 50 Hz |
| Mixed terrain environment | Yes | `Unitree-G1-Rough`; the saved `teacher_v2` config contains flat, stairs, slopes, random rough, and waves |
| PPO teacher loading/routing by supplied label | Yes | `trudi/teachers.py` returns deterministic PPO actions after being given a terrain-family label |
| Multi-head KD candidate | Currently trainable | `trudi/student.py` has router logits, hard per-label head selection, and direct KD; it is a retained candidate, not action matching |
| Action-matching student | Unimplemented | One canonical-reverse policy with training-only PPO action-distance reward; no deployment terrain labels, heads, or KD |
| Screenshot-style learned router | No | No classifier code/checkpoint, input contract, dispatcher, transition logic, or overlay was supplied |
| Oracle mixed-terrain PPO dispatcher | Yes, bounded smoke | Deterministic 5x10 grid mapping, hard dispatch, Viser overlay, and recorder are implemented; a visible manual boundary crossing is still pending |
| Continuous mixture across specialist heads | No | Out of scope; current four-head selection is discrete even though each C-TruDi head is diffusion-based |

### What the supplied archive contains

The current committed source of truth for paths, dimensions, roles, and hashes is
`configs/karam_specialists/artifacts.json`. The historical
`configs/trudi/artifacts.json` / `artifacts/trudi/wave_transfer.zip` set contains:

- four PPO `model_*.pt` checkpoints;
- one ONNX export per specialist;
- the `teacher_v2` PPO checkpoint and its `params/{env,agent}.yaml`;
- specialist and `teacher_v2` MP4s for the four terrain families.

It does **not** contain the router program visible in the supervisor's video. The
available `karam_mjlab` history through `f5bc444` also does not contain that program.
Do not claim an exact reproduction of the supervisor's learned router without the
missing source and checkpoint.

## 2. Immutable policy and environment matrix

| Alias | Role | Task used for individual playback | Checkpoint relative to `artifacts/trudi/` |
|---|---|---|---|
| `stairs-spec` | specialist | `Unitree-G1-Stairs` | `stairs/model_1999.pt` |
| `slopes-spec` | specialist | `Unitree-G1-Slopes` | `slopes/model_1999.pt` |
| `rough-spec` | specialist | `Unitree-G1-RandomRough` | `random_rough/model_1999.pt` |
| `waves-spec` | specialist | `Unitree-G1-Waves` | `waves/model_1999.pt` |

All policies consume the same 285-D actor observation:

```text
98-D proprioception + 187-D clean simulator height scan -> 29-D joint target
```

The 98-D block is angular velocity 3, projected gravity 3, velocity command 3,
phase 2, joint position 29, joint velocity 29, and previous action 29. The policy
contract is 50 Hz. These viewers must use deterministic actor means, matching RSL-RL
inference; stochastic PPO action sampling is not part of this demonstration.

## 3. Scope and non-goals

### In scope

- convenient Viser aliases for all five supplied PPO checkpoints;
- read-only artifact mounting and manifest/hash validation;
- matched, reproducible specialist-versus-`teacher_v2` videos;
- an oracle terrain-family resolver using simulator geometry/configuration;
- hard dispatch to one of the four frozen PPO specialists;
- Viser status display and recorded-video overlay that clearly say `oracle`;
- compact tests, provenance JSON, and operator documentation.

### Out of scope

- training or inventing a learned terrain classifier;
- claiming the oracle route is a predicted route;
- C-TruDi specialist or student training;
- soft action blending, score blending, or a continuous mixture-of-experts method;
- stereo/depth reconstruction integration;
- ONNX, sim2sim, or physical-robot deployment;
- editing the read-only `karam_mjlab` supervisor submodule;
- modifying or copying the supplied binary checkpoints.

If the supervisor later supplies router code/checkpoint, preserve it as a new hashed
input and compare its observation contract and labels with this oracle baseline. Do
not silently replace the oracle implementation.

## 4. Target user-facing commands

The completed work should expose these commands:

```bash
# Step 1: individual current Viser playback.
scripts/view_rsl_viser.sh stairs-spec
scripts/view_rsl_viser.sh slopes-spec
scripts/view_rsl_viser.sh rough-spec
scripts/view_rsl_viser.sh waves-spec

# Step 2: one matched pair, then the complete four-family matrix.
scripts/record_ppo_comparison.py stairs --seed 0 --seconds 20
scripts/record_ppo_comparison.py all --seed 0 --seconds 20

# Step 3: interactive oracle hard switch on the mixed grid.
scripts/view_ppo_oracle_router.sh --seed 0 --port 18080

# Optional recorded oracle demonstration after interactive acceptance.
scripts/record_ppo_oracle_router.py --seed 0 --seconds 60
```

Equivalent container Make targets may be added for discoverability:

```bash
make -C containers ppo-view PROFILE=stairs-spec HOST_PORT=18080
make -C containers ppo-record FAMILY=all SEED=0
make -C containers ppo-oracle-view HOST_PORT=18080 SEED=0
```

Do not add a Slurm launcher. This is local visualization/evidence work.

## 5. Shared implementation rules

1. Treat `configs/karam_specialists/artifacts.json` as the current policy mapping. If a convenience
   alias is hard-coded in Bash, add a test that compares it with the manifest.
2. Verify SHA-256 before loading each supplied checkpoint. Fail closed on mismatch.
3. Mount `artifacts/trudi/` read-only inside the sim container.
4. Load policies as deterministic frozen actors. Reuse
   `trudi.teachers.load_ppo_teacher`/`load_teacher_manifest` where practical; the
   routed loader has already been validated against all four specialist checkpoints.
   Load `teacher_v2` explicitly through `load_ppo_teacher` after checking its manifest
   reference entry.
5. Use the active `unitree_rl_mjlab` tree, not `karam_mjlab`.
6. Set `MUJOCO_GL=egl` and use `unitree-rl-mjlab:latest`.
7. Never overwrite supplied videos or checkpoints. Generated media belongs below
   ignored `logs/ppo_router_demo/`.
8. Every generated MP4 must have a sidecar JSON containing policy alias, checkpoint
   relative path and SHA-256, task, seed, command, duration, control/render rate,
   parent/submodule commits, terrain config, falls, distance, and mean actual velocity.
9. Derive timing from `env.step_dt`; do not repeat the stale 60 Hz comment in the
   experimental recorder. The G1 policies run at 50 Hz.
10. Non-finite observations/actions, unknown terrain names, out-of-grid positions,
    or unrecognized checkpoint layouts must terminate with a clear error.

## 6. Step 1 — expose supplied PPO policies in Viser

### Files to change

- `scripts/view_rsl_viser.sh`
- optionally `containers/Makefile`
- `tests/trudi/test_ppo_router_demo.py`
- `docs/current/trudi-runbook.md` or this document's status/command section after validation

### Required changes

Extend the profile resolver in `scripts/view_rsl_viser.sh` with the five aliases from
the immutable matrix. For those aliases, select both the task ID and manifest-owned
checkpoint path. Preserve all existing `flat`, `rough`, `pyramid`,
`inverted-pyramid`, and explicit `<Task> <checkpoint>` behavior.

Add this read-only mount to the existing container invocation:

```text
$ROOT/artifacts/trudi -> /workspace/unitree_rl_mjlab/artifacts/trudi:ro
```

Inside the container the checkpoint path should therefore remain:

```text
artifacts/trudi/wave_transfer/.../model_*.pt
```

Add `DRY_RUN=1` behavior that resolves and prints task, checkpoint, port, image, and
container-visible checkpoint, then exits before Podman. This makes alias resolution
testable without opening a blocking viewer.

Before launching, run the host manifest test or an equivalent single-entry SHA check.
Do not merely test that a file exists.

### Call stack after implementation

```text
view_rsl_viser.sh <alias>
  -> resolve current alias against configs/karam_specialists/artifacts.json
  -> verify checkpoint SHA-256
  -> mount active env tree + logs + read-only artifact store
  -> unitree_rl_mjlab/scripts/play.py <matching task>
  -> load_env_cfg(task, play=True)
  -> VelocityOnPolicyRunner.load(actor=True, strict=True)
  -> deterministic inference policy
  -> ViserPlayViewer
```

### Acceptance

- `bash -n scripts/view_rsl_viser.sh` passes.
- `DRY_RUN=1` resolves all five aliases to the expected task/checkpoint pairs.
- Existing `rough` and explicit-task invocations still resolve unchanged.
- A corrupted-copy hash test fails before container launch.
- All five real checkpoints load in their matching task, produce finite 29-D actions,
  and expose a Viser page at the requested host port.
- The original artifacts remain unchanged; hashes still match the manifest.

Estimated effort: 30–90 minutes, plus manual inspection time.

## 7. Step 2 — historical matched specialist/generalist videos

> This section records the retired PV2 `teacher-v2`/`wave_transfer` matrix and its
> historical outputs. It is not current teacher guidance. A current matched matrix needs
> a separate implementation change to use the four `*-spec` artifacts from
> `configs/karam_specialists/artifacts.json`.

### Files to add/change

- add `scripts/record_ppo_comparison.py`
- optionally add a small shell/container wrapper or Make target
- add/extend `tests/trudi/test_ppo_router_demo.py`
- update this plan's progress table after the first accepted matrix

Use `unitree_rl_mjlab/scripts/experimental/record_policy_video.py` only as a reference.
Do not extend it in place: it is explicitly experimental, contains stale 60 Hz text,
does not validate artifact hashes, and records only one arbitrary checkpoint without
the matched-pair protocol.

### Matrix

For every family, run the specialist and `teacher_v2` in the **same specialist task**:

| Family | Environment used by both policies | Policies |
|---|---|---|
| stairs | `Unitree-G1-Stairs` | `stairs-ft`, `teacher-v2` |
| slopes | `Unitree-G1-Slopes` | `slopes-ft`, `teacher-v2` |
| rough | `Unitree-G1-RoughOnly` | `roughonly-ft`, `teacher-v2` |
| waves | `Unitree-G1-Waves` | `waves-ft`, `teacher-v2` |

This yields eight clips. The comparison is matched because policy is the only intended
difference within a family.

### Fixed evaluation configuration

- one environment;
- seed 0 by default, configurable;
- 20 seconds by default;
- 50 Hz control, 25 fps recording;
- fixed body-frame command `(vx, vy, yaw) = (0.6, 0.0, 0.0)`;
- observation corruption and pushes disabled via play config, with assertions;
- terrain generator seed set explicitly;
- identical camera distance/elevation/azimuth and video dimensions within the pair;
- no mid-clip reset unless a fall occurs; record any fall rather than hiding it.

Set all Python/NumPy/Torch/CUDA seeds. Configure the velocity command ranges as
singletons, disable standing/heading sampling, and set a resampling interval longer
than the clip. Do not patch the command tensor after policy inference: the actor must
observe exactly the command that the simulator executes.

### Rendering and overlay

Reuse the large-MuJoCo-renderer guard from the experimental recorder so procedural
terrain does not exhaust the default geometry budget. Render RGB frames directly and
annotate a copy with:

```text
policy: stairs-ft (specialist)       or teacher-v2 (generalist)
terrain: stairs
cmd vx: +0.60    actual vx: <live value>
seed: 0    t: <seconds>
```

Do not label `teacher_v2` as C-TruDi or as a diffusion policy; it is an ordinary PPO
generalist.

### Output layout

```text
logs/ppo_router_demo/comparisons/seed_0000/
  stairs_specialist.mp4
  stairs_specialist.json
  stairs_teacher_v2.mp4
  stairs_teacher_v2.json
  slopes_...
  rough_...
  waves_...
  matrix_summary.json
```

The summary must verify that both policies in each pair used the same task, seed,
command, duration, terrain config fingerprint, and camera settings.

### Call stack after implementation

```text
record_ppo_comparison.py <family|all>
  -> read and hash-check artifacts.json
  -> load specialist task with play=True
  -> apply fixed seed/command/camera overrides
  -> create ManagerBasedRlEnv(render_mode="rgb_array")
  -> load deterministic specialist or teacher-v2 actor
  -> rollout at env.step_dt
  -> render/annotate/subsample to 25 fps
  -> write MP4 + provenance JSON + matrix summary
```

### Acceptance

- A bounded two-second GPU smoke produces a readable MP4 and valid JSON for one pair.
- The complete eight-clip matrix finishes locally without non-finite actions.
- Each clip is 640x480 or larger and has the requested duration within one frame.
- Each pair's provenance fields match except for policy identity/hash and measured
  outcome fields.
- Frames visibly contain the robot and terrain; reject blank/terrain-only videos.
- `teacher_v2` and specialist hashes match `artifacts.json` after recording.
- `matrix_summary.json` reports falls, distance, and mean tracked `vx`; these are
  descriptive evidence, not a policy-quality acceptance gate.

Estimated effort: 2–4 hours after step 1.

## 8. Step 3 — oracle hard-switching current PPO demonstrator

### Purpose

Reproduce the **mechanism** visible in the supervisor video: one controller loads four
specialist PPOs and selects one according to the current terrain family. This version
uses simulator ground truth. It is a debugging/control baseline, not a learned router
and not a deployed perception result.

### Files to add/change

- add `scripts/view_ppo_oracle_router.py`
- add `scripts/view_ppo_oracle_router.sh`
- optionally add `scripts/record_ppo_oracle_router.py` after interactive acceptance
- add/extend `tests/trudi/test_ppo_router_demo.py`
- optionally add Make targets
- update this plan and the Run Register only after the real demo passes

### Mixed grid must be deterministic

`Unitree-G1-Rough` play mode normally sets `terrain_generator.curriculum=False`.
In that random mode, mjlab does not retain each generated patch's sampled sub-terrain
name; `terrain_types` is only a column index and is not a ground-truth family label.
Therefore the oracle demo must override the generator **before environment creation**:

```text
curriculum = True
num_rows = 5
num_cols = 10
seed = fixed CLI seed
```

With curriculum generation, columns are assigned deterministically from the ordered
sub-terrain proportions. Ten columns are required for the saved 0.2/0.2/0.2/0.1/...
mixture so every configured family, including waves, appears.

Build the column-to-sub-terrain mapping from the live ordered `sub_terrains` mapping
using the same normalized cumulative-proportion rule as mjlab's
`TerrainGenerator._generate_curriculum_terrains`. Do not hard-code column numbers
without a unit test against the live configuration.

Map sub-terrain names to the four available specialists as follows:

| Live sub-terrain name | Oracle family/policy |
|---|---|
| `flat` | `rough` / `rough-spec` |
| `random_rough` | `rough` / `rough-spec` |
| names containing `stairs` | `stairs` / `stairs-spec` |
| names containing `slope` | `slopes` / `slopes-spec` |
| names containing `wave` | `waves` / `waves-spec` |

The `flat -> rough` mapping is necessary because no separate flat specialist was
supplied and matches the screenshot's four-class `rando/slope/stair/wave` scheme. Show
this mapping explicitly in the UI and provenance; do not conceal it as a fifth class.
Unknown names fail closed.

### Resolve the current tile from robot position

Do not rely on `terrain.terrain_types[env_id]` after the robot starts moving: that
value records its assigned spawn column, not necessarily the tile it has walked into.
Compute the current row/column from the robot root world position every control step.
Mjlab centers the grid and places tile corners at:

```text
x_corner = -num_rows * size_x / 2 + row * size_x
y_corner = -num_cols * size_y / 2 + col * size_y
```

Therefore:

```text
row = floor((root_x + num_rows * size_x / 2) / size_x)
col = floor((root_y + num_cols * size_y / 2) / size_y)
```

Validate bounds before indexing. An out-of-grid robot must receive a zero action and
the program must stop with a clear status; do not clamp silently to a wrong policy.

Put the pure world-position-to-tile and column-to-family functions somewhere importable
by tests. Unit-test centers, both sides of every boundary, negative coordinates, and
out-of-grid values.

### Dispatcher

Load and freeze the four PPO actors once at startup through
`load_teacher_manifest`. On each policy call:

1. extract the actor tensor if Viser supplies a `TensorDict`;
2. resolve current tile and oracle family from the environment state;
3. pass the current 285-D observation only to the selected PPO actor;
4. require a finite `(num_envs, 29)` result;
5. update route/family/tile/switch-count state for the UI;
6. return the selected normalized joint action.

The initial implementation should use one environment. Keep the dispatcher batched so
multiple environments can be added later, but do not complicate the first Viser demo.

No action blending or hidden hysteresis is allowed in the baseline. Count every switch.
If boundary chatter is observed, report it; a nonzero `--min-dwell-steps` may later be
added as a clearly named ablation, while the default remains zero.

### Viser display

Use a Viser GUI panel or Markdown status element showing:

```text
route: stairs (stairs-spec)
source: ORACLE simulator tile, not learned prediction
tile: row 2 / col 4 / pyramid_stairs_inv
one-hot route: rough 0  slope 0  stair 1  wave 0
cmd vx: +0.60    actual vx: +0.44
switches: 3
```

Do not write `pred`, `accuracy`, or a learned probability unless a real trained router
is later supplied. The one-hot vector exists only to resemble the visual structure of
the reference while remaining scientifically honest.

The standard velocity-command Viser controls should remain usable. A user can turn the
robot and walk toward a neighboring terrain column. A scripted traversal is optional
and should be attempted only after manual switching works.

### Optional recorded demonstration

After Viser acceptance, factor the dispatcher and overlay state so an offscreen recorder
can use the exact same routing logic. The recorded overlay must carry `ORACLE` on every
frame. Store MP4 and sidecar JSON below:

```text
logs/ppo_router_demo/oracle/seed_0000/
```

The JSON adds the ordered column map, route sequence, switch timestamps, and time spent
per family.

### Call stack after implementation

```text
view_ppo_oracle_router.sh
  -> mount parent trudi/scripts/configs + active env + read-only artifacts
  -> view_ppo_oracle_router.py
  -> load Unitree-G1-Rough play config
  -> force deterministic 5x10 curriculum grid before env creation
  -> build/validate column-family map
  -> load_teacher_manifest (four frozen deterministic PPO actors)
  -> OraclePpoDispatcher(observation, current robot world position)
  -> selected PPO actor -> 29-D action
  -> ViserPlayViewer + honest oracle status panel
```

### Acceptance

- Pure mapping tests cover every sub-terrain and boundary case.
- A real-env assertion confirms the built grid has at least one column for rough,
  stairs, slopes, and waves.
- At each tested tile center, the dispatcher selects the expected checkpoint.
- The same 285-D observation produces finite 29-D output from every selectable policy.
- A controlled tile change causes exactly one expected route transition in the route
  log; no policy reload occurs during switching.
- Viser opens and the UI clearly identifies oracle routing.
- Manual traversal can cross at least one family boundary without a loader or shape
  failure. Falling is an experimental observation, not an infrastructure failure,
  unless caused by an invalid/non-finite action.
- Optional video and JSON agree on switch count and route sequence.
- No claim is made that this is a learned router or a continuous multimodal controller.

Estimated effort: 0.5–1 day for interactive oracle switching; another 2–4 hours for a
polished recorded demonstration.

## 9. Tests and validation sequence

Run in this order:

```bash
# Host-light mapping, manifest, alias, and provenance tests.
python -m unittest tests.trudi.test_trudi_config tests.trudi.test_ppo_router_demo -v

# Shell syntax.
bash -n scripts/view_rsl_viser.sh
bash -n scripts/view_ppo_oracle_router.sh

# Container policy loaders and pure dispatch tests.
podman run --rm --device nvidia.com/gpu=all --ipc=host \
  -e PYTHONPATH=/workspace:/workspace/unitree_rl_mjlab \
  -v "$PWD:/workspace" -w /workspace \
  unitree-rl-mjlab:latest \
  python -m unittest tests.trudi.test_ppo_router_demo -v

# Bounded real-simulator smoke before any blocking viewer.
podman run --rm --device nvidia.com/gpu=all --ipc=host \
  -e MUJOCO_GL=egl \
  -e PYTHONPATH=/workspace:/workspace/unitree_rl_mjlab \
  -v "$PWD:/workspace" -w /workspace \
  unitree-rl-mjlab:latest \
  python scripts/view_ppo_oracle_router.py --smoke-steps 20 --seed 0

# Then manually open individual and oracle Viser pages.
```

The implementation must provide `--smoke-steps`; a blocking Viser process is not an
adequate automated test.

Finish with:

```bash
scripts/check_agent_catalogue.sh
git diff --check
```

## 10. Expected file-level change set

| File | Expected role |
|---|---|
| `scripts/view_rsl_viser.sh` | five artifact aliases, read-only artifact mount, hash check, dry-run |
| `scripts/record_ppo_comparison.py` | eight-clip matched comparison matrix and sidecar metadata |
| `scripts/view_ppo_oracle_router.py` | deterministic grid, oracle resolver, four-PPO dispatcher, Viser status |
| `scripts/view_ppo_oracle_router.sh` | containerized local launcher |
| `scripts/record_ppo_oracle_router.py` | optional, only after interactive acceptance |
| `tests/trudi/test_ppo_router_demo.py` | alias, manifest, mapping, boundary, provenance, and dispatch tests |
| `containers/Makefile` | optional convenience targets; no new image or dependency |
| `docs/reference/ppo-router-visualization-plan.md` | plan first; later retain it as scope/provenance and update the progress table |
| `docs/current/trudi-runbook.md` | link the accepted commands after real validation |
| `docs/continuous/run-overview.md` | concise G12 next-action/status link only |
| `docs/continuous/run-details.md` | add a new T-series record only after a real smoke/video exists |
| `.agent/activity-ledger.md` | factual implementation/validation history |

Avoid modifying the environment submodule unless a demonstrable missing extension
point makes it necessary. The parent scripts can load and override play configuration
before environment creation.

## 11. Risks and fail-closed responses

| Risk | Required response |
|---|---|
| Artifact path works on host but is absent in container | Fix the read-only bind; do not copy checkpoints into `logs/` |
| Alias drifts from manifest | Test alias against manifest and fail before launch |
| `teacher_v2` silently evaluated in a different observation contract | Assert actor dimension 285, action 29, task observation group shape, and saved/live terrain fingerprint |
| Random play grid has no recoverable ground-truth patch names | Force deterministic curriculum generation before env construction |
| Five-column play grid omits a family | Use ten columns and assert all four routed families occur |
| `terrain_types` remains the spawn column after movement | Resolve current tile from robot world position each policy step |
| Flat has no dedicated specialist | Map it explicitly to RandomRough and disclose the mapping |
| Robot crosses grid boundary | Zero action and stop; never clamp to a false family |
| Hard switch destabilizes the robot | Record the fall/switch; do not add silent blending or smoothing |
| Overlay suggests a learned prediction | Use `ORACLE`, one-hot route, and no `pred`/accuracy labels |
| Supervisor's exact router becomes available | Hash and provenance it separately; compare before adapting |

## 12. Progress indicator

Update only this table during implementation; experimental/run status still belongs in
the Run Register.

| Milestone | Status on 2026-08-10 | Evidence required to mark complete |
|---|---|---|
| PV0 — repository/archive audit | Complete | four specialists, `teacher_v2`, mixed env, and missing router boundary recorded above |
| PV1 — five PPO Viser aliases | Implemented; bounded load/hash checks pass | five checkpoint loads and manual Viser inspection |
| PV2 — matched comparison matrix | Implemented; bounded eight-clip smoke pass | full 20-second matrix review and media acceptance |
| PV3 — oracle hard-switch Viser | Implemented; mapping and bounded real-env smoke pass | visible manual boundary switch in Viser |
| PV3b — oracle recorded clip | Implemented; bounded MP4/JSON agreement pass | longer traversal review, if desired |
| Learned router | Not authorized | requires separately supplied or trained classifier and a new plan |
| Continuous multimodal C-TruDi | Not authorized | requires explicit architecture decision and compute campaign |

## 13. Maintenance and remaining acceptance checklist

1. Read `.agent/index.md`, `.agent/references/trudi.md`, this plan,
   `docs/current/trudi-runbook.md`, and the current
   `configs/karam_specialists/artifacts.json`.
2. Confirm the current submodule commit still contains all five task registrations.
3. Run `python -m unittest tests.trudi.test_trudi_config -v` before editing.
4. Manually inspect all four current `*-spec` Viser aliases before calling the current
   teacher playback accepted.
5. Review a full 20-second matched matrix before treating PV2 media as more than smoke
   evidence.
6. Capture one visible mixed-grid family-boundary transition before calling PV3's
   switching behavior accepted.
7. Keep every output under ignored `logs/ppo_router_demo/`; never alter artifacts.
8. Report oracle routing honestly and preserve the `flat -> rough` caveat.
9. Update the progress table, Run Register, run details, and activity ledger only with
   facts established by tests or real playback.

## 8. Action-scaling visualization lineage and the probe (absorbed from the 2026-08-26 survey)

Two figure lineages exist and must not be confused. The **report lineage** (run card,
2026-08-14 → `scripts/run_report.py`, `scripts/plot_eval_curves.py`) produces run-evidence
bundles; its plots are metric trajectories over checkpoints. The **mechanism lineage**
(`scripts/action_distribution_probe.py`, 2026-08-22/24, the action-distribution study)
characterises action distributions and the rollouts they were drawn from. The report's
figure manifest records the boundary itself: `action_replay` is a
`separate_mechanism_diagnostic` and does not count as a report result — a mechanism
diagnostic is not run evidence, and the study's episode-level numbers must not be lifted
into a results table.

The probe is alive but unowned: nothing schedules it, and its §2 numbers were measured on
pre-repair checkpoints, so they describe a different algorithm by this repo's own rule.
`load_ctrudi_checkpoint` is kept bit-identical for pre-repair checkpoints (fidelity audit
§9.2) precisely so the probe keeps working on them. Its seven figures sit under
`logs/trudi/action-probe/scale-study/figures/`. Unbuilt candidates from the study's §8c:
rendered-robot overlay and a Viser interactive overlay — either would slot into this
plan's PV steps. Source record: `docs/stale/visualization-tooling-survey.md`
(archived 2026-09-18); the study itself: `docs/stale/action-distribution-study.md`.
