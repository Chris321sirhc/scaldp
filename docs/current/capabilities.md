# Capabilities — what this repo can do today

A human-facing snapshot of what is available, where the boundaries are, and why the
paths are shaped the way they are. The agent twin carries the registry — task ids,
configs, launch surfaces, and maturity evidence — in
[`../../.agent/capabilities.md`](../../.agent/capabilities.md); this page does not
repeat it. For how the pieces fit together see [workflow.md](workflow.md); to change
them see [extending.md](extending.md).

## Robots and tasks

The `unitree_rl_mjlab` submodule ships configs for these Unitree robots. Each velocity
robot registers a `-Flat` and a `-Rough` task; tracking (motion imitation) is currently
G1 only. The `classic` family adds the Ant tasks (`Ant-Flat`, `Ant-Ramp`,
`Ant-Gravity`, `Ant-Rough`) used by the Ant-Flat detour.

| Robot | Velocity tasks | Tracking tasks |
|---|---|---|
| Go2 | `Unitree-Go2-Flat`, `Unitree-Go2-Rough` | — |
| A2 | `Unitree-A2-Flat`, `Unitree-A2-Rough` | — |
| As2 | `Unitree-As2-Flat`, `Unitree-As2-Rough` | — |
| G1 | `Unitree-G1-Flat`, `Unitree-G1-Rough`, `Unitree-G1-Rough-Blind`, `Unitree-G1-Pyramid`, `Unitree-G1-Inverted-Pyramid`; terrain-specialist tasks (PPO specialists; also used for exploratory legacy Base TruDi per-terrain RL): `Unitree-G1-Stairs`, `Unitree-G1-Slopes`, `Unitree-G1-RandomRough`, `Unitree-G1-Waves`; safe variants: `Unitree-G1-Flat-Safe`, `Unitree-G1-Rough-Safe`, `Unitree-G1-Pyramid-Safe`, `Unitree-G1-Inverted-Pyramid-Safe`; depth-vision: `Unitree-G1-Perception` | `Unitree-G1-Tracking`, `Unitree-G1-Tracking-No-State-Estimation` |
| G1 (23-DoF) | `Unitree-G1-23Dof-Flat`, `Unitree-G1-23Dof-Rough` | `Unitree-G1-23Dof-Tracking`, `Unitree-G1-23Dof-Tracking-No-State-Estimation` |
| H1_2 | `Unitree-H1_2-Flat`, `Unitree-H1_2-Rough` | — |
| H2 | `Unitree-H2-Flat`, `Unitree-H2-Rough` | — |
| R1 | `Unitree-R1-Flat`, `Unitree-R1-Rough` | — |

The authoritative list is whatever `python scripts/list_envs.py` prints; the table above
reflects the pinned submodule commit and can drift if the submodule is upgraded.

- **Flat** tasks use a plane (no terrain scan).
- **Rough** tasks use the procedural `ROUGH_TERRAINS_CFG` *mix* with a terrain-level
  curriculum and a pelvis-mounted height-scan sensor.
- **Pyramid** / **Inverted-Pyramid** (G1, added locally in the submodule) reuse the rough
  setup but swap the generator for a single box-stairs pyramid sub-terrain; the curriculum
  scales step height (`0.0 → 0.2 m`) across difficulty rows. See
  [extending.md](extending.md#terrain-envs-swapping-the-terrain-generator).
- **Rough-Blind** (G1, added locally) is `Unitree-G1-Rough` with the `terrain_scan` +
  `height_scan` obs stripped from actor **and** critic → a proprio-only (98-D) rough
  walker. It is one of the canonical G11 experts (see `configs/experts.yaml`).
- **Perception** (G1, experimental) is the depth-vision velocity env: proprio `actor` +
  privileged `teacher` + forward depth `camera` `(1,58,87)` groups. It is the G11
  collection env; see [the roadmap](perception-diffusion-roadmap.md).
- **Tracking** tasks imitate a reference motion; the `-No-State-Estimation` variant drops
  privileged state-estimation inputs from the deployable observation path.

## Training paths, and why they are shaped this way

**PPO velocity specialists are the reference level and the teacher source.** Four G1
terrain specialists (stairs, slopes, random-rough, waves) trained under RSL-RL PPO with
the bare `Unoise` observation mode. Chris settled this on 2026-08-18 (D22/D23): the
provided `karam_specialists` set is the teacher source, and nothing trains the teachers
further for now.

**Base TruDi is the paper-aligned per-terrain profile.** The canonical target is the
repaired reverse-trajectory-KL objective (`canonical_reverse_base`); the
forward-trajectory-KL profile is implemented and smoke-verified but never run as a
campaign, and claims no upstream-run provenance. The seven ranked parity repairs landed
2026-08-24; they do not by themselves establish full paper parity. Campaign status
lives in the registers, not here.

**The action-matching student is the current student design.** One canonical-reverse
policy learns `r_total = r_task - λ·d(a_student, a_teacher)` with training-only
oracle-routed PPO teacher distance supervision — supervision enters through the reward,
not a KD loss, and terrain labels are training-only. It shipped 2026-08-19; the W3d
stairs campaigns trained to 250M and the 500M extensions are live under
`S-T-EXTEND-500M-BOX`. Huber is the default distance, Mahalanobis a config option
(teacher `sigma` must survive loading), and KL is a deferred lane.

**The `MultiTeacherStudent` stack stays a retained candidate, not the design.** Shared
encoder, per-family heads, direct KD — implemented and trainable, but not the current
path; it is kept because it is the natural comparison if routed-reward supervision
underperforms.

**Safe RL is infrastructure-complete, with one honest negative.** P3O is verified
end to end, REPPO ran as a comparison campaign, and FastSAC completed all four jobs
but did not learn — tuning is deferred, and the artifacts are not viable locomotion
policies. FastTD3, PPOL-PID and CUP stay planned without configs.

**G11 depth-diffusion is in-scope new work, not the thesis contribution** (scope
corrected 2026-08-17, `.agent/decisions.md`). The expert-half pipeline, the first
locomotion DiffusionPolicy, and both navigation-stage infrastructure paths are built.
The locomotion DP was rejected by the all-terrain gate; one correction round passed
flat only. Navigation is a stretch goal — not retired, not planned for, not part of
the thesis claim — and Stage 1 completed twice and was rejected twice by the obstacle
gate (v1 `0.10 > 0.09`; the corrected v2 `0.07 > 0.06`), which stands as a
mechanism-tested negative result.

**The Ant-Flat detour exists.** The `classic` task family brings up Ant on a flat
plane, and the TruDi-vs-PPO comparison and the A3 action-matching arm ran there.
Gridless tasks have no terrain curriculum, so curriculum-dependent machinery (for
example the resume-seed fix) does not apply to them. The Ant records live in the
registers.

### Composition constraints

1. A navigation checkpoint is tied to the low-level walker used during its training.
   Keep the same walker path, observation width, normalization, gait phase, joint order,
   action scale, and command scale at collection and inference.
2. The ordinary hierarchy accepts a proprioceptive 98-D walker. The scan hierarchy is
   only compatible with a 285-D walker and a matched 187-ray sensor; it is experimental
   because obstacle geometry made the scan distribution out of domain in the first test.
3. Navigation Stage 1 replaces the high-level policy, not the low-level walker. Its
   completed artifact emits the same 3-D command at approximately 5 Hz, but the current
   campaign failed obstacle safety and is not an accepted baseline.
4. Direct locomotion DP replaces the walker and emits 29-D joint targets at 50 Hz.
5. Navigation Stage 2 starts only after Stage 1 is accepted. The current gate is false,
   so its otherwise-built 50 Hz, 29-D path must not collect canonical data or train.
6. Each offline DP baseline is followed by privileged correction on DP-visited states.
   The offline-only model remains a control; the teacher is removed at inference.
7. The privileged teacher, expert checkpoint, and lossless archive are training-time
   dependencies. They are not retained by the deployed DP.

## Container workflow (`containers/`, podman + uv)

The verified day-to-day driver. `make -C containers <target>`:

| Target | Does |
|---|---|
| `build` | Build the `unitree-rl-mjlab:latest` image (CUDA + pinned deps in `/opt/venv`). |
| `gpu-check` | Confirm `torch.cuda.is_available()` and that `mujoco_warp` / `mjlab` import. |
| `smoke` | Short `Unitree-G1-Flat` train at 1024 envs. |
| `train` / `play` / `csv2npz` | Run the matching script; pass flags via `ARGS="..."`. |
| `train-seq` | Train a space-separated `TASKS="..."` list back-to-back in one container (shared `ARGS`). |
| `train-logged` / `train-seq-logged` | Train (single / sequential) with offline wandb capture + rollout videos. |
| `wandb-sync` | Upload offline-captured wandb runs (needs network + `WANDB_API_KEY`). |
| `shell` | Interactive GPU shell. |
| `trudi-env-smoke` / `trudi-smoke` | Validate all four specialist environments and one C-TruDi lifecycle iteration. |
| `trudi-preflight` / `trudi-train` / `trudi-train-four` | Select CUDA capacity and train one or four specialists. |
| `trudi-eval` / `trudi-view` / `dppo-smoke` | Evaluate/deploy C-TruDi or run the correctness-only DPPO smoke. |
| `lock` / `clean` | Regenerate `uv.lock`; remove the image. |

The action-matching student launches through the
`containers/kit-trudi-action-matching-*.sbatch` launchers (stairs overnight and the
500M extensions); the Ant lane has its own `kit-train-ant-flat` and
`kit-trudi-ant-flat-*` launchers.

The submodule is mounted (not baked), so source edits take effect without a rebuild.
`.devcontainer/` reuses this image for IDE-integrated development.

**On the cluster** (bwUniCluster 3.0 / KIT: Apptainer/Slurm, no podman), the `make`
targets do not apply; the same image runs as a `.sif` via `apptainer exec --nv`. See
[deploy.md](deploy.md). JUWELS is retired as of 2026-08-13 (data retrieval only).

## Logging

- **TensorBoard** event files: always written under the run directory.
- **wandb**: disabled by default in the image (no API key needed); opt in via
  `train-logged` (offline) or `-e WANDB_MODE=online -e WANDB_API_KEY=...`. Every new
  run publishes to the `chrismitschmiss` entity (`kit-env.sh` default).
- **Video**: `train-logged` records periodic rollout mp4s under the run's `videos/`.

## Durable artefact bundles (suspended on KIT)

The JUWELS artefact machinery (`scripts/manage_artifacts.py`,
[`configs/artifacts/`](../../configs/artifacts/README.md)) is complete and passed its
2026-07-16 round trip, but KIT has no equivalent durable tier and its workspaces
expire — 2026-10-12 for the current one — so curated promotion is suspended there. The
machinery remains available for historical JUWELS data retrieval. See the
[deployment lifecycle](deploy.md#5c-preserve-a-reviewed-run-scratch--project--workstation).

## Depth-diffusion data pipeline (G11)

G11 builds a depth-image diffusion policy distilled from blind/privileged experts. The
expert-half pipeline, first locomotion DiffusionPolicy, and both navigation-stage
infrastructure paths are built. **Current result:** see the
[G11 status panel](../continuous/run-overview.md#g11-current-result); for sequencing
and locked/open decisions see [perception-diffusion-roadmap.md](perception-diffusion-roadmap.md).

- **Canonical experts:** 5-expert matrix (`flat` blind, `rough` blind+privileged,
  `pyramid`/`inverted` privileged) trained at a 5000-iter first leg (up to the 10k O4
  ceiling if still climbing) — `configs/experts.yaml`.
- **Collection:** `scripts/collect_expert.py` (sim container) loads a frozen expert via
  the `play.py` runner path and records real `(depth, proprio state, expert action)`
  per-episode `.npz` + provenance manifest. Depth renders headless (EGL), `(1,58,87)`,
  clip [0.3, 3.0] m, normalized to [-0.5, 0.5]. On the cluster:
  `containers/retired/juwels/juwels-collect.sbatch` (one GPU job per expert).
- **Assembly + validation:** `scripts/assemble_lerobot.py` + `scripts/validate_lerobot.py`
  run in an **isolated `lerobot-dp` container** (`containers/lerobot/`) — lerobot forces
  torch 2.12→2.10, so it stays out of the sim image; the sim dumps neutral `.npz`, this
  second image assembles the `LeRobotDataset`. On the cluster: `containers/retired/juwels/juwels-assemble.sh`
  (login node, CPU). The GPU-capable image (`torch 2.10.0+cu126`) now also hosts Phase-3
  diffusion-policy training and evaluation.
- **Navigation** (stretch goal, not planned — `.agent/decisions.md` 2026-08-17)**:**
  Stage 1 is a processed 5 Hz depth+9→3 hierarchy whose current artifacts are evidence,
  not an accepted deployment baseline. Stage 2 is a 50 Hz depth+98→29 direct-joint path
  whose collection is correctly blocked by the failed Stage-1 acceptance record; see
  `configs/nav_stage1.yaml` and `configs/nav_stage2.yaml`.

## Boundaries / not included

- **Sim2Real (C++)** — `deploy/` (FSM controllers, `unitree_sdk2`/`cyclonedds`) and
  `simulate/` (bundled MuJoCo `unitree_mujoco`) are **not containerized**. They need a
  gamepad/display/robot network and are built/run on the host.
- **Multi-GPU** — the `--gpu-ids`/torchrunx path is not wired into the single-GPU
  container.
- **Native host install** — possible but unverified here; deps are hard-pinned (see the
  README's "Train outside a container" note and `containers/pyproject.toml` /
  `containers/uv.lock`).
- **Focused project tests exist** for navigation dataset contracts, processed DP
  inference/reset semantics, Stage-1/2 gates, LeRobot assembly, and W&B evidence
  continuation. They complement—rather than replace—GPU smokes and real paired runs.
