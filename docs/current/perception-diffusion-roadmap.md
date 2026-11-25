# G11 — Depth-Diffusion Policy from Blind/Privileged Experts (Roadmap)

Forward-looking architecture roadmap for the G11 depth-diffusion line. This is a
**planning spine**, not an implementation plan: each phase/workstream below is scoped so
a dedicated implementation plan can be crafted from it. Per-run status stays in
`docs/continuous/run-overview.md`; raw history in the ledgers.

> **Scope, corrected 2026-08-17** (`.agent/decisions.md`, *Thesis claim and the role of
> each approach*). The thesis's core contribution is the **unified TruDi multi-teacher
> student**, not this pipeline. Depth/perception is **in scope for new work**;
> **navigation (Stage 1/2) is a stretch goal** — not retired, not planned for, and not
> part of the thesis claim, so a reader should not treat the Stage-2 gate below as
> something on the roadmap waiting only for authorization. Everything in this document
> that predates the corrected environment contract (T5, ~2026-08-14) is **exploratory
> prior work**: it may be described, it may not carry a thesis claim.

## Current outcome

Navigation Stage 1 completed on 2026-07-14 and was **rejected by its preconfigured
obstacle safety gate**. Flat passed; obstacles failed because corrected-DP fall rate
was `0.10`, above the allowed teacher-relative `0.09`. Goal success passed on both
terrains. The offline and corrected W&B runs are fully synchronized with evaluation
metrics and one obstacle video each. Consequently, Navigation Stage 2 is implemented
but its canonical run remains gated. See the compact
[current-result panel](../continuous/run-overview.md#g11-current-result)
and the [full P3.3 record](../continuous/run-details.md#P3.3).

## Thesis framing

- **End goal:** a **diffusion policy (DP)** that consumes **depth images** and performs
  **navigation** (obstacle-aware goal-reaching).
- **How it's trained:** distilled/imitated from a set of **expert policies trained in
  different envs** (per-terrain locomotion, later nav). Experts are **blind**
  (proprioception-only actors) or **privileged** (proprio + ray-cast `height_scan`) —
  we support **both**, with karam's privileged teacher as the reference.
- **Mid-goal:** **locomotion** perception (walk over terrain from depth) — a complete,
  publishable milestone on its own and the proving ground for the whole pipeline.

## The decoupling (why we can build experts first, DP later)

The thesis splits into two independently-buildable halves joined by **one seam: the
dataset**.

```
 EXPERT HALF (built)                             │  DP HALF (started)
 ───────────────────────────────────────────────┼──────────────────────────────
 RL experts (blind | privileged, per env)        │
        │ act (frozen)                           │
        ▼                                         │
 collection env  ── forward depth camera ───┐    │
        │ (proprio/scan → action)           │    │
        ▼                                    ▼    │
 recorder ─────────────────────────► LeRobotDataset ──► DiffusionPolicy (LeRobot)
                                     (depth, state,     │   training + sampling
                                      action, fps)      │   action chunking
                                          SEAM          │   privileged correction
                                                        │   eval vs experts
```

Offline DP training is a **pure downstream consumer** of the dataset. After that
baseline is measured, the required privileged-correction phase deliberately adds a
second, training-only seam: the DP visits states in simulation and the frozen expert
labels them. The teacher is never retained at inference.

## Locked decisions

| # | Decision | Choice |
|---|---|---|
| D1 | Expert perception modes | **Both** blind and privileged; karam's privileged teacher is the reference |
| D2 | Dataset seam / format | **Record directly into LeRobotDataset** (v2/v3); pins the depth-encoding choice now |
| D3 | First expert set (mid-goal) | **5-expert matrix**: `flat`(blind), `rough`×{blind, privileged}, `pyramid`(privileged), `inverted`(privileged). Narrowed 2026-07-11 from the full terrain×mode set — blind stair variants dropped (hard to learn, low value); flat is inherently blind. See P1.1 + `configs/experts.yaml`. |
| D4 | Expert quality | **Retrain canonical high-quality experts** before collecting (karam used ~10k iters) |
| D5 | Milestone order | **Locomotion first** (mid-goal), **navigation** second — *revised 2026-08-17*: navigation is a **stretch goal outside the thesis claim**, not the end goal |
| D6 | Offline-to-online training | Every DP is trained first from the fixed expert dataset, then corrected on DP-visited states by a frozen privileged teacher. The teacher is training-only. |
| D7 | Navigation order | **Stage 1:** high-level Navigation DP emits a 3-D command to a frozen PPO walker. **Stage 2:** only after Stage 1 is accepted, an end-to-end Navigation DP emits 29-D joint actions directly. The completed 2026-07-14 Stage-1 run was rejected, so Stage 2 remains gated. *2026-08-17: navigation is a stretch goal outside the thesis claim — this ordering is preserved as the design, not as planned work.* |

## Reuse inventory (what already exists)

| Piece | Source | Note |
|---|---|---|
| Depth camera sensor (`CameraSensorCfg`, depth render in the RL loop) | our pinned **mjlab** (`mjlab/sensor/camera_sensor.py`) | EGL rendering already works (we use it for videos) |
| `camera_depth` obs term (58×87, clip [0.3,3.0] m, norm [-0.5,0.5], (B,C,H,W), 7-step latency) | `karam_mjlab/.../velocity/mdp/camera.py` | karam-custom → port |
| Perception env + **distill env** (3 obs groups: `teacher` priv 285-D / `actor` proprio / `camera` depth) | `karam_mjlab/.../velocity/config/g1_perception/{env_cfgs,distill_env_cfg}.py` | adapt to expert-only collector |
| Online DAgger via rsl_rl `Distillation`/`DistillationRunner` (student acts, teacher labels, MSE) | `karam_mjlab/scripts/experimental/train/train_distill.py` | **DP-half** reference (not used in the expert half) |
| PHP depth **CNN encoder** (Conv 1→16→32→64 + GAP → 64-D) | `karam_mjlab/.../g1_perception/rl_cfg.py` (`CNNModel`) | candidate DP visual encoder |
| Eval scripts (`ablate_camera`, `eval_perception`, `measure_collision`, `eval_teacher_terrain`, …) | `karam_mjlab/scripts/experimental/eval/` | adapt for expert/DP eval |
| Blind experts (flat, rough-blind) + privileged (rough/pyramid/inverted) | our `unitree_rl_mjlab` velocity tasks | retrain to canonical quality (D4) |

**Not present anywhere:** the diffusion policy (`diffusion` = 0 files in karam) and any
recorded-trajectory dataset infra (`hdf5`/`zarr` = 0). Those are the genuinely new builds.

## Phased roadmap

### Phase 0 — Enabling spikes (unblockers)

- **P0.1 Depth-render spike. ✅ DONE (2026-07-11).** `CameraSensorCfg` renders depth
  headless (EGL) on `Unitree-G1-Rough`: tensor `(N,58,87,1)` float32 GPU, 100% finite,
  metric depth (mean ~3.4 m), sane ground-plane gradient. Repro:
  `scripts/experimental/depth_render_spike.py` (reads `env.scene[name].data.depth`
  directly, karam head-mount pose). No port needed for the render path.
- **P0.2 Unblock the perception layer. ✅ DONE (2026-07-11).** The layer was already
  synced but blacklisted on a missing factory. Ported `terrain_cfgs.py` (ISAACLAB+PARKOUR),
  added `unitree_g1_isaaclab_rough_env_cfg`, removed the `g1_perception` blacklist entry.
  Verified in-container: `Unitree-G1-Perception` registers; distill/collection env builds
  with `teacher/actor/camera` groups; `camera` depth obs `(B,1,58,87)` 100% finite. Code
  is mounted → no rebuild. Captured as `patches/g1-perception-isaaclab-factory.patch`.
- **P0.3 LeRobot availability + seam. ✅ DONE (2026-07-11).**
  - **Deps → ISOLATE (spike-then-decide).** `uv lock` with `lerobot` added holds the sim
    pins (mjlab 1.2.0 / mujoco 3.5.0 / mujoco-warp 3.5.0 / warp-lang 1.12.0) BUT forces
    **torch 2.12.0 → 2.10.0** (+torchvision/triton/wandb downgrades, +55 pkgs). Torch is a
    critical pin, so lerobot stays **out of the sim image**. Architecture: **sim container
    (torch 2.12) dumps a neutral `.npz` intermediate → a separate lerobot-dp container
    (torch 2.10) assembles the LeRobotDataset.** Sim image untouched (no rebuild).
    - **Env realised as a container (2026-07-12), superseding the spike venv.** The
      isolated lerobot env is now a second image `containers/lerobot/` (GPU-capable,
      `torch 2.10.0+cu126`, `lerobot 0.4.4`), built + shipped like the sim `.sif`
      (podman→`apptainer`). Cluster-native, reproducible (pinned `uv.lock`), on scratch —
      replaces the throwaway `/tmp/lerobot_env` venv. It is also the intended home for the
      Phase-3 DP training (GPU). Assembly runs on a login node via
      `containers/retired/juwels/juwels-assemble.sh` (CPU-only). See `docs/current/deploy.md` §7.
  - **Depth encoding (O1) → lossless `float32` feature `(1,58,87)`.** LeRobotDataset accepts
    a multi-dim float32 feature directly (no video codec, no flatten) — metric depth kept
    lossless.
  - **fps → 50 Hz** locomotion (timestep 0.005 → 200 Hz physics, decimation 4; 1000
    steps/20 s episode). Nav rate (decimation 40 → ~5 Hz) confirmed for Phase 2.
  - **Round-trip PASS:** `collect_dump_spike.py` (sim) → `lerobot_roundtrip_spike.py` (venv)
    writes + reloads 30 frames / 1 episode / 50 fps with depth `(1,58,87)` + state 98 +
    action 29. Isolated lerobot venv: `lerobot 0.4.4`, torch 2.10 cpu.

### Phase 1 — Expert half: LOCOMOTION (complete)

- **P1.1 Canonical experts (D3+D4). ✅ DONE (2026-07-11).** The **5-expert matrix** — `flat`(blind),
  `rough`×{blind, privileged}, `pyramid`(privileged), `inverted`(privileged); blind stair
  variants dropped (hard to learn, low value). Train a **5000-iter first leg**, extending
  a task toward the **10k O4 ceiling only if its curve is still climbing** (O4). Cluster,
  code-rsync only, one job per task: `TASKS="Unitree-G1-Flat" ARGS="--agent.max_iterations=5000
  --agent.run_name=canon-flat" SEED=42 sbatch containers/retired/juwels/juwels-train.sbatch` (repeat per
  task; resume via `RESUME_RUN`/`RESUME_CKPT`). Matrix +
  provenance is tracked in `configs/experts.yaml`. All five stopped at the planned
  5000-iteration first leg and supplied the canonical collection campaign. Per-run
  status remains in [run-overview](../continuous/run-overview.md) G11.
- **P1.2 Collection env. ✅ BUILT + locally validated (2026-07-11).**
  `collect_env_cfg(terrain, mode)` (`.../g1_perception/collect_env_cfg.py`) generalises the
  distill env's `teacher`/`actor`/`camera` groups across the Phase-1 terrains; built from
  the **matching terrain** base env so the expert-facing obs matches the expert's training
  exactly. `mode` selects the group: `blind→actor` (98-D), `privileged→teacher` (285-D).
  Raises `nconmax` (48→512) so contact-heavy terrain doesn't overflow during collection.
- **P1.3 LeRobot recorder. ✅ BUILT + locally validated (2026-07-11).**
  `scripts/collect_expert.py` (sim container) loads the frozen expert like `play.py`
  (`runner.load(..., load_cfg={"actor":True})` → `get_inference_policy`; privileged experts
  remap `obs_groups["actor"]→("teacher",)`), rolls the collector, and dumps per-episode
  `.npz` (real depth `(1,58,87)` + proprio `state` + **real expert action** — the P0.3
  zeros are gone) with a provenance manifest (ckpt sha/task/seed/iters). Optional DART
  `--action-noise` knob (off by default) records the clean action while executing a
  perturbed one. `scripts/assemble_lerobot.py` (lerobot-dp container) builds **per-expert + merged**
  datasets (`observation.depth` lossless float32 `(1,58,87)`, `observation.state` 98,
  `action` 29, 50 fps; merged carries a per-frame terrain/mode `task` tag).
- **P1.4 Dataset validation. ✅ DONE (2026-07-12).**
  `scripts/validate_lerobot.py` (lerobot-dp container) reloads each dataset and asserts feature
  shapes/dtypes, fps, episode boundaries, **non-zero action ranges**, normalised depth
  stats, and spot-renders depth PNGs. The canonical campaign produced the validated
  96k-frame `merged_locomotion` dataset used by P3.1.

### Phase 2 — Expert half: NAVIGATION (end-goal data)

- **P2.1 Nav action-target decision. ✅ RESOLVED (O2, 2026-07-13).** Build both targets
  in order: Stage 1 uses `depth + goal/state → 3-D velocity command`; after its
  acceptance gate, Stage 2 uses `depth + goal/proprio → 29-D joint action`. Existing
  5 Hz command datasets serve only Stage 1. Stage 2 requires a new 50 Hz collector;
  the scaffolded `--action-target end_to_end` rejection is not an implementation.
- **P2.2 Nav collection env. ✅ BUILT (2026-07-12).**
  `nav_collect_env_cfg(terrain)` (`.../g1_perception/nav_collect_env_cfg.py`) builds the
  trained nav flat/obstacles env (training-distribution terrain), attaches the same
  `front_depth` camera as the loco collector, adds a `state` group = nav `actor` minus the
  privileged `height_scan` (9-D goal+proprio), finite 12-s episodes (one goal each), and a
  nav-rate depth latency (1 step @ ~5 Hz). The high-level policy still consumes the full
  privileged `actor` (178-D on obstacles); depth REPLACES the scan for the DP.
- **P2.3 Nav datasets. ✅ 3/4 DONE (2026-07-12).** `collect_expert.py --task-family
  navigation` generalised (task-family/state-group/action-target). Collected + assembled +
  validated on the cluster (`juwels-collect.sbatch` + `juwels-assemble.sh`, fps 5):
  `nav_flat`, `nav_obstacles_flat`, `nav_obstacles_blindrough` (20 eps each) + a
  `merged_navigation` set → `scaldp-datasets/lerobot_nav`. **Follow-on:** the N5 P3O
  safe-collision expert needs the safe_rl dual-format high-level loader
  (`pre_trained_policy_action._load_actor`) — `configs/nav_experts.yaml` `loader: safe`.

### Phase 3 — DP half (active since 2026-07-12)

- **P3.1 First DiffusionPolicy training run. ✅ TRAINED — UNEVALUATED (2026-07-12).** LeRobot's
  `lerobot-train --policy.type=diffusion` on the locomotion dataset, in the GPU
  `lerobot-dp` `.sif` (`containers/retired/juwels/juwels-dp-train.sbatch`). Key wiring resolved: LeRobot
  types features by key/dtype, so depth must be an **`observation.images.depth` image**
  (uint8, PNG) to be CNN-encoded — `assemble_lerobot.py --depth-as-image` builds this
  DP-ready view (depth `[-0.5,0.5]`→uint8, 1→3ch for stock resnet18). Offline-safe
  (`use_imagenet_stats=false`, `pretrained_backbone_weights=None` → no download on the
  offline compute nodes). Smoked locally (loss 1.14→~0.05) + `--network none`; trained on
  `merged_locomotion` (96k frames, 60k steps, batch 64 → loss 1.14→0.006, 12 ckpts on
  scratch; job 14103386, which returned FAILED on a post-training wandb $HOME-quota copy —
  the checkpoints are intact). **Numerically converged but not yet evaluated vs the
  experts — P3.2 is the gate, so this is not a validated milestone.**
  - **Known first-run simplification:** 8-bit depth (vs the lossless-float archive) and a
    3× channel repeat. Lossless-float-depth-as-visual needs a custom encoder / LeRobot
    float-image-stats support — a later refinement.
- **P3.2 Locomotion DP correctness, eval, and correction.** First apply the checkpoint's
  saved LeRobot preprocessor and postprocessor at inference, reset policy history at
  episode boundaries, and run paired expert evaluation. Then make privileged correction
  a required locomotion result: the DP acts, the matched frozen expert labels DP-visited
  states, and the corrected DP is compared with the offline-only DP and expert.
  - **Offline wave done (2026-07-15, jobs 14107736–45):** experts healthy
    (survival 0.86–1.00); **offline DP 0.00 survival in all 5 cells** (~1.5 s
    falls, processors and resets correct). See
    [run-details P3.2](../continuous/run-details.md#P3.2).
  - **Chunking probe done (2026-07-15, 14109276/77): partial rescue.** Same
    checkpoint, inference-time `n_action_steps=1` (the nav Stage-1 regime).
    Paired survival time ~3× (flat +4.63 s CI [+2.25,+7.35]; rough +5.59 s CI
    [+3.52,+7.86]) but survival only 0.10/0.05 — chunked execution is a
    confirmed contributor AND the offline BC policy remains deficient per-step.
    Diagnostic only (offline DP is control-only under O5).
  - **Amendment A1 ratified (user, 2026-07-15):** n_action_steps=1 for
    correction rollouts, corrected eval, and a same-regime offline-control
    re-run (`configs/eval_o5_amendment_nas1.yaml`); per-tick latency is
    explicitly a separate deployment problem. Correction-episode handling was
    pre-declared before data inspection: 25-tick pre-fall trim (A1
    `correction_assembly` block).
  - **A1 executed (2026-07-15, all 24 jobs `0:0`):** offline-control nas1
    re-run (14109740–59, 100 paired seeds/cell) — survival 0.06–0.23 vs 0.00
    chunked, paired Δ survival time +2.85…+8.35 s with all bootstrap 95% CIs
    above zero; probe confirmed at protocol strength, per-step offline BC
    still deficient. Correction collection (14109806–09) — 80 episodes, all
    usable under the declared trim (95% of 33,960 teacher-labeled ticks kept,
    teacher-vs-executed |diff| 0.13–0.21). Corrected assembly done 2026-07-16
    (`assemble_loco_correction.py`: 302,509 frames / 590 episodes / offline
    ratio 0.500, declared trim applied, identical local+scratch builds);
    fine-tune **14110192** COMPLETED `0:0` (20k @ 5e-5 from the hash-verified
    offline final; W&B `scaldp-dp/i4wfsgbd`, synced online 2026-07-16).
  - **P3.2 CLOSED (2026-07-16).** Corrected eval wave **14110202–21** (20
    shards, nas=1, same 100 paired seeds) all `0:0`. Survival
    flat_blind **0.98** / rough_blind 0.48 / rough_priv 0.46 / pyramid 0.34 /
    inverted 0.35. **O5 verdict: flat_blind passes all four gate checks; the
    other four cells fail survival+fall (tracking and base-contact pass
    everywhere) → `o5_accepted: false`.** The same-regime paired
    corrected-vs-offline effect is large and clean in every cell (Δ survival
    +0.20…+0.75, Δ survival time +4.62…+8.92 s, all bootstrap 95% CIs > 0) —
    the correction mechanism works; one 20-episode/terrain round does not
    close the expert gap off-flat. Gate tables: `scripts/summarize_loco_eval.py`
    → `logs/deprecated/loco_dp_eval_corrected/summary.{json,csv}` (local + scratch).
    **W&B evidence-continuation executed** (`scripts/loco_eval_wandb.py`):
    `yyhymw9p` carries the offline (chunked + nas1) panels and `i4wfsgbd` the
    corrected panel + gate keys, each with both tables and one rollout video
    per cell — verified via the W&B API. Thesis framing: chunking effect +
    correction effect are the mechanism findings; flat-only pass is the
    honest gate outcome; per-tick diffusion latency (~0.68 s/call) is a
    separate deployment problem per A1. Post-closure diagnosis (why off-flat
    fails: teacher-observability gap, safety-biased correction labels, gate
    insensitivity to the stand-still mode, data scale):
    [`docs/continuous/loco-p32-intermediate-findings.md`](../reports/2026-07-16-loco-p32-intermediate/README.md).
- **P3.3 Navigation Stage 1 — hierarchical Navigation DP. ✅ COMPLETE; REJECTED
  (2026-07-14).** The 5 Hz `depth + 9-D goal/proprio → 3-D command` offline and
  privileged-corrected policies were trained and evaluated through the identical frozen
  walker. Flat passed. Obstacles failed only the fall gate (`0.10 > 0.09` allowed), so
  `stage1_accepted: false`. Both W&B policy runs include metrics, tables, summaries, and
  one final-checkpoint obstacle rollout. Correction unintentionally reused evaluation
  seeds beginning at `20000`; preserve that caveat and use disjoint splits in any v2.
- **P3.3v2 Stage-1 remediation — ✅ EXECUTED; REJECTED (2026-07-14).** The
  pre-registered single-intervention campaign (drop DP-failure correction episodes;
  disjoint correction seeds 10042+; unchanged gate; O5-ratified 100-seed protocol)
  failed the obstacle gate with CIs excluding zero (fall `+0.06` `[0.01,0.12]`, leg
  collision `+0.10` `[0.04,0.17]` vs teacher) and underperformed the offline control
  on both metrics. Stage 1 is closed as a two-rejection, mechanism-tested negative
  result; see the [v2 result panel](../continuous/run-overview.md#g11-current-result),
  `configs/nav_stage1_v2.yaml` (runs block), and W&B `innnc0er`.
- **P3.4 Navigation Stage 2 — end-to-end Navigation DP (INFRASTRUCTURE BUILT; CANONICAL
  RUN BLOCKED).** Canonical collection requires an accepted Stage-1 result, which the
  completed campaign did not produce. The
  50 Hz environment, accepted-artifact gate, synchronized collector, dataset/training,
  correction, inference, and paired evaluation surfaces are implemented. Offline data
  uses the accepted corrected Stage-1 DP plus walker; correction uses the privileged
  high-level PPO plus walker. Both record every low-level tick:
  depth + 95-D deployable locomotion proprio + 3-D relative goal → 29-D joint action at
  50 Hz. Hold each high-level teacher command for ten low-level ticks. Existing 5 Hz
  navigation data cannot be reinterpreted as this target. Initialize compatible
  locomotion-DP components where useful, add composite-teacher correction, then compare
  Stage 2 directly with Stage 1. Do not launch these surfaces unless a separately
  specified Stage-1 campaign passes the unchanged gate.

### Phase 4 — post-P3.2 follow-up (cluster endgame; sequencing in [thesis-endgame-roadmap](../stale/thesis-endgame-roadmap.md))

Acts on the closed-P3.2 diagnosis
([loco-p32-intermediate-findings](../reports/2026-07-16-loco-p32-intermediate/README.md)); every
campaign needs its own ratified contract before execution, and everything
GPU-bound must land before cluster access expires (≈2026-07-30).

- **C1 — Traversal protocol fix + re-analysis (Finding 4).** Record per-episode
  commanded twist + achieved displacement in `eval_loco_dp.py`; add a
  complied-displacement metric to `summarize_loco_eval.py`; re-run experts +
  corrected policy on the paired seeds. Quantifies the stand-still mode the O5
  tracking gate could not see. Contract: `configs/loco_followup_c1.yaml`.
- **C2 — Iterated correction (Finding 3).** Rounds 2(+3) from the corrected
  policy, whose collection base now survives 0.34–0.98 — labels cover
  locomotion states, testing whether the safety-biased round-1 distribution was
  binding. Round 3 conditional on round-2 paired Δ CI > 0. Contract:
  `configs/loco_followup_c2.yaml`.
- **C3 — History student (Finding 2, student side).** From-scratch retrain on
  the same `loco_corrected` view with longer `n_obs_steps`; pre-declared arm in
  the C2 contract, same paired eval.
- **C4 — Student-realizable supervision (Finding 2, teacher side;
  conditional).** New blind-ish/depth-conditioned teachers → recollect →
  retrain → eval. Launched only if C2 and C3 plateau below the gate with ≥3
  days left; otherwise future-work text. Restricting claims to blind cells is a
  writing decision, not a run.
- **O1b is closed** with Phase 4: no O5 evidence that the 8-bit depth view
  hurts was produced; lossless-float encoding is recorded as future work.

## Implementation plans required

This is the index the spine above feeds: for each remaining workstream, whether a
dedicated implementation plan already exists (execution plans live in `~/.claude/plans/`,
not the repo) or still needs writing. Whole-project scope; adjacent non-G11 goals are
tracked in full in [run-overview](../continuous/run-overview.md) and repeated here only as pointers.

### G11 core

| Workstream | Roadmap ref | Impl. plan | Status / gap |
|---|---|---|---|
| Loco experts + real collection | Phase 1 (P1.1–P1.4) | pipeline built; `curried-cook` reframe (`~/.claude/plans`) | **Done** — canonical `canon-*`/`model_4999` collected → `merged_locomotion`. |
| Nav experts (3 mjlab) | Phase 2 (P2.1–P2.3) | `gentle-spring` (`~/.claude/plans`, executed) | **Done (3/4).** |
| Nav P3O safe-collision expert (4th) | Phase 2 follow-on | **Closed written-only (2026-07-16)** | Its only consumers are gated Stage-2 work; the `loader: safe` path is reported as unbuilt future work ([endgame roadmap](../stale/thesis-endgame-roadmap.md)). |
| **Locomotion DP eval + privileged correction** | Phase 3 (P3.2) | **required** | Eval *stack* built (`b9cea54`), but inference must load saved pre/postprocessors and fix per-episode queue/reset accounting. Write the paired methodology with O5, then compare expert vs offline-only vs corrected DP. |
| Lossless-float depth encoder | Phase 3 refinement | **Deferred — conditional on O1b + O5** | Not required until eval (O5) shows the 8-bit + 3× view measurably hurts; then a custom encoder / LeRobot float-image-stats. |
| **Navigation Stage 1 — hierarchical DP** | Phase 3 (P3.3) | G11 P3.3 implementation plan (executed 2026-07-13/14) | **Canonical run complete; rejected.** Both training/evaluation waves and W&B evidence completed. Flat passed; obstacles failed the fall-rate gate (`0.10 > 0.09`), so Stage 2 remains gated. Preserve the correction/evaluation seed-overlap caveat. |
| Navigation Stage-1 disposition / optional v2 | Phase 3 follow-up | **Decision first; new plan only if v2 is chosen** | Preserve the current run as an immutable negative result. Any v2 must diagnose the five obstacle falls, use disjoint correction/evaluation seeds, and keep the existing gate; it is not a continuation that rewrites P3.3. |
| **Navigation Stage 2 — end-to-end DP** | Phase 3 (P3.4) | repository implementation (2026-07-13) | **Infrastructure complete; canonical run gated.** True 50 Hz 98→29 collection/training/correction/evaluation is built and hash-bound to the accepted Stage-1 result. Never reuse 5 Hz labels. Current run status: [G11 register](../continuous/run-overview.md). |
| DP privileged-correction loop | Phase 3 (P3.2–P3.4) | Stage-1/Stage-2 navigation paths implemented | Navigation correction is built for both stages; locomotion P3.2 remains. Preserve offline-only controls and remove teachers at inference. |

### Adjacent (non-G11) — canonical home is [run-overview](../continuous/run-overview.md)

| Workstream | Ref | Impl. plan | Status |
|---|---|---|---|
| N5 constrained-P3O nav baseline | run-overview Next Action 3 | execution (`juwels-safe-train`), no new plan | **Ran → 6 h TIMEOUT 2026-07-11 (job 14101270); needs resume or result assessment.** |
| G5 reward-vs-PPO writeup | run-overview / G5 | thesis writeup, no code plan | Pending (sync-independent). |
| G6/G7 FastSAC/FastTD3 tuning | run-overview | deferred | Revisit only if needed. |
| G8 TruDi | — | deferred | Plan only once code exists. |
| G10 final eval / visualization | — | deferred | Define after the main run matrix + DP eval. |

## Open decisions (consolidated)

Supersedes the earlier O1–O4 list; folds in the DP-half items surfaced since. Does not
block the expert half.

| # | Decision | Status | Detail / next |
|---|---|---|---|
| O1 | Depth encoding (archive) | **Resolved (P0.3)** | Lossless `float32 (1,58,87)`; LeRobot isolated from the sim image (torch pin) — sim dumps `.npz`, the lerobot container assembles. |
| O1b | Depth-as-DP-visual | **Closed (2026-07-16)** | No O5 evidence that the 8-bit + 3× view hurts was produced before P3.2 closed; lossless-float-as-visual is future-work text (Phase 4 note). |
| O2 | Nav action target | **Resolved (2026-07-13)** | Build both in order: Stage 1 predicts 3-D commands at 5 Hz over a matched PPO walker; Stage 2 predicts 29-D joints at 50 Hz after Stage-1 acceptance and new synchronized collection. |
| O3 | Covariate shift | **Resolved (2026-07-13)** | Privileged correction is required after each offline DP baseline. The DP acts while the frozen teacher labels visited states; report offline-only and corrected controls. DART remains an optional collection aid, not a substitute. |
| O4 | Expert iter budget | **Resolved (2026-07-11)** | 5000-iter first leg / 10k ceiling (`rl_cfg` default 10001 / karam ~10k); all 5 loco experts stopped at 5k. Recorded in `configs/experts.yaml`. |
| O5 | Eval success criteria | **Ratified (2026-07-14)** | `configs/eval_o5.yaml` (`ratified: true`) + `docs/continuous/eval-contract-o5.md`. Thresholds: survival ≥0.90× expert, fall/base-contact ≤ expert +5 pp, tracking error ≤1.5× expert; **100 paired seeds/cell**; offline DP is a reported control only (does not gate). P3.2 may now launch under this contract. |
| O6 | Navigation Stage-1 disposition | **Closed (2026-07-14): v2 executed and REJECTED** | The authorized v2 (`configs/nav_stage1_v2.yaml`) ran as one bounded pass and failed the obstacle gate credibly at n=100: corrected fall `0.07 > 0.06` (diff vs teacher `+0.06`, CI `[0.01, 0.12]`) and leg collision `0.11 > 0.06` (diff `+0.10`, CI `[0.04, 0.17]`); flat passed. v2-corrected is also worse than the offline control on both metrics — the correction fine-tuning procedure itself degrades obstacle safety, beyond the failure-episode labels the filter removed (fresh disjoint-seed round reproduced 3/20 DP-failure episodes, all dropped). Stage 1 stands as a two-rejection, mechanism-tested negative result (`docs/reports/2026-07-14-nav-stage1-failure/README.md`); Stage 2 remains gated; no v3 without new authorization. Evidence: W&B `innnc0er`; run block in the v2 registration. |

**Adjacent (non-G11):** safe-RL cost set — **decided** (keep `base_orientation` +
`self_collision` loco / 3-cost nav; add others only on unsafe traces); N5 runtime cost
contract — confirm at (re)launch; G10 eval scope — deferred.

## Cross-references

- Blind vs exteroceptive walker contract, nav hierarchy: `docs/continuous/run-overview.md`
  (Navigation Notes), `docs/continuous/run-details.md` (N1–N5).
- karam perception/distill layer: `karam_mjlab/src/tasks/velocity/config/g1_perception/`,
  `karam_mjlab/scripts/experimental/{train,eval}/`, `karam_mjlab/doc/{representation_models,evaluations}.md`.
- Port workflow (patches over the submodule): `patches/README.md`,
  `.agent/skills/upstream-sync.md`.
