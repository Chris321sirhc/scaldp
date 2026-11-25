# Three policy-training modes: current capability and limits

> **SUPERSEDED 2026-08-24** All seven ranked parity repairs in
> `docs/reports/2026-08-23-trudi-upstream-parity/README.md` section 3 landed in commits `495c61e` and
> `e2412e2`. These repairs do not by themselves establish full paper parity.
> **Settled terminology (Phase 1, 2026-08-23).** **Base TruDi — paper-aligned
> reverse-trajectory-KL profile** is the canonical target and current repaired objective;
> the seven ranked parity repairs landed 2026-08-24, so full paper parity is still not claimed `C-TruDi`, `CTrudi*`,
> and `ctrudi` are compatibility names across legacy/current/future checkpoint profiles.
> **Base TruDi — forward-trajectory-KL profile** is implemented and locally smoke-verified
> from the hash-pinned upstream archive launcher path, but has not been trained/evaluated
> as a campaign. It reproduces the separately old-sampled, mean-only
> `forward_kl_surrogate` archive-forward-cost calculation, not full mathematical forward
> KL, and no reported upstream-run provenance is claimed. The current **action-matching
> TruDi implementation** is a preliminary privileged-observation control: one
> canonical-reverse policy with an oracle-routed PPO teacher action-distance reward, no
> deployment terrain labels, per-teacher heads, or KD. Its final successor must consume
> deployable 98-D proprioception plus a direct delayed monocular `1x58x87` depth image at
> seven control-step latency; the PPO teacher remains privileged at 285-D and the critic at
> 300-D during training. The queued control is not the thesis-final student.
> The currently trainable
> `MultiTeacherStudent` implementation is a retained **multi-head KD candidate**, not the
> action-matching design. It shares primitives with Base TruDi but uses a legacy
> pre-canonical graph/trainer and four routed heads, so it is **NOT congruent with the
> current canonical reverse Base TruDi implementation**. It is exploratory infrastructure
> only, not a Base control or action-matching evidence. The teacher is an oracle-routed PPO teacher ensemble, not a
> learned MoE. Four terrain runs are independent base policies, never four heads.

Supervisor-facing baseline for the three diffusion-policy modes in this repository:

1. independent Base TruDi per-terrain policies trained by online reinforcement learning
   (exploratory infrastructure; legacy evidence names them `ctrudi`);
2. a preliminary privileged-observation action-matching TruDi control, with a separate
   direct-depth successor as **the thesis contribution**;
3. the earlier LeRobot DiffusionPolicy trained primarily by behavioral cloning
   (a comparison baseline, to be retrained on the four current noisy terrains under the
   final contract).

This document describes the method and current stack. Current experimental status
remains canonical in the [Run Register](../continuous/run-overview.md): G11 for LeRobot DP and G12
for Base TruDi and the student candidates.

## Executive comparison

| Mode | Where training states come from | Learning signal | Needs expert demonstrations? | Current state |
|---|---|---|---|---|
| Base TruDi per-terrain policies | Each independent base policy acts in the simulator | Environment reward through a distributional critic | No | Train/eval/resume/Viser infrastructure verified; legacy `ctrudi` runs retain their identity |
| Action-matching TruDi control | One preliminary privileged student policy acts in the simulator | Task reward plus oracle-routed PPO teacher action-distance shaping reward | No fixed demonstration dataset; teachers are queried online | `6708727` is a KIT mechanics smoke only; `6708749` FAILED exit 134 after `00:13:35` with `model_10485760.pt` saved at 10,485,760 transitions; recovery `6708830` is PENDING with monitor-current disabled; no root cause or final-student result |
| Multi-head KD candidate | Candidate stack acts through one selected head | Environment reward plus routed PPO diffusion-KD loss | No fixed demonstration dataset | Currently trainable retained candidate; legacy pre-canonical graph/trainer with four routed heads; not congruent with current canonical Base, not a Base control or action-matching evidence |
| LeRobot DiffusionPolicy | Initially a fixed dataset of PPO expert trajectories; correction data later comes from DP-visited states | Supervised diffusion denoising against expert actions | Yes for the offline baseline; online teacher labels for correction | Full locomotion campaign completed; corrected policy passes flat only |

The shortest distinction is:

```text
Base TruDi per-terrain:   act -> reward -> critic -> improve policy
Action-matching student:  act -> reward + oracle teacher action distance -> improve policy
Multi-head KD candidate:  act -> reward + routed KD target -> improve candidate
LeRobot offline DP:       read saved (observation, expert action) -> imitate action
```

## Shared locomotion contract

All three modes ultimately produce 29 normalized G1 joint-position targets at 50 Hz.
The 98-D proprioceptive state is ordered as:

| Term | Dimension |
|---|---:|
| base angular velocity | 3 |
| projected gravity | 3 |
| commanded planar velocity/yaw | 3 |
| gait phase | 2 |
| relative joint position | 29 |
| joint velocity | 29 |
| previous action | 29 |
| **Total** | **98** |

The privileged height scan adds 187 ray values, giving a 285-D actor/teacher input.
The Base TruDi critic adds 15 more values—base linear velocity 3, foot height 2, foot air
time 2, foot contact 2, and foot contact forces 6—for a 300-D critic input.

The training command space is forward and yaw only: `lin_vel_y=(0,0)`. In these
locomotion tasks the commanded velocity is the goal. There is no navigation waypoint
or target pose.

---

## Mode 1 — independent Base TruDi per-terrain policies (exploratory)

### What it is

Four separate base policies learn directly from simulator reward. They are independent
policies, not four heads of a unified model:

| Terrain | Environment | Actor input | Critic input | Output |
|---|---|---:|---:|---:|
| Stairs | `Unitree-G1-Stairs` | 285 | 300 | 29 |
| Slopes | `Unitree-G1-Slopes` | 285 | 300 | 29 |
| RandomRough | `Unitree-G1-RandomRough` | 285 | 300 | 29 |
| Waves | `Unitree-G1-Waves` | 285 | 300 | 29 |

Each actor sees proprioception plus the simulator height scan. Each critic sees the
same locomotion state plus the 15 privileged quantities above. No PPO checkpoint,
camera image, demonstration, or teacher action is used during specialist training.

```text
285-D actor observation -> eight-step Base TruDi actor -> 29-D action
                                                      -> simulator
300-D critic observation + action -> distributional critic -> reward/value signal
```

The supplied PPO policies are the oracle-routed teacher ensemble for the preliminary
action-matching control and its final depth successor, as well as comparison baselines. They
are not a learned MoE.

### What works today

| Capability | State |
|---|---|
| Four specialist environments | Real simulator reset/step verified at `285/300/29`, 50 Hz |
| Base TruDi rollout and repaired update | Verified in the simulator; **SUPERSEDED 2026-08-24:** All seven ranked parity repairs in `docs/reports/2026-08-23-trudi-upstream-parity/README.md` section 3 landed in commits `495c61e` and `e2412e2`. These repairs do not by themselves establish full paper parity. |
| Checkpoint save/reload/continue | Verified for complete training state; new process starts a fresh simulator |
| Per-terrain capacity preflight | Implemented for each terrain: `4096 -> 2048 -> 1024` environments; no shared four-task capacity claim |
| Four-task sequential launcher | Implemented; invokes the per-terrain preflight separately |
| SDE evaluation | Implemented |
| Fixed-seed ODE evaluation and Viser | Implemented |
| Local inference latency | ODE p95 `3.99 ms` on the RTX 4070, below the 20 ms control period |
| Learned policy quality | Unknown; historical legacy-`ctrudi` 50M campaigns exist, but no valid repaired-profile result exists |

### Local feasibility

The local RTX 4070 SUPER is a reasonable training device for this mode.

| Target | Assessment |
|---|---|
| One 50M specialist overnight | Plausible; needs at least 1,157 transitions/s for a 12-hour run |
| Four sequential per-terrain policies in one night | Uncertain; each terrain needs its own capacity preflight and timing check |
| Practical expectation | One specialist per night initially; roughly 2–4 nights for all four |

The earlier smoke was not a production timing test: it used 4 rollout steps, one epoch,
and one minibatch instead of `128 / 4 / 128`. Run one full-shaped iteration before
quoting an ETA.

### Commands available now

```bash
# Validate all four environments and one short lifecycle.
make -C containers trudi-env-smoke
make -C containers trudi-smoke

# Select capacity on the actual compute GPU.
make -C containers trudi-preflight \
  TASK=Unitree-G1-Stairs CONFIG=configs/trudi/stairs.yaml

# Run all four sequentially; each terrain is capacity-preflighted separately.
make -C containers trudi-train-four
```

Full commands, resume details, call stacks, provenance, and tuning locations are in
the [Base TruDi runbook](trudi-runbook.md).

### Main limitation

This mode is technically runnable but scientifically unmeasured. Historical
legacy-`ctrudi` campaigns reached 50M transitions under an older/drifted profile, but
there is no valid repaired-profile result. The next evidence is one repaired-profile
learning curve and its 5M-transition evaluation, followed by four completed 50M runs.

---

## Mode 2 — action-matching TruDi student (the thesis contribution)

### What it is

The current implementation is the privileged-observation control exercised by KIT mechanics
smoke `6708727`; job `6708749` is its preliminary/exploratory 250M-transition control run and
failed before establishing an outcome, while recovery `6708830` resumes its checkpoint with
monitor-current disabled. Neither is the thesis-final student regardless of result. The final student is a separate
successor that must consume direct delayed monocular depth as well as proprioception.

This is a hybrid online method, not ordinary behavioral cloning. One student policy visits
states by executing its own actions. At each valid visited state it receives the simulator
reward plus an action-distance reward from the oracle-routed PPO teacher ensemble:

```text
r_total = r_task - lambda * d(a_student, a_teacher)
```

The distance term is reward shaping, not a KD loss: it penalizes the student/teacher action
distance. There are no per-teacher heads, and oracle labels select the teacher only during
training-time target generation. The legacy multi-head candidate retains its direct KD
loss separately; do not conflate the two objectives. That candidate shares primitives with
Base TruDi but retains a legacy pre-canonical graph/trainer and four routed heads. It is
exploratory infrastructure only, not a congruent canonical Base implementation, a Base
control, or evidence for this action-matching path.

### Exact teacher routing and inputs

All four supplied PPO teachers are privileged policies. Each receives the same 285-D
structure: 98-D proprioception plus the clean 187-D simulator height scan.

| Terrain label | Routed teacher | Teacher input | Teacher target |
|---:|---|---|---|
| 0 | Stairs `stairs/model_1999.pt` | Stairs 285-D observation | deterministic 29-D mean action |
| 1 | Slopes `slopes/model_1999.pt` | Slopes 285-D observation | deterministic 29-D mean action |
| 2 | RandomRough `random_rough/model_1999.pt` | RandomRough 285-D observation | deterministic 29-D mean action |
| 3 | Waves `waves/model_1999.pt` | Waves 285-D observation | deterministic 29-D mean action |

The exact paths and hashes are in `configs/karam_specialists/artifacts.json`. The retired
`wave_transfer`/`teacher_v2` inputs are not part of the current teacher set.

The oracle-routed PPO comparison arm may need terrain-family labels during both training
and evaluation. The final depth successor's deployment interface is label-free; its
training-time teacher queries remain oracle-routed.

### Student-side inputs

The current preliminary control has one privileged policy. Its final successor is a separate
multimodal student:

| Component | Preliminary control / final successor input | Output/use |
|---|---|---|
| one canonical-reverse TruDi policy | Preliminary: 285-D privileged actor observation; final: deployable 98-D proprioception plus direct delayed monocular `1x58x87` depth image | 29-D action |
| reward critic | 300-D privileged critic observation plus action during training | action-matching reward/value signal |
| oracle-routed PPO teacher ensemble | training-only terrain-family label plus privileged 285-D teacher observation | action-distance reward target |

Teachers, oracle terrain labels, and the 300-D critic observation are not deployment inputs.
The final depth student uses seven control-step camera latency under the G11 contract. The
oracle route is not a learned MoE, and neither student requires a learned router. The direct
depth successor cannot resume or use scan-based checkpoints and needs a new throughput/capacity
gate; it does not depend on the unavailable stereo-reconstruction path.

### What works today

| Capability | State |
|---|---|
| Load/hash/freeze four PPO teachers | Verified |
| Validate common `285 -> 29` contract | Verified with the real artifacts |
| Teacher-side route a batch by terrain label | Unit-tested |
| Multi-head KD candidate (`MultiTeacherStudent`) | Currently trainable; implemented and unit-tested as a retained candidate, but not congruent with current canonical Base TruDi and not valid Base-control or action-matching evidence |
| Action-distance reward for the action-matching student | Implemented in the preliminary privileged control; not final-depth evidence |
| Student-visited simulator collection for the action-matching student | Implemented for the preliminary privileged control; final depth successor separate |
| Reward critic/update for the action-matching student | Implemented for the preliminary privileged control; final depth successor needs its own capacity gate |
| Training-time oracle labels for the action-matching student | Used only by the preliminary control and teacher-side training path |
| Learned router for the action-matching student | Not required by the one-policy design |
| End-to-end checkpoint/launcher/evaluator for the action-matching student | Exists for the preliminary privileged control; final depth successor is not wired |

The current action-matching command exercises only the preliminary privileged control; it is
not a final depth-student training launch:

```bash
podman run --rm --device nvidia.com/gpu=all --ipc=host \
  -e PYTHONPATH=/workspace:/workspace/unitree_rl_mjlab \
  -v "$PWD:/workspace" -w /workspace \
  unitree-rl-mjlab:latest \
  python -m unittest \
    tests.trudi.test_trudi.StudentAndPerceptionTests.test_teacher_routing \
    tests.trudi.test_trudi.StudentAndPerceptionTests.test_student_kd_schedule_and_task_selection -v
```

There is no final depth-student training command yet.

### Local feasibility

The preliminary privileged control has been mechanics-smoke tested. The final depth successor
requires a new multimodal actor, rollout storage, evaluator, and throughput/capacity gate
before a campaign can be benchmarked.

Once implemented, its cost should be in the same broad order as a Base TruDi campaign:
only one PPO teacher is queried per environment, and a PPO MLP is cheaper than the
one-policy diffusion actor. Mixed-terrain simulation may reduce the environment count
that fits in 12 GB. A rough planning range is one to three nights for a full student
campaign, but confidence is low until a production-shaped update is measured.

### Perceptual deployment is the final-student boundary

The current `6708749` control is privileged and preliminary. The final successor must use
deployable 98-D proprioception plus one direct delayed monocular depth image, `1x58x87`, with
seven control-step latency. The PPO teacher keeps its privileged 285-D height scan and the
critic remains privileged at 300-D during training. This direct camera contract does not use
the unavailable stereo-reconstruction path.

### Main limitation

The final depth student is not yet launch-ready. The privileged `6708749` control must remain
classified as preliminary mechanics evidence only; its result cannot establish the final
student. The successor needs separate multimodal actor/storage/evaluator integration and a
new throughput/capacity gate. The multi-head KD stack remains a separate candidate and must
not be used as evidence for this path.

---

## Mode 3 — LeRobot DiffusionPolicy behavioral cloning

### What it is

The initial policy is trained offline from a fixed set of expert trajectories:

```text
frozen PPO expert acts
  -> record depth + deployable proprioception + clean expert action
  -> assemble LeRobotDataset
  -> train DiffusionPolicy to denoise expert action sequences
```

There is no simulator reward in the offline DP loss. A low training loss means the
saved actions were fitted; it does not prove closed-loop locomotion.

The later correction stage is still supervised training, but it changes where the
training states come from:

```text
DP acts and visits its own states
  -> frozen teacher labels those states
  -> mix offline and correction frames 1:1
  -> fine-tune the DP by supervised denoising
```

This correction resembles DAgger data collection. It is not C-TruDi because reward is
not part of the policy update.

### Exact five-expert collection matrix

| Expert | Terrain | PPO actor receives | Recorded student state | Recorded label |
|---|---|---|---:|---:|
| `flat_blind` | Flat | 98-D proprioception | 98 | 29-D action |
| `rough_blind` | Rough | 98-D proprioception | 98 | 29-D action |
| `rough_privileged` | Rough | 98-D proprioception + 187-D height scan = 285 | 98 | 29-D action |
| `pyramid_privileged` | Pyramid | 285-D privileged observation | 98 | 29-D action |
| `inverted_privileged` | Inverted Pyramid | 285-D privileged observation | 98 | 29-D action |

The expert always receives the observation group matching its own PPO training. The
student never receives the teacher height scan. Every collected frame contains:

| Field | Exact representation |
|---|---|
| depth archive | float32 `1x58x87`, clipped to 0.3–3.0 m and normalized to `[-0.5,0.5]` |
| student state | 98-D proprioception |
| target | clean deterministic expert action, 29-D |
| frequency | 50 Hz |
| camera | torso-mounted, 58-degree vertical field of view, fixed seven-control-step latency |

Optional action noise affects the executed action but not the recorded clean label.

### What LeRobot actually consumes

The lossless one-channel depth archive is converted into a DP-ready visual view:

| DP input/output | Contract |
|---|---|
| visual input | depth quantized to uint8 and repeated into `3x58x87` for the stock ResNet-18 |
| state input | 98-D proprioception |
| observation history | two observation steps |
| action horizon | 16 steps |
| nominal executed chunk | eight actions = 160 ms open loop at 50 Hz |
| diffusion sampling | trained with 100 denoising steps |
| output | 29-D joint action per control step |

At deployment the policy needs depth and 98-D state only. It does not need the PPO
teacher, height scan, terrain label, or privileged critic observation.

### What was completed

| Stage | Result |
|---|---|
| Canonical experts | Five PPO experts trained for 5,000 iterations |
| Offline dataset | 100 episodes, about 96k frames, assembled and validated |
| Offline DP | 60k updates, batch 64, LR `1e-4`; loss `1.14 -> 0.006` |
| Offline closed-loop result | Chunked execution survival 0.00 in every cell; per-step survival 0.06–0.23 |
| Correction data | DP-visited states labeled by matched teachers; 80 episodes |
| Corrected dataset | 302,509 frames, 590 episodes, 50/50 offline/correction |
| Corrected fine-tune | 20k updates at LR `5e-5`; loss `0.050 -> 0.011` |
| Corrected result | Survival `0.98/0.48/0.46/0.34/0.35`; flat passes, four off-flat cells fail survival/fall gates |

Two findings are well supported:

1. Executing an eight-action chunk hurts balance; per-step replanning materially
   improves survival time.
2. One teacher-correction round materially improves every terrain but does not close
   the off-flat expert gap.

### What is available locally

| Artifact/capability | Local state |
|---|---|
| `merged_locomotion` dataset | Present, about 201 MB |
| Offline DP checkpoint | Present, about 1.1 GB run directory |
| Corrected DP checkpoint/training state | Present, about 3.0 GB run directory |
| Flat PPO expert | Present |
| Rough-blind, rough-privileged, pyramid, inverted PPO experts | Missing at the paths in `configs/experts.yaml` |
| Sim and LeRobot container workflows | Implemented and previously locally smoked |
| Existing evaluation results/videos | Present from the completed campaign |

Therefore:

- the existing offline or corrected DP can be inspected locally;
- the existing merged dataset can be used for a local retraining experiment;
- the complete dataset cannot be recollected locally until four expert checkpoints are
  restored or retrained;
- the full five-cell expert-paired evaluation cannot be rerun locally until those
  checkpoints are restored.

The newer Stairs/Slopes/RoughOnly/Waves teachers are not substitutes for the old
Flat/Rough/Pyramid/Inverted expert matrix: they represent different tasks and datasets.

### Local feasibility

The canonical 268M-parameter DP trained for 60k steps on an A100 in about 75 minutes at
roughly 13 updates/s. The RTX 4070 passed local training smokes, but the full batch-64
campaign was not timed locally.

| Work | RTX 4070 assessment |
|---|---|
| Train 60k offline updates | Plausibly 4–10 hours if the model/batch fits; overnight is reasonable |
| Fine-tune 20k corrected updates | Roughly 1.5–4 hours |
| Recollect 100 expert episodes | Likely within a few hours after missing experts are restored |
| Small closed-loop smoke or Viser | Feasible locally |
| Full 5-cell x 100-seed corrected evaluation | Not sensible overnight; prior A100 shards total tens of GPU-hours |

Batch 64 may be tight in 12 GB. Reducing it to 16 or 32 is a new resolved training
configuration and should be recorded; it is not byte-for-byte reproduction of the
canonical run.

The trained 100-step sampler took about 0.68 seconds per action call on an A100 in the
per-step regime. The RTX 4070 will not make that a 20 ms real-time controller. Reducing
inference steps is a separate approximation that must be evaluated, not silently used
as proof of deployment readiness.

### Commands available now

Inspect the corrected policy locally with the evaluated per-step action regime:

```bash
scripts/view.py --family dp --terrain rough \
  --ckpt logs/dp/dp_loco_corrected/train/checkpoints/last/pretrained_model \
  --n-action-steps 1 --inference-steps 100
```

This is faithful but slow. For interactive diagnostics, `INFERENCE_STEPS=10` is faster
but is not the trained/evaluated 100-step sampler.

Retrain the offline DP locally from the existing dataset:

```bash
mkdir -p logs/dp/local_locomotion
podman run --rm --device nvidia.com/gpu=all --ipc=host \
  -v "$PWD/datasets/lerobot_dp/merged_locomotion:/workspace/dataset:ro" \
  -v "$PWD/logs/dp/local_locomotion:/workspace/outputs" \
  -v "$PWD/.cache:/root/.cache" \
  -w /workspace lerobot-dp:latest \
  lerobot-train \
    --dataset.repo_id=scaldp/merged_locomotion \
    --dataset.root=/workspace/dataset \
    --dataset.use_imagenet_stats=false \
    --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
    --policy.vision_backbone=resnet18 \
    --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 \
    --policy.drop_n_last_frames=7 --policy.num_train_timesteps=100 \
    --policy.optimizer_lr=0.0001 \
    --output_dir=/workspace/outputs/train \
    --batch_size=64 --steps=60000 --save_freq=5000 --log_freq=200 \
    --seed=42 --num_workers=8 --wandb.enable=false
```

If batch 64 OOMs, first run a short timing probe with batch 32 and a separate output
directory. Do not overwrite the existing canonical checkpoint.

### Main limitation

The stack is complete enough to reproduce training and inspect artifacts, but the
method's core limitation is empirical: supervised action fitting does not reliably
recover off-flat closed-loop balance. It also has a serious inference-latency problem
at the evaluated 100-step sampler.

---

## Direct observation and supervision comparison

| Question | Base TruDi per-terrain | Action-matching TruDi student | LeRobot DP |
|---|---|---|---|
| Who controls the simulator during training? | Independent base policy | One student policy | Expert during offline collection; DP during correction |
| Actor/student input | 285-D proprio + height scan | Preliminary: 285-D privileged; final: 98-D proprio + direct delayed monocular `1x58x87` depth | depth `3x58x87` + 98-D state, two steps |
| Critic input | 300-D privileged | 300-D privileged during training | No RL critic |
| Teacher input | None | Oracle-routed PPO teacher receives matching 285-D observation | 98-D blind or 285-D privileged, depending on expert |
| Supervision | Reward/value | Reward/value plus teacher action-distance reward | Teacher action only |
| Fixed demonstration dataset | No | No | Yes for offline stage |
| Teacher required during deployment | No | No | No |
| Terrain label required during deployment | No | No; oracle labels are training-only | No |
| Current perceptual deployment | No; height scan required | Preliminary control: no; final successor: direct delayed monocular depth | Yes in interface terms, but too slow and off-flat policy rejected |

## Current limitations to report

1. **Base TruDi per-terrain RL is exploratory infrastructure, not a planned teacher
   source.** Existing legacy-`ctrudi` evidence is retained under its old identity; the
   oracle-routed PPO ensemble is the teacher source.
2. **The final depth student is not launch-ready.** The preliminary privileged control has
   the one-policy mixed-family rollout, action-distance reward trainer, terrain-label
   plumbing, and campaign checkpoint/evaluation integration; the final successor still needs
   separate multimodal actor/storage/evaluator integration and a new throughput/capacity gate.
   The multi-head KD stack is only a retained candidate.
3. **The final student must use direct camera depth.** It is a separate successor to the
   privileged control and does not depend on the unavailable stereo-reconstruction path.
4. **LeRobot DP improved but did not meet the all-terrain gate.** Flat passes; rough,
   rough-privileged, pyramid, and inverted fail survival/fall requirements.
5. **LeRobot DP inference is not real time at the evaluated setting.** Per-step control
   is behaviorally better but approximately 0.68 s/call on A100 versus a 20 ms period.
6. **Four original LeRobot PPO experts are not currently local.** Existing datasets,
   DP checkpoints, results, and videos are local; recollection and paired reruns need
   the missing experts restored.
7. **The local 4070 is useful but serial.** It is suitable for one Base TruDi per-terrain run
   overnight or one LeRobot training job, not the entire experiment/evaluation matrix
   in a single night.

## Recommended near-term sequence

1. Benchmark one production-shaped Base TruDi iteration on the RTX 4070.
2. Train Stairs to its first 5M evaluation; inspect learning, finite-value gates, critic
   support usage, and measured ETA.
3. If healthy, finish Stairs and run the other three per-terrain policies sequentially.
4. Evaluate the legacy-`ctrudi` Base TruDi profile and matching current PPO teachers on identical seeds.
5. Keep the currently trainable multi-head KD candidate separate; treat `6708749` as
   preliminary privileged mechanics evidence. Resolve its current failure first, then
   implement the direct-depth successor as the next W-3 task. This ordering is preliminary
   until the active diagnosis closes.
6. Gate the direct-depth successor on its new multimodal throughput/capacity measurement.
7. Treat additional LeRobot correction as a separate decision: the existing campaign
   already establishes both a useful correction effect and a remaining off-flat gap.

Before the compute campaign, the bounded local PPO viewing/comparison/oracle-routing
work is specified separately in the
[PPO visualization plan](../reference/ppo-router-visualization-plan.md).

## Sources of truth

| Topic | Repository source |
|---|---|
| Base TruDi operator workflow and tuning | `.agent/references/trudi.md` (commands and tuning); `docs/current/trudi-runbook.md` (rationale and limits) |
| PPO teacher visualization plan | `docs/reference/ppo-router-visualization-plan.md` |
| Base TruDi code provenance/license boundary | `trudi/THIRD_PARTY.md` |
| Current teacher configs and hashes | `configs/karam_specialists/artifacts.json` |
| Multi-head candidate objective | `trudi/student.py`, `trudi/teachers.py` |
| Action-matching objective | `r_total = r_task - lambda d(a_student,a_teacher)`; current preliminary privileged control; final depth successor separate |
| Final depth contract | Deployable 98-D proprioception plus direct delayed monocular `1x58x87` depth image at seven control-step latency |
| Five original LeRobot experts | `configs/experts.yaml` |
| Exact collection observation routing | `unitree_rl_mjlab/src/tasks/velocity/config/g1_perception/collect_env_cfg.py` |
| Offline dataset assembly | `scripts/assemble_lerobot.py` |
| LeRobot training recipe | `containers/retired/juwels/juwels-dp-train.sbatch` |
| Correction/evaluation protocol and result | `configs/eval_o5.yaml`, `configs/eval_o5_amendment_nas1.yaml` |
| Full execution evidence | `docs/continuous/run-details.md#P3.2`, `docs/continuous/run-details.md#T1` |
