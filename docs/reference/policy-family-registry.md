# Policy family registry

`trudi.registry.resolve_family(family, task_id, observation_schema=None,
supervision=None)` returns an immutable description of the existing task,
observation consumers, policy, trainer, teacher, loader and launch config.
It imports neither PyTorch nor the simulator. `SymbolRef.resolve()` imports a
referenced definition only when a caller explicitly asks for it.

```sh
python -m trudi.registry list
python -m trudi.registry describe --family scan_ppo --task Ant-Flat
python -m trudi.registry describe --config configs/families/depth-stairs-kd.json
python -m trudi.registry describe --family depth_student \
  --task Unitree-Go2-Stairs-G1Cmd-Depth --supervision zero_kd
```

Family names select navigation rows. They do not change checkpoint profiles,
loader keys, environment ids, launchers or run names. Unknown families, tasks,
supervision modes and incompatible schemas fail before runtime imports. The
registry describes current task contracts; existing checkpoint loaders retain
historical schema support and their own validation gates.

| Family | Existing policy/trainer owners | Supervision |
|---|---|---|
| `scan_ppo` | rsl_rl MLPModel; nested VelocityOnPolicyRunner | none |
| `depth_ppo` | rsl_rl CNNModel; nested VelocityOnPolicyRunner | none |
| `privileged_depth_ppo` | rsl_rl MLPModel on critic observations; nested VelocityOnPolicyRunner | none |
| `trudi` | DiffusionActor; canonical Base factory | none |
| `forward_trudi` | DiffusionActor; forward Base factory | none |
| `candidate_a` | DiffusionActor; canonical Base factory | guided_kd, zero_kd |
| `gaussian` | GaussianActor; Gaussian Base factory | guided_kd, zero_kd |
| `action_matching` | DiffusionActor; ActionMatchingTrainer | action_matching |
| `depth_student` | DiffusionActor with DepthEncoder; canonical Base factory | guided_kd, zero_kd |
| `depth_dagger` | CNNModel; DepthDaggerRunner | blocked for current task contract |
| `dppo` | DiffusionActor; DiffusionPPO | correctness smoke only |
| `multihead_student` | MultiTeacherStudent; MultiTeacherStudentTrainer | retained multihead_kd |

`list` prints the exact supported tasks for each family. A row describes structural
compatibility, not a successful training result. Existing launchers still merge
and validate YAML, resolve artifacts and apply experiment overrides. A descriptor
with no exact shipped `launch_config` requires a caller-supplied training config.
Gaussian Ant, for example, requires the Gaussian profile/config changes used by
its existing tests; its Candidate A YAML is not a Gaussian launch default.

The native recipe owner remains `mjlab.tasks.registry.load_env_cfg(task_id)`:
inspect `.observations`, `.rewards` and `.actions` on that config. PPO network and
algorithm settings come from `load_rl_cfg(task_id)`. Both are in the pinned
`unitree_rl_mjlab` gitlink. The descriptor names the existing scaldp override owners
and bounds resolver; it does not reproduce numerical YAML values or hash a merged
experiment. P8 adds student history in `trudi.observations.window_buffer` and privileged
teacher inputs in `trudi.observations.inputs`; native mjlab observation terms/groups
retain their existing contracts.

Depth stairs uses actor+camera for both the student and native PPO teacher, with
5093 packed teacher values; the critic gets 1222 values. Depth diffusion still
loads through persisted key `ctrudi`. P8 also registers managed-eval loaders `go2_depth_trudi` and
`go2_depth_gaussian` for the stamped depth diffusion and Gaussian variants. Action matching retains loader `trudi_student`;
the retained multi-head candidate has no advertised checkpoint loader. DPPO's
persisted loader remains a fail-closed stub, so its descriptor advertises none.

Current mixed-depth KD and DAgger cannot resolve as training rows: their routed
scan teachers require 234 inputs, while schema-2 environments return actor+camera
teacher inputs (5093). The DAgger family remains discoverable with this blocker;
historical `go2_depth_dagger` checkpoint dispatch is unchanged. The registry does
not silently select historical schema 1 or substitute critic observations.

P0 goldens under `tests/goldens/restructure_*` freeze parent task contracts,
unmodified preconstruction environment recipes, PPO configs, initialized
checkpoint states/actions, naming and condition fingerprints. Existing tests
cover action-matching/DAgger round trips and real producer checkpoints. The
explicit runtime smoke is `python scripts/probes/smoke_family_registry.py --train`;
it uses two environments and a reduced terrain grid, then one tiny Base
update/save/reload and one PPO update. It reports failures and exits nonzero.


## Training commands after P7

`python scripts/train.py --family trudi Unitree-G1-Stairs --config configs/trudi/stairs.yaml`
selects the same parser and execution flow as the historical Base command. The dispatcher in
`trudi/runs/launch.py` loads only the requested implementation. Families `forward_trudi` and
`gaussian` select their existing Base profiles; `candidate_a` and `depth_student` use the Base
parser with their explicit configs. `action_matching`, `multihead_student` (also `multihead`)
and `depth_dagger` delegate to their respective CLI owners. Native scan/depth PPO and the DPPO
correctness smoke retain their existing launch commands. This adds no training support to the
blocked mixed-depth DAgger contract.

Old campaign commands keep their paths, arguments, defaults and cwd-relative path rules.
`view.py` continues to use the shared policy loader through its viewers; `eval_policy.py`
continues through `eval.cli` and the independent evaluator's adapters. Persisted loader keys,
profile/schema pairs, run IDs and names are unchanged.


## P8 observation and teacher owners

P8 ports the privileged-teacher/frame-buffer lane onto these canonical owners.
Existing configs keep their behavior; the new YAML files opt into PHP encoders,
window layouts or critic-input teachers.

| Concern | Owner |
|---|---|
| Observation and input contracts | `trudi/observations/{specs,inputs}.py` |
| Temporal layout, ring buffer and persisted history stamp | `trudi/observations/{temporal,window_buffer,history}.py` |
| Depth encoder recipe identifiers and transport | `trudi/observations/{depth_encoder_ids,depth_transport}.py` |
| PHP CNN and trainable temporal head | `trudi/policies/{depth,temporal}.py` |
| Actor construction and teacher assembly | `trudi/policies/specs.py`, `trudi/trainers/assembly.py` |
| Window rollout columns and batching | `trudi/trainers/storage/{depth,rollout}.py` |
| Frozen privileged critic teacher | `trudi/supervision/privileged_teacher.py` |
| Window checkpoint prediction and managed loaders | `trudi/evaluation/{window,depth_adapters}.py` |
| Memory probe | `trudi/runs/memory_probe.py` |

The privileged PPO descriptor covers `Unitree-Go2-Stairs-G1Cmd-Depth-Privileged`.
Its actor and critic both consume the 1222-value critic group. It has no advertised
managed-eval loader. The nested pin also registers the rough privileged task;
the root family table advertises only the stairs task shipped by this lane.
The new pin preserves all existing task facts and is admitted by exact commit hash.
Audit and CPU evidence live in the main checkout's
`logs/herdr-scratch/restructure/p8-report.md`.


## P7 migration map

Canonical owners below hold implementations. Surviving aliases contain explicit exports and
D1 markers. `configs/architecture/concerns.json` records their obligations and evidence;
its separate `migrations` map preserves reviewed exception fingerprints for deleted paths.
First-party source, test patches and live launcher preflight imports use canonical owners.
Historical symbol/load tests may import the declared aliases, but may never patch them.

| Historical module or command | Canonical owner | Remaining obligation |
|---|---|---|
| `trudi.teachers` | `trudi.supervision.ppo` | pickle-alias |
| `trudi.oracle` | `trudi.supervision.oracle` | pickle-alias |
| `trudi.manifests` | `trudi.supervision.manifests` | pickle-alias |
| `trudi.depth_teacher` | `trudi.supervision.depth_teacher` | pickle-alias |
| `trudi.guided_kd` | `trudi.supervision.guided_kd` | pickle-alias |
| `trudi.guided_kd_config` | `trudi.supervision.config` | pickle-alias |
| `trudi.guided_distillation` | `trudi.supervision.denoising_targets` | pickle-alias |
| `trudi.gaussian_kd` | `trudi.supervision.gaussian_kd` | pickle-alias |
| `trudi.base` | `trudi.trainers.base` | pickle-alias |
| `trudi.base.engine` | `trudi.trainers.base.engine` | pickle-alias |
| `trudi.base.registry` | `trudi.trainers.base.registry` | pickle-alias |
| `trudi.base.reverse` | `trudi.trainers.base.reverse` | pickle-alias |
| `trudi.base.forward` | `trudi.trainers.base.forward` | pickle-alias |
| `trudi.base.gaussian` | `trudi.trainers.base.gaussian` | pickle-alias |
| `trudi.storage` | `trudi.trainers.storage.rollout` | pickle-alias |
| `trudi.depth_storage` | `trudi.trainers.storage.depth` | pickle-alias |
| `trudi.diagnostic_heads` | `trudi.trainers.diagnostics` | pickle-alias |
| `trudi.trainers.objectives.trust_region` | `trudi.policies.trust_region` | removed after caller migration |
| `trudi.trainers.objectives.diagnostics` | `trudi.policies.objective_diagnostics` | removed after caller migration |
| `trudi.checkpoint` | `trudi.checkpoints.io` | removed after caller migration |
| `trudi.dppo` | `trudi.trainers.dppo` | removed after caller migration |
| `trudi.student` | `trudi.policies.multihead` | removed after caller migration |
| `trudi.student_algorithm` | `trudi.trainers.multihead` | removed after caller migration |
| `trudi.student_runner` | `trudi.runs.multihead_runner` | removed after caller migration |
| `trudi.depth_dagger` | `trudi.trainers.depth_dagger` | removed after caller migration |
| `trudi.action_matching_runner` | `trudi.runs.action_matching_runner` | removed after caller migration |
| `trudi.action_matching` | `trudi.actions.projection, trudi.checkpoints.action_matching, trudi.rewards.action_matching, trudi.supervision.action_matching_config, trudi.trainers.action_matching` | removed after caller migration |
| `trudi.mjlab` | `trudi.envs.mjlab` | removed; source-only |
| `trudi.oracle_env` | `trudi.envs.oracle` | removed after caller migration |
| `trudi.terrain_grid` | `trudi.envs.terrain` | removed after caller migration |
| `trudi.curriculum_seed` | `trudi.envs.curriculum_seed` | removed after caller migration |
| `trudi.perception` | `trudi.observations.perception` | removed after caller migration |
| `trudi.reward_routes` | `trudi.rewards.specs` | removed; source-only |
| `trudi.run_identity` | `trudi.runs.identity` | removed after caller migration |
| `trudi.run_legs` | `trudi.runs.legs` | removed after caller migration |
| `trudi.run_complete` | `trudi.runs.complete` | removed after caller migration |
| `trudi.training_start` | `trudi.runs.startup` | removed after caller migration |
| `trudi.kit_naming` | `trudi.runs.naming` | cli-delegate |
| `trudi.logging_config` | `trudi.runs.logging` | removed after caller migration |
| `trudi.telemetry` | `trudi.runs.telemetry` | removed after caller migration |
| `trudi.depth_smoke_witness` | `trudi.runs.depth_witness` | cli-delegate |
| `trudi.runner` | `trudi.runs.runner` | removed after caller migration |
| `trudi.latency` | `trudi.evaluation.latency` | removed after caller migration |
| `trudi.video` | `trudi.media.video` | removed after caller migration |
| `trudi.training_video` | `trudi.media.training` | removed after caller migration |
| `trudi.clip_crossing` | `trudi.media.crossing` | removed after caller migration |
| `trudi.policy_adapters` | `trudi.evaluation.policy_adapters` | removed after caller migration |
| `trudi.depth_policy_adapters` | `trudi.evaluation.depth_adapters` | cli-delegate |
| `trudi.stratified` | `trudi.evaluation.stratified` | removed after caller migration |
| `trudi.routed_stratified` | `trudi.evaluation.routed_stratified` | removed after caller migration |
| `trudi.eval_identity` | `trudi.evaluation.legacy_identity` | removed after caller migration |
| `trudi.eval_publish` | `trudi.evaluation.publish` | removed after caller migration |
| `trudi.diffusion` | `trudi.policies.diffusion` | pickle-alias |
| `trudi.networks` | `trudi.policies.critic, trudi.policies.mlp, trudi.policies.score, trudi.policies.time` | pickle-alias |
| `trudi.depth` | `trudi.observations.depth_transport, trudi.observations.normalizer, trudi.policies.depth` | pickle-alias |
| `trudi.normalizer` | `trudi.observations.normalizer` | pickle-alias |
| `trudi.gaussian_actor` | `trudi.policies.gaussian` | pickle-alias |
| `trudi.action_bounds` | `trudi.actions.bounds` | pickle-alias |
| `trudi.algorithm` | `trudi.trainers.base.reverse` | removed after caller migration |
| `scripts/train_trudi_mjlab.py` | `trudi.runs.launch_base` | CLI delegate; recorded campaign command path |
| `scripts/train_trudi_action_matching.py` | `trudi.runs.launch_action_matching` | CLI delegate; recorded campaign command path |
| `scripts/train_trudi_student.py` | `trudi.runs.launch_multihead` | CLI delegate; recorded campaign command path |
| `scripts/train_go2_depth_dagger.py` | `trudi.runs.launch_depth_dagger` | CLI delegate; recorded campaign command path |
| `scripts/action_distribution_probe.py` | `scripts.tools.action_distribution` | CLI delegate; recorded campaign command path |
| `scripts/check_trudi_box_safety.py` | `scripts.tools.box_safety` | CLI delegate; recorded campaign command path |
| `scripts/derive_teacher_box.py` | `scripts.tools.teacher_box` | CLI delegate; recorded campaign command path |
| `scripts/derive_envside_box.py` | `scripts.tools.envside_box` | CLI delegate; recorded campaign command path |
| `scripts/dump_resolved_env_config.py` | `scripts.tools.resolved_env` | CLI delegate; recorded campaign command path |
| `scripts/diagnose_teacher_obs.py` | `scripts.tools.teacher_inputs` | CLI delegate; recorded campaign command path |

The 23 previously declared pickle aliases remain because the 21 local checkpoints are an
incomplete historical inventory. Current payloads load through canonical implementations;
this does not prove that unenumerated old pickles contain no Python class paths.
`trudi.mjlab` and `trudi.reward_routes` are removed source-only modules. Historical config
comments still name `trudi/mjlab.py` (for example, `configs/trudi/ant_flat.yaml:21`);
those comments remain byte-identical. No frozen lookup requires either module.
The three CLI aliases serve the historical naming command and the pinned nested PPO
witness/depth-adapter imports. Update those nested imports in a separate nested-repository
change before removing either alias.

All scanned retired launcher imports also use canonical owners; no claim that retired scripts
are unreachable was needed. External cluster workspace copies, user scripts outside this
checkout, unavailable historical exports and constructed import/patch strings were not
inspected. The D2 guard checks literal patch/setattr targets, patch.object on imported alias
modules, and direct alias attribute writes across code/tests/analysis/paper-repro. A passing
static scan does not prove arbitrary runtime-generated targets safe.
