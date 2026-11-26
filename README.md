# scaldp

Code for the thesis *Scaling Expert Policies into a Unified Multi-Task Diffusion Policy*.

The thesis distills several single-terrain experts into one multi-task locomotion policy for a
Unitree Go2. Four PPO experts, one each for stairs, slopes, rough and waves, supervise a student
that sees proprioception and a front depth camera while it trains on a uniform mix of the four
terrains. A terrain label selects the expert during training only, so the trained student needs
none. Two student actors are compared, a TruDi diffusion policy and a Gaussian policy, each with
three kinds of supervision: no teacher, guided knowledge distillation (KD) in the actor loss, and
action matching (AM), which adds a teacher-action distance to the reward. An ablation trains a
blind twin of each student whose actor does not read the camera.

Task return and CPE are the two headline results. Both come from the managed evaluator:
`task_return_v1`, the native task return, and command-progress efficiency,
`travel_v1/command_progress_efficiency`.

## Layout

| Path | Holds |
|---|---|
| `src/scaldp/` | Training, inference, evaluation and analysis library: environments, policies, trainers, teacher supervision, the managed evaluator (`eval/`), run-table and results analyses (`analysis/`), reports and figures (`reporting/`) |
| `src/trudi/` | PyTorch reimplementation of the TruDi diffusion policy and its reverse-KL trust-region learner |
| `configs/` | Training recipes (`trudi/`), teacher manifests (`go2_teachers/`), action-box records |
| `eval/` | Evaluation suites and pinned evaluation specs |
| `containers/` | GPU container (podman + uv) and Slurm launchers |
| `scripts/` | Command entry points; `scripts/README.md` indexes them |
| `unitree_rl_mjlab/` | Environment library at the commit the experiments ran on: mjlab tasks and robot assets (Apache-2.0), reduced to the robots and tasks used here |
| `safe_rl/` | Runner for the safe-RL scripts |
| `paper-repro/` | Separate environment that compares `src/trudi/` with the TruDi reference implementation on the paper's own tasks |
| `tests/` | CPU unit tests and architecture checks |
| `docs/reference/`, `docs/current/` | Contracts and naming rules; guides on workflow, evaluation, deployment and extending the environments |
| `notebooks/` | Saved run-table quickstart |
| `build.sh`, `deploy.sh`, `transfer.sh`, `site.env.example` | Cluster steps: image, submission, result transfer, site settings |

## Install

Python 3.11 and [uv](https://docs.astral.sh/uv/). The root package needs only PyYAML; each extra
adds the dependencies of one task.

```bash
uv sync                       # library only
uv sync --extra simulator     # torch, mjlab and MuJoCo: training and evaluation
uv sync --extra analysis      # run table and plots
```

`--extra lerobot` belongs to the LeRobot baseline and conflicts with every other extra, so give
it its own environment.

Training and evaluation run on an NVIDIA GPU. The container bakes the full stack:

```bash
make -C containers build      # needs podman and the NVIDIA Container Toolkit
make -C containers gpu-check
make -C containers smoke      # short Unitree-G1-Flat PPO run at 1024 environments
```

`make -C containers train ARGS="<task-id> --env.scene.num-envs=1024"` trains one PPO task.
`.devcontainer/` reuses the same image inside an IDE.

## Train

- **Experts.** PPO with RSL-RL, the upstream `unitree_rl_mjlab` workflow, one task per terrain.
- **Students.** One YAML recipe per cell under `configs/trudi/`:
  `final_go2_depth_mixed_<student>_<cell>.yaml` for the four-terrain runs and
  `h1a_go2_depth_<family>_<student>_<cell>.yaml` for the single-terrain runs.

```bash
python scripts/train_trudi_mjlab.py --config configs/trudi/final_go2_depth_mixed_trudi_kd1.yaml --dry-run
python scripts/train_trudi_action_matching.py --config configs/trudi/final_go2_depth_mixed_trudi_am1.yaml --dry-run
```

`train_trudi_mjlab.py` trains the no-teacher and KD cells, as the TruDi actor
(`--profile canonical_reverse_base`) or as the Gaussian actor (`--profile gaussian_reverse_base`).
`train_trudi_action_matching.py` trains the AM cells. Drop `--dry-run` to train.

## Evaluate

`scripts/eval_policy.py` is the entry point of the managed evaluator (`src/scaldp/eval/`). A
suite in `eval/configs/suites/` fixes the robot, terrain, rows, commands, horizon and seeds. A
spec pins the checkpoints by SHA-256, the conditions and the runtime. `go2-depth-final-v1.yaml`
scores `mixed`, the headline condition, and each terrain on its own.

After a run finishes, `scripts/eval_checkpoint_grid.py` scores every saved checkpoint through
that evaluator and refuses a missing grid point:

```bash
python scripts/eval_checkpoint_grid.py --run-dir <run-directory> --output <new-directory> \
  --parent-commit <scaldp-commit> --env-commit <unitree_rl_mjlab-commit> \
  --image-digest <digest> --runtime-evidence <runtime-evidence.json> --device cuda:0
```

`scripts/select_lambda.py <campaign-directory>` then reads the finished grids and selects each
arm's supervision weight: the highest seed-IQM of final task return on `mixed`, and the smaller
weight where confidence intervals overlap.

## From runs to results

1. **Run table.** `scripts/build_run_table.py --output runs.pkl` reads saved evaluation records
   into `runs`, `evals` and `histories` frames. `notebooks/run_table_quickstart.ipynb` shows them.
2. **Analyses.** `scripts/run_report.py --runs-json RUNS.json --analysis managed_grid_tables
   --analysis shared_metrics --output-dir OUT` writes per-cell tables and shared-metric plots
   from verified checkpoint grids.
3. **Figures.** `scripts/thesis_figures.py render` renders the thesis figures from a published
   results scope (`src/scaldp/reporting/thesis/`). They use the Nordwand Mono font, whose TTF
   files are not in this repository: set `SCALDP_THESIS_FONT_DIR` to a folder that holds them.

Checkpoints, evaluation records and the published results tables are not in this repository.
Each step starts from a copied-back run directory, and every reader checks file hashes before it
uses one.

## Run on a cluster

`build.sh`, `deploy.sh` and `transfer.sh` are the three steps for an Apptainer + Slurm site. A
campaign is one file in `containers/kit/campaigns/` that names the recipes, seeds and entry
points; `containers/kit/submit.sh <campaign> train|eval` submits it.

```bash
cp site.env.example site.env        # then fill in partition, GPU and scratch
./build.sh                          # image and runtime receipts
./deploy.sh --smoke --envs 2048     # one short run per student family
./deploy.sh --envs 4096 --dry-run   # the four-terrain campaign: prints the plan, submits nothing
./transfer.sh                       # packs finished results with a hash list
```

`SITE=kit` or `SITE=kisski` selects a site profile in `containers/site-profile.sh`.
`docs/current/deploy.md` walks through both clusters.

## Tests

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:unitree_rl_mjlab python scripts/smoke_full_export.py -q
```

This command uses unittest discovery. `PROVENANCE.json` lists each export
exclusion and each skip observed on the release test host. Most skips require
teacher or protocol checkpoints under `artifacts/`, or the thesis font.

The simulator environment cannot import the two LeRobot test modules. They
require the separate `lerobot` environment described above. Three legacy
checkpoint tests may also report bitwise differences on CPU; the provenance
record gives the measured deltas. Those tests still run with their original
goldens and exact comparisons.

## Not included

Checkpoints, teacher weights, evaluation records, videos, logs and dated reports stay outside
this repository. `configs/go2_teachers/*/artifacts.json` name the teacher checkpoints and their
SHA-256 for anyone who has them.

## AI Usage Disclosure

Generative AI coding agents were used during the development of `scaldp` in agreement with the thesis supervisor. All design, software architecture, metric and evaluation specifications, and experimental campaign orchestration originate from the author. Agents operated as human-directed executors against explicit specifications, reference examples, and repository state.

### Scope in this repository

- **Codebase (`src/`, `scripts/`, `eval/`, `containers/`, `tests/`):** The author decided and pre-specified the design and architecture, supplied reference examples and explicit implementation instructions, and reviewed and approved merges. Agents implemented most training, evaluation, analysis, figure-pipeline, and test code through feature-branch pull requests.
- **Experiment execution:** The author orchestrated all campaigns end-to-end, authenticated cluster access, and approved every campaign, compute budget, and partition. Agents acted as Slurm/shell script executors: preparing and submitting jobs, harvesting artifacts, and running verification checks.
- **Results tables and figures:** The author specified the underlying training and evaluation metrics, contrasts, and figure layouts in detail and verified all outputs. Agents implemented the deterministic export and plotting pipeline; no AI generated or hand-typed experimental numbers.
- **Repository documentation:** Agents generated human- and agent-facing documentation (`docs/`, guides, and contracts) based on the repository and the author's preliminary notes.
- **Vendored `safe_rl/` submodule:** `safe_rl/` was used only by early G1 experiments and their loaders; no thesis result depends on it (Go2 PPO experts were trained with `rsl_rl` via `mjlab`, and the TruDi/Gaussian students are `scaldp`'s own code).

### Models and harnesses

The following harnesses and models were used across code implementation and testing, Slurm/cluster script execution, documentation generation, and verification checks:

| Harness | Models |
|---|---|
| Claude Code, `omp` | Claude Opus 5.5, Claude Sonnet 5.5, Claude Haiku 5.5 |
| Codex CLI, `omp` | GPT-6.1 Sol, GPT-6 Luna, GPT-6.2 Sol |
| `opencode` (`ocos zai`, `opencode build`) | GLM 5.x, MiMo-V2.6-Pro |
| `agy` (Antigravity) | Gemini 4 Argon, Gemini 4 Hydrogen, Gemini 4 Neon, Gemini 3.8 Flash |

### Verification

- **Code:** Feature-branch pull requests, automated CPU unit/architecture/figure-pipeline test suites, and human review before merge.
- **Results and figures:** Deterministic export scripts with SHA-256 artifact manifests; visual inspection of rendered figures and rollout clips.

For AI usage covering thesis writing, literature notes, and the defense presentation deck, see the *Tool Usage* chapter of the thesis document.

## Credits

- [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) (Apache-2.0), with
  task additions from [karamdaaboul/unitree_rl_mjlab](https://github.com/karamdaaboul/unitree_rl_mjlab).
- [mjlab](https://github.com/mujocolab/mjlab) and [MuJoCo](https://github.com/google-deepmind/mujoco),
  including [mujoco_warp](https://github.com/google-deepmind/mujoco_warp).
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl), the PPO implementation.
- The TruDi reference implementation that `src/trudi/` reimplements. Its provenance is in
  `src/trudi/THIRD_PARTY.md`.
- [safe_rl](https://github.com/karamdaaboul/safe_rl).

`PROVENANCE.json` records the commit each vendored library was taken from, the prune rules applied
to it, and the files in which user names and personal paths were replaced by placeholders.

## License

scaldp's own code is under the [MIT License](LICENSE). Vendored libraries
retain their own license files.
