# Go2 depth students: final four-terrain campaign

This repository trains the 42 final runs of the thesis "Scaling Expert Policies into
a Unified Multi-Task Diffusion Policy" on a Slurm cluster with Apptainer and one
GPU per job, scores each run's checkpoint grid, and sends the results to KIT.

The maintained package branch is `share/supervisor`. Maintainers recut it from
current `main` and complete the release proof in the source repository’s
`docs/current/supervisor-package.md` checklist before publishing. Start each deployment from a fresh package checkout and keep that
deployed campaign tree frozen; do not sync later package changes into it.

The 42 runs: two student actors (TruDi diffusion, Gaussian) × seven supervision cells
(no teacher, guided KD at three weights, action matching at three weights) × seeds
0/1/2, each 150M transitions on Go2 with a front depth camera, task
`Unitree-Go2-Rough-G1Cmd-Depth`, over a uniform mix of stairs, slopes, rough and waves.
The four PPO terrain experts that supervise them ship in `artifacts/go2_teachers/`.

Every run launches at one of two environment counts -- `--envs 4096` or `--envs 2048`,
the only switch. 4096 needs a GPU with 90 GiB or more (an H100 94 GB); 2048 fits on
60 GiB or more (an A100 80 GB or any H100). Both keep minibatches at 4,096 samples;
B′ uses 573 updates instead of 287, keeping the total gradient-step count nearly
equal. See the [environment-count measurements](../../docs/reference/go2-depth-env-count.md)
in the source repository.

The recipes extend one shared campaign configuration and pin their action box by
file and SHA-256. The record includes archived measurement statistics and expert
identities; [configuration and provenance](../../docs/reference/go2-student-configuration.md)
explains the settings and replacement procedure. Deployment checks that all 42
recipes resolve the same selected box and that its evidence rederives the bounds
before it submits a job. Keep the base, record and measurement archive together.

Each final run targets 150M transitions. The wall-time plan below uses the slowest
measured TruDi training time plus the grid bound for every submitted cell.

## Step 0: check that your login node can reach KIT

Run this on your cluster's login node before anything else:

```sh
ssh KIT_USER_PLACEHOLDER@uc3.scc.kit.edu true
```

It asks for the password and the one-time code and returns silently. If your site
blocks outbound SSH, training still works. In step 4 you then use
`./transfer.sh --bundle` and send the hashed bundle over any channel you have.

## Step 1: get the code

```sh
git clone <repository-url> scaldp && cd scaldp
git switch share/supervisor
```

## Step 2: describe your cluster, build the image

Edit `site.env`, the one file that holds site facts. The required values are
`SITE_PARTITION`, `SITE_TIME_LIMIT`, `SITE_GPU_MEM_GIB`, `SITE_GPU_CLASS` and
`SITE_SCRATCH`. The table below lists every value.

```sh
./build.sh
```

`build.sh` builds `$SIF` from `containers/Apptainer.def` with `apptainer build --fakeroot`.
That needs network access to Docker Hub, Ubuntu mirrors, PyPI and GitHub, and took 9.5 minutes on a KIT compute node. It then writes the receipts the checkpoint scorer demands
(`$LOGS/receipts/`: build record, byte inventory of this checkout, host check,
`runtime-evidence.json`) and verifies them with the scorer's own code inside the image.
It ends with `build.sh: image ... verified`.

`./build.sh --receipts` rewrites only the receipts for an existing image;
`./build.sh --rebuild` replaces the image.

## Step 3: deploy

```sh
export WANDB_API_KEY=<the key you were given>   # only for WANDB_MODE=online
./deploy.sh --dry-run --envs 4096   # checks what it can, prints all 42 submissions, submits nothing
./deploy.sh --smoke --envs 4096     # 4 tiny runs, one per student family, at most 30 min each
```

`--envs` is required and admits exactly 4096 or 2048. Pick by your GPU: 4096 needs
90 GiB or more (H100 94 GB), 2048 needs 60 GiB or more (A100 80 GB or any H100).

Wait for the smoke to finish (`squeue --me`). Then check the log of each of its four
array tasks, `slurm-logs/train-2026-10-17-go2-depth-final-smoke-<job>_<n>.out`: each ends
with `grid exit=0`, and the four runs appear on W&B with a training clip. Then:

```sh
./deploy.sh --envs 4096
```

`deploy.sh` refuses to submit if `site.env` is incomplete, the image or receipts are
missing or stale, a teacher checkpoint fails `sha256sum -c` against
`configs/go2_teachers/artifacts.json`, or online W&B lacks a working key. It submits the
42-cell array once per resume leg, each leg `--dependency=afterany` on the one before.
Every leg resumes the last checkpoint of each run. A run that has finished skips
training, and a run with a complete grid skips scoring, so a spare leg ends within seconds.
The submission record is `$LOGS/2026-10-17-go2-depth-final-mixed/deploy-<time>.log`.

```sh
./deploy.sh h1a --envs 4096 \
  --trudi-kd-lambda <x> --trudi-am-lambda <y> \
  --gaussian-kd-lambda <z> --gaussian-am-lambda <w>
```

This submits the later 72-run single-terrain campaign (24 recipes × seeds 0/1/2).
It needs one selected weight per arm; we send them with the go-ahead, and nothing
launches without them. The same campaign file also runs on our routes with
`H1A_TRUDI_KD_LAMBDA`,
`H1A_TRUDI_AM_LAMBDA`, `H1A_GAUSSIAN_KD_LAMBDA`, and `H1A_GAUSSIAN_AM_LAMBDA` in the
environment.

## Step 4: send the results to KIT

When every leg has finished:

```sh
./transfer.sh          # prints the size and the three commands
./transfer.sh --run    # runs them: mkdir, rsync, sha256sum -c on KIT
./transfer.sh --h1a    # the same for the 72-run H1a campaign (add --run to send)
```

Plain `./transfer.sh` sends the 42-run final. After `./deploy.sh h1a` you must pass
`--h1a`, or the script looks for final-campaign results and finds none.

The target is `~/supervisor-runs/2026-10-17-go2-depth-final-mixed-<date>/` (with `--h1a`,
`2026-10-18-go2-depth-h1a-<date>/`) in the KIT
home of `TRANSFER_KIT_USER`. You authenticate once (password + one-time code). The
script reuses that connection and never touches credentials. The last line on KIT
reads `MANIFEST OK`.

Each run returns its checkpoint grid (`grid.json` and every scored cell), the
checkpoints the grid scored, the completion, identity and leg records, metrics, the
training clips and, under offline W&B, its W&B directory. Slurm output and the
receipts come along. Expect about 23 GB.

No outbound SSH? `./transfer.sh --bundle` writes `$LOGS/transfer/<name>.tar` and its
`.sha256`. The receiver's command is printed with them.

## site.env

| Value | Meaning |
|---|---|
| `SITE_PARTITION` | Partition with one H100-class GPU per job. Required. |
| `SITE_ACCOUNT` | `--account`, if your site needs one. |
| `SITE_TIME_LIMIT` | Longest wall time a job may request there, `[D-]HH:MM:SS`. Required. `deploy.sh` sizes the legs from it. |
| `SITE_GRES` | `--gres` for one GPU (`gpu:1`, `gpu:h100:1`, ...). |
| `SITE_GPU_MEM_GIB` | Memory of that GPU in GiB: nvidia-smi's total MiB ÷ 1024 (81,920 MiB is 80 GiB). Required. `deploy.sh` refuses less than 90 GiB for `--envs 4096` and less than 60 GiB for `--envs 2048`. |
| `SITE_GPU_CLASS` | `h100` or `a100`. Required. Selects the measured leg plan for the chosen option. |
| `SITE_CPUS`, `SITE_MEM` | Cores and host memory per job (24 and the site default work). |
| `SITE_EXCLUDE` | Nodes to keep jobs off, e.g. ones where EGL fails. |
| `SITE_SBATCH_EXTRA` | Any other sbatch options, e.g. `--qos=long`. |
| `SITE_SCRATCH` | Scratch root; `SIF`, `LOGS` and `CACHE` default under it. Needs ~120 GB free in total for the site (image, caches and all runs), not per run. Required. |
| `SITE_TMPDIR` | Writable temp directory bound into the jobs. Empty = the job's `TMPDIR`. |
| `SITE_RUNTIME_SETUP` | Shell line that puts `apptainer` on `PATH`, e.g. `module load apptainer`. |
| `WANDB_MODE` | `online` (default) or `offline`. |
| `WANDB_ENTITY`, `WANDB_PROJECT` | Where online runs land: `chrismitschmiss/mjlab`. |
| `TRANSFER_KIT_USER`, `TRANSFER_KIT_HOST` | KIT login for step 4. |

Jobs re-read `site.env` on the compute node, so leave it unchanged while legs are queued.

## W&B

- **online** (default): every run streams metrics and clips to `chrismitschmiss/mjlab`.
  Export `WANDB_API_KEY` in the shell you run `deploy.sh` from; Slurm passes it to the
  jobs. The key never goes into a file. Compute nodes need outbound HTTPS to
  `api.wandb.ai`. If a job finds the key rejected or the host unreachable, that run
  records offline instead of failing.
- **offline**: set `WANDB_MODE="offline"`. Runs write W&B directories under
  `$LOGS/wandb/`, `transfer.sh` packs them, and they are synced at KIT.
- There is no `disabled` mode: a run without a metrics record cannot be evidence.

## Check the checkout

The shipped tests cover the launch route, the receipts and the transfer. They run on CPU
inside the image:

```sh
apptainer exec --bind "$PWD:/workspace" --pwd /workspace \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  --env CUDA_VISIBLE_DEVICES= "$SIF" python -m unittest discover -s tests -t . -q
```

## Wall time

Per launch option and GPU class, for the slowest family (TruDi-KD, 150M transitions,
without eval); `deploy.sh` plans every run at these numbers plus the grid bound and a
25 % margin. Sources: the 2026-10-17 timing legs and the 2026-10-18 env-count probes
(`docs/reference/go2-depth-env-count.md` in the source repository).

| Option | GPU class | Training | Grid planning bound | Combined, before margin |
|---|---|---:|---:|---:|
| `--envs 4096` | h100 (H100 94 GB) | 7.98 h | 1.87 h | 9.85 h |
| `--envs 2048` | h100 (H100 94 GB) | 8.47 h | 1.87 h | 10.34 h |
| `--envs 2048` | a100 (A100 80 GB) | 13.65 h | 7.24 h | 20.89 h |
| `--envs 4096` | a100 | unavailable on an 80 GB card: the memory guard refuses it | | |

The A100 grid row comes from job `7824181`: one verified 200-episode cell,
with fixed setup/summary cost kept separate from the rollout horizon projection.
It is a planning estimate from that cell; 56 full-horizon cells were not run.
The environment-count reference records the measured phase times and formula.

Faster families use less time: on H100 at 4096, TruDi action matching trains in
7.2 h, Gaussian KD in 2.4 h, and Gaussian action matching in 2.1 h. Each final
submission reserves the slowest-family plan, so it is not an estimate of actual
GPU-hours for all 42 cells. `deploy.sh` applies the margin and site time limit,
then prints one leg or several resume legs plus a spare. Every leg retains the
required grid window. The smoke takes at most 30 minutes per cell (4 cells).

## Troubleshooting

**`build.sh` fails with a fakeroot error** ("fakeroot not supported", "no mapping
entry found in /etc/subuid"). Your login node does not allow unprivileged builds. Run
the build as a short CPU job instead, which still needs network access:

```sh
mkdir -p slurm-logs
sbatch --partition=<partition> --time=00:30:00 --cpus-per-task=16 --mem=32G \
  --output=slurm-logs/build-%j.out --wrap "./build.sh"
```

If no node allows fakeroot, ask your admins for `apptainer build` rights, or build the
SIF elsewhere from the same `containers/Apptainer.def` and copy it to `$SIF`. Then run
`./build.sh --receipts`.

**No training clip, or a log line about EGL / `eglInitialize` / `MUJOCO_GL`.** The
clips render headless through EGL with the NVIDIA driver. A node with a broken EGL
stack fails to render. Add it to `SITE_EXCLUDE` and resubmit the same `./deploy.sh --envs <option>`; finished
runs are skipped. KIT excludes two such nodes for the same reason.

**CUDA out of memory.** All 42 runs train at one environment count per campaign:
`--envs 4096` or `--envs 2048`, so every arm compares at one setting. At 4096 the
TruDi-KD trainer peaked at 85,956 MiB (83.9 GiB) on a 94 GB H100, and on an 80 GB A100
it ran out of memory while building its environments, so `deploy.sh` refuses less than
90 GiB there. At 2048 it peaked at 49,666 MiB (48.5 GiB), and `deploy.sh` refuses less
than 60 GiB. Do not change the environment count beyond the two options: that changes
the experiment.

**A leg ended at its time limit.** That is expected: the trainer stops cleanly on
Slurm's TERM signal 300 seconds before the limit, after its current update, and the next leg resumes. If the last
leg ends with runs still unfinished (`./transfer.sh` lists them), submit the
same `./deploy.sh --envs <option>` again; it adds the missing legs and skips finished runs. If
`SITE_TIME_LIMIT` is shorter than one grid scoring, `deploy.sh` refuses up front.

**`existing cell <n> has no numeric model_<T>.pt ... refusing to start a fresh run`.** A
job died (node failure, out of memory) before its run saved the first checkpoint at 15M
transitions, so the launcher will not guess whether the directory is safe to reuse.
Move that run aside, drop its row from the run table, and deploy again:

```sh
C="$LOGS/2026-10-17-go2-depth-final-mixed"
mv "$C/<run name>" "$C/<run name>.abandoned"
grep -v "^<n>	" "$C/runs.tsv" > "$C/runs.tsv.new" && mv "$C/runs.tsv.new" "$C/runs.tsv"
./deploy.sh --envs <option>
```

Keep the abandoned directory; `transfer.sh` does not send it, so mention it to us.

**`deploy.sh: W&B rejected WANDB_API_KEY`.** The key is wrong, or `api.wandb.ai` is
unreachable from the login node. Fix the key, or set `WANDB_MODE="offline"`.

**`deploy.sh: ... changed since build.sh recorded it; rebuild`.** The image or
`containers/uv.lock` changed after the build. Run `./build.sh --rebuild`.

**The scorer refuses the runtime receipt** (`deployment byte inventory mismatch`). A
file in this checkout changed after `deploy.sh` wrote the receipt. Do not edit the
checkout while legs are queued. Run the same `./deploy.sh --envs <option>` again; it rewrites the receipt for
the current bytes.
