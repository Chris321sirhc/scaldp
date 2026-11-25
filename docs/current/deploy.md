# Deploy to an HPC cluster (Apptainer / Slurm)

How to run the training workflow on a cluster that uses **Apptainer/Singularity**
and **Slurm** instead of the local podman setup.

> **Mirror:** the agent twin — the command table, exact flags, and failure
> signatures — lives in
> [`../../.agent/references/kit-cluster-deployment.md`](../../.agent/references/kit-cluster-deployment.md).

> **The active clusters are bwUniCluster 3.0 (KIT) and KISSKI (GWDG) — see
> "Running on bwUniCluster 3.0 (KIT)" and "Running on KISSKI (GWDG)" below.**
> JUWELS is retired as of 2026-08-13 (JSC access lapsed; data retrieval only).
> The JUWELS runbook is kept further down as a retired appendix, because it is
> the record of how the existing results were produced.

> The `make -C containers …` targets are the **local** (podman) driver and do **not**
> work on the cluster — they shell out to `podman`, which isn't installed there. On
> the cluster you call `apptainer` directly, normally through Slurm.

## Profile-aware deployment gate (documentation/operator contract)

The profile-aware Base TruDi infrastructure is being added; this section authorizes no
compute. The default profile is `canonical_reverse_base` (`format_version: 3`, objective
label `reverse_kl`). The archive-forward alternate must be explicitly selected as
`forward_trajectory_kl_base` (`format_version: 4`, objective label
`forward_kl_surrogate`). Both retain loader identity `ctrudi`.

The forward label is a separately old-sampled, mean-only archive-forward-cost surrogate,
not full mathematical forward KL. It is locally smoke-verified but has no trained/evaluated
campaign result or reported upstream-run provenance. Reverse and forward runs require
distinct run names, W&B/output/checkpoint metadata, and must never be pooled.

**No-submit/W0d gate:** before any `sbatch`, `srun`, `kit-trudi-run.sh`, or
`kit-trudi-train.sbatch`, complete profile/source-lock resolution, a read-only/dry-run
metadata check, and one CUDA capacity preflight per terrain. Record the profile, format
version, `loader: ctrudi`, objective metric, contract/config/checkpoint hashes, ODE
evaluation plan, Viser profile/version display fields, and gate status as
**NO-SUBMIT — W0d pre-compute gate** in the run register.

## Local Base TruDi deployment (no Slurm)

G12 deliberately uses the existing sim image through direct containerized CUDA. From
the repository root, validate tasks and the algorithm lifecycle before a compute run:

```bash
make -C containers trudi-env-smoke
make -C containers trudi-smoke
make -C containers dppo-smoke
make -C containers trudi-preflight \
  TASK=Unitree-G1-Stairs CONFIG=configs/trudi/stairs.yaml
```

The preflight tries 4096, 2048, then 1024 environments for the requested terrain and
records the first capacity that completes one collection/update. Retain and reuse that
resolved value only for the same terrain; never apply a Stairs-only result to the other
specialists:

```bash
make -C containers trudi-train-four
make -C containers trudi-eval \
  TASK=Unitree-G1-Stairs CKPT=logs/trudi/<run>/model_final.pt
make -C containers trudi-view \
  TASK=Unitree-G1-Stairs CKPT=logs/trudi/<run>/model_final.pt
```

Training uses SDE sampling; reproducible local inspection defaults to ODE with a fixed
generator seed. The complete contract and publication/stereo gates are in
[`src/trudi/README.md`](../../src/trudi/README.md) and
[`.agent/references/trudi.md`](../../.agent/references/trudi.md). There is intentionally no
Slurm-specific C-TruDi launcher for *local* use — the cluster launcher is
`containers/kit-trudi-run.sh`, below.

## Local W&B Workspace presentation

The presentation-only client and its six-section layout are documented in the
[`W0e workspace layout plan`](../stale/W0e-wandb-workspace-layout-plan.md). From the
repository root, inspect the manifest first and then build the CPU-only image:

```bash
make -C containers wandb-workspaces-dry-run
make -C containers wandb-workspaces-build
```

Apply is explicit. Set `WANDB_ENTITY` and `WANDB_PROJECT`; authentication uses an
explicit `WANDB_API_KEY` when supplied, otherwise the target mounts `~/.netrc`
read-only for the client:

```bash
WANDB_ENTITY=chrismitschmiss WANDB_PROJECT=mjlab \
  make -C containers wandb-workspaces-apply

WANDB_VIEW_URL="https://wandb.ai/chrismitschmiss/mjlab?nw=dssek93u1xl" \
WANDB_ENTITY=chrismitschmiss WANDB_PROJECT=mjlab \
  make -C containers wandb-workspaces-repair
```

Use `wandb-workspaces-apply` only to create the one planned Saved View. Use
`wandb-workspaces-repair` to update that existing view in place; it does not create
a second view. Neither path mutates runs, histories, summaries, metric keys, files,
artifacts, or media.

---

# Running on bwUniCluster 3.0 (KIT)

Site capability facts (partitions, measured queue waits, quotas, modules) live in
the hub reference `../../../.agent/references/kit-cluster.md`. This section is the
runbook. Agent-facing operations: `.agent/references/kit-cluster-deployment.md`.

**Status: not yet verified end-to-end.** Everything below is written against the
site facts; the first-run checklist at the end is what turns it into a verified
path.

## K0. What is different from JSC

| | JUWELS | bwUniCluster 3.0 |
|---|---|---|
| Default wall time | queue default | **10 minutes** — always pass `--time` |
| GPU partition | `booster` (A100 40 GB) | `gpu_h100` (H100 94 GB, **72 h**) |
| Account flag | `--account=hai_1075` | account `ka`; usually implicit |
| Queue visibility | `sinfo`, `squeue` cluster-wide | **denied** — probe with `sbatch --test-only` |
| Container build | podman / `--fakeroot` | **no podman, no docker, no `--fakeroot`** |
| Login nodes | tolerant | **compute killed without notice** |
| Storage | persistent scratch | **workspaces expire** (10 d default, 60 d max), no backup |

The two that bite hardest: a missing `--time` kills the job after ten minutes, and
a workspace that expires takes the results with it and is not backed up.

## K1. Allocate a workspace

Checkpoints are ~1 GB. `$HOME` is 500 GB, backed up, and the wrong place for them;
the workspace is 40 TB and is not backed up.

```bash
ssh kit-cluster                      # you authenticate 2FA once; the socket lasts 8h
ws_allocate -r 3 -m <your-mail> scaldp 60    # 60 days, reminder mail 3 days before
ws_list                                       # note the path and the expiry date
```

`containers/kit-env.sh` resolves the path with `ws_find scaldp` at runtime, so no
script needs editing when a workspace is re-allocated after an expiry.

## K2. Code on the cluster

The HPC has no git; the tree is `rsync`'d. Re-sync after changing launchers or
active training code. Never use `--delete`, and never put several trailing-slash
sources on one rsync command whose destination is `~/scaldp/`. That form merges
subtree contents into the repository root. The resulting `trudi/mjlab.py` at
`~/scaldp/mjlab.py` shadowed the installed `mjlab` package and killed job 6531166.

```bash
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git rev-parse HEAD > .scaldp-commit
else
  printf '%s\n' unavailable > .scaldp-commit
fi
rsync -a --exclude='.git' --exclude='__pycache__' containers/ kit-cluster:~/scaldp/containers/
rsync -a --exclude='.git' --exclude='__pycache__' scripts/ kit-cluster:~/scaldp/scripts/
rsync -a --exclude='.git' --exclude='__pycache__' configs/ kit-cluster:~/scaldp/configs/
rsync -a --exclude='.git' --exclude='__pycache__' src/ kit-cluster:~/scaldp/src/
rsync -a --exclude='.git' --exclude='__pycache__' eval/ kit-cluster:~/scaldp/eval/
rsync -a --exclude='.git' --exclude='__pycache__' unitree_rl_mjlab/ kit-cluster:~/scaldp/unitree_rl_mjlab/
rsync -a --exclude='.git' --exclude='__pycache__' .scaldp-commit kit-cluster:~/scaldp/.scaldp-commit
```

The earlier one-liner here ended in `--relative .`, which makes `.` a **source**:
rsync then walks the entire repository — `logs/`, `artifacts/`, the submodules — to
decide what to send. It appears to hang rather than fail. Sync each directory
explicitly instead; it completes in seconds.

Every KIT compute launcher now runs a read-only host-side layout guard before the
in-image import preflight. It rejects every unexpected root-level Python file, not
only `mjlab.py`, and unexpected identifier-named directories that could act as
namespace packages. A failure prints the matching-pair sync above and stops before
Apptainer. Do not delete remote files to clear the message. Have the parent inspect
the reported entries, resolve them outside the launcher, then rerun the guard:

```bash
ssh kit-cluster 'cd "$HOME/scaldp" && source containers/kit-launch-common.sh && kit_host_layout_guard'
```

**Write `.scaldp-commit` on every re-sync.** The cluster tree has no `.git` and
the site has no git binary, so `git rev-parse` cannot answer there and every
checkpoint would record `parent_commit: "unavailable"` — a checkpoint that cannot
name the code that produced it is not reproducible evidence. `kit-env.sh` reads
the stamp into `SCALDP_COMMIT`, which `src/scaldp/runs/runner.py::_git_commit` honours.
An explicit `SCALDP_COMMIT=...` export still wins over the file. A stale stamp is
worse than none, so regenerate it in the same command that syncs.

### Stage the source inventory for an isolated logs mount

From a committed source archive with the pinned MJLab tree and both commit
stamps, generate the inventory with the same tool used by runtime receipts:

```bash
python containers/external/receipt.py inventory --repo "$stage"
```

This excludes `logs/`, `slurm-logs/`, Git metadata, generated
`.scaldp-receipts/`, Python caches, and root scheduler output. The tool skips
the log directories without walking or hashing them. Keep `eval`, `trudi`,
`src`, `unitree_rl_mjlab`, `scripts`, `configs`, and both commit stamps in the
inventory: the scorer checks their deployed bytes. A `$LOGS:/workspace/logs`
bind must never hide an inventory dependency.

Generate runtime evidence **after** this inventory and bind its `tree.sha256`
to the SHA-256 of the resulting `.scaldp-tree.sha256`. For definition-built
images, `containers/external/receipt.py runtime` generates both together.
For an existing conversion-built SIF, retain the verified OCI inspection and
conversion records, verify the SIF hash, and write a fresh host-verification
and runtime-evidence record for the new inventory. Do not reuse the previous
tree hash or modify an old deployment's receipts. Put new receipts in
`.scaldp-receipts/` in a new deployment directory; put only pilot inputs in a
new isolated `$LOGS`. Verify the inventory on the host before submission, then
let the scorer verify it again through the container's mounts.

## K3. The image as a `.sif` — Method A only

Method B (building from `containers/Apptainer.def` on the cluster) does **not**
work here: there is no `/etc/subuid` entry for the user, so `--fakeroot` is
unavailable. Unprivileged conversion from a `docker-archive://` tarball does work,
which is the documented Method A.

```bash
# local — with podman and the built image
podman save -o unitree-rl-mjlab.tar unitree-rl-mjlab:latest
scp unitree-rl-mjlab.tar kit-cluster:"$(ssh kit-cluster ws_find scaldp)"/

# cluster — as a BATCH job. The conversion is slow (~10-20 min), and long-running
# work on a login node is killed without notice.
ssh kit-cluster 'cd $(ws_find scaldp) && sbatch --partition=dev_cpu --time=00:30:00 \
  --wrap "apptainer build unitree-rl-mjlab.sif docker-archive://unitree-rl-mjlab.tar"'
```

## K4. Probe before you commit

The site denies `sinfo` and cluster-wide `squeue`, so contention is invisible.
`sbatch --test-only` returns a real scheduler start estimate without submitting.

```bash
ssh kit-cluster '~/scaldp/containers/kit-probe.sh wait -p gpu_h100 -t 24:00:00'
```

Wait times drift ~50% inside an hour. **Re-probe immediately before a long
submit**; do not plan against a figure from an earlier session.

## K5. Launch

```bash
ssh kit-cluster 'cd ~/scaldp && mkdir -p slurm-logs && sbatch containers/kit-train.sbatch'
```

`mkdir -p slurm-logs` matters — Slurm opens `--output` before the job body runs.

| What | Command | Notes |
|---|---|---|
| PPO baseline, all 12 | `sbatch containers/kit-train.sbatch` | 4 terrains × 3 seeds as a job array |
| PPO, stairs only | `sbatch --array=0-2 containers/kit-train.sbatch` | indices 0-2 are the stairs seeds — the pipeline proof |
| C-TruDi, all four | `sbatch containers/kit-trudi-train.sbatch` | 72 h, sequential, capacity ladder per terrain |
| C-TruDi subset | `TRUDI_TASKS="slopes rough waves" sbatch containers/kit-trudi-train.sbatch` | restart after a failure |
| Clean instead of noisy | `NOISY=0 …` | the clean tasks are the generic-Unoise condition |

Both halves default to the **v1-noisy** task variants so the wandb curves are
directly comparable.

**Render jobs avoid `uc3n082` and `uc3n088` (H-E44).** MuJoCo clips over EGL fail
on those two nodes (hub `.agent/references/kit-cluster.md`, "Known bad node"); the
check job `7371687_0` on `uc3n104` wrote its clip. `kit-train.sbatch`, `kit-eval.sbatch`
and `kit-trudi-train.sbatch` carry `#SBATCH --exclude=uc3n082,uc3n088`, and `containers/kit/submit.sh` adds the same
option to every KIT `train` and `eval` job, not to `verify` and not on KISSKI.
The per-campaign `kit-trudi-*.sbatch` launchers stay unchanged: they record past
campaigns, and live launches go through `kit/submit.sh` or these three.
`dev_gpu_h100` is `uc3n082` alone, so a smoke that records a clip cannot run
there: use `gpu_h100_short`.

## K6. Evaluate, and get runs into wandb

```bash
ssh kit-cluster '~/scaldp/containers/kit-status.sh'
```

Five sections: your jobs, today's finished jobs, run dirs with latest checkpoint,
the newest `.out` tail, and **the workspace expiry date**. Read the last one every
session.

Compute-node egress is an open question — login nodes have verified direct
internet, compute nodes are undocumented. Until it is answered, runs capture
offline and are uploaded from a login node:

```bash
ssh kit-cluster 'export WANDB_API_KEY=… && ~/scaldp/containers/kit-wandb-sync.sh'
```

To settle it (submits a 5-minute job, so ask first):

```bash
ssh kit-cluster 'cd ~/scaldp && containers/kit-probe.sh egress'
```

If egress works, set `WANDB_MODE=online` in `containers/kit-env.sh` and training
logs live; the sync script becomes a fallback.

## K7. First-run checklist

Until every line passes, treat this runbook as unverified:

1. `ssh -O check kit-cluster` → "Master running".
2. `ws_list` shows the `scaldp` workspace and its expiry.
3. The `.sif` builds via the `dev_cpu` job and
   `apptainer exec --nv $SIF python -c "import torch; print(torch.cuda.is_available())"`
   prints `True` inside a `dev_gpu_h100` job.
4. `kit-probe.sh wait` returns a start estimate.
5. `kit-probe.sh egress` records a reachable/unreachable verdict.
6. One stairs seed produces `model_*.pt`, `policy.onnx`, and a wandb run with
   **both** metrics and a rollout video.
7. `scripts/probe_lateral_command.py` shows `obs[7]` flat 0 across 60 steps in the
   cluster container, in both curriculum modes — the defect that cost a 50M
   campaign is confirmed fixed *here*, not assumed from the workstation.

---

# Running on KISSKI (GWDG)

Second site, added 2026-09-24. Chris: "We have a new cluster to first experiment
on under SSH host kisski (same rules apply as for kit-cluster)." Site capability
facts (partitions, waits, quotas, modules) live in the hub reference
`kisski-cluster.md` and the survey `planning/research/2026-09-24-kisski-site-survey.md`.
SSH alias `kisski`; reuse the open ControlMaster socket, never authenticate.

## What is different from KIT

| | KIT | KISSKI |
|---|---|---|
| Storage | workspace (`ws_find scaldp`) | **no workspace** — runs live under `$PROJECT` (`/projects/extern/kisski/kisski-agxcave/dir.project`, VAST, 3 TiB soft / 5 TiB hard) |
| Container | apptainer 1.5.3 on `PATH` | **`module load apptainer/1.4.3`** |
| Compute egress | direct | **only with `-C inet`** (GWDG proxy, unmeasured) — `WANDB_MODE=offline` is the default; sync offline runs from the login node later |
| Job environment | submission env propagates | **it does not**: `REPO=x sbatch …` reaches the body empty (probe `envprobe-16234751`). `$PROJECT` and `SLURM_*` come from the site. Launchers must source `containers/kisski-env.sh` in-job |
| Partitions | `gpu_h100` 72 h | `kisski` (4× A100 80 GB) and `kisski-h100` (4× H100 94 GB), 48 h max, 12 h site default |
| Account | derived from association | `kisski-agxcave` (default; `-A` optional but passed explicitly) |
| `grete:interactive` | — | usable with `kisski-agxcave` (MIG slices, 2 jobs/user), **but its nodes do not mount kisski `$PROJECT`** — re-root `BASE`/`SIF` at `$HOME` via `containers/kisski/smoke.env` |

## The env twin and the SITE=kisski path

`containers/kisski-env.sh` is the KISSKI twin of `kit-env.sh`: `BASE` defaults to
`$PROJECT/scaldp` (never `ws_find`), the apptainer module loads when missing,
`WANDB_MODE` defaults to `offline`, and every exported name keeps its KIT
spelling. `containers/kit/submit.sh` reads it when submitted with `SITE=kisski`
and adds `--account` plus `-C inet` on `KISSKI_INET=1`; with `SITE` unset its
behaviour is byte-identical to before (pinned by
`tests/containers/test_kisski_env.py`).

Campaigns submit exactly like on KIT, from the tree on the login node:

```bash
ssh kisski 'cd "$PROJECT/scaldp-kisski-env" && mkdir -p slurm-logs && \
  SITE=kisski containers/kit/submit.sh <date-slug> train'
```

The campaign `.env` sets `PARTITION=kisski` (or `kisski-h100`) and an explicit
`TIME`; the job body re-sources the site values in-job because the submission
environment does not cross `sbatch` here. `submit.sh` also passes the resolved
pair as `--scaldp-site-snapshot PARTITION TIME` script arguments, so a `.env`
that defaults them from the submit shell still sees them in the job (H-E198).

## Code and image on the site

No git on the site and no workspace: sync a clean `git archive` of the branch
plus the `unitree_rl_mjlab` submodule pin to `$PROJECT/scaldp-kisski-env/`, write
`.scaldp-commit`, and record the sha256 manifest in `.scaldp-tree.sha256` (the
marker file and logs are excluded from the manifest). Two SIFs live at
`$PROJECT/scaldp/`, both kept: `unitree-rl-mjlab.sif` (the shared KIT image,
sha256 `997ca0a6590765d316b5062fd423389a987f9fc1d4f2d40394e3edf5d9e33e7e`)
and `unitree-rl-mjlab-cu126.sif` (the KISSKI image, sha256
`ff2d757704170135b3b20954d924480be9464f801fd296f5e552efec7f092a08`).

**The cu126 image (2026-09-25).** The shared image's torch is `2.12.0+cu130`
and KISSKI's driver `570.211.01` provides CUDA 12.8, so
`torch._C._cuda_init()` refuses it. torch 2.12.0 has no cu128 wheel (the
PyTorch cu128 index ends at 2.11.0); the control plane pinned
`torch 2.12.0+cu126` — same torch version, and the 12.8 driver clears it.
`containers/kisski/Containerfile.cu126` builds it (same Python, mujoco,
mujoco-warp and warp pins as the KIT image; only the torch stack's CUDA build
differs), and `containers/kisski-env.sh` points at
`unitree-rl-mjlab-cu126.sif` by default (`SIF=` overrides). Smoke job
`16248518` (2026-09-25) validated it on `ggpu191`: torch `2.12.0+cu126` with
`cuda-available True`, Warp 1.12.0 up against the 12.8 driver (its own toolkit
reports 12.9), and the full 2-iteration Base TruDi smoke green.

## The site smoke

One self-contained validation job — nvidia-smi, the image's torch/CUDA versions,
then a bounded Base TruDi smoke (Unitree-G1-Stairs, 2 iterations, 64 envs, clips
off, offline):

```bash
ssh kisski 'cd "$PROJECT/scaldp-kisski-env" && mkdir -p slurm-logs && \
  SITE=kisski containers/kit/submit.sh 2026-09-24-kisski-smoke smoke'
```

`smoke` exists only on the KISSKI branch of `submit.sh`; the launcher is
`containers/kisski/smoke.sbatch`. Extra submit-time sbatch options ride
`KISSKI_SMOKE_EXTRA` (word-split), e.g. `KISSKI_SMOKE_EXTRA="--qos=2h"` or
`KISSKI_PARTITION=grete:interactive KISSKI_SMOKE_EXTRA="--gres=gpu:3g.40gb"`.
Job-body overrides (fewer envs, a `$HOME`-rooted `BASE` for grete) go through the
optional, gitignored `containers/kisski/smoke.env`, sourced in-job before the
site env.

## Go2 stairs depth PPO

`containers/kisski/go2-depth-ppo.sbatch` runs
`Unitree-Go2-Stairs-G1Cmd-Depth`, PPO, seed 0, 4096 envs, 24 steps/update.
Pass the cumulative target as a script argument: `2` for smoke, `5087` for the
500M target. The job body exports `SITE=kisski` and `WANDB_MODE=offline` before
calling the depth launcher. Submit-shell exports are not required or trusted.
The launcher sources `kisski-env.sh` in-job and uses the cu126 image above.
Logs/checkpoints live in the deployed tree's `logs/kisski-depth/`; W&B group
is `ppo-go2-depth-stairs-uniformnoise`, with `site:kisski` and `robot:go2-depth`.
The two-update run adds the existing `smoke` purpose to its name and tags.

Depth runs use H100 only (Chris, 2026-10-07). The sbatch explicitly requests
`--gres=gpu:H100:1` in `kisski-h100`, account `kisski-agxcave`,
16 CPUs, **06:00:00**, and **no requeue**. KIT measured 3.4 s/update:
5087 updates take about 4.8 h, leaving about 1.2 h for startup and margin.

### Deploy a reviewed archive

Run locally from the reviewed, committed branch. `git archive` excludes
uncommitted edits, so the clean-tree check below must pass before deployment.
The remote has no git: **both `.scaldp-commit` and `.scaldp-mjlab-commit` are
required**, as well as `.scaldp-tree.sha256`. The depth launcher derives its
three pins in-job from these stamps and its fixed-input hash; no pins ride
submission-shell exports. The manifest covers the archived parent and MJLab
files plus both stamps, excluding logs and generated receipts as described in
"Stage the source inventory for an isolated logs mount" above.

First run `ssh -O check kisski`. If the socket is closed, stop; never authenticate.
The SSH options below allow only reuse of the existing master: a dead socket
falls through to `ProxyCommand=false`, which cannot establish a connection.

```bash
(
set -euo pipefail
test "$(git branch --show-current)" = lane/kisski-depth
test -z "$(git status --porcelain --untracked-files=all)"
source_commit=$(git rev-parse lane/kisski-depth)
mjlab_commit=$(git rev-parse "$source_commit:unitree_rl_mjlab")
test "$(git -C unitree_rl_mjlab rev-parse HEAD)" = "$mjlab_commit"
test -z "$(git -C unitree_rl_mjlab status --porcelain --untracked-files=all)"
depth_stage=$(mktemp -d /tmp/scaldp-kisski-depth.XXXXXXXX)
git archive "$source_commit" | tar -xf - -C "$depth_stage"
mkdir -p "$depth_stage/unitree_rl_mjlab"
git -C unitree_rl_mjlab archive "$mjlab_commit" |
  tar -xf - -C "$depth_stage/unitree_rl_mjlab"
printf '%s\n' "$source_commit" > "$depth_stage/.scaldp-commit"
printf '%s\n' "$mjlab_commit" > "$depth_stage/.scaldp-mjlab-commit"
python containers/external/receipt.py inventory --repo "$depth_stage"
ssh -O check kisski
tar -C "$depth_stage" -cf - . |
  ssh -o BatchMode=yes -o ControlMaster=no -o ProxyCommand=false kisski \
  "set -eu; cd \"\$PROJECT\"; \
   test ! -e scaldp-kisski-depth-${source_commit:0:12}; \
   mkdir scaldp-kisski-depth-${source_commit:0:12}; \
   tar -xf - -C scaldp-kisski-depth-${source_commit:0:12}; \
   cd scaldp-kisski-depth-${source_commit:0:12}; \
   sha256sum -c .scaldp-tree.sha256"
)
```

The remote command refuses an existing destination. Retain the local staging
directory and manifest for review. Replace `<sha12>` below with the first
12 characters of the reviewed source commit; run from that deployed tree.
Slurm opens the output before the job body runs, so create `slurm-logs` first.

### Submit the bounded smoke

```bash
ssh -O check kisski
ssh -o BatchMode=yes -o ControlMaster=no -o ProxyCommand=false kisski \
  'cd "$PROJECT/scaldp-kisski-depth-<sha12>" && \
   sha256sum -c .scaldp-tree.sha256 && mkdir -p slurm-logs && \
   sbatch --qos=2h --time=00:30:00 containers/kisski/go2-depth-ppo.sbatch 2'
```

After the smoke finishes, check the parsed name, offline W&B directory/group/tags and
`model_1.pt`; preserve the Slurm output with a remote SHA-256 verified locally.
The smoke is training infrastructure evidence, not a thesis result.

The control plane submits the full target **only after review**. Its H100
command, run from the verified deployment root, is
`sbatch containers/kisski/go2-depth-ppo.sbatch 5087`.
This brief does not authorize the lane to submit the full-target command.

---

# Appendix: JUWELS Booster (RETIRED 2026-08-13)

> Everything below describes **JSC JUWELS Booster**, whose access has lapsed. It is
> **data retrieval only** — do not launch training from it. Kept because the JSC
> paths, promoted artifact bundles, and the procedures that produced the existing
> results are the record a retrieval session needs.

## TL;DR

1. Get the code on the cluster (you've likely already `rsync`'d it — the submodule
   patch is baked into the working tree, so **don't** re-apply `patches/*`).
2. Get the **image** there as a `.sif` (it's not in git): convert your prebuilt
   podman image (preferred) or build from `containers/Apptainer.def`.
3. `sbatch containers/retired/juwels/juwels-train.sbatch`.

## 0. The account/username gotcha (JSC)

Slurm `--account=` is the **compute budget**, i.e. the *project* — here
`hai_1075` (same name as your `/p/KIT_WORKSPACE/`). Your **username** `JSC_USER_PLACEHOLDER`
is *not* a valid Slurm account. The provided configs default to `hai_1075`; confirm
with:

```bash
jutil user projects -o columns      # lists the budgets you can charge to
```

## 1. Code on the cluster

If you `rsync`'d the working tree, the two G1 pyramid task files are already present
(the patch was applied locally before transfer). Verify:

```bash
grep -c "unitree_g1_pyramid_env_cfg\|unitree_g1_inverted_pyramid_env_cfg" \
  unitree_rl_mjlab/src/tasks/velocity/config/g1/env_cfgs.py    # expect 4
```

Do **not** run `git -C unitree_rl_mjlab apply patches/g1-pyramid-tasks.patch` on a
working tree that already has it — that's only for a fresh `git clone`.

## 2. The image as a `.sif`

The container image is not version-controlled. Two ways to get it on the cluster.

### Method A — convert your prebuilt image (recommended)

Most reliable on HPC: build locally (you already have `unitree-rl-mjlab:latest`),
ship a Docker archive, and convert. Building a `.sif` *from a local archive* needs
no fakeroot, root, or network.

```bash
# on a machine with podman + the image:
podman save unitree-rl-mjlab:latest -o unitree-rl-mjlab.tar
# multi-GB; compressing helps the transfer:
zstd -T0 unitree-rl-mjlab.tar                    # -> unitree-rl-mjlab.tar.zst
rsync -P unitree-rl-mjlab.tar.zst juwels:/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER/

# on the cluster (BASE = $SCRATCH_hai_1075/JSC_USER_PLACEHOLDER == /p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER):
cd /p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER
zstd -d unitree-rl-mjlab.tar.zst

# This build is slow (~10-20 min); do not interrupt it. See HPC gotchas below for
# tmp/cache details and the misleading interrupted-build error.
export APPTAINER_CACHEDIR=/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER/apptainer-cache
mkdir -p "$APPTAINER_CACHEDIR"

apptainer build unitree-rl-mjlab.sif docker-archive://unitree-rl-mjlab.tar
```

The `.sif` keeps the image's baked environment (PYTHONPATH, MUJOCO_GL, venv on PATH,
`WANDB_MODE=disabled`, …), so you only supply the GPU, binds, and workdir at runtime.

### Method B — build on the cluster from `containers/Apptainer.def`

Use only if you can't move the tar across. It re-runs apt + uv, so it needs
**fakeroot** and **network** (JSC's HTTP proxy). Build from `containers/` so the
`%files` paths resolve:

```bash
cd /p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp/containers
apptainer build --fakeroot ../unitree-rl-mjlab.sif Apptainer.def
mv ../unitree-rl-mjlab.sif /p/KIT_WORKSPACE//
```

`Apptainer.def` mirrors `containers/Containerfile`; keep them in sync if deps change
(after a `make -C containers lock`, rebuild whichever image you use).

## 3. Smoke test interactively

Grab a short GPU allocation and check CUDA, then run a few iterations:

```bash
SIF=/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER/unitree-rl-mjlab.sif
REPO=/p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp

# salloc example (adjust account/partition/time):
salloc --account=hai_1075 --partition=booster --gres=gpu:1 --time=00:30:00

# IMPORTANT: on JSC, salloc leaves your shell on the LOGIN node (prompt stays
# jwloginNN) -- it does not drop you onto the compute node. Run inside the allocation
# with `srun`, else the command executes on the GPU-less login node and torch reports
# `cuda False`. (The batch script in step 4 needs no srun -- its body already runs on
# the compute node.)
srun apptainer exec --nv "$SIF" python -c "import torch; print('cuda', torch.cuda.is_available())"

srun apptainer exec --nv \
  --bind "$REPO/unitree_rl_mjlab:/workspace/unitree_rl_mjlab" \
  --bind "/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER/scaldp-logs:/workspace/unitree_rl_mjlab/logs" \
  --pwd /workspace/unitree_rl_mjlab \
  "$SIF" python scripts/train.py Unitree-G1-Flat \
    --env.scene.num-envs=4096 --agent.max_iterations=10
```

> The `xenv`/cross-module warning when submitting to `--partition=booster` from a
> Cluster login node is benign here — everything runs inside the self-contained `.sif`,
> so the host module environment is irrelevant.

How this maps to the podman `make` flow:

| podman (`Makefile`) | Apptainer |
|---|---|
| `--device nvidia.com/gpu=all` | `--nv` (also binds the driver's EGL libs for `MUJOCO_GL=egl`) |
| `-v host:container` mounts | `--bind host:container` |
| image `WORKDIR /workspace/...` | `--pwd /workspace/unitree_rl_mjlab` (Apptainer ignores image WORKDIR) |
| `-e VAR=...` | image env is preserved; override with `--env VAR=...` |

Don't add `--cleanenv` — you want Slurm's `CUDA_VISIBLE_DEVICES` to pass through.

## 4. Two scripts wrap the run + sync steps

Rather than retype the binds/env each time, two helpers encode the invocation we
proved out above. Both are env-overridable (`BASE REPO SIF LOGS CACHE NUM_ENVS
WANDB_MODE …`) and default to JSC_USER_PLACEHOLDER @ `hai_1075`:

| Script | What it does |
|---|---|
| `containers/retired/juwels/juwels-run.sh <Task-ID> [extra train.py flags]` | one training run (the reusable core: `--nv`, binds, `--pwd`, wandb env). Caller picks where: `srun …` inside `salloc`, or invoked by the sbatch. |
| `containers/retired/juwels/juwels-wandb-sync.sh` | upload offline-captured runs from a **login** node. |

The batch script `containers/retired/juwels/juwels-train.sbatch` now just loops `juwels-run.sh` over
the task list, so batch and interactive are byte-identical.

### Sequential batch run (the `train-seq` equivalent)

```bash
mkdir -p /p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER/scaldp-logs # once: Slurm opens --output before the body runs
sbatch containers/retired/juwels/juwels-train.sbatch             # all 4 G1 tasks, num-envs=4096, wandb=offline

# override task list / env count / wandb without editing the file:
TASKS="Unitree-G1-Pyramid Unitree-G1-Inverted-Pyramid" NUM_ENVS=2048 \
  sbatch containers/retired/juwels/juwels-train.sbatch
WANDB_MODE=disabled sbatch containers/retired/juwels/juwels-train.sbatch   # skip wandb + video
```

The repo's multi-GPU path isn't wired, so each job uses **1 GPU**. To run the four
tasks in parallel instead of sequentially, submit four single-task jobs (a Slurm
job array or four `sbatch … TASKS="<one task>"` calls).

### Interactive single run (same script)

```bash
salloc --account=hai_1075 --partition=booster --gres=gpu:1 --time=01:00:00
srun containers/retired/juwels/juwels-run.sh Unitree-G1-Flat                       # full run, wandb offline
srun WANDB_MODE=disabled containers/retired/juwels/juwels-run.sh Unitree-G1-Flat --agent.max_iterations=10  # quick check
```

## 5. wandb: live from the compute node, sync only as a fallback

bwUniCluster compute nodes **have** direct outbound internet — verified 2026-08-13 by
job 6288617 on `uc3n082` (api.wandb.ai, pypi.org, github.com all reachable, no proxy).
So `kit-env.sh` defaults `WANDB_MODE=online` and training logs live, with
`--agent.logger=wandb --video True`. This is the one real workflow gain over JUWELS,
whose compute nodes had none. Rollout videos go to `logs/rsl_rl/<run>/videos/`.

A batch job has no interactive shell, so the key comes from a file on the cluster —
outside the repo, never committed:

```bash
# once, on the cluster; 0600 so only you can read it
ssh kit-cluster 'install -m600 /dev/stdin ~/wandb-api-key.key <<< "<your-key>"'
```

`kit-env.sh` reads `$WANDB_KEY_FILE` (default `~/wandb-api-key.key`) only when
`WANDB_API_KEY` is not already exported.

**A wandb problem never kills a run.** At job start — not submit time —
`kit_wandb_effective_mode` checks that a key exists *and* authenticates against
`api.wandb.ai`, and drops to offline capture with a loud log line if either fails.
Failing a job after a multi-hour queue wait over a credential is far worse than
syncing by hand, and these jobs start hours later with nobody watching. Grep a job
log for `capturing OFFLINE` to see whether it fell back.

(Implementation note: a rejected key still returns HTTP 200 with
`{"data":{"viewer":null}}`, so the probe inspects the response body, not the status
code. The key reaches curl on stdin, never in argv — `/proc` is world-readable on
shared nodes.)

Force offline explicitly whenever you want it — no key needed, no network touched:

```bash
WANDB_MODE=offline sbatch --array=0-2 containers/kit-train.sbatch
```

Upload offline runs later from a **login** node:

```bash
export WANDB_API_KEY=...        # your key — never commit it
containers/kit-wandb-sync.sh    # = cd logs && wandb sync --sync-all wandb inside the image
```

TensorBoard event files are written regardless of wandb (under each `logs/rsl_rl/<run>/`),
so you always have local metrics even without syncing.

## 5b. Evaluate → change → relaunch, one session at a time

The intended day-to-day loop is **bounded**: connect, look at what ran, launch the
next run **detached** with `sbatch`, write it down, disconnect. Nothing needs to
stay running between sessions — you check back later.

**Access.** `~/.ssh/config` defines `Host juwels-cluster` (`User JSC_USER_PLACEHOLDER`) with
connection multiplexing (`ControlMaster auto`, `ControlPersist 8h`). Authenticate
**once** (2FA) to open the master socket, then for ~6–8h every `ssh juwels-cluster
<cmd>` reuses it with no prompt. Check the socket without opening a new login:

```bash
ssh -O check juwels-cluster        # "Master running" => good for ~8h
```

Because the HPC has **no git**, re-sync changed launchers and active training code
before use. Normal PPO usually needs `containers/` plus `unitree_rl_mjlab/`; safe-RL
also needs `scripts/`, `configs/`, and `safe_rl/`. Use non-destructive `rsync -a`
only; do not use `--delete`.

```bash
rsync -a --exclude='.git' --exclude='__pycache__' containers/ juwels-cluster:/p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp/containers/
rsync -a --exclude='.git' --exclude='__pycache__' unitree_rl_mjlab/ juwels-cluster:/p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp/unitree_rl_mjlab/
# safe-RL only:
rsync -a --exclude='.git' --exclude='__pycache__' scripts/ juwels-cluster:/p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp/scripts/
rsync -a --exclude='.git' --exclude='__pycache__' configs/ juwels-cluster:/p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp/configs/
rsync -a --exclude='.git' --exclude='__pycache__' safe_rl/ juwels-cluster:/p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp/safe_rl/
```

**Evaluate (login node, no GPU).** One read-only script summarizes queue state,
finished jobs, run dirs + latest checkpoint/ONNX, and tails the newest Slurm log:

```bash
ssh juwels-cluster '/p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp/containers/retired/juwels/juwels-status.sh'
```

**Change params / policy and relaunch (detached).** All levers are env/`ARGS` on
the existing sbatch scripts — no new commands:

```bash
# new task / more envs:
TASKS="Unitree-G1-Pyramid" NUM_ENVS=8192 sbatch containers/retired/juwels/juwels-train.sbatch

# continue a saved policy (resume from a checkpoint):
TASKS="Unitree-G1-Flat" RESUME_RUN='2026-07-01.*' \
  sbatch containers/retired/juwels/juwels-train.sbatch          # RESUME_CKPT defaults to model_.*.pt

# fresh-seed sweep of one task (4 parallel single-GPU jobs):
TASK=Unitree-G1-Flat SEEDS="0 1 2 3" sbatch --array=0-3 containers/retired/juwels/juwels-sweep.sbatch

# safe-RL / P3O task:
TASKS="Unitree-G1-Pyramid-Safe" RUN_NAME="pyramid-p3o-lateral0" SEED=42 \
  VIDEO_LENGTH=750 VIDEO_INTERVAL=5000 sbatch containers/retired/juwels/juwels-safe-train.sbatch
```

`RESUME_RUN` is a regex over run-dir names under `logs/rsl_rl/<experiment_name>/`;
resume creates a **new** timestamped run dir and continues from the matched
checkpoint (see `scripts/train.py`).

**Log it.** If maintaining the thesis run record, update `docs/continuous/run-details.md` and
`docs/continuous/run-overview.md` with the result, commands, artifacts, and next action.

## 5c. Preserve a reviewed run: scratch → project → workstation

Active jobs continue to read and write only under
`$SCRATCH_hai_1075/JSC_USER_PLACEHOLDER` (`/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER`). Scratch is temporary:
files are automatically removed after 90 days by access/modification age and it has no
backup. JSC project storage is the backed-up cluster tier. See the official
[JUWELS environment](https://apps.fz-juelich.de/jsc/hps/juwels/environment.html) and
[filesystem policy](https://apps.fz-juelich.de/jsc/hps/jusuf/filesystems.html).

Reviewed reproducibility bundles belong under the resolved
`$PROJECT_hai_1075/JSC_USER_PLACEHOLDER/scaldp-artifacts/<bundle-id>/`. For this project, read-only
inspection verified the account root `/p/project1/hai_1075` and full store path on
2026-07-16. Re-run inspection before promotion because permissions and quota change.
The manager uses the supported `jutil project dataquota -p hai_1075` surface and also
checks filesystem free space without writing.

```bash
cd /p/HOME_PLACEHOLDER/JSC_USER_PLACEHOLDER/juwels/scaldp

# Read-only. Exit 0 requires real env expansions, readable scratch, a writable
# existing project ancestor, and a parseable PROJECT quota record.
python scripts/manage_artifacts.py inspect --json

# Validate selection and estimate bytes before requesting the first project write.
python scripts/manage_artifacts.py validate-specs configs/artifacts
python scripts/manage_artifacts.py promote configs/artifacts/<spec>.json --dry-run
```

The first project-storage write is outside the existing JUWELS durable grant and
needs explicit user approval. After approval, promotion stages into a private sibling,
checks every SHA-256, and publishes with one same-filesystem rename. It refuses an
existing bundle ID, never removes the scratch source, and fails before copying if
permissions, free space, or authoritative project quota are insufficient.

```bash
python scripts/manage_artifacts.py promote configs/artifacts/<spec>.json
python scripts/manage_artifacts.py verify <bundle-id>
```

Thesis-critical bundles also require a verified workstation copy. Run this locally;
replace the project account root only if `inspect` showed a different expansion. The
local destination is immutable too, and `sync-local` verifies the same manifest before
publishing it.

```bash
python scripts/manage_artifacts.py sync-local <bundle-id> \
  --remote juwels-cluster --project-root /p/project1/hai_1075 \
  --local-root /path/to/thesis-artifacts
python scripts/manage_artifacts.py verify <bundle-id> \
  --store-root /path/to/thesis-artifacts
```

Restore is conflict-safe: it verifies the durable bundle first, preflights every
target, copies only missing files into their original `scaldp-logs`,
`scaldp-dp-outputs`, and `scaldp-datasets` layout, and refuses the entire operation if
any existing file differs.

```bash
python scripts/manage_artifacts.py restore <bundle-id> --dry-run
python scripts/manage_artifacts.py restore <bundle-id>
```

Bundle selections live in [`configs/artifacts/`](../../configs/artifacts/README.md).
They keep final/resumable checkpoints, exported policies, parameters, provenance,
W&B identity, summaries, selected videos, and consumed assembled datasets. Raw
collection shards, caches, TensorBoard streams, duplicate media, smokes, superseded
runs, and unselected intermediate checkpoints stay out. After both durable copies
verify, record their exact paths and bundle ID in the matching `docs/continuous/run-details.md`
section; that file owns exact artefact locations.

The first acceptance round trip completed on 2026-07-16 with
`r1-nav-foundations-20260710`: 12 files / 10,875,279 bytes verified in project
storage, after restore into an isolated scratch root, and in the workstation store.
Exact locations and the specification hash are recorded under [R1](../continuous/run-details.md#R1).

## 6. HPC gotchas

- **Storage roles:** keep active `.tar`/`.sif`, training logs, and caches on scratch,
  not `$HOME` (small quota). Promote only curated reproducibility bundles to project
  storage and keep a workstation copy of thesis-critical finals. Scratch is purged
  after 90 days and has no backup; project storage is backed up.
- **Build is slow, don't abort:** converting the multi-GB CUDA `.tar` to a squashfs
  `.sif` takes ~10–20 min. A `^C` mid-build yields a misleading
  `unpriv.chmod: ... no such file or directory` (interrupted unpack, not a bad tar).
  Let it finish.
- **Build tmp/cache:** `apptainer build` unpacks into `$APPTAINER_TMPDIR` (default
  `/tmp`) and caches in `$APPTAINER_CACHEDIR` (default `~/.apptainer`). On the JUWELS
  login node `/tmp` is local with ~150G free (verify: `df -h /tmp`) — keep tmp there
  (faster than GPFS scratch for squashfs packing). Point `APPTAINER_CACHEDIR` at
  scratch to spare the home quota; redirect `APPTAINER_TMPDIR` to scratch *only* if
  `/tmp` is actually tight, and `mkdir -p` it first.
- **Warp JIT cache:** the first run of each task compiles warp kernels to
  `~/.cache/warp`. Apptainer bind-mounts `$HOME` by default (so it persists), but to
  spare home quota the sbatch rebinds `…/scratch/.cache` over `$HOME/.cache`.
- **Offline:** the image is fully offline (vendored assets, `WANDB_MODE=disabled`,
  bundled ffmpeg) — compute nodes need no network. For wandb capture add
  `--env WANDB_MODE=offline`; `--video True` records mp4s. Upload later from a
  login/networked node with `wandb sync` (login nodes reach the internet via proxy).
- **EGL:** `--nv` provides the EGL vendor ICD for headless rendering. Pure training
  (no `--video`) doesn't render, so it works even if EGL is misconfigured; only video
  needs it.
- **VRAM:** A100 (40/80 GB) handles `--env.scene.num-envs=4096`+ comfortably — much
  more headroom than the 12 GB local card the README warns about.

## 7. Perception pipeline: collect (sim image) → assemble (lerobot-dp image)

The G11 depth pipeline spans **two** images. Collection runs the frozen experts in
the **sim** `.sif` and dumps neutral `.npz`; assembly repacks those into
LeRobotDatasets in a **second, isolated** `.sif`. They are separate on purpose:
lerobot forces **torch 2.10** while the sim pins **torch 2.12** (mjlab/mujoco-warp)
— decision **P0.3 ISOLATE**. The `.npz` is the seam.

**Collect (sim image, GPU sbatch).** One expert per job, driven by
`configs/experts.yaml`; `.npz` land under `scaldp-logs/collect/<tag>/`:

```bash
EXPERT_TASK=Unitree-G1-Rough TERRAIN=rough MODE=privileged \
  CHECKPOINT=logs/rsl_rl/g1_velocity/<run>/model_4999.pt \
  NUM_EPISODES=20 sbatch --job-name=collect-rough-priv containers/retired/juwels/juwels-collect.sbatch
```

**Assemble + validate (lerobot-dp image, login node, CPU).** Build the second
image with the same Method A flow as the sim `.sif`, then run the login-node
wrapper:

```bash
# on a machine with podman + the image (make -C containers lerobot-build):
podman save lerobot-dp:latest -o lerobot-dp.tar
zstd -T0 lerobot-dp.tar                                  # ~19G -> ~8G
rsync -P lerobot-dp.tar.zst juwels-cluster:/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER/
# on the cluster:
cd /p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER && zstd -d lerobot-dp.tar.zst
export APPTAINER_CACHEDIR=/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER/apptainer-cache
apptainer build lerobot-dp.sif docker-archive://lerobot-dp.tar

# assemble (from scratch .npz) + validate, no GPU/scheduler needed:
containers/retired/juwels/juwels-assemble.sh   # -> $BASE/scaldp-datasets/lerobot/{<tag>,merged_locomotion}
```

Navigation Stage 1 uses the same two images with stricter profiles.

> **Scope note (2026-08-17).** Navigation is a **stretch goal** — not retired, not planned
> for, and not part of the thesis claim (`.agent/decisions.md`, *Thesis claim and the role
> of each approach*). The nav commands below are kept as a working reference, not as an
> active workstream; nothing here is authorized under the 2026-08-14 hold.
>
> **Current-owner note (2026-10-15, R9 L07).** The nav scripts these commands call are
> since retired to `scripts/retired/` (2026-10-14/15, Chris's refactor triage): the
> collectors, evaluators, summarizers, smokes, `nav_stage2_teacher.py` and the session
> launchers. The commands below stay as the record of how the JUWELS nav results were
> produced; the retired files are bannered and are not launchable from the repository
> root paths shown here.

```bash
# Strict nav_flat + nav_obstacles_flat image-backed view and validation.
PROFILE=nav_stage1 COLLECT_ROOT="$BASE/scaldp-logs/collect_nav" \
  OUT_ROOT="$BASE/scaldp-datasets/lerobot_nav_stage1" containers/retired/juwels/juwels-assemble.sh

# Run the local 5-step train/reload/processor smoke before submitting 30k steps.
DATASET_ROOT=datasets/lerobot_nav_stage1/nav_stage1_offline \
  scripts/train_nav_stage1_smoke.sh
PROFILE=nav_stage1 sbatch containers/retired/juwels/juwels-dp-train.sbatch

# One job per terrain for correction; one per mode×terrain for paired evaluation.
OP=correction TERRAIN=flat EXPERT_TASK=Unitree-G1-Nav-Flat \
  TEACHER_CHECKPOINT=logs/.../model_1499.pt DP_CHECKPOINT=/absolute/.../pretrained_model \
  sbatch containers/retired/juwels/juwels-nav-stage1.sbatch
PROFILE=nav_stage1_corrected OFFLINE_ROOT="$BASE/scaldp-logs/collect_nav" \
  CORRECTION_ROOT="$BASE/scaldp-logs/nav_stage1_correction" \
  OUT_ROOT="$BASE/scaldp-datasets/lerobot_nav_stage1" containers/retired/juwels/juwels-assemble.sh
PROFILE=nav_stage1_corrected PRETRAINED=/absolute/offline/pretrained_model \
  sbatch containers/retired/juwels/juwels-dp-train.sbatch
OP=eval MODE=offline_dp TERRAIN=flat TEACHER_CHECKPOINT=logs/.../model_1499.pt \
  DP_CHECKPOINT=/absolute/.../pretrained_model sbatch containers/retired/juwels/juwels-nav-stage1.sbatch
# After all six paired jobs have populated one shared eval root, upload both offline
# training runs from the login node:
SIF="$BASE/lerobot-dp.sif" WANDB_ROOT="$BASE/scaldp-dp-outputs/nav_stage1_offline/train" \
  containers/retired/juwels/juwels-wandb-sync.sh
SIF="$BASE/lerobot-dp.sif" WANDB_ROOT="$BASE/scaldp-dp-outputs/nav_stage1_corrected/train" \
  containers/retired/juwels/juwels-wandb-sync.sh
# Then summarize and resume each existing policy run online. Each receives metrics for
# both terrains and one obstacle rollout from its final checkpoint; the corrected run
# also receives the acceptance gate. WANDB_API_KEY must be set on the login node.
WANDB_MODE=online WANDB_OFFLINE_RUN_ID=<offline-run-id> \
  WANDB_CORRECTED_RUN_ID=<corrected-run-id> \
  containers/retired/juwels/juwels-nav-stage1-summarize.sh
```

Canonical dimensions, seeds, budgets, artifact slots, and the acceptance rule are in
`configs/nav_stage1.yaml`. Each DP server session owns exactly one simulator env; scale
by launching independent sessions/jobs.

Navigation Stage 2 uses newly synchronized 50 Hz demonstrations only after a real
Stage-1 summary passes; it never reuses or upsamples the Stage-1 archives. **Current
status (2026-07-14): the canonical Stage-1 summary failed obstacles, so the commands
below are reference workflow only and must not be launched from the recorded result.**

```bash
# One job per terrain. The launcher verifies STAGE1_CHECKPOINT's tree hash against
# the accepted corrected_dp hash in STAGE1_SUMMARY before recording up to 600 ticks/episode.
OP=collect TERRAIN=flat STAGE1_SUMMARY=logs/deprecated/nav_stage1_eval/summary.json \
  STAGE1_CHECKPOINT=/absolute/stage1-corrected/pretrained_model \
  sbatch containers/retired/juwels/juwels-nav-stage2.sbatch

PROFILE=nav_stage2 COLLECT_ROOT="$BASE/scaldp-logs/nav_stage2" \
  OUT_ROOT="$BASE/scaldp-datasets/lerobot_nav_stage2" containers/retired/juwels/juwels-assemble.sh
DATASET_ROOT=datasets/lerobot_nav_stage2/nav_stage2_offline \
  PRETRAINED=logs/dp/dp_merged_locomotion/train/checkpoints/last/pretrained_model \
  scripts/train_nav_stage2_smoke.sh
PROFILE=nav_stage2 PRETRAINED=/absolute/locomotion-dp/pretrained_model \
  sbatch containers/retired/juwels/juwels-dp-train.sbatch

# Correction: Stage-2 DP acts; privileged navigation PPO + walker supplies 29-D labels.
OP=correction TERRAIN=flat HIGH_LEVEL_CHECKPOINT=logs/.../model_1499.pt \
  STAGE1_SUMMARY=logs/deprecated/nav_stage1_eval/summary.json \
  DP_CHECKPOINT=/absolute/stage2-offline/pretrained_model \
  sbatch containers/retired/juwels/juwels-nav-stage2.sbatch
PROFILE=nav_stage2_corrected OFFLINE_ROOT="$BASE/scaldp-logs/nav_stage2" \
  CORRECTION_ROOT="$BASE/scaldp-logs/nav_stage2" \
  OUT_ROOT="$BASE/scaldp-datasets/lerobot_nav_stage2" containers/retired/juwels/juwels-assemble.sh
PROFILE=nav_stage2_corrected PRETRAINED=/absolute/stage2-offline/pretrained_model \
  sbatch containers/retired/juwels/juwels-dp-train.sbatch

# One job per mode×terrain, then summarize all eight jobs on the login node. After both
# policy-training runs are synced, the summarizer resumes them idempotently with their
# own both-terrain metrics and one final-checkpoint obstacle rollout.
OP=eval MODE=corrected_stage2_dp TERRAIN=flat \
  STAGE1_SUMMARY=logs/deprecated/nav_stage1_eval/summary.json \
  DP_CHECKPOINT=/absolute/stage2-corrected/pretrained_model \
  sbatch containers/retired/juwels/juwels-nav-stage2.sbatch
WANDB_MODE=online WANDB_OFFLINE_RUN_ID=<offline-run-id> \
  WANDB_CORRECTED_RUN_ID=<corrected-run-id> \
  containers/retired/juwels/juwels-nav-stage2-summarize.sh
```

The complete Stage-2 contract and blocked canonical run slots are in
`configs/nav_stage2.yaml`.

`juwels-assemble.sh` is the DP-half counterpart to `juwels-wandb-sync.sh`: CPU-only,
runs on a login node, no `--nv`. Datasets stay on scratch for Phase-3 DP training
(GPU), which the same image is built to host. The `.sif` is GPU-capable
(`torch 2.10.0+cu126`); assembly just doesn't use the GPU (torch cpu ops run fine on
a GPU-less login node). Locally, `make -C containers lerobot-assemble` /
`lerobot-validate` mirror the wrapper.

## See also

- [`docs/current/safe-rl.md`](safe-rl.md) — constrained/safe RL on G1 with `safe_rl` (same image, no rebuild)
- [`docs/current/perception-diffusion-roadmap.md`](perception-diffusion-roadmap.md) — the depth/DP pipeline this feeds
- [`containers/Apptainer.def`](../../containers/Apptainer.def), [`containers/retired/juwels/juwels-train.sbatch`](../../containers/retired/juwels/juwels-train.sbatch)
- [`containers/lerobot/Apptainer.def`](../../containers/lerobot/Apptainer.def), [`containers/retired/juwels/juwels-collect.sbatch`](../../containers/retired/juwels/juwels-collect.sbatch), [`containers/retired/juwels/juwels-assemble.sh`](../../containers/retired/juwels/juwels-assemble.sh)

For shared KIT/KISSKI site selection, native camera-PPO dispatch and the migrated stairs smoke, see [Managed cluster launches](managed-cluster-launch.md).
