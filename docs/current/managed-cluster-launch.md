# Managed training on KIT and KISSKI

Use the same submission command with an explicit site:

```bash
SITE=kit containers/kit/submit.sh 2026-10-16-go2-depth-stairs-smoke train --dry-run
SITE=kisski containers/kit/submit.sh 2026-10-16-go2-depth-stairs-smoke train --dry-run
```

Omit `--dry-run` to submit an authorized job. `--test-only` asks Slurm to validate the job without submitting it. KISSKI submission still needs a separate go-ahead. Create `slurm-logs/` in the submission directory before submission; the submitter also creates it. Run from the deployed repository root or set `REPO` to its absolute path.

`containers/site-profile.sh` selects runtime setup, paths, W&B mode, GPU/CPU resources and node exclusions. Campaigns select the task, evaluation intent, training family, seed and budget. The submitter passes site, campaign slug and absolute repository as script arguments. Depth-stairs submissions also carry source/native/input pins as script arguments and verify them again in the job. The batch body loads the campaign again, so the job can start even when Slurm strips submission-shell exports. Site-pinned campaigns that disagree with the explicit site/repository are refused. KISSKI campaigns must declare `ROBOT` (`g1`, `go2` or `ant`); the job checks every task against it before runtime. KIT-only campaigns containing `ws_find` are refused on KISSKI. Replayed PPO arrays require explicit `TERRAINS` and `SEEDS`, so a dropped export cannot fall back to G1 defaults.

`train.sbatch` dispatches native PPO through `managed-ppo.sh` and `kit-run.sh`. TruDi and action matching retain their own CLI and registry-based continuation. Native PPO retains its producer-owned directory and same-name numbered-checkpoint continuation. The existing `submit.sh … ppo` command remains available for older PPO campaigns.

## Camera PPO stairs smoke

The recipe names Go2 and `Unitree-Go2-Stairs-G1Cmd-Depth`, using `managed_go2_depth_ppo_intent.yaml` (camera actor). It does not use the privileged-teacher intent. On KIT the recipe selects the acceptance orchestrator: target 25, verify provenance/checkpoints/W&B identity, then target 50 in the same native run. Witnesses are enabled for the first leg only. The GPU memory sampler selects one visible GPU UUID, so physical and cgroup GPU indices may differ.

Inside an allocation, each native leg can be replayed through the managed route:

```bash
bash containers/kit/train.sbatch kit 2026-10-16-go2-depth-stairs-smoke "$PWD" 25 "$RUN_NAME"
bash containers/kit/train.sbatch kit 2026-10-16-go2-depth-stairs-smoke "$PWD" 50 "$RUN_NAME"
```

The KISSKI compatibility wrapper accepts its existing cumulative target argument and calls this same route with `kisski`. It reconstructs offline W&B settings inside the batch job. The old dedicated `kit-go2-depth-stairs-run.sh` and its direct submission wrapper `kit-go2-depth-stairs-smoke.sh` are retired. The acceptance orchestrator, postprocess-only recovery and historical evidence readers remain.

Provenance combines the source commit, pinned native submodule commit and a hash of the effective launch/profile/recipe/intent inputs. A Git checkout must be clean, except for the workspace's `.venv` symlink. A deployed tree without Git must provide `.scaldp-commit` and `.scaldp-mjlab-commit` freeze stamps. Changing the launcher after a first leg changes its input hash and refuses continuation under the old producer identity.

Both site profiles default video cadence to 50,000,000 transitions. KISSKI defaults to offline W&B; sync its offline records from the login node after the run. No dependency or image rebuild is required for launcher changes.

## Workstation construction probe

Use the separate workstation command on a small local GPU:

```bash
bash containers/local-probe/run.sh kit localhost/unitree-rl-mjlab-cu126:latest 16
bash containers/local-probe/run.sh kisski localhost/unitree-rl-mjlab-cu126:latest 16
```

The optional third argument selects 1–64 environments (default 16). This default is
intended for the local RTX 4070 SUPER with 12 GB and roughly 3.5 GB already in use.
Use the existing cu126 image for both profiles on this workstation; the probe records
the actual image ID, so it cannot establish compatibility with a different cluster SIF.

This command loads the managed campaign and source/native/input provenance, then
uses the shared native PPO adapter and `kit-run.sh` with local-only settings:
`WANDB_MODE=offline`, the requested environment count, and no production stairs
logging gate. The local runtime observer stops after the real environment
constructor returns, before learning or W&B logger creation. It prints
`LAUNCH_ENV_CONSTRUCTED` and writes `construction.json` beneath the printed evidence
path, recording site, task, count, offline mode, image ID and source commit.

The probe entrypoint and runtime adapter refuse Slurm jobs. Production batch
scripts never source them or consume their count argument. Replaying the standard
campaign restores 4096 environments and the KIT online credential gate even if
local probe variables are present in the environment. No credential needs to be
copied for local construction. A reduced-count probe does not establish full-count
memory capacity, training, logging publication or resume correctness.
