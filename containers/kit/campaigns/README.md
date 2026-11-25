# Campaign `.env` files

One campaign, one slug, one `.env` in this directory. The launchers one
directory up (`train.sbatch`, `eval.sbatch`, `verify.sbatch`) are generic and
carry zero campaign values; this directory is where the values live.

The one command a human types:

    containers/kit/submit.sh <slug> train|eval|verify

## The rule that shapes everything else

Never submit with an sbatch export list (the flag that filters the inherited
environment), and never put campaign values on
the sbatch command line. The site's user-env retrieval requeue-holds such
jobs in every form (four held jobs plus four probes, 2026-09-17/18; see the
`containers/ant-flat-submit.env` header). `submit.sh` sources the `.env` into
the submitting shell and calls `sbatch` plain, so the job inherits the values
through the plain submission environment — the sanctioned channel (probe
7036809). `PARTITION` and `TIME` travel out of the `.env` as plain sbatch CLI
options, which the site accepts.

KISSKI and an external site strip that environment, and the job re-sources the
`.env`. A `.env` that writes `PARTITION="${PARTITION:-}"` then reads empty in
the job (16933678, 16954050; H-E198). So off KIT, `submit.sh` appends
`--scaldp-site-snapshot PARTITION TIME` to the script arguments, and
`scaldp_job_load` validates the pair and exports it before re-sourcing. The
final-mixed, final-smoke and h1a campaigns keep their larger
`--scaldp-route-snapshot`, which already carries the pair.

## File naming

`<YYYY-MM-DD>-<slug>.env`, date first, matching
`^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$`. The date is the campaign's first
job in `.agent/cluster-run-ledger.md`, or the decision date where the ledger
is ambiguous. The same slug names the campaign everywhere else:
`configs/campaigns/<slug>.yaml`, `logs/kit/<slug>/`,
`logs/analysis/<slug>/`, `docs/reports/<slug>/`.

## `.env` format

Exported `KEY=value` lines. The header comment carries the campaign's
rationale condensed: what it is for, which decision or plan owns it, what its
cells mean. That header is the provenance that survives when the one-off
launcher it replaces is gone.

Skeleton:

    # <slug>: one paragraph — what this campaign tests and who decided it.
    export CAMPAIGN="2026-09-20-example"
    export PARTITION="gpu_h100"
    export TIME="24:00:00"
    export RUN_PURPOSE="abl-example"
    export ARRAY="0-3"
    export TASK="...task id from the config..."
    export CONFIG="configs/campaigns/2026-09-20-example.yaml"
    export ENTRY_POINT="train_trudi_mjlab.py"
    export SEED="0"

Required and optional keys per kind:

| Kind | Required | Optional |
|---|---|---|
| `train` | `CAMPAIGN`, `CONFIG`, `TASK`, `ENTRY_POINT`, `SEED`, `PARTITION`, `TIME`, `RUN_PURPOSE`, `RUN_ALGO` | `ARGS`, `ARRAY`, `PROFILE`, `NUM_ENVS`, `ROLLOUT_STEPS`, `VIDEO_EVERY`, `SCALDP_*` |
| `eval` | `CAMPAIGN`, `TASK`, `ENTRY_POINT`, `PARTITION`, `TIME`, `RUN_PURPOSE` | `ARGS`, `ARRAY`, `PROFILE`, `SCALDP_*` |
| `verify` | `CAMPAIGN`, `RUN_DIR`, `VERIFY_ITERATIONS`, `VERIFY_COMPLETION_SOURCE` (+ `VERIFY_SLURM_OUT` when the source is `slurm-out`) | other `VERIFY_*` verifier knobs, `SCALDP_*` |

`ENTRY_POINT` for `train` is `train_trudi_mjlab.py` or
`train_trudi_action_matching.py`; for `eval`, a `scripts/eval_*.py` basename
or a repo-side trainer basename. The launchers fail closed on anything else —
the PPO/mjlab shapes keep their own launchers because their container binds
and working directory differ.

Since AZ WP2 (2026-09-26), the action-matching student takes
`--require-complete` like the Base trainer: the run fails closed unless it
reaches its full budget without a signal stop and writes every evaluation a
full run owes, then records `run_complete.json` (v2). New student campaigns
add the flag to `ARGS`. Campaign `.env` files already launched stay exactly
as they are — the flag is opt-in and legacy invocations are unchanged.

## Array cells

One `.env` drives the whole array. Cell-specific values ride prefixed
variables: `CELL_<n>_<NAME>` overrides `<NAME>` for array cell `<n>`,
including `ARGS`. Unprefixed values are the defaults every cell inherits.
`submit.sh` defaults `ARRAY` to `0-0`, so a single-run campaign still behaves
as a one-cell array, and a non-array submission resolves every lookup at
cell 0.

## Standalone evaluator phase diagnostics

For a one-off evaluator smoke where a native abort leaves no Python traceback,
add `export SCALDP_EVAL_PHASE_MARKERS="1"` to that campaign's `.env`. The
standalone TruDi evaluator then writes flushed stderr markers around W&B report
publication, deployment and qualitative clip recording, video upload, logger
finish, and normal `main()` completion. `eval.sbatch` also enables
`PYTHONFAULTHANDLER=1` for the container. Remove the campaign variable after the
diagnostic run; markers are disabled by default and do not change records or
W&B keys.

## Paths inside the `.env`

`$LOGS`, `$BASE` and `$SIF` resolve inside the job (from `kit-env.sh`), not
in the submitting shell, so `.env` values cannot reference them. The relative
forms are the convention:

- `RUN_DIR` (verify): relative to the logs root —
  `<slug>/<task>-<arrayjob>_<cell>_s<seed>`. The launcher reads it as
  `$LOGS/$RUN_DIR` on the host and `/workspace/logs/$RUN_DIR` in the
  container.
- `VERIFY_SLURM_OUT` (verify, `slurm-out` source): relative to the repo root —
  `slurm-logs/<job-name>-<array>_<cell>.out`. The launcher reads it as
  `/workspace/$VERIFY_SLURM_OUT` in the container.
- `CONFIG` (train): repo-relative, e.g. `configs/campaigns/<slug>.yaml`.

## Job naming

`submit.sh` sets `--job-name=<kind>-<slug>` (for example
`train-2026-09-20-example`), and the launchers write to
`slurm-logs/<job-name>-<array>_<cell>.out`. Verify jobs are not arrays and
write `slurm-logs/<job-name>-<jobid>.out`. A verify `.env` that reads a
training cell's Slurm log in `slurm-out` mode writes the full produced name
into `VERIFY_SLURM_OUT`.

## Continuing a training cell

`train.sbatch` keeps the first run identity for each campaign cell in
`<LOGS>/<campaign>/runs.tsv` (cell, seed, run name, first job id). Resubmit the same
campaign and cell to continue it: the launcher looks up that record and uses the same
run name and directory. It resumes the highest numeric `model_<T>.pt`; if the recorded
run directory has no numbered checkpoint, it refuses to start over there. Do not add a
`resume.` purpose or rename the directory. A completed target resubmitted unchanged is
refused; raise only `training.total_transitions` to extend that run. Other config changes
need a new `warmstart.` run and a pointer to the source.

Before submission, use a clean archive tree at a dedicated path such as
`$HOME/scaldp-run-identity`, verify its recorded SHA-256, and set `REPO` to that tree.
Do not launch from `$HOME/scaldp` or an uncommitted working tree. The following is an
operator recipe only; it is not a job submission performed by this change:

    REPO="$HOME/scaldp-run-identity" \
      "$HOME/scaldp-run-identity/containers/kit/submit.sh" <campaign-slug> train

`submit.sh` sources the campaign `.env` and calls plain `sbatch` with the site's accepted
partition, time, and array options. Never add `--export`, and do not put campaign values
on the `sbatch` command line. Keep the campaign slug and cell mapping unchanged when
continuing; edit the campaign budget only for an intentional extension. This recipe
does not authorize or imply that any job was submitted.

For a non-campaign launcher, the intended selector is `RUN_NAME=<first-leg name>` in
the plain submission environment. Do not use the historical `RESUME_RUN` regex. The
PPO continuation selector and W&B reattachment still need the planned smoke; do not
call that path verified before it passes. Direct trainer calls accept `--run-name` to set
an identity, but a continuation must point at the original run directory and preserve
the original name and W&B id.

## Checks

`tests/test_kit_campaign_launchers.py` fails when a campaign token leaks into
a launcher, when a launcher accepts a missing required variable, when the
slug regex drifts, or when sbatch's export flag appears anywhere under
`containers/kit/`.
