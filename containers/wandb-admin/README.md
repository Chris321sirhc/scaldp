# wandb-admin

Read-only inventory and prune-proposal tooling for the `christopher-gabrian` Weights &
Biases account.

This is its **own uv project**, deliberately separate from `containers/pyproject.toml`.
That file mirrors the `unitree_rl_mjlab` submodule's dependencies so uv can pin the
training image; adding `wandb` there would change what the container installs. Nothing
here ever reaches the cluster.

## Usage

Everything runs through `--project`, from the repository root:

```bash
# 1. Inventory every run in every project (~3 min, ~300 runs).
uv run --project containers/wandb-admin wandb-inventory --out wandb-inventory.json

# Faster pass without the per-run file listing (loses the video/other split):
uv run --project containers/wandb-admin wandb-inventory --no-files --out inv-fast.json

# One project only, with config/summary for provenance:
uv run --project containers/wandb-admin wandb-inventory \
    --project mjlab --with-config --out mjlab.json

# 2. Render the tiered markdown proposal.
uv run --project containers/wandb-admin wandb-report \
    --inventory wandb-inventory.json \
    --tiers containers/wandb-admin/tiers.json \
    --out docs/current/wandb-storage-prune-proposal.md
```

## Where the byte numbers come from

`Run.storageBytes` over GraphQL — the per-run total the wandb server accounts for, the
same figure the usage page is built from. It is not an estimate. Summed across all 293
runs it reproduces the entity total (`entity.storageBytes`) to within 5 MB, which is the
account's non-run storage.

Where the server returns no per-run total, the tool falls back to summing the sizes of
the run's logged files and records `byte_source: file_sum` in the JSON, so a fallback is
never silent. The video / other-media / other split is always a file sum, since the
server total is not itemised.

The public Python API (`wandb.Api`) does not expose per-run bytes, so `wbapi.try_graphql`
issues the query directly. On wandb ≥ 0.22 that routes through the wandb-core sidecar
(`Api._service_api.execute_graphql`); older clients fall back to the gql client. A server
that rejects the query returns `None` rather than raising, which is what drives the
`file_sum` fallback.

## Credentials

The wandb client reads the key itself, from `~/.netrc` (machine `api.wandb.ai`) or
`$WANDB_API_KEY`. If neither exists, `$HOME/wandb-api-key.key` is loaded into the
environment. The key is never printed, logged, or written anywhere by this tooling.

## Deletion

`wandb-prune` exists but **has never been run with `--confirm`**. It is guarded
structurally, not by convention:

- There is no selection mode. Runs come either from an explicit `--run-id` list or from a
  `--plan` file that names every run by id. With neither, it refuses to start.
- Without `--confirm` it resolves the whole selection against the live account, prints
  exactly what it would do, and exits having issued no mutating call.
- `--mode files` deletes only files matching `--glob` (default `media/videos/*`) and
  leaves metrics, config and summary intact. `--mode run` deletes the run itself.

### Which clips survive

A run that keeps only early clips still satisfies "metrics and video" on paper while being
useless as evidence, so retention is explicit. Files are ordered by the training step
parsed from the filename (`video_<step>_<hash>.mp4`), not lexically:

| `--keep-strategy` | Keeps |
|---|---|
| `evenly-spaced` | `--keep` clips spread across training, **endpoints included**, so the newest kept clip is the run's last |
| `first-mid-last` | evenly-spaced with k=3 |
| `newest` | the `--keep` highest-step clips |

### The full dry run

```bash
# Resolve every tier in tiers.json against the live account. Deletes nothing.
uv run --project containers/wandb-admin wandb-prune \
    --plan containers/wandb-admin/tiers.json \
    --manifest-json manifest.json

# Fold the exact numbers back into the report.
uv run --project containers/wandb-admin wandb-report \
    --inventory wandb-inventory.json \
    --tiers containers/wandb-admin/tiers.json \
    --manifest manifest.json \
    --out docs/current/wandb-storage-prune-proposal.md
```

`wandb-report` refuses a manifest whose `confirmed` flag is true, so a proposal can never
be rendered from a prune that already happened.

Deletion is Chris's call. `tiers.json` is a proposal awaiting sign-off; running it is a
separate, explicitly authorized act.

## Files

| Path | What it is |
|---|---|
| `src/wandb_admin/wbapi.py` | credential handling and the GraphQL escape hatch |
| `src/wandb_admin/inventory.py` | read-only enumeration; writes the inventory JSON |
| `src/wandb_admin/report.py` | inventory + tiers + manifest → markdown; never contacts wandb |
| `src/wandb_admin/prune.py` | the guarded deletion path |
| `tiers.json` | the proposed tier assignment, with per-run justification |
