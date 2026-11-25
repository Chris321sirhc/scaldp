# Containerized W&B Workspaces client

This is a separate, CPU-only uv project. It uses the W&B public-preview
`wandb-workspaces==0.4.8` package to create one Saved View containing the six
presentation sections in `layouts/base-trudi.json`. It never edits runs or
uploads media.

The client is dry-run by default. The dry run imports no W&B package and needs
no credentials. Only `--apply` can call `Workspace.save_as_new_view()`; that
path requires `WANDB_ENTITY` and `WANDB_PROJECT`, plus either an explicit
`WANDB_API_KEY` or a host `~/.netrc` entry. The netrc file is mounted read-only
inside the client; its contents are never printed.

From the repository root:

```sh
make -C containers wandb-workspaces-lock
make -C containers wandb-workspaces-build
make -C containers wandb-workspaces-dry-run
make -C containers wandb-workspaces-apply \
  WANDB_API_KEY="$WANDB_API_KEY" WANDB_ENTITY=chrismitschmiss \
  WANDB_PROJECT=mjlab

# Repair the existing view in place instead of creating another Saved View:
make -C containers wandb-workspaces-repair \
  WANDB_VIEW_URL="https://wandb.ai/chrismitschmiss/mjlab?nw=dssek93u1xl" \
  WANDB_ENTITY=chrismitschmiss WANDB_PROJECT=mjlab

# Or omit WANDB_API_KEY when ~/.netrc is available:
make -C containers wandb-workspaces-apply \
  WANDB_ENTITY=chrismitschmiss WANDB_PROJECT=mjlab
```

The apply target passes only the layout directory read-only, plus `~/.netrc`
read-only for the fallback path. It does not mount the repository, training
outputs, the whole home directory, or a GPU device. Neither auth branch prints
credential contents. Repair uses the same mounts and calls the in-place `save()`
path exactly once; neither path changes runs, histories, summaries, keys, files,
artifacts, or media.
