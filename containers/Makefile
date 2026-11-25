# Ergonomic wrappers around podman for the unitree_rl_mjlab container.
#
# This is the primary day-to-day driver (compose.yaml is the declarative
# alternative). It uses the most reliable GPU path on this host: podman + the
# NVIDIA Container Toolkit CDI device `nvidia.com/gpu=all`.
#
# Examples:
#   make lock                                  # regenerate uv.lock (host uv, needs network)
#   make build                                 # build the image (needs network)
#   make shell                                 # interactive GPU shell in the container
#   make train ARGS="Unitree-G1-Flat --env.scene.num-envs=1024"
#   make play  ARGS="Unitree-G1-Flat --checkpoint_file=logs/rsl_rl/g1_velocity/<ts>/model_xx.pt"
#   make csv2npz ARGS="--input-file src/assets/motions/g1/dance1_subject2.csv --output-name dance1_subject2.npz --input-fps 30 --output-fps 50 --robot g1"

IMAGE       ?= unitree-rl-mjlab:latest
HERE        := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
REPO_ROOT   := $(abspath $(HERE)/..)
SUBMODULE   := $(REPO_ROOT)/unitree_rl_mjlab
LOGS        := $(REPO_ROOT)/logs

# LeRobot / DiffusionPolicy (DP-half) container — isolated from the sim image by a
# torch-pin conflict (P0.3). Assembles the .npz collection dump into LeRobotDatasets.
LEROBOT_IMAGE ?= lerobot-dp:latest
LEROBOT_DIR   := $(HERE)/lerobot
COLLECT       := $(LOGS)/collect
DATASETS      := $(REPO_ROOT)/datasets

# CPU-only, presentation-only W&B Workspaces client. It is intentionally a
# separate uv project: the training image must not acquire W&B workspace tools.
WANDB_WORKSPACES_IMAGE ?= scaldp-wandb-workspaces:latest
WANDB_WORKSPACES_DIR   := $(HERE)/wandb-workspaces
TRUDI_RUN = podman run --rm -it \
	--device nvidia.com/gpu=all --ipc=host \
	-e MUJOCO_GL=egl \
	-e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
	-v $(REPO_ROOT):/workspace \
	-v $(REPO_ROOT)/.cache/warp:/root/.cache/warp \
	-w /workspace $(IMAGE)

# Unattended C-TruDi campaign surface: no TTY (so it survives nohup/detach) and
# OFFLINE wandb capture of metrics + evaluation clips. Upload with `make wandb-sync`.
# NUM_ENVS (optional) skips the capacity ladder with a count verified in a clean process.
# TRUDI_TASKS (optional) selects a subset, e.g. "slopes rough waves" for a restart.
# TARGET_MINIBATCH_SIZE (optional) keeps minibatch size equal across terrain capacities.
TRUDI_WANDB_PROJECT ?= scaldp-trudi
# Fall back to the gitignored wandb.key so the key is never typed on a command line
# (exported by name, so it does not appear in `ps` or in podman's arguments).
WANDB_API_KEY ?= $(shell [ -f $(REPO_ROOT)/wandb.key ] && tr -d '\r\n' < $(REPO_ROOT)/wandb.key)
export WANDB_API_KEY
TRUDI_CONTAINER ?= trudi-campaign
# Minute-resolution and append-only: a same-day relaunch must never truncate the log
# of an earlier one.
CAMPAIGN_LOG ?= campaign-$(shell date +%F_%H%M).log
NUM_ENVS ?=
TRUDI_TASKS ?=
TARGET_MINIBATCH_SIZE ?=
TRUDI_RUN_BATCH = podman run --rm \
	--device nvidia.com/gpu=all --ipc=host \
	-e MUJOCO_GL=egl \
	-e NUM_ENVS=$(NUM_ENVS) \
	-e PROFILE=$(TRUDI_PROFILE) \
	-e WANDB_MODE=offline -e WANDB_PROJECT=$(TRUDI_WANDB_PROJECT) \
	-e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
	-v $(REPO_ROOT):/workspace \
	-v $(REPO_ROOT)/.cache/warp:/root/.cache/warp \
	-w /workspace $(IMAGE)

# PPO visualization/recording surface. The nested artifact binds are read-only
# even though the repository source mount remains writable for ignored outputs.
# Both teacher sets are bound: karam_specialists is the live set every loader
# resolves by default (D27), trudi is the retired wave_transfer set, still needed
# to reproduce the historical PV1-PV3 recordings.
PPO_RUN = podman run --rm --device nvidia.com/gpu=all --ipc=host \
	-e MUJOCO_GL=egl \
	-e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
	-v $(REPO_ROOT):/workspace \
	-v $(REPO_ROOT)/artifacts/karam_specialists:/workspace/artifacts/karam_specialists:ro \
	-v $(REPO_ROOT)/artifacts/trudi:/workspace/artifacts/trudi:ro \
	-v $(REPO_ROOT)/.cache/warp:/root/.cache/warp \
	-w /workspace $(IMAGE)

# wandb project for offline-captured runs (override: make train-logged WANDB_PROJECT=foo).
WANDB_PROJECT ?= unitree-rl-mjlab

# The live specialist aliases are `<family>-spec` (D27, 2026-08-18); `stairs-ft` names
# the RETIRED wave_transfer set and is no longer a sane default.
PROFILE ?= stairs-spec
TRUDI_PROFILE ?= canonical_reverse_base
FAMILY ?= all
SEED ?= 0
SECONDS ?= 20
HOST_PORT ?= 18080

# Common podman run invocation: GPU, shared mem, mounted source + host logs.
# $(EXTRA) lets individual targets inject extra env (e.g. wandb mode).
PODMAN_RUN = podman run --rm -it \
	--device nvidia.com/gpu=all \
	--ipc=host \
	-v $(SUBMODULE):/workspace/unitree_rl_mjlab \
	-v $(LOGS):/workspace/unitree_rl_mjlab/logs \
	-e MUJOCO_GL=egl \
	$(EXTRA) \
	-w /workspace/unitree_rl_mjlab \
	$(IMAGE)

# CPU-only podman run for the lerobot-dp image (assembly/validation needs no GPU).
LEROBOT_RUN = podman run --rm \
	-v $(REPO_ROOT)/scripts:/workspace/scripts \
	-v $(COLLECT):/workspace/collect \
	-v $(DATASETS):/workspace/datasets \
	-w /workspace $(LEROBOT_IMAGE)

# GPU podman run for the lerobot-dp image (DP open-loop eval / policy server).
LEROBOT_RUN_GPU = podman run --rm --device nvidia.com/gpu=all --ipc=host \
	-v $(REPO_ROOT)/scripts:/workspace/scripts \
	-v $(DATASETS):/workspace/datasets \
	-v $(LOGS):/workspace/logs \
	-w /workspace $(LEROBOT_IMAGE)

.PHONY: lock build shell train train-seq train-logged train-seq-logged wandb-sync play csv2npz smoke gpu-check clean \
	lerobot-lock lerobot-build lerobot-gpu-check lerobot-assemble lerobot-validate lerobot-dp-openloop \
	wandb-workspaces-lock wandb-workspaces-build wandb-workspaces-dry-run wandb-workspaces-apply wandb-workspaces-repair \
	trudi-env-smoke trudi-preflight trudi-smoke trudi-train trudi-train-four trudi-campaign \
	trudi-forward-smoke trudi-train-four-dry-run \
	trudi-wandb-sync trudi-eval trudi-view dppo-smoke

.PHONY: ppo-view ppo-spec-view ppo-record ppo-oracle-view ppo-oracle-record \
	moe-view dp-view nav-view

## Regenerate uv.lock from pyproject.toml (runs host uv; needs network).
lock:
	cd $(HERE) && uv lock

## Build the base image (needs network: base image pull + apt + uv sync).
build:
	podman build -t $(IMAGE) -f $(HERE)/Containerfile $(HERE)

## Interactive GPU shell inside the container.
shell: | $(LOGS)
	$(PODMAN_RUN) bash

## Quick sanity check that the GPU + key imports work.
gpu-check: | $(LOGS)
	$(PODMAN_RUN) python -c "import torch, mujoco_warp, mjlab; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"

## Train. Pass a task + flags via ARGS=...
train: | $(LOGS)
	$(PODMAN_RUN) python scripts/train.py $(ARGS)

## Train several tasks back-to-back in one container (shared warp JIT cache, less
## per-run overhead). Applies the shared ARGS to each task in TASKS.
## Usage:
##   make train-seq \
##     TASKS="Unitree-G1-Flat Unitree-G1-Rough Unitree-G1-Pyramid Unitree-G1-Inverted-Pyramid" \
##     ARGS="--env.scene.num-envs=1024"
train-seq: | $(LOGS)
	$(PODMAN_RUN) bash -lc 'set -e; for t in $(TASKS); do \
	  echo "===== train $$t ====="; python scripts/train.py $$t $(ARGS); done'

## Like train-seq but with OFFLINE wandb capture + rollout videos for each task.
## Usage: same as train-seq (metrics/mp4s land in logs/wandb, logs/.../videos).
train-seq-logged: EXTRA = -e WANDB_MODE=offline -e WANDB_PROJECT=$(WANDB_PROJECT)
train-seq-logged: | $(LOGS)
	$(PODMAN_RUN) bash -lc 'set -e; for t in $(TASKS); do \
	  echo "===== train $$t ====="; \
	  python scripts/train.py $$t $(ARGS) --agent.logger=wandb --video True; done'

## Train with OFFLINE wandb capture + rollout videos. Metrics and mp4s are stored
## locally (logs/wandb, logs/.../videos); upload later with `make wandb-sync`.
## Pass task + flags via ARGS=..., e.g. ARGS="Unitree-G1-Flat --env.scene.num-envs=1024".
train-logged: EXTRA = -e WANDB_MODE=offline -e WANDB_PROJECT=$(WANDB_PROJECT)
train-logged: | $(LOGS)
	$(PODMAN_RUN) python scripts/train.py $(ARGS) --agent.logger=wandb --video True

## Upload all offline-captured wandb runs (metrics + videos). Needs internet +
## WANDB_API_KEY in your host env. Run this from a machine with network access.
wandb-sync: EXTRA = -e WANDB_API_KEY -e WANDB_PROJECT=$(WANDB_PROJECT)
wandb-sync: | $(LOGS)
	$(PODMAN_RUN) sh -c 'wandb sync --sync-all logs/wandb'

## Upload one C-TruDi offline run: make trudi-wandb-sync RUN=logs/wandb/offline-run-...
## Sync only after that run has finished; a run still being written uploads partial.
## Needs network. The key comes from the environment or the gitignored wandb.key.
trudi-wandb-sync: | $(LOGS)
	@test -n "$(RUN)" || { echo "set RUN=logs/wandb/offline-run-..."; exit 2; }
	podman run --rm --network host \
		-e WANDB_API_KEY -e WANDB_PROJECT=$(TRUDI_WANDB_PROJECT) \
		-v $(REPO_ROOT):/workspace -w /workspace $(IMAGE) \
		wandb sync $(RUN)

## Small smoke train on 12 GB VRAM.
smoke: | $(LOGS)
	$(PODMAN_RUN) python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=1024

## Play / visualize a checkpoint. Pass flags via ARGS=...
play: | $(LOGS)
	$(PODMAN_RUN) python scripts/play.py $(ARGS)

## Convert a CSV motion to NPZ. Pass flags via ARGS=...
csv2npz: | $(LOGS)
	$(PODMAN_RUN) python scripts/csv_to_npz.py $(ARGS)

$(LOGS):
	mkdir -p $(LOGS)

$(DATASETS):
	mkdir -p $(DATASETS)

# ---- LeRobot / DP-half container -------------------------------------------

## Regenerate the lerobot-dp uv.lock (host uv; needs network).
lerobot-lock:
	cd $(LEROBOT_DIR) && uv lock

## Build the lerobot-dp image (needs network: base pull + apt + uv sync).
lerobot-build:
	podman build -t $(LEROBOT_IMAGE) -f $(LEROBOT_DIR)/Containerfile $(LEROBOT_DIR)

## Sanity check: lerobot + GPU torch import inside the lerobot-dp image.
lerobot-gpu-check:
	podman run --rm --device nvidia.com/gpu=all $(LEROBOT_IMAGE) \
	  python -c "import lerobot, torch; print('lerobot', lerobot.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

## Assemble the .npz collection dump (logs/collect) into LeRobotDatasets (datasets/).
lerobot-assemble: | $(DATASETS)
	$(LEROBOT_RUN) python /workspace/scripts/assemble_lerobot.py \
	  --collect-root /workspace/collect --out-root /workspace/datasets

## Validate the assembled datasets (renders spot-check PNGs under datasets/).
lerobot-validate: | $(DATASETS)
	$(LEROBOT_RUN) python /workspace/scripts/validate_lerobot.py \
	  --out-root /workspace/datasets --render-dir /workspace/datasets/_validate_render

## Open-loop action-reproduction eval for the DiffusionPolicy (Phase 3.2). Runs in
## the lerobot-dp GPU image; replays GT obs through the DP and compares predicted
## vs recorded expert action, stratified per terrain. Example:
##   make lerobot-dp-openloop ARGS="--checkpoint logs/dp/dp_merged_locomotion/train/checkpoints/last/pretrained_model \
##     --dataset-root datasets/lerobot_dp/merged_locomotion --episodes-per-terrain 3 --num-inference-steps 20"
lerobot-dp-openloop:
	$(LEROBOT_RUN_GPU) python -u /workspace/scripts/eval_dp_openloop.py $(ARGS)

# ---- Presentation-only W&B Workspaces client -------------------------------

## Regenerate the dedicated W&B Workspaces lockfile (host uv; needs network).
wandb-workspaces-lock:
	cd $(WANDB_WORKSPACES_DIR) && uv lock

## Build the CPU-only image. Its context is only containers/wandb-workspaces/.
wandb-workspaces-build:
	podman build -t $(WANDB_WORKSPACES_IMAGE) -f $(WANDB_WORKSPACES_DIR)/Containerfile $(WANDB_WORKSPACES_DIR)

## Dry-run is the default presentation workflow: no credentials, no W&B import,
## no repository mount, and no live request.
wandb-workspaces-dry-run:
	podman run --rm $(WANDB_WORKSPACES_IMAGE)

## Explicit live action. The only host binds are the layout directory and, when
## no explicit key is supplied, $HOME/.netrc read-only at /root/.netrc.
## Requires WANDB_ENTITY and WANDB_PROJECT, plus either WANDB_API_KEY or ~/.netrc.
wandb-workspaces-apply:
	@test "$(origin WANDB_PROJECT)" != "file" || { echo "WANDB_PROJECT must be supplied explicitly" >&2; exit 2; }
	@test -n "$(WANDB_ENTITY)" || { echo "WANDB_ENTITY is required" >&2; exit 2; }
	@test -n "$(WANDB_PROJECT)" || { echo "WANDB_PROJECT is required" >&2; exit 2; }
	@if [ "$(origin WANDB_API_KEY)" = "environment" ] || [ "$(origin WANDB_API_KEY)" = "command line" ]; then \
		test -n "$${WANDB_API_KEY}" || { echo "WANDB_API_KEY is empty" >&2; exit 2; }; \
		podman run --rm \
			-e WANDB_API_KEY -e WANDB_ENTITY -e WANDB_PROJECT \
			-v $(WANDB_WORKSPACES_DIR)/layouts:/opt/app/layouts:ro \
			$(WANDB_WORKSPACES_IMAGE) --apply; \
	else \
		test -f "$(HOME)/.netrc" || { echo "no WANDB_API_KEY or $(HOME)/.netrc" >&2; exit 2; }; \
		podman run --rm \
			-e WANDB_ENTITY -e WANDB_PROJECT \
			-v $(WANDB_WORKSPACES_DIR)/layouts:/opt/app/layouts:ro \
			-v "$(HOME)/.netrc:/root/.netrc:ro" \
			$(WANDB_WORKSPACES_IMAGE) --apply; \
	fi

## Explicitly repair an existing Saved View in place. Requires WANDB_VIEW_URL,
## explicit identity, and either WANDB_API_KEY or a host ~/.netrc.
wandb-workspaces-repair:
	@test -n "$(WANDB_VIEW_URL)" || { echo "WANDB_VIEW_URL is required" >&2; exit 2; }
	@test "$(origin WANDB_PROJECT)" != "file" || { echo "WANDB_PROJECT must be supplied explicitly" >&2; exit 2; }
	@test -n "$(WANDB_ENTITY)" || { echo "WANDB_ENTITY is required" >&2; exit 2; }
	@test -n "$(WANDB_PROJECT)" || { echo "WANDB_PROJECT is required" >&2; exit 2; }
	@if [ "$(origin WANDB_API_KEY)" = "environment" ] || [ "$(origin WANDB_API_KEY)" = "command line" ]; then \
		test -n "$${WANDB_API_KEY}" || { echo "WANDB_API_KEY is empty" >&2; exit 2; }; \
		podman run --rm \
			-e WANDB_API_KEY -e WANDB_ENTITY -e WANDB_PROJECT \
			-v $(WANDB_WORKSPACES_DIR)/layouts:/opt/app/layouts:ro \
			$(WANDB_WORKSPACES_IMAGE) --apply --view-url "$(WANDB_VIEW_URL)"; \
	else \
		test -f "$(HOME)/.netrc" || { echo "no WANDB_API_KEY or $(HOME)/.netrc" >&2; exit 2; }; \
		podman run --rm \
			-e WANDB_ENTITY -e WANDB_PROJECT \
			-v $(WANDB_WORKSPACES_DIR)/layouts:/opt/app/layouts:ro \
			-v "$(HOME)/.netrc:/root/.netrc:ro" \
			$(WANDB_WORKSPACES_IMAGE) --apply --view-url "$(WANDB_VIEW_URL)"; \
	fi

# ---- C-TruDi / DPPO ---------------------------------------------------------

## Reset and step each of the four synchronized specialist environments.
trudi-env-smoke: | $(LOGS)
	$(TRUDI_RUN) python -u scripts/smoke_trudi_envs.py --device cuda:0 --num-envs 2

## Capacity probe (4096 -> 2048 -> 1024), including one full collection/update.
## Usage: make trudi-preflight TASK=Unitree-G1-Stairs CONFIG=configs/trudi/stairs.yaml
trudi-preflight: | $(LOGS)
	$(TRUDI_RUN) python -u scripts/train_trudi_mjlab.py $(TASK) \
		--config $(CONFIG) --profile $(TRUDI_PROFILE) --device cuda:0 --preflight-only

## One-iteration simulator smoke. Uses 64 envs so 128 minibatches remain valid.
trudi-smoke: | $(LOGS)
	$(TRUDI_RUN) python -u scripts/train_trudi_mjlab.py Unitree-G1-Stairs \
		--config configs/trudi/stairs.yaml --profile canonical_reverse_base --device cuda:0 --num-envs 64 --max-iterations 1 --smoke

## One-iteration forward-profile simulator smoke: collect/update/checkpoint/reload.
trudi-forward-smoke: | $(LOGS)
	$(TRUDI_RUN) python -u scripts/train_trudi_mjlab.py Unitree-G1-Stairs \
		--config configs/trudi/stairs.yaml --profile forward_trajectory_kl_base --device cuda:0 --num-envs 64 --max-iterations 1 --smoke

## Train one specialist. Pass TASK, CONFIG and optional ARGS (e.g. --resume ...).
trudi-train: | $(LOGS)
	$(TRUDI_RUN) python -u scripts/train_trudi_mjlab.py $(TASK) \
		--config $(CONFIG) --profile $(TRUDI_PROFILE) --device cuda:0 $(ARGS)

## Preflight once, then train all four specialists sequentially at that capacity.
## Unattended: no TTY, offline wandb metrics + evaluation clips per task.
trudi-train-four: | $(LOGS)
	$(TRUDI_RUN_BATCH) bash scripts/train_trudi_four.sh

## Local, side-effect-free multi-terrain launch resolution.
trudi-train-four-dry-run:
	PROFILE=$(TRUDI_PROFILE) bash $(REPO_ROOT)/scripts/train_trudi_four.sh --dry-run $(TRUDI_TASKS)

## Same campaign, detached: the container outlives the launching shell (it does not
## outlive a reboot). Follow with `podman logs -f $(TRUDI_CONTAINER)` or the log file.
## Usage: make trudi-campaign TRUDI_TASKS="slopes rough waves" TARGET_MINIBATCH_SIZE=2048
trudi-campaign: | $(LOGS)
	podman run -d --name $(TRUDI_CONTAINER) --rm \
		--device nvidia.com/gpu=all --ipc=host \
		-e MUJOCO_GL=egl \
		-e NUM_ENVS=$(NUM_ENVS) \
		-e PROFILE=$(TRUDI_PROFILE) \
		-e TASKS="$(TRUDI_TASKS)" \
		-e SEEDS="$(SEEDS)" \
		-e TARGET_MINIBATCH_SIZE=$(TARGET_MINIBATCH_SIZE) \
		-e WANDB_MODE=offline -e WANDB_PROJECT=$(TRUDI_WANDB_PROJECT) \
		-e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
		-v $(REPO_ROOT):/workspace \
		-v $(REPO_ROOT)/.cache/warp:/root/.cache/warp \
		-w /workspace $(IMAGE) \
		bash -c 'bash scripts/train_trudi_four.sh >> logs/trudi/$(CAMPAIGN_LOG) 2>&1'
	@echo "detached as $(TRUDI_CONTAINER); log: logs/trudi/$(CAMPAIGN_LOG)"

## Usage: make trudi-eval TASK=... CKPT=... ARGS="--episodes 100 --sampler sde"
trudi-eval: | $(LOGS)
	$(TRUDI_RUN) python -u scripts/eval_trudi_mjlab.py $(TASK) \
		--checkpoint $(CKPT) $(ARGS)

## Direct Viser deployment (ODE sampler, fixed seed). HOST_PORT defaults to 18080.
trudi-view: HOST_PORT ?= 18080
trudi-view: | $(LOGS)
	podman run --rm -it --device nvidia.com/gpu=all --ipc=host \
		-p $(HOST_PORT):8080 -e MUJOCO_GL=egl \
		-e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
		-v $(REPO_ROOT):/workspace -w /workspace $(IMAGE) \
		python -u scripts/view.py --family trudi --task $(TASK) --ckpt $(CKPT) --port 8080 $(VIEW_ARGS)

## View a manifest-backed supplied PPO alias. PROFILE defaults to stairs-spec.
## Wraps scripts/view.py --family rsl (the play.py/manifest command builders);
## pass extra RSL_ARGS, e.g. RSL_ARGS="--dry-run".
ppo-view:
	cd $(REPO_ROOT) && python3 scripts/view.py --family rsl --alias $(PROFILE) \
		--host-port $(HOST_PORT) $(RSL_ARGS)

## View the teacher-side MoE demonstrator (specialists-as-action-space) in Viser.
## Family flags go through ARGS, e.g.:
##   make moe-view ARGS="--blend --blend-temperature 0.5"
##   make moe-view ARGS="--smoke-steps 20"        # headless JSON, no browser
moe-view: | $(LOGS)
	mkdir -p $(REPO_ROOT)/.cache/warp
	podman run --rm -it --device nvidia.com/gpu=all --ipc=host \
		-p $(HOST_PORT):8080 -e MUJOCO_GL=egl \
		-e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
		-v $(REPO_ROOT):/workspace \
		-v $(REPO_ROOT)/artifacts/karam_specialists:/workspace/artifacts/karam_specialists:ro \
		-v $(REPO_ROOT)/.cache/warp:/root/.cache/warp \
		-w /workspace $(IMAGE) \
		python -u scripts/view.py --family moe --port 8080 $(ARGS)

## View the locomotion DiffusionPolicy through the two-container bridge: the DP
## policy server in the lerobot-dp image, the viewer in the sim image, health
## poll between the two, both torn down on exit. Host python drives podman via
## scripts/view.py --family dp. Family flags go through ARGS, e.g.
##   make dp-view ARGS="--terrain rough --inference-steps 10"
dp-view: | $(LOGS)
	python3 scripts/view.py --family dp --host-port $(HOST_PORT) $(ARGS)

## Hierarchical navigation viewers: the Stage-1 DP bridge (default) or a nav
## PPO replay paired with its walker (--replay). Examples:
##   make nav-view ARGS="--terrain obstacles"
##   make nav-view ARGS="--replay --alias blindrough --dry-run"
nav-view: | $(LOGS)
	python3 scripts/view.py --family nav --host-port $(HOST_PORT) $(ARGS)

## View one provided specialist in Viser by family name, in the task it was trained
## in. FAMILY is stairs|slopes|rough|waves (default stairs); HOST_PORT defaults to
## 18080. This is the supported path for the karam_specialists checkpoints: they are
## safe_rl-format (actor.network.*), so unitree's scripts/play.py cannot load them.
##   make ppo-spec-view FAMILY=waves
ppo-spec-view: FAMILY = stairs
ppo-spec-view: | $(LOGS)
	mkdir -p $(REPO_ROOT)/.cache/warp
	podman run --rm -it --device nvidia.com/gpu=all --ipc=host \
		-p $(HOST_PORT):8080 -e MUJOCO_GL=egl \
		-e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
		-v $(REPO_ROOT):/workspace \
		-v $(REPO_ROOT)/artifacts/karam_specialists:/workspace/artifacts/karam_specialists:ro \
		-v $(REPO_ROOT)/.cache/warp:/root/.cache/warp \
		-w /workspace $(IMAGE) \
		python -u scripts/view.py --family $(FAMILY) --port 8080 $(VIEW_ARGS)

## Record one family or all four matched PPO comparison pairs.
ppo-record: | $(LOGS)
	mkdir -p $(REPO_ROOT)/.cache/warp
	$(PPO_RUN) python -u scripts/record_ppo_comparison.py $(FAMILY) \
		--seed $(SEED) --seconds $(SECONDS) $(ARGS)

## View the deterministic oracle router. HOST_PORT defaults to 18080.
ppo-oracle-view:
	cd $(REPO_ROOT) && scripts/view_ppo_oracle_router.sh --seed $(SEED) --port $(HOST_PORT)

## Record the oracle router with the same dispatcher used by Viser.
ppo-oracle-record: | $(LOGS)
	mkdir -p $(REPO_ROOT)/.cache/warp
	$(PPO_RUN) python -u scripts/record_ppo_oracle_router.py \
		--seed $(SEED) --seconds $(SECONDS) $(ARGS)

## Corrected five-step DPPO infrastructure smoke; exactly two iterations.
dppo-smoke: | $(LOGS)
	$(TRUDI_RUN) python -u scripts/smoke_dppo_mjlab.py Unitree-G1-Stairs \
		--device cuda:0 --num-envs 64 --iterations 2

## Remove the built image.
clean:
	-podman rmi $(IMAGE)
