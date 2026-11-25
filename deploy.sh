#!/usr/bin/env bash
# Step 3: check the site, the image and the teacher artifacts, then submit.
#
#   ./deploy.sh --envs 4096|2048          the 42 four-terrain final runs
#   ./deploy.sh --smoke --envs 4096|2048  one tiny cell per student family (<=30 min)
#   ./deploy.sh h1a --envs 4096|2048 --trudi-kd-lambda X --trudi-am-lambda Y \
#               --gaussian-kd-lambda Z --gaussian-am-lambda W [--dry-run]
#                                        the later 72 H1a runs; all four weights
#                                        required (D7.3 selects one per arm)
#
# --envs is required and admits exactly the two ratified launch options
# (docs/reference/go2-depth-env-count.md): 4096 needs >= 90 GiB, 2048 needs
# >= 60 GiB. --dry-run checks what it can on this host, prints every
# submission and its run names, and submits nothing.
set -euo pipefail

usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

campaign_kind=final dry_run=0 envs=""
trudi_kd_lambda="" trudi_am_lambda="" gaussian_kd_lambda="" gaussian_am_lambda=""
if [[ "${1:-}" == h1a ]]; then campaign_kind=h1a; shift; fi
while (( $# )); do
  case "$1" in
    --dry-run) dry_run=1 ;;
    --smoke) [[ "$campaign_kind" == final ]] || usage; campaign_kind=smoke ;;
    --envs) [[ $# -ge 2 ]] || usage; envs="$2"; shift ;;
    --trudi-kd-lambda) [[ "$campaign_kind" == h1a && $# -ge 2 ]] || usage; trudi_kd_lambda="$2"; shift ;;
    --trudi-am-lambda) [[ "$campaign_kind" == h1a && $# -ge 2 ]] || usage; trudi_am_lambda="$2"; shift ;;
    --gaussian-kd-lambda) [[ "$campaign_kind" == h1a && $# -ge 2 ]] || usage; gaussian_kd_lambda="$2"; shift ;;
    --gaussian-am-lambda) [[ "$campaign_kind" == h1a && $# -ge 2 ]] || usage; gaussian_am_lambda="$2"; shift ;;
    -h|--help) usage ;;
    *) echo "deploy.sh: unknown argument $1" >&2; usage ;;
  esac
  shift
done

case "$envs" in
  4096|2048) ;;
  *) echo "deploy.sh: --envs 4096|2048 is required (the two ratified launch options; got '${envs:-none}')" >&2; exit 2 ;;
esac

if [[ "$campaign_kind" == h1a ]]; then
  number='^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$'
  [[ "$trudi_kd_lambda" =~ $number && "$trudi_am_lambda" =~ $number \
     && "$gaussian_kd_lambda" =~ $number && "$gaussian_am_lambda" =~ $number ]] || {
    echo "deploy.sh: h1a needs all four selected weights (D7.3, one per arm):" >&2
    echo "  --trudi-kd-lambda <x> --trudi-am-lambda <y> --gaussian-kd-lambda <z> --gaussian-am-lambda <w> (no defaults)" >&2; exit 2; }
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO SITE=external
cd "$REPO"
source containers/site-profile.sh
case "$campaign_kind" in
  final) slug=2026-10-17-go2-depth-final-mixed ;;
  smoke) slug=2026-10-17-go2-depth-final-smoke ;;
  h1a) slug=2026-10-18-go2-depth-h1a ;;
esac
campaign_file="containers/kit/campaigns/$slug.env"
errors=()
fail() { errors+=("$1"); }

# --- site ------------------------------------------------------------------------
scaldp_external_site_file
for var in SITE_PARTITION SITE_TIME_LIMIT SITE_GPU_MEM_GIB SITE_GPU_CLASS SITE_SCRATCH; do
  [[ -n "${!var:-}" ]] || fail "site.env: $var is empty"
done
time_re='^([0-9]+-)?[0-9]{1,3}:[0-9]{2}:[0-9]{2}$'
[[ -z "${SITE_TIME_LIMIT:-}" || "$SITE_TIME_LIMIT" =~ $time_re ]] || fail "site.env: SITE_TIME_LIMIT must be [D-]HH:MM:SS"
case "${WANDB_MODE:-}" in
  online|offline) ;;
  *) fail "site.env: WANDB_MODE must be online or offline (evidence runs never use disabled)" ;;
esac
# The GPU class selects the measured leg plan; the memory guard selects the
# option (nvidia-smi total MiB / 1024: 81,920 MiB is 80 GiB).
gpu_class="${SITE_GPU_CLASS,,}"
case "$gpu_class" in
  h100|a100) ;;
  *) fail "site.env: SITE_GPU_CLASS must be h100 or a100 (got '${SITE_GPU_CLASS:-unset}')" ;;
esac
mem_re='^[0-9]+([.][0-9]+)?$'
[[ -z "${SITE_GPU_MEM_GIB:-}" || "$SITE_GPU_MEM_GIB" =~ $mem_re ]] || fail "site.env: SITE_GPU_MEM_GIB must be a number (nvidia-smi total MiB / 1024)"
source containers/external/leg-plan.env
min_mem_var="MIN_GPU_MEM_GIB_${envs}"
min_mem="${!min_mem_var:-}"
if [[ -n "$min_mem" && -n "${SITE_GPU_MEM_GIB:-}" ]]; then
  python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" "$SITE_GPU_MEM_GIB" "$min_mem" \
    || fail "site.env: SITE_GPU_MEM_GIB=${SITE_GPU_MEM_GIB} GiB is below the measured ${min_mem} GiB for ${envs} environments"
fi

# --- teacher artifacts (sha256sum -c against the manifest) -----------------------
teacher_sums="$(python3 - configs/go2_teachers/artifacts.json configs/go2_teachers/fwdscan/artifacts.json <<'PY'
import json, sys
for manifest_path in sys.argv[1:]:
    manifest = json.load(open(manifest_path))
    root = manifest["artifact_root"]
    for spec in manifest["specialists"].values():
        print(f'{spec["checkpoint"]["sha256"]}  {root}/{spec["checkpoint"]["path"]}')
PY
)"
if ! sha256sum -c --quiet <<< "$teacher_sums"; then
  fail "teacher artifacts: sha256sum -c failed against standard/forward manifests"
else
  echo "deploy.sh: teacher artifacts OK ($(wc -l <<< "$teacher_sums") checkpoints)"
fi

# --- leg plan ----------------------------------------------------------------------
to_seconds() {
  python3 - "$1" <<'PY'
import re, sys
d, h, m, s = (int(x or 0) for x in re.fullmatch(r"(?:(\d+)-)?(\d+):(\d+):(\d+)", sys.argv[1]).groups())
print(((d * 24 + h) * 60 + m) * 60 + s)
PY
}
legs=1 leg_time="${SITE_TIME_LIMIT:-<SITE_TIME_LIMIT>}" grid_min=0
limit_s="$(to_seconds "${SITE_TIME_LIMIT:-48:00:00}" 2>/dev/null || echo 0)"
# Per option and GPU class: the slowest recipe (TruDi-KD) without eval, and
# the grid bound. 4096/a100 has no row: an 80 GiB A100 cannot run 4096.
train_var="TRAIN_HOURS_150M_${envs}_${gpu_class^^}"
grid_var="GRID_HOURS_FINAL_${gpu_class^^}"
TRAIN_HOURS_150M="${!train_var:-}"
GRID_HOURS_FINAL="${!grid_var:-}"
if [[ "$campaign_kind" == smoke ]]; then
  legs=1 leg_time=00:30:00 grid_min=0
  (( limit_s >= 1800 )) || fail "site.env: SITE_TIME_LIMIT below the 30-minute smoke"
else
  for var in "$train_var" "$grid_var"; do
    [[ -n "${!var:-}" ]] || fail "containers/external/leg-plan.env: $var unmeasured for --envs ${envs} on ${gpu_class}"
  done
  if [[ -n "$TRAIN_HOURS_150M" && -n "$GRID_HOURS_FINAL" && "$limit_s" -gt 0 ]]; then
    read -r legs leg_time grid_min < <(python3 - "$TRAIN_HOURS_150M" "$GRID_HOURS_FINAL" "$limit_s" <<'PY'
import math, sys
train, grid, limit = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
margin = 1.25                      # queue noise, startup, slower nodes
need = (train + grid) * margin * 3600
usable = limit - 600               # startup and the TERM-to-checkpoint window
grid_min = math.ceil(grid * margin * 3600)
if usable < grid_min:
    print(0, "00:00:00", grid_min); sys.exit()
legs = math.ceil(need / usable)
if legs > 1:
    legs += 1                      # spare: a deferred grid lands in the next leg
# Every resume leg must be long enough to start and finish a deferred grid.
leg = min(limit, max(grid_min + 600, math.ceil(need / max(legs - (legs > 1), 1)) + 600))
print(legs, f"{leg // 3600}:{leg % 3600 // 60:02d}:{leg % 60:02d}", grid_min)
PY
)
    (( legs > 0 )) || fail "site.env: SITE_TIME_LIMIT is shorter than one grid scoring (${grid_min}s)"
  fi
fi

# --- image, receipts, W&B (cluster only) ------------------------------------------
if (( ! dry_run )) && (( ${#errors[@]} == 0 )); then
  scaldp_site_resources
  scaldp_site_init
  runtime="$(command -v apptainer || command -v singularity || true)"
  [[ -n "$runtime" ]] || fail "neither apptainer nor singularity on PATH (SITE_RUNTIME_SETUP)"
  [[ -f "$SIF" ]] || fail "image $SIF missing: run ./build.sh"
  [[ -f "$LOGS/receipts/sif-build.json" ]] || fail "$LOGS/receipts/sif-build.json missing: run ./build.sh"
  if [[ "$WANDB_MODE" == online ]]; then
    if [[ -z "${WANDB_API_KEY:-}" ]]; then
      fail "WANDB_MODE=online but WANDB_API_KEY is not exported in this shell"
    elif [[ "$(kit_wandb_effective_mode 2>/dev/null)" != online ]]; then
      fail "W&B rejected WANDB_API_KEY or api.wandb.ai is unreachable from this host"
    fi
  fi
  if (( ${#errors[@]} == 0 )); then
    # Validate scientific support and its evidence before any receipt or submission.
    "$runtime" exec --bind "$REPO:/workspace" --pwd /workspace \
      --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
      "$SIF" python scripts/check_go2_action_boxes.py --root /workspace \
      || fail "the Go2 action-box drift/lineage check failed"
  fi
  if (( ${#errors[@]} == 0 )); then
    # Refresh the byte inventory and host check for exactly what the jobs will run.
    python3 containers/external/receipt.py runtime --repo "$REPO" --sif "$SIF" --out "$LOGS/receipts" >/dev/null
    "$runtime" exec --bind "$REPO:/workspace" --bind "$LOGS:/workspace/logs" --pwd /workspace \
      --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
      "$SIF" python containers/external/receipt.py verify \
      --evidence /workspace/logs/receipts/runtime-evidence.json >/dev/null \
      || fail "the scorer's verifier refused the runtime receipt (see output above)"
  fi
fi

if (( ${#errors[@]} )); then
  if (( dry_run )); then
    printf 'deploy.sh: WARNING (dry run continues): %s\n' "${errors[@]}" >&2
  else
    printf 'deploy.sh: %s\n' "${errors[@]}" >&2
    echo "deploy.sh: nothing submitted." >&2
    exit 2
  fi
fi

export PARTITION="${SITE_PARTITION:-<SITE_PARTITION>}" TIME="$leg_time" GRID_MIN_SECONDS="$grid_min"
export NUM_ENVS="$envs"
if [[ "$campaign_kind" == h1a ]]; then
  export H1A_TRUDI_KD_LAMBDA="$trudi_kd_lambda" H1A_TRUDI_AM_LAMBDA="$trudi_am_lambda"
  export H1A_GAUSSIAN_KD_LAMBDA="$gaussian_kd_lambda" H1A_GAUSSIAN_AM_LAMBDA="$gaussian_am_lambda"
fi
echo "deploy.sh: campaign $slug, --envs $envs, $legs leg(s) of $TIME on $PARTITION, grid needs ${grid_min}s, W&B ${WANDB_MODE:-?}"

# --- run names (the same function the jobs call) ----------------------------------
print_cells() {
  (
    source containers/kit-naming.sh
    set -a; source "$campaign_file"; set +a
    indices="$(python3 - "$ARRAY" <<'PY'
import re, sys
spec = sys.argv[1].split("%", 1)[0]
indices = set()
for part in spec.split(","):
    match = re.fullmatch(r"(\d+)(?:-(\d+)(?::([1-9]\d*))?)?", part)
    if not match:
        sys.exit(f"deploy.sh: invalid ARRAY component {part!r}")
    first, last, step = match.groups()
    first, last, step = int(first), int(last or first), int(step or 1)
    if last < first:
        sys.exit(f"deploy.sh: reversed ARRAY range {part!r}")
    indices.update(range(first, last + 1, step))
print(" ".join(map(str, sorted(indices))))
PY
)" || exit 2
    for cell in $indices; do
      config="CELL_${cell}_CONFIG" seed="CELL_${cell}_SEED" algo="CELL_${cell}_RUN_ALGO" entry="CELL_${cell}_ENTRY_POINT" task="CELL_${cell}_TASK"
      cell_task="${!task:-$TASK}"
      purpose="$RUN_PURPOSE"; [[ "$purpose" != none ]] || purpose=""
      name="$(RUN_ALGO="${!algo}" SEED="${!seed}" RUN_PURPOSE="$purpose" SLURM_ARRAY_JOB_ID='<jobid>' SLURM_ARRAY_TASK_ID="$cell" kit_run_name "$cell_task")"
      printf '  cell %2d  %-46s seed %s  %-31s %s\n' "$cell" "${!config#configs/trudi/}" "${!seed}" "${!entry}" "$name"
    done
  )
}

if (( dry_run )); then
  for (( leg = 1; leg <= legs; leg++ )); do
    dep=""; (( leg == 1 )) || dep="SBATCH_DEPENDENCY=afterany:<leg $((leg - 1)) job> "
    printf 'leg %d: %s' "$leg" "$dep"
    SITE=external bash containers/kit/submit.sh "$slug" train --dry-run | tail -n 1
  done
  echo "run names (leg 1 allocates them; later legs resume the same names):"
  print_cells
  exit 0
fi

mkdir -p "$LOGS/$slug"
record="$LOGS/$slug/deploy-$(date -u +%Y%m%dT%H%M%SZ).log"
prev=""
for (( leg = 1; leg <= legs; leg++ )); do
  if [[ -n "$prev" ]]; then export SBATCH_DEPENDENCY="afterany:$prev"; else unset SBATCH_DEPENDENCY; fi
  out="$(bash containers/kit/submit.sh "$slug" train)"
  echo "$out"
  prev="$(grep -oE '[0-9]+' <<< "$out" | tail -n 1)"
  [[ -n "$prev" ]] || { echo "deploy.sh: could not read the job id from: $out" >&2; exit 1; }
  printf 'leg %d job %s time %s partition %s dependency %s\n' "$leg" "$prev" "$TIME" "$PARTITION" "${SBATCH_DEPENDENCY:-none}" >> "$record"
done
print_cells >> "$record"
echo "deploy.sh: submitted $legs leg(s); record in $record"
transfer_hint="./transfer.sh"
[[ "$campaign_kind" != smoke ]] || transfer_hint="./transfer.sh --smoke"
[[ "$campaign_kind" != h1a ]] || transfer_hint="./transfer.sh --h1a"
echo "deploy.sh: watch with: squeue --me; when every leg has finished, run $transfer_hint"
