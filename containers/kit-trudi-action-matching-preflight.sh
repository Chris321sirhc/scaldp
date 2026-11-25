#!/bin/bash
# Action-matching KIT preflight.
#
# The teacher verification deliberately delegates to the retained candidate's exact
# manifest/SHA256 checker. Keeping one implementation prevents the two student lanes from
# silently training against different frozen PPO inputs. The checks below add the
# action-matching-only static contract; the live action manager is resolved again inside
# the training process before the first transition.

set -euo pipefail

REPO="${1:-${REPO:-$HOME/scaldp}}"
CONFIG="$REPO/configs/trudi/action_matching_student.yaml"

bash "$REPO/containers/kit-trudi-student-preflight.sh" "$REPO"

if [ ! -r "$CONFIG" ]; then
  echo "KIT ACTION-MATCHING PREFLIGHT FAILED: missing config: $CONFIG" >&2
  exit 2
fi

required_lines=(
  "task_id: Unitree-G1-Rough"
  "algorithm_profile: canonical_reverse_base"
  "distance: huber"
  "delta: 0.25"
  "lambda: 1.0"
  "lambda_schedule: constant"
  "dt: 0.02"
  "representation: post_tanh_pre_action_scale"
  "projection: clamp_raw_teacher_mean"
)
for required in "${required_lines[@]}"; do
  if ! grep -Eq "^[[:space:]]*${required}[[:space:]]*$" "$CONFIG"; then
    echo "KIT ACTION-MATCHING PREFLIGHT FAILED: config missing exact contract line: $required" >&2
    exit 2
  fi
done

echo "[action-matching-preflight] PASS — teacher SHA256 and canonical projected-PPO reward-shaping config verified."
echo "[action-matching-preflight] The live 29-D scale/offset/joint-order contract and dt=0.02 check run inside the trainer before collection."
