#!/bin/bash
# W-0g gate C1: action-matching student preflight smoke, per-joint action bounds.
#
# ONE GATE, ONE FILE, and the mode is positional so it cannot be overridden by an
# --export. `sbatch` on this file starts a 24-iteration smoke and there is no variable
# that turns it into the overnight budget. That is deliberate: the same command must not
# be reusable at a larger spend than the one Chris approved.
#
# THE ARM. The same box as the Base arm of this gate, rom_capped at cap 2.0 (D1,
# 2026-08-27). The student is where the bound bites hardest, because the box is a hard
# ceiling on what it can match: a teacher mean outside the box is clamped to the boundary,
# so a box that is too narrow makes some teacher behaviour unreachable by construction
# rather than unlearned.
#
# WHY THE BOX COMES FROM HERE AND NOT FROM A CONFIG. configs/trudi/action_matching_student.yaml
# is canonical and task-agnostic, and the loader merges exactly one overlay over
# shared.yaml, so a W-0g student config would have to be a full copy. The existing smoke
# launcher already refused that trade for the cadence, for the same reason: a second YAML
# drifts from the first. EXPECT_LOG_DET makes the CLI route safe. A rule is re-derived at
# launch from the live MJCF ranges, home keyframe and G1_ACTION_SCALE, and G1_ACTION_SCALE
# moves with SCALDP_ACTION_TORQUE_FRACTION, so the run refuses to start unless
# sum_j log c_j is 14.170279892262917. w0g-smoke mode refuses outright if either variable
# is unset.
#
# TRAINING IS MIXED, THE STAIRS READ IS A SLICE. The student trains on Unitree-G1-Rough,
# which is not a fifth terrain: it is the unfiltered parent recipe whose curriculum
# columns span all four specialist domains, and Stairs, Slopes, RandomRough and Waves are
# subset filters over it. D3 (2026-08-27) kept that training contract and added a fixed
# stairs evaluation slice, because the comparison curve for this work package is stairs
# alone and a four-terrain average cannot be read against it. The slice is 100 episodes,
# seeded ODE, command seed 0, terrain seed 0, curriculum off, one episode per environment,
# task-only, teacher_queries 0, on the registered Unitree-G1-Stairs task. It runs BESIDE
# the mixed evaluation, not instead of it (Chris, 2026-08-27), so this smoke produces both
# numbers. This is a stairs read OF A MIXED STUDENT. It must never be tabulated as a
# stairs-only student.
#
# 24 ITERATIONS. 4096 x 128 x 24 = 12,582,912 transitions, matched on TRANSITIONS to the
# Base arm of this gate. Checkpoint, evaluation and slice all land once, at the end.
#
# WHAT THIS SMOKE HAS TO SHOW, pre-registered before submission:
#   - the resolved box and joint order match D1, and the student's support joint-order
#     guard passes before the first reset
#   - sum log c appears in the run metadata and equals the derivation
#   - the stairs slice writes its report with a resolved terrain identity
#   - the monitor is enabled and writes its required report
#   - a playable, correctly identified clip exists beside the metrics
#   - the student's training joint_pos_limits is reported DIAGNOSTICALLY only. It is not
#     compared against the Base arm: the two train different contracts and the gate does
#     not define that comparison.
# A passing smoke authorizes NOTHING. The student does not join a campaign by default.
#
# Submit from the repository root, after a sanctioned sync and with the queue clear:
#   sbatch --job-name=w0g-student-smoke containers/kit-trudi-w0g-student-smoke.sbatch

#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=w0g-student-smoke
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail
REPO="${REPO:-$HOME/scaldp}"

# D1: rom_capped at cap 2.0, and the box it must resolve to. Both are required by
# w0g-smoke mode; neither has a default anywhere in the chain.
export ACTION_BOUNDS="rom_capped:2.0"
export EXPECT_LOG_DET="14.170279892262917"

exec bash "$REPO/containers/kit-trudi-action-matching-run.sh" w0g-smoke
