#!/usr/bin/env python
"""Evaluate a frozen PPO teacher under the C-TruDi evaluation protocol.

Register step 4. A specialist's episode length and termination fraction mean
little on their own: "55% of episodes end in a fall" needs a same-protocol
teacher to be measured against.

The protocol is deliberately not reimplemented here. ``CTrudiMjlabRunner.evaluate``
is reused verbatim with the diffusion actor swapped for the frozen teacher, so
the terrain seed, command seed, difficulty spread (curriculum off), episode
count and termination accounting are identical to the specialist numbers by
construction rather than by inspection.

W4 item E5: with ``--arm`` this is also the GENERIC evaluator entry point. The
arm's policy is loaded through the E2 registry (``trudi.evaluation.policy_adapters.load_policy``)
against the contract named by ``--contract``, so every registered arm --
including the fail-closed stubs, whose NotImplementedError propagates loudly --
shares this one protocol implementation. Without ``--arm`` every flag and
behaviour is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scaldp.runs import naming as kit_naming  # noqa: E402
from scaldp.config import load_config, sha256  # noqa: E402
try:  # noqa: E402 - keeps the publication test's lightweight config stub compatible
    from scaldp.config import (
        DEFAULT_QUALITATIVE_LEVEL_ROWS,
        PUBLIC_QUALITATIVE_PROFILES,
        QUALITATIVE_MEDIA_KEYS,
    )
except ImportError:
    DEFAULT_QUALITATIVE_LEVEL_ROWS = {"low": 0, "middle": 5, "high": 9}
    PUBLIC_QUALITATIVE_PROFILES = ("clean-qualitative", "stress-qualitative")
    import scaldp.config as _config

    QUALITATIVE_MEDIA_KEYS = getattr(_config, "QUALITATIVE_MEDIA_KEYS", {})
from scaldp.supervision.manifests import (  # noqa: E402
    canonical_family,
    load_teacher_records_for_robot,
)
from scaldp.training_eval.latency import latency_report, measure_policy_latency  # noqa: E402
from scaldp.envs.mjlab import build_mjlab_env  # noqa: E402
from scaldp.runs.runner import CTrudiMjlabRunner  # noqa: E402
from scaldp.envs.stratified import STRATIFIED_EVALUATION_PROFILE  # noqa: E402
from scaldp.tasks import get_task_spec  # noqa: E402
from scaldp.supervision.ppo import load_ppo_teacher  # noqa: E402
from scaldp.training_eval.publish import publish_evaluation_report, record_media_status  # noqa: E402
from scaldp.runs.telemetry import RunLogger, run_provenance, write_provenance  # noqa: E402
from scaldp.media.video import record_deployment_clip  # noqa: E402

CONFIGS = {
    "stairs": "configs/trudi/stairs.yaml",
    "slopes": "configs/trudi/slopes.yaml",
    "rough": "configs/trudi/rough.yaml",
    # The W4 draft keys this family `random_rough` in terrains/policies; same env
    # config and the same directory layout, so the generic path can pass the
    # contract's own family value straight through as the terrain argument.
    "random_rough": "configs/trudi/rough.yaml",
    "waves": "configs/trudi/waves.yaml",
    # Ant-Flat: the (48, 48, 8) @ 60 Hz flat task. No terrain generator, so the
    # evaluation flags are --no-fix-evaluation-terrain --no-twist-metrics, and
    # the env/runner contract comes from the overlay's own contract block below.
    "ant_flat": "configs/trudi/ant_flat.yaml",
    # Go2 Stairs (H-E27 Phase D): the two recipes, one overlay each. Recipe A
    # resolves its teacher from the Go2 manifest (H-E29); recipe C still needs
    # an explicit --checkpoint (S-T-GO2-RECIPE-C-EVAL owns its protocol).
    "go2_stairs_upstream": "configs/trudi/go2/stairs_upstream.yaml",
    "go2_stairs_g1cmd": "configs/trudi/go2/stairs_g1cmd.yaml",
    # Go2 recipe A on the other three families (H-E42 tasks). H-E45 evaluates
    # their experts with --checkpoint; no manifest row exists until Chris
    # ratifies one per family.
    "go2_slopes_g1cmd": "configs/trudi/go2/slopes_g1cmd.yaml",
    "go2_rough_g1cmd": "configs/trudi/go2/rough_g1cmd.yaml",
    "go2_waves_g1cmd": "configs/trudi/go2/waves_g1cmd.yaml",
}
# Terrains with no teacher manifest row to inherit from: they must pass
# --checkpoint (or --arm) because nothing resolves a teacher for them. Go2
# recipe A left this set when its manifest landed; Go2 recipe C stays in it
# until its evaluation protocol exists.
NO_INHERITED_TEACHER_TERRAINS = ("ant_flat", "go2_stairs_upstream")

for _family in ("stairs", "slopes", "rough", "waves"):
    CONFIGS[f"go2_{_family}_g1cmd_fwdscan"] = (
        f"configs/trudi/go2/{_family}_g1cmd_fwdscan.yaml"
    )


def _load_reference_checkpoint(path, device, task_id, expected_contract):
    """Keep historical loaders; new forward-scan experts use their native eps."""
    if (task_id or "").endswith("-FwdScan"):
        spec = get_task_spec(task_id)
        if spec.analysis_profile != "go2_fwdscan_velocity" or expected_contract != (388, 12):
            raise ValueError("forward-scan reference requires its registered 388-to-12 contract")
        from scaldp.inference.adapters.ppo import load_ppo_actor

        return load_ppo_actor(
            path, device, expected_contract=expected_contract, normalizer_epsilon=0.01,
        )
    if expected_contract is None:
        return load_ppo_teacher(path, device=device)
    return load_ppo_teacher(path, device=device, expected_contract=expected_contract)


def _source_training_iteration(metadata, explicit):
    """Resolve exact saved learner clocks; never infer from checkpoint names."""
    saved = metadata.get("iter", metadata.get("iteration"))
    for name, value in (("checkpoint iteration", saved), ("--training-iteration", explicit)):
        if value is not None and (type(value) is not int or value < 0):
            raise SystemExit(f"{name} must be a nonnegative integer")
    if saved is not None and explicit is not None and saved != explicit:
        raise SystemExit("--training-iteration disagrees with checkpoint iteration")
    return saved if saved is not None else explicit


def _run_dir_seed(run_dir: Path) -> int | None:
    """The training seed of an RSL-RL run, from the one file that records it.

    `params/agent.yaml` is the only authoritative source. The run directory name is
    not: the 12 baseline runs predate `--agent.run_name` and are bare timestamps.
    `params/env.yaml` is not either -- it is a plain asdict() of the env dataclass and
    carries neither the seed nor the task id.

    Returns None rather than raising, because a missing params/ directory is a reason
    to pass --training-seed explicitly, not a reason to abort an evaluation.
    """
    agent_params = run_dir / "params" / "agent.yaml"
    if not agent_params.is_file():
        return None
    try:
        import yaml

        # unsafe_load: mjlab dumps python tuples and function references into these
        # files, which safe_load refuses. The file is our own training output.
        loaded = yaml.unsafe_load(agent_params.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - provenance is best-effort, never fatal
        return None
    seed = loaded.get("seed") if isinstance(loaded, dict) else None
    return int(seed) if isinstance(seed, int) else None


class _DeterministicActor:
    """Present the frozen teacher through the interface ``evaluate`` calls.

    Two variants are supported because neither alone is honest. Unclipped is what
    the artifact actually does: ``clip_actions`` is ``None`` for these tasks, so
    RSL-RL never bounded it either, and on the fixed-difficulty protocol it can
    diverge into a feedback runaway whose return measures numerical explosion
    rather than locomotion. Clipped to [-1, 1] matches the diffusion actor, whose
    output is bounded by construction, and is the like-for-like comparison.
    """

    def __init__(self, teacher, clip: float | None = None) -> None:
        self._teacher = teacher
        self._clip = clip
        self.reset_stats()

    def reset_stats(self) -> None:
        """Zero the action-health counters.

        These describe the episode rollout. The latency benchmark drives the policy
        200 times on one frozen observation before the rollout starts, and folding
        those into `policy_steps` or `max_abs_action` would misreport what the actor
        did during the evaluation it is being judged on.
        """
        self.max_abs_action = 0.0
        self.steps = 0
        self.steps_over_one = 0
        self.steps_over_ten = 0
        self.nonfinite_steps = 0

    def sample(self, observation, sampler=None, generator=None):
        del sampler, generator  # diffusion-only; a PPO actor is deterministic
        action = self._teacher(observation)
        magnitude = float(action.abs().max())
        self.steps += 1
        self.max_abs_action = max(self.max_abs_action, magnitude)
        self.steps_over_one += int(magnitude > 1.0)
        self.steps_over_ten += int(magnitude > 10.0)
        if not torch.isfinite(action).all():
            self.nonfinite_steps += 1
            action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        if self._clip is not None:
            action = action.clamp(-self._clip, self._clip)
        return action

    def stats(self) -> dict[str, float | int | None]:
        return {
            "clip": self._clip,
            "max_abs_action": self.max_abs_action,
            "policy_steps": self.steps,
            "fraction_steps_over_1": (self.steps_over_one / self.steps) if self.steps else 0.0,
            "fraction_steps_over_10": (self.steps_over_ten / self.steps) if self.steps else 0.0,
            "nonfinite_steps": self.nonfinite_steps,
            # A run that ever passes 10 is a feedback runaway; its return is not a
            # locomotion measurement and must not be quoted as one.
            "diverged": self.steps_over_ten > 0,
        }


class _TeacherTrainer:
    """Stand-in for CTrudiTrainer covering only what ``evaluate`` touches."""

    def __init__(self, teacher, clip: float | None = None) -> None:
        self.actor = _DeterministicActor(teacher, clip)
        self.global_transitions = 0

    @staticmethod
    def actor_normalizer(raw):
        # FrozenPpoTeacher normalizes internally, so this stage must stay
        # identity — normalizing twice would shift the teacher off-distribution
        # and quietly understate it. A LoadedPolicy (the --arm generic path) is
        # the same: its act() already applies whatever normalization the arm
        # declared, including the C-TruDi actor normalizer.
        return raw


def _require_explicit_task(args: argparse.Namespace) -> None:
    """The G1 refusal: a checkpoint-bearing invocation must name its --task.

    The failure this prevents is silent: without --task the config loaded from
    disk carries the CLEAN task id, so a -Noisy-trained policy would be measured
    in a different environment than the specialists it is compared against, and
    nothing would error. Auto-derivation is not available -- params/env.yaml is a
    plain asdict() of the env dataclass and contains no task id, and the 12
    baseline runs predate --agent.run_name so their directories are bare
    timestamps. Refusing is the only honest option left.
    """
    if args.task:
        return
    if args.arm:
        raise SystemExit(
            f"--task is required with --arm {args.arm}: the arm's checkpoint does not "
            "record the environment it was trained in, so the eval task would "
            f"silently default to the clean {args.terrain} terrain. Pass the "
            "condition's task id from the contract explicitly."
        )
    if args.checkpoint:
        raise SystemExit(
            "--task is required with --checkpoint: an RSL-RL checkpoint does not record "
            "its training task and neither does its run directory, so the eval task would "
            f"silently default to the clean {args.terrain} terrain. Pass e.g. "
            "--task Unitree-G1-Stairs-Noisy."
        )


def _load_arm_policy(args: argparse.Namespace):
    """Resolve --arm through the E2 registry: contract spec, gated checkpoint.

    Returns the LoadedPolicy. A registered stub (trudi_student, moe_teacher,
    dppo, lerobot_bc) raises NotImplementedError here -- deliberately NOT
    caught, so an unmeasurable arm fails loudly with its blocking item named
    rather than producing a silent non-cell.
    """
    import yaml

    from scaldp.training_eval.policy_adapters import load_policy

    if not args.contract:
        raise SystemExit(
            f"--contract is required with --arm: the arm's loader spec lives in the "
            "contract's policies: block and nowhere else"
        )
    contract = yaml.safe_load(args.contract.read_text(encoding="utf-8"))
    policies = contract.get("policies") or {}
    if args.arm not in policies:
        raise SystemExit(
            f"--arm {args.arm!r} is not a policy in {args.contract}; "
            f"declared: {sorted(policies)}"
        )
    if not args.checkpoint:
        raise SystemExit(
            "--checkpoint is required with --arm: the sweep resolves runs: to a "
            "concrete path; this evaluator does not guess one"
        )
    spec = dict(policies[args.arm])
    spec["checkpoint"] = args.checkpoint
    # The E2 gate checks actor_obs_dim / action_dim / control_hz against
    # contract.protocol.contract and verifies the checkpoint's SHA-256 when the
    # spec declares one.
    return load_policy(args.arm, spec, device=args.device, contract=contract)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PPO teacher under the C-TruDi protocol")
    parser.add_argument("terrain", choices=sorted(CONFIGS))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output")
    parser.add_argument("--skip-hash", action="store_true", help="skip the manifest SHA-256 check")
    parser.add_argument(
        "--checkpoint",
        help=(
            "evaluate this PPO checkpoint instead of the manifest's inherited teacher. "
            "Takes an RSL-RL model_*.pt from our own baseline runs; load_ppo_teacher "
            "already reads that layout (model_state_dict + actor. prefix). The manifest "
            "hash check does not apply, so provenance is recorded as the file's own digest."
        ),
    )
    parser.add_argument(
        "--task",
        help=(
            "evaluate in this mjlab task instead of the manifest's. REQUIRED whenever "
            "--checkpoint is given: an RSL-RL checkpoint does not record the task it was "
            "trained on, and neither does its run directory, so there is nothing to infer "
            "it from and a silent default to the clean terrain would compare our baseline "
            "on clean against C-TruDi on noisy while reporting the two as matched."
        ),
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="add the stratified_v2 condition: one evaluation per curriculum terrain "
        "row, reporting the path walked, the net displacement, their ratio and the "
        "commanded-path efficiencies. The reason this exists on the PPO half: the "
        "diffusion baseline was re-scored with it on 2026-09-09 and no reference "
        "walker had ever been measured the same way, so 'the baseline circles' had "
        "no same-protocol control.",
    )
    parser.add_argument(
        "--stratified-rows",
        nargs="+",
        type=int,
        metavar="ROW",
        help="curriculum rows to measure (default: 0 3 6 9). Row n spans difficulty "
        "band [n/10, (n+1)/10), the same map `_set_play_levels` uses.",
    )
    parser.add_argument(
        "--stratified-only",
        action="store_true",
        help="drop play_headline, training_bridge and sde_headline and measure the "
        "stratified rows alone. One row per process is how the diffusion half got "
        "past the 12 GB card; this keeps that invocation from paying for three "
        "unrelated rollouts each time.",
    )
    parser.add_argument(
        "--latency-only",
        action="store_true",
        help=(
            "benchmark 200 one-environment policy calls and skip the episode protocol, "
            "mirroring eval_trudi_mjlab.py so deployability has both halves of its data"
        ),
    )
    parser.add_argument(
        "--training-seed",
        type=int,
        help=(
            "the seed this checkpoint was trained with, recorded in the report so the "
            "summarizer can group the three baseline seeds. Read from the run directory's "
            "params/agent.yaml when omitted -- that file records it authoritatively, "
            "unlike the bare-timestamp run name."
        ),
    )
    parser.add_argument(
        "--clip",
        type=float,
        help="bound actions to [-CLIP, CLIP]; use 1.0 to match the diffusion actor's range",
    )
    parser.add_argument(
        "--std-floor",
        type=float,
        help="clamp the teacher's observation std to at least this (1e-2 is typical)",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help=(
            "log the evaluation metrics and one deployment clip to wandb, mirroring "
            "eval_trudi_mjlab.py so the PPO and C-TruDi halves are comparable in the UI"
        ),
    )
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "mjlab"))
    parser.add_argument("--wandb-name", help="run name; defaults to terrain + variant")
    parser.add_argument("--video-seconds", type=float, default=10.0)
    parser.add_argument("--qualitative-profile", choices=PUBLIC_QUALITATIVE_PROFILES)
    parser.add_argument(
        "--qualitative-levels",
        nargs="+",
        choices=tuple(DEFAULT_QUALITATIVE_LEVEL_ROWS),
        default=("low", "middle", "high"),
    )
    parser.add_argument("--terrain-row", type=int)
    parser.add_argument("--terrain-column", type=int, default=0)
    parser.add_argument("--qualitative-command", nargs=3, type=float, metavar=("VX", "VY", "WZ"), default=(0.5, 0.0, 0.0))
    parser.add_argument(
        "--step", type=int, default=None,
        help="checkpoint transition axis; defaults to --transitions (or arm metadata); both must agree",
    )
    parser.add_argument(
        "--training-iteration", type=int,
        help="exact source training iteration; must agree with saved metadata; required for W&B if metadata is absent",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help=(
            "control condition: evaluate on the training curriculum instead of the fixed "
            "difficulty spread. NOT the corrected protocol and not comparable to specialist "
            "numbers — it exists to tell a genuinely hard terrain apart from a broken "
            "observation contract, since a teacher healthy here but failing under fixed "
            "difficulty is out of distribution rather than mis-wired."
        ),
    )
    parser.add_argument(
        "--no-fix-evaluation-terrain",
        action="store_true",
        help=(
            "build the evaluation env without pinning the terrain difficulty. Required "
            "for a task with no procedural terrain generator (Ant-Flat): fixing the "
            "terrain needs terrain tensors the task does not have."
        ),
    )
    parser.add_argument(
        "--no-twist-metrics",
        action="store_true",
        help=(
            "skip the E3 twist snapshot, which reads a twist command term and a "
            "'fell_over' termination term that a non-G1 task does not define. Return "
            "and episode length are emitted either way."
        ),
    )
    parser.add_argument(
        "--transitions",
        type=int,
        help=(
            "the training transition count the checkpoint sits at, recorded verbatim "
            "in the report so the verdict script can place it on the preregistered "
            "grid. The --arm path derives it from the checkpoint payload when this is "
            "omitted; an RSL-RL checkpoint records iterations, not transitions, so "
            "the PPO path needs it explicitly."
        ),
    )
    parser.add_argument(
        "--arm",
        help=(
            "W4 E5 generic path: evaluate this contract arm (a policies: key) loaded "
            "through the trudi.evaluation.policy_adapters registry. Requires --contract, "
            "--checkpoint and --task. Without --arm every flag behaves as before."
        ),
    )
    parser.add_argument(
        "--contract",
        type=Path,
        help="the contract whose policies: block names the arm's loader (required with --arm)",
    )
    parser.add_argument(
        "--condition",
        help=(
            "the contract condition this evaluation belongs to; recorded in the report. "
            "Defaults to 'headline', the primary table."
        ),
    )
    parser.add_argument(
        "--no-spawn-rule",
        action="store_true",
        help=(
            "score a waves task without the H-E158 spawn lift, as every record before "
            "2026-10-22 was (G1 and Go2 alike). Only for reproducing those records."
        ),
    )
    args = parser.parse_args()

    _require_explicit_task(args)
    if args.stratified_rows is not None and not args.stratified:
        raise SystemExit("--stratified-rows requires --stratified")
    if args.stratified_only and not args.stratified:
        raise SystemExit("--stratified-only requires --stratified")
    if args.stratified and args.curriculum:
        # The condition pins one curriculum row per rollout; --curriculum forces the
        # live promoting curriculum on. The two answer different questions and the
        # combination would report a pinned row that the environment kept moving.
        raise SystemExit("--stratified and --curriculum cannot be combined")
    if args.arm and args.std_floor:
        raise SystemExit(
            "--std-floor is not available with --arm: a LoadedPolicy does not expose "
            "the arm's internal normalizer"
        )

    config = load_config(REPO_ROOT / CONFIGS[args.terrain])

    if args.arm:
        policy = _load_arm_policy(args)
        policy_label, provenance = args.arm, policy.checkpoint_path
        provenance_sha256 = policy.checkpoint_sha256
        loader_name = str(policy.metadata.get("loader") or "unknown")
        policy_sampler, policy_denoising_steps = policy.sampler, policy.denoising_steps
    else:
        if args.terrain in NO_INHERITED_TEACHER_TERRAINS and not args.checkpoint:
            # Tasks with no teacher manifest row to inherit from: Ant-Flat (its
            # robot declares no manifest) and Go2 recipe C (its evaluation
            # protocol is parked as S-T-GO2-RECIPE-C-EVAL). They are evaluated
            # either through --arm (the TruDi checkpoint path) or as our own
            # training product via --checkpoint. Refuse rather than KeyError.
            raise SystemExit(
                f"{args.terrain} has no inherited teacher: pass --checkpoint (an "
                "RSL-RL checkpoint for its task id) or --arm with --contract"
            )
        if args.checkpoint:
            # Our own baseline, not an inherited artifact: there is no manifest row to
            # check it against, so the digest is recorded rather than verified. The
            # manifest is not loaded at all here -- a task without a manifest row
            # (Ant-Flat) must not pay for one it never uses.
            teacher_path = Path(args.checkpoint).resolve()
            if not teacher_path.exists():
                raise SystemExit(f"checkpoint missing: {teacher_path}")
            policy_label, provenance = "ppo_baseline", str(teacher_path)
        else:
            # The manifest is the one the task's robot declares
            # (RobotSpec.teacher_manifest): the canonical karam_specialists set
            # for G1, the Go2 expert manifest for Go2 (H-E29).
            records = load_teacher_records_for_robot(
                get_task_spec(args.task or config["task_id"]).robot, REPO_ROOT
            )
            record = records[canonical_family(args.terrain)]
            teacher_path = record.resolve(REPO_ROOT)
            if not teacher_path.exists():
                raise SystemExit(f"teacher artifact missing: {teacher_path}")
            if not args.skip_hash:
                digest = sha256(teacher_path)
                if digest != record.sha256:
                    raise SystemExit(f"teacher hash mismatch for {args.terrain}: {digest} != {record.sha256}")
            policy_label, provenance = "ppo_teacher", record.container_checkpoint
        provenance_sha256 = None  # computed from the resolved path below, as before

    if args.arm:
        # --task is guaranteed non-None by the G1 guard; CONFIGS[terrain] supplies
        # only the env config, and the declared task overrides its id.
        config["task_id"] = args.task
    else:
        if not args.checkpoint:
            # The manifest is authoritative for WHERE the inherited teacher is measured:
            # `task_id_as_trained` is the environment the checkpoint belongs to, and both
            # observation modes are 285-D so no shape check would catch a mismatch. For
            # the live karam_specialists set this is the bare `Unoise` id, matching the
            # headline contract (docs/current/task-mode-axis.md §4).
            config["task_id"] = record.task_id
        if args.task:
            config["task_id"] = args.task

    if args.arm:
        # LoadedPolicy.act: (N, 285) -> (N, 29), deterministic under the declared
        # sampler, normalization already applied inside. _TeacherTrainer's identity
        # normalizer stage therefore stays correct for it too.
        actor = policy.act
        source_metadata = policy.metadata
        saved_transitions = source_metadata.get("global_transitions")
        if args.transitions is not None and saved_transitions is not None and args.transitions != saved_transitions:
            raise SystemExit("--transitions disagrees with checkpoint transitions")
        transitions = args.transitions if args.transitions is not None else saved_transitions
    else:
        # The teacher's own gate must match the env the checkpoint was trained in:
        # the config's contract block supplies the (observation, action) pair, so
        # the G1 default (285, 29) and Ant-Flat's (48, 8) both resolve from the
        # same two lines instead of a terrain-specific branch. A config without
        # a contract block (the publication test's stub) keeps the loader default.
        contract_block = config.get("contract") or {}
        expected_ppo_contract = None
        if "actor_observation_dim" in contract_block and "action_dim" in contract_block:
            expected_ppo_contract = (
                int(contract_block["actor_observation_dim"]),
                int(contract_block["action_dim"]),
            )
        teacher = _load_reference_checkpoint(
            teacher_path, args.device, config["task_id"], expected_ppo_contract
        )
        # Native PPO checkpoints are already admitted by the actor loader above.
        # Read their saved learner metadata on CPU, even for a GPU evaluation.
        source_metadata = torch.load(teacher_path, map_location="cpu", weights_only=False)
        transitions = args.transitions
        if args.std_floor:
            # The recorded std is exactly 0 for any dimension that never varied while
            # the teacher trained. The normalizer divides by (_std + 1e-8), so such a
            # dimension becomes a ~1e8 amplifier the moment this environment gives it
            # a nonzero value, which is enough on its own to wreck the policy. A floor
            # is the usual guard and is what RSL-RL-style normalizers apply.
            with torch.no_grad():
                teacher.obs_normalizer._std.clamp_(min=args.std_floor)
        actor = teacher
    if args.step is not None and transitions is not None and args.step != transitions:
        raise SystemExit("--step must equal the checkpoint --transitions")
    training_iteration = _source_training_iteration(source_metadata, args.training_iteration)
    del source_metadata
    evaluation_step = args.step if args.step is not None else (transitions or 0)
    if transitions is not None and (type(transitions) is not int or transitions < 0):
        raise SystemExit("checkpoint transitions must be a nonnegative integer")
    if args.wandb and not args.latency_only and (training_iteration is None or transitions is None):
        raise SystemExit("W&B evidence requires source training iteration and checkpoint transitions; supply known --training-iteration/--transitions")
    # Our three baseline seeds per terrain all produce a file called model_10000.pt,
    # so a variant built from the checkpoint stem alone collapses them into one output
    # directory and the last evaluation silently overwrites the other two. The run
    # directory is what distinguishes them.
    training_seed = args.training_seed
    if not args.arm and args.checkpoint and training_seed is None:
        training_seed = _run_dir_seed(teacher_path.parent)
    variant = "clipped" if args.clip is not None else "unclipped"
    if args.arm:
        # An artifacts checkpoint has no params/agent.yaml next to it to sniff, so
        # the variant names the arm and the declared task/condition instead.
        variant = f"arm-{args.arm}-{variant}"
    elif args.checkpoint:
        # Keep our baseline's results out of the inherited teacher's result dir.
        run_tag = teacher_path.parent.name
        if training_seed is not None:
            run_tag = f"{run_tag}-s{training_seed}"
        variant = f"baseline-{run_tag}-{teacher_path.stem}-{variant}"
    if args.std_floor:
        variant += f"-stdfloor{args.std_floor:g}"
    if args.task:
        variant += "-" + args.task.replace("Unitree-G1-", "").lower()
    if args.condition:
        variant += f"-{args.condition}"
    if args.curriculum:
        variant += "-curriculum"
        # evaluate() imports build_mjlab_env at call time and hardcodes
        # curriculum=False, so the control is applied by patching the attribute it
        # resolves then. The module-level import above keeps its own binding, so
        # the outer environment is unaffected.
        import scaldp.envs.mjlab as _mjlab

        _original = _mjlab.build_mjlab_env

        def _forced_curriculum(*call_args, **call_kwargs):
            call_kwargs["curriculum"] = True
            return _original(*call_args, **call_kwargs)

        # R9 retained: _forced_curriculum replaces _mjlab.build_mjlab_env for this single-purpose
        # CLI process lifetime; no restoration occurs. Process exit bounds this curriculum override.
        # Never use this hook for library or in-process callers, expand loading at import time, or
        # change the rollout protocol.
        _mjlab.build_mjlab_env = _forced_curriculum
    # H-E158: a waves task gets the managed evaluator's spawn lift at every reset
    # of every evaluation env the runner builds. Imported here, not at module top:
    # the publication test loads this script against a stub scaldp package.
    waves_lifts: list[Any] = []
    evaluation_spawn_rule = None
    lift_waves_spawns = None
    if config.get("terrain_family") == "waves" and not args.no_spawn_rule:  # SPAWN_RULE["families"]
        from scaldp.eval.protocols.spawn import SPAWN_RULE, EVERY_RESET_SCOPE, EveryResetWavesSpawnLift

        variant += "-" + SPAWN_RULE["id"]
        evaluation_spawn_rule = dict(SPAWN_RULE, scope=EVERY_RESET_SCOPE)

        def lift_waves_spawns(adapter):
            # The adapter's constructor reset is not scored; the rollout's own
            # reset and every auto-reset after it go through the lift.
            lift = EveryResetWavesSpawnLift(adapter.env)
            lift.install()
            waves_lifts.append(lift)
    if args.stratified:
        # Appended, never substituted, for the same reason the diffusion half appends
        # it: the headline number and the travel numbers then come out of one rollout
        # set on one checkpoint into one file. --stratified-only opts out when the card
        # cannot hold both.
        conditions = [] if args.stratified_only else list(config["evaluation"].get("conditions") or [])
        if STRATIFIED_EVALUATION_PROFILE not in conditions:
            conditions.append(STRATIFIED_EVALUATION_PROFILE)
        config["evaluation"]["conditions"] = conditions
        if args.stratified_rows is not None:
            config["evaluation"]["stratified_rows"] = list(args.stratified_rows)
        rows = CTrudiMjlabRunner._stratified_rows_from(config)
        variant += "-stratified" + "".join(f"r{row}" for row in rows)
        print(
            f"[ppo-reference] stratified_v2 on rows {list(rows)}: "
            f"{len(rows)} x {args.episodes} episodes on top of "
            f"{[c for c in conditions if c != STRATIFIED_EVALUATION_PROFILE]}",
            flush=True,
        )
    log_dir = REPO_ROOT / "logs/trudi/ppo-reference" / args.terrain / variant
    log_dir.mkdir(parents=True, exist_ok=True)

    # The evaluation env's contract and control rate come from the config's own
    # contract block, not from the G1 constants: G1 overlays carry 285/300/29 @
    # 50 Hz there (identical to the constructor defaults, so existing G1 calls
    # are unchanged), and Ant-Flat carries (48, 48, 8) @ 60 Hz, which the G1
    # defaults would refuse loudly at env build.
    contract_block = config.get("contract") or {}
    runner_kwargs: dict[str, Any] = {}
    if contract_block:
        runner_kwargs["expected_contract"] = (
            int(contract_block["actor_observation_dim"]),
            int(contract_block["critic_observation_dim"]),
            int(contract_block["action_dim"]),
        )
        runner_kwargs["expected_step_dt"] = 1.0 / int(contract_block["control_frequency_hz"])
    if args.no_fix_evaluation_terrain:
        runner_kwargs["fix_evaluation_terrain"] = False
    if args.no_twist_metrics:
        runner_kwargs["twist_metrics"] = False
    # evaluate() builds its own evaluation environment; this one only satisfies
    # the constructor and supplies the device, so one environment is enough. The
    # contract still has to reach THIS build too: the adapter validates at
    # construction and defaults to the G1 pair, which would refuse Ant loudly
    # (the same call-site gap the trainer fixed in its phase-1 lane).
    env = build_mjlab_env(
        config["task_id"],
        1,
        args.device,
        config["seed"],
        expected_contract=runner_kwargs.get("expected_contract"),
        expected_step_dt=runner_kwargs.get("expected_step_dt"),
    )
    evaluation: dict[str, Any] = {}
    fixed_action_stats: dict[str, Any] = {}
    try:
        runner = CTrudiMjlabRunner(env, config, log_dir, REPO_ROOT, **runner_kwargs)
        runner.trainer = _TeacherTrainer(actor, args.clip)
        runner._evaluation_env_hook = lift_waves_spawns
        runner._evaluation_spawn_rule = evaluation_spawn_rule
        # The measurement C-TruDi has always had and this half never did. Same helper,
        # same protocol, so the two p95 numbers are comparable rather than merely
        # both being called p95. A frozen MLP forward, so it costs a fraction of a
        # second next to a 100-episode rollout.
        actor_raw, _ = env.reset()
        latencies = measure_policy_latency(
            lambda: runner.trainer.actor.sample(runner.trainer.actor_normalizer(actor_raw)),
            args.device,
        )
        runner.trainer.actor.reset_stats()
        if not args.latency_only:
            evaluation = runner.evaluate(args.episodes)
        fixed_action_stats = runner.trainer.actor.stats()
    finally:
        env.close()

    qualitative_media: list[dict[str, Any]] = []

    report: dict[str, Any] = {
        "terrain": args.terrain,
        "task_id": config["task_id"],
        "policy": policy_label,
        "variant": variant,
        "teacher": provenance,
        # Under --arm the E2 loader already hashed (and, when the spec declared
        # one, verified) the checkpoint; hashing again from a path it does not
        # own would be a second definition of the same provenance field.
        "teacher_sha256": provenance_sha256 if args.arm else sha256(teacher_path),
        "training_seed": training_seed,
        # Where the checkpoint sits on the training axis, verbatim: --arm derives
        # it from the checkpoint payload, the PPO path takes --transitions. The
        # verdict script refuses a report without it.
        "transitions": transitions,
        "protocol_terrain_seed": int(config["evaluation"]["terrain_seed"]),
        "protocol_command_seed": int(config["evaluation"]["command_seed"]),
        **latency_report(latencies, float(config.get("deployment", {}).get("latency_p95_ms", 20.0))),
        **fixed_action_stats,
        **{key: value for key, value in evaluation.items() if key != "transitions"},
        # evaluate() hardcodes this False in its own report; under --curriculum the
        # environment was patched, so the honest value has to be written last.
        "terrain_curriculum": bool(args.curriculum),
    }
    if waves_lifts:
        # Waves records only; every other record keeps its pre-H-E158 bytes.
        report["spawn_rule"] = waves_lifts[0].record()["rule"]
        # One entry per evaluation env, in build order: the conditions in
        # `evaluation_configs`, stratified rows last. A step-1 waves termination
        # with lifted_resets > 0 is no longer a spawn inside the heightfield.
        report["spawn_lift_per_env_build"] = [
            {key: value for key, value in lift.record().items() if key != "rule"}
            for lift in waves_lifts
        ]
    if not args.arm and config["task_id"].endswith("-FwdScan"):
        report["policy_normalization"] = {
            "kind": "EmpiricalNormalization", "eps": teacher.obs_normalizer.eps,
            "formula": "(x-mean)/(std+eps)", "statistic_width": 388,
        }
    if args.arm:
        # The generic-path provenance: which registry entry produced the policy
        # and what it declared. `policy_sampler` is distinct from the protocol's
        # `sampler` key that evaluate() emits.
        report.update(
            {
                "arm": args.arm,
                "condition": args.condition or "headline",
                "policy_loader": loader_name,
                "policy_sampler": policy_sampler,
                "policy_denoising_steps": policy_denoising_steps,
            }
        )
    else:
        # The preregistered campaign groups by arm; the --checkpoint path has no
        # --arm value, so it names its own. Existing consumers key on `policy`
        # and are unaffected.
        report["arm"] = "ppo"
    # Aggregates to the console, the full per-episode record to the file.
    print(json.dumps({k: v for k, v in report.items() if k != "episodes_detail"},
                     indent=2, sort_keys=True))
    # Provenance beside the record, written whether or not --wandb was given (LA
    # cadence). The PPO reference config exists only as a dict, so the hash is
    # over its canonical JSON. Computed before the logger opens: the note and
    # the disk copy carry the same object.
    run_provenance_block = run_provenance(log_dir, None, resolved_config=config)
    run_provenance_block["training_iteration"] = training_iteration
    run_provenance_block["checkpoint_transitions"] = transitions
    if training_iteration is None:
        run_provenance_block["training_iteration_unavailable_reason"] = (
            "checkpoint metadata has no learner iteration and --training-iteration was not supplied; diagnostic only, no metric rows published"
        )
    if transitions is None:
        run_provenance_block["checkpoint_transitions_unavailable_reason"] = (
            "checkpoint transitions unavailable; diagnostic only, no metric rows published"
        )
    write_provenance(log_dir / "provenance.json", run_provenance_block)

    # AZ WP4: the eval run opens BEFORE the record is written, so the record can
    # name the W&B run that carries it. The deployment clip keeps recording
    # before the logger (offline capture stays reachable); its outcome reaches
    # the media status counters once the logger exists.
    eval_logger: RunLogger | None = None
    media_status: dict[str, int] | None = None
    clip_error: str | None = None
    clip: Any | None = None
    if args.wandb and not args.latency_only:
        os.environ.setdefault("WANDB_MODE", "online")
        try:
            clip = record_deployment_clip(
                runner.trainer,
                config,
                args.device,
                log_dir / f"{args.terrain}-{variant}.mp4",
                seconds=args.video_seconds,
                curriculum=False,
            )
        except Exception as clip_failure:  # noqa: BLE001 - the record is durable without the clip
            clip_error = str(clip_failure)
            print(f"[ppo-reference] clip recording failed: {clip_error}", flush=True)
        # §4.5 identity from the ONE naming function: job type `eval`, twin tags,
        # plus the variant tag this evaluator has always carried.
        # Contract arm names are arbitrary; the loaded arm's registry loader
        # identifies its naming family (§4.2), including legacy ctrudi payloads.
        algo = {
            "ppo_rsl_rl": "ppo",
            "ctrudi": "trudi-base",
            "trudi_student": "trudi-action-matching",
            "moe_teacher": "moe-teacher",
            "dppo": "dppo",
            "lerobot_bc": "lerobot-bc",
        }[loader_name] if args.arm else "ppo"
        wandb_fields = kit_naming.wandb_fields(
            config["task_id"], algo=algo, kind="eval",
            seed=args.training_seed if args.training_seed is not None else "none",
        )
        # W&B limits each tag to 64 characters. Checkpoint/task/protocol suffixes
        # make reference variants longer; retain the full value as metadata.
        variant_tag = f"variant:{variant}"
        logger_config = config
        if len(variant_tag) > 64:
            variant_tag = "variant:sha256:" + hashlib.sha256(variant.encode("utf-8")).hexdigest()[:48]
            logger_config = {**config, "evaluation_variant": variant}
        try:
            eval_logger = RunLogger(
                True,
                project=args.wandb_project,
                # §4.1 eval name via the twin (H-E31); the clip/arm/condition
                # distinctions that used to be glued into the name ride the
                # variant: tag, where they are filterable instead of truncated.
                run_name=args.wandb_name or kit_naming.run_name(
                    config["task_id"], algo=algo, kind="eval",
                    seed=args.training_seed if args.training_seed is not None else "none",
                ),
                group=wandb_fields["group"],
                job_type=wandb_fields["job_type"],
                tags=[*wandb_fields["tags"], variant_tag],
                config=logger_config,
                log_root=log_dir / "wandb",
                run_dir=log_dir,
            )
        except Exception as error:  # noqa: BLE001 - the record is durable without W&B
            print(f"[ppo-reference] wandb logger failed to open; record carries no eval run id: {error}", flush=True)
    publication_unavailable = args.wandb and not args.latency_only and (
        eval_logger is None or eval_logger.run_id is None
    )
    # Disk mirrors use the same owner even when publication is disabled or fails.
    if eval_logger is None:
        eval_logger = RunLogger(
            False, project=args.wandb_project, run_name=variant, config=config,
            log_root=log_dir / "wandb", run_dir=log_dir,
        )
    clocks_available = training_iteration is not None and transitions is not None
    if clocks_available:
        eval_logger.set_axes(iteration=training_iteration, transitions=transitions)
    if eval_logger.run_id is not None:
        report["evaluation_wandb_run_id"] = eval_logger.run_id
        eval_logger.note("provenance", run_provenance_block)
    else:
        report["evaluation_wandb_run_id"] = None
        report["evaluation_wandb_run_id_unavailable_reason"] = (
            "the eval run opened no wandb logger (--wandb off, --latency-only, or open failed)"
        )
    # Frozen eval_*.json consumers join on wandb_run. W&B-enabled records
    # expose the eval id (or null); disk-only records retain their exact bytes.
    if args.wandb:
        report["wandb_run"] = eval_logger.run_id if eval_logger is not None else None
    # The training run the evaluated checkpoint came from. PPO checkpoints carry
    # no W&B id (overview G12), so this is null on the PPO path until that gap
    # closes; the arm loader's metadata is consulted when it exists.
    try:
        arm_metadata = policy.metadata  # noqa: F821 - bound only under --arm
    except NameError:
        arm_metadata = None
    report["source_wandb_run_id"] = (
        arm_metadata.get("wandb_run_id") if isinstance(arm_metadata, dict) else None
    )
    destination = Path(args.output) if args.output else log_dir / "reference.json"
    # Created here, not assumed: this write happens AFTER the rollout, so a missing
    # parent directory would throw away a completed 100-episode evaluation.
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[ppo-reference] wrote {destination}", flush=True)

    if args.qualitative_profile is not None:
        from scaldp.media.video import (
            qualitative_clip_filename,
            record_qualitative_clip,
            write_qualitative_media_manifest,
        )

        rows = (
            [args.terrain_row]
            if args.terrain_row is not None
            else [DEFAULT_QUALITATIVE_LEVEL_ROWS[level] for level in args.qualitative_levels]
        )
        media_key = QUALITATIVE_MEDIA_KEYS[args.qualitative_profile]
        manifest_records: list[dict[str, Any]] = []
        checkpoint_identity = provenance_sha256 or sha256(teacher_path)
        config["checkpoint_sha256"] = checkpoint_identity
        for row in rows:
            output = log_dir / media_key / qualitative_clip_filename(
                config["task_id"], args.qualitative_profile, row, args.terrain_column,
                int(config["diffusion"]["deployment_seed"]), checkpoint_identity,
            )
            try:
                result = record_qualitative_clip(
                    runner.trainer, config, args.device, output,
                    profile=args.qualitative_profile,
                    row=row,
                    column=args.terrain_column,
                    command=tuple(args.qualitative_command),
                    environment_seed=config["evaluation"]["terrain_seed"],
                    seconds=args.video_seconds,
                    checkpoint_identity=checkpoint_identity,
                )
                item = {
                    "profile": args.qualitative_profile,
                    "media_key": media_key,
                    "path": str(result["path"]),
                    "sidecar": str(result["sidecar"]),
                    "metadata": result["metadata"],
                    "status": "ok",
                    "checkpoint_identity": checkpoint_identity,
                    "row": row,
                    "column": args.terrain_column,
                    "error": None,
                }
            except Exception as error:  # noqa: BLE001 - fixed report is already durable
                item = {
                    "profile": args.qualitative_profile,
                    "media_key": media_key,
                    "path": str(output),
                    "sidecar": None,
                    "metadata": {},
                    "status": "error",
                    "checkpoint_identity": checkpoint_identity,
                    "row": row,
                    "column": args.terrain_column,
                    "error": str(error),
                }
                print(f"[ppo-reference] qualitative media failed for row {row}: {error}", flush=True)
            qualitative_media.append(item)
            manifest_records.append(item)
        write_qualitative_media_manifest(
            log_dir, args.qualitative_profile, manifest_records, checkpoint_identity
        )

    # `and not --latency-only` matches eval_trudi_mjlab.py: a latency benchmark has no
    # episode metrics to chart and no rollout to film.
    if not args.latency_only and clocks_available:
        # Deliberately the same surface as the trainers: the shared publisher
        # (AZ WP4) emits the same evaluation/*, eval/* and media/* keys for the
        # same report shape, so the PPO and C-TruDi rows line up in wandb
        # instead of merely looking similar. RunLogger.log keeps numeric fields
        # only, so the string provenance in `report` stays in the JSON and out
        # of the charts.
        try:
            if media_status is None:
                media_status = record_media_status(
                    eval_logger,
                    None,
                    written=clip is not None,
                    step=evaluation_step,
                    reason=clip_error,
                )
            publish_evaluation_report(eval_logger, report, step=evaluation_step)
            if clip is not None:
                eval_logger.log_video(clip, step=evaluation_step)
            successful_media = [item for item in qualitative_media if item["status"] == "ok"]
            if successful_media:
                eval_logger.log_qualitative_videos(
                    successful_media, profile=args.qualitative_profile, step=evaluation_step
                )
        finally:
            eval_logger.finish()
    else:
        eval_logger.finish()
    if publication_unavailable:
        raise RuntimeError("evaluation publication failed: no W&B join id; saved record is diagnostic only")


if __name__ == "__main__":
    from scaldp.eval import legacy_routes

    if legacy_routes.requested(sys.argv[1:]):
        raise SystemExit(legacy_routes.main("eval_ppo_reference"))
    main()
