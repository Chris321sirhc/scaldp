"""Collect fixed expert or student-visited Go2 panels through pinned eval sources.

The old probe remains available unchanged. This entry point requires a managed
spec, an oracle policy in it, and an explicit action-box declaration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scaldp.eval.adapters import describe_policy, load_actor
from scaldp.eval.interfaces import ActorContext, RuntimeOptions
from scaldp.eval.resolve import resolve_cell
from scaldp.eval.results import _safe, sha256_facts
from scaldp.eval.publish import naming
from scaldp.eval.spec import load_spec, load_suite
from .disagreement_panel import PanelWriter, file_hash


def numpy(value):
    return value.detach().cpu().numpy().copy()


def verify_experts(oracle_ref, teacher_manifest):
    """Bind the strict oracle source declaration to the ratified four teachers."""
    from scaldp.checkpoints.source import verify_file
    from scaldp.tasks import get_task_spec

    declaration = json.loads(verify_file(oracle_ref.checkpoint).path.read_text())
    manifest = json.loads(Path(teacher_manifest).read_text())
    expected = {e["checkpoint"]["sha256"] for e in manifest["specialists"].values()}
    experts = declaration["experts"]
    if len(experts) != 4 or {e["checkpoint"]["sha256"] for e in experts} != expected:
        raise ValueError("oracle differs from ratified Go2 teacher manifest")
    task_hash = {
        e["task_id_as_trained"]: e["checkpoint"]["sha256"]
        for e in manifest["specialists"].values()
    }
    if any(
        task_hash.get(e["training_task_id"]) != e["checkpoint"]["sha256"]
        for e in experts
    ):
        raise ValueError("oracle source task/hash mismatch")
    if any(e["family"] != get_task_spec(e["training_task_id"]).family for e in experts):
        raise ValueError("oracle family differs from trained terrain family")
    return experts


def teacher_inputs(runtime, observation, teacher_description):
    """Use an admitted same-state scan group; never synthesize scan from depth."""
    if teacher_description.observation.get("profile") != "scan":
        raise ValueError("expert-disagreement teachers must declare a scan observation")
    actor_shape = teacher_description.observation.get("groups", {}).get("actor")
    if (
        not isinstance(actor_shape, (list, tuple))
        or len(actor_shape) != 1
        or type(actor_shape[0]) is not int
    ):
        raise ValueError("scan teacher description must declare one actor observation width")
    observation_dim = actor_shape[0]
    if runtime.task_spec.camera_shape:
        # A depth runtime must provide an explicit, admitted diagnostic input.
        # Camera pixels and clean critic rays are not the noisy scan teacher input.
        provider = getattr(runtime, "diagnostic_teacher_observation", None)
        if provider is None:
            raise ValueError(
                "depth runtime lacks admitted same-state scan teacher observation; no camera/critic bridge permitted"
            )
        signature, scan = provider()
        if signature != teacher_description.observation:
            raise ValueError(
                "diagnostic scan observation contract differs from teachers"
            )
    else:
        scan = observation.groups["actor"]
    if scan.shape != (runtime.num_envs, observation_dim) or not torch.isfinite(scan).all():
        raise ValueError(
            f"scan teachers require finite synchronized (B,{observation_dim}) inputs"
        )
    return scan


def collect_batch(
    trial, controller, teachers, teacher_description, batch, writer, *, episode_offset=0
):
    """Exactly one episode per env; record pre-action inputs before reset/step."""
    runtime = trial.runtime_factory(batch.num_envs, batch.env_seed)
    try:
        observation = runtime.reset(batch.env_seed)
        if runtime.num_envs != batch.num_envs:
            raise ValueError("runtime population mismatch")
        controller.reset(tuple(range(runtime.num_envs)))
        active = torch.ones(
            runtime.num_envs, dtype=torch.bool, device=runtime.env.device
        )
        for frame in range(trial.cell.condition.horizon_steps):
            if not active.any():
                break
            ids = active.nonzero().flatten()
            labels = runtime.oracle.labels(
                runtime.env.scene["robot"].data.root_link_pos_w[:, :2]
            )
            family_mapping = torch.tensor(
                [teachers.families.index(f) for f in runtime.oracle.families],
                device=ids.device,
            )
            family_index = family_mapping[labels.labels]
            scan = teacher_inputs(runtime, observation, teacher_description)
            all_actions = torch.stack(
                [teachers.teachers[f](scan) for f in teachers.families], dim=1
            )
            capabilities = runtime.actor_inputs(trial.policy.required_capabilities)
            context = ActorContext(
                trial.cell.id, tuple(ids.tolist()), batch.actor_seed, capabilities
            )
            action = controller.act(observation, context)
            n = len(ids)
            records = {
                "state_id": np.arange(
                    writer._next_id, writer._next_id + n, dtype=np.int64
                ),
                "episode_id": numpy(ids).astype(np.int64)
                + batch.start_trial_id
                + episode_offset,
                "env_id": numpy(ids).astype(np.int64),
                "episode_step": np.full(n, frame, dtype=np.int64),
                "timestamp_ns": np.full(n, time.time_ns(), dtype=np.int64),
                "family_index": numpy(family_index[ids]).astype(np.int64),
                "row": numpy(labels.rows[ids]).astype(np.int64),
                "column": numpy(labels.columns[ids]).astype(np.int64),
                "valid": numpy(labels.valid[ids]),
                "observations": numpy(scan[ids]),
                "expert_actions": numpy(all_actions[ids]),
            }
            if writer.metadata["panel_kind"] == "student":
                records["student_actions"] = numpy(action[ids])
            for group, value in observation.groups.items():
                records["input_" + group] = numpy(value[ids])
            data = runtime.env.scene["robot"].data
            for name in (
                "root_link_pos_w",
                "root_link_quat_w",
                "root_link_lin_vel_w",
                "root_link_ang_vel_w",
                "joint_pos",
                "joint_vel",
            ):
                records["physical_" + name] = numpy(getattr(data, name)[ids])
            records["command"] = numpy(
                runtime.env.command_manager.get_term("twist").command[ids]
            )
            writer.append(records)
            result = runtime.step(action)
            ended = torch.tensor(
                result.terminated, device=active.device
            ) | torch.tensor(result.truncated, device=active.device)
            active &= ~ended
            observation = result.observations
    finally:
        runtime.close()


def prepare(spec_path, oracle_id, controller_id, condition_id, device):
    spec = load_spec(spec_path)
    suite = load_suite(spec.suite.path)
    if (
        oracle_id not in spec.policies
        or spec.policies[oracle_id].loader != "oracle_ppo"
    ):
        raise ValueError("explicit oracle_ppo reference required")
    if controller_id not in spec.policies:
        raise ValueError("unknown controller")
    condition = suite.conditions[condition_id]
    if (
        condition.robot != "go2"
        or condition.protocol != "mixed_grid_v1"
        or condition.terrain.get("start_family")
    ):
        raise ValueError("panel requires headline Go2 mixed four-family condition")
    if tuple(condition.terrain["families"]) != ("stairs", "slopes", "rough", "waves"):
        raise ValueError("panel requires all four families")
    # The suite owns rows, horizon, seeds and population; a smoke uses a distinct
    # small suite with its own hash, never relabels itself as the final panel.
    oracle = spec.policies[oracle_id]
    controller = spec.policies[controller_id]
    descriptions = {
        key: describe_policy(spec.policies[key]) for key in {oracle_id, controller_id}
    }
    from scaldp.eval.interfaces import EvalCell

    trials, expert_trials = [], []
    for row in condition.rows:

        def make(ref):
            return EvalCell(
                f"{ref.id}:{condition.id}:r{row}",
                spec.id,
                suite.id,
                ref,
                condition,
                row,
                condition.episodes,
                1 / len(condition.rows),
            )

        trials.append(
            resolve_cell(
                make(controller),
                descriptions[controller_id],
                spec.runtime,
                runtime_options=RuntimeOptions(device),
            )
        )
        expert_trials.append(
            resolve_cell(
                make(oracle),
                descriptions[oracle_id],
                spec.runtime,
                runtime_options=RuntimeOptions(device),
            )
        )
    if controller.observation_profile == "scan" and any(
        a.observation != b.observation for a, b in zip(trials, expert_trials)
    ):
        raise ValueError("student/teacher input signatures differ")
    if any(
        a.world != b.world or a.action != b.action
        for a, b in zip(trials, expert_trials)
    ):
        raise ValueError("student/teacher physical world or action coordinates differ")
    return spec, suite, trials, expert_trials


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument(
        "--student",
        help="managed policy id; its checkpoint remains hash-pinned by spec",
    )
    parser.add_argument("--condition", required=True)
    parser.add_argument(
        "--box",
        required=True,
        help="JSON action_center, action_half_range, projection_delta, joint_order",
    )
    parser.add_argument(
        "--teacher-manifest", default="configs/go2_teachers/fwdscan/artifacts.json"
    )
    parser.add_argument("--panel-id", required=True)
    parser.add_argument("--cell-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--construct-only", action="store_true")
    args = parser.parse_args(argv)
    if (args.student and (args.cell_id is None or args.seed is None)) or (
        not args.student and (args.cell_id is not None or args.seed is not None)
    ):
        parser.error("student requires cell-id and seed; headline forbids them")
    controller_id = args.student or args.oracle
    spec, suite, trials, expert_trials = prepare(
        args.spec, args.oracle, controller_id, args.condition, args.device
    )
    experts = verify_experts(spec.policies[args.oracle], args.teacher_manifest)
    if (
        args.student
        and args.seed != spec.policies[controller_id].provenance["training_seed"]
    ):
        raise ValueError("student seed differs from checkpoint source")
    if args.construct_only:
        trial = trials[0]
        env = trial.runtime_factory(
            trial.batches[0].num_envs, trial.batches[0].env_seed
        )
        try:
            obs = env.reset(trial.batches[0].env_seed)
            teacher_inputs(env, obs, expert_trials[0].policy)
            print(
                "Go2 environment construction and same-state scan input: PASS",
                flush=True,
            )
        finally:
            env.close()
        return
    box = json.loads(Path(args.box).read_text())
    if set(box) != {
        "action_center",
        "action_half_range",
        "projection_delta",
        "joint_order",
    }:
        raise ValueError("box declaration fields mismatch")
    if box["joint_order"] != list(trials[0].action["joint_order"]):
        raise ValueError("box joint order differs from admitted action contract")
    families = list(expert_trials[0].policy.architecture["families"])
    metadata = {
        **box,
        "panel_id": args.panel_id,
        "panel_kind": "student" if args.student else "headline",
        "families": families,
        "observation_dim": expert_trials[0].policy.observation["groups"]["actor"][0],
        "cell_id": args.cell_id,
        "seed": args.seed,
        "sources": experts,
        "expert_description": _safe(expert_trials[0].policy),
        "source_fingerprint": sha256_facts(experts),
        "teacher_manifest": {
            "path": args.teacher_manifest,
            "sha256": file_hash(args.teacher_manifest),
        },
        "suite": {"id": suite.id, "sha256": spec.suite.sha256},
        "condition": _safe(trials[0].cell.condition),
        "condition_fingerprint": sha256_facts(trials[0].cell.condition),
        "controller": _safe(trials[0].policy),
        "trials": [_safe(t) for t in trials],
        "publication": {
            "enabled": False,
            "reason": "disk-only diagnostic; explicit publication not requested",
            "identity": naming(
                trials[0].cell, trials[0].policy, uid=args.panel_id, purpose="probe"
            ),
        },
    }
    writer = PanelWriter(args.output, metadata)
    offset = 0
    with torch.inference_mode():
        for trial, expert_trial in zip(trials, expert_trials):
            teacher_actor = load_actor(
                spec.policies[args.oracle], expert_trial, args.device
            )
            controller = (
                teacher_actor
                if not args.student
                else load_actor(spec.policies[controller_id], trial, args.device)
            )
            try:
                for batch in trial.batches:
                    collect_batch(
                        trial,
                        controller,
                        teacher_actor.model,
                        expert_trial.policy,
                        batch,
                        writer,
                        episode_offset=offset,
                    )
                offset += trial.cell.episodes
            finally:
                controller.close()
                if controller is not teacher_actor:
                    teacher_actor.close()
    report = writer.finish()
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
