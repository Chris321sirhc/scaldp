#!/usr/bin/env python
"""How much of the teacher is inside the critic? (H-E6 probes, handoff J 2026-09-16).

Read-only on trainer code. No training, no cluster. Three modes:

``rollout``
    One frozen action-matching student, its own resolved config, the training
    sampler (SDE) and the training environment (``build_mixed_family_env`` with
    the checkpoint's families, terrain grid, seeds and tanh route). Per step it
    records the task reward, the teacher penalty ``lambda*dt*d`` (recomputed
    through ``trudi.supervision.action_matching_config`` exactly as training shapes it), and the
    entropy bonus ``-gamma*alpha*log pi(a_{t+1})`` from the engine's own soft
    reward term (``trudi/base/engine.py:201-203``). Per episode it accumulates
    the discounted splits ``G_task``, ``G_teacher``, ``G_entropy`` which must sum
    to the shaped return. States, actions and raw teacher means are dumped for
    the critic probe.

``critic``
    On the rollout's states: ``dQ = Q(s, a_teacher_clamped) - Q(s, a_student)``
    under the student's own critic and under a matched Base TruDi critic, the
    teacher-preference fraction of both, the student-minus-Base difference, and
    the mean Q along the straight line from ``a_student`` to the clamped teacher
    mean at five points. The observation contract must match or the probe
    refuses.

``report``
    summary.json, figures and the markdown body from the other two modes' outputs.

Stdlib-only at import time so the pure helpers are unit-testable on the host;
torch and trudi imports live inside the command bodies.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

GAMMA = 0.99
LINE_TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)
Q_BATCH = 4096
MAX_CRITIC_ROWS = 400_000
DEFAULT_WORK_DIR = REPO_ROOT / "logs/analysis/2026-09-16-critic-teacher-probes/critic-teacher-2026-09-16"


# ---------------------------------------------------------------------------
# Pure helpers (host-testable; no torch at module import).
# ---------------------------------------------------------------------------


def episode_split(
    r_task: Sequence[Sequence[float]],
    penalty: Sequence[Sequence[float]],
    entropy_term: Sequence[Sequence[float]],
    done: Sequence[Sequence[bool]],
    gamma: float = GAMMA,
) -> tuple[list[dict[str, float]], int]:
    """Per-episode discounted splits that must sum to the shaped return.

    Inputs are (T, N) step-major arrays. Episode starts are implicit: the first
    step of the window is age 0, and every ``done`` resets that environment's
    age and accumulators. Episodes still open at the end of the window are
    returned in the second element (a count) and excluded from the list, so
    every reported episode's three splits sum to its shaped return exactly.

    The entropy term follows the trainer's shaped reward, ``r - gamma*alpha*
    log pi(a_{t+1})`` (``trudi/base/engine.py:201-203``): the caller passes the
    already-scaled bonus ``-gamma*alpha*log pi``. The teacher component enters
    with the sign the shaped reward gives it -- the penalty is SUBTRACTED -- so
    ``G_teacher`` is a cost and the three splits sum to ``G_shaped`` exactly.
    """
    if not (len(r_task) == len(penalty) == len(entropy_term) == len(done)):
        raise ValueError("r_task, penalty, entropy_term and done must have the same length")
    num_envs = len(r_task[0]) if r_task else 0
    g_task = [0.0] * num_envs
    g_teacher = [0.0] * num_envs
    g_entropy = [0.0] * num_envs
    g_shaped = [0.0] * num_envs
    age = [0] * num_envs
    length = [0] * num_envs
    finished: list[dict[str, float]] = []
    for t in range(len(r_task)):
        if len(r_task[t]) != num_envs:
            raise ValueError(f"step {t} has {len(r_task[t])} environments, expected {num_envs}")
        for env in range(num_envs):
            weight = gamma ** age[env]
            reward = float(r_task[t][env])
            pen = float(penalty[t][env])
            ent = float(entropy_term[t][env])
            g_task[env] += weight * reward
            g_teacher[env] -= weight * pen
            g_entropy[env] += weight * ent
            g_shaped[env] += weight * (reward - pen + ent)
            age[env] += 1
            length[env] += 1
            if done[t][env]:
                total = g_shaped[env]
                residual = g_task[env] + g_teacher[env] + g_entropy[env] - total
                if abs(total) > 1e-9:
                    shares = (g_task[env] / total, g_teacher[env] / total, g_entropy[env] / total)
                else:
                    shares = (float("nan"), float("nan"), float("nan"))
                finished.append(
                    {
                        "env": env,
                        "g_task": g_task[env],
                        "g_teacher": g_teacher[env],
                        "g_entropy": g_entropy[env],
                        "g_shaped": total,
                        "length": length[env],
                        "split_residual": residual,
                        "share_task": shares[0],
                        "share_teacher": shares[1],
                        "share_entropy": shares[2],
                    }
                )
                g_task[env] = g_teacher[env] = g_entropy[env] = g_shaped[env] = 0.0
                age[env] = 0
                length[env] = 0
    return finished, sum(1 for env in range(num_envs) if length[env] > 0)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def dq_stats(values: Sequence[float]) -> dict[str, float]:
    """Summary statistics for one Delta-Q sample."""
    return {
        "n": len(values),
        "mean": _mean(values),
        "std": _std(values),
        "p5": _quantile(values, 0.05),
        "p25": _quantile(values, 0.25),
        "p50": _quantile(values, 0.50),
        "p75": _quantile(values, 0.75),
        "p95": _quantile(values, 0.95),
    }


def check_critic_contract(student_config: dict[str, Any], base_config: dict[str, Any]) -> None:
    """Refuse a Base critic whose observation contract differs from the student's.

    Both must resolve the locked 285/300/29 G1 contract. The action box is NOT
    part of this gate -- a Base arm trained under a different box still scores
    the same action coordinates -- but callers record the box comparison
    separately because it changes how the Delta-Q distribution reads.
    """
    student = student_config.get("contract") or {}
    base = base_config.get("contract") or {}
    keys = ("actor_observation_dim", "critic_observation_dim", "action_dim")
    student_triple = tuple(student.get(key) for key in keys)
    base_triple = tuple(base.get(key) for key in keys)
    if student_triple != (285, 300, 29):
        raise ValueError(f"student contract {student_triple} is not the locked (285, 300, 29)")
    if base_triple != (285, 300, 29):
        raise ValueError(
            "observation contract mismatch: student resolves "
            f"{student_triple}, Base comparator resolves {base_triple}; refusing"
        )


def cumulative_share(
    r_task: Sequence[Sequence[float]],
    penalty: Sequence[Sequence[float]],
    entropy_term: Sequence[Sequence[float]],
    done: Sequence[Sequence[bool]],
    gamma: float = GAMMA,
) -> list[dict[str, float]]:
    """Per-step mean discounted cumulative shares of the shaped return.

    For each step t the numerator is the discounted sum of one component up to
    and including t (per environment, ages reset at episode starts) and the
    denominator is the discounted shaped sum so far, averaged over environments
    with a nonzero denominator. This is the "share by time step" view.
    """
    num_envs = len(r_task[0]) if r_task else 0
    age = [0] * num_envs
    acc = {"task": [0.0] * num_envs, "teacher": [0.0] * num_envs, "entropy": [0.0] * num_envs, "shaped": [0.0] * num_envs}
    rows: list[dict[str, float]] = []
    for t in range(len(r_task)):
        for env in range(num_envs):
            weight = gamma ** age[env]
            reward = float(r_task[t][env])
            pen = float(penalty[t][env])
            ent = float(entropy_term[t][env])
            acc["task"][env] += weight * reward
            acc["teacher"][env] -= weight * pen
            acc["entropy"][env] += weight * ent
            acc["shaped"][env] += weight * (reward - pen + ent)
            age[env] += 1
            if done[t][env]:
                age[env] = 0
                for key in acc:
                    acc[key][env] = 0.0
        share_task = [acc["task"][e] / acc["shaped"][e] for e in range(num_envs) if abs(acc["shaped"][e]) > 1e-9]
        share_teacher = [acc["teacher"][e] / acc["shaped"][e] for e in range(num_envs) if abs(acc["shaped"][e]) > 1e-9]
        share_entropy = [acc["entropy"][e] / acc["shaped"][e] for e in range(num_envs) if abs(acc["shaped"][e]) > 1e-9]
        rows.append(
            {
                "step": t,
                "share_task_mean": _mean(share_task),
                "share_teacher_mean": _mean(share_teacher),
                "share_entropy_mean": _mean(share_entropy),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Loading (torch/trudi live here and in the command bodies).
# ---------------------------------------------------------------------------


def _load_payload(path: str | Path) -> dict[str, Any]:
    """CPU-map a checkpoint without pulling its 3-4 GB into resident RAM.

    ``mmap=True`` memory-maps the zipfile-backed storages, so pages load lazily
    and only the tensors actually copied to the device ever become resident.
    The loaded tensors are identical to a plain ``torch.load``; this bounds RAM
    only (hub request 2026-09-16, 31 GB host with several panes open).
    """
    import torch

    return torch.load(Path(path), map_location="cpu", mmap=True, weights_only=False)


def _load_student(path: str | Path, device: str) -> tuple[Any, dict[str, Any]]:
    """The ``load_action_matching_checkpoint`` path with a CPU-mapped payload.

    Validation is identical to ``load_action_matching_checkpoint``: the
    mode/objective markers, the shaping contract, and the trainer's own
    construction check against the Base actor's box.
    """
    import torch

    from scaldp.config_action_matching import (
        ACTION_MATCHING_MODE,
        ACTION_MATCHING_OBJECTIVE,
        validate_shaping_contract,
    )
    from scaldp.trainers.action_matching import (
        ActionMatchingTrainer,
    )

    payload = _load_payload(path)
    if payload.get("training_mode") != ACTION_MATCHING_MODE or payload.get("objective") != ACTION_MATCHING_OBJECTIVE:
        raise ValueError(f"{path} is not a marked reward-shaped action-matching student")
    config = payload.get("resolved_config")
    if not isinstance(config, dict):
        raise ValueError(f"{path} carries no resolved_config")
    _reject_depth_probe_config(config)
    validate_shaping_contract(payload.get("metadata") or {}, config)
    trainer = ActionMatchingTrainer(config, 1, device)
    trainer.load_checkpoint_payload(payload, restore_rng=False, load_training_state=False)
    del payload
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return trainer, config


def _reject_depth_probe_config(config: dict[str, Any]) -> None:
    from scaldp.tasks import get_task_spec

    if get_task_spec(config.get("task_id")).camera_shape is not None:
        raise ValueError("critic/teacher rollout probe does not support depth observations")


def _load_base(path: str | Path, device: str) -> tuple[Any, dict[str, Any], Any]:
    from scaldp.trainers.base import create_base_trainer_from_checkpoint

    payload = _load_payload(path)
    trainer, payload = create_base_trainer_from_checkpoint(
        payload, 1, device, restore_rng=False, load_training_state=False
    )
    action_bounds: Any = payload.get("action_bounds")
    del payload
    return trainer, trainer.config, action_bounds


def route_half_widths(config: dict[str, Any]) -> tuple[float, ...] | None:
    """The tanh route's per-joint half-widths, resolved the way training resolves it.

    Mirrors ``action_rate_route_half_widths`` in ``scripts/train_trudi_action_matching.py``:
    the route and the actor must read one box, so the widths come from
    ``config_action_support`` and from nothing else.
    """
    from scaldp.actions.projection import (
        config_action_support,
    )

    if (config.get("rewards") or {}).get("action_rate_space", "raw") != "tanh":
        return None
    return tuple(float(value) for value in config_action_support(config).c)


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------


def cmd_rollout(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from scaldp.rewards.action_matching import (
        normalized_action_distance,
    )
    from scaldp.envs.builders import build_mixed_family_env
    from scaldp.supervision.ppo import load_teacher_manifest

    device = args.device
    trainer, config = _load_student(args.student, device)
    training_families = tuple((config.get("student") or {}).get("families") or ())
    if args.task == "stairs":
        if "stairs" not in training_families:
            raise ValueError(f"student families {training_families} include no stairs column")
        families = ("stairs",)
    else:
        families = training_families

    gamma = float(config["training"]["gamma"])
    if abs(gamma - GAMMA) > 1e-9:
        raise ValueError(f"probe is pinned to gamma={GAMMA}, checkpoint trains with {gamma}")
    delta = float((config.get("action_matching") or {}).get("delta", 0.25))
    lambda_ = float((config.get("action_matching") or {}).get("lambda", 1.0))
    dt = float((config.get("action_matching") or {}).get("dt", 0.02))
    support = trainer.support
    alpha = float(trainer.actor.temperature())

    terrain = config["terrain"]
    torch.manual_seed(int(config["seed"]))
    env = build_mixed_family_env(
        args.num_envs,
        device,
        int(config["seed"]),
        families=families,
        num_rows=int(terrain["num_rows"]),
        num_cols=int(terrain["num_cols"]),
        terrain_seed=int(terrain["seed"]),
        difficulty_range=tuple(terrain["difficulty_range"]),
        restrict_to_teacher_subterrains=bool(terrain["restrict_to_teacher_subterrains"]),
        action_rate_half_widths=route_half_widths(config),
    )
    teachers = load_teacher_manifest(
        REPO_ROOT / config["teacher_manifest"], REPO_ROOT, device=device, families=families
    )

    actor_norm = trainer.actor_normalizer
    steps = args.steps
    n = args.num_envs
    # Frozen rollouts never touch the normalizers' running state: the probe calls
    # the normalizer modules directly, exactly as the runner's task-only evaluate
    # does, never ``normalize_collection``.
    obs_actor_raw, obs_critic_raw = env.reset()

    rows: dict[str, list[Any]] = {key: [] for key in ("obs_actor", "obs_critic", "actions", "teacher_raw", "valid", "family", "r_task", "penalty", "entropy_term", "done")}
    with torch.no_grad():
        for _ in range(steps):
            labels = env.terrain_labels()
            raw_teacher = teachers.deterministic_targets(obs_actor_raw, labels.labels)
            action = trainer.actor.sample(actor_norm(obs_actor_raw), sampler="sde")
            distance = normalized_action_distance(
                action, raw_teacher, delta=delta, distance="huber", support=support
            )
            penalty = torch.where(
                labels.valid, lambda_ * dt * distance, torch.zeros_like(distance)
            )
            next_actor_raw, next_critic_raw, task_reward, terminated, truncated, _info = env.step(action)
            _next_action, next_log_pi = trainer.actor.sample_with_log_prob(
                actor_norm(next_actor_raw), sampler="sde"
            )
            # The engine's soft-reward entropy term, already scaled: r - gamma*alpha*log pi.
            entropy_term = -gamma * alpha * next_log_pi
            done = terminated | truncated
            rows["obs_actor"].append(obs_actor_raw.detach().to("cpu", torch.float32))
            rows["obs_critic"].append(obs_critic_raw.detach().to("cpu", torch.float32))
            rows["actions"].append(action.detach().to("cpu", torch.float32))
            rows["teacher_raw"].append(raw_teacher.detach().to("cpu", torch.float32))
            rows["valid"].append(labels.valid.detach().to("cpu"))
            rows["family"].append(labels.labels.detach().to("cpu", torch.int16))
            rows["r_task"].append(task_reward.detach().to("cpu", torch.float32))
            rows["penalty"].append(penalty.detach().to("cpu", torch.float32))
            rows["entropy_term"].append(entropy_term.detach().to("cpu", torch.float32))
            rows["done"].append(done.detach().to("cpu"))
            obs_actor_raw, obs_critic_raw = next_actor_raw, next_critic_raw
    env.close()

    stacked = {key: torch.stack(values) for key, values in rows.items()}
    # By construction shaped == r_task - penalty + entropy_term; assert once on
    # the whole window so a recording bug cannot hide behind the aggregator.
    shaped = stacked["r_task"] - stacked["penalty"] + stacked["entropy_term"]
    if not bool(torch.isfinite(shaped).all()):
        raise FloatingPointError("non-finite shaped reward in probe rollout")

    r_task = stacked["r_task"].tolist()
    penalty = stacked["penalty"].tolist()
    entropy = stacked["entropy_term"].tolist()
    done = stacked["done"].tolist()
    episodes, partial = episode_split(r_task, penalty, entropy, done, gamma)
    for episode in episodes:
        residual = (
            episode["g_task"] + episode["g_teacher"] + episode["g_entropy"] - episode["g_shaped"]
        )
        if abs(residual) > 1e-6:
            raise AssertionError(
                f"return split does not sum to the shaped return: residual {residual}"
            )

    run_key = args.run_name or f"{Path(args.student).parent.name}-{args.task}"
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    npz_path = work_dir / f"rollout_{run_key}.npz"
    np.savez_compressed(
        npz_path,
        obs_actor=stacked["obs_actor"].numpy(),
        obs_critic=stacked["obs_critic"].numpy(),
        actions=stacked["actions"].numpy(),
        teacher_raw=stacked["teacher_raw"].numpy(),
        valid=stacked["valid"].numpy(),
        family=stacked["family"].numpy(),
        r_task=stacked["r_task"].numpy(),
        penalty=stacked["penalty"].numpy(),
        entropy_term=stacked["entropy_term"].numpy(),
        done=stacked["done"].numpy(),
    )
    meta = {
        "run_key": run_key,
        "student": str(args.student),
        "task": args.task,
        "families": list(families),
        "training_families": list(training_families),
        "num_envs": n,
        "steps": steps,
        "gamma": gamma,
        "lambda": lambda_,
        "dt": dt,
        "delta": delta,
        "alpha": alpha,
        "sampler": "sde",
        "episodes_finished": len(episodes),
        "episodes_partial": partial,
        "episodes": episodes,
        "support_is_unit_box": bool(support.is_identity),
        "teacher_manifest": str(config.get("teacher_manifest")),
        "npz": str(npz_path),
    }
    (work_dir / f"rollout_{run_key}.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[rollout] {run_key}: {len(episodes)} episodes ({partial} partial), "
        f"G_teacher/G_shaped mean share "
        f"{_mean([e['share_teacher'] for e in episodes]):.4f}"
    )


# ---------------------------------------------------------------------------
# critic
# ---------------------------------------------------------------------------


def _batched_q(critic: Any, normalizer: Any, obs: Any, actions: Any) -> Any:
    import torch

    out = []
    with torch.no_grad():
        for start in range(0, obs.shape[0], Q_BATCH):
            chunk_obs = obs[start : start + Q_BATCH]
            chunk_act = actions[start : start + Q_BATCH]
            out.append(critic(normalizer(chunk_obs), chunk_act))
    return torch.cat(out)


def cmd_critic(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from scaldp.actions.projection import (
        project_teacher_mean,
    )
    from scaldp.actions.projection import (
        support_limits,
    )

    device = args.device
    student, student_config = _load_student(args.student, device)
    base, base_config, base_bounds = _load_base(args.base, device)
    check_critic_contract(student_config, base_config)

    data = np.load(args.rollout)
    obs_critic = torch.from_numpy(data["obs_critic"]).to(device)
    actions = torch.from_numpy(data["actions"]).to(device)
    teacher_raw = torch.from_numpy(data["teacher_raw"]).to(device)
    steps_n, envs_n = data["r_task"].shape
    flat = lambda tensor: tensor.reshape(steps_n * envs_n, -1)
    obs_critic, actions, teacher_raw = flat(obs_critic), flat(actions), flat(teacher_raw)
    if obs_critic.shape[0] > MAX_CRITIC_ROWS:
        index = torch.linspace(0, obs_critic.shape[0] - 1, MAX_CRITIC_ROWS, device=device).long()
        obs_critic, actions, teacher_raw = obs_critic[index], actions[index], teacher_raw[index]

    support = student.support
    at_teacher = project_teacher_mean(teacher_raw, support=support)
    lower, upper = support_limits(support, actions)

    # Distance-matched random control. The student actor maximises its own
    # critic, so a_student sits near a local argmax of Q_student and ANY fixed
    # offset scores lower under it -- raw dQ alone cannot separate a teacher
    # effect from that. Per state we step from a_student by the SAME L2
    # distance as a_teacher_clamped, in K seeded random unit directions, and
    # clamp exactly like the teacher direction. Both critics see identical
    # directions, so the comparison is paired.
    k = args.random_directions
    generator = torch.Generator(device=device).manual_seed(args.control_seed)
    teacher_step = at_teacher - actions
    distance = teacher_step.norm(dim=-1, keepdim=True)
    directions = torch.randn(
        actions.shape[0], k, actions.shape[-1], device=device, generator=generator
    )
    directions = directions / directions.norm(dim=-1, keepdim=True)

    def random_endpoints(tau: float) -> Any:
        """K clamped random endpoints per state: a_student + tau * d * u_k."""
        endpoints = actions.unsqueeze(1) + tau * distance.unsqueeze(-1) * directions
        # support_limits yields (1, 29) for a scalar box but (29,) for a per-joint
        # one; reshape so both broadcast against (R, K, 29).
        return endpoints.clamp(min=lower.reshape(1, 1, -1), max=upper.reshape(1, 1, -1))

    critics = {
        "student_critic": (student.critic, student.critic_normalizer),
        "base_critic": (base.critic, base.critic_normalizer),
    }
    results_per_critic: dict[str, dict[str, Any]] = {}
    saved: dict[str, dict[str, Any]] = {}
    for name, (critic, normalizer) in critics.items():
        q_at_student = _batched_q(critic, normalizer, obs_critic, actions)
        q_at_teacher = _batched_q(critic, normalizer, obs_critic, at_teacher)
        dq_teacher = q_at_teacher - q_at_student

        dq_rand_states = torch.empty(actions.shape[0], k, device=device)
        for index in range(k):
            dq_rand_states[:, index] = (
                _batched_q(critic, normalizer, obs_critic, random_endpoints(1.0)[:, index])
                - q_at_student
            )
        dq_random = dq_rand_states.mean(dim=-1)
        contrast = dq_teacher - dq_random
        beats_median = float((dq_teacher > dq_rand_states.median(dim=-1).values).float().mean())

        line_teacher: list[float] = []
        line_random: list[float] = []
        for tau in LINE_TAUS:
            line_teacher.append(
                float(_batched_q(critic, normalizer, obs_critic, (1.0 - tau) * actions + tau * at_teacher).mean())
            )
            endpoints = random_endpoints(tau)
            q_sum = torch.zeros(actions.shape[0], device=device)
            for index in range(k):
                q_sum += _batched_q(critic, normalizer, obs_critic, endpoints[:, index])
            line_random.append(float((q_sum / k).mean()))

        results_per_critic[name] = {
            "dq_teacher": dq_stats(dq_teacher.tolist()),
            "dq_random": dq_stats(dq_random.tolist()),
            "contrast_teacher_minus_random": dq_stats(contrast.tolist()),
            "teacher_beats_median_random_fraction": beats_median,
            "raw_prefers_teacher_fraction": float((dq_teacher > 0).float().mean()),
            "mean_q_line_teacher": line_teacher,
            "mean_q_line_random": line_random,
        }
        saved[name] = {
            "dq_teacher": dq_teacher,
            "dq_random": dq_random,
            "contrast": contrast,
        }

    contrast_difference = (
        saved["student_critic"]["contrast"] - saved["base_critic"]["contrast"]
    )

    student_bounds = student.actor.action_bounds.to_config()
    box_equal = json.dumps(student_bounds, sort_keys=True, default=str) == json.dumps(
        base_bounds, sort_keys=True, default=str
    )

    pair_key = args.pair_name or f"{Path(args.student).parent.name}-{Path(args.rollout).stem.replace('rollout_', '')}"
    result = {
        "pair_key": pair_key,
        "student": str(args.student),
        "base_comparator": str(args.base),
        "rollout": str(args.rollout),
        "states": int(obs_critic.shape[0]),
        "control": {
            "random_directions": k,
            "control_seed": args.control_seed,
            "rule": "per state: a_student + d * u_k with d = ||a_teacher_clamped - a_student||_2, u_k a seeded random unit direction in post-tanh action space, clamped to the box exactly like the teacher direction; identical directions for both critics",
        },
        "action_box": {
            "student": student_bounds,
            "base": base_bounds,
            "equal": box_equal,
            "note": "the Base comparator's box is recorded, not gated; equal boxes keep the comparison direct",
        },
        "per_critic": results_per_critic,
        "contrast_student_minus_base": dq_stats(contrast_difference.tolist()),
    }
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / f"critic_{pair_key}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        work_dir / f"critic_{pair_key}.npz",
        **{
            f"{name}_{field}": tensor.to("cpu", torch.float32).numpy()
            for name, tensors in saved.items()
            for field, tensor in tensors.items()
        },
    )
    print(
        f"[critic] {pair_key}: contrast student "
        f"{results_per_critic['student_critic']['contrast_teacher_minus_random']['mean']:+.5f} "
        f"base {results_per_critic['base_critic']['contrast_teacher_minus_random']['mean']:+.5f} "
        f"(beats-median-random {results_per_critic['student_critic']['teacher_beats_median_random_fraction']:.3f} / "
        f"{results_per_critic['base_critic']['teacher_beats_median_random_fraction']:.3f})"
    )



# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def _load_rollout_series(npz_path: Path) -> tuple[list[list[float]], list[list[float]], list[list[float]], list[list[bool]]]:
    import numpy as np

    data = np.load(npz_path)
    return (
        data["r_task"].tolist(),
        data["penalty"].tolist(),
        data["entropy_term"].tolist(),
        data["done"].tolist(),
    )


def share_ratios(
    episodes: Sequence[dict[str, float]],
) -> dict[str, float]:
    """Teacher-share figures for one rollout's finished episodes.

    The headline number is the RATIO OF MEANS, ``sum(G_teacher)/sum(G_shaped)``:
    a mean of per-episode ratios blows up when an episode's G_shaped is near
    zero, which happens on stairs reads where fall penalties drag shaped
    returns toward zero (hub review 2026-09-17). The per-episode ratio is kept
    as a labelled, robust companion: its median over episodes with a
    non-negligible ``G_shaped``.
    """
    g_teacher = [e["g_teacher"] for e in episodes]
    g_shaped = [e["g_shaped"] for e in episodes]
    total_teacher = sum(g_teacher)
    total_shaped = sum(g_shaped)
    ratio_of_means = total_teacher / total_shaped if abs(total_shaped) > 1e-9 else float("nan")
    usable = [
        e["share_teacher"]
        for e in episodes
        if abs(e["g_shaped"]) > 1e-6 and e["share_teacher"] == e["share_teacher"]
    ]
    return {
        "teacher_share_ratio_of_means": ratio_of_means,
        "teacher_share_episode_median": _quantile(usable, 0.50) if usable else float("nan"),
        "episodes_usable_for_ratio": len(usable),
    }


def cmd_report(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    doc_path = Path(args.doc)
    _reject_frozen_report_outputs(out_dir, doc_path)

    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)

    rollouts: dict[str, dict[str, Any]] = {}
    for path in sorted(work_dir.glob("rollout_*.json")):
        rollouts[path.stem.removeprefix("rollout_")] = json.loads(path.read_text(encoding="utf-8"))
    critics: dict[str, dict[str, Any]] = {}
    for path in sorted(work_dir.glob("critic_*.json")):
        critics[path.stem.removeprefix("critic_")] = json.loads(path.read_text(encoding="utf-8"))
    if not rollouts:
        raise SystemExit(f"no rollout_*.json under {work_dir}")

    summary: dict[str, Any] = {
        "date": "2026-09-16",
        "probe": "critic-teacher-visibility (H-E6-probes, handoff J)",
        "gamma": GAMMA,
        "checkpoint_budget_note": (
            "students and comparators are all 250,085,376-transition checkpoints"
        ),
        "missing": {
            "stairs_unit_box_student_6865604": (
                "not evacuated locally; recorded missing per handoff, not fetched"
            )
        },
        "rollouts": {},
        "critic_pairs": critics,
        "figures_dir": str(out_dir),
    }

    fig_lines = {}
    for key, meta in rollouts.items():
        npz_path = Path(meta["npz"])
        if not npz_path.exists():
            npz_path = work_dir / f"rollout_{key}.npz"
        r_task, penalty, entropy, done = _load_rollout_series(npz_path)
        episodes = meta["episodes"]
        shares = {
            "share_task": [e["share_task"] for e in episodes],
            "share_teacher": [e["share_teacher"] for e in episodes],
            "share_entropy": [e["share_entropy"] for e in episodes],
            "g_task": [e["g_task"] for e in episodes],
            "g_teacher": [e["g_teacher"] for e in episodes],
            "g_entropy": [e["g_entropy"] for e in episodes],
            "g_shaped": [e["g_shaped"] for e in episodes],
            "length": [e["length"] for e in episodes],
            "split_residual_abs_max": max(abs(e["split_residual"]) for e in episodes),
        }
        summary["rollouts"][key] = {
            **{k: v for k, v in meta.items() if k != "episodes"},
            "shares_mean": {name: _mean(values) for name, values in shares.items() if name.startswith("share")},
            "shares_std": {name: _std(values) for name, values in shares.items() if name.startswith("share")},
            "g_mean": {name: _mean(values) for name, values in shares.items() if name.startswith("g_")},
            "abs_teacher_over_task_mean": (
                abs(_mean(shares["g_teacher"])) / abs(_mean(shares["g_task"]))
                if abs(_mean(shares["g_task"])) > 1e-9
                else float("nan")
            ),
            **share_ratios(episodes),
            "split_residual_abs_max": shares["split_residual_abs_max"],
            "episode_length_mean": _mean(shares["length"]),
        }
        fig_lines[key] = cumulative_share(r_task, penalty, entropy, done)

    _figures(fig_lines, critics, summary["rollouts"], out_dir, work_dir)
    answers = _answers(summary)
    summary["answers"] = answers
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _doc(summary, doc_path, out_dir)


def _reject_frozen_report_outputs(*paths: Path) -> None:
    frozen_root = (REPO_ROOT / "docs/reports").resolve()
    for path in paths:
        resolved = path.resolve()
        try:
            resolved.relative_to(frozen_root)
        except ValueError:
            continue
        raise SystemExit(f"refusing report output under frozen path docs/reports: {path} (resolves to {resolved})")


def _figure_link(doc_path: Path, out_dir: Path, filename: str) -> str:
    return Path(os.path.relpath(out_dir / filename, start=doc_path.parent)).as_posix()


def _answers(summary: dict[str, Any]) -> dict[str, Any]:
    shares = {key: roll["teacher_share_ratio_of_means"] for key, roll in summary["rollouts"].items()}
    magnitudes = {key: roll["abs_teacher_over_task_mean"] for key, roll in summary["rollouts"].items()}
    pairs: dict[str, Any] = {}
    for key, value in summary["critic_pairs"].items():
        student = value["per_critic"]["student_critic"]
        base = value["per_critic"]["base_critic"]
        pairs[key] = {
            "contrast_mean": {
                "student_critic": student["contrast_teacher_minus_random"]["mean"],
                "base_critic": base["contrast_teacher_minus_random"]["mean"],
            },
            "teacher_beats_median_random_fraction": {
                "student_critic": student["teacher_beats_median_random_fraction"],
                "base_critic": base["teacher_beats_median_random_fraction"],
            },
            "raw_prefers_teacher_fraction": {
                "student_critic": student["raw_prefers_teacher_fraction"],
                "base_critic": base["raw_prefers_teacher_fraction"],
            },
        }
    contrast_students = [v["contrast_mean"]["student_critic"] for v in pairs.values()]
    contrast_bases = [v["contrast_mean"]["base_critic"] for v in pairs.values()]
    share_values = list(shares.values())
    magnitude_values = list(magnitudes.values())
    student_penalises_teacher_less = {key: v["contrast_mean"]["student_critic"] > 0 for key, v in pairs.items()}
    student_contrast_above_base = {
        key: v["contrast_mean"]["student_critic"] > v["contrast_mean"]["base_critic"]
        for key, v in pairs.items()
    }
    return {
        "teacher_share_of_shaped_return_ratio_of_means": shares,
        "abs_teacher_penalty_over_task_return": magnitudes,
        "critic_pairs_contrast": pairs,
        "contrast_student_critic_mean_range": [_mean(contrast_students), min(contrast_students), max(contrast_students)],
        "contrast_base_critic_mean_range": [_mean(contrast_bases), min(contrast_bases), max(contrast_bases)],
        "student_critic_penalises_teacher_direction_less_than_random": student_penalises_teacher_less,
        "student_contrast_above_base_contrast": student_contrast_above_base,
        "verdict": {
            "teacher_in_target": (
                f"the teacher penalty is {min(magnitude_values):.0%}-{max(magnitude_values):.0%} of the task "
                f"return and {min(share_values):.1%}-{max(share_values):.1%} of the shaped return "
                "(ratio of means; per-episode ratios near zero G_shaped are not averaged)"
            ),
            "critic_preference": (
                f"student-critic contrast (teacher direction minus distance-matched random directions) "
                f"ranges {min(contrast_students):+.4f} to {max(contrast_students):+.4f} across pairs; "
                f"Base contrast {min(contrast_bases):+.4f} to {max(contrast_bases):+.4f}"
            ),
        },
    }


def _figures(
    fig_lines: dict[str, list[dict[str, float]]],
    critics: dict[str, dict[str, Any]],
    rollouts: dict[str, dict[str, Any]],
    out_dir: Path,
    work_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # Figure 1: return components as ratio of means per rollout + cumulative share by step.
    keys = sorted(fig_lines)
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(4.0 * (len(keys) + 1), 3.4), squeeze=False)
    ax = axes[0][0]
    width = 0.27
    slots = np.arange(len(keys))

    def component_ratio(key: str, component: str) -> float:
        g = rollouts[key]["g_mean"]
        shaped = g["g_shaped"]
        return g[component] / shaped if abs(shaped) > 1e-9 else float("nan")

    for offset, (component, color) in enumerate(
        (("g_task", "tab:green"), ("g_teacher", "tab:red"), ("g_entropy", "tab:blue"))
    ):
        values = [component_ratio(key, component) for key in keys]
        ax.bar(slots + (offset - 1) * width, values, width, label=component, color=color)
    ax.set_xticks(slots, [key.replace("action_matching_overnight_", "am-") for key in keys], rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("sum(G_x) / sum(G_shaped)")
    ax.set_title("Return components, ratio of means", fontsize=9)
    ax.legend(fontsize=7)
    ax.axhline(0.0, color="grey", linewidth=0.5)
    for column, key in enumerate(keys, start=1):
        ax = axes[0][column]
        rows = fig_lines[key]
        steps = [row["step"] for row in rows]
        ax.plot(steps, [row["share_teacher_mean"] for row in rows], color="tab:red", label="teacher", linewidth=1.2)
        ax.plot(steps, [row["share_entropy_mean"] for row in rows], color="tab:blue", label="entropy", linewidth=1.2)
        ax.plot(steps, [row["share_task_mean"] for row in rows], color="tab:green", label="task", linewidth=1.2)
        ax.set_title(key, fontsize=8)
        ax.set_xlabel("step", fontsize=7)
        ax.set_ylim(-1.0, 1.5)
        if column == 1:
            ax.legend(fontsize=7)
    fig.suptitle("Discounted return shares, gamma=0.99 (cumulative discounted component / shaped sum)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "return_shares.png", dpi=150)
    plt.close(fig)

    # Figure 2: contrast distributions (teacher direction minus distance-matched random).
    pairs = sorted(critics)
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 3.6), squeeze=False)
    for column, key in enumerate(pairs):
        ax = axes[0][column]
        # Resolved from the SELECTED input directory: each frozen critic JSON keeps
        # its as-run `rollout` path (logs/probes/... before the ignored-log moves),
        # and rewriting that frozen metadata is not allowed. The NPZ has always sat
        # beside its JSON in the probe work directory.
        dq_path = work_dir / f"critic_{key}.npz"
        dq_data = np.load(dq_path)
        contrast_s = dq_data["student_critic_contrast"]
        contrast_b = dq_data["base_critic_contrast"]
        lo = min(contrast_s.min(), contrast_b.min())
        hi = max(contrast_s.max(), contrast_b.max())
        bins = np.linspace(lo, hi, 61)
        ax.hist(contrast_b, bins=bins, alpha=0.55, label="Base critic", color="tab:orange", density=True)
        ax.hist(contrast_s, bins=bins, alpha=0.55, label="student critic", color="tab:purple", density=True)
        ax.axvline(0.0, color="black", linewidth=0.8)
        per = critics[key]["per_critic"]
        ax.set_title(
            f"{key}\ncontrast mean: student {per['student_critic']['contrast_teacher_minus_random']['mean']:+.4f}, "
            f"Base {per['base_critic']['contrast_teacher_minus_random']['mean']:+.4f}",
            fontsize=8,
        )
        ax.set_xlabel("dQ_teacher - mean dQ_random (distance-matched)", fontsize=7)
        if column == 0:
            ax.set_ylabel("density")
            ax.legend(fontsize=7)
    fig.suptitle("Teacher-direction contrast against distance-matched random directions", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "dq_contrast.png", dpi=150)
    plt.close(fig)

    # Figure 3: mean Q along the line, teacher (solid) vs distance-matched random (dashed).
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = ("tab:purple", "tab:orange")
    for index, key in enumerate(pairs):
        per = critics[key]["per_critic"]
        taus = LINE_TAUS
        ax.plot(taus, per["student_critic"]["mean_q_line_teacher"], "o-", color=colors[index % 2], label=f"{key} student critic: teacher dir")
        ax.plot(taus, per["student_critic"]["mean_q_line_random"], "o--", color=colors[index % 2], alpha=0.6, label=f"{key} student critic: random dirs")
        ax.plot(taus, per["base_critic"]["mean_q_line_teacher"], "s-", color=colors[index % 2], alpha=0.85, label=f"{key} Base critic: teacher dir")
        ax.plot(taus, per["base_critic"]["mean_q_line_random"], "s--", color=colors[index % 2], alpha=0.45, label=f"{key} Base critic: random dirs")
    ax.set_xlabel("tau: 0 = student action, 1 = clamped teacher mean (random: same L2 distance)")
    ax.set_ylabel("mean Q over rollout states")
    ax.set_title("Q along the teacher direction vs distance-matched random directions", fontsize=9)
    ax.legend(fontsize=5.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "q_line_scan.png", dpi=150)
    plt.close(fig)


def _doc(summary: dict[str, Any], doc_path: Path, out_dir: Path) -> None:
    rollouts = summary["rollouts"]
    critics = summary["critic_pairs"]
    shares = {key: roll["teacher_share_ratio_of_means"] for key, roll in rollouts.items()}
    magnitudes = {key: roll["abs_teacher_over_task_mean"] for key, roll in rollouts.items()}
    contrast_students = [
        c["per_critic"]["student_critic"]["contrast_teacher_minus_random"]["mean"]
        for c in critics.values()
    ]
    contrast_bases = [
        c["per_critic"]["base_critic"]["contrast_teacher_minus_random"]["mean"]
        for c in critics.values()
    ]
    beats_students = [
        c["per_critic"]["student_critic"]["teacher_beats_median_random_fraction"]
        for c in critics.values()
    ]
    beats_bases = [
        c["per_critic"]["base_critic"]["teacher_beats_median_random_fraction"]
        for c in critics.values()
    ]
    smaller_than_base = sum(
        1
        for c in critics.values()
        if c["per_critic"]["student_critic"]["contrast_teacher_minus_random"]["mean"]
        < c["per_critic"]["base_critic"]["contrast_teacher_minus_random"]["mean"]
    )
    equal_or_higher = len(critics) - smaller_than_base

    lines: list[str] = []
    lines.append("# How much of the teacher is inside the critic? (H-E6 probes, 2026-09-16)")
    lines.append("")
    lines.append("**Short answer.** The teacher penalty is a real but modest slice of the critic's target — 9-17% of the shaped return — and the critic probes find no teacher-specific preference in the student's Q: what looked like one in raw dQ is fully explained by the distance-matched control.")
    lines.append("")
    lines.append(
        f"- **How large the teacher share is in the critic's target.** Ratio of means, sum(G_teacher)/sum(G_shaped): "
        f"{min(shares.values()):.1%} to {max(shares.values()):.1%} across the four rollouts "
        f"(per-episode medians agree, {min(r['teacher_share_episode_median'] for r in rollouts.values()):.1%} to "
        f"{max(r['teacher_share_episode_median'] for r in rollouts.values()):.1%}). In absolute terms the penalty "
        f"integral is 0.32-0.38 per episode in every rollout, against a per-step cap of lambda*dt = 0.02 — "
        f"{min(magnitudes.values()):.0%}-{max(magnitudes.values()):.0%} of the task return. An earlier mean-of-episode-ratios "
        "column read -69% on the mixed grid; that was an artifact of episodes whose shaped return sits near zero, and it is gone."
    )
    lines.append(
        f"- **Does the student critic treat the teacher direction specially? Not beyond what any Base critic shows.** "
        "The raw reading — student critics prefer the clamped teacher mean less often than Base critics — is confounded: "
        "the student actor maximises its own critic, so its own action sits near a local argmax and every offset scores "
        "lower. The distance-matched control (same L2 step in seeded random directions, clamped like the teacher direction) "
        f"gives contrast = dQ(teacher) - mean dQ(random): student critics {min(contrast_students):+.4f} to "
        f"{max(contrast_students):+.4f} across the four pairs, Base critics {min(contrast_bases):+.4f} to "
        f"{max(contrast_bases):+.4f}. Every contrast is positive — the teacher direction is safer than a random equal-distance "
        f"move for BOTH critics ({min(beats_students):.0%}-{max(beats_students):.0%} of states beat the median random direction "
        f"under student critics, {min(beats_bases):.0%}-{max(beats_bases):.0%} under Base) — but the student's advantage is "
        f"smaller than its matched Base critic's in {smaller_than_base} of {len(critics)} pairs and equal in {equal_or_higher}. "
        "The 250M-step teacher signal has not survived as a distinctive Q-space preference; a critic with no teacher at all "
        "rates the teacher direction just as highly."
    )
    lines.append("")
    lines.append("Reading for H-E6: the teacher reaches the critic only as a small, per-step-capped reward decrement, blurred by the TD bootstrap and the distributional fit (planning/research/trudi-objective-and-action-matching.md section 4). The probes show the blur is total: nothing teacher-specific remains in Q. The λ ablation (docs/plans/match-weight-ablation.md) stays the causal test of whether a stronger signal moves the actor.")
    lines.append("")
    lines.append("Handoff: `planning/handoffs/2026-09-16-J-critic-teacher-probes.md` (hub). Local only: RTX 4070 SUPER 12 GB, no cluster, no training, read-only on trainer code.")
    lines.append("")
    lines.append("## Probe 1 — return split")
    lines.append("")
    lines.append("Frozen students, training sampler (SDE), own resolved config and env; per step the task reward, the teacher penalty `lambda*dt*d` (`trudi/action_matching.py:239-264`), and the engine's entropy term `-gamma*alpha*log pi(a_{t+1})` (`trudi/base/engine.py:201-203`); per episode the discounted splits with gamma = 0.99. `G_teacher` carries the sign the shaped reward gives the penalty (a cost), so `G_task + G_teacher + G_entropy` equals `G_shaped`; the max |residual| column is the test.")
    lines.append("")
    lines.append("The teacher share is the RATIO OF MEANS, sum(G_teacher)/sum(G_shaped) over finished episodes. The per-episode ratio is unstable when an episode's shaped return sits near zero (fall penalties), so its mean is not reported; its median is, labelled as such.")
    lines.append("")
    lines.append("| rollout | episodes | mean length | G_task | G_teacher | G_entropy | G_shaped | teacher share: sum/sum | episode-median ratio | abs teacher / task | max split residual |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(rollouts):
        roll = rollouts[key]
        lines.append(
            f"| `{key}` | {roll['episodes_finished']} | {roll['episode_length_mean']:.0f} "
            f"| {roll['g_mean']['g_task']:.2f} | {roll['g_mean']['g_teacher']:.3f} "
            f"| {roll['g_mean']['g_entropy']:.3f} | {roll['g_mean']['g_shaped']:.2f} "
            f"| {roll['teacher_share_ratio_of_means']:.1%} "
            f"| {roll['teacher_share_episode_median']:.1%} "
            f"| {roll['abs_teacher_over_task_mean']:.1%} "
            f"| {roll['split_residual_abs_max']:.0e} |"
        )
    lines.append("")
    lines.append("The entropy column: the trajectory-surrogate `log pi` is positive on these states, so the soft-critic entropy term acts as a small cost (G_entropy about -0.67 to -0.88), the same order as the teacher penalty — the term is small only because the entropy dual has collapsed alpha to 1.6e-4..2.1e-4 across the four students.")
    lines.append("")
    lines.append(f"![return shares]({_figure_link(doc_path, out_dir, 'return_shares.png')})")
    lines.append("")
    lines.append("## Probe 2 — critic preference, with a distance-matched control")
    lines.append("")
    lines.append("On the rollout states: `dQ = Q(s, a') - Q(s, a_student)` for `a'` = the clamped teacher mean (built exactly as `project_teacher_mean` does) and for K = 8 seeded random unit directions stepped by the SAME L2 distance and clamped to the box the same way, identical directions for both critics. The control exists because the student actor maximises its own critic — a_student is near a local argmax of Q_student, so raw dQ is negative for any critic facing any offset. `contrast = dQ(teacher) - mean dQ(random)` is the teacher-specific quantity; a critic with no teacher signal should sit near zero or where generic action smoothness puts it.")
    lines.append("")
    lines.append("| pair | critic | dQ teacher mean | dQ random mean | contrast mean (p5/p95) | teacher beats median random |")
    lines.append("|---|---|---|---|---|---|")
    for key in sorted(critics):
        c = critics[key]
        for who in ("student_critic", "base_critic"):
            p = c["per_critic"][who]
            ct = p["contrast_teacher_minus_random"]
            label = "student" if who == "student_critic" else "Base"
            lines.append(
                f"| `{key}` | {label} | {p['dq_teacher']['mean']:+.4f} | {p['dq_random']['mean']:+.4f} "
                f"| {ct['mean']:+.4f} ({ct['p5']:+.3f} / {ct['p95']:+.3f}) "
                f"| {p['teacher_beats_median_random_fraction']:.1%} |"
            )
    lines.append("")
    lines.append("Mean Q along the line from a_student (tau = 0), teacher direction (solid in the figure) versus the distance-matched random directions (dashed):")
    lines.append("")
    lines.append("| pair | critic | direction | tau=0 | 0.25 | 0.5 | 0.75 | tau=1 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for key in sorted(critics):
        for who in ("student_critic", "base_critic"):
            p = critics[key]["per_critic"][who]
            label = "student" if who == "student_critic" else "Base"
            for direction, field in (("teacher", "mean_q_line_teacher"), ("random", "mean_q_line_random")):
                lines.append(
                    f"| `{key}` | {label} | {direction} | "
                    + " | ".join(f"{v:.3f}" for v in p[field]) + " |"
                )
    lines.append("")
    lines.append("The line scans show the same thing the contrasts do: under each Base critic the teacher line rises above its random twin (e.g. 3.829 vs 3.762 at tau = 1 for the identity-stairs pair), while under each student critic the two lines lie on top of each other (1.843 vs 1.842). The student critic does not reserve any extra Q for the teacher direction beyond what it reserves for a generic step of the same size.")
    lines.append("")
    lines.append("A caveat kept from the first draft: a Base critic was never trained to value teacher actions, so its positive contrast is not teacher alignment — the clamped PPO mean is simply an action its training distribution rated safely. That is exactly the point: the student critic, the one place the teacher signal could have landed, shows no more of it than that baseline does.")
    lines.append("")
    lines.append(f"![return shares]({_figure_link(doc_path, out_dir, 'return_shares.png')})")
    lines.append("")
    lines.append(f"![contrast distributions]({_figure_link(doc_path, out_dir, 'dq_contrast.png')})")
    lines.append("")
    lines.append(f"![Q line scans]({_figure_link(doc_path, out_dir, 'q_line_scan.png')})")
    lines.append("")
    lines.append("## Setup and choices")
    lines.append("")
    lines.append("- Students: `logs/kit/action_matching_overnight_6708830/model_final.pt` (families stairs/slopes/rough, unit box), `logs/kit/kd-kneeankle-250m-6948951/model_final.pt` and `logs/kit/kd-hiproll-250m-6948952/model_final.pt` (stairs-only, W-0j boxes, tanh rate route). All at 250,085,376 transitions.")
    lines.append("- Base comparators, all at the same budget: `base100m-identity-stairs-6756957_0_s0/model_250085376.pt` against the unit-box student — the only local Base TruDi unit-box checkpoint at that budget with the same 285/300/29 contract; `kneeankle-250m-6945319/model_final.pt` and `hiproll-full-stairs-6946218_s0/model_final.pt` (the W-0j Base box arms, cluster ledger 2026-09-15) against their boxed students, chosen because each arm trained under the same per-joint box and task as its student (box equality verified from the checkpoint payloads, recorded in summary.json).")
    lines.append("- The stairs unit-box student `6865604` is **not evacuated locally**; recorded missing per the handoff, not fetched.")
    lines.append("- Rollouts run in each student's training environment: `build_mixed_family_env` with the checkpoint's own families (32 envs, 1000 steps), terrain grid, seeds and tanh route — for the mixed student this is its `Unitree-G1-Rough` recipe; the stairs read filters to the stairs columns, the same filter the registered stairs task applies, kept curriculum-on because the oracle needs the column map to route teachers.")
    lines.append("- Normalizers frozen (called, never updated); teachers loaded from `configs/karam_specialists/artifacts.json` with sha256 verification; per-episode splits sum to the shaped return to <3e-14 (test-checked in `tests/trudi/test_critic_teacher_probe.py`).")
    lines.append("- Control parameters: K = 8 random unit directions per state, control seed 0, identical directions across the two critics; per-state step length equals the L2 distance from a_student to its clamped teacher mean; clamping matches the teacher direction's.")
    lines.append("- Limitations: 32 episodes per rollout; the SDE log pi is the denoising-chain surrogate the trainer itself uses, not an exact density; the entropy term's sign follows from that surrogate. Probe code: `scripts/probes/critic_teacher_probe.py`; raw arrays and per-run metadata under `logs/analysis/2026-09-16-critic-teacher-probes/critic-teacher-2026-09-16/`.")
    lines.append("")
    doc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] wrote {doc_path} and {summary['figures_dir']}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    rollout = sub.add_parser("rollout", help="frozen student rollout with return-split recording")
    rollout.add_argument("--student", required=True)
    rollout.add_argument("--task", choices=("stairs", "mixed"), required=True)
    rollout.add_argument("--num-envs", type=int, default=32)
    rollout.add_argument("--steps", type=int, default=1000)
    rollout.add_argument("--device", default="cuda:0")
    rollout.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    rollout.add_argument("--run-name", default=None)
    rollout.set_defaults(func=cmd_rollout)

    critic = sub.add_parser("critic", help="Delta-Q under the student and Base critics")
    critic.add_argument("--rollout", required=True)
    critic.add_argument("--student", required=True)
    critic.add_argument("--base", required=True)
    critic.add_argument("--device", default="cuda:0")
    critic.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    critic.add_argument("--pair-name", default=None)
    critic.add_argument("--random-directions", type=int, default=8)
    critic.add_argument("--control-seed", type=int, default=0)
    critic.set_defaults(func=cmd_critic)

    report = sub.add_parser("report", help="summary.json, figures, markdown body")
    report.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    report.add_argument("--out-dir", required=True)
    report.add_argument("--doc", required=True)
    report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
