"""Frozen rollout; no loader, trainer, metric definitions or publication decisions."""

from __future__ import annotations
import math
from dataclasses import replace
from .interfaces import (
    Actor,
    ActorContext,
    EpisodeRecord,
    MetricSink,
    ResolvedTrial,
    RunOutcome,
    StepSnapshot,
    plan_batches,
)


def _terminal(snapshot: StepSnapshot, env_id: int) -> dict:
    if snapshot.phase != "post_physics_pre_reset":
        raise ValueError("terminal snapshot must precede reset")
    result = {}
    for key, vector in snapshot.values.items():
        item = vector[env_id]
        if hasattr(item, "item"):
            item = item.item()
        if item is not None and type(item) not in (str, bool, int, float):
            raise TypeError(
                "terminal facts must be scalar; camera frames are not retained"
            )
        if isinstance(item, float) and not math.isfinite(item):
            item = None
        result[key] = item
    return result


def run_cell(
    resolved_trial: ResolvedTrial, policy: Actor, metric_sink: MetricSink
) -> RunOutcome:
    """Return failed with retained partial records on runtime/sink/cleanup error.

    Sink.outcome is called after both runtime and actor cleanup. If that final
    persistence call fails, it propagates: a failed writer cannot certify a run.
    The caller must persist the resolved manifest before calling this function.
    """
    trial = resolved_trial
    cell, c = trial.cell, trial.cell.condition
    records = []
    error = None
    runtime = None
    try:
        # Import torch only for runtime inference context, never during preview.
        import torch

        with torch.inference_mode():
            if trial.batches != plan_batches(cell):
                raise ValueError("resolved batch plan mismatch")
            for batch in trial.batches:
                batch_index, offset, n = (
                    batch.batch_index,
                    batch.start_trial_id,
                    batch.num_envs,
                )
                runtime = trial.runtime_factory(n, batch.env_seed)
                if runtime.num_envs != n:
                    raise ValueError("runtime batch size mismatch")
                observation = runtime.reset(batch.env_seed)
                policy.reset(tuple(range(n)))
                metric_sink.begin(cell, batch_index, runtime.snapshot())
                active = set(range(n))
                returns = [0.0] * n
                lengths = [0] * n
                for _ in range(c.horizon_steps):
                    if not active:
                        break
                    if observation.env_ids != tuple(range(n)):
                        raise ValueError("observation env order mismatch")
                    ids = tuple(sorted(active))
                    requested = trial.policy.required_capabilities
                    available = runtime.actor_inputs(requested)
                    if set(requested) - set(available):
                        raise ValueError("runtime omitted required actor input")
                    context = ActorContext(
                        cell.id,
                        ids,
                        batch.actor_seed,
                        {k: available[k] for k in requested},
                    )
                    step = runtime.step(policy.act(observation, context))
                    if any(
                        len(v) != n
                        for v in (step.rewards, step.terminated, step.truncated)
                    ):
                        raise ValueError("step batch shape mismatch")
                    if step.snapshot.phase != "post_physics_pre_reset":
                        raise ValueError("snapshot phase mismatch")
                    reset_ids = step.reset_env_ids
                    if len(set(reset_ids)) != len(reset_ids) or any(
                        type(i) is not int or i < 0 or i >= n for i in reset_ids
                    ):
                        raise ValueError("invalid reset IDs")
                    end_ids = {
                        i for i in range(n) if step.terminated[i] or step.truncated[i]
                    }
                    if set(reset_ids) != end_ids:
                        raise ValueError("auto-reset must match end flags exactly")
                    # Includes finished environments which still auto-reset as peers run.
                    # Reset before the next act, so recurrent/history actors see new state.
                    if reset_ids:
                        policy.reset(reset_ids)
                    metric_sink.observe(step.snapshot, ids, 1 / c.control_hz)
                    for env_id in ids:
                        reward = float(step.rewards[env_id])
                        if not math.isfinite(reward):
                            raise ValueError("nonfinite task reward")
                        if (
                            type(step.terminated[env_id]) is not bool
                            or type(step.truncated[env_id]) is not bool
                        ):
                            raise ValueError("end flags must be bool")
                        returns[env_id] += reward
                        lengths[env_id] += 1
                        terminated, truncated = (
                            step.terminated[env_id],
                            step.truncated[env_id],
                        )
                        capped = lengths[env_id] == c.horizon_steps and not (
                            terminated or truncated
                        )
                        if terminated or truncated or capped:
                            record = EpisodeRecord(
                                cell.id,
                                offset + env_id,
                                batch_index,
                                env_id,
                                batch.env_seed,
                                batch.actor_seed,
                                returns[env_id],
                                lengths[env_id],
                                terminated,
                                truncated or capped,
                                capped,
                                _terminal(step.snapshot, env_id),
                                {},
                            )
                            record = replace(
                                record, metrics=dict(metric_sink.finish(env_id, record))
                            )
                            # Keep the completed fact even if append-only publication fails.
                            records.append(record)
                            metric_sink.episode(record)
                            active.remove(env_id)
                    observation = step.observations
                if active:
                    raise RuntimeError("incomplete trial population")
                closing, runtime = runtime, None
                closing.close()
        if len(records) != cell.episodes:
            raise RuntimeError("requested episode count mismatch")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        for owned in (runtime, policy):
            if owned is not None:
                try:
                    owned.close()
                except Exception as exc:
                    note = f"cleanup {type(exc).__name__}: {exc}"
                    error = note if error is None else error + "; " + note
    outcome = RunOutcome(
        cell.id,
        "failed" if error else "complete",
        cell.episodes,
        tuple(sorted(records, key=lambda r: r.trial_id)),
        trial.batches,
        error,
    )
    metric_sink.outcome(outcome)
    return outcome
