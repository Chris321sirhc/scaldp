"""Explicit CPU doubles; these tests do not execute an mjlab simulator or actor."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import torch
from scaldp.eval.interfaces import (
    ObservationBatch,
    PolicyDescription,
    ResolvedTrial,
    StepResult,
    StepSnapshot,
    RuntimeOptions,
    plan_batches,
)
from scaldp.eval.runner import run_cell
from scaldp.eval.spec import expand_cells, load_spec, load_suite
from .test_core_spec import write_pair


class RuntimeDouble:
    def __init__(self, n, fail_at=None, no_ends=False):
        self.num_envs = n
        self.step_count = 0
        self.closed = False
        self.fail_at = fail_at
        self.no_ends = no_ends

    def reset(self, seed):
        return ObservationBatch(
            {"actor": torch.zeros(self.num_envs, 1)}, tuple(range(self.num_envs))
        )

    def snapshot(self):
        return StepSnapshot({"position": [0.0] * self.num_envs})

    def step(self, actions):
        assert not torch.is_grad_enabled()
        self.step_count += 1
        if self.step_count == self.fail_at:
            raise RuntimeError("double failure")
        n = self.num_envs
        # Env zero ends every step, even while a slow peer is still running.
        ended = tuple(
            not self.no_ends and (i == 0 or self.step_count == 3) for i in range(n)
        )
        raw = ObservationBatch({"actor": torch.full((n, 1), -999.0)}, tuple(range(n)))
        return StepResult(
            raw,
            tuple([1.0] * n),
            ended,
            tuple([False] * n),
            tuple(i for i, end in enumerate(ended) if end),
            StepSnapshot({"position": [float(self.step_count)] * n}),
        )

    def actor_inputs(self, required_capabilities):
        return {}

    def close(self):
        self.closed = True


class ActorDouble:
    def __init__(self):
        self.resets = []
        self.closed = False
        self.active = []
        self.seeds = []

    def reset(self, env_ids):
        self.resets.append(env_ids)

    def act(self, obs, ctx):
        self.active.append(ctx.active_env_ids)
        self.seeds.append(ctx.actor_seed)
        return torch.zeros(len(obs.env_ids), 1)

    def close(self):
        self.closed = True


class SinkDouble:
    def __init__(self):
        self.records = []
        self.active = []
        self.starts = []
        self.final = None

    def begin(self, cell, batch_index, initial):
        self.starts.append(initial)

    def observe(self, snapshot, active_env_ids, step_dt):
        self.active.append(active_env_ids)

    def finish(self, env_id, record):
        return {"double_metric": record.steps}

    def episode(self, record):
        self.records.append(record)

    def outcome(self, outcome):
        self.final = outcome


class CoreRunnerTests(unittest.TestCase):
    def trial(self, factory, episodes=2, batch=2, horizon=5):
        with tempfile.TemporaryDirectory() as td:
            spec = load_spec(write_pair(td))
            cell = expand_cells(spec, load_suite(spec.suite.path))[0]
        cell = replace(
            cell,
            condition=replace(cell.condition, batch_envs=batch, horizon_steps=horizon),
            episodes=episodes,
        )
        p = PolicyDescription(
            cell.policy.id,
            "go2",
            "source-task",
            cell.policy.observation_profile,
            {},
            {},
            50,
            (),
            {},
            {},
            "deterministic_mean",
            {},
        )
        return ResolvedTrial(
            cell,
            p,
            spec.runtime,
            {},
            {},
            {},
            (),
            {},
            RuntimeOptions(),
            plan_batches(cell),
            factory,
        )

    def test_async_autoreset_terminal_capture_masking_no_phantom(self):
        env = RuntimeDouble(2)
        actor = ActorDouble()
        sink = SinkDouble()
        out = run_cell(self.trial(lambda n, seed: env), actor, sink)
        self.assertEqual(out.state, "complete")
        self.assertEqual(len(out.records), 2)
        self.assertEqual(
            [(r.steps, r.task_return, r.terminal["position"]) for r in out.records],
            [(1, 1.0, 1.0), (3, 3.0, 3.0)],
        )
        self.assertEqual(sink.active, [(0, 1), (1,), (1,)])
        self.assertEqual(actor.resets, [(0, 1), (0,), (0,), (0, 1)])
        self.assertTrue(env.closed and actor.closed)
        self.assertEqual(sink.final, out)

    def test_exact_count_with_final_small_batch(self):
        envs = []
        seeds = []

        def factory(n, seed):
            env = RuntimeDouble(n)
            envs.append(env)
            seeds.append(seed)
            return env

        out = run_cell(self.trial(factory, episodes=5), ActorDouble(), SinkDouble())
        self.assertEqual(out.state, "complete")
        self.assertEqual([e.num_envs for e in envs], [2, 2, 1])
        self.assertEqual([r.trial_id for r in out.records], list(range(5)))
        self.assertTrue(all(e.closed for e in envs))
        self.assertEqual(seeds, [0, 1, 2])
        self.assertEqual([r.env_seed for r in out.records], [0, 0, 1, 1, 2])
        self.assertEqual([b.actor_seed for b in out.batches], [0, 1, 2])
        again = run_cell(self.trial(factory, episodes=5), ActorDouble(), SinkDouble())
        self.assertEqual(out, again)

    def test_partial_failure_preserves_population_and_closes(self):
        env = RuntimeDouble(2, fail_at=2)
        actor = ActorDouble()
        sink = SinkDouble()
        out = run_cell(self.trial(lambda n, seed: env), actor, sink)
        self.assertEqual((out.state, out.requested, len(out.records)), ("failed", 2, 1))
        self.assertIn("double failure", out.error)
        self.assertTrue(env.closed and actor.closed)

    def test_horizon_censoring_keeps_termination_distinct(self):
        env = RuntimeDouble(2, no_ends=True)
        out = run_cell(
            self.trial(lambda n, seed: env, horizon=2), ActorDouble(), SinkDouble()
        )
        self.assertEqual(out.state, "complete")
        self.assertTrue(
            all(
                r.truncated and r.horizon_censored and not r.terminated and r.steps == 2
                for r in out.records
            )
        )

    def test_truncation_is_preserved(self):
        class Truncated(RuntimeDouble):
            def step(self, actions):
                r = super().step(actions)
                return replace(
                    r,
                    terminated=(False, False),
                    truncated=(True, True),
                    reset_env_ids=(0, 1),
                )

        out = run_cell(
            self.trial(lambda n, seed: Truncated(n)), ActorDouble(), SinkDouble()
        )
        self.assertEqual(out.state, "complete")
        self.assertTrue(
            all(
                r.truncated and not r.terminated and not r.horizon_censored
                for r in out.records
            )
        )

    def test_actor_and_sink_exceptions_cleanup(self):
        class BadActor(ActorDouble):
            def act(self, obs, ctx):
                raise ValueError("actor failure")

        class BadSink(SinkDouble):
            def episode(self, record):
                raise ValueError("writer failure")

        for actor, sink, completed in [
            (BadActor(), SinkDouble(), 0),
            (ActorDouble(), BadSink(), 1),
        ]:
            env = RuntimeDouble(2)
            out = run_cell(self.trial(lambda n, seed: env), actor, sink)
            self.assertEqual(out.state, "failed")
            self.assertEqual(len(out.records), completed)
            self.assertTrue(env.closed and actor.closed)

    def test_close_failure_invalidates_completeness(self):
        class BadClose(RuntimeDouble):
            def close(self):
                self.closed = True
                raise RuntimeError("close failed")

        env = BadClose(2)
        actor = ActorDouble()
        out = run_cell(self.trial(lambda n, seed: env), actor, SinkDouble())
        self.assertEqual((out.state, len(out.records)), ("failed", 2))
        self.assertTrue(actor.closed)

    def test_invalid_reset_and_snapshot_refused(self):
        for change in (
            {"reset_env_ids": ()},
            {"snapshot": StepSnapshot({}, "post_reset")},
        ):

            class BadStep(RuntimeDouble):
                def step(self, actions):
                    return replace(super().step(actions), **change)

            env = BadStep(2)
            actor = ActorDouble()
            out = run_cell(self.trial(lambda n, seed: env), actor, SinkDouble())
            self.assertEqual(out.state, "failed")
            self.assertTrue(env.closed and actor.closed)

    def test_requested_oracle_context_only_student_never_receives_labels(self):
        class PrivilegedRuntime(RuntimeDouble):
            def actor_inputs(self, names):
                # Deliberate extra fields: runner must filter them out.
                return {
                    "oracle_labels": torch.tensor([0, 1]),
                    "teacher_actions": "must not leak",
                }

        class CheckingActor(ActorDouble):
            def __init__(self, expected):
                super().__init__()
                self.expected = expected

            def act(self, obs, ctx):
                self.asserted = set(ctx.capabilities) == self.expected
                if not self.asserted:
                    raise AssertionError("privileged context leaked or omitted")
                return super().act(obs, ctx)

        for names in ((), ("oracle_labels",)):
            trial = self.trial(lambda n, seed: PrivilegedRuntime(n))
            trial = replace(
                trial,
                policy=replace(trial.policy, required_capabilities=names),
                capabilities=names,
            )
            actor = CheckingActor(set(names))
            result = run_cell(trial, actor, SinkDouble())
            self.assertEqual(result.state, "complete")
            self.assertTrue(actor.asserted)

    def test_missing_required_input_fails_and_closes(self):
        env = RuntimeDouble(2)
        actor = ActorDouble()
        trial = self.trial(lambda n, seed: env)
        trial = replace(
            trial,
            policy=replace(trial.policy, required_capabilities=("oracle_labels",)),
        )
        out = run_cell(trial, actor, SinkDouble())
        self.assertEqual(out.state, "failed")
        self.assertIn("required actor input", out.error)
        self.assertTrue(env.closed and actor.closed)
