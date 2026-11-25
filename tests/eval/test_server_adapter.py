"""Labelled transport/runtime doubles, including actual DPClient wire encoding.

No HTTP server, LeRobot model, saved processors or simulator executes here.
"""

from dataclasses import replace
import json
import socket
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scaldp.eval.adapters.common import UnsupportedActor
from scaldp.eval.adapters.server import ServerActor, ServerTransportError
from scaldp.eval.interfaces import ActorContext, ObservationBatch, PolicyDescription
from scaldp.eval.runner import run_cell
from .test_core_runner import RuntimeDouble, SinkDouble
from . import test_core_runner


def server_trial(episodes=2, batch=1):
    # A labelled G1 collector interface double, NOT a registered suite factory.
    trial = test_core_runner.CoreRunnerTests().trial(
        lambda n, seed: RuntimeDouble(n), episodes=episodes, batch=batch
    )
    contract = {
        "protocol_version": 1,
        "depth_shape": [1, 58, 87],
        "state_dim": 98,
        "action_dim": 29,
        "n_obs_steps": 2,
        "horizon": 16,
        "n_action_steps": 8,
        "max_batch": 1,
        "session_semantics": "one simulator environment; POST /reset at every episode boundary",
    }
    processing = {
        "depth": "clip(d+0.5,0,1); optional uint8 roundtrip; repeat3",
        "state": "saved_preprocessor",
        "action": "saved_postprocessor; manager_input",
        "history": "select_action queue; reset every episode",
    }
    observation = {
        "profile": "depth",
        "schema_version": 1,
        "groups": {"actor": [98], "camera": [1, 58, 87]},
        "manager": {
            "actor": {"ordered_features": "collector98"},
            "camera": {"depth": "normalized"},
        },
        "sensors": [{"fields": {"name": "front_depth"}}],
    }
    action = {
        "dimension": 29,
        "representation": "manager_input",
        "joint_order": list(range(29)),
    }
    p = PolicyDescription(
        "server",
        "g1",
        "collector-source",
        "depth",
        observation,
        action,
        50,
        (),
        {"wire_contract": contract, "server_processing": processing},
        {"saved_processors": "verified by launch owner"},
        "server_select_action",
        {"source": "labelled double"},
    )
    cell = replace(trial.cell, condition=replace(trial.cell.condition, robot="g1"))
    return replace(
        trial, cell=cell, policy=p, observation=observation, action=action
    ), contract


class TransportDouble:
    def __init__(self, contract):
        self.contract = contract
        self.resets = 0
        self.closed = False
        self.groups = []

    def reset(self):
        self.resets += 1

    def __call__(self, groups):
        self.groups.append(groups)
        return torch.arange(29).reshape(1, 29).float()

    def close(self):
        self.closed = True


def observation():
    return ObservationBatch(
        {
            "actor": torch.arange(98).reshape(1, 98).float(),
            "camera": torch.linspace(-0.5, 0.5, 58 * 87).reshape(1, 1, 58, 87),
        },
        (0,),
    )


def context():
    return ActorContext("double", (0,), 0, {})


class ServerAdapterTests(unittest.TestCase):
    def actor(self, trial=None, contract=None):
        default_trial, default_contract = server_trial()
        trial = trial or default_trial
        contract = contract or default_contract
        client = TransportDouble(contract)
        actor = ServerActor(
            trial,
            trial.policy,
            server_url="http://double.invalid",
            timeout=3,
            client_factory=lambda *a, **k: client,
        )
        return actor, client

    def test_reset_preprocessing_and_action_order_are_unchanged(self):
        actor, client = self.actor()
        with self.assertRaises(ServerTransportError):
            actor.act(observation(), context())
        actor.reset((0,))
        obs = observation()
        act = actor.act(obs, context())
        self.assertEqual(client.resets, 1)
        self.assertTrue(torch.equal(client.groups[0]["camera"], obs.groups["camera"]))
        self.assertTrue(torch.equal(client.groups[0]["actor"], obs.groups["actor"]))
        self.assertEqual(act.tolist(), [list(range(29))])
        actor.reset((0,))
        self.assertEqual(client.resets, 2)
        actor.close()
        actor.close()
        self.assertTrue(client.closed)

    def test_refuses_batch_reset_even_if_transport_max_batch_is_larger(self):
        trial, contract = server_trial(batch=2)
        with self.assertRaisesRegex(UnsupportedActor, "batch_envs"):
            self.actor(trial, contract)
        trial, contract = server_trial()
        contract = {**contract, "max_batch": 8}
        trial = replace(
            trial,
            policy=replace(
                trial.policy,
                architecture={**trial.policy.architecture, "wire_contract": contract},
            ),
        )
        actor, _ = self.actor(trial, contract)
        with self.assertRaises(UnsupportedActor):
            actor.reset((0, 1))
        actor.reset(())
        actor.close()

    def test_navigation_plain_scan_and_stub_sampling_are_refused(self):
        trial, contract = server_trial()
        for protocol in ("navigation", "open_loop_replay", "plain_episode_v1"):
            bad = replace(
                trial,
                cell=replace(
                    trial.cell,
                    condition=replace(trial.cell.condition, protocol=protocol),
                ),
            )
            with self.assertRaises(UnsupportedActor):
                self.actor(bad, contract)
        with self.assertRaises(UnsupportedActor):
            self.actor(
                replace(
                    trial, policy=replace(trial.policy, sampler="deterministic_mean")
                ),
                contract,
            )
        from scaldp.eval.adapters import _construct

        for stub in ("dppo", "bc", "navigation", "lerobot_dp_server"):
            with self.assertRaises(UnsupportedActor):
                _construct(SimpleNamespace(loader=stub), "cpu")

    def test_wire_history_and_input_action_semantics_are_checked(self):
        trial, contract = server_trial()
        for modified in (
            {**contract, "state_dim": 45},
            {**contract, "n_obs_steps": 1},
            {**contract, "action_dim": 12},
            {**contract, "depth_shape": [1, 32, 32]},
            {**contract, "n_action_steps": None},
        ):
            client = TransportDouble(modified)
            with self.assertRaises(ValueError):
                ServerActor(
                    trial,
                    trial.policy,
                    server_url="http://double",
                    client_factory=lambda *a, **k: client,
                )
            self.assertTrue(client.closed)
        changed = replace(
            trial,
            policy=replace(
                trial.policy,
                action={**trial.action, "joint_order": list(reversed(range(29)))},
            ),
        )
        with self.assertRaisesRegex(ValueError, "ordered action"):
            self.actor(changed, contract)
        changed = replace(
            trial,
            policy=replace(
                trial.policy,
                architecture={**trial.policy.architecture, "server_processing": {}},
            ),
        )
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            self.actor(changed, contract)

    def test_act_and_reset_timeout_fail_attempt_and_cleanup(self):
        for operation in ("act", "reset"):
            actor, client = self.actor()
            actor.reset((0,))
            with patch.object(client, "reset", side_effect=socket.timeout("timeout")):
                if operation == "reset":
                    with self.assertRaises(ServerTransportError):
                        actor.reset((0,))
                else:
                    # Special methods resolve on the class, so patch that slot.
                    with patch.object(
                        TransportDouble,
                        "__call__",
                        side_effect=socket.timeout("timeout"),
                    ):
                        with self.assertRaises(ServerTransportError):
                            actor.act(observation(), context())
            with self.assertRaises(ServerTransportError):
                actor.act(observation(), context())
            actor.close()
            self.assertTrue(client.closed)

    def test_invalid_observation_and_action_are_refused(self):
        actor, client = self.actor()
        actor.reset((0,))
        with self.assertRaises(ValueError):
            actor.act(
                ObservationBatch(
                    {"actor": torch.zeros(1, 45), "camera": torch.zeros(1, 1, 58, 87)},
                    (0,),
                ),
                context(),
            )
        obs = observation()
        obs.groups["camera"][0, 0, 0, 0] = 0.6
        with self.assertRaisesRegex(ValueError, "normalization"):
            actor.act(obs, context())
        with patch.object(
            TransportDouble, "__call__", return_value=torch.full((1, 29), float("nan"))
        ):
            with self.assertRaisesRegex(ValueError, "action response"):
                actor.act(observation(), context())
        actor.close()

    def test_dpclient_real_wire_encoding_via_labelled_http_double(self):
        from scripts.dp_client import DPClient

        trial, contract = server_trial()

        class ResponseDouble:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def read(self):
                return json.dumps(contract).encode()

        posted = []

        def post(url, payload, timeout):
            posted.append((url, payload, timeout))
            if url.endswith("/reset"):
                return b""
            import numpy as np

            actions = np.arange(29, dtype="<f4")
            return struct.pack("<I", actions.nbytes) + actions.tobytes()

        with (
            patch(
                "scripts.dp_client.urllib.request.urlopen",
                return_value=ResponseDouble(),
            ),
            patch("scripts.dp_client._post", side_effect=post),
        ):
            actor = ServerActor(
                trial,
                trial.policy,
                server_url="http://double.invalid",
                timeout=2,
                client_factory=DPClient,
            )
            actor.reset((0,))
            actions = actor.act(observation(), context())
            actor.close()
        self.assertEqual(actions.tolist(), [list(range(29))])
        payload = posted[1][1]
        n, depth_bytes = struct.unpack_from("<II", payload, 0)
        self.assertEqual((n, depth_bytes), (1, 58 * 87 * 4))
        self.assertEqual(struct.unpack_from("<f", payload, 8)[0], -0.5)
        self.assertEqual(struct.unpack_from("<I", payload, 8 + depth_bytes)[0], 98 * 4)
        self.assertEqual(posted[1][2], 2)

    def test_cheap_runner_end_to_end_with_labelled_serial_doubles(self):
        trial, contract = server_trial(episodes=3)
        envs = []

        class ServerEnvDouble(RuntimeDouble):
            def reset(self, seed):
                return observation()

            def step(self, actions):
                result = super().step(actions)
                return replace(result, observations=observation())

        def factory(n, seed):
            env = ServerEnvDouble(n)
            envs.append(env)
            return env

        trial = replace(trial, runtime_factory=factory)
        actor, client = self.actor(trial, contract)
        sink = SinkDouble()
        outcome = run_cell(trial, actor, sink)
        self.assertEqual(outcome.state, "complete", outcome.error)
        self.assertEqual(len(outcome.records), 3)
        self.assertEqual(client.resets, 6)  # initial and terminal boundary per episode
        self.assertTrue(client.closed and all(env.closed for env in envs))

    def test_runner_retains_failed_server_attempt(self):
        trial, contract = server_trial(episodes=1)

        class ServerEnvDouble(RuntimeDouble):
            def reset(self, seed):
                return observation()

        env = ServerEnvDouble(1)
        trial = replace(trial, runtime_factory=lambda n, seed: env)
        actor, client = self.actor(trial, contract)
        with patch.object(
            TransportDouble,
            "__call__",
            side_effect=ConnectionError("transport double disconnect"),
        ):
            outcome = run_cell(trial, actor, SinkDouble())
        self.assertEqual(outcome.state, "failed")
        self.assertEqual(outcome.records, ())
        self.assertIn("ServerTransportError", outcome.error)
        self.assertTrue(client.closed and env.closed)

    def test_existing_server_depth_transform_matches_documented_quantization(self):
        import numpy as np
        from scripts.nav_stage1 import depth_to_policy_chw

        depth = np.zeros((1, 1, 58, 87), dtype=np.float32)
        depth[0, 0, 0, :3] = [-0.5, 0.0, 0.5]
        quantized = depth_to_policy_chw(depth, True)
        exact = depth_to_policy_chw(depth, False)
        self.assertEqual(quantized.shape, (1, 3, 58, 87))
        np.testing.assert_allclose(quantized[0, 0, 0, :3], [0.0, 127 / 255, 1.0])
        np.testing.assert_allclose(exact[0, 0, 0, :3], [0.0, 0.5, 1.0])
        np.testing.assert_equal(quantized[:, 0], quantized[:, 1])
        np.testing.assert_equal(quantized[:, 1], quantized[:, 2])
