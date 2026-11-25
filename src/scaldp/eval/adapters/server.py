"""Serial locomotion adapter for the existing LeRobot HTTP bridge.

The caller owns launching/verifying the separate lerobot-dp image and its model
and saved processors. This adapter starts no process, imports no LeRobot stack,
and never turns a transport contract into checkpoint provenance. Legacy G1
collector DP (state98/action29) is not a native Go2 depth actor (state45/action12).
"""

from __future__ import annotations

import math
import socket
import urllib.error
from collections.abc import Mapping

import torch

from .common import UnsupportedActor
from ..protocols.native import actor_observation_signature
from ..resolve import verify_facts

SUPPORTED_PROTOCOLS = frozenset(
    {"native_stratified_v2", "terrain_subset_v1", "mixed_grid_v1"}
)


class ServerTransportError(RuntimeError):
    """Inference/reset failed; the runner must retain an incomplete attempt."""


def validate_server_target(trial, server_description):
    """Admit an independently verified server descriptor against the target.

    Wire dimensions alone never establish feature order, preprocessing or joint
    order. Source/artifact and server-process identity remain launch-owner inputs.
    """
    if trial.cell.condition.protocol not in SUPPORTED_PROTOCOLS:
        raise UnsupportedActor(
            "server adapter supports locomotion rollout only; navigation/open-loop/plain episodes require their legacy route"
        )
    if trial.cell.condition.batch_envs != 1 or any(
        b.num_envs != 1 for b in trial.batches
    ):
        raise UnsupportedActor(
            "server action queue has no per-env reset; batch_envs must be 1"
        )
    p = trial.policy
    if p != server_description:
        raise ValueError("server descriptor differs from admitted policy")
    if p.required_capabilities:
        raise UnsupportedActor("server bridge cannot consume privileged oracle inputs")
    if (
        p.robot != trial.cell.condition.robot
        or p.control_hz != trial.cell.condition.control_hz
    ):
        raise ValueError("server robot/control rate mismatch")
    if p.sampler != "server_select_action":
        raise UnsupportedActor(
            "server sampling belongs to saved DiffusionPolicy; use server_select_action"
        )
    verify_facts(
        p.observation,
        actor_observation_signature(trial.observation),
        "server actor observation",
    )
    verify_facts(p.action, trial.action, "server ordered action execution")
    if set(p.observation["groups"]) != {"actor", "camera"}:
        raise UnsupportedActor(
            "server requires explicit state and depth groups; native scan is unsupported"
        )
    if p.action["representation"] != "manager_input":
        raise UnsupportedActor(
            "server action must already use ordered manager_input coordinates"
        )
    processing = p.architecture.get("server_processing")
    expected_processing = {
        "depth": "clip(d+0.5,0,1); optional uint8 roundtrip; repeat3",
        "state": "saved_preprocessor",
        "action": "saved_postprocessor; manager_input",
        "history": "select_action queue; reset every episode",
    }
    verify_facts(processing, expected_processing, "server preprocessing/history")
    return expected_processing


class ServerActor:
    """One exclusive server session; no asynchronous vectorized reset support.

    Pass normalized camera depth unchanged. DPClient handles float32 wire encoding;
    dp_policy_server applies clip(d+0.5), optional uint8 quantization, RGB repeat,
    saved input processors, select_action history and saved output processors.
    No action clipping, scaling or reordering occurs on this side.
    """

    def __init__(
        self,
        trial,
        server_description,
        *,
        server_url,
        timeout=120.0,
        client_factory=None,
    ):
        self.processing = validate_server_target(trial, server_description)
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("server timeout must be finite and positive")
        if not isinstance(server_url, str) or not server_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError("explicit server URL required")
        self.trial = trial
        self.closed, self.ready, self.failed = False, False, False
        self.client = None
        self.state_shape = tuple(server_description.observation["groups"]["actor"])
        self.camera_shape = tuple(server_description.observation["groups"]["camera"])
        self.action_dim = server_description.action["dimension"]
        if (
            len(self.state_shape) != 1
            or len(self.camera_shape) != 3
            or self.camera_shape[0] != 1
        ):
            raise UnsupportedActor(
                "server requires vector state and single-channel CHW normalized depth"
            )
        if client_factory is None:
            from scaldp.serving.dp_client import DPClient

            client_factory = DPClient
        try:
            self.client = self._call(
                "connect",
                lambda: client_factory(
                    server_url,
                    device=trial.runtime_options.device,
                    timeout=float(timeout),
                    depth_key="camera",
                    state_key="actor",
                    expected_state_dim=self.state_shape[0],
                    expected_action_dim=self.action_dim,
                ),
            )
            contract = self.client.contract
            if (
                contract.get("protocol_version") != 1
                or tuple(contract.get("depth_shape", ())) != self.camera_shape
                or contract.get("state_dim") != self.state_shape[0]
                or contract.get("action_dim") != self.action_dim
            ):
                raise ValueError(
                    "server wire contract differs from verified descriptor"
                )
            # Even max_batch>1 has one shared action queue. Never infer per-env
            # reset support from a larger transport batch limit.
            for key in ("n_obs_steps", "horizon", "n_action_steps"):
                if type(contract.get(key)) is not int or contract[key] <= 0:
                    raise ValueError("server history contract missing or invalid")
            verify_facts(
                contract,
                server_description.architecture["wire_contract"],
                "server wire/history contract",
            )
        except BaseException:
            self.close()
            raise

    def _call(self, operation, action):
        try:
            return action()
        except (TimeoutError, socket.timeout, OSError, urllib.error.URLError) as error:
            self.failed = True
            self.ready = False
            raise ServerTransportError(
                f"server {operation} failed: {type(error).__name__}: {error}"
            ) from error

    def reset(self, env_ids):
        if self.closed or self.failed:
            raise ServerTransportError("server session closed or failed")
        if env_ids == ():
            return
        if env_ids != (0,):
            raise UnsupportedActor(
                "server reset supports only the complete serial env (0,)"
            )
        self._call("reset", self.client.reset)
        self.ready = True

    def act(self, observation_batch, context):
        if self.closed or self.failed or not self.ready:
            raise ServerTransportError("server episode must reset before inference")
        if observation_batch.env_ids != (0,) or context.active_env_ids != (0,):
            raise UnsupportedActor(
                "server supports one active env, no vectorized history"
            )
        groups = observation_batch.groups
        for key, shape in (("actor", self.state_shape), ("camera", self.camera_shape)):
            value = groups.get(key)
            if (
                not torch.is_tensor(value)
                or tuple(value.shape) != (1, *shape)
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"invalid server {key} observation")
        if torch.any(groups["camera"] < -0.5) or torch.any(groups["camera"] > 0.5):
            raise ValueError(
                "server depth must use collect-env normalization [-0.5, 0.5]"
            )
        try:
            actions = self._call("act", lambda: self.client(dict(groups)))
            if (
                not torch.is_tensor(actions)
                or tuple(actions.shape) != (1, self.action_dim)
                or not torch.isfinite(actions).all()
            ):
                raise ValueError("invalid server action response")
        except Exception:
            self.failed, self.ready = True, False
            raise
        return actions

    def close(self):
        if self.closed:
            return
        self.closed, self.ready = True, False
        if self.client is not None:
            # DPClient owns no persistent socket or subprocess. A custom
            # transport may own resources; close those without killing a server.
            close = getattr(self.client, "close", None)
            if close is not None:
                close()
