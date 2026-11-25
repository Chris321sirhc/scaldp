"""Managed inference for the stamped Go2 PPO actor over clean critic inputs."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

from .common import (
    UnsupportedActor,
    description,
    freeze_module,
    plain_recipe,
    read_source,
    validate_normalizer_state,
)
from .flat import _ppo_normalizer_eps

TASKS = {
    "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
    "Unitree-Go2-Rough-G1Cmd-Depth-Privileged",
}


from scaldp.inference.adapters.privileged import construct
