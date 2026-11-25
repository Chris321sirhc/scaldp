"""Managed target admission and compatibility exports for extracted source helpers."""

from __future__ import annotations
from scaldp.eval.protocols.native import actor_observation_signature
from scaldp.eval.resolve import verify_facts


def admit(ref, trial, described):
    if trial.cell.policy != ref or trial.policy != described:
        raise ValueError("loaded actor differs from the resolved policy")
    if (
        described.robot != trial.cell.condition.robot
        or described.control_hz != trial.cell.condition.control_hz
    ):
        raise ValueError("target robot/rate mismatch")
    target_observation = actor_observation_signature(trial.observation)
    for name in described.observation["groups"]:
        source_terms = described.observation["manager"][name]["fields"]["terms"]
        target_terms = target_observation["manager"][name]["fields"]["terms"]
        if tuple(source_terms) != tuple(target_terms):
            raise ValueError("target actor feature order mismatch: " + name)
    verify_facts(described.observation, target_observation, "target actor observation")
    verify_facts(described.action, trial.action, "target actor action")


from scaldp.checkpoints.source import (
    verify_file,
    read_payload,
    read_source,
    plain_recipe,
    validate_dimensions,
    validate_normalizer_state,
)
from scaldp.inference.contracts import UnsupportedActor, description
from scaldp.inference.adapters.native import source_recipe
from scaldp.inference.adapters.common import freeze_module, FrozenActor
