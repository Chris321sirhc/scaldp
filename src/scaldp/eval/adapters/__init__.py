"""Frozen policy descriptions and EF1 actors. No trainer or simulator construction."""

from __future__ import annotations
from .common import admit
from scaldp.inference.adapters.common import FrozenActor
from scaldp.inference.contracts import UnsupportedActor
from scaldp.checkpoints.source import read_payload

SUPPORTED_LOADERS = frozenset(
    {
        "ppo_rsl_rl",
        "ppo_safe_rl",
        "ctrudi",
        "trudi_gaussian",
        "trudi_student",
        "go2_depth_ppo",
        "go2_depth_dagger",
        "go2_depth_trudi",
        "go2_depth_gaussian",
        "oracle_ppo",
        "go2_depth_privileged_ppo",
    }
)


def _construct(ref, device, *, accept_stripped=False):
    if ref.loader not in SUPPORTED_LOADERS:
        raise UnsupportedActor(
            f"{ref.loader}: no implemented producer loader (stub formats remain unsupported)"
        )
    if ref.loader == "go2_depth_privileged_ppo":
        from scaldp.inference.adapters.privileged import construct
    elif ref.loader == "oracle_ppo":
        from .oracle import construct
    elif ref.loader.startswith("go2_depth_") or ref.observation_profile == "depth":
        from scaldp.inference.adapters.depth import construct
    else:
        from scaldp.inference.adapters.flat import construct
    return construct(
        ref, None if ref.loader == "oracle_ppo" else read_payload(ref, accept_stripped=accept_stripped), device
    )


def describe_policy(ref, *, accept_stripped=False):
    """Verify pinned source/checkpoint and strictly reconstruct the CPU actor.

    Actor description is an honest real-load operation. Preview remains EF1's
    checkpoint-free declaration path. No target recipe enters this function.
    """
    described, _, _, _ = _construct(ref, "cpu", accept_stripped=accept_stripped)
    return described


def load_actor(ref, resolved_trial, device, *, accept_stripped=False):
    """Reverify bytes, reconstruct frozen inference modules, then admit target."""
    described, model, normalizer, predict = _construct(ref, device, accept_stripped=accept_stripped)
    admit(ref, resolved_trial, described)
    return FrozenActor(resolved_trial, model, predict, normalizer=normalizer)
