"""Scope: Single actor constructor dispatch shared by train and evaluation; composes
specs.py and existing actor constructors, with no inheritance.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: ActorSpec dimensions define returned actor batches.
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: Only actor constructor consumes RNG; imports/spec decoding draw nothing.
Gradients: Returns an attached trainable actor; caller owns freeze/reference/device.
State identity: No wrapper modules; unchanged constructors and parameter order.
Configuration: Explicit versioned spec only; no task/schema/config resolution.
"""

from __future__ import annotations
from scaldp.policies.specs import ActorSpec


def build_actor(spec: ActorSpec):
    """Construct exactly one actor in historical registration and RNG order."""
    options = spec.constructor_options()
    if spec.kind == "gaussian":
        from torch import nn
        from scaldp.policies.gaussian import GaussianActor

        options["activation"] = {"silu": nn.SiLU, "gelu": nn.GELU}[
            options.pop("activation_name")
        ]
        return GaussianActor(
            spec.observation_dim, spec.action_dim, spec.width, spec.layers, **options
        )
    from scaldp.policies.diffusion import DiffusionActor

    return DiffusionActor(
        spec.observation_dim,
        spec.action_dim,
        spec.steps,
        spec.initial_std,
        spec.width,
        spec.layers,
        **options,
    )


__all__ = ["build_actor"]
