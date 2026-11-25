"""Scope: Compile history stamps and compare resume contracts.
Non-goals: No policy construction, evaluator admission or checkpoint decoding.
Shapes: Scalar window metadata only.
Dtype/device: No tensor changes.
RNG: No draws.
Gradients: No graph operations.
State identity: Exact four-field privfb history stamps.
Configuration: Optional observations block and task control frequency.
"""

from __future__ import annotations
from collections.abc import Mapping


def history_resume_guard(checkpoint_config, current_config):
    """Refuse a resume whose history contract changed (privfb PF3).

    The actor's input width and state_dict depend on the window, so continuing
    across a history edit would silently corrupt the policy. Run identity
    already refuses the resolved-config drift; this is the explicit load-time
    backstop with the precise message.
    """
    before, after = history_stamp(checkpoint_config), history_stamp(current_config)
    if before != after:
        raise ValueError(
            f"resume refuses a history change: checkpoint stamp {before!r} != requested {after!r}"
        )


def history_stamp(config):
    """The history contract a config trains under, or None when there is none.

    Compiled from the optional observations block against the task's control
    rate: ``{'history_steps', 'history_stride', 'temporal', 'history_storage'}``.
    A config whose window is inert (every history disabled at one frame,
    temporal ``none``) stamps ``None`` like a pre-privfb config.
    """
    if not isinstance(config, Mapping) or "observations" not in config:
        return None
    from scaldp.observations.specs import parse_observation_block
    from scaldp.observations.window_buffer import resolve_window_layout

    spec = parse_observation_block(
        config, control_hz=int(config["contract"]["control_frequency_hz"])
    )
    layout, n, stride = resolve_window_layout(spec)
    if layout is None:
        return None
    return {
        "history_steps": n,
        "history_stride": stride,
        "history_storage": layout.history_storage,
        "temporal": layout.temporal,
    }


__all__ = ["history_stamp", "history_resume_guard"]
