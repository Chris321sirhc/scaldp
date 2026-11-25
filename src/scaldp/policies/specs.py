"""Scope: Frozen versioned actor constructor recipes and historical defaults.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: Integer widths and dimensions; camera tuple optional.
Dtype/device: Stdlib metadata only; construction and device transfer belong to callers.
RNG: No torch import or RNG draws.
Gradients: No tensors constructed; constructor options copied on decode/access.
State identity: Specs add no actor state and do not replace checkpoint contract validation.
Configuration: Versions 1/2 legacy, 3 reverse, 4 forward, 5 Gaussian/depth; explicit kind.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from scaldp.actions.bounds import ActionBounds
import copy


@dataclass(frozen=True)
class ActorSpec:
    """Typed constructor recipe; no live trainer/config references."""

    version: int
    kind: Literal["diffusion", "gaussian"]
    observation_dim: int
    action_dim: int
    steps: int
    initial_std: float
    width: int
    layers: int
    entropy_start: float = 0.01
    kl_start: float = 0.01
    entropy_target_mult: float = 4.0
    dt_base: float = 0.125
    dt_factors: tuple[float, ...] = (
        0.99984472,
        0.95769808,
        0.84703368,
        0.68443608,
        0.49427304,
        0.30504320,
        0.14510544,
        0.03842864,
    )
    friction_init: float = 1.0
    action_bounds: float | Mapping[str, object] | ActionBounds = 1.0
    score_activation: str = "silu"
    time_embedding: str = "sinusoidal"
    score_output_clip: float | None = None
    eta_max_fraction: float | None = None
    eta_min: float | None = None
    camera_shape: tuple[int, int, int] | None = None
    window: object | None = None
    depth_encoder: str = "conv_elu_gap_v1"
    legacy: bool = False
    legacy_duals: bool = True
    activation_name: str = "gelu"

    def __post_init__(self):
        if self.version not in (1, 2, 3, 4, 5):
            raise ValueError(f"unsupported actor spec version {self.version}")
        if self.kind not in ("diffusion", "gaussian"):
            raise ValueError(f"unsupported actor kind {self.kind!r}")
        object.__setattr__(self, "action_bounds", copy.deepcopy(self.action_bounds))

    def constructor_options(self):
        common = dict(
            entropy_start=self.entropy_start,
            kl_start=self.kl_start,
            entropy_target_mult=self.entropy_target_mult,
        )
        if self.kind == "gaussian":
            return dict(
                common,
                activation_name=self.activation_name,
                action_bounds=copy.deepcopy(self.action_bounds),
                camera_shape=self.camera_shape,
                **(
                    {"depth_encoder": self.depth_encoder}
                    if self.camera_shape is not None
                    else {}
                ),
            )
        if self.version in (1, 2):
            return dict(common, legacy=True, legacy_duals=self.legacy_duals)
        return dict(
            common,
            dt_base=self.dt_base,
            dt_factors=self.dt_factors,
            friction_init=self.friction_init,
            action_bounds=copy.deepcopy(self.action_bounds),
            score_activation=self.score_activation,
            time_embedding=self.time_embedding,
            score_output_clip=self.score_output_clip,
            eta_max_fraction=self.eta_max_fraction,
            eta_min=self.eta_min,
            camera_shape=self.camera_shape,
            window=self.window,
            depth_encoder=self.depth_encoder,
        )


def decode_actor_spec(
    contract,
    network,
    diffusion,
    *,
    kind="diffusion",
    camera_shape=None,
    version=3,
    legacy_duals=True,
    window=None,
    encoder="conv_elu_gap_v1",
):
    """Decode historical defaults without drawing RNG or consulting live YAML."""
    k, n, d = contract, network, diffusion
    if kind == "gaussian":
        activation = str(n.get("score_activation", "gelu"))
        if activation not in {"silu", "gelu"}:
            raise ValueError(f"unknown activation {activation!r}")
        if camera_shape is not None and encoder == "conv_elu_gap_v1":
            raise ValueError(
                "the Gaussian depth actor requires network.depth_encoder: php_small_v1"
            )
        if window is not None:
            raise ValueError("the Gaussian student actor takes no history window")
        options = dict(
            entropy_start=float(d.get("entropy_start", 0.01)),
            kl_start=float(d.get("kl_start", 0.01)),
            entropy_target_mult=float(d.get("entropy_target_mult", 4.0)),
            activation_name=activation,
            action_bounds=d.get("action_bounds", 1.0),
        )
    elif version in (1, 2):
        options = dict(
            entropy_start=float(d.get("entropy_start", 0.01)),
            kl_start=float(d.get("kl_start", 0.01)),
            entropy_target_mult=float(d.get("entropy_target_mult", 4.0)),
            legacy=True,
            legacy_duals=legacy_duals,
        )
    else:
        options = dict(
            entropy_start=float(d.get("entropy_start", 0.01)),
            kl_start=float(d.get("kl_start", 0.01)),
            entropy_target_mult=float(d.get("entropy_target_mult", 4.0)),
            dt_base=float(d.get("dt_base", 0.125)),
            dt_factors=tuple(
                d.get(
                    "dt_factors",
                    (
                        0.99984472,
                        0.95769808,
                        0.84703368,
                        0.68443608,
                        0.49427304,
                        0.30504320,
                        0.14510544,
                        0.03842864,
                    ),
                )
            ),
            friction_init=float(d.get("friction", 1.0)),
            action_bounds=d.get("action_bounds", 1.0),
            score_activation=str(n.get("score_activation", "silu")),
            time_embedding=str(n.get("time_embedding", "sinusoidal")),
            score_output_clip=n.get("score_output_clip"),
            eta_max_fraction=d.get("eta_max_fraction"),
            eta_min=d.get("eta_min"),
            camera_shape=camera_shape,
        )
    return ActorSpec(
        version,
        kind,
        k["actor_observation_dim"],
        k["action_dim"],
        d["steps"],
        d["initial_std"],
        n["actor_width"],
        n["actor_layers"],
        **{
            **options,
            "camera_shape": camera_shape,
            "window": window,
            "depth_encoder": encoder,
        },
    )


def actor_spec_from_checkpoint(payload):
    """Decode a previously contract-validated checkpoint; retain explicit version."""
    c = payload["resolved_config"]
    k, n, d = c["contract"], c["network"], c["diffusion"]
    version = payload.get("format_version", 1)
    kind = (
        "gaussian" if payload.get("profile") == "gaussian_reverse_base" else "diffusion"
    )
    from scaldp.observations.specs import parse_observation_block
    from scaldp.observations.window_buffer import resolve_window_layout

    from scaldp.observations.inputs import actor_camera_shape

    encoder = n.get("depth_encoder", "conv_elu_gap_v1")
    spec = (
        parse_observation_block(c, control_hz=int(k["control_frequency_hz"]))
        if "observations" in c
        else None
    )
    window, _, _ = resolve_window_layout(spec, encoder=encoder)
    return decode_actor_spec(
        k,
        n,
        d,
        kind=kind,
        version=version,
        window=window,
        encoder=encoder,
        camera_shape=actor_camera_shape(c),
        legacy_duals=all(
            key in payload["actor"] for key in ("log_temperature", "log_lagrangian")
        ),
    )


__all__ = ["ActorSpec", "decode_actor_spec", "actor_spec_from_checkpoint"]
