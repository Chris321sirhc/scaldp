"""Scope: Per-joint bounds resolution and unchanged robot XML derivations.
Non-goals: No policy sampling; original derivations follow below.

Per-joint action bounds for the TruDi actor (W-0g).

The actor squashes with ``a = b + c * tanh(x)``, following
``safe_rl/safe_rl/modules/actor.py:276-284`` (the ``b``/``c`` construction), ``:304``
(the map) and ``:312`` (the ``-sum_j log c_j`` Jacobian term).  The supervisor built
that capability and never configured it; nothing in ``safe_rl`` constructs
``StochasticActor`` with ``action_low``/``action_high``, so we are the first users and
have no run of his to validate against.

``b = 0, c = 1`` is what every run to date trained under and it stays exact: multiplying
a finite float by 1.0 and adding 0.0 changes no bit, so the identity case is
bit-identical rather than merely close, and ``sum_j log c_j`` is exactly ``0.0``.

Three rules build ``b``/``c``.  Which one runs is Chris's call (W-0g section 4); this
module implements all three and prefers none.

``unit``
    ``b = 0``, ``c = 1``.  Today's box, and the control arm.
``rom``
    The soft range of motion in action units, measured from ``q0`` in each direction:
    ``c = (up + down) / 2``, ``b = (up - down) / 2``, so the box is ``[-down, +up]``.
``rom_capped``
    ``rom`` with ``up`` and ``down`` each clamped at ``cap`` action units *before*
    ``b``/``c`` are formed, which caps peak demand at ``25 * cap`` percent of the
    actuator's effort limit.
``ctrlrange``
    The hard MJCF range extended by ``headroom`` action units on each side, default
    4.0 -- mjlab's own informational ctrlrange, the point past which force is clamped
    regardless of position. See the block comment in `derive_bounds`.

``rom`` is the inner bound of that family and ``ctrlrange`` the outer one: the first
asks the policy to stay inside the penalised soft range, the second lets it reach every
setpoint that still buys torque. `rom_capped` sits between them at a chosen `cap`.

An **action unit** is one ``G1_ACTION_SCALE[j]`` of joint travel: the environment
applies ``target = q0 + G1_ACTION_SCALE * a`` (``mjlab/envs/mdp/actions/actions.py:148``
and ``:204``, ``use_default_offset=True``) with no clamp against the joint limits
anywhere in that chain.  Soft limits are ``mean +- 0.5 * range * factor``
(``mjlab/entity/entity.py:617-621``) at ``soft_joint_pos_limit_factor = 0.9``.

Joint ORDER is load-bearing.  A permuted bounds vector trains a different robot and
nothing downstream would notice, so every entry point here either takes the caller's
order and validates it or refuses.
Shapes: Scalar or A-wide box mappings to immutable ActionBounds.
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: No torch RNG; XML and scalar math only.
Gradients: No learning graph.
State identity: Bounds buffers remain actor-owned and nonpersistent.
Configuration: unit/rom/rom_capped/ctrlrange and explicit robot joint order.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from scaldp.resources import native_root


def _robot_xml(robot):
    return _native_xml_path(native_root(), robot)


@lru_cache(maxsize=32)
def _native_xml_path(root, robot):
    return root / f"src/assets/robots/unitree_{robot}/xmls/{robot}.xml"


def __getattr__(name):
    if name in ("_G1_XML", "_GO2_XML"):
        return _robot_xml("g1" if name == "_G1_XML" else "go2")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


ACTION_BOUNDS_RULES = ("unit", "rom", "rom_capped", "ctrlrange")

# Headroom in action units for the `ctrlrange` rule. Not a chosen number: mjlab's own
# informational ctrlrange extends each joint range by `effort_limit / stiffness`
# (`mjlab/utils/spec.py:183-196`), and `G1_ACTION_SCALE = 0.25 * effort_limit /
# stiffness`, so that delta is exactly 4.0 action units on every joint.
DEFAULT_CTRLRANGE_HEADROOM = 4.0

DEFAULT_ACTION_BOUNDS = 1.0

G1_ACTION_DIM = 29

# `g1_constants.py:271`.
G1_SOFT_JOINT_POS_LIMIT_FACTOR = 0.9

# `g1_constants.py:302`, the default of SCALDP_ACTION_TORQUE_FRACTION. The environment
# variable is a declared W-0d C2 experiment parameter; `g1_action_scale` reads the live
# value so a swept run derives bounds against the scale it actually trains under.
G1_ACTION_TORQUE_FRACTION = 0.25


# --------------------------------------------------------------------------------
# G1 reference data
# --------------------------------------------------------------------------------
#
# Joint ranges and joint order are parsed from the MJCF itself, so they are read, not
# copied. The actuator and keyframe tables below ARE copies of
# `unitree_rl_mjlab/src/assets/robots/unitree_g1/g1_constants.py`, because importing
# that module pulls in mjlab and mujoco and the bounds arithmetic has to be testable
# without a simulator. `verify_g1_reference()` closes the loop: it imports the real
# constants and refuses on any divergence. Call it wherever mjlab is present -- the
# runner does, before training starts.

# `g1_constants.py:150` -- 10 Hz.
_NATURAL_FREQ = 10 * 2.0 * 3.1415926535

# (rotor inertias, gear ratios) per motor, `g1_constants.py:45-99`.
_MOTORS = {
    "5020": ((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + (46 / 18), 1 + (56 / 16))),
    "7520_14": ((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + (48 / 22))),
    "7520_22": ((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5)),
    "4010": ((0.068e-4, 0.0, 0.0), (1, 5, 5)),
}

# (joint patterns, motor, effort limit [Nm], actuator multiplicity).
# `g1_constants.py:136-188`. The waist pitch/roll and ankle groups are 4-bar linkages
# driven by two 5020s each, which doubles both the effort limit and the stiffness --
# so their action scale equals the single-5020 group's.
_ACTUATOR_GROUPS = (
    (
        (
            ".*_elbow_joint",
            ".*_shoulder_pitch_joint",
            ".*_shoulder_roll_joint",
            ".*_shoulder_yaw_joint",
            ".*_wrist_roll_joint",
        ),
        "5020",
        25.0,
        1,
    ),
    ((".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"), "7520_14", 88.0, 1),
    ((".*_hip_roll_joint", ".*_knee_joint"), "7520_22", 139.0, 1),
    ((".*_wrist_pitch_joint", ".*_wrist_yaw_joint"), "4010", 5.0, 1),
    (("waist_pitch_joint", "waist_roll_joint"), "5020", 25.0, 2),
    ((".*_ankle_pitch_joint", ".*_ankle_roll_joint"), "5020", 25.0, 2),
)

# `HOME_KEYFRAME.joint_pos`, `g1_constants.py:194-206`. Unlisted joints resolve to 0.0,
# which is what `resolve_expr(..., default=0.0)` does at `mjlab/entity/entity.py:592`.
_HOME_KEYFRAME_JOINT_POS = {
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.35,
    ".*_elbow_joint": 0.87,
    "left_shoulder_roll_joint": 0.18,
    "right_shoulder_roll_joint": -0.18,
}


def _reflected_inertia_two_stage(
    rotor: tuple[float, float, float], gears: tuple[float, float, float]
) -> float:
    """`mjlab.utils.actuator.reflected_inertia_from_two_stage_planetary`."""
    if gears[0] != 1:
        raise ValueError("two-stage planetary reflection assumes a unit first stage")
    return rotor[0] * (gears[1] * gears[2]) ** 2 + rotor[1] * gears[2] ** 2 + rotor[2]


def _expand_patterns(
    patterns: Mapping[str, float], joint_names: Sequence[str], default: float | None
) -> dict[str, float]:
    """Resolve a regex-keyed table onto exact joint names, refusing ambiguity.

    mjlab matches these with `re.fullmatch`. A joint that two patterns claim would take
    whichever came last in dict order, which is a silent way to get the wrong scale.
    """
    resolved: dict[str, float] = {}
    for name in joint_names:
        hits = [
            value for pattern, value in patterns.items() if re.fullmatch(pattern, name)
        ]
        if len(hits) > 1:
            raise ValueError(
                f"joint {name!r} matches {len(hits)} patterns; the table is ambiguous"
            )
        if hits:
            resolved[name] = float(hits[0])
        elif default is not None:
            resolved[name] = float(default)
        else:
            raise ValueError(f"joint {name!r} matches no pattern in the table")
    return resolved


def _ranged_joint_table(
    xml_path: Path, expected_dim: int, robot_label: str
) -> tuple[tuple[str, float, float], ...]:
    """The actuated joints as ``(name, lower, upper)`` in MJCF document order.

    That order is the action vector's order: mjlab filters `Entity.joint_names` --
    MuJoCo model order, i.e. document order -- and keeps it
    (`mjlab/entity/entity.py:468-471`, `find_joints_by_actuator_names`). The free joint
    carries no range and is not an element named ``joint``, so it drops out here.
    """
    root = ElementTree.parse(xml_path).getroot()
    joints: list[tuple[str, float, float]] = []
    for element in root.iter("joint"):
        name = element.get("name")
        limits = element.get("range")
        if name is None or limits is None:
            continue
        lower, upper = (float(item) for item in limits.split())
        joints.append((name, lower, upper))
    if len(joints) != expected_dim:
        raise ValueError(
            f"expected {expected_dim} ranged joints in the {robot_label} MJCF, found {len(joints)}"
        )
    return tuple(joints)


def g1_joint_table(
    xml_path: Path | None = None,
) -> tuple[tuple[str, float, float], ...]:
    """The 29 actuated joints as ``(name, lower, upper)`` in MJCF document order."""
    return _ranged_joint_table(xml_path or _robot_xml("g1"), G1_ACTION_DIM, "G1")


def g1_joint_order(xml_path: Path | None = None) -> tuple[str, ...]:
    return tuple(name for name, _, _ in g1_joint_table(xml_path))


def g1_action_scale(
    joint_names: Sequence[str], torque_fraction: float | None = None
) -> dict[str, float]:
    """``G1_ACTION_SCALE`` -- ``fraction * effort_limit / stiffness`` per joint."""
    if torque_fraction is None:
        torque_fraction = _live_torque_fraction()
    patterns: dict[str, float] = {}
    for group_patterns, motor, effort_limit, multiplicity in _ACTUATOR_GROUPS:
        rotor, gears = _MOTORS[motor]
        stiffness = (
            _reflected_inertia_two_stage(rotor, gears) * multiplicity * _NATURAL_FREQ**2
        )
        for pattern in group_patterns:
            patterns[pattern] = (
                torque_fraction * (effort_limit * multiplicity) / stiffness
            )
    return _expand_patterns(patterns, joint_names, default=None)


def g1_default_joint_pos(joint_names: Sequence[str]) -> dict[str, float]:
    return _expand_patterns(_HOME_KEYFRAME_JOINT_POS, joint_names, default=0.0)


def _live_torque_fraction() -> float:
    import os

    return float(
        os.environ.get("SCALDP_ACTION_TORQUE_FRACTION", G1_ACTION_TORQUE_FRACTION)
    )


def verify_g1_reference() -> None:
    """Refuse if the copied actuator/keyframe tables have drifted from the submodule.

    Imports `g1_constants`, so it needs mjlab and mujoco. Wherever the derivation runs
    for real -- a training launch -- both are present, and this is the check that keeps
    the copies above honest.
    """
    from src.assets.robots.unitree_g1.g1_constants import (  # type: ignore[import-not-found]
        G1_ACTION_SCALE,
        G1_ARTICULATION,
        HOME_KEYFRAME,
    )

    joint_names = g1_joint_order()
    factor = float(G1_ARTICULATION.soft_joint_pos_limit_factor)
    if factor != G1_SOFT_JOINT_POS_LIMIT_FACTOR:
        raise ValueError(
            f"soft_joint_pos_limit_factor drifted: submodule {factor}, "
            f"trudi.action_bounds {G1_SOFT_JOINT_POS_LIMIT_FACTOR}"
        )
    upstream_scale = _expand_patterns(G1_ACTION_SCALE, joint_names, default=None)
    ours = g1_action_scale(joint_names)
    for name in joint_names:
        if not math.isclose(
            upstream_scale[name], ours[name], rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError(
                f"G1_ACTION_SCALE drifted on {name}: submodule {upstream_scale[name]!r}, "
                f"trudi.action_bounds {ours[name]!r}"
            )
    upstream_q0 = _expand_patterns(
        dict(HOME_KEYFRAME.joint_pos or {}), joint_names, default=0.0
    )
    ours_q0 = g1_default_joint_pos(joint_names)
    for name in joint_names:
        if upstream_q0[name] != ours_q0[name]:
            raise ValueError(
                f"HOME_KEYFRAME q0 drifted on {name}: submodule {upstream_q0[name]!r}, "
                f"trudi.action_bounds {ours_q0[name]!r}"
            )


# --------------------------------------------------------------------------------
# Go2 reference data (H-E32)
# --------------------------------------------------------------------------------
#
# The same contract as the G1 block above: joint ranges and joint order are parsed
# from the MJCF, while the actuator and keyframe tables are copies of
# `unitree_rl_mjlab/src/assets/robots/unitree_go2/go2_constants.py` so the derivation
# is testable without a simulator. `verify_go2_reference()` closes the loop.
#
# Go2's action scale is NOT a torque fraction. `make_velocity_env_cfg` sets
# `JointPositionActionCfg(scale=0.25)` ("Override per-robot") and the Go2 configs do
# not override it, so every joint moves `0.25 rad` per action unit -- which makes
# mjlab's `effort/stiffness` ctrlrange delta a different number of action units per
# actuator group (4.7 hip/thigh, 4.5 calf), unlike G1's uniform 4.0.

GO2_ACTION_DIM = 12

GO2_ACTION_SCALE = 0.25

GO2_SOFT_JOINT_POS_LIMIT_FACTOR = 0.9


# `go2_constants.py:42-65` -- (joint patterns, effort limit [Nm], stiffness [Nm/rad]).
_GO2_ACTUATOR_GROUPS = (
    ((".*hip_.*",), 23.5, 20.0),
    ((".*thigh_.*",), 23.5, 20.0),
    ((".*calf_.*",), 45.0, 40.0),
)

# `INIT_STATE.joint_pos`, `go2_constants.py:72-77`. Unlisted joints resolve to 0.0.
_GO2_HOME_KEYFRAME_JOINT_POS = {
    ".*thigh_joint": 0.9,
    ".*calf_joint": -1.8,
    ".*R_hip_joint": 0.1,
    ".*L_hip_joint": -0.1,
}


def go2_joint_table(
    xml_path: Path | None = None,
) -> tuple[tuple[str, float, float], ...]:
    """The 12 actuated joints as ``(name, lower, upper)`` in MJCF document order."""
    return _ranged_joint_table(xml_path or _robot_xml("go2"), GO2_ACTION_DIM, "Go2")


def go2_joint_order(xml_path: Path | None = None) -> tuple[str, ...]:
    return tuple(name for name, _, _ in go2_joint_table(xml_path))


def go2_action_scale(joint_names: Sequence[str]) -> dict[str, float]:
    """The Go2 env's action scale: a flat 0.25 rad per action unit on every joint."""
    return {name: GO2_ACTION_SCALE for name in joint_names}


def go2_default_joint_pos(joint_names: Sequence[str]) -> dict[str, float]:
    return _expand_patterns(_GO2_HOME_KEYFRAME_JOINT_POS, joint_names, default=0.0)


def go2_ctrlrange_headroom(joint_names: Sequence[str]) -> dict[str, float]:
    """mjlab's ``effort/stiffness`` ctrlrange delta per joint, in Go2 action units."""
    patterns: dict[str, float] = {}
    for group_patterns, effort_limit, stiffness in _GO2_ACTUATOR_GROUPS:
        for pattern in group_patterns:
            patterns[pattern] = (effort_limit / stiffness) / GO2_ACTION_SCALE
    return _expand_patterns(patterns, joint_names, default=None)


def verify_go2_reference() -> None:
    """Refuse if the copied actuator/keyframe tables have drifted from the submodule.

    Imports `go2_constants` and the velocity env config, so it needs mjlab and mujoco;
    call it wherever those are present.
    """
    from src.assets.robots.unitree_go2 import go2_constants  # type: ignore[import-not-found]
    from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg  # type: ignore[import-not-found]

    joint_names = go2_joint_order()
    factor = float(go2_constants.GO2_ARTICULATION.soft_joint_pos_limit_factor)
    if factor != GO2_SOFT_JOINT_POS_LIMIT_FACTOR:
        raise ValueError(
            f"soft_joint_pos_limit_factor drifted: submodule {factor}, "
            f"trudi.action_bounds {GO2_SOFT_JOINT_POS_LIMIT_FACTOR}"
        )
    live_actuators = {
        ".*hip_.*": go2_constants.GO2_ACTUATOR_HIP,
        ".*thigh_.*": go2_constants.GO2_ACTUATOR_THIGH,
        ".*calf_.*": go2_constants.GO2_ACTUATOR_CALF,
    }
    for group_patterns, effort_limit, stiffness in _GO2_ACTUATOR_GROUPS:
        for pattern in group_patterns:
            live = live_actuators[pattern]
            if (
                float(live.effort_limit) != effort_limit
                or float(live.stiffness) != stiffness
            ):
                raise ValueError(
                    f"Go2 actuator {pattern!r} drifted: submodule effort {live.effort_limit} "
                    f"stiffness {live.stiffness}, trudi.action_bounds {effort_limit}/{stiffness}"
                )
    upstream_q0 = _expand_patterns(
        dict(go2_constants.INIT_STATE.joint_pos or {}), joint_names, default=0.0
    )
    ours_q0 = go2_default_joint_pos(joint_names)
    for name in joint_names:
        if upstream_q0[name] != ours_q0[name]:
            raise ValueError(
                f"INIT_STATE q0 drifted on {name}: submodule {upstream_q0[name]!r}, "
                f"trudi.action_bounds {ours_q0[name]!r}"
            )
    action = make_velocity_env_cfg().actions["joint_pos"]
    if isinstance(action.scale, Mapping):
        live_scale = _expand_patterns(dict(action.scale), joint_names, default=None)
        ours_scale = go2_action_scale(joint_names)
        for name in joint_names:
            if live_scale[name] != ours_scale[name]:
                raise ValueError(
                    f"Go2 action scale drifted on {name}: submodule {live_scale[name]!r}, "
                    f"trudi.action_bounds {ours_scale[name]!r}"
                )
    elif float(action.scale) != GO2_ACTION_SCALE:
        raise ValueError(
            f"Go2 action scale drifted: submodule {action.scale!r}, "
            f"trudi.action_bounds {GO2_ACTION_SCALE!r}"
        )


# --------------------------------------------------------------------------------
# The bounds themselves
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionBounds:
    """Resolved ``a = b + c * tanh(x)`` coefficients for one action vector."""

    b: tuple[float, ...]
    c: tuple[float, ...]
    joint_names: tuple[str, ...] | None = None
    scalar: float | None = None
    rule: str | None = None
    cap: float | None = None
    headroom: float | Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if len(self.b) != len(self.c):
            raise ValueError(
                f"action bounds b/c length mismatch: {len(self.b)} vs {len(self.c)}"
            )
        if not self.c:
            raise ValueError("action bounds must cover at least one coordinate")
        for index, (offset, half_width) in enumerate(zip(self.b, self.c, strict=True)):
            if not math.isfinite(offset):
                raise ValueError(
                    f"action_bounds b[{index}] must be finite, got {offset!r}"
                )
            if not (math.isfinite(half_width) and half_width > 0.0):
                raise ValueError(
                    f"action_bounds c[{index}] must be finite and positive, got {half_width!r}"
                )
        if self.joint_names is not None and len(self.joint_names) != len(self.c):
            raise ValueError(
                "action bounds joint names and coefficients disagree in length"
            )

    @property
    def action_dim(self) -> int:
        return len(self.c)

    @property
    def is_uniform(self) -> bool:
        """A single scalar ``s``: ``b = 0``, ``c = s``. The pre-W-0g shape."""
        return self.scalar is not None

    @property
    def is_identity(self) -> bool:
        return all(offset == 0.0 for offset in self.b) and all(
            half == 1.0 for half in self.c
        )

    @property
    def log_det(self) -> float:
        """``sum_j log c_j``, the constant the squash Jacobian gains.

        `math.fsum` rather than a running sum so the uniform case agrees to the bit
        with the scalar path's `action_dim * math.log(s)`: both are then the correctly
        rounded value of the exact real sum. At ``c = 1`` every term is ``log 1.0 ==
        0.0`` and the total is exactly ``0.0``.
        """
        return math.fsum(math.log(half_width) for half_width in self.c)

    @property
    def lower(self) -> tuple[float, ...]:
        return tuple(offset - half for offset, half in zip(self.b, self.c, strict=True))

    @property
    def upper(self) -> tuple[float, ...]:
        return tuple(offset + half for offset, half in zip(self.b, self.c, strict=True))

    def to_config(self) -> float | dict[str, Any]:
        """The `diffusion.action_bounds` value that reconstructs this.

        A uniform bound serialises as the bare float it has always been, so a resumed
        or evaluated pre-W-0g checkpoint round-trips byte for byte. A per-joint bound
        serialises its explicit vectors; ``rule``/``cap`` ride along as provenance and
        are NOT re-derived on load, which keeps evaluation free of the mjlab import.
        """
        if self.is_uniform:
            return float(self.scalar)  # type: ignore[arg-type]
        payload: dict[str, Any] = {"b": list(self.b), "c": list(self.c)}
        if self.joint_names is not None:
            payload["joints"] = list(self.joint_names)
        if self.rule is not None:
            payload["rule"] = self.rule
        if self.cap is not None:
            payload["cap"] = self.cap
        if self.headroom is not None:
            payload["headroom"] = self.headroom
        return payload


def uniform_bounds(scalar: float, action_dim: int) -> ActionBounds:
    value = float(scalar)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"action_bounds must be finite and positive, got {scalar!r}")
    return ActionBounds(
        b=(0.0,) * action_dim,
        c=(value,) * action_dim,
        scalar=value,
        rule="unit" if value == 1.0 else None,
    )


def derive_bounds(
    rule: str,
    *,
    joint_names: Sequence[str],
    joint_limits: Mapping[str, tuple[float, float]],
    default_joint_pos: Mapping[str, float],
    action_scale: Mapping[str, float],
    soft_factor: float = G1_SOFT_JOINT_POS_LIMIT_FACTOR,
    cap: float | None = None,
    headroom: float | Mapping[str, float] | None = None,
) -> ActionBounds:
    """Build ``b``/``c`` in ``joint_names`` order. Everything is keyed by exact name.

    The caller owns the order; a missing key refuses rather than defaults, because a
    silently defaulted joint is exactly the failure this is meant to prevent.
    ``headroom`` is either the same number of action units past every joint's hard stop
    (G1: exactly 4.0, see below) or a per-joint mapping of that number (Go2: the reach
    past the stop is the same ``effort/stiffness`` radians for every joint in an
    actuator group, but a different number of action units, because its action scale is
    a flat 0.25 rad/unit rather than ``0.25 * effort/stiffness``).
    """
    if rule not in ACTION_BOUNDS_RULES:
        raise ValueError(
            f"unknown action bounds rule {rule!r}; expected one of {ACTION_BOUNDS_RULES}"
        )
    names = tuple(joint_names)
    if not names:
        raise ValueError("action bounds derivation needs at least one joint")
    if len(set(names)) != len(names):
        raise ValueError("action bounds derivation needs distinct joint names")
    if rule != "rom_capped" and cap is not None:
        raise ValueError(f"the `{rule}` rule takes no cap")
    if rule != "ctrlrange" and headroom is not None:
        raise ValueError(f"the `{rule}` rule takes no headroom")
    if rule == "unit":
        return ActionBounds(
            b=(0.0,) * len(names),
            c=(1.0,) * len(names),
            joint_names=names,
            scalar=1.0,
            rule="unit",
        )
    if rule == "rom_capped":
        if cap is None:
            raise ValueError("the `rom_capped` rule requires a cap in action units")
        cap = float(cap)
        if not (math.isfinite(cap) and cap > 0.0):
            raise ValueError(
                f"action bounds cap must be finite and positive, got {cap!r}"
            )
    resolved_headroom: Mapping[str, float] | float | None = None
    if rule == "ctrlrange":
        if headroom is None:
            resolved_headroom = DEFAULT_CTRLRANGE_HEADROOM
        elif isinstance(headroom, Mapping):
            missing = [name for name in names if name not in headroom]
            if missing:
                raise ValueError(f"headroom has no entry for joint {missing[0]!r}")
            for name in names:
                value = float(headroom[name])
                if not (math.isfinite(value) and value > 0.0):
                    raise ValueError(
                        f"headroom for {name!r} must be finite and positive, got {headroom[name]!r}"
                    )
            resolved_headroom = {name: float(headroom[name]) for name in names}
        else:
            resolved_headroom = float(headroom)
            if not (math.isfinite(resolved_headroom) and resolved_headroom > 0.0):
                raise ValueError(
                    f"action bounds headroom must be finite and positive, got {headroom!r}"
                )
    if not math.isfinite(soft_factor) or not 0.0 < soft_factor <= 1.0:
        raise ValueError(
            f"soft joint limit factor must lie in (0, 1], got {soft_factor!r}"
        )

    offsets: list[float] = []
    half_widths: list[float] = []
    for name in names:
        for table, label in (
            (joint_limits, "joint_limits"),
            (default_joint_pos, "default_joint_pos"),
            (action_scale, "action_scale"),
        ):
            if name not in table:
                raise ValueError(f"{label} has no entry for joint {name!r}")
        lower, upper = (float(item) for item in joint_limits[name])
        if not (math.isfinite(lower) and math.isfinite(upper)) or upper <= lower:
            raise ValueError(
                f"joint {name!r} has a degenerate range [{lower}, {upper}]"
            )
        scale = float(action_scale[name])
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"joint {name!r} has a non-positive action scale {scale!r}"
            )
        q0 = float(default_joint_pos[name])
        if rule == "ctrlrange":
            # The OUTER bound, and the only one with a physical derivation rather than
            # a chosen number. `mjlab/utils/spec.py:142-198` sets `ctrllimited=False`
            # on every position actuator on purpose -- "we want to allow the policy to
            # output setpoints that are outside the kinematic limits of the joint",
            # because force = stiffness*(ctrl - pos) would be exactly zero when a joint
            # rests on its limit, so a clamped setpoint could never hold it there. Only
            # torque is bounded (`forcerange = +-effort_limit`, `:181`). At `:183-196`
            # mjlab records an informational `ctrlrange` of
            # `[joint_lo - delta, joint_hi + delta]` with `delta = effort_limit /
            # stiffness`: beyond it force is clamped whatever the position, so more
            # setpoint buys nothing. Since `G1_ACTION_SCALE = 0.25 * effort_limit /
            # stiffness`, that delta is exactly 4.0 action units on EVERY joint.
            #
            # It extends the HARD MJCF range, not the soft one -- `spec.joint(...).range`
            # at `:191` is the compiled joint range, and the soft limits are an mjlab
            # data-side construct that never reaches the spec. Extending the soft range
            # instead would miss mjlab's own ctrlrange by 5% of each joint's ROM and the
            # rule would no longer be the quantity it is named after.
            assert resolved_headroom is not None
            head = (
                resolved_headroom[name]
                if isinstance(resolved_headroom, Mapping)
                else resolved_headroom
            )
            reach_lower = lower - head * scale
            reach_upper = upper + head * scale
        else:
            centre = 0.5 * (lower + upper)
            reach = 0.5 * (upper - lower) * soft_factor
            reach_lower = centre - reach
            reach_upper = centre + reach
        if not reach_lower < q0 < reach_upper:
            raise ValueError(
                f"joint {name!r} rests at q0={q0} outside its {rule} reach "
                f"[{reach_lower}, {reach_upper}]; the box would be empty or inverted"
            )
        down = (q0 - reach_lower) / scale
        up = (reach_upper - q0) / scale
        if cap is not None:
            down = min(down, cap)
            up = min(up, cap)
        half_widths.append(0.5 * (up + down))
        offsets.append(0.5 * (up - down))
    return ActionBounds(
        b=tuple(offsets),
        c=tuple(half_widths),
        joint_names=names,
        rule=rule,
        cap=cap,
        headroom=resolved_headroom,
    )


def g1_bounds(
    rule: str,
    *,
    cap: float | None = None,
    headroom: float | None = None,
    joint_names: Sequence[str] | None = None,
) -> ActionBounds:
    """`derive_bounds` wired to the G1's own MJCF, keyframe and action scale."""
    table = g1_joint_table()
    canonical = tuple(name for name, _, _ in table)
    if joint_names is not None:
        assert_joint_order(tuple(joint_names), canonical)
    return derive_bounds(
        rule,
        joint_names=canonical,
        joint_limits={name: (lower, upper) for name, lower, upper in table},
        default_joint_pos=g1_default_joint_pos(canonical),
        action_scale=g1_action_scale(canonical),
        soft_factor=G1_SOFT_JOINT_POS_LIMIT_FACTOR,
        cap=cap,
        headroom=headroom,
    )


def go2_bounds(
    rule: str,
    *,
    cap: float | None = None,
    joint_names: Sequence[str] | None = None,
) -> ActionBounds:
    """`derive_bounds` wired to the Go2's own MJCF, keyframe and action scale.

    The ctrlrange rule takes no ``headroom`` argument: the reach past each joint's
    hard stop is mjlab's own ``effort/stiffness``, and `go2_ctrlrange_headroom`
    converts it into the Go2 action unit (H-E32).
    """
    table = go2_joint_table()
    canonical = tuple(name for name, _, _ in table)
    if joint_names is not None:
        assert_joint_order(tuple(joint_names), canonical)
    return derive_bounds(
        rule,
        joint_names=canonical,
        joint_limits={name: (lower, upper) for name, lower, upper in table},
        default_joint_pos=go2_default_joint_pos(canonical),
        action_scale=go2_action_scale(canonical),
        soft_factor=GO2_SOFT_JOINT_POS_LIMIT_FACTOR,
        cap=cap,
        headroom=go2_ctrlrange_headroom(canonical) if rule == "ctrlrange" else None,
    )


# The robot-generic surface the derivation scripts speak (H-E32). A robot IS its
# MJCF order, its action scale, its keyframe and its ctrlrange reach; G1 literals
# stay available above, but no derivation names them any more.
ROBOT_JOINT_TABLES = {"g1": g1_joint_table, "go2": go2_joint_table}
ROBOT_ACTION_SCALES = {"g1": g1_action_scale, "go2": go2_action_scale}
ROBOT_DEFAULT_JOINT_POS = {"g1": g1_default_joint_pos, "go2": go2_default_joint_pos}
ROBOT_BOUNDS = {"g1": g1_bounds, "go2": go2_bounds}
ROBOT_REFERENCE_CHECKS = {"g1": verify_g1_reference, "go2": verify_go2_reference}
ROBOTS = tuple(sorted(ROBOT_JOINT_TABLES))


def _robot_entry(table: Mapping[str, Any], robot: str) -> Any:
    try:
        return table[robot]
    except KeyError:
        raise ValueError(
            f"unknown robot {robot!r}; expected one of {list(table)}"
        ) from None


def robot_joint_table(
    robot: str, xml_path: Path | None = None
) -> tuple[tuple[str, float, float], ...]:
    entry = _robot_entry(ROBOT_JOINT_TABLES, robot)
    return entry(xml_path) if xml_path is not None else entry()


def robot_joint_order(robot: str) -> tuple[str, ...]:
    return tuple(name for name, _, _ in robot_joint_table(robot))


def robot_action_scale(robot: str, joint_names: Sequence[str]) -> dict[str, float]:
    return _robot_entry(ROBOT_ACTION_SCALES, robot)(joint_names)


def robot_default_joint_pos(robot: str, joint_names: Sequence[str]) -> dict[str, float]:
    return _robot_entry(ROBOT_DEFAULT_JOINT_POS, robot)(joint_names)


def robot_bounds(
    robot: str,
    rule: str,
    *,
    cap: float | None = None,
    joint_names: Sequence[str] | None = None,
) -> ActionBounds:
    return _robot_entry(ROBOT_BOUNDS, robot)(rule, cap=cap, joint_names=joint_names)


def verify_robot_reference(robot: str) -> None:
    _robot_entry(ROBOT_REFERENCE_CHECKS, robot)()


LOG_DET_TOLERANCE = 1e-9


def assert_log_det(
    bounds: ActionBounds, expected: float, *, tolerance: float = LOG_DET_TOLERANCE
) -> None:
    """Refuse if the resolved box is not the one the launcher pre-registered.

    A rule in a config is re-derived at launch from the live MJCF ranges, the home
    keyframe and `G1_ACTION_SCALE`, and `G1_ACTION_SCALE` moves with
    `SCALDP_ACTION_TORQUE_FRACTION`, which is a declared experiment parameter. So the
    readable three-line config can silently resolve to a different box than the one the
    evidence was pre-registered against. `sum_j log c_j` is a single number that changes
    if any joint's box changes, which makes it the cheapest thing to pin.

    The tolerance is ULP slack, not a margin. Anything that actually moves the box moves
    this by far more: the whole spread between `rom_capped` at 2.0 and at 2.1 is 1.3.
    """
    expected = float(expected)
    if not math.isfinite(expected):
        raise ValueError(f"expected log-determinant must be finite, got {expected!r}")
    observed = bounds.log_det
    if abs(observed - expected) > tolerance:
        raise ValueError(
            f"resolved action bounds have sum(log c) = {observed!r}, expected {expected!r} "
            f"(rule={bounds.rule!r}, cap={bounds.cap!r}, headroom={bounds.headroom!r}); "
            "the box the run would train under is not the box the evidence was "
            "pre-registered against"
        )


def parse_action_bounds_option(text: str) -> float | dict[str, Any]:
    """Parse a `--action-bounds` command-line value into a config value.

    Accepted:

    * ``1.0`` / ``3.5`` -- the uniform scalar, the pre-W-0g form
    * ``unit`` / ``rom``
    * ``rom_capped:2.0`` -- rule and its cap
    * ``ctrlrange`` / ``ctrlrange:4.0`` -- rule and its optional headroom

    The launcher supplies the box for arms whose config is task-agnostic and shared,
    so that a W-0g run needs no duplicate of a canonical config that would then drift
    from it. The value lands in ``diffusion.action_bounds`` and is resolved by
    `resolve_action_bounds` like any other, so the CLI cannot express a box the config
    surface cannot.
    """
    text = str(text).strip()
    if not text:
        raise ValueError("--action-bounds needs a value")
    rule, separator, parameter = text.partition(":")
    rule = rule.strip()
    if not separator and rule not in ACTION_BOUNDS_RULES:
        try:
            return float(rule)
        except ValueError:
            raise ValueError(
                f"--action-bounds {text!r} is neither a number nor one of {ACTION_BOUNDS_RULES}"
            ) from None
    if rule not in ACTION_BOUNDS_RULES:
        raise ValueError(
            f"--action-bounds rule {rule!r}; expected one of {ACTION_BOUNDS_RULES}"
        )
    spec: dict[str, Any] = {"rule": rule}
    if separator:
        parameter = parameter.strip()
        try:
            value = float(parameter)
        except ValueError:
            raise ValueError(
                f"--action-bounds {rule} parameter {parameter!r} is not a number"
            ) from None
        if rule == "rom_capped":
            spec["cap"] = value
        elif rule == "ctrlrange":
            spec["headroom"] = value
        else:
            raise ValueError(f"the `{rule}` rule takes no parameter, got {parameter!r}")
    elif rule == "rom_capped":
        raise ValueError("the `rom_capped` rule needs a cap, as `rom_capped:<cap>`")
    return spec


def assert_joint_order(observed: Sequence[str], expected: Sequence[str]) -> None:
    """Refuse a permuted, renamed or wrong-length joint order.

    A permutation is the failure mode with no symptom: the actor would train a coherent
    policy for a robot whose joints are wired differently from the one in the simulator.
    """
    observed = tuple(observed)
    expected = tuple(expected)
    if observed == expected:
        return
    if len(observed) != len(expected):
        raise ValueError(
            f"joint order has {len(observed)} names, expected {len(expected)}"
        )
    if set(observed) == set(expected):
        mismatch = next(
            index
            for index, (a, b) in enumerate(zip(observed, expected, strict=True))
            if a != b
        )
        raise ValueError(
            f"joint order is a permutation of the expected one; first difference at index "
            f"{mismatch}: {observed[mismatch]!r} where {expected[mismatch]!r} was expected"
        )
    unexpected = sorted(set(observed) - set(expected))
    missing = sorted(set(expected) - set(observed))
    raise ValueError(
        f"joint order mismatch; unexpected {unexpected}, missing {missing}"
    )


def resolve_action_bounds(spec: Any, action_dim: int) -> ActionBounds:
    """Resolve `diffusion.action_bounds` into coefficients.

    Accepted forms:

    * absent / ``None`` -- the identity box, ``b = 0, c = 1``
    * a number ``s`` -- uniform, ``b = 0, c = s``, the pre-W-0g shape
    * ``{"rule": "unit" | "rom" | "rom_capped" | "ctrlrange", "cap": M,
      "headroom": H}`` -- derived from the G1's MJCF ranges, keyframe and action scale
      (``cap`` only for ``rom_capped``, ``headroom`` only for ``ctrlrange``)
    * ``{"b": [...], "c": [...], "joints": [...]}`` -- explicit, which is what a
      derived rule serialises to, so a checkpoint reconstructs without re-deriving
    """
    if spec is None:
        return uniform_bounds(DEFAULT_ACTION_BOUNDS, action_dim)
    if isinstance(spec, ActionBounds):
        if spec.action_dim != action_dim:
            raise ValueError(
                f"action_bounds covers {spec.action_dim} coordinates, expected {action_dim}"
            )
        return spec
    if isinstance(spec, bool):
        raise ValueError(f"action_bounds must be a number or a mapping, got {spec!r}")
    if isinstance(spec, (int, float)):
        return uniform_bounds(float(spec), action_dim)
    if not isinstance(spec, Mapping):
        raise ValueError(
            f"action_bounds must be a number or a mapping, got {type(spec).__name__}"
        )

    unknown = set(spec) - {"rule", "cap", "headroom", "b", "c", "joints"}
    if unknown:
        raise ValueError(f"unknown action_bounds keys {sorted(unknown)}")
    joint_names = spec.get("joints")
    if joint_names is not None:
        joint_names = tuple(str(name) for name in joint_names)
    if "b" in spec or "c" in spec:
        if "b" not in spec or "c" not in spec:
            raise ValueError("explicit action_bounds need both `b` and `c`")
        offsets = tuple(float(value) for value in spec["b"])
        half_widths = tuple(float(value) for value in spec["c"])
        if len(offsets) != action_dim or len(half_widths) != action_dim:
            raise ValueError(
                f"explicit action_bounds must have {action_dim} entries, got "
                f"b={len(offsets)}, c={len(half_widths)}"
            )
        cap = spec.get("cap")
        headroom = spec.get("headroom")
        bounds = ActionBounds(
            b=offsets,
            c=half_widths,
            joint_names=joint_names,
            rule=spec.get("rule"),
            cap=None if cap is None else float(cap),
            headroom=None if headroom is None else float(headroom),
        )
        # A vector that happens to be b=0, c=s everywhere is the scalar case and must
        # serialise back to a bare float, or an explicit `c: [1.0] * 29` would write a
        # checkpoint that no longer resolves like the run it resumed.
        if all(offset == 0.0 for offset in bounds.b) and len(set(bounds.c)) == 1:
            return ActionBounds(
                b=bounds.b,
                c=bounds.c,
                joint_names=joint_names,
                scalar=bounds.c[0],
                rule=bounds.rule,
            )
        return bounds
    rule = spec.get("rule")
    if rule is None:
        raise ValueError("action_bounds mapping needs a `rule` or explicit `b`/`c`")
    rule = str(rule)
    cap = spec.get("cap")
    headroom = spec.get("headroom")
    if rule == "unit":
        if cap is not None:
            raise ValueError("the `unit` rule takes no cap")
        if headroom is not None:
            raise ValueError("the `unit` rule takes no headroom")
        return uniform_bounds(DEFAULT_ACTION_BOUNDS, action_dim)
    if action_dim != G1_ACTION_DIM:
        raise ValueError(
            f"the {rule!r} rule derives from the G1's {G1_ACTION_DIM}-joint MJCF; "
            f"this actor has {action_dim} coordinates"
        )
    return g1_bounds(
        rule,
        cap=None if cap is None else float(cap),
        headroom=None if headroom is None else float(headroom),
        joint_names=joint_names,
    )


def normalized_action_bounds(value: Any) -> Any:
    """A comparable form of either bounds shape, for config/payload agreement checks.

    A uniform bound is a number and compares as a float. A per-joint bound is a mapping
    whose ``b``/``c``/``joints`` decide identity -- ``rule`` and ``cap`` are provenance
    a hand-edited config may carry differently without meaning a different box, and an
    unordered dict comparison would call two different joint orders equal.
    """
    if isinstance(value, Mapping):
        return (
            tuple(float(item) for item in value.get("b", ())),
            tuple(float(item) for item in value.get("c", ())),
            tuple(str(item) for item in value.get("joints", ())),
        )
    return float(value)


def env_joint_order(env: Any, expected_dim: int = G1_ACTION_DIM) -> tuple[str, ...]:
    """The live action term's joint order, walking the wrapper chain to the manager.

    Deliberately narrower than `trudi.supervision.action_matching_config.resolve_action_contract`: that one
    also reads scale and offset and feeds the ratified shaping digest, which this must
    not touch.
    """
    node = env
    manager = None
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        manager = getattr(node, "action_manager", None)
        if manager is not None:
            break
        seen.add(id(node))
        node = getattr(node, "env", None) or getattr(node, "unwrapped", None)
    if manager is None or not hasattr(manager, "get_term"):
        raise RuntimeError("per-joint action bounds require a resolved action manager")
    term = manager.get_term("joint_pos")
    names = tuple(
        getattr(term, "_target_names", ()) or getattr(term, "joint_names", ())
    )
    if (
        len(names) != expected_dim
        or len(set(names)) != expected_dim
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise RuntimeError(
            f"resolved joint order must contain {expected_dim} distinct names, got {len(names)}"
        )
    return names


def _describe_box(value: Any) -> str:
    """A compact, concrete name for a bounds config, for warning messages."""
    if isinstance(value, Mapping):
        rule = value.get("rule")
        limits = value.get("c")
        if isinstance(limits, (Sequence, list)) and limits:
            span = f"c in [{float(min(limits)):g}, {float(max(limits)):g}]"
        else:
            span = "explicit b/c"
        return f"per-joint box ({span}, rule {rule or 'explicit'})"
    return f"uniform +/-{float(value):g}"


def resume_bounds_note(
    payload: Mapping[str, Any], current_box: Any
) -> dict[str, Any] | None:
    """The T32 resume comparison for the action-bounds box.

    The box is deliberately registered on the actor with ``persistent=False``
    (``trudi/diffusion.py``), so a resume always runs under the box the current
    config resolves, never one restored from the checkpoint. Compare what the
    payload records against the box now in force and say so when they differ.

    Returns ``None`` when the boxes match. Otherwise a dict with a ``status`` of
    ``"mismatch"`` (both boxes named, the box in force named) or ``"unrecorded"``
    (a pre-W-0g payload records no box at all: an unknown, not a confirmed
    match), plus the ready-to-emit ``message``. Decision T32 (2026-08-29,
    Chris): warn, never refuse -- unlike the architecture, the bounds are
    something we deliberately vary.
    """
    recorded: Any = None
    found = False
    if payload.get("action_bounds") is not None:
        recorded = payload["action_bounds"]
        found = True
    else:
        resolved = payload.get("resolved_config")
        diffusion = resolved.get("diffusion") if isinstance(resolved, Mapping) else None
        if (
            isinstance(diffusion, Mapping)
            and diffusion.get("action_bounds") is not None
        ):
            recorded = diffusion["action_bounds"]
            found = True

    current_desc = _describe_box(current_box)
    if not found:
        return {
            "status": "unrecorded",
            "checkpoint_box": None,
            "current_box": current_box,
            "message": (
                "CHECKPOINT RECORDS NO ACTION-BOUNDS BOX (pre-W-0g payload; decision "
                f"T32): the box in force after this resume is the current config's, "
                f"{current_desc}. The checkpoint's box is an unknown, not a confirmed "
                "match. Continuing."
            ),
        }

    if normalized_action_bounds(recorded) == normalized_action_bounds(current_box):
        return None
    checkpoint_desc = _describe_box(recorded)
    return {
        "status": "mismatch",
        "checkpoint_box": recorded,
        "current_box": current_box,
        "message": (
            "ACTION-BOUNDS MISMATCH ON RESUME (decision T32, warn not refuse): "
            f"checkpoint={checkpoint_desc}; current config={current_desc}. The box is "
            "rebuilt from the current config on load, not restored, so the CURRENT "
            "box is in force. Continuing under it."
        ),
    }


__all__ = [
    "g1_joint_table",
    "g1_joint_order",
    "g1_action_scale",
    "g1_default_joint_pos",
    "verify_g1_reference",
    "go2_joint_table",
    "go2_joint_order",
    "go2_action_scale",
    "go2_default_joint_pos",
    "go2_ctrlrange_headroom",
    "verify_go2_reference",
    "ActionBounds",
    "uniform_bounds",
    "derive_bounds",
    "g1_bounds",
    "go2_bounds",
    "robot_joint_table",
    "robot_joint_order",
    "robot_action_scale",
    "robot_default_joint_pos",
    "robot_bounds",
    "verify_robot_reference",
    "assert_log_det",
    "parse_action_bounds_option",
    "assert_joint_order",
    "resolve_action_bounds",
    "normalized_action_bounds",
    "env_joint_order",
    "resume_bounds_note",
    "ACTION_BOUNDS_RULES",
    "DEFAULT_CTRLRANGE_HEADROOM",
    "DEFAULT_ACTION_BOUNDS",
    "G1_ACTION_DIM",
    "G1_SOFT_JOINT_POS_LIMIT_FACTOR",
    "G1_ACTION_TORQUE_FRACTION",
    "_G1_XML",
    "_NATURAL_FREQ",
    "_MOTORS",
    "_ACTUATOR_GROUPS",
    "_HOME_KEYFRAME_JOINT_POS",
    "GO2_ACTION_DIM",
    "GO2_ACTION_SCALE",
    "GO2_SOFT_JOINT_POS_LIMIT_FACTOR",
    "_GO2_XML",
    "_GO2_ACTUATOR_GROUPS",
    "_GO2_HOME_KEYFRAME_JOINT_POS",
    "ROBOT_JOINT_TABLES",
    "ROBOT_ACTION_SCALES",
    "ROBOT_DEFAULT_JOINT_POS",
    "ROBOT_BOUNDS",
    "ROBOT_REFERENCE_CHECKS",
    "ROBOTS",
    "LOG_DET_TOLERANCE",
]
