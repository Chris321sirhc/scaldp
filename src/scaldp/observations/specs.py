"""Scope: Immutable observation streams, consumer inputs and history validation.
Non-goals: No logging or evaluation protocol changes.
Shapes: Explicit schema dimensions; batched depth rows and per-env windows.
Dtype/device: Preserve caller dtype/device.
RNG: Preserve privfb construction and sampling order.
Gradients: Preserve collection detach and training graphs.
State identity: Preserve privfb parameter names and checkpoint fields.
Configuration: Optional observation history and explicit encoder schemas.

Parse and validate the optional ``observations`` / ``teacher`` config blocks.

Pure python: parsing, seconds-to-steps compilation, structural validation. No
torch, no env code. Both blocks are absent in every pre-privfb config; when they
are absent :func:`parse_observation_block` returns ``None`` and the resolved
config gains no key.

Block shape (privfb report PF0 §4):

.. code-block:: yaml

    observations:
      streams:
        proprio: {group: actor, history: {window_seconds: 2.0, stride: 5, enabled: true}}
        depth:   {group: camera, history: {window_seconds: 2.0, stride: 5, enabled: false}}
        privileged: {group: critic}
      history_semantics: {order: oldest_first, reset: repeat_first, side: trainer}
      inputs: {actor: [proprio, depth], teacher_actor: [privileged]}
      student_encoder: {temporal: tconv}
    teacher: {input: teacher_actor, loader: privileged_ppo}

Unknown keys are rejected at every level. The history semantics are fixed:
``oldest_first`` windows, ``repeat_first`` at the episode start, compiled on the
``trainer`` side. ``window_seconds`` compiles against the task's
``control_frequency_hz``: the product must be an integer (tolerance 1e-9) and
``stride`` must divide it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

# The env exposes exactly these observation groups for the depth task
# (unitree_rl_mjlab .../go2/depth_rl_cfg.py: obs_groups={"actor": ("actor", "camera"), "critic": ("critic",)}).
GROUPS = ("actor", "camera", "critic")
# Who reads streams. The order inside one consumer's list is the concatenation
# order, so it is preserved, never sorted.
CONSUMERS = ("actor", "critic", "teacher_actor")
# Student temporal heads (privfb report PF0 §2.3). "none" is today's encoder.
TEMPORAL_HEADS = ("none", "tconv", "gru", "mean")
# Where the window's past frames live (PF0 §2): 'embeddings' stores each raw
# frame once and keeps collection-time CNN embeddings for the past rows (the
# mode that fits 93 GiB); 'frames' keeps raw frames in the ring and re-encodes
# every window frame with gradient at update time (exact, expensive).
HISTORY_STORAGE_MODES = ("embeddings", "frames")
# Fixed semantics; any other value is a config error, not a feature.
ORDER = "oldest_first"
RESET = "repeat_first"
SIDE = "trainer"

_OBSERVATION_KEYS = ("streams", "history_semantics", "inputs", "student_encoder")
# window_seconds * control_hz must land on an integer within this tolerance.
_INTEGRAL_TOLERANCE = 1e-9


@dataclass(frozen=True)
class HistorySpec:
    """A declared history window, in seconds as the config writes it."""

    window_seconds: float
    stride: int
    enabled: bool


@dataclass(frozen=True)
class StreamSpec:
    """One named stream: which env group it reads, plus its history or None."""

    group: str
    history: HistorySpec | None


@dataclass(frozen=True)
class ObservationSpec:
    """Parsed ``observations`` / ``teacher`` blocks.

    ``control_hz`` is the rate the block compiled against; ``canonical()`` needs
    it to report per-stream window steps. It defaults to 0 so hand-built specs
    stay constructible, and ``canonical()`` refuses to run without it.
    """

    streams: dict[str, StreamSpec]
    inputs: dict[str, tuple[str, ...]]
    history_semantics: dict[str, str]
    student_encoder: dict[str, str]
    teacher: dict[str, str] | None
    control_hz: int = 0

    def canonical(self) -> dict[str, Any]:
        """Plain sorted dict for the resolved config / run descriptor.

        Every stream carries its compiled window: ``window_steps``, ``stride``,
        ``n_frames`` and ``span_steps``. A disabled or absent history compiles to
        one frame (``window_steps: 1, stride: 1, n_frames: 1, span_steps: 1``,
        ``window_seconds: null``). Dict keys are sorted; the ``inputs`` lists keep
        their declared order because that order is the concatenation order.
        """
        if type(self.control_hz) is not int or self.control_hz < 1:
            raise ValueError(
                "canonical() requires the control_hz captured at parse time"
            )
        streams: dict[str, Any] = {}
        for name in sorted(self.streams):
            stream = self.streams[name]
            if stream.history is not None and stream.history.enabled:
                window_steps, n_frames, span_steps = resolve_history(
                    stream.history, self.control_hz
                )
                history = {
                    "enabled": True,
                    "n_frames": n_frames,
                    "span_steps": span_steps,
                    "stride": stream.history.stride,
                    "window_seconds": stream.history.window_seconds,
                    "window_steps": window_steps,
                }
            else:
                history = {
                    "enabled": False,
                    "n_frames": 1,
                    "span_steps": 1,
                    "stride": 1,
                    "window_seconds": None,
                    "window_steps": 1,
                }
            streams[name] = {"group": stream.group, "history": history}
        return {
            "history_semantics": dict(sorted(self.history_semantics.items())),
            "inputs": {
                consumer: list(self.inputs[consumer])
                for consumer in sorted(self.inputs)
            },
            "student_encoder": dict(sorted(self.student_encoder.items())),
            "streams": streams,
            "teacher": dict(sorted(self.teacher.items()))
            if self.teacher is not None
            else None,
        }


def resolve_history(history: HistorySpec, control_hz: int) -> tuple[int, int, int]:
    """Compile a :class:`HistorySpec` against the control rate.

    Returns ``(window_steps, n_frames, span_steps)``. ``window_steps`` is
    ``window_seconds * control_hz`` and must be an integer within 1e-9;
    ``stride`` must be an integer >= 1 that divides ``window_steps``;
    ``n_frames = window_steps // stride``; ``span_steps`` is the oldest-to-newest
    reach ``(n_frames - 1) * stride + 1``. An enabled history needs
    ``window_steps >= 1``, so a sub-step window (1e-11 s at any real control
    rate) cannot round its way to an empty one. A disabled history compiles to
    ``(1, 1, 1)``: one frame, no look-back. The declared numbers are validated
    even when disabled, so a typo cannot hide behind ``enabled: false``.
    """
    if type(control_hz) is not int or control_hz < 1:
        raise ValueError(f"control_hz must be a positive integer, got {control_hz!r}")
    window_seconds = history.window_seconds
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, (int, float)):
        raise ValueError(
            f"history.window_seconds must be a number, got {window_seconds!r}"
        )
    window_seconds = float(window_seconds)
    if not math.isfinite(window_seconds) or window_seconds <= 0.0:
        raise ValueError(
            f"history.window_seconds must be finite and positive, got {window_seconds!r}"
        )
    stride = history.stride
    if type(stride) is not int or stride < 1:
        raise ValueError(f"history.stride must be an integer >= 1, got {stride!r}")
    product = window_seconds * control_hz
    window_steps = round(product)
    if abs(product - window_steps) > _INTEGRAL_TOLERANCE:
        raise ValueError(
            f"history.window_seconds {window_seconds!r} at {control_hz} Hz compiles to "
            f"{product!r} steps, which is not an integer"
        )
    if window_steps % stride != 0:
        raise ValueError(
            f"history.stride {stride} must divide the compiled window of {window_steps} steps"
        )
    if history.enabled:
        # The integrality tolerance admits products below 1e-9, which round to
        # zero steps; an enabled history needs at least one.
        if window_steps < 1:
            raise ValueError(
                f"history.window_seconds {window_seconds!r} at {control_hz} Hz compiles to "
                f"{window_steps} steps; an enabled history needs at least one step"
            )
        n_frames = window_steps // stride
        span_steps = (n_frames - 1) * stride + 1
        return window_steps, n_frames, span_steps
    return 1, 1, 1


def parse_observation_block(
    mapping: Mapping[str, Any], *, control_hz: int
) -> ObservationSpec | None:
    """Parse the optional top-level ``observations`` / ``teacher`` blocks.

    Returns ``None`` when both are absent (the pre-privfb shape). A scalar
    ``teacher`` value is the pre-existing campaign selector and is ignored; the
    privfb ``teacher`` block is a mapping, and one without an ``observations``
    block is an error: the teacher consumes a stream that only ``observations``
    can declare.
    """
    if type(control_hz) is not int or control_hz < 1:
        raise ValueError(f"control_hz must be a positive integer, got {control_hz!r}")
    observations = mapping.get("observations")
    teacher = None if "action_matching" in mapping else mapping.get("teacher")
    if observations is None and not isinstance(teacher, dict):
        # A scalar `teacher` is the pre-existing campaign selector (e.g.
        # `teacher: slopes` in configs/campaigns/*.yaml), not a privfb block.
        return None
    if observations is None:
        raise ValueError("a top-level teacher block requires the observations block")
    if not isinstance(observations, dict):
        raise ValueError("observations must be a mapping")
    _reject_unknown_keys(observations, _OBSERVATION_KEYS, "observations")
    for key in ("streams", "history_semantics", "inputs"):
        if key not in observations:
            raise ValueError(f"observations.{key} is required")
    streams = _parse_streams(observations["streams"], control_hz)
    semantics = _parse_history_semantics(observations["history_semantics"])
    inputs = _parse_inputs(observations["inputs"], streams)
    encoder = _parse_student_encoder(observations.get("student_encoder"))
    parsed_teacher = None
    if isinstance(teacher, dict):
        parsed_teacher = _parse_teacher(teacher, inputs)
    elif teacher is not None:
        raise ValueError(
            f"observations is present but teacher is {teacher!r}; the privfb teacher block "
            "must be a mapping with input and loader keys"
        )
    return ObservationSpec(
        streams=streams,
        inputs=inputs,
        history_semantics=semantics,
        student_encoder=encoder,
        teacher=parsed_teacher,
        control_hz=control_hz,
    )


def _reject_unknown_keys(
    raw: Mapping[str, Any], known: tuple[str, ...], where: str
) -> None:
    unknown = [key for key in raw if key not in known]
    if unknown:
        raise ValueError(
            f"unknown keys in {where}: {unknown}; known keys are {list(known)}"
        )


def _parse_streams(raw: Any, control_hz: int) -> dict[str, StreamSpec]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("observations.streams must be a non-empty mapping")
    streams: dict[str, StreamSpec] = {}
    for name, entry in raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError("observations.streams names must be non-empty strings")
        if not isinstance(entry, dict):
            raise ValueError(f"observations.streams.{name} must be a mapping")
        _reject_unknown_keys(
            entry, ("group", "history"), f"observations.streams.{name}"
        )
        group = entry.get("group")
        if not isinstance(group, str) or group not in GROUPS:
            raise ValueError(
                f"observations.streams.{name}.group must be one of {list(GROUPS)}, got {group!r}"
            )
        history = (
            _parse_history(entry["history"], f"observations.streams.{name}", control_hz)
            if "history" in entry
            else None
        )
        streams[name] = StreamSpec(group=group, history=history)
    return streams


def _parse_history(raw: Any, where: str, control_hz: int) -> HistorySpec:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}.history must be a mapping")
    _reject_unknown_keys(
        raw, ("window_seconds", "stride", "enabled"), f"{where}.history"
    )
    if "window_seconds" not in raw or "stride" not in raw:
        raise ValueError(f"{where}.history requires window_seconds and stride")
    window_seconds = raw["window_seconds"]
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, (int, float)):
        raise ValueError(
            f"{where}.history.window_seconds must be a number, got {window_seconds!r}"
        )
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"{where}.history.enabled must be a boolean")
    spec = HistorySpec(
        window_seconds=float(window_seconds), stride=raw["stride"], enabled=enabled
    )
    # Compile once here so a malformed history dies at config time even when it
    # is disabled and would never reach the trainer.
    resolve_history(spec, control_hz)
    return spec


def _parse_history_semantics(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("observations.history_semantics must be a mapping")
    _reject_unknown_keys(
        raw, ("order", "reset", "side"), "observations.history_semantics"
    )
    fixed = {"order": ORDER, "reset": RESET, "side": SIDE}
    for key, value in fixed.items():
        if key not in raw:
            raise ValueError(f"observations.history_semantics.{key} is required")
        if raw[key] != value:
            raise ValueError(
                f"observations.history_semantics.{key} must be {value!r}, got {raw[key]!r}"
            )
    return dict(fixed)


def _parse_inputs(
    raw: Any, streams: dict[str, StreamSpec]
) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("observations.inputs must be a non-empty mapping")
    inputs: dict[str, tuple[str, ...]] = {}
    for consumer, names in raw.items():
        if not isinstance(consumer, str) or consumer not in CONSUMERS:
            raise ValueError(
                f"observations.inputs consumers must be chosen from {list(CONSUMERS)}, got {consumer!r}"
            )
        if not isinstance(names, list) or not names:
            raise ValueError(
                f"observations.inputs.{consumer} must be a non-empty list of stream names"
            )
        if any(not isinstance(name, str) for name in names):
            raise ValueError(
                f"observations.inputs.{consumer} must contain only stream names"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"observations.inputs.{consumer} repeats a stream")
        unknown = [name for name in names if name not in streams]
        if unknown:
            raise ValueError(
                f"observations.inputs.{consumer} references unknown streams {unknown}"
            )
        inputs[consumer] = tuple(names)
    return inputs


def _parse_student_encoder(raw: Any) -> dict[str, str]:
    if raw is None:
        return {"history_storage": "embeddings", "temporal": "none"}
    if not isinstance(raw, dict):
        raise ValueError("observations.student_encoder must be a mapping")
    _reject_unknown_keys(
        raw, ("temporal", "history_storage"), "observations.student_encoder"
    )
    if "temporal" not in raw:
        raise ValueError("observations.student_encoder.temporal is required")
    temporal = raw["temporal"]
    if temporal not in TEMPORAL_HEADS:
        raise ValueError(
            f"observations.student_encoder.temporal must be one of {list(TEMPORAL_HEADS)}, got {temporal!r}"
        )
    storage = raw.get("history_storage", "embeddings")
    if storage not in HISTORY_STORAGE_MODES:
        raise ValueError(
            f"observations.student_encoder.history_storage must be one of "
            f"{list(HISTORY_STORAGE_MODES)}, got {storage!r}"
        )
    return {"history_storage": storage, "temporal": temporal}


def _parse_teacher(raw: Any, inputs: dict[str, tuple[str, ...]]) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("teacher must be a mapping")
    _reject_unknown_keys(raw, ("input", "loader"), "teacher")
    for key in ("input", "loader"):
        if key not in raw:
            raise ValueError(f"teacher.{key} is required")
    if (
        not isinstance(raw["input"], str)
        or not isinstance(raw["loader"], str)
        or not raw["loader"]
    ):
        raise ValueError("teacher.input and teacher.loader must be non-empty strings")
    if raw["input"] not in inputs:
        raise ValueError(
            f"teacher.input {raw['input']!r} is not a consumer declared in observations.inputs"
        )
    return {"input": raw["input"], "loader": raw["loader"]}


__all__ = [
    "HistorySpec",
    "StreamSpec",
    "ObservationSpec",
    "resolve_history",
    "parse_observation_block",
    "GROUPS",
    "CONSUMERS",
    "TEMPORAL_HEADS",
    "HISTORY_STORAGE_MODES",
    "ORDER",
    "RESET",
    "SIDE",
    "_OBSERVATION_KEYS",
    "_INTEGRAL_TOLERANCE",
]

def resolve_actor_inputs(config):
    """Resolve the existing stream declaration; stamp only the blind ablation.

    The task camera remains an environment fact. Legacy and camera-consuming
    configs gain no keys, preserving their resolved bytes and construction.
    """

    if "observations" not in config:
        if config.get("contract", {}).get("actor_reads_camera") is False:
            raise ValueError("blind actor requires observations.inputs.actor")
        return
    spec = parse_observation_block(
        config, control_hz=int(config["contract"]["control_frequency_hz"])
    )
    names = select_inputs(spec, "actor")
    groups = tuple(spec.streams[name].group for name in names)
    if "camera" in groups:
        if config["contract"].get("actor_reads_camera") is False:
            raise ValueError("actor input declaration disagrees with resolved contract")
        return
    if groups != ("actor",):
        raise ValueError("blind actor requires exactly one actor/proprio stream")
    if tuple(spec.streams[n].group for n in select_inputs(spec, "critic")) != ("critic",):
        raise ValueError("blind ablation must preserve the critic group")
    contract = config["contract"]
    if "actor_inputs" in contract and contract["actor_inputs"] != list(names):
        raise ValueError("actor inputs disagree with resolved contract")
    contract["actor_inputs"] = list(names)
    contract["actor_reads_camera"] = False
    config["network"].pop("depth_encoder", None)


def select_inputs(spec: ObservationSpec, consumer: str) -> tuple[str, ...]:
    """Ordered stream names ``consumer`` reads (actor / critic / teacher_actor).

    Fails closed: an undeclared consumer, or a reference to an undeclared stream,
    raises. Parsing enforces the same references; this re-check keeps hand-built
    specs from silently selecting nothing.
    """
    if consumer not in spec.inputs:
        raise ValueError(
            f"unknown consumer {consumer!r}; observations.inputs declares {sorted(spec.inputs)}"
        )
    names = spec.inputs[consumer]
    unknown = [name for name in names if name not in spec.streams]
    if unknown:
        raise ValueError(f"consumer {consumer!r} references unknown streams {unknown}")
    return tuple(names)
