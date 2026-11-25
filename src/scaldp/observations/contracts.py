"""Scope: Serialize observation recipes and their admitted input signatures.
Non-goals: No policy loading, simulator construction or target admission.
Shapes: Explicit observation groups and configured sensor dependencies.
Dtype/device: Configuration facts only; no tensor conversion.
RNG: No random draws.
Gradients: No learner graph.
State identity: Shared facts and signature definitions retain historical exports.
Configuration: Lossless dataclass facts; unknown values fail closed.
"""
from __future__ import annotations
import dataclasses
import enum
import functools
import hashlib
import inspect
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["FrozenFacts", "freeze", "facts", "actor_observation_signature"]


class FrozenFacts(dict):
    """Read-only dict, JSON-compatible; nested lists become tuples."""

    def _immutable(self, *args, **kwargs):
        raise TypeError("frozen evaluation facts")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = (
        __ior__
    ) = _immutable

    def __deepcopy__(self, memo):
        return self


def freeze(value):
    if isinstance(value, Mapping):
        return FrozenFacts((k, freeze(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


def facts(value: Any) -> Any:
    """Lossless configured facts for admitted config types; fail on unknown objects."""
    if value is None or type(value) in (str, bool, int):
        return value
    if isinstance(value, enum.Enum):
        return {
            "enum": type(value).__module__ + "." + type(value).__qualname__,
            "value": facts(value.value),
        }
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite configured fact")
        return value
    if isinstance(value, Path):
        return {"path": str(value)}
    if isinstance(value, slice):
        return {"slice": [facts(value.start), facts(value.stop), facts(value.step)]}
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) for k in value):
            return {"mapping_entries": [[facts(k), facts(v)] for k, v in value.items()]}
        return {k: facts(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [facts(v) for v in value]
    if isinstance(value, functools.partial):
        return {
            "partial": facts(value.func),
            "args": facts(value.args),
            "keywords": facts(value.keywords),
        }
    if inspect.isfunction(value) or inspect.isclass(value) or inspect.isbuiltin(value):
        name = value.__qualname__
        if "<" in name:
            if inspect.isfunction(value):
                return {
                    "callable": value.__module__ + "." + name,
                    "source_sha256": hashlib.sha256(
                        inspect.getsource(value).encode()
                    ).hexdigest(),
                    "defaults": facts(value.__defaults__),
                    "closure": facts(
                        [x.cell_contents for x in (value.__closure__ or ())]
                    ),
                }
            raise TypeError("anonymous config callable requires an explicit serializer")
        return {"callable": value.__module__ + "." + name}
    if dataclasses.is_dataclass(value):
        return {
            "type": type(value).__module__ + "." + type(value).__qualname__,
            "fields": {
                f.name: facts(getattr(value, f.name)) for f in dataclasses.fields(value)
            },
        }
    raise TypeError(
        f"unsupported config fact type: {type(value).__module__}.{type(value).__qualname__}"
    )


def actor_observation_signature(observation: Mapping[str, Any]) -> dict:
    """Admission for the declared policy groups and their sensor dependencies."""
    groups = observation["groups"]
    manager = {name: observation["manager"][name] for name in groups}
    if "critic" in groups:
        names = {"terrain_scan", "forward_terrain_scan"}
    elif "camera" in groups:
        names = {"front_depth"}
    else:
        # Actor scan dependencies come from its term, including forward scans.
        scan = manager.get("actor", {}).get("fields", {}).get("terms", {}).get("height_scan")
        names = (
            {scan["fields"]["params"]["sensor_name"]}
            if observation["profile"] == "scan" and scan is not None else set()
        )
    sensors = [
        sensor for sensor in observation["sensors"] if sensor["fields"]["name"] in names
    ]
    return {
        "profile": observation["profile"],
        "schema_version": observation["schema_version"],
        "groups": groups,
        "manager": manager,
        "sensors": sensors,
    }
