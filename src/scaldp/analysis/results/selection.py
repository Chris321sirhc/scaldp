"""Dated headline choices; automatic sweep choices remain a separate result."""

from pathlib import Path
import math

from .schema import read_yaml

DEFAULT_SELECTION = Path("configs/results/selection.yaml")


def read_selection(path=DEFAULT_SELECTION):
    data = read_yaml(Path(path))
    if data.get("schema_version") != "results-selection/v1":
        raise ValueError("expected results-selection/v1")
    for key in ("as_of", "attributed_to", "reason"):
        if not data.get(key):
            raise ValueError(f"selection requires {key}")
    if set(data["weights"]) != {"gaussian", "trudi"}:
        raise ValueError("selection requires both students")
    for weights in data["weights"].values():
        if set(weights) != {"kd", "am"} or any(
            isinstance(v, bool) or not math.isfinite(v) or v <= 0
            for v in weights.values()
        ):
            raise ValueError("selection requires positive finite KD and AM weights")
    fraction = data["headline_fraction"]
    if isinstance(fraction, bool) or not 0 < fraction <= 1:
        raise ValueError("headline_fraction must lie in (0, 1]")
    keys = {"question", "as_of", "attributed_to", "caveat", "evidence"}
    for entry in data.setdefault("caveats", []):
        if set(entry) != keys or not all(str(entry[k]).strip() for k in keys):
            raise ValueError(f"selection caveats need exactly {sorted(keys)}, non-empty")
    return data
