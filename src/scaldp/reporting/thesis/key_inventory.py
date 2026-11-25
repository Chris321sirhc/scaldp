"""Key inventory: which telemetry keys a campaign's runs carry, per thesis figure.

Reads `<run>/metrics.jsonl` (the disk mirror of every logger call, see
docs/reference/logging-authority.md) and lists the W&B offline run directory the
run's `run_complete.json` names. The `.wandb` binary is only identified by hash:
parsing it needs the wandb SDK, and the mirror already carries the same keys.

The figure needs below freeze the F3/F11/F12 scope: a figure renders only the
panels whose keys the inventory finds; it never substitutes a nearby key.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from scaldp.analysis.hashing import file_identity

from . import KEY_INVENTORY_SCHEMA

METRICS_FILE = "metrics.jsonl"

# Register id -> (required exact keys, optional exact keys, optional prefixes).
FIGURE_KEY_NEEDS: dict[str, dict[str, tuple[str, ...]]] = {
    # Wall clock = cumulative sum of per-iteration collection + learning seconds
    # (control-plane go 2026-10-21). Perf/total_fps is never summed.
    "F3": {
        "required": ("Perf/collection_time", "Perf/learning_time"),
        "optional": (),
        "prefixes": (),
    },
    "F11": {
        "required": (
            "trudi/policy_entropy",
            "trudi/actor_loss",
            "trudi/critic_loss",
        ),
        "optional": (
            "trudi/entropy_temperature",
            "trudi/trust_region_multiplier",
            "trudi/policy_sigma_min",
            "trudi/policy_sigma_max",
            "trudi/reverse_kl",
            "trudi/auxiliary_loss",
        ),
        # KD cells only: zero-KD cells log no guided_kd keys.
        "prefixes": ("trudi/guided_kd/", "guided_kd/"),
    },
    "F12": {
        "required": (),
        "optional": (),
        "prefixes": ("Episode_Reward/",),
    },
}


def metrics_keys(path: Path) -> dict[str, Any]:
    """Key -> rows that carry it and rows where it is non-null, plus row counts."""
    counts: Counter[str] = Counter()
    non_null: Counter[str] = Counter()
    rows = 0
    media_rows = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            rows += 1
            if isinstance(row.get("video"), dict):
                media_rows += 1
            counts.update(row.keys())
            non_null.update(key for key, value in row.items() if value is not None)
    return {
        "rows": rows,
        "media_rows": media_rows,
        "keys": {
            key: {"rows": counts[key], "non_null": non_null[key]}
            for key in sorted(counts)
        },
    }


def figure_coverage(keys: dict[str, int]) -> dict[str, Any]:
    coverage: dict[str, Any] = {}
    for figure, need in FIGURE_KEY_NEEDS.items():
        prefixed = sorted(
            key for key in keys for prefix in need["prefixes"] if key.startswith(prefix)
        )
        missing = [key for key in need["required"] if key not in keys]
        coverage[figure] = {
            "state": "covered"
            if not missing and (need["required"] or prefixed)
            else "missing",
            "missing_required": missing,
            "optional_present": [key for key in need["optional"] if key in keys],
            "optional_absent": [key for key in need["optional"] if key not in keys],
            "prefixed_keys": prefixed,
        }
    return coverage


def wandb_offline(run_dir: Path, wandb_root: Path | None) -> dict[str, Any]:
    complete = run_dir / "run_complete.json"
    run_id = None
    if complete.is_file():
        run_id = json.loads(complete.read_text(encoding="utf-8")).get("wandb_run_id")
    record: dict[str, Any] = {"wandb_run_id": run_id, "offline_dir": None}
    if run_id is None or wandb_root is None or not wandb_root.is_dir():
        record["state"] = "not_located"
        return record
    matches = sorted(wandb_root.glob(f"offline-run-*-{run_id}"))
    if len(matches) != 1:
        record["state"] = "not_located" if not matches else "ambiguous"
        record["candidates"] = [path.name for path in matches]
        return record
    offline = matches[0]
    binary = offline / f"run-{run_id}.wandb"
    record["offline_dir"] = offline.name
    record["binary"] = (
        file_identity(binary, declared_path=binary.name) if binary.is_file() else None
    )
    record["media_videos"] = len(
        list((offline / "files" / "media" / "videos").glob("*"))
    )
    record["state"] = "binary_only"
    record["note"] = (
        "the .wandb binary needs the wandb SDK to parse; metrics.jsonl mirrors "
        "every logger call, so its keys stand for the W&B keys"
    )
    return record


def inventory(run_dirs: list[Path], wandb_root: Path | None = None) -> dict[str, Any]:
    runs = []
    union: Counter[str] = Counter()
    for run_dir in run_dirs:
        path = run_dir / METRICS_FILE
        if not path.is_file():
            runs.append({"run": run_dir.name, "state": "no_metrics_jsonl"})
            continue
        keys = metrics_keys(path)
        union.update(keys["keys"].keys())
        runs.append(
            {
                "run": run_dir.name,
                "state": "read",
                "metrics": file_identity(path, declared_path=METRICS_FILE),
                "rows": keys["rows"],
                "media_rows": keys["media_rows"],
                "keys": keys["keys"],
                "figures": figure_coverage(keys["keys"]),
                "wandb": wandb_offline(run_dir, wandb_root),
            }
        )
    read = [run for run in runs if run["state"] == "read"]
    return {
        "schema_version": KEY_INVENTORY_SCHEMA,
        "runs": runs,
        "keys_in_every_run": sorted(
            key for key, count in union.items() if count == len(read)
        ),
        "keys_in_some_runs": sorted(
            key for key, count in union.items() if 0 < count < len(read)
        ),
        "figure_needs": {
            figure: {kind: list(values) for kind, values in need.items()}
            for figure, need in FIGURE_KEY_NEEDS.items()
        },
    }
