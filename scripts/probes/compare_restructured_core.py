#!/usr/bin/env python3
"""Compare saved same-device learner evidence without numerical tolerances."""
import argparse
import json
from pathlib import Path

CASES = ("scan-base", "depth-kd001", "depth-kd0", "gaussian-kd001", "gaussian-kd0")
FIELDS = (
    "device", "seed", "num_envs", "rollout_steps", "updates", "shapes",
    "trace", "states", "losses", "gradients", "encoder_initial", "encoder_final",
    "teacher_collection_queries", "teacher_hashes", "reloads", "nonfinite_metrics",
    "boundary_replay",
)


def read(root, index, case):
    path = root / case / "evidence.json"
    if not path.exists():
        path = root / f"cell-{index}-{case}" / "evidence.json"
    value = json.loads(path.read_text())
    if value["status"] != "PASS" or value["case"] != case:
        raise ValueError(f"invalid evidence: {path}")
    for field in FIELDS:
        if field not in value:
            raise ValueError(f"missing {field}: {path}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for index, case in enumerate(CASES):
        row = {"case": case, "status": "FAIL"}
        try:
            before = read(args.reference, index, case)
            after = read(args.candidate, index, case)
            # JSON preserves ordered keys and signed zeros, and represents the
            # explicitly allowed diagnostic NaNs identically on both sides.
            row["different_fields"] = [field for field in FIELDS if
                json.dumps(before[field], allow_nan=True) !=
                json.dumps(after[field], allow_nan=True)]
            row["status"] = "FAIL" if row["different_fields"] else "PASS"
        except (OSError, KeyError, ValueError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    result = {"schema": "rs-core-differential/v1", "tolerance": None,
              "cases": rows, "status": "PASS" if all(
                  row["status"] == "PASS" for row in rows) else "FAIL"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"])
    raise SystemExit(result["status"] != "PASS")


if __name__ == "__main__":
    main()
