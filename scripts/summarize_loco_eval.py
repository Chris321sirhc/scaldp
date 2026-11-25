"""Merge sharded P3.2 locomotion eval outputs and compute the O5 gate tables.

Inputs are the per-cell episode JSONs written by ``eval_loco_dp.py``: the expert
baselines and chunked offline wave under one root (one JSON per cell), and the
A1 per-step (n_action_steps=1) offline-control re-run and corrected wave under
sharded roots (``seeds<start>/<cell>/<label>.json``). The script enforces the
paired-seed protocol (exactly seeds 30000..30099 per cell per policy, one
artifact hash per DP policy), computes the ratified O5 acceptance gates for the
corrected DP against each cell's expert, reports the same thresholds for the
offline control (non-gating under O5 D1), and attaches paired bootstrap 95% CIs
(10,000 resamples) next to every gate metric plus the same-regime
corrected-vs-offline paired comparison A1 exists for.

Writes ``summary.json`` and ``summary.csv`` to ``--out-root``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

CELLS = (
  "flat_blind",
  "rough_blind",
  "rough_privileged",
  "pyramid_privileged",
  "inverted_privileged",
)
PAIRED_SEEDS = list(range(30000, 30100))
BINARY_METRICS = ("survival", "fall", "base_contact")
CONTINUOUS_METRICS = ("survival_time_s", "vel_err_xy_mean", "vel_err_yaw_mean")


def _load_cell(path: Path) -> list[dict[str, Any]]:
  data = json.loads(path.read_text())
  return data["episodes"]


def _load_flat_root(root: Path, label: str) -> dict[str, list[dict[str, Any]]]:
  return {cell: _load_cell(root / cell / f"{label}.json") for cell in CELLS}


def _load_sharded_root(root: Path, label: str) -> dict[str, list[dict[str, Any]]]:
  shard_dirs = sorted(root.glob("seeds*"))
  if not shard_dirs:
    raise ValueError(f"no seeds* shard directories under {root}")
  merged: dict[str, list[dict[str, Any]]] = {}
  for cell in CELLS:
    episodes: list[dict[str, Any]] = []
    for shard in shard_dirs:
      episodes.extend(_load_cell(shard / cell / f"{label}.json"))
    episodes.sort(key=lambda episode: episode["seed"])
    merged[cell] = episodes
  return merged


def _validate_policy(
  name: str, episodes_by_cell: dict[str, list[dict[str, Any]]]
) -> str:
  hashes: set[str] = set()
  for cell, episodes in episodes_by_cell.items():
    seeds = [episode["seed"] for episode in episodes]
    if seeds != PAIRED_SEEDS:
      raise ValueError(
        f"{name}/{cell}: expected exactly paired seeds 30000..30099, "
        f"got {len(seeds)} episodes"
      )
    hashes.update(episode["artifact_hash"] for episode in episodes)
  if len(hashes) != 1:
    raise ValueError(f"{name}: expected one artifact hash, got {sorted(hashes)}")
  return hashes.pop()


def _validate_pairing(policies: dict[str, dict[str, list[dict[str, Any]]]]) -> None:
  for cell in CELLS:
    expert_hashes = {
      name: {episode["expert_hash"] for episode in episodes_by_cell[cell]}
      for name, episodes_by_cell in policies.items()
    }
    merged = set().union(*expert_hashes.values())
    if len(merged) != 1:
      raise ValueError(f"{cell}: expert checkpoint hash differs across policies")


def _bootstrap_mean_ci(
  values: np.ndarray, rng: np.random.Generator, samples: int
) -> list[float]:
  draws = values[rng.integers(0, len(values), size=(samples, len(values)))]
  return [float(x) for x in np.quantile(draws.mean(axis=1), (0.025, 0.975))]


def _metric_vector(episodes: list[dict[str, Any]], metric: str) -> np.ndarray:
  return np.array([float(episode[metric]) for episode in episodes])


def _cell_aggregates(
  episodes: list[dict[str, Any]], rng: np.random.Generator, samples: int
) -> dict[str, Any]:
  aggregates: dict[str, Any] = {}
  for metric in BINARY_METRICS + CONTINUOUS_METRICS:
    values = _metric_vector(episodes, metric)
    aggregates[metric] = {
      "estimate": float(values.mean()),
      "ci95": _bootstrap_mean_ci(values, rng, samples),
    }
  survivors = [episode for episode in episodes if episode["survival"]]
  aggregates["vel_err_xy_mean_survivors"] = {
    "estimate": (
      float(np.mean([e["vel_err_xy_mean"] for e in survivors])) if survivors else None
    ),
    "n_survivors": len(survivors),
  }
  terminations: dict[str, int] = {}
  for episode in episodes:
    reason = episode["termination_reason"]
    terminations[reason] = terminations.get(reason, 0) + 1
  aggregates["termination_counts"] = terminations
  return aggregates


def _paired_difference(
  policy: list[dict[str, Any]],
  reference: list[dict[str, Any]],
  metric: str,
  rng: np.random.Generator,
  samples: int,
) -> dict[str, Any]:
  deltas = _metric_vector(policy, metric) - _metric_vector(reference, metric)
  return {
    "estimate": float(deltas.mean()),
    "ci95": _bootstrap_mean_ci(deltas, rng, samples),
    "seeds_improved": int((deltas > 0).sum()),
    "seeds_worsened": int((deltas < 0).sum()),
  }


def _gate(
  policy_agg: dict[str, Any],
  expert_agg: dict[str, Any],
  acceptance: dict[str, float],
) -> dict[str, Any]:
  survival = policy_agg["survival"]["estimate"]
  survival_floor = acceptance["survival_rate_relative_to_expert"] * (
    expert_agg["survival"]["estimate"]
  )
  fall_cap = expert_agg["fall"]["estimate"] + acceptance["max_fall_rate_increase_pp"] / 100
  contact_cap = (
    expert_agg["base_contact"]["estimate"]
    + acceptance["max_base_contact_rate_increase_pp"] / 100
  )
  tracking_cap = acceptance["max_tracking_error_ratio"] * (
    expert_agg["vel_err_xy_mean"]["estimate"]
  )
  checks = {
    "survival": survival >= survival_floor,
    "fall": policy_agg["fall"]["estimate"] <= fall_cap,
    "base_contact": policy_agg["base_contact"]["estimate"] <= contact_cap,
    "tracking": policy_agg["vel_err_xy_mean"]["estimate"] <= tracking_cap,
  }
  survivors = policy_agg["vel_err_xy_mean_survivors"]["estimate"]
  expert_survivors = expert_agg["vel_err_xy_mean_survivors"]["estimate"]
  return {
    "passed": all(checks.values()),
    "checks": checks,
    "thresholds": {
      "survival_floor": survival_floor,
      "fall_cap": fall_cap,
      "base_contact_cap": contact_cap,
      "tracking_cap": tracking_cap,
    },
    # Survivor-conditioned tracking is reported for interpretation only; the
    # gate uses the all-episode velocity_tracking_error_mean aggregate from
    # configs/eval_o5.yaml. Both conventions agree on pass/fail here.
    "tracking_survivors_within_cap": (
      None
      if survivors is None or expert_survivors is None
      else survivors <= acceptance["max_tracking_error_ratio"] * expert_survivors
    ),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--expert-root", type=Path, default=Path("logs/loco_dp_eval"),
                      help="Root with per-cell expert.json + chunked offline_dp.json")
  parser.add_argument("--offline-nas1-root", type=Path,
                      default=Path("logs/loco_dp_eval_nas1"))
  parser.add_argument("--corrected-root", type=Path,
                      default=Path("logs/loco_dp_eval_corrected"))
  parser.add_argument("--contract", type=Path, default=Path("configs/eval_o5.yaml"))
  parser.add_argument("--out-root", type=Path,
                      default=Path("logs/loco_dp_eval_corrected"))
  parser.add_argument("--bootstrap-samples", type=int, default=10000)
  parser.add_argument("--bootstrap-seed", type=int, default=42)
  args = parser.parse_args()

  import yaml

  contract = yaml.safe_load(args.contract.read_text())
  if not contract.get("ratified"):
    raise ValueError(f"refusing to gate against an unratified contract: {args.contract}")
  acceptance = contract["acceptance"]

  rng = np.random.default_rng(args.bootstrap_seed)
  policies = {
    "expert": _load_flat_root(args.expert_root, "expert"),
    "offline_chunked": _load_flat_root(args.expert_root, "offline_dp"),
    "offline_nas1": _load_sharded_root(args.offline_nas1_root, "offline_dp"),
    "corrected": _load_sharded_root(args.corrected_root, "corrected_dp"),
  }
  artifact_hashes = {
    name: _validate_policy(name, episodes_by_cell)
    for name, episodes_by_cell in policies.items()
    if name != "expert"
  }
  _validate_pairing(policies)
  if artifact_hashes["offline_chunked"] != artifact_hashes["offline_nas1"]:
    raise ValueError("offline chunked and nas1 re-run artifact hashes differ")
  if artifact_hashes["corrected"] == artifact_hashes["offline_nas1"]:
    raise ValueError("corrected wave reports the offline artifact hash")

  summary: dict[str, Any] = {
    "contract": str(args.contract),
    "paired_seeds": [PAIRED_SEEDS[0], PAIRED_SEEDS[-1]],
    "artifact_hashes": artifact_hashes,
    "cells": {},
    "acceptance": {},
    "paired_corrected_vs_offline_nas1": {},
  }
  rows: list[dict[str, Any]] = []
  for cell in CELLS:
    aggregates = {
      name: _cell_aggregates(episodes_by_cell[cell], rng, args.bootstrap_samples)
      for name, episodes_by_cell in policies.items()
    }
    summary["cells"][cell] = aggregates
    summary["acceptance"][cell] = _gate(
      aggregates["corrected"], aggregates["expert"], acceptance
    )
    summary["acceptance"][cell]["offline_nas1_control_would_pass"] = _gate(
      aggregates["offline_nas1"], aggregates["expert"], acceptance
    )["passed"]
    summary["paired_corrected_vs_offline_nas1"][cell] = {
      metric: _paired_difference(
        policies["corrected"][cell],
        policies["offline_nas1"][cell],
        metric,
        rng,
        args.bootstrap_samples,
      )
      for metric in ("survival", "survival_time_s")
    }
    summary["paired_corrected_vs_expert"] = summary.get("paired_corrected_vs_expert", {})
    summary["paired_corrected_vs_expert"][cell] = {
      metric: _paired_difference(
        policies["corrected"][cell],
        policies["expert"][cell],
        metric,
        rng,
        args.bootstrap_samples,
      )
      for metric in ("survival", "fall", "base_contact", "vel_err_xy_mean")
    }
    for name in policies:
      row: dict[str, Any] = {"cell": cell, "policy": name}
      for metric in BINARY_METRICS + CONTINUOUS_METRICS:
        entry = aggregates[name][metric]
        row[metric] = entry["estimate"]
        row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"] = entry["ci95"]
      row["vel_err_xy_mean_survivors"] = (
        aggregates[name]["vel_err_xy_mean_survivors"]["estimate"]
      )
      row["gate_passed"] = (
        summary["acceptance"][cell]["passed"] if name == "corrected" else None
      )
      rows.append(row)

  summary["o5_accepted"] = all(
    gate["passed"] for gate in summary["acceptance"].values()
  )

  args.out_root.mkdir(parents=True, exist_ok=True)
  (args.out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  with (args.out_root / "summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

  for cell in CELLS:
    gate = summary["acceptance"][cell]
    corrected = summary["cells"][cell]["corrected"]
    print(
      f"{cell:22s} corrected survival={corrected['survival']['estimate']:.2f} "
      f"fall={corrected['fall']['estimate']:.2f} "
      f"err_xy={corrected['vel_err_xy_mean']['estimate']:.3f} "
      f"gate={'PASS' if gate['passed'] else 'FAIL'} "
      f"(checks: {gate['checks']})"
    )
  print(f"O5 accepted (all cells): {summary['o5_accepted']}")


if __name__ == "__main__":
  main()
