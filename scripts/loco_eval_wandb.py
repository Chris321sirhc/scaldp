"""Attach canonical P3.2 locomotion evaluation evidence to the DP training runs.

Loco analogue of ``nav_eval_wandb.py`` (the Stage-1 fail-closed continuation).
Resumes each policy's existing online W&B training run and logs the per-cell
metric panel from ``summarize_loco_eval.py`` (estimates + bootstrap CIs), the
summary and per-episode tables, one rollout video per cell, and — for the
gated corrected policy only — the O5 acceptance verdicts and paired
differences. The offline run receives both offline variants (the chunked wave
and the A1 per-step control); the corrected fine-tune run receives the
corrected wave. Idempotent via a fingerprint registry next to the summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CELLS = (
  "flat_blind",
  "rough_blind",
  "rough_privileged",
  "pyramid_privileged",
  "inverted_privileged",
)
REGISTRY_NAME = "wandb_policy_evidence.json"
# policy variant -> (episode-JSON label, sharded root?) resolved per --*-root args
RUN_POLICIES = {"offline": ("offline_chunked", "offline_nas1"), "corrected": ("corrected",)}


def _cell_video(videos_root: Path, cell: str, label: str) -> Path:
  directory = videos_root / cell / label
  matches = sorted(directory.glob("*.mp4"))
  if len(matches) != 1:
    raise ValueError(
      f"canonical evidence requires exactly one video for {cell}; "
      f"found {len(matches)} under {directory}"
    )
  if matches[0].stat().st_size == 0:
    raise ValueError(f"evaluation video is empty: {matches[0]}")
  return matches[0]


def _fingerprint(
  project: str, entity: str | None, target: str, run_id: str,
  summary_path: Path, videos: list[Path],
) -> str:
  digest = hashlib.sha256()
  for value in ("loco_p3_2", project, entity or "", target, run_id):
    digest.update(value.encode())
    digest.update(b"\0")
  digest.update(summary_path.read_bytes())
  for video in videos:
    with video.open("rb") as stream:
      for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
  return digest.hexdigest()


def _read_registry(path: Path) -> dict[str, Any]:
  if not path.exists():
    return {"schema_version": 1, "records": []}
  data = json.loads(path.read_text())
  if data.get("schema_version") != 1 or not isinstance(data.get("records"), list):
    raise ValueError(f"invalid W&B policy-evidence registry: {path}")
  return data


def _write_registry(path: Path, registry: dict[str, Any]) -> None:
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(registry, indent=2) + "\n")
  temporary.replace(path)


def _aggregate_scalars(summary: dict[str, Any], policy: str) -> dict[str, float | int]:
  values: dict[str, float | int] = {}
  for cell in CELLS:
    prefix = f"eval/{cell}/{policy}"
    for metric, entry in summary["cells"][cell][policy].items():
      if metric == "termination_counts":
        for reason, count in entry.items():
          values[f"{prefix}/terminations/{reason}"] = int(count)
        continue
      if entry.get("estimate") is not None:
        values[f"{prefix}/{metric}"] = float(entry["estimate"])
      low, high = entry.get("ci95", (None, None))
      if low is not None:
        values[f"{prefix}/{metric}_ci95_low"] = float(low)
        values[f"{prefix}/{metric}_ci95_high"] = float(high)
  return values


def _gate_scalars(summary: dict[str, Any]) -> dict[str, float | bool]:
  values: dict[str, float | bool] = {}
  for cell in CELLS:
    gate = summary["acceptance"][cell]
    values[f"gate/{cell}/passed"] = bool(gate["passed"])
    for check, passed in gate["checks"].items():
      values[f"gate/{cell}/checks/{check}"] = bool(passed)
    for name, threshold in gate["thresholds"].items():
      values[f"gate/{cell}/thresholds/{name}"] = float(threshold)
    for comparison in ("paired_corrected_vs_offline_nas1", "paired_corrected_vs_expert"):
      for metric, entry in summary[comparison][cell].items():
        prefix = f"eval/{cell}/{comparison}/{metric}"
        values[prefix] = float(entry["estimate"])
        values[f"{prefix}_ci95_low"] = float(entry["ci95"][0])
        values[f"{prefix}_ci95_high"] = float(entry["ci95"][1])
  values["gate/o5_accepted"] = bool(summary["o5_accepted"])
  return values


def _summary_table(summary_root: Path) -> tuple[list[str], list[list[Any]]]:
  with (summary_root / "summary.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
  if not rows:
    raise ValueError(f"empty summary.csv under {summary_root}")
  columns = list(rows[0])
  return columns, [[row[column] for column in columns] for row in rows]


def _episode_table(
  roots: dict[str, tuple[Path, str, bool]], policies: tuple[str, ...]
) -> tuple[list[str], list[list[Any]]]:
  records: list[dict[str, Any]] = []
  keys: set[str] = set()
  for policy in policies:
    root, label, sharded = roots[policy]
    for cell in CELLS:
      paths = (
        sorted(root.glob(f"seeds*/{cell}/{label}.json"))
        if sharded else [root / cell / f"{label}.json"]
      )
      for path in paths:
        for episode in json.loads(path.read_text())["episodes"]:
          scalar = {
            key: value for key, value in episode.items()
            if value is None or isinstance(value, (str, int, float, bool))
          }
          keys.update(scalar)
          records.append({"variant": policy, **scalar})
  columns = ["variant", *sorted(keys)]
  return columns, [[record.get(column) for column in columns] for record in records]


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--summary-root", type=Path,
                      default=Path("logs/loco_dp_eval_corrected"))
  parser.add_argument("--expert-root", type=Path, default=Path("logs/loco_dp_eval"))
  parser.add_argument("--offline-nas1-root", type=Path,
                      default=Path("logs/loco_dp_eval_nas1"))
  parser.add_argument("--corrected-root", type=Path,
                      default=Path("logs/loco_dp_eval_corrected"))
  parser.add_argument("--offline-run-id", required=True)
  parser.add_argument("--corrected-run-id", required=True)
  parser.add_argument("--project", default="scaldp-dp")
  parser.add_argument("--entity", default=None)
  parser.add_argument("--wandb-mode", choices=("disabled", "online"), default="online")
  args = parser.parse_args()

  if args.wandb_mode == "disabled":
    print("[wandb] disabled; nothing attached")
    return
  if args.offline_run_id == args.corrected_run_id:
    raise ValueError("policy W&B run IDs must be distinct")

  summary_path = args.summary_root / "summary.json"
  summary = json.loads(summary_path.read_text())
  episode_roots = {
    "offline_chunked": (args.expert_root, "offline_dp", False),
    "offline_nas1": (args.offline_nas1_root, "offline_dp", True),
    "corrected": (args.corrected_root, "corrected_dp", True),
  }
  video_roots = {
    # one canonical rollout per cell, from the first shard (seeds 30000)
    "offline": args.offline_nas1_root / "seeds30000" / "videos",
    "corrected": args.corrected_root / "seeds30000" / "videos",
  }
  video_labels = {"offline": "offline_dp", "corrected": "corrected_dp"}
  run_ids = {"offline": args.offline_run_id, "corrected": args.corrected_run_id}

  prepared = {}
  for target, run_id in run_ids.items():
    if not run_id.strip():
      raise ValueError(f"empty W&B run ID for {target}")
    videos = [
      _cell_video(video_roots[target], cell, video_labels[target]) for cell in CELLS
    ]
    prepared[target] = {
      "run_id": run_id,
      "videos": videos,
      "fingerprint": _fingerprint(
        args.project, args.entity, target, run_id, summary_path, videos
      ),
    }

  registry_path = args.summary_root / REGISTRY_NAME
  registry = _read_registry(registry_path)
  import wandb

  for target, item in prepared.items():
    existing = next(
      (
        record for record in registry["records"]
        if record.get("target_run_id") == item["run_id"]
        and record.get("fingerprint") == item["fingerprint"]
      ),
      None,
    )
    if existing is not None:
      print(f"[wandb] {target} evidence already attached to {item['run_id']}; skipping")
      continue

    run = wandb.init(
      project=args.project,
      entity=args.entity,
      id=item["run_id"],
      resume="must",
      mode="online",
      dir=str(args.summary_root),
    )
    try:
      payload: dict[str, Any] = {}
      for policy in RUN_POLICIES[target]:
        payload.update(_aggregate_scalars(summary, policy))
      if target == "corrected":
        payload.update(_gate_scalars(summary))
      metric_columns, metric_rows = _summary_table(args.summary_root)
      episode_columns, episode_rows = _episode_table(
        episode_roots, RUN_POLICIES[target]
      )
      payload["tables/evaluation_metrics"] = wandb.Table(
        columns=metric_columns, data=metric_rows
      )
      payload["tables/paired_episodes"] = wandb.Table(
        columns=episode_columns, data=episode_rows
      )
      for cell, video in zip(CELLS, item["videos"]):
        payload[f"videos/final_checkpoint/{cell}"] = wandb.Video(
          str(video), format="mp4"
        )
      run.log(payload)
      for key, value in payload.items():
        if key.startswith("gate/"):
          run.summary[key] = value
      run.summary["evaluation/policy_variants"] = list(RUN_POLICIES[target])
      run.summary["evaluation/fingerprint"] = item["fingerprint"]
      run.save(str(summary_path), base_path=str(args.summary_root), policy="now")
      run.save(
        str(args.summary_root / "summary.csv"),
        base_path=str(args.summary_root), policy="now",
      )
    finally:
      run.finish()

    record = {
      "stage": "loco_p3_2",
      "project": args.project,
      "entity": args.entity,
      "policy_mode": target,
      "target_run_id": item["run_id"],
      "fingerprint": item["fingerprint"],
      "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    registry["records"].append(record)
    _write_registry(registry_path, registry)
    print(f"[wandb] attached {target} evaluation evidence to run {item['run_id']}")


if __name__ == "__main__":
  main()
