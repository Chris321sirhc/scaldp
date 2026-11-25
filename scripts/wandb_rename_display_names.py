#!/usr/bin/env python3
"""Build and optionally apply W&B display-name rename plans (H-R9, H-R10).

Authority: docs/reference/run-naming-convention.md §4.1, planning/handoffs/2026-11-02-h1a-names-brief.md
Reads rename-map.csv plus a token-mapping YAML.
Default mode is --dry-run: prints current -> target per W&B run ID and writes a CSV plan.
--apply refuses unless --confirm <plan sha256> matches the plan.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import sys
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
HUB_REPORT = REPO_ROOT.parent / "planning/reports/2026-11-02-h1a-names"
DEFAULT_MAP_PATH = HUB_REPORT / "rename-map.csv"
DEFAULT_TOKENS_PATH = REPO_ROOT / "configs/wandb_rename_tokens.yaml"
DEFAULT_PLAN_PATH = HUB_REPORT / "rename-plan.csv"


def load_token_mapping(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        import yaml

        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        # Minimal stdlib line fallback
        mapping: dict[str, Any] = {"arms": {}, "students": {}}
        current_section = None
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith("arms:"):
                    current_section = "arms"
                elif stripped.startswith("students:"):
                    current_section = "students"
                elif ":" in stripped and current_section:
                    k, v = stripped.split(":", 1)
                    mapping[current_section][k.strip()] = v.strip().strip("'\"")
        return mapping


def load_rename_map(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Rename map not found: {p}")
    rows: list[dict[str, str]] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def build_rename_plan(
    map_rows: list[dict[str, str]],
    token_mapping: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    mapping = token_mapping or {}
    arm_map = mapping.get("arms") or {}
    student_map = mapping.get("students") or {}

    plan: list[dict[str, str]] = []
    for row in map_rows:
        current_name = row.get("current_display_name", "")
        base_target = row.get("target_display_name", current_name)
        arm = row.get("arm", "")
        student = row.get("student", "")
        arm_token = arm_map.get(arm, row.get("arm_token", ""))

        target_name = base_target
        # If token mapping overrides arm_token and differs from row's arm_token, substitute it
        original_arm_token = row.get("arm_token", "")
        if arm_token and original_arm_token and arm_token != original_arm_token:
            target_name = target_name.replace(f".{original_arm_token}-", f".{arm_token}-")

        action = "rename" if target_name != current_name else "no-op"
        plan.append(
            {
                "cohort": row.get("cohort", ""),
                "cell_id": row.get("cell_id", ""),
                "run_id": row.get("run_id", ""),
                "wandb_run_id": row.get("wandb_run_id", ""),
                "wandb_project": row.get("wandb_project", "mjlab"),
                "current_display_name": current_name,
                "target_display_name": target_name,
                "train_terrain": row.get("train_terrain", ""),
                "student": student,
                "arm": arm,
                "arm_token": arm_token or original_arm_token,
                "action": action,
            }
        )
    return plan


def write_plan_csv(plan: list[dict[str, str]], output_path: str | Path) -> str:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "cohort",
        "cell_id",
        "run_id",
        "wandb_run_id",
        "wandb_project",
        "current_display_name",
        "target_display_name",
        "train_terrain",
        "student",
        "arm",
        "arm_token",
        "action",
    ]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for entry in plan:
            writer.writerow({k: entry.get(k, "") for k in fields})

    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    return sha


def compute_file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_plan(rows: list[dict[str, str]], entity: str) -> int:
    """Rename each W&B run whose current name still equals the plan's; skip and report the rest."""
    import wandb

    api = wandb.Api(timeout=60)
    counts: dict[str, int] = {}
    for row in rows:
        path = f"{entity}/{row['wandb_project']}/{row['wandb_run_id']}"
        try:
            run = api.run(path)
        except Exception:
            status = "not-found"
        else:
            if run.name == row["target_display_name"]:
                status = "already"
            elif run.name != row["current_display_name"]:
                status = "skipped-mismatch"
            else:
                run.name = row["target_display_name"]
                run.update()
                status = "renamed" if api.run(path).name == row["target_display_name"] else "failed"
        counts[status] = counts.get(status, 0) + 1
        print(f"{row['wandb_run_id']} {status}")
    print(counts)
    return 1 if counts.get("failed") else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dry-run and apply W&B run display-name corrections."
    )
    parser.add_argument(
        "--map",
        type=Path,
        default=DEFAULT_MAP_PATH if DEFAULT_MAP_PATH.is_file() else REPO_ROOT / "rename-map.csv",
        help="Path to rename-map.csv",
    )
    parser.add_argument(
        "--tokens",
        type=Path,
        default=DEFAULT_TOKENS_PATH,
        help="Path to token-mapping YAML",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=DEFAULT_PLAN_PATH,
        help="Output path for rename plan CSV",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Generate and print rename plan without mutating W&B (default)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply renames on W&B (requires matching --confirm <sha256>)",
    )
    parser.add_argument(
        "--entity",
        default="chrismitschmiss",
        help="W&B entity that owns the runs",
    )
    parser.add_argument(
        "--confirm",
        type=str,
        default=None,
        help="Expected SHA256 of the CSV plan required before --apply will execute",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.map.is_file():
        print(f"error: rename map {args.map} does not exist", file=sys.stderr)
        return 1

    tokens = load_token_mapping(args.tokens)
    rows = load_rename_map(args.map)
    plan = build_rename_plan(rows, tokens)
    renames = [p for p in plan if p["action"] == "rename"]

    if args.apply:
        if not args.confirm:
            print("refused: --apply requires matching --confirm <plan sha256>", file=sys.stderr)
            return 2
        if not args.plan.is_file():
            print(f"error: plan file {args.plan} does not exist; run --dry-run first", file=sys.stderr)
            return 1
        plan_sha = compute_file_sha256(args.plan)
        if args.confirm.strip() != plan_sha:
            print(
                f"refused: confirmation sha256 {args.confirm} does not match plan sha256 {plan_sha}",
                file=sys.stderr,
            )
            return 2
        # Apply the confirmed plan file, not the rebuilt plan: the hash covers exactly these rows.
        with args.plan.open(newline="", encoding="utf-8") as f:
            confirmed = [r for r in csv.DictReader(f) if r["action"] == "rename"]
        return apply_plan(confirmed, args.entity)

    # Dry-run
    plan_sha = write_plan_csv(plan, args.plan)
    print(f"=== W&B Rename Plan (dry-run) ===")
    print(f"Map source:      {args.map}")
    print(f"Token mapping:   {args.tokens}")
    print(f"Plan output:     {args.plan}")
    print(f"Plan SHA-256:    {plan_sha}")
    print(f"Total runs:      {len(plan)}")
    print(f"Renames needed:  {len(renames)}")
    print(f"Unchanged:       {len(plan) - len(renames)}\n")

    print(f"{'W&B ID':<10} | {'Current Display Name':<65} -> {'Target Display Name'}")
    print("-" * 140)
    for p in renames:
        print(f"{p['wandb_run_id']:<10} | {p['current_display_name']:<65} -> {p['target_display_name']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
