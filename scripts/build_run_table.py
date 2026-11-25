#!/usr/bin/env python3
"""Build a local pandas run-table pickle from explicit saved evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scaldp.analysis.results.table import check_run_identity  # noqa: E402
from scaldp.analysis.run_table import (  # noqa: E402
    SCHEMA,
    build_table,
    compare_seed_values,
    save_table,
)
from scaldp.reporting.thesis.run_table_inputs import (  # noqa: E402
    historical_pointers,
    prepare_selection,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Main scaldp checkout containing logs and run records",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--teacher-reference",
        type=Path,
        help="Harvested H-E149 report directory (read only)",
    )
    parser.add_argument(
        "--campaign",
        action="append",
        default=[],
        type=Path,
        help="Additional harvested runs directory, e.g. H1a; repeatable",
    )
    parser.add_argument(
        "--eval-campaign",
        action="append",
        default=[],
        type=Path,
        help="No-slopes evaluation campaign report dir; binds existing runs; repeatable",
    )
    parser.add_argument(
        "--eval-campaign-skip-slug",
        action="append",
        default=[],
        help="Skip a declared training campaign slug not yet ingested; repeatable",
    )
    parser.add_argument(
        "--receipt",
        action="append",
        default=[],
        type=Path,
        help="Additional runtime-evidence.json; repeatable",
    )
    parser.add_argument(
        "--manifest",
        action="append",
        default=[],
        type=Path,
        help="Additional analysis-runs/v1 manifest; repeatable",
    )
    parser.add_argument(
        "--compare-seed-values",
        type=Path,
        help="Require an exact final task_return_v1 match against this CSV",
    )
    parser.add_argument(
        "--correction-campaign",
        type=Path,
        help=(
            "Correction-campaign report dir; binds its harvested re-score grids "
            "to final runs without a local re-score"
        ),
    )
    parser.add_argument(
        "--correction-mirror",
        type=Path,
        help=(
            "Local root for harvested re-score relocation mirrors; written with "
            "hard links, required with --correction-campaign"
        ),
    )
    args = parser.parse_args(argv)
    if (args.correction_campaign is None) != (args.correction_mirror is None):
        parser.error(
            "--correction-campaign and --correction-mirror come together"
        )
    repo = args.repo_root.resolve(strict=True)
    selection, notes = prepare_selection(
        repo,
        args.output.with_suffix(".inputs.json"),
        campaigns=args.campaign,
        receipts=args.receipt,
        manifests=args.manifest,
        teacher=args.teacher_reference,
        correction=args.correction_campaign,
        correction_mirror=args.correction_mirror,
        eval_campaigns=args.eval_campaign,
        eval_campaign_skip_slugs=args.eval_campaign_skip_slug,
    )
    frames = build_table(selection, pointer_rows=historical_pointers(repo))
    check_run_identity(frames["runs"])
    for frame in frames.values():
        frame.attrs["input_notes"] = notes
    smoke = None
    if args.compare_seed_values:
        smoke = compare_seed_values(frames, args.compare_seed_values)
    save_table(frames, args.output)
    report = {
        "schema_version": SCHEMA,
        "output": str(args.output),
        "shapes": {name: list(frame.shape) for name, frame in frames.items()},
        "evaluation_status": frames["runs"].evaluation_status.value_counts().to_dict(),
        "refusals": frames["evals"].attrs["refusals"],
        "input_notes": notes,
        "seed_values_smoke": smoke,
    }
    args.output.with_suffix(".report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("refusals", "input_notes")
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
