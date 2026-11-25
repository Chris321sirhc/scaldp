"""New-mode CLI for scripts/run_report.py: the analysis runner commands.

Dispatched only when argv carries a new-mode flag; the legacy report path in
src/scaldp/reporting/run_report.py (run as scripts/run_report.py) stays
byte-identical. Exit codes: 2 on AnalysisError, else the AnalysisResult exit code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import RUNS_MANIFEST_SCHEMA
from .errors import AnalysisError
from .manifest_helper import build_manifest, write_manifest
from .registry import registry_record
from .request import AnalysisRequest, Options, load_options_json
from .selector import build_selection
from .runner import build_analysis_bundle, dry_run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_report.py",
        description="Analysis runner (new mode): run registry analyses over explicitly "
        "selected runs and write tables, figures, and provenance.",
    )
    parser.add_argument(
        "--analysis",
        action="append",
        default=[],
        metavar="NAME",
        help="registered analysis name; repeatable",
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="run directory with an analysis-inputs.json sidecar; repeatable",
    )
    parser.add_argument(
        "--runs-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="analysis-runs/v1 manifest; mutually exclusive with --run-dir",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help="output root (required for analysis mode)",
    )
    parser.add_argument(
        "--analysis-options-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="JSON object keyed by analysis name with declared parameters",
    )
    parser.add_argument(
        "--list-analyses",
        action="store_true",
        help="print the analysis-registry/v1 record as JSON and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate request, selectors, profiles, and sources; write nothing",
    )
    parser.add_argument(
        "--fetch-wandb",
        action="store_true",
        help="allow the frozen W&B adapter to fetch fully qualified remotes",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help="W&B frozen-cache root (default: <output-dir>/../analysis-cache)",
    )
    parser.add_argument(
        "--init-manifest",
        type=Path,
        default=None,
        metavar="PATH",
        help="write an analysis-runs/v1 manifest built from --from-run-dir inputs",
    )
    parser.add_argument(
        "--from-run-dir",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="run directory for --init-manifest; repeatable, at least one required",
    )
    return parser


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def run_new_mode(argv: list[str]) -> int:
    """Handle the new-mode arguments; returns the process exit code."""
    args = _parser().parse_args(argv)

    if args.list_analyses:
        print(json.dumps(registry_record(), indent=2, sort_keys=True))
        return 0

    if args.init_manifest is not None:
        if not args.from_run_dir:
            return _fail("--init-manifest requires at least one --from-run-dir")
        if args.run_dir or args.runs_json or args.analysis:
            return _fail("--init-manifest takes run directories only (--from-run-dir)")
        try:
            payload = build_manifest(list(args.from_run_dir), args.init_manifest)
            write_manifest(payload, args.init_manifest)
        except AnalysisError as error:
            return _fail(str(error))
        print(args.init_manifest)
        return 0

    if not args.analysis:
        return _fail("at least one --analysis NAME is required in analysis mode")
    if bool(args.run_dir) == (args.runs_json is not None):
        return _fail("provide exactly one of --run-dir (repeatable) or --runs-json")
    if args.output_dir is None:
        return _fail("--output-dir is required in analysis mode")

    try:
        selection = build_selection(list(args.run_dir), args.runs_json)
        output_dir = args.output_dir
        cache_dir = args.cache_dir or output_dir.resolve().parent / "analysis-cache"
        options = Options(
            fetch_wandb=args.fetch_wandb,
            dry_run=args.dry_run,
            cache_dir=cache_dir,
        )
        parameters: dict[str, dict[str, Any]] = {}
        if args.analysis_options_json is not None:
            parameters = load_options_json(args.analysis_options_json)
        request = AnalysisRequest(
            analyses=list(args.analysis),
            selector=selection,
            output_dir=output_dir,
            options=options,
            parameters=parameters,
        )
        result = dry_run(request) if args.dry_run else build_analysis_bundle(request)
    except AnalysisError as error:
        return _fail(str(error))

    for entry in result.needs_fetch:
        print(
            f"needs-fetch: run {entry.get('run_id')!r} source {entry.get('source_id')!r}: "
            f"{entry.get('remote')}",
            file=sys.stderr,
        )
    for warning in result.bundle.get("warnings", []):
        print(f"warning: {warning}", file=sys.stderr)
    print(result.output_dir)
    if result.exit_code != 0:
        print(
            f"exit {result.exit_code}: incomplete bundle; see the results above",
            file=sys.stderr,
        )
    return result.exit_code
