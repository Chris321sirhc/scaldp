"""`scripts/thesis_figures.py`: the thesis figure pipeline's command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import figures_plan, key_inventory, render_all


def _run_dirs(campaign: Path) -> list[Path]:
    runs = campaign / "runs" if (campaign / "runs").is_dir() else campaign
    return sorted(path for path in runs.iterdir() if path.is_dir())


def _cmd_key_inventory(args: argparse.Namespace) -> int:
    campaign = args.campaign.resolve()
    wandb_root = args.wandb_root or campaign / "wandb"
    payload = key_inventory.inventory(_run_dirs(campaign), wandb_root)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    missing = [
        (run["run"], figure)
        for run in payload["runs"]
        if run["state"] == "read"
        for figure, cover in run["figures"].items()
        if cover["state"] != "covered"
    ]
    for run_name, figure in missing:
        print(f"{run_name}: {figure} keys missing", file=sys.stderr)
    return 1 if missing or any(r["state"] != "read" for r in payload["runs"]) else 0


def _cmd_render(args: argparse.Namespace) -> int:
    from scaldp.resources import source_root

    parameters = {}
    if args.parameters_json:
        parameters = json.loads(args.parameters_json.read_text(encoding="utf-8"))
    if args.reference_return:
        # Legacy T2 analysis only; published F2 reads its verified crossing tables.
        parameters.setdefault("threshold_crossings", {})["reference_file"] = str(
            args.reference_return.resolve()
        )
    if not args.campaign and not args.synthetic and not args.action_probes and args.results is None:
        print("render needs --campaign, --action-probes, --results or --synthetic", file=sys.stderr)
        return 2
    inputs = render_all.Inputs(
        campaigns=[path.resolve() for path in args.campaign],
        out=args.out.resolve(),
        cut=args.cut,
        receipts=list(args.receipt),
        campaign_env=args.campaign_env.resolve() if args.campaign_env else None,
        suite=args.suite.resolve() if args.suite else None,
        config_root=source_root(require_running=True),
        parameters=parameters,
        renders=args.renders.resolve() if args.renders else None,
        synthetic=args.synthetic,
        synthetic_seed=args.synthetic_seed,
        constants=args.constants.resolve() if args.constants else None,
        repro=args.repro.resolve() if args.repro else None,
        results=args.results.resolve() if args.results else None,
        action_probes=args.action_probes.resolve() if args.action_probes else None,
        only=frozenset(args.only) if args.only else None,
    )
    index, exit_code = render_all.render(inputs)
    for line in render_all.summary_lines(index):
        print(line)
    print(f"index: {inputs.out / render_all.INDEX_NAME} (exit {exit_code})")
    return exit_code


def _cmd_pin_f14(args: argparse.Namespace) -> int:
    from scaldp.resources import source_root

    from . import repro_figure

    root = source_root(require_running=True)
    try:
        manifest = repro_figure.pin(args.repro.resolve(), root)
    except repro_figure.PublishedInputError as error:
        print(error, file=sys.stderr)
        return 2
    path = repro_figure.write_manifest(manifest, args.out or root / repro_figure.MANIFEST_PATH)
    print(f"pinned {len(manifest['files'])} files -> {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="thesis_figures", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("key-inventory", help="list telemetry keys per run and figure")
    inv.add_argument(
        "--campaign",
        type=Path,
        required=True,
        help="campaign dir (holds runs/) or a runs dir",
    )
    inv.add_argument(
        "--wandb-root",
        type=Path,
        default=None,
        help="W&B offline dirs (default <campaign>/wandb)",
    )
    inv.add_argument(
        "--out", type=Path, default=None, help="write JSON here instead of stdout"
    )
    inv.set_defaults(func=_cmd_key_inventory)
    ren = sub.add_parser("render", help="regenerate every figure of a plan cut")
    ren.add_argument(
        "--campaign",
        type=Path,
        action="append",
        default=[],
        help="campaign dir (holds runs/) or a runs dir; repeatable; "
        "optional with --results or --synthetic",
    )
    ren.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output root, e.g. reports/thesis-figures/draft-all",
    )
    ren.add_argument("--cut", choices=figures_plan.CUTS, default="all")
    ren.add_argument(
        "--receipt",
        type=Path,
        action="append",
        default=[],
        help="runtime-evidence receipt; matched to grids by sha256; repeatable",
    )
    ren.add_argument(
        "--reference-return",
        type=Path,
        default=None,
        help="thesis-reference-return/v1 JSON for legacy T2; published F2 uses crossings.csv",
    )
    ren.add_argument(
        "--renders",
        type=Path,
        default=None,
        help="root of <run name>/posthoc_manifest*.json clip sets",
    )
    ren.add_argument(
        "--campaign-env", type=Path, default=None, help="campaign env for T5"
    )
    ren.add_argument("--suite", type=Path, default=None, help="eval suite YAML for T5")
    ren.add_argument(
        "--parameters-json",
        type=Path,
        default=None,
        help="JSON object keyed by analysis name -> parameters",
    )
    ren.add_argument(
        "--synthetic",
        action="store_true",
        help="fill every id the real pass cannot render from seeded synthetic "
        "inputs, watermarked SYNTHETIC (H-E154)",
    )
    ren.add_argument("--synthetic-seed", type=int, default=0)
    ren.add_argument(
        "--constants",
        type=Path,
        default=None,
        help="thesis-constants/v1 JSON for the method figures (F15-F17); "
        "write it with scripts/thesis_constants.py",
    )
    ren.add_argument(
        "--results",
        type=Path,
        default=None,
        help="published results scope folder (holds manifest.json), e.g. the hub's "
        "planning/reports/final-results-data/full, for published results figures",
    )
    ren.add_argument(
        "--repro",
        type=Path,
        default=None,
        help="paper-repro directory holding the records F14's pinned run set names "
        "(configs/results/f14-repro-run-set.json)",
    )
    ren.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="ID",
        help="render only these register ids; repeatable",
    )
    ren.add_argument("--action-probes", type=Path, default=None,
                     help="verified final-cell F13 harvest folder")
    ren.set_defaults(func=_cmd_render)
    pin = sub.add_parser(
        "pin-f14", help="write F14's run-set manifest from the records under --repro"
    )
    pin.add_argument("--repro", type=Path, required=True, help="paper-repro directory")
    pin.add_argument(
        "--out",
        type=Path,
        default=None,
        help="manifest path (default: the source tree's configs/results/f14-repro-run-set.json)",
    )
    pin.set_defaults(func=_cmd_pin_f14)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
