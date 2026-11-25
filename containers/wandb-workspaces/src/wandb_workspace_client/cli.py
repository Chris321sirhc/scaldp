"""Command-line entry point for the dry-run-first workspace client."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Mapping

from .client import LayoutError, apply_workspace, build_manifest, load_layout, repair_workspace

DEFAULT_LAYOUT = Path(__file__).resolve().parents[2] / "layouts" / "base-trudi.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build one presentation-only W&B Saved View")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--apply", action="store_true", help="explicitly create the Saved View")
    parser.add_argument("--view-url", help="repair this existing Saved View in place")
    return parser


def auth_source(*, env: Mapping[str, str] | None = None, home: Path | None = None) -> str | None:
    """Return an auth-source label without opening or exposing credentials."""

    values = os.environ if env is None else env
    if values.get("WANDB_API_KEY"):
        return "WANDB_API_KEY"
    netrc = (Path.home() if home is None else home) / ".netrc"
    if netrc.is_file():
        return "~/.netrc"
    return None


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        layout = load_layout(args.layout)
        if not args.apply:
            if args.view_url:
                raise LayoutError("--view-url requires --apply")
            print(json.dumps(build_manifest(layout), indent=2, sort_keys=True))
            return 0

        required = ("WANDB_ENTITY", "WANDB_PROJECT")
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            raise LayoutError("--apply requires " + ", ".join(missing))
        if auth_source() is None:
            raise LayoutError("--apply requires WANDB_API_KEY or ~/.netrc")

        # Import only on the explicit mutation path.  Dry-run therefore does not
        # need credentials or even the W&B preview package installed.
        from wandb_workspaces import reports, workspaces

        kwargs = {
            "entity": os.environ["WANDB_ENTITY"],
            "project": os.environ["WANDB_PROJECT"],
        }
        if args.view_url:
            url = repair_workspace(workspaces, reports.v2, layout, view_url=args.view_url, **kwargs)
        else:
            url = apply_workspace(workspaces, reports.v2, layout, **kwargs)
        print(url)
        return 0
    except (LayoutError, RuntimeError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
