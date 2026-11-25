#!/usr/bin/env python
"""View a recorded run's policy in Viser, or use a legacy family route.

  scripts/view.py --run logs/my-run --all-terrains --terrain-family waves --terrain-row 4
  scripts/view.py --checkpoint artifacts/my-policy/model_123.pt --describe
  scripts/view.py --wandb-run RUN_ID --run-root logs --all-terrains

  scripts/view.py --family trudi --task Unitree-G1-Stairs --ckpt logs/.../model_final.pt
  scripts/view.py --family stairs                    # a manifest specialist, in its trained task
  scripts/view.py --family ppo --task Unitree-G1-Stairs --clip 1.0
  scripts/view.py --family moe --smoke-steps 20      # headless JSON, no browser
  scripts/view.py --family dp                        # two-container DP bridge (host side)
  scripts/view.py --family nav --replay --alias blindrough
  scripts/view.py --family rsl --alias rough         # newest local PPO run via play.py

Batch F1 (plan `.agent/plans/readability/06-code.md`) unified the former
`view_trudi_viser.{py,sh}` and `view_ppo_viser.{py,sh}` behind this dispatch;
Batch F2 folds `moe`, `dp`, `nav` and `rsl` (ex-`view_moe_viser.{py,sh}`,
`view_dp_viser.{py,sh}`, `view_nav_dp_viser.{py,sh}`, `view_nav_viser.sh`,
`view_rsl_viser.sh`, `view_viser.sh`). The frozen oracle router keeps its own
entry point (`view_ppo_oracle_router.{py,sh}`); the GUI patch and the shared
helpers live in `scripts/viewers/shared.py`.
"""

from __future__ import annotations

import argparse  # noqa: F401  (kept: scripts.view.argparse existed before R7)
import sys
from pathlib import Path

if __package__:  # imported as scripts.view (tests, later batches)
    from .viewers import dp, moe, nav
else:  # executed as `python scripts/view.py`
    _here = Path(__file__).resolve().parent
    sys.path.insert(0, str(_here))
    # The repo root too: viewers/moe.py imports scripts.ppo_router_demo.
    sys.path.insert(0, str(_here.parent))
    sys.path.insert(0, str(_here.parent / "src"))
    from viewers import dp, moe, nav

# Re-exported for existing callers: tests patch `scripts.view.depth.main`, and
# `scripts.view.build_parser` / `SPECIALIST_FAMILIES` are imported by name.
from scaldp.playback import shared  # noqa: F401
from scaldp.playback.adapters import depth, ppo, rsl, trudi  # noqa: F401
from scaldp.playback.cli import SPECIALIST_FAMILIES, build_parser, dispatch, prepare  # noqa: F401


def _run_source(args):
    from scripts.playback_source import resolve_entry_source
    from scaldp.playback.run import main as run_main
    import json

    source = resolve_entry_source(args)
    if args.describe:
        print(json.dumps(source.describe(), indent=2), flush=True)
    else:
        run_main(source, args)


def _run_pair(args):
    import multiprocessing
    from multiprocessing.connection import wait
    from scaldp.playback.selection import pair_arguments
    from scripts.playback_source import resolve_entry_source, resolve_run_ids

    selections = pair_arguments(args, resolve_run_ids(args.pair, args.run_table))
    # Validate both sources before starting either simulator.

    for _, child in selections:
        resolve_entry_source(child)
    context = multiprocessing.get_context("spawn")
    processes = []
    try:
        for run_id, child in selections:
            print(f"{run_id} -> http://localhost:{child.port}", flush=True)
            process = context.Process(target=_run_source, args=(child,))
            process.start()
            processes.append(process)
        pending = {process.sentinel: process for process in processes}
        while pending:
            for sentinel in wait(pending):
                process = pending.pop(sentinel)
                process.join()
                if process.exitcode:
                    raise SystemExit(process.exitcode)
                if not args.describe and not args.headless_steps:
                    return  # Closing either viewer closes the pair.
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()


def main(argv: list[str] | None = None) -> None:
    args = prepare(argv)
    if args.pair:
        _run_pair(args)
        return
    if any((args.run, args.run_id, args.checkpoint, args.wandb_run)):
        _run_source(args)
        return
    if args.family == "moe":
        moe.main(args)
    elif args.family == "dp":
        dp.main(args)
    elif args.family == "nav":
        nav.main(args)
    else:
        dispatch(args)


if __name__ == "__main__":
    main()
