#!/usr/bin/env python3
"""Run the final H1a headline expert-disagreement panel through the managed KIT eval route."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scaldp.eval.diagnostics.collect_disagreement import main  # noqa: E402

TASK = "Unitree-Go2-Rough-G1Cmd-FwdScan"
PANEL_ID = "go2-fwdscan-mixed-headline-v1"


def run(argv):
    if not argv or argv[0] != TASK:
        raise SystemExit(f"headline disagreement panel requires {TASK}")
    if not os.environ.get("RUN_CAMPAIGN"):
        raise SystemExit(
            "headline disagreement panel requires the managed submit.sh campaign identity"
        )
    main(
        [
            "--spec",
            str(ROOT / "eval/configs/comparisons/go2-disagreement-fwdscan.yaml"),
            "--box",
            str(ROOT / "eval/configs/disagreement/fwdscan-box.json"),
            "--oracle",
            "fwdscan_oracle",
            "--condition",
            "mixed",
            "--panel-id",
            PANEL_ID,
            *argv[1:],
            "--device",
            "cuda:0",
        ]
    )


if __name__ == "__main__":
    run(sys.argv[1:])
