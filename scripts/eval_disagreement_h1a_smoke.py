#!/usr/bin/env python3
"""Run the bounded H1a disagreement smoke through the managed KIT eval route."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.probes.smoke_disagreement_h1a import main  # noqa: E402


def run(argv):
    if not argv or argv[0] != "Unitree-Go2-Rough-G1Cmd-Depth":
        raise SystemExit("H1a disagreement smoke requires Unitree-Go2-Rough-G1Cmd-Depth")
    if not os.environ.get("RUN_CAMPAIGN"):
        raise SystemExit("H1a disagreement smoke requires the managed submit.sh campaign identity")
    main(argv[1:])


if __name__ == "__main__":
    run(sys.argv[1:])
